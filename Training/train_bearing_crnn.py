"""CRNN binary classifier (healthy vs damaged) on STM32-compatible spectrograms.

Each XJTU-SY CSV holds 32768 samples of 2-channel vibration (horizontal,
vertical) at 25.6 kHz. We slice each labelled CSV into one or more
``(time_frames * fft_size)``-sample segments and turn each segment into a
``(2, time_frames, bins)`` spectrogram using the same Hann + RFFT recipe the
STM32 firmware applies in ``Core/Src/fft_processor.c``. After dB conversion
and per-spectrogram z-score the array is fed to a 2D-conv -> BiLSTM CRNN.

Inference on the Raspberry Pi receives those exact spectrogram tensors back —
the STM32 streams pre-FFTed magnitudes per axis (X, Y, Z), the Pi keeps X+Y,
applies the same dB + z-score, and runs this checkpoint.

Pass ``--paderborn-root`` to additionally pull the Paderborn KAt dataset
(32 bearings, 6 healthy + 26 damaged) into training. Paderborn is recorded
at 64 kHz on a single accelerometer; ``paderborn_dataset.py`` resamples to
25.6 kHz and duplicates the channel into both model input slots so the
samples have the same ``(2, T, bins)`` shape as XJTU. More bearings is the
durable fix for the cross-bearing generalisation ceiling — XJTU on its own
gives only 12 training bearings, which caps validation accuracy near the
trivial ``always healthy`` baseline.

Labels follow the run-to-failure ordering for XJTU: the first
``healthy_frac`` of files are ``healthy``, the last ``fault_frac`` are
``damaged`` regardless of fault element, and the ambiguous middle window is
excluded. Paderborn ships explicit per-bearing labels (``K00x`` healthy,
``KA*``/``KI*``/``KB*`` damaged) so its files are labelled directly.
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from tqdm import tqdm

from crnn_model import SpectrogramCRNN
from paderborn_dataset import (
    HEALTHY_BEARINGS as PADERBORN_HEALTHY_BEARINGS,
    PaderbornSegment,
    PaderbornSpectrogramDataset,
    scan_paderborn,
)
from spectrogram_features import (
    DATASET_SAMPLE_RATE_HZ,
    DEFAULT_TIME_FRAMES,
    MODEL_AXES,
    STM32_BINS,
    STM32_FFT_SIZE,
    STM32_SAMPLE_RATE_HZ,
    apply_specaugment,
    build_axis_spectrogram,
    make_periodic_hann,
    maybe_swap_channels,
    prepare_model_input,
)

CLASSES = ["healthy", "damaged"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# All 15 XJTU-SY bearings contribute to the binary task. The mapped value
# records each bearing's documented fault element for future reference but
# is not used during labelling.
BEARING_FAULTS: dict[str, str] = {
    "Bearing1_1": "outer_race",
    "Bearing1_2": "outer_race",
    "Bearing1_3": "outer_race",
    "Bearing1_4": "cage",
    "Bearing1_5": "mixed",
    "Bearing2_1": "inner_race",
    "Bearing2_2": "outer_race",
    "Bearing2_3": "cage",
    "Bearing2_4": "outer_race",
    "Bearing2_5": "outer_race",
    "Bearing3_1": "outer_race",
    "Bearing3_2": "mixed",
    "Bearing3_3": "inner_race",
    "Bearing3_4": "inner_race",
    "Bearing3_5": "outer_race",
}

SAMPLES_PER_FILE = 32768
NUM_AXES = len(MODEL_AXES)


@dataclass
class Segment:
    csv_path: Path
    start: int
    samples: int
    label: int
    bearing: str


class XJTUSpectrogramDataset(Dataset):
    """Reads a CSV slice and emits a ``(2, time_frames, bins)`` spectrogram tensor."""

    def __init__(
        self,
        segments: list[Segment],
        *,
        fft_size: int = STM32_FFT_SIZE,
        time_frames: int = DEFAULT_TIME_FRAMES,
        hop: int | None = None,
        train: bool = False,
        augment_kwargs: dict | None = None,
    ):
        self.segments = segments
        self.fft_size = fft_size
        self.time_frames = time_frames
        self.hop = hop if hop is not None else fft_size
        self.train = train
        self.augment_kwargs = augment_kwargs or {}
        self._hann = make_periodic_hann(fft_size)

    def __len__(self) -> int:
        return len(self.segments)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        seg = self.segments[idx]
        df = pd.read_csv(seg.csv_path, skiprows=1, header=None, dtype=np.float32)
        arr = df.to_numpy()[seg.start : seg.start + seg.samples]
        if arr.shape[0] < seg.samples:
            raise RuntimeError(
                f"{seg.csv_path}: needed {seg.samples} samples from offset "
                f"{seg.start}, got {arr.shape[0]}"
            )
        # arr is (samples, 2): horizontal -> X, vertical -> Y. Stack to (axes, samples).
        per_axis = arr.T.astype(np.float32)
        spectrograms = np.stack(
            [
                build_axis_spectrogram(
                    per_axis[i],
                    fft_size=self.fft_size,
                    time_frames=self.time_frames,
                    hop=self.hop,
                    hann=self._hann,
                )
                for i in range(NUM_AXES)
            ],
            axis=0,
        )
        x = prepare_model_input(spectrograms)
        if self.train:
            x = maybe_swap_channels(x)
            x = apply_specaugment(x, **self.augment_kwargs)
        return torch.from_numpy(x), seg.label


def scan_bearings(
    root: Path,
    *,
    samples_per_spectrogram: int,
    segment_stride: int,
    healthy_frac: float,
    fault_frac: float,
) -> list[Segment]:
    segments: list[Segment] = []
    bearing_dirs = sorted(
        p
        for cond in root.iterdir()
        if cond.is_dir() and not cond.name.startswith(".")
        for p in cond.iterdir()
        if p.is_dir() and p.name in BEARING_FAULTS
    )

    for bdir in bearing_dirs:
        csvs = sorted(bdir.glob("*.csv"), key=lambda p: int(p.stem))
        n = len(csvs)
        if n < 8:
            continue

        healthy_cut = int(n * healthy_frac)
        fault_cut = int(n * (1.0 - fault_frac))

        for i, csv in enumerate(csvs):
            if i < healthy_cut:
                label = CLASS_TO_IDX["healthy"]
            elif i >= fault_cut:
                label = CLASS_TO_IDX["damaged"]
            else:
                continue
            last_start = SAMPLES_PER_FILE - samples_per_spectrogram
            if last_start < 0:
                continue
            for start in range(0, last_start + 1, segment_stride):
                segments.append(
                    Segment(csv, start, samples_per_spectrogram, label, bdir.name)
                )

    return segments


def split_by_bearing(
    segments: list[Segment], val_bearings: set[str]
) -> tuple[list[Segment], list[Segment]]:
    train = [s for s in segments if s.bearing not in val_bearings]
    val = [s for s in segments if s.bearing in val_bearings]
    return train, val


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_n = 0
    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for x, y in tqdm(loader, leave=False, desc="train" if training else "eval"):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            total_n += x.size(0)
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_labels.append(y.cpu().numpy())

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    acc = (preds == labels).mean() if len(labels) else 0.0
    return total_loss / max(total_n, 1), float(acc), preds, labels


def class_weights(segments, num_classes: int) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for s in segments:
        counts[s.label] += 1
    counts = np.where(counts == 0, 1.0, counts)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


DEFAULT_PADERBORN_VAL_BEARINGS = ["K006", "KA22", "KI17", "KB27"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("XJTU-SY_Bearing_Datasets"))
    parser.add_argument(
        "--paderborn-root",
        type=Path,
        default=None,
        help="Optional Paderborn KAt dataset root (the directory that holds "
        "K001/, KA01/, ...). When set, Paderborn samples are concatenated "
        "with XJTU-SY samples for training and validation.",
    )
    parser.add_argument(
        "--paderborn-stride",
        type=int,
        default=None,
        help="Sample stride between consecutive Paderborn spectrograms inside "
        "one .mat file. Default: samples_per_spectrogram (no overlap).",
    )
    parser.add_argument("--fft-size", type=int, default=STM32_FFT_SIZE)
    parser.add_argument("--time-frames", type=int, default=DEFAULT_TIME_FRAMES)
    parser.add_argument(
        "--segment-stride",
        type=int,
        default=STM32_FFT_SIZE,
        help="Sample stride between consecutive XJTU spectrograms inside one "
        "CSV (default: fft_size, i.e. one fft window of slide).",
    )
    parser.add_argument("--healthy-frac", type=float, default=0.50)
    parser.add_argument("--fault-frac", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.1,
        help="Label-smoothing factor passed to CrossEntropyLoss (default 0.1).",
    )
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable SpecAugment + channel-swap augmentation at training time.",
    )
    parser.add_argument("--specaugment-time-masks", type=int, default=2)
    parser.add_argument("--specaugment-time-width", type=int, default=4)
    parser.add_argument("--specaugment-freq-masks", type=int, default=2)
    parser.add_argument("--specaugment-freq-width", type=int, default=24)
    parser.add_argument(
        "--val-bearings",
        nargs="+",
        default=[
            "Bearing1_4",
            "Bearing2_1",
            "Bearing3_5",
            *DEFAULT_PADERBORN_VAL_BEARINGS,
        ],
        help="Bearing names held out for validation across both XJTU and "
        "Paderborn (whole-bearing split to avoid leakage). Names not found "
        "in the active datasets are silently ignored.",
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("crnn_bearing.pt"))
    args = parser.parse_args()

    if args.fft_size & (args.fft_size - 1) != 0:
        parser.error("--fft-size must be a power of two")
    if args.time_frames <= 0:
        parser.error("--time-frames must be positive")
    if args.segment_stride <= 0:
        parser.error("--segment-stride must be positive")

    samples_per_spectrogram = args.fft_size * args.time_frames
    if samples_per_spectrogram > SAMPLES_PER_FILE:
        parser.error(
            f"fft_size * time_frames ({samples_per_spectrogram}) exceeds the "
            f"{SAMPLES_PER_FILE}-sample CSV length"
        )

    paderborn_stride = args.paderborn_stride or samples_per_spectrogram
    if paderborn_stride <= 0:
        parser.error("--paderborn-stride must be positive")

    set_seed(args.seed)
    device = pick_device()
    bins = args.fft_size // 2 + 1
    print(f"device: {device}")
    print(
        f"spectrogram recipe: fft_size={args.fft_size} bins={bins} "
        f"time_frames={args.time_frames} hop={args.fft_size} "
        f"sr_dataset={DATASET_SAMPLE_RATE_HZ:.1f}Hz "
        f"sr_stm32={STM32_SAMPLE_RATE_HZ:.1f}Hz"
    )

    segments = scan_bearings(
        args.data_root,
        samples_per_spectrogram=samples_per_spectrogram,
        segment_stride=args.segment_stride,
        healthy_frac=args.healthy_frac,
        fault_frac=args.fault_frac,
    )
    if not segments:
        raise SystemExit(f"No segments found under {args.data_root}")

    val_set = set(args.val_bearings)
    train_segs, val_segs = split_by_bearing(segments, val_set)
    if not val_segs:
        raise SystemExit(f"Validation bearings {val_set} produced no XJTU segments")

    paderborn_segments: list[PaderbornSegment] = []
    pb_train_segs: list[PaderbornSegment] = []
    pb_val_segs: list[PaderbornSegment] = []
    if args.paderborn_root is not None:
        if not args.paderborn_root.exists():
            parser.error(f"--paderborn-root does not exist: {args.paderborn_root}")
        paderborn_segments = scan_paderborn(
            args.paderborn_root,
            samples_per_spectrogram=samples_per_spectrogram,
            segment_stride=paderborn_stride,
        )
        if not paderborn_segments:
            raise SystemExit(f"No Paderborn segments found under {args.paderborn_root}")
        pb_train_segs = [s for s in paderborn_segments if s.bearing not in val_set]
        pb_val_segs = [s for s in paderborn_segments if s.bearing in val_set]

    combined_train = list(train_segs) + list(pb_train_segs)
    combined_val = list(val_segs) + list(pb_val_segs)

    print(
        f"XJTU segments: {len(segments)} (train {len(train_segs)} / val {len(val_segs)})"
    )
    if paderborn_segments:
        print(
            f"Paderborn segments: {len(paderborn_segments)} "
            f"(train {len(pb_train_segs)} / val {len(pb_val_segs)})"
        )

    def label_counts(segs) -> dict[str, int]:
        counts = {c: 0 for c in CLASSES}
        for s in segs:
            counts[CLASSES[s.label]] += 1
        return counts

    print(f"combined train labels: {label_counts(combined_train)}")
    print(f"combined val labels:   {label_counts(combined_val)}")

    augment_kwargs = {
        "time_masks": args.specaugment_time_masks,
        "time_width": args.specaugment_time_width,
        "freq_masks": args.specaugment_freq_masks,
        "freq_width": args.specaugment_freq_width,
    }
    train_flag = not args.no_augment

    xjtu_train_ds = XJTUSpectrogramDataset(
        train_segs,
        fft_size=args.fft_size,
        time_frames=args.time_frames,
        train=train_flag,
        augment_kwargs=augment_kwargs,
    )
    xjtu_val_ds = XJTUSpectrogramDataset(
        val_segs, fft_size=args.fft_size, time_frames=args.time_frames, train=False
    )
    if paderborn_segments:
        pb_train_ds = PaderbornSpectrogramDataset(
            pb_train_segs,
            fft_size=args.fft_size,
            time_frames=args.time_frames,
            train=train_flag,
            augment_kwargs=augment_kwargs,
        )
        pb_val_ds = PaderbornSpectrogramDataset(
            pb_val_segs,
            fft_size=args.fft_size,
            time_frames=args.time_frames,
            train=False,
        )
        train_dataset: Dataset = ConcatDataset([xjtu_train_ds, pb_train_ds])
        val_dataset: Dataset = ConcatDataset([xjtu_val_ds, pb_val_ds])
    else:
        train_dataset = xjtu_train_ds
        val_dataset = xjtu_val_ds

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = SpectrogramCRNN(num_classes=len(CLASSES)).to(device)
    weights = class_weights(combined_train, len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=weights, label_smoothing=args.label_smoothing
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    spectrogram_meta = {
        "fft_size": args.fft_size,
        "bins": bins,
        "time_frames": args.time_frames,
        "hop": args.fft_size,
        "axes": list(MODEL_AXES),
        "training_sample_rate_hz": float(DATASET_SAMPLE_RATE_HZ),
        "stm32_sample_rate_hz": float(STM32_SAMPLE_RATE_HZ),
    }

    best_val_acc = -math.inf
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc, val_preds, val_labels = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        print(
            f"epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": CLASSES,
                    "spectrogram": spectrogram_meta,
                    "args": vars(args)
                    | {
                        "data_root": str(args.data_root),
                        "checkpoint": str(args.checkpoint),
                    },
                    "val_acc": val_acc,
                },
                args.checkpoint,
            )
            print(f"  -> saved {args.checkpoint} (val_acc={val_acc:.4f})")

    print(f"\nbest val_acc: {best_val_acc:.4f}")
    print("\nfinal-epoch validation report:")
    print(classification_report(val_labels, val_preds, target_names=CLASSES, zero_division=0))
    print("confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(val_labels, val_preds, labels=list(range(len(CLASSES)))))


if __name__ == "__main__":
    main()
