"""Paderborn KAt bearing dataset loader.

The Paderborn KAt set ships 32 bearings (6 healthy + 26 damaged) recorded at
64 kHz under four operating conditions (combinations of speed / load / radial
force). Each ``.mat`` file holds ~4 s of synchronously-sampled vibration plus
auxiliary channels; we only use ``vibration_1``.

Two adjustments make Paderborn samples slot into the same ``(2, T, bins)``
spectrogram tensors as XJTU-SY and the STM32:

  - **Sample rate**: resample 64 kHz -> 25.6 kHz (XJTU rate, very close to the
    STM32's 26.667 kHz). The model is bin-index based, so matching sample
    rates keeps a given bin pointing at roughly the same physical frequency
    across data sources.
  - **Channel count**: Paderborn records a single accelerometer; XJTU and the
    STM32 ship horizontal + vertical. We duplicate ``vibration_1`` into both
    model input channels. Combined with the channel-swap augmentation in
    ``train_bearing_crnn.py`` this is harmless for the binary task — the
    model just sees a degenerate 2-channel sample.

Bearings prefixed ``K`` are healthy, ``KA`` are outer-race damage (artificial
+ real lifetime tests), ``KI`` are inner-race damage, ``KB`` are combination
faults. For the binary classifier all non-``K`` bearings are ``damaged``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import resample_poly
from torch.utils.data import Dataset

from spectrogram_features import (
    DATASET_SAMPLE_RATE_HZ,
    DEFAULT_TIME_FRAMES,
    STM32_FFT_SIZE,
    apply_specaugment,
    build_axis_spectrogram,
    make_periodic_hann,
    maybe_swap_channels,
    prepare_model_input,
)

PADERBORN_SAMPLE_RATE_HZ = 64_000.0
TARGET_SAMPLE_RATE_HZ = float(DATASET_SAMPLE_RATE_HZ)  # 25600.0

HEALTHY_BEARINGS = frozenset({"K001", "K002", "K003", "K004", "K005", "K006"})

# Paderborn ships one .mat file in this dataset that scipy.io.loadmat cannot
# parse (it raises ``TypeError: Expecting matrix here`` mid-struct, even
# though ``file(1)`` reports a valid MATLAB v5 header). Skip it.
KNOWN_BAD_FILES = frozenset({
    "KA08/N15_M01_F10_KA08_2.mat",
})

CLASS_HEALTHY = 0
CLASS_DAMAGED = 1


@dataclass
class PaderbornSegment:
    mat_path: Path
    start: int
    samples: int
    label: int
    bearing: str


def _bearing_label(bearing_id: str) -> int:
    return CLASS_HEALTHY if bearing_id in HEALTHY_BEARINGS else CLASS_DAMAGED


def _resample_factors(
    src_hz: float = PADERBORN_SAMPLE_RATE_HZ,
    dst_hz: float = TARGET_SAMPLE_RATE_HZ,
) -> tuple[int, int]:
    """Return (up, down) for ``scipy.signal.resample_poly``.

    64000 -> 25600 reduces by 5/2 after dividing both by 12800.
    """
    from math import gcd

    src = int(round(src_hz))
    dst = int(round(dst_hz))
    g = gcd(src, dst)
    return dst // g, src // g


def load_vibration(mat_path: Path) -> np.ndarray:
    """Return the resampled ``vibration_1`` time series at ``TARGET_SAMPLE_RATE_HZ``."""
    raw = loadmat(str(mat_path), squeeze_me=False, struct_as_record=False)
    payload = raw[next(k for k in raw.keys() if not k.startswith("__"))][0, 0]
    Y = payload.Y[0]
    vib = None
    for ch in Y:
        name = str(ch.Name[0]) if hasattr(ch.Name, "__len__") and len(ch.Name) else ""
        if name == "vibration_1":
            vib = np.asarray(ch.Data, dtype=np.float32).ravel()
            break
    if vib is None:
        raise RuntimeError(f"{mat_path}: no 'vibration_1' channel")
    up, down = _resample_factors()
    resampled = resample_poly(vib, up=up, down=down).astype(np.float32)
    return resampled


def scan_paderborn(
    root: Path,
    *,
    samples_per_spectrogram: int,
    segment_stride: int,
    skip_bearings: set[str] | None = None,
) -> list[PaderbornSegment]:
    """Walk the Paderborn root directory and return segment descriptors.

    ``segment_stride`` is in *resampled* samples (target sample rate). Each
    .mat file produces ~4 s of resampled signal (~102 k samples at 25.6 kHz),
    enough for many non-overlapping spectrograms.
    """
    skip_bearings = skip_bearings or set()
    segments: list[PaderbornSegment] = []
    if not root.exists():
        return segments

    bearing_dirs = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    # Estimate samples-per-file once so we don't have to load each .mat just to scan.
    # 4 s at 64 kHz -> at 25.6 kHz: 4 * 25600 = 102400 samples (the actual count
    # is slightly larger because Paderborn files run a bit over 4 s).
    estimated_samples = int(round(4.0 * TARGET_SAMPLE_RATE_HZ))

    for bdir in bearing_dirs:
        if bdir.name in skip_bearings:
            continue
        if bdir.name not in HEALTHY_BEARINGS and not (
            bdir.name.startswith("KA")
            or bdir.name.startswith("KB")
            or bdir.name.startswith("KI")
        ):
            continue
        label = _bearing_label(bdir.name)
        mat_files = sorted(bdir.glob("*.mat"))
        if not mat_files:
            continue
        for mat in mat_files:
            relative = f"{bdir.name}/{mat.name}"
            if relative in KNOWN_BAD_FILES:
                continue
            last_start = estimated_samples - samples_per_spectrogram
            if last_start < 0:
                continue
            for start in range(0, last_start + 1, segment_stride):
                segments.append(
                    PaderbornSegment(mat, start, samples_per_spectrogram, label, bdir.name)
                )
    return segments


class PaderbornSpectrogramDataset(Dataset):
    """Yield ``(2, T, bins)`` spectrograms from Paderborn ``.mat`` files."""

    def __init__(
        self,
        segments: list[PaderbornSegment],
        *,
        fft_size: int = STM32_FFT_SIZE,
        time_frames: int = DEFAULT_TIME_FRAMES,
        hop: int | None = None,
        train: bool = False,
        augment_kwargs: dict | None = None,
        channel_jitter_db: float = 0.5,
    ):
        self.segments = segments
        self.fft_size = fft_size
        self.time_frames = time_frames
        self.hop = hop if hop is not None else fft_size
        self.train = train
        self.augment_kwargs = augment_kwargs or {}
        # Paderborn samples have identical X/Y channels (single accelerometer
        # duplicated). At training time we add a tiny independent perturbation
        # to each channel so the model cannot use "channels are exactly equal"
        # as a free shortcut for "this is a Paderborn sample". The jitter is
        # in z-score units after dB normalization, so 0.5 -> ~0.5 stddev.
        self.channel_jitter_db = float(channel_jitter_db)
        self._hann = make_periodic_hann(fft_size)
        # Tiny LRU cache keyed on path to avoid repeatedly resampling the same
        # file when multiple segments share it.
        self._cache: dict[Path, np.ndarray] = {}
        self._cache_order: list[Path] = []
        self._cache_max = 32

    def __len__(self) -> int:
        return len(self.segments)

    def _get_signal(self, path: Path) -> np.ndarray:
        cached = self._cache.get(path)
        if cached is not None:
            return cached
        signal = load_vibration(path)
        self._cache[path] = signal
        self._cache_order.append(path)
        if len(self._cache_order) > self._cache_max:
            evicted = self._cache_order.pop(0)
            self._cache.pop(evicted, None)
        return signal

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        seg = self.segments[idx]
        signal = self._get_signal(seg.mat_path)
        end = seg.start + seg.samples
        if end > signal.shape[0]:
            # Some Paderborn files are slightly under 4 s after resample; fall
            # back to the last valid window in that file.
            seg = PaderbornSegment(
                seg.mat_path,
                max(0, signal.shape[0] - seg.samples),
                seg.samples,
                seg.label,
                seg.bearing,
            )
            end = seg.start + seg.samples
        slab = signal[seg.start:end]
        spec = build_axis_spectrogram(
            slab,
            fft_size=self.fft_size,
            time_frames=self.time_frames,
            hop=self.hop,
            hann=self._hann,
        )
        # Duplicate the single accelerometer channel into both model input
        # axes so Paderborn samples have the same (2, T, bins) shape XJTU
        # produces.
        spectrograms = np.stack([spec, spec], axis=0)
        x = prepare_model_input(spectrograms)
        if self.train:
            if self.channel_jitter_db > 0.0:
                rng = np.random.default_rng()
                jitter = rng.normal(
                    0.0, self.channel_jitter_db, size=x.shape
                ).astype(np.float32)
                x = x + jitter
            x = maybe_swap_channels(x)
            x = apply_specaugment(x, **self.augment_kwargs)
        return torch.from_numpy(x), seg.label
