"""Stream STM32 FFT frames into the trained CRNN and emit fault predictions.

The STM32 emits one ``FFT4`` frame per axis (X, Y, Z) per capture cycle. Each
frame already contains the magnitude spectrum of a Hann-windowed, DC-removed
``FFT_SIZE`` sample window — the exact same recipe ``Training`` reproduces on
the XJTU-SY CSVs. Inference therefore boils down to:

  1. Group incoming frames into ``{X, Y, Z}`` cycles (one per ``frame_sequence``).
  2. Buffer complete cycles so InfluxDB rows can include model output.
  3. Push X and Y magnitudes into rolling per-axis buffers.
  4. Once each buffer holds ``time_frames`` rows, build a
     ``(2, time_frames, bins)`` tensor, apply the same dB + z-score that
     training used, and run the CRNN.

Z is captured + persisted but ignored by the model: the XJTU-SY dataset only
contains horizontal/vertical accelerometer axes, so the classifier was trained
on two axes only.
"""

from __future__ import annotations

import argparse
import inspect
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import serial
import torch

try:
    from ..Serial.connection import (
        DEFAULT_BAUD,
        AXIS_ORDER,
        open_uart,
        pick_port,
        print_serial_error,
        read_frame,
        validate_uart_baud,
    )
except ImportError:
    from Serial.connection import (
        DEFAULT_BAUD,
        AXIS_ORDER,
        open_uart,
        pick_port,
        print_serial_error,
        read_frame,
        validate_uart_baud,
    )

try:
    from .crnn_model import SpectrogramCRNN
    from .spectrogram_features import (
        MODEL_AXES,
        STM32_BINS,
        STM32_FFT_SIZE,
        prepare_model_input,
    )
except ImportError:
    from crnn_model import SpectrogramCRNN
    from spectrogram_features import (
        MODEL_AXES,
        STM32_BINS,
        STM32_FFT_SIZE,
        prepare_model_input,
    )

DEFAULT_CHECKPOINT_PATH = Path(__file__).with_name("crnn_bearing.pt")
PredictionCallback = Callable[["Prediction"], None]


@dataclass(frozen=True)
class Prediction:
    label: str
    label_index: int
    probabilities: dict[str, float]
    frame_sequence: int | None
    timestamp_s: float
    board_id: str | None


InfluxWriter = Callable[[dict, np.ndarray, str, Prediction | None], None]


@dataclass(frozen=True)
class _PendingCycle:
    cycle_count: int
    frames: dict[str, np.ndarray]
    headers: dict[str, dict]


def _writer_accepts_prediction(writer: Callable[..., None]) -> bool:
    try:
        sig = inspect.signature(writer)
    except (TypeError, ValueError):
        return True

    params = list(sig.parameters.values())
    if any(param.kind == inspect.Parameter.VAR_POSITIONAL for param in params):
        return True

    positional = [
        param
        for param in params
        if param.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) >= 4


def _write_cycle_to_influx(
    *,
    influx_writer: Callable[..., None],
    cycle_frames: dict[str, np.ndarray],
    cycle_headers: dict[str, dict],
    prediction: Prediction | None,
    accepts_prediction: bool,
) -> None:
    for axis_name, frame in cycle_frames.items():
        try:
            if accepts_prediction:
                influx_writer(cycle_headers[axis_name], frame, axis_name, prediction)
            else:
                influx_writer(cycle_headers[axis_name], frame, axis_name)
        except Exception as e:  # noqa: BLE001
            print(
                f"[warn] influx write failed for axis {axis_name}: {e}",
                file=sys.stderr,
            )


def _write_pending_cycles(
    *,
    influx_writer: Callable[..., None],
    pending_cycles: deque[_PendingCycle],
    prediction: Prediction | None,
    classified_window_start: int | None,
    classified_window_end: int | None,
    accepts_prediction: bool,
) -> None:
    while pending_cycles:
        pending = pending_cycles[0]
        if (
            classified_window_start is not None
            and pending.cycle_count < classified_window_start
        ):
            cycle_prediction = None
        elif (
            classified_window_end is not None
            and pending.cycle_count <= classified_window_end
        ):
            cycle_prediction = prediction
        elif classified_window_start is None and classified_window_end is None:
            cycle_prediction = prediction
        else:
            break

        _write_cycle_to_influx(
            influx_writer=influx_writer,
            cycle_frames=pending.frames,
            cycle_headers=pending.headers,
            prediction=cycle_prediction,
            accepts_prediction=accepts_prediction,
        )
        pending_cycles.popleft()


class BearingFaultClassifier:
    """Loads a checkpoint and runs the trained CRNN on STM32 FFT magnitudes."""

    def __init__(self, checkpoint_path: str | Path, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(
            Path(checkpoint_path).expanduser(),
            map_location=self.device,
            weights_only=False,
        )
        if "model_state" not in ckpt or "spectrogram" not in ckpt:
            raise ValueError(
                f"checkpoint {checkpoint_path} is not a SpectrogramCRNN checkpoint "
                "(missing model_state/spectrogram metadata)"
            )

        self.classes: list[str] = list(ckpt.get("classes") or [])
        if not self.classes:
            raise ValueError("checkpoint does not list class names")

        meta: dict = ckpt["spectrogram"]
        self.fft_size = int(meta.get("fft_size", STM32_FFT_SIZE))
        self.bins = int(meta.get("bins", STM32_BINS))
        self.time_frames = int(meta["time_frames"])
        self.axes: tuple[str, ...] = tuple(meta.get("axes", MODEL_AXES))
        self.training_sample_rate_hz = float(meta.get("training_sample_rate_hz", 0.0))
        self.stm32_sample_rate_hz = float(meta.get("stm32_sample_rate_hz", 0.0))

        self.model = SpectrogramCRNN(
            in_channels=len(self.axes),
            num_classes=len(self.classes),
        )
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.model.to(self.device)

    def expects_frame(self, header: dict) -> tuple[bool, str | None]:
        """Return (matches, reason) describing whether ``header`` matches training."""
        actual_fft = int(header.get("fft_size", -1))
        if actual_fft != self.fft_size:
            return False, f"fft_size {actual_fft} != expected {self.fft_size}"
        actual_bins = int(header.get("bins", -1))
        if actual_bins != self.bins:
            return False, f"bins {actual_bins} != expected {self.bins}"
        return True, None

    @torch.no_grad()
    def predict(
        self,
        magnitudes_per_axis: np.ndarray,
        *,
        frame_sequence: int | None = None,
        board_id: str | None = None,
    ) -> Prediction:
        if magnitudes_per_axis.shape != (len(self.axes), self.time_frames, self.bins):
            raise ValueError(
                f"expected shape ({len(self.axes)}, {self.time_frames}, {self.bins}); "
                f"got {magnitudes_per_axis.shape}"
            )
        prepared = prepare_model_input(magnitudes_per_axis)
        tensor = torch.from_numpy(prepared).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        idx = int(np.argmax(probs))
        return Prediction(
            label=self.classes[idx],
            label_index=idx,
            probabilities={c: float(probs[i]) for i, c in enumerate(self.classes)},
            frame_sequence=frame_sequence,
            timestamp_s=time.time(),
            board_id=board_id,
        )


class _CycleAssembler:
    """Group incoming per-axis FFT frames into complete X/Y/Z cycles."""

    def __init__(self, expected_axes: Iterable[str] = AXIS_ORDER):
        self.expected = tuple(expected_axes)
        self._reset()

    def _reset(self) -> None:
        self.frames: dict[str, np.ndarray] = {}
        self.headers: dict[str, dict] = {}
        self.frame_sequence: int | None = None

    def feed(
        self, header: dict, magnitudes: np.ndarray
    ) -> tuple[dict[str, np.ndarray], dict[str, dict]] | None:
        axis = str(header.get("axis_name", "")).upper()
        if axis not in self.expected:
            return None
        seq = header.get("frame_sequence")
        # Restart the cycle if the sequence number jumps mid-cycle.
        if self.frame_sequence is not None and seq != self.frame_sequence:
            self._reset()
        self.frame_sequence = seq
        self.frames[axis] = np.asarray(magnitudes, dtype=np.float32).copy()
        self.headers[axis] = dict(header)

        if all(name in self.frames for name in self.expected):
            cycle_frames = dict(self.frames)
            cycle_headers = dict(self.headers)
            self._reset()
            return cycle_frames, cycle_headers
        return None


def inference_stream(
    *,
    classifier: BearingFaultClassifier,
    port: str | None = None,
    baud: int = DEFAULT_BAUD,
    influx_writer: InfluxWriter | None = None,
    on_prediction: PredictionCallback | None = None,
    hop: int | None = None,
    expected_axes: tuple[str, ...] = AXIS_ORDER,
    progress: bool = True,
) -> int:
    """Read STM32 FFT cycles forever, classify on X+Y, and persist all axes.

    ``hop`` controls how many fresh cycles are accumulated between predictions.
    ``hop = time_frames`` reproduces training's non-overlapping windowing
    (one prediction per ``time_frames`` cycles); ``hop = 1`` produces one
    prediction per cycle once the buffer is initially full. Default is
    ``time_frames``. If the Influx writer supports prediction metadata, FFT
    rows are written after the relevant prediction is available so each stored
    frame includes classification fields.
    """
    selected_port = pick_port(port)
    validate_uart_baud(baud)
    try:
        ser = open_uart(selected_port, baud)
    except serial.SerialException as e:
        print_serial_error("open", selected_port, e)
        return 2

    hop = classifier.time_frames if hop is None else hop
    if hop <= 0:
        raise ValueError("hop must be positive")

    model_axes = tuple(classifier.axes)
    buffers: dict[str, deque[np.ndarray]] = {
        axis: deque(maxlen=classifier.time_frames) for axis in model_axes
    }
    assembler = _CycleAssembler(expected_axes)
    cycles_since_predict = 0
    cycle_count = 0
    warned_mismatch = False
    pending_cycles: deque[_PendingCycle] = deque()
    influx_accepts_prediction = (
        _writer_accepts_prediction(influx_writer) if influx_writer is not None else False
    )

    try:
        while True:
            try:
                hdr, mag = read_frame(ser)
            except (TimeoutError, ValueError) as e:
                print(f"[warn] {e}; resyncing", file=sys.stderr)
                continue
            except serial.SerialException as e:
                print_serial_error("read from", selected_port, e)
                return 2

            hdr = dict(hdr)
            hdr["captured_at_ns"] = time.time_ns()
            ok, reason = classifier.expects_frame(hdr)
            if not ok:
                if not warned_mismatch:
                    print(
                        f"[error] STM32 frame layout differs from training: {reason}. "
                        "Reflash the STM32 with matching FFT_SIZE or retrain.",
                        file=sys.stderr,
                    )
                    warned_mismatch = True
                continue

            assembled = assembler.feed(hdr, mag)
            if assembled is None:
                continue

            cycle_frames, cycle_headers = assembled
            cycle_count += 1
            if influx_writer is not None:
                if influx_accepts_prediction:
                    pending_cycles.append(
                        _PendingCycle(
                            cycle_count=cycle_count,
                            frames=cycle_frames,
                            headers=cycle_headers,
                        )
                    )
                else:
                    _write_cycle_to_influx(
                        influx_writer=influx_writer,
                        cycle_frames=cycle_frames,
                        cycle_headers=cycle_headers,
                        prediction=None,
                        accepts_prediction=False,
                    )

            for axis_name in model_axes:
                if axis_name not in cycle_frames:
                    continue
                buffers[axis_name].append(cycle_frames[axis_name])

            ready = all(len(buffers[axis]) == classifier.time_frames for axis in model_axes)
            if not ready:
                continue
            cycles_since_predict += 1
            if cycles_since_predict < hop:
                continue
            cycles_since_predict = 0

            stacked = np.stack(
                [np.asarray(buffers[axis], dtype=np.float32) for axis in model_axes],
                axis=0,
            )
            ref_header = next(iter(cycle_headers.values()))
            prediction = classifier.predict(
                stacked,
                frame_sequence=ref_header.get("frame_sequence"),
                board_id=ref_header.get("board_id"),
            )
            if progress:
                top = sorted(
                    prediction.probabilities.items(), key=lambda kv: kv[1], reverse=True
                )
                top_str = ", ".join(f"{c}={p:.2f}" for c, p in top)
                print(
                    f"[predict cycle={cycle_count}] {prediction.label} "
                    f"(seq={prediction.frame_sequence}) {top_str}"
                )
            if on_prediction is not None:
                on_prediction(prediction)
            if influx_writer is not None and influx_accepts_prediction:
                window_start = cycle_count - classifier.time_frames + 1
                _write_pending_cycles(
                    influx_writer=influx_writer,
                    pending_cycles=pending_cycles,
                    prediction=prediction,
                    classified_window_start=window_start,
                    classified_window_end=cycle_count,
                    accepts_prediction=True,
                )
    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        if influx_writer is not None:
            if influx_accepts_prediction and pending_cycles:
                _write_pending_cycles(
                    influx_writer=influx_writer,
                    pending_cycles=pending_cycles,
                    prediction=None,
                    classified_window_start=None,
                    classified_window_end=None,
                    accepts_prediction=True,
                )
            flush = getattr(influx_writer, "flush", None)
            if callable(flush):
                try:
                    flush()
                except Exception as e:  # noqa: BLE001
                    print(f"[warn] influx flush failed: {e}", file=sys.stderr)
        ser.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Stream STM32 FFT frames through the trained CRNN classifier.",
    )
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help=f"CRNN checkpoint path (default: {DEFAULT_CHECKPOINT_PATH})",
    )
    ap.add_argument("--port", default=None)
    ap.add_argument("--baud", default=DEFAULT_BAUD, type=int)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    ap.add_argument(
        "--hop",
        default=None,
        type=int,
        help="Cycles between successive predictions; defaults to checkpoint time_frames.",
    )
    ap.add_argument(
        "--influx-url",
        default=None,
        help="Optional InfluxDB URL; enables persisting all 3 axes.",
    )
    ap.add_argument("--influx-token", default=None)
    ap.add_argument("--influx-org", default=None)
    ap.add_argument("--influx-bucket", default=None)
    ap.add_argument("--no-progress", action="store_true")
    args = ap.parse_args()

    classifier = BearingFaultClassifier(args.checkpoint, device=args.device)
    print(
        f"Loaded {args.checkpoint}: classes={classifier.classes} "
        f"axes={classifier.axes} time_frames={classifier.time_frames} "
        f"bins={classifier.bins}"
    )

    influx_writer: InfluxWriter | None = None
    if args.influx_url:
        try:
            from .influx_writer import build_influx_writer  # type: ignore
        except ImportError:
            from influx_writer import build_influx_writer  # type: ignore
        if not (args.influx_token and args.influx_org and args.influx_bucket):
            ap.error(
                "--influx-url also requires --influx-token, --influx-org, "
                "--influx-bucket"
            )
        influx_writer = build_influx_writer(
            url=args.influx_url,
            token=args.influx_token,
            org=args.influx_org,
            bucket=args.influx_bucket,
        )

    return inference_stream(
        classifier=classifier,
        port=args.port,
        baud=args.baud,
        influx_writer=influx_writer,
        hop=args.hop,
        progress=not args.no_progress,
    )


if __name__ == "__main__":
    sys.exit(main())
