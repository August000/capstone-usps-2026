"""Build spectrogram images from FFT magnitude frames."""

from __future__ import annotations

import math
import struct
import sys
import zlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import serial

try:
    from ..Serial.connection import DEFAULT_BAUD, open_uart, pick_port, print_serial_error, read_frame
except ImportError:
    from Serial.connection import DEFAULT_BAUD, open_uart, pick_port, print_serial_error, read_frame


AXIS_ORDER = ("X", "Y", "Z")


@dataclass(frozen=True)
class SpectrogramResult:
    """Files written by a spectrogram capture."""

    png_paths: dict[str, Path]
    npz_paths: dict[str, Path]
    frames_per_axis: dict[str, int]


def project_root() -> Path:
    """Return the capstone-usps repository root."""
    return Path(__file__).resolve().parents[2]


def save_spectrogram_png(
    magnitudes: np.ndarray,
    output_path: str | Path,
    *,
    dynamic_range_db: float = 70.0,
    skip_dc: bool = True,
    min_width: int = 900,
) -> Path:
    """Convert stacked FFT magnitudes into a color spectrogram PNG.

    magnitudes must be shaped as (time_frames, frequency_bins). The saved image
    uses time on the x-axis and frequency on the y-axis, with high frequencies
    at the top.
    """
    if dynamic_range_db <= 0:
        raise ValueError("dynamic_range_db must be greater than 0")

    data = np.asarray(magnitudes, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError("magnitudes must be a 2D array: frames x bins")
    if data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("magnitudes must not be empty")

    if skip_dc and data.shape[1] > 1:
        data = data[:, 1:]

    finite = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    db = 20.0 * np.log10(np.maximum(finite, np.finfo(np.float32).tiny))

    top_db = float(np.percentile(db, 99.5))
    bottom_db = top_db - dynamic_range_db
    image = np.clip((db - bottom_db) / dynamic_range_db, 0.0, 1.0)

    # Image rows are frequency bins, columns are time frames.
    image = np.flipud(image.T)
    rgb = _colorize(image)
    rgb = _upscale_width(rgb, min_width)

    output = Path(output_path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_png_rgb(output, rgb)
    return output


def capture_spectrogram(
    *,
    port: str | None = None,
    baud: int = DEFAULT_BAUD,
    frames: int = 30,
    axis: str | None = "X",
    output: str | Path | None = None,
    dynamic_range_db: float = 70.0,
    save_npz: bool = True,
    progress: bool = True,
) -> SpectrogramResult:
    """Read FFT frames from serial and save spectrogram PNGs in the repo root."""
    selected_port = pick_port(port)
    try:
        ser = open_uart(selected_port, baud)
    except serial.SerialException as e:
        print_serial_error("open", selected_port, e)
        raise

    try:
        return capture_spectrogram_from_stream(
            ser,
            frames=frames,
            axis=axis,
            output=output,
            dynamic_range_db=dynamic_range_db,
            save_npz=save_npz,
            progress=progress,
        )
    finally:
        ser.close()


def capture_spectrogram_from_stream(
    ser,
    *,
    frame_reader: Callable = read_frame,
    frames: int = 30,
    axis: str | None = "X",
    output: str | Path | None = None,
    dynamic_range_db: float = 70.0,
    save_npz: bool = True,
    progress: bool = True,
) -> SpectrogramResult:
    """Capture serial FFT frames and save one spectrogram per selected axis."""
    if frames <= 0:
        raise ValueError("frames must be greater than 0")

    target_axes = _normalize_axis_selection(axis)
    captured: dict[str, list[np.ndarray]] = {axis_name: [] for axis_name in target_axes}
    headers: dict[str, dict] = {}
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(
        "Capturing spectrogram frames "
        f"axis={','.join(target_axes)} frames={frames}. Ctrl-C to stop."
    )

    while not _capture_complete(captured, frames):
        try:
            hdr, magnitudes = frame_reader(ser)
        except (TimeoutError, ValueError) as e:
            print(f"[warn] {e}; resyncing", file=sys.stderr)
            continue

        axis_name = _axis_name(hdr)

        if axis_name not in captured:
            continue
        if len(captured[axis_name]) >= frames:
            continue

        captured[axis_name].append(np.asarray(magnitudes, dtype=np.float32).copy())
        headers.setdefault(axis_name, dict(hdr))

        if progress:
            print(
                f"[spectrogram] axis={axis_name} "
                f"{len(captured[axis_name])}/{frames} "
                f"fs={float(hdr['sample_rate_hz']):.0f}Hz "
                f"bins={int(hdr['bins'])}"
            )

    png_paths: dict[str, Path] = {}
    npz_paths: dict[str, Path] = {}
    multiple_axes = len(target_axes) > 1

    for axis_name in target_axes:
        matrix = np.vstack(captured[axis_name])
        hdr = headers[axis_name]
        png_path = _build_output_path(output, axis_name, timestamp, multiple_axes)
        png_paths[axis_name] = save_spectrogram_png(
            matrix,
            png_path,
            dynamic_range_db=dynamic_range_db,
        )

        if save_npz:
            npz_path = png_paths[axis_name].with_suffix(".npz")
            frequency_hz = np.linspace(
                0.0,
                float(hdr["sample_rate_hz"]) / 2.0,
                int(hdr["bins"]),
                dtype=np.float32,
            )
            np.savez(
                npz_path,
                magnitudes=matrix,
                frequency_hz=frequency_hz,
                sample_rate_hz=float(hdr["sample_rate_hz"]),
                fft_size=int(hdr["fft_size"]),
                axis=axis_name,
                fs_g=int(hdr["fs_g"]),
            )
            npz_paths[axis_name] = npz_path

        print(f"[spectrogram] saved {png_paths[axis_name]}")

    return SpectrogramResult(
        png_paths=png_paths,
        npz_paths=npz_paths,
        frames_per_axis={axis_name: len(values) for axis_name, values in captured.items()},
    )


def _normalize_axis_selection(axis: str | None) -> tuple[str, ...]:
    if axis is None:
        return AXIS_ORDER

    axis_name = str(axis).strip().upper()
    if axis_name == "ALL":
        return AXIS_ORDER
    if axis_name not in AXIS_ORDER:
        raise ValueError("axis must be X, Y, Z, all, or None")
    return (axis_name,)


def _axis_name(header: dict) -> str:
    name = str(header.get("axis_name", "")).upper()
    if name in AXIS_ORDER:
        return name

    axis_number = int(header.get("axis", -1))
    if 0 <= axis_number < len(AXIS_ORDER):
        return AXIS_ORDER[axis_number]
    return f"AXIS{axis_number}"


def _capture_complete(captured: dict[str, list[np.ndarray]], frames: int) -> bool:
    return all(len(values) >= frames for values in captured.values())


def _build_output_path(
    output: str | Path | None,
    axis_name: str,
    timestamp: str,
    multiple_axes: bool,
) -> Path:
    root = project_root()
    if output is None:
        return root / f"spectrogram_axis{axis_name}_{timestamp}.png"

    path = Path(output).expanduser()
    if not path.is_absolute():
        path = root / path

    if path.suffix.lower() == ".png":
        if multiple_axes:
            return path.with_name(f"{path.stem}_axis{axis_name}{path.suffix}")
        return path

    return path / f"spectrogram_axis{axis_name}_{timestamp}.png"


def _colorize(values: np.ndarray) -> np.ndarray:
    """Apply a compact black-blue-cyan-yellow-white color map."""
    stops = np.array(
        [
            [0, 0, 0],
            [18, 31, 112],
            [0, 145, 180],
            [250, 210, 70],
            [255, 255, 255],
        ],
        dtype=np.float32,
    )
    scaled = np.clip(values, 0.0, 1.0) * (len(stops) - 1)
    lower = np.floor(scaled).astype(np.int32)
    upper = np.minimum(lower + 1, len(stops) - 1)
    weight = scaled - lower
    rgb = stops[lower] * (1.0 - weight[..., None]) + stops[upper] * weight[..., None]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _upscale_width(rgb: np.ndarray, min_width: int) -> np.ndarray:
    if min_width <= 0 or rgb.shape[1] >= min_width:
        return rgb

    scale = int(math.ceil(min_width / rgb.shape[1]))
    return np.repeat(rgb, scale, axis=1)


def _write_png_rgb(path: Path, rgb: np.ndarray) -> None:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb image must have shape height x width x 3")

    height, width, _ = rgb.shape
    raw_rows = [b"\x00" + rgb[row].tobytes() for row in range(height)]
    compressed = zlib.compress(b"".join(raw_rows), level=9)

    with path.open("wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(_png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)))
        f.write(_png_chunk(b"IDAT", compressed))
        f.write(_png_chunk(b"IEND", b""))


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    checksum = zlib.crc32(kind + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)
