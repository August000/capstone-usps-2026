"""Run the packaged bearing classifier on FFT frames already stored in InfluxDB.

The Grafana "top magnitude" query is good for inspection, but it cannot feed
the CRNN directly because the model needs a complete ordered window:

    axes X/Y x time_frames x 513 FFT bins

This module queries recent ``fft_magnitude`` rows, reconstructs the latest
complete X/Y window for one board slot, and prints the model prediction. It can
also write one ``fft_classification`` point back to InfluxDB for Grafana panels.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    from .inference import DEFAULT_CHECKPOINT_PATH, BearingFaultClassifier, Prediction
except ImportError:
    from inference import DEFAULT_CHECKPOINT_PATH, BearingFaultClassifier, Prediction


DEFAULT_INFLUX_URL = "http://127.0.0.1:8181"
DEFAULT_INFLUX_DATABASE = "capstone-usps"
DEFAULT_MEASUREMENT = "fft_magnitude"
DEFAULT_CLASSIFICATION_MEASUREMENT = "fft_classification"


@dataclass(frozen=True)
class _Frame:
    axis: str
    frame_sequence: int
    time_value: str
    board_id: str
    fft_size: int
    sample_rate_hz: float
    magnitudes: np.ndarray


@dataclass(frozen=True)
class InfluxWindow:
    board_slot: str
    board_id: str
    axes: tuple[str, ...]
    frame_sequences: tuple[int, ...]
    start_time: str
    end_time: str
    fft_size: int
    sample_rate_hz: float
    magnitudes: np.ndarray


def _safe_identifier(name: str) -> str:
    """Return a SQL identifier after rejecting anything surprising."""
    if not name or not all(ch.isalnum() or ch == "_" for ch in name):
        raise ValueError(f"unsafe SQL identifier: {name!r}")
    return name


def _sql_string(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def query_influx_sql(
    *,
    url: str,
    token: str,
    database: str,
    query: str,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    """Run an InfluxDB 3 SQL query and return JSON rows."""
    if not token:
        raise ValueError("missing InfluxDB token")
    endpoint = urllib.parse.urljoin(url.rstrip("/") + "/", "api/v3/query_sql")
    params = urllib.parse.urlencode(
        {
            "db": database,
            "q": query,
            "format": "json",
        }
    )
    request = urllib.request.Request(
        endpoint + "?" + params,
        headers={"Authorization": f"Bearer {token}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"InfluxDB query failed: HTTP {e.code}: {body}") from e
    rows = json.loads(payload)
    if not isinstance(rows, list):
        raise RuntimeError(f"unexpected InfluxDB response: {payload[:200]}")
    return rows


def build_recent_fft_query(
    *,
    measurement: str,
    board_slot: str,
    axes: Iterable[str],
    recent_rows: int,
    require_validation: bool = True,
) -> str:
    """Build the SQL query used to fetch enough rows to reconstruct a window."""
    table = _safe_identifier(measurement)
    axis_values = ", ".join(_sql_string(axis.upper()) for axis in axes)
    where = [
        f"board_slot = {_sql_string(board_slot)}",
        f"axis IN ({axis_values})",
    ]
    if require_validation:
        where.append("validation_passed = true")
    return (
        "SELECT time, board_slot, board_id, axis, bin, magnitude, fft_size, "
        "sample_rate_hz, frame_sequence "
        f"FROM {table} "
        f"WHERE {' AND '.join(where)} "
        f"ORDER BY time DESC LIMIT {int(recent_rows)}"
    )


def assemble_latest_window(
    rows: Iterable[dict[str, Any]],
    *,
    board_slot: str,
    axes: tuple[str, ...],
    time_frames: int,
    bins: int,
) -> InfluxWindow:
    """Reconstruct the latest complete model window from per-bin SQL rows."""
    grouped: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in rows:
        axis = str(row.get("axis", "")).upper()
        if axis not in axes:
            continue
        try:
            sequence = int(row["frame_sequence"])
            bin_index = int(row["bin"])
            magnitude = float(row["magnitude"])
        except (KeyError, TypeError, ValueError):
            continue
        if not 0 <= bin_index < bins:
            continue

        time_value = str(row.get("time", ""))
        key = (axis, sequence, time_value)
        group = grouped.setdefault(
            key,
            {
                "axis": axis,
                "frame_sequence": sequence,
                "time": time_value,
                "board_id": str(row.get("board_id") or "unknown"),
                "fft_size": int(row.get("fft_size") or (2 * (bins - 1))),
                "sample_rate_hz": float(row.get("sample_rate_hz") or 0.0),
                "bins": {},
            },
        )
        group["bins"][bin_index] = magnitude

    latest_frames: dict[tuple[int, str], _Frame] = {}
    for group in grouped.values():
        bin_map = group["bins"]
        if len(bin_map) < bins:
            continue
        magnitudes = np.empty(bins, dtype=np.float32)
        try:
            for index in range(bins):
                magnitudes[index] = float(bin_map[index])
        except KeyError:
            continue

        frame = _Frame(
            axis=str(group["axis"]),
            frame_sequence=int(group["frame_sequence"]),
            time_value=str(group["time"]),
            board_id=str(group["board_id"]),
            fft_size=int(group["fft_size"]),
            sample_rate_hz=float(group["sample_rate_hz"]),
            magnitudes=magnitudes,
        )
        frame_key = (frame.frame_sequence, frame.axis)
        previous = latest_frames.get(frame_key)
        if previous is None or frame.time_value > previous.time_value:
            latest_frames[frame_key] = frame

    cycles: list[tuple[str, int, dict[str, _Frame]]] = []
    sequences = {sequence for sequence, _axis in latest_frames}
    for sequence in sequences:
        frames = {
            axis: latest_frames[(sequence, axis)]
            for axis in axes
            if (sequence, axis) in latest_frames
        }
        if len(frames) != len(axes):
            continue
        cycle_time = max(frame.time_value for frame in frames.values())
        cycles.append((cycle_time, sequence, frames))

    cycles.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected = cycles[:time_frames]
    if len(selected) < time_frames:
        raise ValueError(
            f"need {time_frames} complete X/Y FFT frames for board_slot={board_slot}; "
            f"found {len(selected)}"
        )
    selected.sort(key=lambda item: (item[0], item[1]))

    magnitudes = np.stack(
        [
            np.stack([frames[axis].magnitudes for _time, _seq, frames in selected])
            for axis in axes
        ]
    ).astype(np.float32)

    first_frames = selected[0][2]
    last_frames = selected[-1][2]
    board_id = last_frames[axes[0]].board_id
    return InfluxWindow(
        board_slot=str(board_slot),
        board_id=board_id,
        axes=axes,
        frame_sequences=tuple(sequence for _time, sequence, _frames in selected),
        start_time=min(frame.time_value for frame in first_frames.values()),
        end_time=max(frame.time_value for frame in last_frames.values()),
        fft_size=last_frames[axes[0]].fft_size,
        sample_rate_hz=last_frames[axes[0]].sample_rate_hz,
        magnitudes=magnitudes,
    )


def write_classification_point(
    *,
    url: str,
    token: str,
    database: str,
    measurement: str,
    prediction: Prediction,
    window: InfluxWindow,
) -> None:
    """Write one classification point for Grafana."""
    try:
        from influxdb_client import InfluxDBClient, Point, WritePrecision
        from influxdb_client.client.write_api import SYNCHRONOUS
    except ImportError as e:
        raise SystemExit("Install influxdb-client to write classification results") from e

    probabilities = prediction.probabilities or {}
    confidence = max(probabilities.values()) if probabilities else 0.0
    point = (
        Point(measurement)
        .tag("board_slot", window.board_slot)
        .tag("board_id", window.board_id)
        .tag("classification", prediction.label)
        .field("classification_label", prediction.label)
        .field("classification_index", int(prediction.label_index))
        .field("classification_confidence", float(confidence))
        .field("classification_probabilities", json.dumps(probabilities, sort_keys=True))
        .field("frame_sequence", -1 if prediction.frame_sequence is None else int(prediction.frame_sequence))
        .field("window_frames", int(window.magnitudes.shape[1]))
        .field("window_start_time", window.start_time)
        .field("window_end_time", window.end_time)
        .field("fft_size", int(window.fft_size))
        .field("sample_rate_hz", float(window.sample_rate_hz))
        .time(time.time_ns(), WritePrecision.NS)
    )
    client = InfluxDBClient(url=url, token=token, org="ignored")
    try:
        client.write_api(write_options=SYNCHRONOUS).write(
            bucket=database,
            org="ignored",
            record=point,
        )
    finally:
        client.close()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Classify recent fft_magnitude rows from InfluxDB 3.",
    )
    ap.add_argument("--influx-url", default=os.getenv("INFLUX_URL", DEFAULT_INFLUX_URL))
    ap.add_argument(
        "--influx-database",
        "--influx-bucket",
        dest="influx_database",
        default=os.getenv("INFLUX_DATABASE", os.getenv("INFLUX_BUCKET", DEFAULT_INFLUX_DATABASE)),
    )
    ap.add_argument("--influx-token", default=os.getenv("INFLUX_TOKEN"))
    ap.add_argument("--measurement", default=DEFAULT_MEASUREMENT)
    ap.add_argument("--board-slot", default="0")
    ap.add_argument("--recent-rows", default=100000, type=int)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    ap.add_argument(
        "--include-unvalidated",
        action="store_true",
        help="Use rows even if validation_passed is false or absent",
    )
    ap.add_argument(
        "--write-result",
        action="store_true",
        help="Write one fft_classification point back to InfluxDB",
    )
    ap.add_argument(
        "--classification-measurement",
        default=DEFAULT_CLASSIFICATION_MEASUREMENT,
    )
    args = ap.parse_args()

    classifier = BearingFaultClassifier(args.checkpoint, device=args.device)
    axes = tuple(str(axis).upper() for axis in classifier.axes)
    query = build_recent_fft_query(
        measurement=args.measurement,
        board_slot=str(args.board_slot),
        axes=axes,
        recent_rows=args.recent_rows,
        require_validation=not args.include_unvalidated,
    )
    rows = query_influx_sql(
        url=args.influx_url,
        token=args.influx_token or "",
        database=args.influx_database,
        query=query,
    )
    window = assemble_latest_window(
        rows,
        board_slot=str(args.board_slot),
        axes=axes,
        time_frames=classifier.time_frames,
        bins=classifier.bins,
    )
    prediction = classifier.predict(
        window.magnitudes,
        frame_sequence=window.frame_sequences[-1],
        board_id=window.board_id,
    )
    probabilities = sorted(
        prediction.probabilities.items(),
        key=lambda item: item[1],
        reverse=True,
    )
    top = probabilities[0] if probabilities else (prediction.label, 0.0)
    probs_text = ", ".join(f"{label}={prob:.3f}" for label, prob in probabilities)
    print(
        f"[classify] board=slot{window.board_slot}:{window.board_id} "
        f"window={len(window.frame_sequences)} frames "
        f"seq={window.frame_sequences[0]}..{window.frame_sequences[-1]} "
        f"time={window.start_time}..{window.end_time}"
    )
    print(
        f"[predict] {prediction.label} confidence={top[1]:.3f} "
        f"({probs_text})"
    )

    if args.write_result:
        write_classification_point(
            url=args.influx_url,
            token=args.influx_token or "",
            database=args.influx_database,
            measurement=args.classification_measurement,
            prediction=prediction,
            window=window,
        )
        print(
            f"[write] stored classification in {args.classification_measurement}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
