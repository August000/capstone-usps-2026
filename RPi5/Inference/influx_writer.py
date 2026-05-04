"""Persist STM32 FFT frames into InfluxDB.

The on-device pipeline always receives all three IIS3DWB axes (X, Y, Z) per
capture cycle. Inference uses X and Y only — the XJTU-SY training set has no
Z data — but the Pi still forwards every frame to InfluxDB so a downstream
trainer can later replay the full three-axis stream.

Schema (one point per FFT frame):

    measurement = "fft_frame"
    tags        = axis, board_id, board_slot, classification
    fields      = magnitudes     (JSON-encoded list[float], length = bins)
                  bins, fft_size, sample_rate_hz, fs_g
                  frame_sequence, board_count, protocol_version
                  peak_bin, peak_freq_hz, peak_amplitude
                  classification_label, classification_index,
                  classification_confidence, classification_probabilities,
                  classification_frame_sequence, classification_timestamp_s

Storing magnitudes as a JSON-encoded string keeps tag cardinality bounded
(one series per (axis, board_id, board_slot, classification) tuple) and
round-trips losslessly when a downstream consumer pulls frames back out for
training. The peak summaries are convenience fields for Grafana dashboards.
``classification`` is low-cardinality model output, so it is stored as both an
indexed tag and as fields alongside the FFT data.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable

import numpy as np

InfluxWriter = Callable[..., None]


def _peak_summary(
    magnitudes: np.ndarray, sample_rate_hz: float, bins: int
) -> tuple[int, float, float]:
    if bins <= 1:
        return 0, 0.0, float(magnitudes[0]) if magnitudes.size else 0.0
    body = magnitudes[1:]  # drop DC, matches Serial.connection.top_peaks
    peak_index = int(np.argmax(body)) + 1
    bin_hz = float(sample_rate_hz) / (2.0 * (bins - 1))
    return peak_index, peak_index * bin_hz, float(magnitudes[peak_index])


def _classification_values(prediction: Any | None) -> dict[str, Any]:
    if prediction is None:
        return {
            "label": "unclassified",
            "index": -1,
            "confidence": 0.0,
            "probabilities": "{}",
            "frame_sequence": -1,
            "timestamp_s": 0.0,
        }

    label = str(getattr(prediction, "label", "unknown"))
    probabilities = getattr(prediction, "probabilities", {}) or {}
    try:
        confidence = float(probabilities.get(label, 0.0))
    except (AttributeError, TypeError, ValueError):
        probabilities = {}
        confidence = 0.0

    try:
        normalized_probabilities = {
            str(key): float(value) for key, value in dict(probabilities).items()
        }
    except (TypeError, ValueError):
        normalized_probabilities = {}
    try:
        label_index = int(getattr(prediction, "label_index", -1))
    except (TypeError, ValueError):
        label_index = -1
    frame_sequence = getattr(prediction, "frame_sequence", None)
    return {
        "label": label,
        "index": label_index,
        "confidence": confidence,
        "probabilities": json.dumps(normalized_probabilities, sort_keys=True),
        "frame_sequence": -1 if frame_sequence is None else int(frame_sequence),
        "timestamp_s": float(getattr(prediction, "timestamp_s", 0.0)),
    }


def build_influx_writer(
    *,
    url: str,
    token: str,
    org: str,
    bucket: str,
    measurement: str = "fft_frame",
    flush_every: int = 32,
    write_options=None,
) -> InfluxWriter:
    """Return a callable that buffers and flushes FFT points to InfluxDB.

    The returned writer accepts ``writer(header, magnitudes, axis_name)`` or
    ``writer(header, magnitudes, axis_name, prediction)``.

    Imports ``influxdb_client`` lazily so unit tests / training environments do
    not need it installed.
    """
    from influxdb_client import InfluxDBClient, Point, WritePrecision  # type: ignore
    from influxdb_client.client.write_api import SYNCHRONOUS  # type: ignore

    client = InfluxDBClient(url=url, token=token, org=org)
    write_api = client.write_api(write_options=write_options or SYNCHRONOUS)
    pending: list = []

    def writer(
        header: dict,
        magnitudes: np.ndarray,
        axis_name: str,
        prediction: Any | None = None,
    ) -> None:
        magnitudes = np.asarray(magnitudes, dtype=np.float32)
        bins = int(header.get("bins", magnitudes.shape[-1]))
        sample_rate_hz = float(header.get("sample_rate_hz", 0.0))
        peak_bin, peak_freq_hz, peak_amplitude = _peak_summary(
            magnitudes, sample_rate_hz, bins
        )
        classification = _classification_values(prediction)

        point = (
            Point(measurement)
            .tag("axis", axis_name)
            .tag("board_id", str(header.get("board_id", "unknown")))
            .tag(
                "board_slot",
                str(header.get("board_slot"))
                if header.get("board_slot") is not None
                else "none",
            )
            .tag("classification", classification["label"])
            .field("magnitudes", json.dumps(magnitudes.tolist()))
            .field("bins", bins)
            .field("fft_size", int(header.get("fft_size", 0)))
            .field("sample_rate_hz", sample_rate_hz)
            .field("fs_g", int(header.get("fs_g", 0)))
            .field(
                "frame_sequence",
                int(header.get("frame_sequence") or -1),
            )
            .field("board_count", int(header.get("board_count") or 0))
            .field("protocol_version", int(header.get("protocol_version") or 0))
            .field("peak_bin", peak_bin)
            .field("peak_freq_hz", peak_freq_hz)
            .field("peak_amplitude", peak_amplitude)
            .field("classification_label", classification["label"])
            .field("classification_index", classification["index"])
            .field("classification_confidence", classification["confidence"])
            .field("classification_probabilities", classification["probabilities"])
            .field("classification_frame_sequence", classification["frame_sequence"])
            .field("classification_timestamp_s", classification["timestamp_s"])
            .time(int(header.get("captured_at_ns") or time.time_ns()), WritePrecision.NS)
        )
        pending.append(point)

        if len(pending) >= flush_every:
            write_api.write(bucket=bucket, org=org, record=pending)
            pending.clear()

    def flush() -> None:
        if pending:
            write_api.write(bucket=bucket, org=org, record=pending)
            pending.clear()

    writer.flush = flush  # type: ignore[attr-defined]
    writer.client = client  # type: ignore[attr-defined]
    return writer
