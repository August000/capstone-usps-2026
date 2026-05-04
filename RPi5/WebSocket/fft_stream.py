"""Stream FFT frames from a Raspberry Pi to InfluxDB over websockets.

Run this module in one of two places:

* On the external computer with InfluxDB: ``receive`` starts a websocket server
  and writes incoming FFT bins to InfluxDB.
* On the Raspberry Pi: ``send`` reads STM32 FFT frames from UART and forwards
  them to the receiver.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import queue
import shlex
import socket
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import serial

try:
    from ..Serial.connection import (
        DEFAULT_BAUD,
        FRAME_MAGICS,
        HEADER_FMT,
        HEADER_SIZE,
        MAGIC_V4,
        RAW_MAGIC,
        RAW_FRAME_MAGICS,
        RAW_TRAILER_MAGIC,
        RAW_TRAILER_SIZE,
        TRAILER_MAGIC_V4,
        board_label,
        open_uart,
        parse_board_slots,
        pick_port,
        poll_board,
        print_serial_error,
        read_message,
        fft_magnitude_from_raw,
        validate_uart_baud,
    )
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from Serial.connection import (
        DEFAULT_BAUD,
        FRAME_MAGICS,
        HEADER_FMT,
        HEADER_SIZE,
        MAGIC_V4,
        RAW_MAGIC,
        RAW_FRAME_MAGICS,
        RAW_TRAILER_MAGIC,
        RAW_TRAILER_SIZE,
        TRAILER_MAGIC_V4,
        board_label,
        open_uart,
        parse_board_slots,
        pick_port,
        poll_board,
        print_serial_error,
        read_message,
        fft_magnitude_from_raw,
        validate_uart_baud,
    )

import struct


PROTOCOL_VERSION = 1
LOCALHOST = "127.0.0.1"
DEFAULT_WS_HOST = LOCALHOST
DEFAULT_WS_PORT = 8765
DEFAULT_MEASUREMENT = "fft_magnitude"
DEFAULT_PI_SSH_TARGET = "capstone-wheel@100.107.193.43"
DEFAULT_INFLUX_URL = "http://127.0.0.1:8181"
DEFAULT_INFLUX_DATABASE = "capstone-usps"
DEFAULT_INFLUX_ORG = "ignored"


@dataclass(frozen=True)
class StreamStats:
    """Counters for a streaming session."""

    frames: int = 0
    bins: int = 0


@dataclass(frozen=True)
class QueuedFrame:
    """One decoded UART frame waiting to be sent over the websocket."""

    header: dict[str, Any]
    magnitudes: np.ndarray
    captured_at_ns: int
    validation: dict[str, Any]


@dataclass(frozen=True)
class RawFrame:
    """One decoded RAW4 frame waiting for its matching FFT4 frame."""

    header: dict[str, Any]
    samples: np.ndarray
    captured_at_ns: int


@dataclass(frozen=True)
class ReaderError:
    """Fatal UART reader error passed from the reader thread."""

    error: serial.SerialException


VALIDATION_RTOL = 5e-3
VALIDATION_ATOL = 1e-3
MAX_PENDING_RAW_FRAMES = 512


def validation_key(header: dict[str, Any]) -> tuple[str, int | None, int, int]:
    """Return the identity shared by a RAW4 frame and its matching FFT4 frame."""
    board_uid = str(header.get("board_uid") or header.get("board_id") or "legacy")
    board_slot = header.get("board_slot")
    slot = None if board_slot is None else int(board_slot)
    sequence_value = header.get("frame_sequence")
    sequence = -1 if sequence_value is None else int(sequence_value)
    axis = int(header["axis"])
    return board_uid, slot, sequence, axis


def validate_fft_against_raw(
    raw_frame: RawFrame,
    fft_header: dict[str, Any],
    stm32_magnitudes: np.ndarray,
    *,
    rtol: float = VALIDATION_RTOL,
    atol: float = VALIDATION_ATOL,
) -> dict[str, Any]:
    """Compute the Pi-side FFT from RAW4 data and compare to STM32 FFT4."""
    raw_header = raw_frame.header
    if int(raw_header["sample_count"]) != int(fft_header["fft_size"]):
        raise ValueError(
            f"raw sample_count={raw_header['sample_count']} does not match "
            f"FFT size={fft_header['fft_size']}"
        )
    if int(raw_header["axis"]) != int(fft_header["axis"]):
        raise ValueError("raw axis does not match FFT axis")
    if int(raw_header["fs_g"]) != int(fft_header["fs_g"]):
        raise ValueError("raw fs_g does not match FFT fs_g")
    if int(raw_header.get("frame_sequence", -1)) != int(
        fft_header.get("frame_sequence", -2)
    ):
        raise ValueError("raw sequence does not match FFT sequence")

    pi_magnitudes = fft_magnitude_from_raw(raw_frame.samples, int(fft_header["fs_g"]))
    stm32 = np.asarray(stm32_magnitudes, dtype=np.float32)
    if pi_magnitudes.shape != stm32.shape:
        raise ValueError(
            f"Pi FFT shape={pi_magnitudes.shape} does not match STM32 shape={stm32.shape}"
        )

    # STM32 sends FFT4 magnitudes as float16 to fit the UART link, so compare
    # against the Pi result after the same half-precision quantization.
    pi_wire = pi_magnitudes.astype(np.float16).astype(np.float32)
    diff = np.abs(pi_wire - stm32)
    denom = np.maximum(np.maximum(np.abs(pi_wire), np.abs(stm32)), np.float32(atol))
    rel = diff / denom
    max_abs = float(np.max(diff)) if diff.size else 0.0
    max_rel = float(np.max(rel)) if rel.size else 0.0
    passed = bool(np.all(diff <= (float(atol) + float(rtol) * denom)))
    return {
        "passed": passed,
        "method": "raw_fft_compare",
        "rtol": float(rtol),
        "atol": float(atol),
        "max_abs_error": max_abs,
        "max_rel_error": max_rel,
        "raw_payload_checksum": raw_header.get("payload_checksum"),
    }


def build_fft_message(
    header: dict[str, Any],
    magnitudes: np.ndarray,
    *,
    frame_no: int,
    pi_id: str,
    captured_at_ns: int | None = None,
    validation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable websocket message for one FFT frame."""
    values = np.asarray(magnitudes, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("magnitudes must be a 1D array")

    sample_rate_hz = float(header["sample_rate_hz"])
    bins = int(header["bins"])
    if bins != int(values.shape[0]):
        raise ValueError(f"header bins={bins} does not match magnitudes={values.shape[0]}")

    if captured_at_ns is None:
        captured_at_ns = time.time_ns()

    message = {
        "type": "fft_frame",
        "protocol_version": PROTOCOL_VERSION,
        "pi_id": pi_id,
        "frame_no": frame_no,
        "captured_at_ns": captured_at_ns,
        "sent_at": datetime.now(timezone.utc).isoformat(),
        "header": {
            "protocol_version": int(header.get("protocol_version", 1)),
            "fft_size": int(header["fft_size"]),
            "bins": bins,
            "sample_rate_hz": sample_rate_hz,
            "axis": int(header["axis"]),
            "axis_name": str(header["axis_name"]),
            "fs_g": int(header["fs_g"]),
            "board_slot": header.get("board_slot"),
            "board_count": header.get("board_count"),
            "board_uid": header.get("board_uid"),
            "board_id": str(header.get("board_id", "legacy")),
            "frame_sequence": header.get("frame_sequence"),
        },
        "frequency_bin_hz": sample_rate_hz / float(int(header["fft_size"])),
        "magnitudes": values.tolist(),
    }
    if validation is not None:
        message["validation"] = validation
    return message


def validate_fft_message(message: dict[str, Any]) -> None:
    """Raise ValueError if a decoded websocket message is not an FFT frame."""
    if message.get("type") != "fft_frame":
        raise ValueError("message type is not fft_frame")
    if int(message.get("protocol_version", -1)) != PROTOCOL_VERSION:
        raise ValueError(
            f"unsupported protocol_version={message.get('protocol_version')}"
        )

    header = message.get("header")
    magnitudes = message.get("magnitudes")
    if not isinstance(header, dict):
        raise ValueError("message header must be an object")
    if not isinstance(magnitudes, list):
        raise ValueError("message magnitudes must be a list")

    bins = int(header.get("bins", -1))
    fft_size = int(header.get("fft_size", -1))
    if bins != fft_size // 2 + 1 or bins <= 0:
        raise ValueError(f"implausible FFT shape: fft_size={fft_size} bins={bins}")
    if len(magnitudes) != bins:
        raise ValueError(f"magnitudes length={len(magnitudes)} does not match bins={bins}")
    board_slot = header.get("board_slot")
    if board_slot is not None and not 0 <= int(board_slot) < 7:
        raise ValueError(f"invalid board_slot={board_slot}")
    board_count = header.get("board_count")
    if board_count is not None and not 1 <= int(board_count) <= 7:
        raise ValueError(f"invalid board_count={board_count}")
    validation = message.get("validation")
    if validation is not None:
        if not isinstance(validation, dict):
            raise ValueError("message validation must be an object")
        if validation.get("passed") is not True:
            raise ValueError("FFT validation did not pass")


def start_uart_reader(
    *,
    ser: serial.Serial,
    port: str,
    axis_filter: str,
    poll_slots: tuple[int, ...] | None,
    poll_axis: str,
    poll_timeout: float,
    frame_queue: queue.Queue[QueuedFrame | ReaderError],
    stop_event: threading.Event,
    log_every: int,
) -> threading.Thread:
    """Continuously drain UART so websocket backpressure cannot corrupt sync."""

    def enqueue_error(error: serial.SerialException) -> None:
        try:
            frame_queue.put_nowait(ReaderError(error))
            return
        except queue.Full:
            pass
        try:
            frame_queue.get_nowait()
            frame_queue.task_done()
        except queue.Empty:
            pass
        try:
            frame_queue.put_nowait(ReaderError(error))
        except queue.Full:
            print_serial_error("read from", port, error)

    def reader() -> None:
        dropped = 0
        slot_uids: dict[int, str] = {}
        pending_raw: dict[tuple[str, int | None, int, int], RawFrame] = {}
        logged_recovered_shapes: set[tuple[int, int, int, int]] = set()
        diagnose_hinted = False
        consecutive_decode_errors = 0
        DIAGNOSE_HINT_AFTER = 5

        def prune_pending_raw() -> None:
            while len(pending_raw) > MAX_PENDING_RAW_FRAMES:
                pending_raw.pop(next(iter(pending_raw)))

        def check_board_uid(header: dict[str, Any]) -> bool:
            """Drop frames if one slot suddenly reports a different STM32 UID."""
            board_slot = header.get("board_slot")
            board_uid = header.get("board_uid")
            if board_slot is None or not board_uid:
                return True
            slot = int(board_slot)
            uid = str(board_uid)
            known_uid = slot_uids.setdefault(slot, uid)
            if uid == known_uid:
                return True
            print(
                f"[warn] dropped frame with unstable UID for slot {slot}: "
                f"expected {known_uid} got {uid}",
                file=sys.stderr,
            )
            return False

        def enqueue_frame(
            header: dict[str, Any],
            magnitudes: np.ndarray,
            validation: dict[str, Any],
            *,
            captured_at_ns: int,
        ) -> None:
            nonlocal dropped
            axis_name = str(header.get("axis_name", "")).upper()
            if axis_filter != "all" and axis_name != axis_filter:
                return

            if not check_board_uid(header):
                return

            declared_fft_size = header.get("declared_fft_size")
            declared_bins = header.get("declared_bins")
            if declared_fft_size is not None and declared_bins is not None:
                recovered_shape = (
                    int(declared_fft_size),
                    int(declared_bins),
                    int(header["fft_size"]),
                    int(header["bins"]),
                )
                if recovered_shape not in logged_recovered_shapes:
                    logged_recovered_shapes.add(recovered_shape)
                    print(
                        "[warn] recovered FFT3 payload/header size mismatch: "
                        f"declared N={recovered_shape[0]} bins={recovered_shape[1]}, "
                        f"actual N={recovered_shape[2]} bins={recovered_shape[3]}",
                        file=sys.stderr,
                    )

            item = QueuedFrame(
                header=header,
                magnitudes=magnitudes,
                captured_at_ns=captured_at_ns,
                validation=validation,
            )
            try:
                frame_queue.put_nowait(item)
                return
            except queue.Full:
                pass

            try:
                frame_queue.get_nowait()
                frame_queue.task_done()
            except queue.Empty:
                pass

            dropped += 1
            try:
                frame_queue.put_nowait(item)
            except queue.Full:
                return

            if dropped == 1 or dropped % log_every == 0:
                print(
                    f"[drop] serial send queue full; dropped {dropped} "
                    "decoded frame(s)",
                    file=sys.stderr,
                )

        def process_message(msg: dict[str, Any], expected_slot: int | None = None) -> bool:
            kind = msg.get("kind")
            if kind == "raw":
                header = msg["header"]
                axis_name = str(header.get("axis_name", "")).upper()
                if axis_filter != "all" and axis_name != axis_filter:
                    return False
                if expected_slot is not None and int(header.get("board_slot", -1)) != expected_slot:
                    print(
                        f"[warn] expected raw board slot {expected_slot}, "
                        f"received {board_label(header)}",
                        file=sys.stderr,
                    )
                if not check_board_uid(header):
                    return False
                pending_raw[validation_key(header)] = RawFrame(
                    header=header,
                    samples=msg["samples"],
                    captured_at_ns=time.time_ns(),
                )
                prune_pending_raw()
                return False

            if kind != "fft":
                return False

            header = msg["header"]
            axis_name = str(header.get("axis_name", "")).upper()
            if axis_filter != "all" and axis_name != axis_filter:
                return False
            if expected_slot is not None:
                received_slot = header.get("board_slot")
                if received_slot is not None and int(received_slot) != expected_slot:
                    print(
                        f"[warn] expected board slot {expected_slot}, "
                        f"received {board_label(header)}",
                        file=sys.stderr,
                    )

            key = validation_key(header)
            raw_frame = pending_raw.pop(key, None)
            if raw_frame is None:
                print(
                    f"[warn] dropped unvalidated FFT frame without matching RAW4: "
                    f"board={board_label(header)} axis={header.get('axis_name')} "
                    f"seq={header.get('frame_sequence')}",
                    file=sys.stderr,
                )
                return False

            try:
                validation = validate_fft_against_raw(
                    raw_frame,
                    header,
                    msg["magnitudes"],
                )
            except ValueError as e:
                print(
                    f"[warn] dropped FFT frame that could not be validated: {e}",
                    file=sys.stderr,
                )
                return False
            if not validation["passed"]:
                print(
                    f"[warn] dropped FFT validation failure: board={board_label(header)} "
                    f"axis={header.get('axis_name')} seq={header.get('frame_sequence')} "
                    f"max_abs={validation['max_abs_error']:.6g} "
                    f"max_rel={validation['max_rel_error']:.6g}",
                    file=sys.stderr,
                )
                return False

            enqueue_frame(
                header,
                msg["magnitudes"],
                validation,
                captured_at_ns=raw_frame.captured_at_ns,
            )
            return True

        def read_one_message(sync_timeout: float | None = None) -> dict[str, Any] | None:
            nonlocal diagnose_hinted, consecutive_decode_errors
            try:
                msg = read_message(ser, sync_timeout=sync_timeout)
            except TimeoutError:
                return None
            except ValueError as e:
                if not stop_event.is_set():
                    print(f"[warn] {e}; resyncing", file=sys.stderr)
                consecutive_decode_errors += 1
                if (
                    not diagnose_hinted
                    and consecutive_decode_errors >= DIAGNOSE_HINT_AFTER
                ):
                    diagnose_hinted = True
                    print(
                        f"[hint] {consecutive_decode_errors} consecutive frame errors. "
                        "Run the preflight to localize the cause:\n"
                        f"  uv run python -m WebSocket.fft_stream diagnose --port {port}",
                        file=sys.stderr,
                    )
                return None
            except serial.SerialException as e:
                if not stop_event.is_set():
                    enqueue_error(e)
                raise
            consecutive_decode_errors = 0
            return msg

        if poll_slots is None:
            while not stop_event.is_set():
                try:
                    msg = read_one_message()
                except serial.SerialException:
                    return
                if msg is not None:
                    process_message(msg)
            return

        while not stop_event.is_set():
            for slot in poll_slots:
                if stop_event.is_set():
                    return
                try:
                    poll_board(ser, slot, poll_axis, command="send")
                except serial.SerialException as e:
                    enqueue_error(e)
                    return

                while not stop_event.is_set():
                    if stop_event.is_set():
                        return
                    try:
                        msg = read_one_message(sync_timeout=poll_timeout)
                    except serial.SerialException:
                        return
                    if msg is None:
                        break
                    process_message(msg, expected_slot=slot)

    thread = threading.Thread(target=reader, name="uart-fft-reader", daemon=True)
    thread.start()
    return thread


def points_from_fft_message(
    message: dict[str, Any],
    *,
    measurement: str = DEFAULT_MEASUREMENT,
) -> list[Any]:
    """Convert an FFT websocket message into InfluxDB Point objects."""
    validate_fft_message(message)

    try:
        from influxdb_client import Point, WritePrecision
    except ImportError as e:
        raise SystemExit(missing_dependency_message("influxdb-client", "receive")) from e

    header = message["header"]
    magnitudes = message["magnitudes"]
    sample_rate_hz = float(header["sample_rate_hz"])
    fft_size = int(header["fft_size"])
    frequency_bin_hz = sample_rate_hz / float(fft_size)
    captured_at_ns = int(message["captured_at_ns"])
    pi_id = str(message.get("pi_id", "unknown-pi"))
    axis_name = str(header["axis_name"])
    frame_no = int(message["frame_no"])
    board_id = str(header.get("board_id") or "legacy")
    board_uid = str(header.get("board_uid") or "")
    board_slot = header.get("board_slot")
    board_slot_tag = "legacy" if board_slot is None else str(int(board_slot))
    board_count = header.get("board_count")
    frame_sequence = header.get("frame_sequence")
    validation = message.get("validation") or {}
    validation_passed = bool(validation.get("passed", False))
    validation_max_abs_error = float(validation.get("max_abs_error", -1.0))
    validation_max_rel_error = float(validation.get("max_rel_error", -1.0))

    points = []
    for bin_index, magnitude in enumerate(magnitudes):
        points.append(
            Point(measurement)
            .tag("pi_id", pi_id)
            .tag("board_id", board_id)
            .tag("board_slot", board_slot_tag)
            .tag("axis", axis_name)
            .tag("bin", str(bin_index))
            .field("magnitude", float(magnitude))
            .field("frequency_hz", float(bin_index * frequency_bin_hz))
            .field("frame_no", frame_no)
            .field("sample_rate_hz", sample_rate_hz)
            .field("fft_size", fft_size)
            .field("axis_number", int(header["axis"]))
            .field("fs_g", int(header["fs_g"]))
            .field("board_uid", board_uid)
            .field("board_count", 0 if board_count is None else int(board_count))
            .field("frame_sequence", -1 if frame_sequence is None else int(frame_sequence))
            .field("validation_passed", validation_passed)
            .field("validation_max_abs_error", validation_max_abs_error)
            .field("validation_max_rel_error", validation_max_rel_error)
            .time(captured_at_ns, WritePrecision.NS)
        )
    return points


class InfluxFrameWriter:
    """Write incoming FFT websocket messages to InfluxDB."""

    def __init__(
        self,
        *,
        url: str,
        token: str,
        org: str,
        bucket: str,
        measurement: str = DEFAULT_MEASUREMENT,
        dry_run: bool = False,
    ) -> None:
        self.bucket = bucket
        self.org = org
        self.measurement = measurement
        self.dry_run = dry_run
        self._client = None
        self._write_api = None

        if dry_run:
            return

        try:
            from influxdb_client import InfluxDBClient
            from influxdb_client.client.write_api import SYNCHRONOUS
        except ImportError as e:
            raise SystemExit(missing_dependency_message("influxdb-client", "receive")) from e

        self._client = InfluxDBClient(url=normalize_influx_url(url), token=token, org=org)
        self._write_api = self._client.write_api(write_options=SYNCHRONOUS)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()

    def write_message(self, message: dict[str, Any]) -> StreamStats:
        if self.dry_run:
            validate_fft_message(message)
            return StreamStats(frames=1, bins=int(message["header"]["bins"]))

        points = points_from_fft_message(message, measurement=self.measurement)
        assert self._write_api is not None
        self._write_api.write(bucket=self.bucket, org=self.org, record=points)
        return StreamStats(frames=1, bins=len(points))


async def send_forever(args: argparse.Namespace) -> int:
    """Connect to the receiver and forward UART FFT frames."""
    try:
        validate_uart_baud(
            args.baud,
            allow_nondefault=getattr(args, "allow_nondefault_baud", False),
        )
    except ValueError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 2

    connect = _load_websocket_connect()
    port = pick_port(args.port)
    poll_slots = parse_board_slots(args.poll_slots)

    try:
        ser = open_uart(port, args.baud)
    except serial.SerialException as e:
        print_serial_error("open", port, e)
        return 2

    print(
        f"Streaming FFT frames from {port} @ {args.baud} baud to {args.server} "
        f"as pi_id={args.pi_id}."
    )
    if poll_slots is None:
        print("[poll] passive serial receive; boards may transmit whenever ready")
    else:
        slot_text = ",".join(str(slot) for slot in poll_slots)
        print(
            f"[poll] granting one board at a time: slot(s) {slot_text} "
            f"axis={args.axis} idle_timeout={args.poll_timeout:.1f}s"
        )

    frame_queue: queue.Queue[QueuedFrame | ReaderError] = queue.Queue(
        maxsize=args.serial_queue
    )
    stop_event = threading.Event()
    reader_thread = start_uart_reader(
        ser=ser,
        port=port,
        axis_filter=args.axis,
        poll_slots=poll_slots,
        poll_axis=args.axis,
        poll_timeout=args.poll_timeout,
        frame_queue=frame_queue,
        stop_event=stop_event,
        log_every=args.log_every,
    )

    frame_no = 0
    sent = 0
    active_boards: dict[str, dict[str, Any]] = {}
    try:
        while args.max_frames is None or sent < args.max_frames:
            try:
                async with connect(
                    args.server,
                    ping_interval=args.ping_interval,
                    ping_timeout=args.ping_timeout,
                    max_size=args.max_message_size,
                ) as websocket:
                    print(f"[websocket] connected to {args.server}")
                    while args.max_frames is None or sent < args.max_frames:
                        item = await asyncio.to_thread(frame_queue.get)
                        try:
                            if isinstance(item, ReaderError):
                                print_serial_error("read from", port, item.error)
                                return 2

                            header = item.header
                            magnitudes = item.magnitudes
                            axis_name = str(header.get("axis_name", "")).upper()
                        finally:
                            frame_queue.task_done()

                        if not reader_thread.is_alive():
                            print(
                                "[error] UART reader stopped unexpectedly",
                                file=sys.stderr,
                            )
                            return 2

                        label = board_label(header)
                        board_key = str(header.get("board_id") or label)
                        if board_key not in active_boards:
                            active_boards[board_key] = {
                                "label": label,
                                "uid": header.get("board_uid"),
                                "slot": header.get("board_slot"),
                                "frames": 0,
                                "last_seen_ns": item.captured_at_ns,
                            }
                            uid = header.get("board_uid") or "legacy"
                            print(
                                f"[board] discovered {label} uid={uid} "
                                f"active_boards={len(active_boards)}"
                            )
                        active_boards[board_key]["frames"] += 1
                        active_boards[board_key]["last_seen_ns"] = item.captured_at_ns

                        message = build_fft_message(
                            header,
                            magnitudes,
                            frame_no=frame_no,
                            pi_id=args.pi_id,
                            captured_at_ns=item.captured_at_ns,
                            validation=item.validation,
                        )
                        payload = json.dumps(message, separators=(",", ":"))
                        await websocket.send(payload)

                        sent += 1
                        frame_no += 1
                        if sent % args.log_every == 0:
                            print(
                                f"[send] frames={sent} board={label} "
                                f"active_boards={len(active_boards)} "
                                f"axis={axis_name} bins={int(header['bins'])}"
                            )
            except OSError as e:
                print(
                    f"[websocket] connection failed: {e}; retrying in "
                    f"{args.retry_delay:.1f}s",
                    file=sys.stderr,
                )
                await asyncio.sleep(args.retry_delay)
            except Exception as e:
                if _is_websocket_exception(e):
                    print(
                        f"[websocket] disconnected: {e}; retrying in "
                        f"{args.retry_delay:.1f}s",
                        file=sys.stderr,
                    )
                    await asyncio.sleep(args.retry_delay)
                    continue
                raise
    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        stop_event.set()
        ser.close()
        reader_thread.join(timeout=2.0)

    print(f"[send] complete frames={sent}")
    return 0


async def receive_forever(args: argparse.Namespace) -> int:
    """Run a websocket server and write received FFT frames to InfluxDB."""
    serve = _load_websocket_serve()
    writer = InfluxFrameWriter(
        url=args.influx_url,
        token=args.influx_token,
        org=args.influx_org,
        bucket=args.influx_bucket,
        measurement=args.measurement,
        dry_run=args.dry_run,
    )

    totals = StreamStats()
    active_boards: dict[str, dict[str, Any]] = {}

    async def handler(websocket: Any) -> None:
        nonlocal totals
        peer = getattr(websocket, "remote_address", "unknown")
        print(f"[websocket] client connected: {peer}")
        async for raw_message in websocket:
            try:
                message = json.loads(raw_message)
                stats = await asyncio.to_thread(writer.write_message, message)
            except (json.JSONDecodeError, ValueError) as e:
                print(f"[warn] dropped invalid message from {peer}: {e}", file=sys.stderr)
                continue
            except Exception as e:
                print(
                    f"[error] failed to write FFT frame from {peer}: "
                    f"{type(e).__name__}: {e}",
                    file=sys.stderr,
                )
                if args.close_on_write_error:
                    raise
                continue

            totals = StreamStats(
                frames=totals.frames + stats.frames,
                bins=totals.bins + stats.bins,
            )
            header = message["header"]
            board_id = str(header.get("board_id") or "legacy")
            board_slot = header.get("board_slot")
            board_label_text = (
                board_id if board_slot is None else f"slot{int(board_slot)}:{board_id}"
            )
            if board_id not in active_boards:
                active_boards[board_id] = {
                    "label": board_label_text,
                    "uid": header.get("board_uid"),
                    "slot": board_slot,
                    "frames": 0,
                }
                uid = header.get("board_uid") or "legacy"
                print(
                    f"[board] receiver discovered {board_label_text} uid={uid} "
                    f"active_boards={len(active_boards)}"
                )
            active_boards[board_id]["frames"] += stats.frames
            if totals.frames % args.log_every == 0:
                axis = header["axis_name"]
                pi_id = message.get("pi_id", "unknown-pi")
                print(
                    f"[receive] frames={totals.frames} bins={totals.bins} "
                    f"active_boards={len(active_boards)} "
                    f"last_pi={pi_id} last_board={board_label_text} "
                    f"last_axis={axis}"
                )

    mode = "dry-run" if args.dry_run else "influx"
    print(
        f"Listening for FFT websocket frames on ws://{args.host}:{args.port} "
        f"({mode}, bucket={args.influx_bucket}, measurement={args.measurement})."
    )

    try:
        async with serve(
            handler,
            args.host,
            args.port,
            max_size=args.max_message_size,
            ping_interval=args.ping_interval,
            ping_timeout=args.ping_timeout,
        ):
            await asyncio.Future()
    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        writer.close()

    return 0


async def diagnose_serial(args: argparse.Namespace) -> int:
    """Run serial-port preflight checks to localize byte-loss problems.

    Exits non-zero on a fatal misconfiguration (for example: the port does not
    exist, getty is holding it, or no FFT4 traffic arrives within the listen
    window). Prints one summary block at the end so the user can paste it
    straight into a bug report.
    """
    try:
        validate_uart_baud(
            args.baud,
            allow_nondefault=getattr(args, "allow_nondefault_baud", False),
        )
    except ValueError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 2

    port = pick_port(args.port)

    if getattr(args, "loopback", False):
        return _run_loopback_test(port=port, baud=args.baud)

    real_port = os.path.realpath(port)
    if real_port != port:
        print(f"[diagnose] inspecting {port} -> {real_port} @ {args.baud} baud")
    else:
        print(f"[diagnose] inspecting {port} @ {args.baud} baud")

    pre_overrun = _read_uart_error_counters(port)
    kernel_console_findings = _kernel_console_findings(port)

    try:
        ser = open_uart(port, args.baud)
    except serial.SerialException as e:
        print_serial_error("open", port, e)
        return 2

    try:
        rc = _run_serial_diagnose(
            ser,
            port=port,
            listen_seconds=args.listen,
            extra_findings=kernel_console_findings,
            pre_overrun=pre_overrun,
        )
    finally:
        ser.close()

    return rc


def _run_loopback_test(*, port: str, baud: int) -> int:
    """Send a known pattern and read it back; confirms Pi UART is sound.

    Requires the user to physically short Pi TXD0 to Pi RXD0 (a single dupont
    jumper between header pins 8 and 10). With the loopback in place every
    byte we transmit must come straight back; any mismatch proves the
    problem is on the Pi UART path itself rather than the STM32 link.
    """
    print(
        f"[loopback] {port} @ {baud} baud. Short Pi TXD0 (pin 8) to RXD0 "
        "(pin 10) with a single jumper, then press Enter."
    )
    print(
        "[loopback] disconnect the STM32 first so its TX line does not fight "
        "the Pi TX line."
    )
    try:
        input("[loopback] ready? press Enter (Ctrl-C to abort) ")
    except (KeyboardInterrupt, EOFError):
        return 130

    try:
        ser = open_uart(port, baud)
    except serial.SerialException as e:
        print_serial_error("open", port, e)
        return 2

    # 4 KiB of FFT-realistic-looking data: lots of control-range bytes, lots
    # of NULs, with a pseudo-random tail. If the Pi can round-trip this
    # cleanly, the same byte stream from the STM32 should also be fine.
    pattern = bytearray()
    for i in range(4096):
        pattern.append(i & 0xFF)

    try:
        ser.reset_input_buffer()
        ser.write(bytes(pattern))
        ser.flush()
        # 8N1 UART uses 10 bits/byte. Give the loopback transfer 4x margin.
        deadline = time.monotonic() + max(2.0, 4 * len(pattern) / (baud / 10))
        received = bytearray()
        while len(received) < len(pattern) and time.monotonic() < deadline:
            chunk = ser.read(len(pattern) - len(received))
            if chunk:
                received.extend(chunk)
    except serial.SerialException as e:
        print_serial_error("read from", port, e)
        ser.close()
        return 2
    finally:
        ser.close()

    if not received:
        print(
            "[loopback] received 0 bytes. The jumper is missing, on the "
            "wrong pins, or the Pi UART is not actually wired through. "
            "Check `dtparam=uart0=on` (or `enable_uart=1`) in "
            "/boot/firmware/config.txt and try again.",
            file=sys.stderr,
        )
        return 2

    if bytes(received) == bytes(pattern):
        print(
            f"[loopback] PASS: {len(pattern)} bytes echoed back unchanged. "
            "The Pi UART path is clean. The byte loss in normal mode is on "
            "the wire to the STM32 (loose connection, missing ground, long "
            "dupont leads acting as antennas) or on the STM32 TX side."
        )
        return 0

    diff = sum(1 for a, b in zip(pattern, received) if a != b)
    missing = len(pattern) - len(received)
    print(
        f"[loopback] FAIL: sent {len(pattern)}, received {len(received)} "
        f"(missing {missing}, mismatched {diff}). The Pi UART itself is "
        "dropping bytes — this is independent of the STM32. "
        "Try lowering --baud (e.g. 57600 or 9600), check for a parallel "
        "reader, and verify enable_uart=1 / dtparam=uart0=on in "
        "/boot/firmware/config.txt.",
        file=sys.stderr,
    )
    return 1


def _read_uart_error_counters(port: str) -> dict[str, int]:
    """Read /sys/class/tty/<dev>/uart_*errors counters when available.

    Pi 5's PL011 driver exposes these per-device counters; deltas after the
    listen window pin down whether bytes were dropped because the receive
    FIFO overran (overrun) or because a stop bit was missing (frame), versus
    being stolen by a userspace process.
    """
    if not os.path.isdir("/sys/class/tty"):
        return {}
    device = os.path.basename(os.path.realpath(port))
    base = f"/sys/class/tty/{device}"
    counters: dict[str, int] = {}
    for name in ("uart_overrun_errors", "uart_frame_errors",
                 "uart_break_errors", "uart_parity_errors"):
        path = os.path.join(base, name)
        try:
            with open(path) as f:
                counters[name] = int(f.read().strip())
        except (OSError, ValueError):
            pass
    return counters


def _peek_fft4_header(raw: bytes) -> dict[str, Any] | None:
    """Decode the first FFT4 header in ``raw`` so diagnose can confirm the
    firmware values match the source tree (FFT_SIZE, sample_rate_hz, etc.).

    Returns ``None`` if no FFT4 header fits inside ``raw``.
    """
    index = raw.find(MAGIC_V4)
    if index < 0 or len(raw) - index < HEADER_SIZE:
        return None
    try:
        fields = struct.unpack(HEADER_FMT, raw[index:index + HEADER_SIZE])
    except struct.error:
        return None
    (
        _magic,
        protocol_version,
        board_slot,
        board_count,
        axis,
        fft_size,
        bins,
        sample_rate_hz,
        frame_sequence,
        board_uid,
        fs_g,
    ) = fields
    return {
        "protocol_version": protocol_version,
        "board_slot": board_slot,
        "board_count": board_count,
        "axis": axis,
        "fft_size": fft_size,
        "bins": bins,
        "sample_rate_hz": sample_rate_hz,
        "frame_sequence": frame_sequence,
        "board_uid": board_uid.hex().upper(),
        "fs_g": fs_g,
    }


def _kernel_console_findings(port: str) -> list[str]:
    """Return findings if the kernel still has a console pinned to ``port``.

    On Raspberry Pi OS the kernel command line in /boot/firmware/cmdline.txt
    can pin a console to /dev/ttyAMA0 or /dev/serial0. Even after disabling
    serial-getty, the kernel console driver can still drive bytes onto the TX
    line and (on some Pi 5 builds) interact poorly with concurrent RX.
    """
    findings: list[str] = []
    device = os.path.basename(os.path.realpath(port))
    try:
        with open("/proc/cmdline") as f:
            cmdline = f.read()
    except OSError:
        return findings

    consoles = []
    for token in cmdline.split():
        if token.startswith("console="):
            consoles.append(token.removeprefix("console="))

    if any(
        c.startswith(device + ",") or c == device or c.startswith("serial0")
        for c in consoles
    ):
        findings.append(
            f"kernel console is pinned to {port} via /proc/cmdline ("
            + ", ".join(c for c in consoles if c.startswith(device)
                        or c == device or c.startswith("serial0"))
            + "). Edit /boot/firmware/cmdline.txt and remove the "
            "console=serial0,115200 / console=ttyAMA*,115200 token, then "
            "reboot. The kernel console driver shares the UART with our "
            "reader and can drop incoming bytes when it writes a kmsg."
        )
    return findings


def _run_serial_diagnose(
    ser: serial.Serial,
    *,
    port: str,
    listen_seconds: float,
    extra_findings: list[str] | None = None,
    pre_overrun: dict[str, int] | None = None,
) -> int:
    """Sample raw UART for a few seconds and report what we saw."""
    end = time.monotonic() + max(0.5, listen_seconds)
    raw = bytearray()
    while time.monotonic() < end:
        try:
            chunk = ser.read(4096)
        except serial.SerialException as e:
            print_serial_error("read from", port, e)
            return 2
        if chunk:
            raw.extend(chunk)

    total = len(raw)
    if total == 0:
        print(
            "[diagnose] received 0 bytes during the listen window. "
            "With the current STM32 firmware, quiet is normal until the Pi "
            "sends a POL2 status request or bus grant. If you expected a "
            "reply, check Pi UART config, wiring, STM32 power/boot, or the "
            "firmware being stuck before the main loop.",
            file=sys.stderr,
        )
        post_overrun = _read_uart_error_counters(port)
        if post_overrun:
            deltas = {
                name: post_overrun.get(name, 0) - (pre_overrun or {}).get(name, 0)
                for name in post_overrun
            }
            print(
                "[diagnose] UART hardware error counters: "
                f"absolute={post_overrun} delta_during_listen={deltas}"
            )

        findings: list[str] = list(extra_findings or [])
        findings.append(
            "no bytes arrived at all. First run the Pi-side loopback test "
            "(`diagnose --loopback`) with TXD0 pin 8 jumpered to RXD0 pin 10 "
            "and the STM32 disconnected. If loopback passes, check STM32 "
            "PG14/USART6_TX -> Pi RXD0/GPIO15 pin 10, shared ground or RS485 "
            "A/B polarity, STM32 power, and that the flashed firmware reaches "
            "the main loop and answers `--mode status` pings."
        )
        print("[diagnose] findings:")
        for finding in findings:
            print(f"  - {finding}")
        return 2

    control = sum(1 for b in raw if b < 0x20 or b == 0x7F)
    printable = sum(1 for b in raw if 0x20 <= b < 0x7F)
    null_bytes = raw.count(b"\x00")

    magic_counts = {magic: raw.count(magic) for magic in FRAME_MAGICS + RAW_FRAME_MAGICS}
    trailer_count = raw.count(TRAILER_MAGIC_V4)
    raw_trailer_count = raw.count(RAW_TRAILER_MAGIC)
    fft4_count = magic_counts.get(MAGIC_V4, 0)
    raw4_count = magic_counts.get(RAW_MAGIC, 0)

    duration = max(listen_seconds, 0.001)
    bytes_per_sec = total / duration
    expected_bps = ser.baudrate / 10  # 8N1 = 10 bits per byte
    utilisation = bytes_per_sec / expected_bps if expected_bps else 0.0

    print(
        f"[diagnose] received {total} bytes in {duration:.1f}s "
        f"({bytes_per_sec:.0f} B/s, ~{utilisation*100:.0f}% of {expected_bps:.0f} B/s line rate)"
    )
    print(
        f"[diagnose] byte mix: control={control} printable={printable} "
        f"NUL(0x00)={null_bytes}"
    )
    print(
        f"[diagnose] frame magics seen: FFT4={fft4_count} "
        f"END4={trailer_count} "
        f"RAW4={raw4_count} "
        f"RND4={raw_trailer_count} "
        f"(other) FFT3={magic_counts.get(b'FFT3', 0)} "
        f"FFT2={magic_counts.get(b'FFT2', 0)} "
        f"FFT1={magic_counts.get(b'FFT1', 0)}"
    )

    decoded_header = _peek_fft4_header(bytes(raw))
    if decoded_header is not None:
        print(
            "[diagnose] firmware advertised: "
            f"protocol_version={decoded_header['protocol_version']} "
            f"fft_size={decoded_header['fft_size']} "
            f"bins={decoded_header['bins']} "
            f"sample_rate_hz={decoded_header['sample_rate_hz']:.0f} "
            f"fs_g={decoded_header['fs_g']} "
            f"board_slot={decoded_header['board_slot']} "
            f"frame_sequence={decoded_header['frame_sequence']}"
        )

    findings: list[str] = list(extra_findings or [])
    device = os.path.basename(os.path.realpath(port))

    if decoded_header is not None:
        seq = int(decoded_header["frame_sequence"])
        if seq > 1000 and fft4_count <= 2:
            findings.append(
                f"frame_sequence={seq} but only {fft4_count} FFT4 frame(s) "
                f"received in {duration:.1f}s. The STM32 has been running for "
                "a while; either bytes are still being lost in transit, or "
                "the firmware is sending more slowly than expected. "
                "Power-cycle the STM32 (so seq resets to 0) and re-run "
                "diagnose immediately to compare the on-wire frame rate."
            )

    post_overrun = _read_uart_error_counters(port)
    if post_overrun:
        # Always print the absolute counters and the delta so the user can
        # see the hardware state even when the listen window itself was
        # quiet. Big absolute counts on a fresh boot are still actionable.
        deltas = {
            name: post_overrun.get(name, 0) - (pre_overrun or {}).get(name, 0)
            for name in post_overrun
        }
        print(
            "[diagnose] UART hardware error counters: "
            f"absolute={post_overrun} delta_during_listen={deltas}"
        )
        if deltas.get("uart_overrun_errors", 0) > 0:
            findings.append(
                f"PL011 RX FIFO overran "
                f"{deltas['uart_overrun_errors']} time(s) during the listen "
                "window. The kernel could not drain bytes fast enough — "
                "common causes are a kernel console still pinned to this "
                "UART, an aggressive deep-sleep/idle governor, or another "
                "process competing for the device."
            )
        if deltas.get("uart_frame_errors", 0) > 0:
            findings.append(
                f"saw {deltas['uart_frame_errors']} UART frame error(s) — "
                "stop bit missing on incoming bytes. Both ends must share "
                "the same baud rate AND a solid ground reference. Run a "
                "loopback test with --loopback to rule the Pi UART out."
            )
        if (
            deltas.get("uart_overrun_errors", 0) == 0
            and deltas.get("uart_frame_errors", 0) == 0
            and fft4_count >= 1
            and bytes_per_sec < expected_bps * 0.2
        ):
            findings.append(
                "no PL011 FIFO overruns or frame errors recorded, yet "
                f"the wire is only at {bytes_per_sec:.0f} B/s. That points "
                "at the bytes never leaving the STM32 (intermittent solder "
                "joint on PG14, missing common ground, long dupont leads "
                "with no termination, or a HAT that mux'd the pins away). "
                "Run `--loopback` to confirm the Pi UART path itself is "
                "sound, then verify wiring with a scope or short jumper "
                "test (Pi TXD0 -> Pi RXD0)."
            )

    if fft4_count == 0 and trailer_count == 0 and raw4_count == 0 and raw_trailer_count == 0:
        if any(magic_counts[magic] > 0 for magic in FRAME_MAGICS):
            findings.append(
                "no FFT4 frames found, but older-protocol magic was seen — "
                "the STM32 firmware on the wire is older than this checkout. "
                "Reflash the STM32 with the current main.c."
            )
        else:
            findings.append(
                "no FFT4 frame magic in the byte stream. Likely causes: "
                "wrong --baud, STM32 not transmitting, "
                "or another process draining the port (rerun with --baud "
                f"{ser.baudrate} confirmed and disable serial-getty)."
            )
    elif fft4_count >= 2 and trailer_count < fft4_count:
        findings.append(
            f"saw {fft4_count} FFT4 headers but only {trailer_count} END4 "
            "trailers; bytes are being dropped before reaching Python. "
            f"Run: sudo systemctl disable --now serial-getty@{device}.service"
        )
    elif raw4_count >= 1 and fft4_count == 0:
        print(
            "[diagnose] RAW4 frames were present without FFT4 frames. That is "
            "normal if this short listen window landed during the raw-transfer "
            "stage; keep listening to observe the later FFT4 validation stage."
        )

    expected_frame_size = 1074
    expected_raw_frame_size = HEADER_SIZE + (1024 * 2) + RAW_TRAILER_SIZE
    if fft4_count >= 1 or raw4_count >= 1:
        # Only flag low utilisation when the bytes actually present do not
        # account for the complete frames we saw. A healthy setup with the
        # current firmware idles ~5-20% of the line rate (single-axis
        # transmit + 250 ms host-poll fallback wait), so utilisation alone
        # is not a reliable signal — but bytes < frames * frame_size *is*.
        expected_bytes_for_seen_frames = (
            fft4_count * expected_frame_size
            + raw4_count * expected_raw_frame_size
        )
        if total < int(expected_bytes_for_seen_frames * 0.9):
            findings.append(
                f"only {total} bytes received but {raw4_count} RAW4 and "
                f"{fft4_count} FFT4 header(s) are present, which should account for at least "
                f"{expected_bytes_for_seen_frames} bytes. Bytes are being "
                "dropped on the receive path. If a parallel-reader warning "
                "appeared above, kill that process; otherwise this is a "
                "wiring or RS485 grounding issue (see README)."
            )

    if total > 200 and null_bytes == 0:
        findings.append(
            "no NUL bytes in a multi-frame stream — the TTY layer may be "
            "stripping them. Try the latest connection.py (it forces full "
            "termios raw mode on open) and reopen the port."
        )

    if utilisation > 0 and utilisation < 0.05 and fft4_count == 0:
        findings.append(
            "very low UART utilisation; the STM32 may be silent or reset. "
            "Power-cycle the board and rerun this diagnose."
        )

    if findings:
        print("[diagnose] findings:")
        for finding in findings:
            print(f"  - {finding}")
        return 1

    print("[diagnose] no obvious problems found in the captured stream.")
    return 0


async def tunnel_forever(args: argparse.Namespace) -> int:
    """Open an SSH reverse tunnel from the Pi back to this computer."""
    command = build_reverse_tunnel_command(args)
    print(shlex.join(command))
    if args.print_only:
        return 0

    process = await asyncio.create_subprocess_exec(*command)
    try:
        return await process.wait()
    except KeyboardInterrupt:
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
        return 130


def build_reverse_tunnel_command(args: argparse.Namespace) -> list[str]:
    """Return the ssh command for forwarding the Pi's localhost to this host."""
    remote_forward = (
        f"{args.remote_bind}:{args.remote_port}:{args.local_host}:{args.local_port}"
    )
    command = [
        "ssh",
        "-N",
        "-T",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        f"ServerAliveInterval={args.server_alive_interval}",
        "-o",
        f"ServerAliveCountMax={args.server_alive_count_max}",
        "-R",
        remote_forward,
    ]

    for option in args.ssh_option:
        command.extend(["-o", option])

    command.append(args.ssh_target)
    return command


def normalize_influx_url(url: str) -> str:
    """Return an InfluxDB URL with a scheme accepted by the Python client."""
    if url.startswith(("http://", "https://")):
        return url
    return f"http://{url}"


def missing_dependency_message(package: str, command: str) -> str:
    """Return actionable dependency setup help for project-local execution."""
    return (
        f"Missing dependency: {package}.\n\n"
        "You are probably running system python3 instead of the project environment.\n"
        "From the RPi5 directory, run:\n\n"
        "  uv sync\n"
        f"  uv run python -m WebSocket.fft_stream {command}\n\n"
        "Or use the local virtualenv directly:\n\n"
        f"  .venv/bin/python -m WebSocket.fft_stream {command}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    send = subparsers.add_parser(
        "send",
        help="run on the Raspberry Pi; read UART FFT frames and send them",
    )
    send.add_argument(
        "--server",
        required=True,
        help="Receiver websocket URL, e.g. ws://192.168.1.50:8765",
    )
    send.add_argument(
        "--port",
        default=None,
        help="Serial device; omitted means auto-detect",
    )
    send.add_argument(
        "--baud",
        default=DEFAULT_BAUD,
        type=int,
        help=f"UART baud rate (default: {DEFAULT_BAUD})",
    )
    send.add_argument(
        "--allow-nondefault-baud",
        action="store_true",
        help=(
            "Allow a baud other than the firmware default after rebuilding/"
            "reflashing the STM32 to match"
        ),
    )
    send.add_argument(
        "--pi-id",
        default=socket.gethostname(),
        help="Tag value stored with every frame",
    )
    send.add_argument(
        "--axis",
        choices=("X", "Y", "Z", "all"),
        default="all",
        help="Axis filter (default: all; use X/Y/Z to stream one axis)",
    )
    send.add_argument(
        "--max-frames",
        default=None,
        type=int,
        help="Stop after this many sent frames",
    )
    send.add_argument(
        "--retry-delay",
        default=3.0,
        type=float,
        help="Seconds between websocket reconnect attempts",
    )
    send.add_argument(
        "--serial-queue",
        default=8,
        type=int,
        help=(
            "Decoded UART frames to buffer while websocket sends are slow "
            "(default: 8)"
        ),
    )
    send.add_argument(
        "--poll-slots",
        default="0-6",
        metavar="SLOTS",
        help=(
            "Board slots to grant bus access over Pi TX / STM32 RX before "
            "reading frames; use 0, 0-6, or all for multi-board polling, "
            "and none for passive single-board receive (default: 0-6)"
        ),
    )
    send.add_argument(
        "--poll-timeout",
        default=2.0,
        type=float,
        help=(
            "Idle seconds after a bus grant before trying the next slot "
            "(default: 2)"
        ),
    )
    _add_common_websocket_args(send)
    send.set_defaults(func=send_forever)

    receive = subparsers.add_parser(
        "receive",
        help="run on the InfluxDB computer; receive frames and write InfluxDB points",
    )
    receive.add_argument(
        "--host",
        default=DEFAULT_WS_HOST,
        help="Bind address (default: 127.0.0.1)",
    )
    receive.add_argument(
        "--port",
        default=DEFAULT_WS_PORT,
        type=int,
        help="Bind port (default: 8765)",
    )
    receive.add_argument(
        "--influx-url",
        default=os.getenv("INFLUX_URL", DEFAULT_INFLUX_URL),
        help=f"InfluxDB URL (default: {DEFAULT_INFLUX_URL})",
    )
    receive.add_argument(
        "--influx-org",
        default=os.getenv("INFLUX_ORG", DEFAULT_INFLUX_ORG),
        help="InfluxDB org; ignored by InfluxDB 3 compatibility writes",
    )
    receive.add_argument(
        "--influx-database",
        "--influx-bucket",
        dest="influx_bucket",
        default=os.getenv(
            "INFLUX_DATABASE",
            os.getenv("INFLUX_BUCKET", DEFAULT_INFLUX_DATABASE),
        ),
        help=f"InfluxDB 3 database / v2 bucket (default: {DEFAULT_INFLUX_DATABASE})",
    )
    receive.add_argument("--influx-token", default=os.getenv("INFLUX_TOKEN"))
    receive.add_argument(
        "--measurement",
        default=os.getenv("INFLUX_MEASUREMENT", DEFAULT_MEASUREMENT),
    )
    receive.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and count frames without writing to InfluxDB",
    )
    receive.add_argument(
        "--close-on-write-error",
        action="store_true",
        help="Close the websocket client when an InfluxDB write fails",
    )
    _add_common_websocket_args(receive)
    receive.set_defaults(func=receive_forever)

    tunnel = subparsers.add_parser(
        "tunnel",
        help="open/print the SSH reverse tunnel used by the Pi sender",
    )
    tunnel.add_argument(
        "--ssh-target",
        default=DEFAULT_PI_SSH_TARGET,
        help=f"SSH target for the Pi (default: {DEFAULT_PI_SSH_TARGET})",
    )
    tunnel.add_argument(
        "--local-host",
        default=LOCALHOST,
        help="Receiver host on this computer (default: 127.0.0.1)",
    )
    tunnel.add_argument(
        "--local-port",
        default=DEFAULT_WS_PORT,
        type=int,
        help="Receiver port on this computer (default: 8765)",
    )
    tunnel.add_argument(
        "--remote-bind",
        default=LOCALHOST,
        help="Bind address exposed on the Pi side (default: 127.0.0.1)",
    )
    tunnel.add_argument(
        "--remote-port",
        default=DEFAULT_WS_PORT,
        type=int,
        help="Port exposed on the Pi side (default: 8765)",
    )
    tunnel.add_argument(
        "--server-alive-interval",
        default=30,
        type=int,
        help="SSH keepalive interval in seconds (default: 30)",
    )
    tunnel.add_argument(
        "--server-alive-count-max",
        default=3,
        type=int,
        help="SSH keepalive failure count before disconnecting (default: 3)",
    )
    tunnel.add_argument(
        "--ssh-option",
        action="append",
        default=[],
        help="Extra ssh -o option; may be repeated",
    )
    tunnel.add_argument(
        "--print-only",
        action="store_true",
        help="Print the SSH command without running it",
    )
    tunnel.set_defaults(func=tunnel_forever)

    diagnose = subparsers.add_parser(
        "diagnose",
        help=(
            "preflight a Pi UART setup; reports parallel readers, byte loss, "
            "and missing FFT4 magics so 'short FFT4 payload before trailer' "
            "warnings can be traced to a root cause"
        ),
    )
    diagnose.add_argument(
        "--port",
        default=None,
        help="Serial device; omitted means auto-detect",
    )
    diagnose.add_argument(
        "--baud",
        default=DEFAULT_BAUD,
        type=int,
        help=f"UART baud rate (default: {DEFAULT_BAUD})",
    )
    diagnose.add_argument(
        "--allow-nondefault-baud",
        action="store_true",
        help=(
            "Allow a baud other than the firmware default after rebuilding/"
            "reflashing the STM32 to match"
        ),
    )
    diagnose.add_argument(
        "--listen",
        default=3.0,
        type=float,
        help="Seconds to passively sample the UART (default: 3.0)",
    )
    diagnose.add_argument(
        "--loopback",
        action="store_true",
        help=(
            "Run a Pi-side loopback self-test instead of listening. Requires "
            "Pi TXD0 (pin 8) shorted to RXD0 (pin 10) and the STM32 "
            "disconnected. Confirms whether the Pi UART path is clean."
        ),
    )
    diagnose.set_defaults(func=diagnose_serial)

    return parser


def _add_common_websocket_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--log-every",
        default=1,
        type=int,
        help="Print progress every N frames",
    )
    parser.add_argument(
        "--ping-interval",
        default=20.0,
        type=float,
        help="Websocket ping interval in seconds",
    )
    parser.add_argument(
        "--ping-timeout",
        default=20.0,
        type=float,
        help="Websocket ping timeout in seconds",
    )
    parser.add_argument(
        "--max-message-size",
        default=16 * 1024 * 1024,
        type=int,
        help="Maximum websocket message size in bytes",
    )


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if hasattr(args, "log_every") and args.log_every <= 0:
        parser.error("--log-every must be greater than 0")
    if hasattr(args, "max_message_size") and args.max_message_size <= 0:
        parser.error("--max-message-size must be greater than 0")
    if args.command == "send":
        if args.max_frames is not None and args.max_frames <= 0:
            parser.error("--max-frames must be greater than 0")
        if args.retry_delay <= 0:
            parser.error("--retry-delay must be greater than 0")
        if args.serial_queue <= 0:
            parser.error("--serial-queue must be greater than 0")
        if args.poll_timeout <= 0:
            parser.error("--poll-timeout must be greater than 0")
        try:
            parse_board_slots(args.poll_slots)
        except ValueError as e:
            parser.error(str(e))
    if args.command == "tunnel":
        for name in ("local_port", "remote_port"):
            if getattr(args, name) <= 0:
                parser.error(f"--{name.replace('_', '-')} must be greater than 0")
        if args.server_alive_interval <= 0:
            parser.error("--server-alive-interval must be greater than 0")
        if args.server_alive_count_max <= 0:
            parser.error("--server-alive-count-max must be greater than 0")
    if args.command == "diagnose" and args.listen <= 0:
        parser.error("--listen must be greater than 0")
    if args.command == "receive" and not args.dry_run:
        missing = [
            name
            for name in ("influx_bucket", "influx_token")
            if not getattr(args, name)
        ]
        if missing:
            flags = ", ".join("--" + name.replace("_", "-") for name in missing)
            parser.error(f"InfluxDB settings required unless --dry-run is used: {flags}")


def _load_websocket_connect() -> Any:
    try:
        from websockets.asyncio.client import connect
    except ImportError as e:
        raise SystemExit(missing_dependency_message("websockets", "send")) from e
    return connect


def _load_websocket_serve() -> Any:
    try:
        from websockets.asyncio.server import serve
    except ImportError as e:
        raise SystemExit(missing_dependency_message("websockets", "receive")) from e
    return serve


def _is_websocket_exception(error: Exception) -> bool:
    try:
        from websockets.exceptions import WebSocketException
    except ImportError:
        return False
    return isinstance(error, WebSocketException)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    return asyncio.run(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
