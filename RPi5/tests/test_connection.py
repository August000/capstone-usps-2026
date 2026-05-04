import re
import struct
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Serial import connection


class FakeSerial:
    def __init__(self, data: bytes):
        self._data = bytearray(data)
        self.written = bytearray()

    def read(self, size: int = 1) -> bytes:
        if not self._data:
            return b""
        chunk = self._data[:size]
        del self._data[:size]
        return bytes(chunk)

    def write(self, data: bytes) -> int:
        self.written.extend(data)
        return len(data)

    def flush(self) -> None:
        return None


def fft2_frame(
    *,
    fft_size: int = 32,
    payload_fft_size: int | None = None,
    axis: int = 0,
    fs_g: int = 2,
    sequence: int = 123,
    board_uid: bytes = b"\x24\x00\x39\x00\x18\x51\x34\x31\x32\x37\x36\x35",
    reserved: bytes = b"\x00\x00\x00",
) -> bytes:
    bins = fft_size // 2 + 1
    payload_bins = (payload_fft_size or fft_size) // 2 + 1
    magnitudes = np.arange(payload_bins, dtype="<f4").tobytes()
    header = struct.pack(
        connection.HEADER_FMT,
        connection.MAGIC,
        2,
        0,
        1,
        axis,
        fft_size,
        bins,
        26_667.0,
        sequence,
        board_uid,
        fs_g,
    )
    if reserved != b"\x00\x00\x00":
        header = header[:-3] + reserved
    return header + magnitudes


def fft3_frame(**kwargs) -> bytes:
    sequence = kwargs.pop("sequence", 123)
    frame = fft2_frame(sequence=sequence, **kwargs)
    frame = frame.replace(connection.MAGIC, connection.MAGIC_V3, 1)
    frame = frame[:4] + bytes([3]) + frame[5:]
    return frame + struct.pack(connection.TRAILER_FMT, connection.TRAILER_MAGIC, sequence)


def fft4_frame(
    *,
    fft_size: int = 1024,
    payload_fft_size: int | None = None,
    axis: int = 0,
    fs_g: int = 2,
    sequence: int = 123,
    board_uid: bytes = b"\x24\x00\x39\x00\x18\x51\x34\x31\x32\x37\x36\x35",
    reserved: bytes = b"\x00\x00\x00",
) -> bytes:
    bins = fft_size // 2 + 1
    payload_bins = (payload_fft_size or fft_size) // 2 + 1
    magnitudes = np.arange(payload_bins, dtype="<f2").tobytes()
    header = struct.pack(
        connection.HEADER_FMT,
        connection.MAGIC_V4,
        4,
        0,
        1,
        axis,
        fft_size,
        bins,
        26_667.0,
        sequence,
        board_uid,
        fs_g,
    )
    if reserved != b"\x00\x00\x00":
        header = header[:-3] + reserved
    return header + magnitudes + struct.pack(
        connection.TRAILER_FMT,
        connection.TRAILER_MAGIC_V4,
        sequence,
    )


def raw4_frame(
    *,
    sample_count: int = 1024,
    axis: int = 0,
    fs_g: int = 2,
    sequence: int = 123,
    board_uid: bytes = b"\x24\x00\x39\x00\x18\x51\x34\x31\x32\x37\x36\x35",
    reserved: bytes = b"\x00\x00\x00",
    corrupt_checksum: bool = False,
) -> bytes:
    samples = np.arange(sample_count, dtype="<i2")
    payload = samples.tobytes()
    checksum = connection.fnv1a32(payload)
    if corrupt_checksum:
        checksum ^= 0x1
    header = struct.pack(
        connection.HEADER_FMT,
        connection.RAW_MAGIC,
        connection.RAW_PROTOCOL_VERSION,
        0,
        1,
        axis,
        sample_count,
        len(payload),
        26_667.0,
        sequence,
        board_uid,
        fs_g,
    )
    if reserved != b"\x00\x00\x00":
        header = header[:-3] + reserved
    trailer = struct.pack(
        connection.RAW_TRAILER_FMT,
        connection.RAW_TRAILER_MAGIC,
        sequence,
        checksum,
    )
    return header + payload + trailer


def status_frame(
    *,
    board_slot: int = 0,
    flags: int = 0,
    board_uid: bytes = b"\x24\x00\x39\x00\x18\x51\x34\x31\x32\x37\x36\x35",
    captures_completed: int = 0,
    protocol_version: int = connection.STATUS_PROTOCOL_VERSION,
) -> bytes:
    return struct.pack(
        connection.STATUS_FMT,
        connection.STATUS_FRAME_MAGIC,
        protocol_version,
        board_slot,
        flags,
        board_uid,
        captures_completed,
    )


class ReadFrameTests(unittest.TestCase):
    def test_default_baud_matches_firmware(self):
        self.assertEqual(connection.DEFAULT_BAUD, 921600)

    def test_rejects_nondefault_baud_without_firmware_override(self):
        with self.assertRaisesRegex(ValueError, "no FFT4 frame magic"):
            connection.validate_uart_baud(230400)

    def test_allows_nondefault_baud_after_firmware_override(self):
        connection.validate_uart_baud(230400, allow_nondefault=True)

    def test_host_defaults_match_firmware_source(self):
        firmware_root = ROOT.parent / "STM32" / "preprocessing" / "Core"
        main_c = (firmware_root / "Src" / "main.c").read_text()
        fft_h = (firmware_root / "Inc" / "fft_processor.h").read_text()

        baud_match = re.search(r"#define\s+UART_BAUD_RATE\s+(\d+)", main_c)
        fft_match = re.search(r"#define\s+FFT_SIZE\s+(\d+)u", fft_h)
        chunk_match = re.search(r"#define\s+UART_TX_CHUNK_BYTES\s+(\d+)u", main_c)
        gap_match = re.search(r"#define\s+UART_TX_CHUNK_GAP_MS\s+(\d+)u", main_c)

        self.assertIsNotNone(baud_match)
        self.assertIsNotNone(fft_match)
        self.assertIsNotNone(chunk_match)
        self.assertIsNotNone(gap_match)
        self.assertEqual(connection.DEFAULT_BAUD, int(baud_match.group(1)))
        self.assertEqual(int(fft_match.group(1)), 1024)
        self.assertEqual(int(chunk_match.group(1)), 256)
        self.assertEqual(int(gap_match.group(1)), 1)

    def test_reads_valid_fft2_frame(self):
        header, magnitudes = connection.read_frame(FakeSerial(fft2_frame()))

        self.assertEqual(header["protocol_version"], 2)
        self.assertEqual(header["board_slot"], 0)
        self.assertEqual(header["board_id"], "32373635")
        self.assertEqual(header["axis_name"], "X")
        self.assertEqual(len(magnitudes), 17)

    def test_reads_default_firmware_sized_fft2_frame(self):
        header, magnitudes = connection.read_frame(FakeSerial(fft4_frame(fft_size=1024)))

        self.assertEqual(header["protocol_version"], 4)
        self.assertEqual(header["fft_size"], 1024)
        self.assertEqual(header["bins"], 513)
        self.assertEqual(len(magnitudes), 513)
        self.assertLess(header["bins"] * 2, 2048)
        np.testing.assert_array_equal(magnitudes, np.arange(513, dtype="<f2").astype(np.float32))

    def test_reads_fft4_full_resolution_with_half_precision_payload(self):
        header, magnitudes = connection.read_frame(FakeSerial(fft4_frame(axis=2)))

        self.assertEqual(header["protocol_version"], 4)
        self.assertEqual(header["axis_name"], "Z")
        self.assertEqual(header["fft_size"], 1024)
        self.assertEqual(header["bins"], 513)
        self.assertEqual(magnitudes.dtype, np.float32)
        np.testing.assert_array_equal(magnitudes, np.arange(513, dtype="<f2").astype(np.float32))

    def test_reads_fft3_frame_with_trailer(self):
        header, magnitudes = connection.read_frame(FakeSerial(fft3_frame(fft_size=1024)))

        self.assertEqual(header["protocol_version"], 3)
        self.assertEqual(header["fft_size"], 1024)
        self.assertEqual(header["bins"], 513)
        self.assertEqual(len(magnitudes), 513)

    def test_recovers_fft3_frame_when_payload_is_larger_than_declared(self):
        frame = fft3_frame(fft_size=1024, payload_fft_size=2048, sequence=456)

        header, magnitudes = connection.read_frame(FakeSerial(frame))

        self.assertEqual(header["protocol_version"], 3)
        self.assertEqual(header["declared_fft_size"], 1024)
        self.assertEqual(header["declared_bins"], 513)
        self.assertEqual(header["fft_size"], 2048)
        self.assertEqual(header["bins"], 1025)
        self.assertEqual(header["frame_sequence"], 456)
        self.assertEqual(header["recovered_extra_payload_bytes"], 2048)
        np.testing.assert_array_equal(magnitudes, np.arange(1025, dtype="<f4"))

    def test_rejects_fft3_bad_trailer_magic(self):
        frame = fft3_frame()[:-connection.TRAILER_SIZE]
        frame += struct.pack(connection.TRAILER_FMT, b"BAD3", 123)

        with self.assertRaisesRegex(
            connection.FrameDecodeError,
            "bad FFT3 trailer magic: BAD3.*seq=123.*N=32.*bins=17",
        ):
            connection.read_frame(FakeSerial(frame))

    def test_resyncs_to_next_frame_after_bad_fft3_trailer(self):
        bad = fft3_frame(sequence=123)[:-connection.TRAILER_SIZE]
        bad += struct.pack(connection.TRAILER_FMT, b"BAD3", 123)
        good = fft3_frame(axis=1, sequence=124)
        ser = FakeSerial(bad + good)

        with self.assertRaisesRegex(connection.FrameDecodeError, "bad FFT3 trailer magic"):
            connection.read_frame(ser)

        header, magnitudes = connection.read_frame(ser)
        self.assertEqual(header["axis_name"], "Y")
        self.assertEqual(header["frame_sequence"], 124)
        self.assertEqual(len(magnitudes), 17)

    def test_resyncs_when_corrupt_payload_consumes_next_magic_prefix(self):
        corrupt = bytearray(fft3_frame(sequence=123))
        del corrupt[connection.HEADER_SIZE + 3]
        good = fft3_frame(axis=2, sequence=124)
        ser = FakeSerial(bytes(corrupt) + good)

        with self.assertRaisesRegex(
            connection.FrameDecodeError,
            "short FFT3 payload.*missing_payload_bytes=1",
        ):
            connection.read_frame(ser)

        header, magnitudes = connection.read_frame(ser)
        self.assertEqual(header["axis_name"], "Z")
        self.assertEqual(header["frame_sequence"], 124)
        self.assertEqual(len(magnitudes), 17)

    def test_resyncs_after_aligned_payload_byte_drop_before_trailer(self):
        corrupt = bytearray(fft3_frame(fft_size=1024, sequence=13))
        del corrupt[connection.HEADER_SIZE + 256 : connection.HEADER_SIZE + 292]
        good = fft3_frame(fft_size=1024, axis=1, sequence=14)
        ser = FakeSerial(bytes(corrupt) + good)

        with self.assertRaisesRegex(
            connection.FrameDecodeError,
            "short FFT3 payload.*seq=13.*missing_payload_bytes=36",
        ):
            connection.read_frame(ser)

        header, magnitudes = connection.read_frame(ser)
        self.assertEqual(header["axis_name"], "Y")
        self.assertEqual(header["frame_sequence"], 14)
        self.assertEqual(len(magnitudes), 513)

    def test_resyncs_after_unaligned_payload_byte_drop_before_trailer(self):
        corrupt = bytearray(fft3_frame(fft_size=1024, sequence=15))
        del corrupt[connection.HEADER_SIZE + 256 : connection.HEADER_SIZE + 289]
        good = fft3_frame(fft_size=1024, axis=1, sequence=16)
        ser = FakeSerial(bytes(corrupt) + good)

        with self.assertRaisesRegex(
            connection.FrameDecodeError,
            "short FFT3 payload.*seq=15.*missing_payload_bytes=33",
        ):
            connection.read_frame(ser)

        header, magnitudes = connection.read_frame(ser)
        self.assertEqual(header["axis_name"], "Y")
        self.assertEqual(header["frame_sequence"], 16)
        self.assertEqual(len(magnitudes), 513)

    def test_resyncs_after_fft4_half_payload_byte_drop_before_trailer(self):
        corrupt = bytearray(fft4_frame(sequence=23))
        del corrupt[connection.HEADER_SIZE + 256 : connection.HEADER_SIZE + 278]
        good = fft4_frame(axis=1, sequence=24)
        ser = FakeSerial(bytes(corrupt) + good)

        with self.assertRaisesRegex(
            connection.FrameDecodeError,
            "short FFT4 payload.*seq=23.*missing_payload_bytes=22",
        ):
            connection.read_frame(ser)

        header, magnitudes = connection.read_frame(ser)
        self.assertEqual(header["protocol_version"], 4)
        self.assertEqual(header["axis_name"], "Y")
        self.assertEqual(header["frame_sequence"], 24)
        self.assertEqual(len(magnitudes), 513)

    def test_rejects_fft3_sequence_mismatch(self):
        frame = fft3_frame()[:-connection.TRAILER_SIZE]
        frame += struct.pack(connection.TRAILER_FMT, connection.TRAILER_MAGIC, 999)

        with self.assertRaisesRegex(connection.FrameDecodeError, "trailer sequence mismatch"):
            connection.read_frame(FakeSerial(frame))

    def test_rejects_nonzero_reserved_bytes(self):
        with self.assertRaisesRegex(ValueError, "nonzero reserved"):
            connection.read_frame(FakeSerial(fft2_frame(reserved=b"\x01\x00\x00")))

    def test_rejects_invalid_axis(self):
        with self.assertRaisesRegex(ValueError, "invalid axis"):
            connection.read_frame(FakeSerial(fft2_frame(axis=9)))

    def test_rejects_invalid_full_scale(self):
        with self.assertRaisesRegex(ValueError, "invalid fs_g"):
            connection.read_frame(FakeSerial(fft2_frame(fs_g=99)))

    def test_rejects_all_ff_uid(self):
        with self.assertRaisesRegex(ValueError, "implausible board_uid"):
            connection.read_frame(FakeSerial(fft2_frame(board_uid=b"\xff" * 12)))


class PollCommandTests(unittest.TestCase):
    def test_build_poll_command_defaults_to_send_grant(self):
        frame = connection.build_poll_command(4, "Y")

        self.assertEqual(
            struct.unpack(connection.POLL_FMT, frame),
            (
                connection.POLL_MAGIC,
                connection.POLL_PROTOCOL_VERSION,
                4,
                connection.POLL_AXIS_MASKS["Y"],
                connection.POLL_COMMAND_SEND,
            ),
        )

    def test_build_poll_command_can_request_status_only(self):
        frame = connection.build_poll_command(2, "all", command="status")

        self.assertEqual(
            struct.unpack(connection.POLL_FMT, frame),
            (
                connection.POLL_MAGIC,
                connection.POLL_PROTOCOL_VERSION,
                2,
                connection.POLL_AXIS_MASKS["all"],
                connection.POLL_COMMAND_STATUS,
            ),
        )

    def test_poll_board_writes_command(self):
        ser = FakeSerial(b"")

        connection.poll_board(ser, 1, "X", command="send")

        self.assertEqual(
            bytes(ser.written),
            connection.build_poll_command(1, "X", command="send"),
        )


class SerialHardeningTests(unittest.TestCase):
    """Cover the new TTY raw-mode forcing and parallel-reader detection."""

    def test_force_raw_tty_is_a_no_op_without_fd(self):
        # FakeSerial has no fileno(), so _force_raw_tty must return cleanly
        # and never raise — open_uart relies on this on non-Linux hosts.
        connection._force_raw_tty(FakeSerial(b""))

    def test_warn_if_parallel_reader_skips_missing_port(self):
        # Must not call fuser/lsof for a path that does not exist.
        connection.warn_if_parallel_reader("/dev/this-port-does-not-exist")

    def test_list_port_holders_returns_empty_for_unknown_port(self):
        holders = connection._list_port_holders("/dev/this-port-does-not-exist")
        self.assertEqual(holders, [])

    def test_list_port_holders_extracts_pids_from_fuser_output_then_resolves_via_proc(self):
        # fuser's exact column layout varies (locale, busybox vs psmisc, with
        # or without -v), so the parser must just pull every plausible PID
        # out of stdout+stderr and verify each against /proc.
        completed = mock.Mock()
        completed.stdout = "2708 \n"
        completed.stderr = "/dev/serial0: 2708\n"
        completed.returncode = 0

        with mock.patch("Serial.connection.shutil.which",
                        side_effect=lambda name: f"/usr/bin/{name}"), \
             mock.patch("Serial.connection.subprocess.run",
                        return_value=completed), \
             mock.patch("Serial.connection.os.path.isdir", return_value=True), \
             mock.patch("Serial.connection._verified_proc_holders",
                        return_value=[{"pid": "2708", "command": "agetty"}]) as proc_mock:
            holders = connection._list_port_holders("/dev/serial0")

        self.assertEqual(holders, [{"pid": "2708", "command": "agetty"}])
        proc_mock.assert_called_once_with("/dev/serial0", ["2708"])

    def test_list_port_holders_skips_caller_pid(self):
        own_pid = str(__import__("os").getpid())
        fuser_text = f"{own_pid} 2708 \n"
        completed = mock.Mock(
            stdout=fuser_text, stderr="", returncode=0
        )

        with mock.patch("Serial.connection.shutil.which",
                        side_effect=lambda name: f"/usr/bin/{name}"), \
             mock.patch("Serial.connection.subprocess.run",
                        return_value=completed), \
             mock.patch("Serial.connection.os.path.isdir", return_value=True), \
             mock.patch("Serial.connection._verified_proc_holders",
                        return_value=[{"pid": "2708", "command": "agetty"}]) as proc_mock:
            connection._list_port_holders("/dev/serial0")

        # Only the non-self PID should reach the /proc verifier.
        self.assertEqual(proc_mock.call_args.args[1], ["2708"])


class StatusFrameTests(unittest.TestCase):
    """STA1 status frame parsing + read_frame's transparent skip behaviour."""

    def test_read_message_decodes_status_flags(self):
        flags = (
            connection.STATUS_FLAG_LINK_OK
            | connection.STATUS_FLAG_TRIGGER_ARMED
            | connection.STATUS_FLAG_TSSP_HIGH
        )
        frame = status_frame(board_slot=3, flags=flags, captures_completed=7)

        msg = connection.read_message(FakeSerial(frame))

        self.assertEqual(msg["kind"], "status")
        self.assertEqual(msg["board_slot"], 3)
        self.assertEqual(msg["flags"], flags)
        self.assertTrue(msg["link_ok"])
        self.assertTrue(msg["trigger_armed"])
        self.assertTrue(msg["tssp_high"])
        self.assertFalse(msg["sensor_active"])
        self.assertFalse(msg["capture_in_progress"])
        self.assertFalse(msg["capture_ready"])
        self.assertFalse(msg["transmitting"])
        self.assertEqual(msg["captures_completed"], 7)
        self.assertEqual(msg["board_id"], "32373635")

    def test_read_frame_transparently_skips_status_frames(self):
        # An STA1 followed by an FFT4 — read_frame should ignore the status
        # frame and return the FFT contents intact.
        wire = status_frame(board_slot=1, flags=connection.STATUS_FLAG_LINK_OK)
        wire += fft4_frame(axis=1, sequence=200)

        header, magnitudes = connection.read_frame(FakeSerial(wire))

        self.assertEqual(header["axis_name"], "Y")
        self.assertEqual(header["frame_sequence"], 200)
        self.assertEqual(len(magnitudes), 513)

    def test_read_message_returns_fft_for_fft_frames(self):
        msg = connection.read_message(FakeSerial(fft4_frame(sequence=42)))

        self.assertEqual(msg["kind"], "fft")
        self.assertEqual(msg["header"]["frame_sequence"], 42)
        self.assertEqual(len(msg["magnitudes"]), 513)

    def test_read_message_decodes_raw4_frame(self):
        msg = connection.read_message(FakeSerial(raw4_frame(axis=2, sequence=77)))

        self.assertEqual(msg["kind"], "raw")
        self.assertEqual(msg["header"]["axis_name"], "Z")
        self.assertEqual(msg["header"]["sample_count"], 1024)
        self.assertEqual(msg["header"]["payload_bytes"], 2048)
        self.assertEqual(msg["header"]["frame_sequence"], 77)
        self.assertEqual(msg["samples"].dtype, np.int16)
        np.testing.assert_array_equal(msg["samples"][:4], np.arange(4, dtype=np.int16))

    def test_read_message_rejects_raw4_checksum_mismatch(self):
        with self.assertRaisesRegex(connection.FrameDecodeError, "RAW4 checksum mismatch"):
            connection.read_message(FakeSerial(raw4_frame(corrupt_checksum=True)))

    def test_read_frame_transparently_skips_raw4_frames(self):
        wire = raw4_frame(axis=1, sequence=199)
        wire += fft4_frame(axis=1, sequence=200)

        header, magnitudes = connection.read_frame(FakeSerial(wire))

        self.assertEqual(header["axis_name"], "Y")
        self.assertEqual(header["frame_sequence"], 200)
        self.assertEqual(len(magnitudes), 513)

    def test_status_size_matches_firmware_layout(self):
        # The wire-size is part of the contract documented in main.c.
        self.assertEqual(connection.STATUS_SIZE, 24)

    def test_format_status_line_includes_link_and_capture_flags(self):
        msg = connection.read_message(
            FakeSerial(
                status_frame(
                    board_slot=5,
                    flags=connection.STATUS_FLAG_LINK_OK
                    | connection.STATUS_FLAG_CAPTURE_IN_PROGRESS
                    | connection.STATUS_FLAG_CAPTURE_READY
                    | connection.STATUS_FLAG_TRANSMITTING,
                    captures_completed=11,
                )
            )
        )

        line = connection.format_status_line(msg)

        self.assertIn("slot5", line)
        self.assertIn("+link", line)
        self.assertIn("+ready", line)
        self.assertIn("+tx", line)
        self.assertIn("+capture", line)
        self.assertIn("-cooldown", line)
        self.assertIn("caps=11", line)


if __name__ == "__main__":
    unittest.main()
