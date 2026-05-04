import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from WebSocket import fft_stream
from Serial import connection
from test_connection import FakeSerial, fft4_frame, raw4_frame


class KernelConsoleFindingsTests(unittest.TestCase):
    def test_flags_console_serial0(self):
        with mock.patch(
            "builtins.open",
            mock.mock_open(read_data="console=serial0,115200 root=foo"),
        ):
            findings = fft_stream._kernel_console_findings("/dev/serial0")
        self.assertTrue(any("kernel console is pinned" in f for f in findings))

    def test_flags_console_ttyama0_through_realpath(self):
        with mock.patch(
            "builtins.open",
            mock.mock_open(read_data="console=ttyAMA0,115200 root=foo"),
        ), mock.patch("os.path.realpath", return_value="/dev/ttyAMA0"):
            findings = fft_stream._kernel_console_findings("/dev/serial0")
        self.assertTrue(any("kernel console is pinned" in f for f in findings))

    def test_no_finding_when_console_is_tty1(self):
        with mock.patch(
            "builtins.open",
            mock.mock_open(read_data="console=tty1 root=foo"),
        ):
            findings = fft_stream._kernel_console_findings("/dev/serial0")
        self.assertEqual(findings, [])

    def test_returns_empty_when_proc_cmdline_missing(self):
        with mock.patch("builtins.open", side_effect=OSError):
            findings = fft_stream._kernel_console_findings("/dev/serial0")
        self.assertEqual(findings, [])


class UartErrorCountersTests(unittest.TestCase):
    def test_returns_empty_dict_when_sys_class_tty_missing(self):
        with mock.patch("os.path.isdir", return_value=False):
            self.assertEqual(fft_stream._read_uart_error_counters("/dev/null"), {})

    def test_reads_counter_files_when_present(self):
        def fake_open(path, *args, **kwargs):
            return mock.mock_open(read_data="42\n")(path, *args, **kwargs)

        with mock.patch("os.path.isdir", return_value=True), \
             mock.patch("os.path.realpath", return_value="/dev/ttyAMA0"), \
             mock.patch("builtins.open", fake_open):
            counters = fft_stream._read_uart_error_counters("/dev/serial0")
        self.assertEqual(
            counters,
            {
                "uart_overrun_errors": 42,
                "uart_frame_errors": 42,
                "uart_break_errors": 42,
                "uart_parity_errors": 42,
            },
        )


class RunSerialDiagnoseTests(unittest.TestCase):
    """End-to-end exercise of _run_serial_diagnose with a fake serial port."""

    class _FakeSerial:
        def __init__(self, data: bytes, baudrate: int = connection.DEFAULT_BAUD):
            self._data = bytearray(data)
            self.baudrate = baudrate

        def read(self, n: int = 1) -> bytes:
            chunk = bytes(self._data[:n])
            del self._data[:n]
            return chunk

    def test_clean_multi_frame_stream_emits_no_findings(self):
        # A healthy setup: 5 complete FFT4 frames in 10 listen-seconds, no
        # bytes lost. The diagnose heuristic should NOT flag low utilisation
        # because all bytes for the seen frames are accounted for.
        stream = b"".join(fft4_frame(sequence=i) for i in range(5))
        ser = self._FakeSerial(stream)

        import io
        from contextlib import redirect_stdout, redirect_stderr
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = fft_stream._run_serial_diagnose(
                ser, port="/dev/fake", listen_seconds=0.1
            )

        # rc == 0 means "no findings" path was taken.
        self.assertEqual(rc, 0, msg=f"output:\n{out.getvalue()}\n{err.getvalue()}")
        self.assertNotIn("findings", out.getvalue())
        self.assertIn("no obvious problems", out.getvalue())

    def test_short_payload_stream_is_flagged(self):
        # Construct a stream where the bytes received are far short of what
        # 2 FFT4 headers would account for.
        good = fft4_frame(sequence=1)
        truncated = fft4_frame(sequence=2)[:200]   # only first 200 bytes
        stream = good + truncated
        ser = self._FakeSerial(stream)

        import io
        from contextlib import redirect_stdout, redirect_stderr
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = fft_stream._run_serial_diagnose(
                ser, port="/dev/fake", listen_seconds=0.1
            )
        self.assertEqual(rc, 1)
        self.assertIn("Bytes are being dropped", out.getvalue())

    def test_zero_bytes_reports_idle_status_expectation_and_extra_findings(self):
        ser = self._FakeSerial(b"")

        import io
        from contextlib import redirect_stdout, redirect_stderr
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = fft_stream._run_serial_diagnose(
                ser,
                port="/dev/fake",
                listen_seconds=0.1,
                extra_findings=["kernel console is pinned to /dev/fake"],
            )

        self.assertEqual(rc, 2)
        combined = out.getvalue() + err.getvalue()
        self.assertIn("POL2 status request or bus grant", combined)
        self.assertIn("--mode status", combined)
        self.assertIn("diagnose --loopback", combined)
        self.assertIn("kernel console is pinned", combined)


class PeekFft4HeaderTests(unittest.TestCase):
    def test_decodes_first_fft4_frame(self):
        frame = fft4_frame(sequence=99, axis=1, fft_size=1024)
        hdr = fft_stream._peek_fft4_header(frame)
        self.assertIsNotNone(hdr)
        self.assertEqual(hdr["protocol_version"], 4)
        self.assertEqual(hdr["fft_size"], 1024)
        self.assertEqual(hdr["bins"], 513)
        self.assertEqual(hdr["frame_sequence"], 99)
        self.assertEqual(hdr["axis"], 1)

    def test_returns_none_for_random_noise(self):
        self.assertIsNone(fft_stream._peek_fft4_header(os.urandom(1024)))

    def test_returns_none_when_buffer_too_small(self):
        # FFT4 magic present but no full header behind it.
        self.assertIsNone(fft_stream._peek_fft4_header(b"FFT4"))


class ValidationTests(unittest.TestCase):
    def test_validate_fft_against_raw_passes_quantized_match(self):
        raw_msg = connection.read_message(FakeSerial(raw4_frame(sequence=7)))
        raw_frame = fft_stream.RawFrame(
            header=raw_msg["header"],
            samples=raw_msg["samples"],
            captured_at_ns=123,
        )
        magnitudes = connection.fft_magnitude_from_raw(
            raw_msg["samples"],
            raw_msg["header"]["fs_g"],
        ).astype(np.float16).astype(np.float32)
        fft_header = {
            "fft_size": raw_msg["header"]["sample_count"],
            "bins": len(magnitudes),
            "axis": raw_msg["header"]["axis"],
            "axis_name": raw_msg["header"]["axis_name"],
            "fs_g": raw_msg["header"]["fs_g"],
            "frame_sequence": raw_msg["header"]["frame_sequence"],
        }

        result = fft_stream.validate_fft_against_raw(raw_frame, fft_header, magnitudes)

        self.assertTrue(result["passed"])

    def test_validate_fft_against_raw_fails_mismatch(self):
        raw_msg = connection.read_message(FakeSerial(raw4_frame(sequence=8)))
        raw_frame = fft_stream.RawFrame(
            header=raw_msg["header"],
            samples=raw_msg["samples"],
            captured_at_ns=123,
        )
        magnitudes = connection.fft_magnitude_from_raw(
            raw_msg["samples"],
            raw_msg["header"]["fs_g"],
        ).astype(np.float16).astype(np.float32)
        magnitudes[3] += 100.0
        fft_header = {
            "fft_size": raw_msg["header"]["sample_count"],
            "bins": len(magnitudes),
            "axis": raw_msg["header"]["axis"],
            "axis_name": raw_msg["header"]["axis_name"],
            "fs_g": raw_msg["header"]["fs_g"],
            "frame_sequence": raw_msg["header"]["frame_sequence"],
        }

        result = fft_stream.validate_fft_against_raw(raw_frame, fft_header, magnitudes)

        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
