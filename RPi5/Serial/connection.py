"""Probe Pi UART traffic or receive FFT magnitude / status frames.

Common Pi 5 connection options:
    RS485 HAT / Pi 5 header UART:
        The HAT converts RS485 to UART and normally connects to the Pi UART.
        Use /dev/serial0 first, with 921600 baud by default.

    USB ST-LINK VCP:
        Plug the Nucleo ST-LINK USB into the Pi and use /dev/ttyACM* or a
        /dev/serial/by-id/*ST* path.

    Pi 5 header UART:
        GND                         <-> STM32 GND
        GPIO 15 pin 10 (RXD0)       <-  STM32 PG14 (USART6_TX)
        GPIO 14 pin 8  (TXD0)       ->  STM32 PG9  (USART6_RX)
        /dev/serial0 is the Raspberry Pi-recommended UART symlink.

Current FFT4 frame wire format (little-endian) emitted by the STM32:
    offset  size        field
      0      4          magic = b"FFT4"
      4      1          protocol_version = 4
      5      1          board_slot      (uint8)    0..6, Pi poll order
      6      1          board_count     (uint8)    expected configured boards
      7      1          axis            (uint8)    0=X, 1=Y, 2=Z
      8      4          fft_size        (uint32)   e.g. 1024
      12      4          bins            (uint32)   = fft_size/2 + 1
     16      4          sample_rate_hz  (float32)
      20      4          frame_sequence  (uint32)   capture-cycle sequence
      24     12          board_uid       (bytes)    STM32 96-bit UID
      36      1          fs_g            (uint8)    sensor full-scale in g
      37      3          reserved
     40  bins*2         magnitudes      (float16[])
    end      4          trailer magic = b"END4"
    end+4    4          frame_sequence  (uint32)

One TSSP58038-triggered burst on the STM32 emits a stream of FFT4 frames in
{X, Y, Z} order for the duration of the 3 second capture window.

STA1 status frame wire format (little-endian, 24 bytes total):
    offset  size        field
      0      4          magic = b"STA1"
      4      1          protocol_version = 1
      5      1          board_slot                 (uint8)
      6      2          flags                      (uint16)
      8     12          board_uid                  (bytes)
     20      4          captures_completed         (uint32)

Flags bitmask:
    bit 0 — sensor_active        (currently sampling on SPI4)
    bit 1 — link_ok              (STM32 saw a Pi POL2 within ~5 s)
    bit 2 — trigger_armed        (waiting for PC_12 to go high)
    bit 3 — cooldown             (in 10 s lock-out after a capture)
    bit 4 — capture_in_progress  (inside the 3 s capture window)
    bit 5 — tssp_high            (PC_12 reads high right now)
    bit 6 — spi_busy             (an SPI4 burst is in flight)

The STM32 emits STA1 only in response to a valid POL2 command addressed to
its slot. Keeping status request/response-only prevents multiple boards from
talking over each other on a shared UART/RS485 bus.

RAW4 raw-sample frame wire format uses the same 40-byte header shape as FFT4:
    offset  size        field
      0      4          magic = b"RAW4"
      4      1          protocol_version = 1
      5      1          board_slot
      6      1          board_count
      7      1          axis
      8      4          sample_count     (uint32)   e.g. 1024
     12      4          payload_bytes    (uint32)   = sample_count*2
     16      4          sample_rate_hz   (float32)
     20      4          frame_sequence   (uint32)
     24     12          board_uid
     36      1          fs_g
     37      3          reserved
     40 sample_count*2  raw int16 samples, little-endian
    end      4          trailer magic = b"RND4"
    end+4    4          frame_sequence  (uint32)
    end+8    4          payload FNV-1a checksum (uint32)
"""

import argparse
import glob
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import serial

LEGACY_HEADER_FMT = "<4sIIfBBxx"
HEADER_FMT  = "<4sBBBBIIfI12sBxxx"
LEGACY_HEADER_SIZE = struct.calcsize(LEGACY_HEADER_FMT)  # 20 bytes
HEADER_SIZE = struct.calcsize(HEADER_FMT)                # 40 bytes
TRAILER_FMT = "<4sI"
TRAILER_SIZE = struct.calcsize(TRAILER_FMT)
LEGACY_MAGIC = b"FFT1"
MAGIC       = b"FFT2"
MAGIC_V3    = b"FFT3"
MAGIC_V4    = b"FFT4"
RAW_MAGIC   = b"RAW4"
RAW_PROTOCOL_VERSION = 1
TRAILER_MAGIC = b"END3"
TRAILER_MAGIC_V4 = b"END4"
RAW_TRAILER_MAGIC = b"RND4"
FRAME_MAGICS = (MAGIC_V4, MAGIC_V3, MAGIC, LEGACY_MAGIC)
RAW_FRAME_MAGICS = (RAW_MAGIC,)
STATUS_FRAME_MAGIC = b"STA1"
STATUS_PROTOCOL_VERSION = 1
STATUS_FMT = "<4sBBH12sI"
STATUS_SIZE = struct.calcsize(STATUS_FMT)                # 24 bytes
RAW_TRAILER_FMT = "<4sII"
RAW_TRAILER_SIZE = struct.calcsize(RAW_TRAILER_FMT)      # 12 bytes
ALL_FRAME_MAGICS = FRAME_MAGICS + RAW_FRAME_MAGICS + (STATUS_FRAME_MAGIC,)
FNV1A32_OFFSET = 2166136261
FNV1A32_PRIME = 16777619
STATUS_FLAG_SENSOR_ACTIVE       = 0x0001
STATUS_FLAG_LINK_OK             = 0x0002
STATUS_FLAG_TRIGGER_ARMED       = 0x0004
STATUS_FLAG_COOLDOWN            = 0x0008
STATUS_FLAG_CAPTURE_IN_PROGRESS = 0x0010
STATUS_FLAG_TSSP_HIGH           = 0x0020
STATUS_FLAG_SPI_BUSY            = 0x0040
STATUS_FLAG_CAPTURE_READY       = 0x0080
STATUS_FLAG_TRANSMITTING        = 0x0100
POLL_MAGIC = b"POL2"
POLL_PROTOCOL_VERSION = 1
POLL_FMT = "<4sBBBB"
POLL_SIZE = struct.calcsize(POLL_FMT)
POLL_AXIS_MASKS = {"X": 0x01, "Y": 0x02, "Z": 0x04, "all": 0x07}
POLL_COMMAND_STATUS = 0
POLL_COMMAND_SEND = 1
POLL_COMMANDS = {"status": POLL_COMMAND_STATUS, "send": POLL_COMMAND_SEND}
MAX_MICROCONTROLLERS = 7
AXIS_NAMES  = {0: "X", 1: "Y", 2: "Z"}
AXIS_ORDER = ("X", "Y", "Z")
VALID_FS_G = {2, 4, 8, 16}
MIN_SAMPLE_RATE_HZ = 1_000.0
MAX_SAMPLE_RATE_HZ = 1_000_000.0
MIN_FFT_SIZE = 32
MAX_FFT_SIZE = 8192
DEFAULT_BAUD = 921600
DEFAULT_PING_INTERVAL_S = 2.0
PUSHBACK_ATTR = "_fft_serial_pushback"

# Candidate UART device paths/globs, in order of preference. Prefer the Pi
# header UART because the RS485 HAT converts the bus to UART on the Pi pins.
DEFAULT_PORT_CANDIDATES = (
    "/dev/serial0",
    "/dev/ttyAMA0",
    "/dev/ttyAMA10",
    "/dev/ttyS0",
    "/dev/ttyUSB0",
    "/dev/ttyUSB1",
    "/dev/serial/by-id/*STMicroelectronics*",
    "/dev/serial/by-id/*ST-LINK*",
    "/dev/serial/by-id/*ST_LINK*",
    "/dev/serial/by-id/*STM32*",
    "/dev/ttyACM0",
    "/dev/ttyACM1",
)


def candidate_ports():
    """Yield existing candidate ports, expanding glob patterns."""
    seen: set[str] = set()
    for candidate in DEFAULT_PORT_CANDIDATES:
        matches = sorted(glob.glob(candidate)) if glob.has_magic(candidate) else [candidate]
        for path in matches:
            if path not in seen and os.path.exists(path):
                seen.add(path)
                yield path


def pick_port(explicit: str | None) -> str:
    """Return a serial device path. If the user passed --port, honour it
    verbatim (and let open() raise if it's missing). Otherwise probe the
    known candidates and return the first one that exists."""
    if explicit:
        return explicit
    for path in candidate_ports():
        return path
    tried = ", ".join(DEFAULT_PORT_CANDIDATES)
    raise SystemExit(
        "No UART device found. Tried: " + tried + "\n"
        "For an RS485 HAT, enable the Pi UART and pass --port /dev/serial0.\n"
        "For USB serial, run `ls /dev/ttyUSB* /dev/ttyACM* /dev/serial/by-id/*`."
    )


def print_candidate_ports() -> None:
    """Print the candidate serial ports that currently exist."""
    found = list(candidate_ports())
    if found:
        print("Detected candidate serial ports:")
        for path in found:
            print(f"  {path}")
    else:
        print("No candidate serial ports found.")


def open_uart(port: str, baud: int) -> serial.Serial:
    """Open the UART with 8N1 settings, forced into a binary-clean raw mode.

    On Linux/macOS, also warn when a parallel reader (typically a serial-getty
    login shell, or a previous ``fft_stream send`` left suspended with Ctrl-Z)
    holds the same device: a parallel reader silently steals a few bytes out
    of every frame, which shows up as the ``short FFT4 payload before
    trailer`` warning even though framing, chunking, and baud are all correct.

    After opening we take a TIOCEXCL exclusive advisory lock so any *future*
    open of the same device by another process fails fast instead of starting
    a second silent reader.
    """
    warn_if_parallel_reader(port)

    ser = serial.Serial(
        port=port,
        baudrate=baud,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE,
        bytesize=serial.EIGHTBITS,
        rtscts=False,
        dsrdtr=False,
        xonxoff=False,
        timeout=1,
    )

    _force_raw_tty(ser)
    _claim_exclusive(ser)
    try:
        ser.reset_input_buffer()
    except (serial.SerialException, OSError):
        pass
    return ser


def _claim_exclusive(ser: serial.Serial) -> None:
    """Best-effort TIOCEXCL so a stale background process can't reopen us.

    TIOCEXCL is advisory — root and existing opens are unaffected — but it
    converts the silent byte-stealing failure mode (two processes draining
    the same TTY) into a loud ``Device or resource busy`` on the second
    open, which is much easier to debug.
    """
    fd = getattr(ser, "fileno", lambda: None)()
    if fd is None:
        return
    try:
        import fcntl
        import termios
    except ImportError:
        return
    tiocexcl = getattr(termios, "TIOCEXCL", None)
    if tiocexcl is None:
        return
    try:
        fcntl.ioctl(fd, tiocexcl)
    except OSError:
        # Already held exclusively, or kernel doesn't support it on this
        # device — either way, leave the open as-is and rely on the
        # parallel-reader warning above.
        pass


def _force_raw_tty(ser: serial.Serial) -> None:
    """Belt-and-braces termios raw-mode setup.

    pyserial already disables most line-discipline transformations, but a
    /dev/serial0 device that previously hosted a getty can return from
    ``serial.Serial(...)`` with stray ``IXANY``, ``BRKINT``, or canonical-mode
    flags still set on the TTY. Any one of those will silently mangle bytes
    inside an FFT payload (which is dominated by control-range values), so
    stamp the line with a known-clean configuration before we start reading.
    """
    fd = getattr(ser, "fileno", lambda: None)()
    if fd is None:
        return
    try:
        import termios
    except ImportError:
        return

    try:
        attrs = termios.tcgetattr(fd)
    except termios.error:
        return

    iflag, oflag, cflag, lflag, ispeed, ospeed, cc = attrs
    iflag &= ~(
        termios.IGNBRK
        | termios.BRKINT
        | termios.PARMRK
        | termios.ISTRIP
        | termios.INLCR
        | termios.IGNCR
        | termios.ICRNL
        | termios.IXON
        | termios.IXOFF
    )
    if hasattr(termios, "IXANY"):
        iflag &= ~termios.IXANY
    if hasattr(termios, "IUCLC"):
        iflag &= ~termios.IUCLC
    if hasattr(termios, "IUTF8"):
        iflag &= ~termios.IUTF8
    oflag &= ~termios.OPOST
    lflag &= ~(
        termios.ECHO
        | termios.ECHONL
        | termios.ICANON
        | termios.ISIG
        | termios.IEXTEN
    )
    cflag &= ~(termios.CSIZE | termios.PARENB)
    cflag |= termios.CS8 | termios.CREAD | termios.CLOCAL
    cc[termios.VMIN] = 0
    cc[termios.VTIME] = 0
    try:
        termios.tcsetattr(fd, termios.TCSANOW, [iflag, oflag, cflag, lflag,
                                                 ispeed, ospeed, cc])
    except termios.error:
        pass

    try:
        termios.tcflush(fd, termios.TCIOFLUSH)
    except termios.error:
        pass


def warn_if_parallel_reader(port: str) -> None:
    """Print a warning if another process is currently holding ``port``.

    A parallel reader is the most common cause of mid-payload byte loss on
    Raspberry Pi setups: it grabs a few bytes between our reads and our
    parser then sees the trailer arrive earlier than the declared bin count.
    The two scenarios we tailor the message for:

    * ``getty``/``agetty`` — systemd's serial-getty login shell.
    * ``python``/``python3`` — typically a previous ``fft_stream send`` that
      was suspended with Ctrl-Z (or backgrounded) and is still holding the
      device. Our caller's PID is filtered out before we see this list.
    """
    if not os.path.exists(port):
        return
    holders = _list_port_holders(port)
    if not holders:
        return

    summary = ", ".join(
        f"{entry.get('command') or 'unknown'}(pid={entry.get('pid')})"
        for entry in holders
    )
    device = os.path.basename(os.path.realpath(port))

    commands = {
        (entry.get("command") or "").lower() for entry in holders
    }
    looks_like_getty = any(name in commands for name in
                           ("agetty", "getty", "mgetty"))
    looks_like_python = any(
        name == "python" or name.startswith("python") for name in commands
    )

    suggestions: list[str] = []
    if looks_like_python:
        pids = " ".join(
            entry["pid"] for entry in holders
            if (entry.get("command") or "").lower().startswith("python")
        )
        suggestions.append(
            "looks like another fft_stream is still holding the port "
            "(suspended with Ctrl-Z, backgrounded with &, or just a "
            "second terminal). Resume and quit it, or kill it directly:"
        )
        suggestions.append(f"  fg                    # if it's a stopped job in this shell")
        suggestions.append(f"  kill {pids}".rstrip())
    if looks_like_getty:
        suggestions.append("looks like serial-getty is still attached:")
        suggestions.append(
            f"  sudo systemctl disable --now serial-getty@{device}.service"
        )
        suggestions.append(
            "  # or: sudo raspi-config -> Interface Options -> Serial Port"
        )
        suggestions.append(
            "  #     login shell over serial: No, hardware serial: Yes"
        )
    if not suggestions:
        suggestions.append(
            f"identify and stop the holder, e.g. sudo fuser -v {port} "
            "and then kill the offending PID."
        )
    suggestions.append(f"  # then verify with: sudo fuser -v {port}")

    print(
        f"[warn] another process is holding {port}: {summary}. "
        "Disable it or bytes will be silently stolen mid-frame.\n"
        + "\n".join(suggestions),
        file=sys.stderr,
    )


def _list_port_holders(port: str) -> list[dict[str, str]]:
    """Return [{pid, command}] for every other process holding ``port`` open.

    Strategy:
      1. Use ``fuser`` to enumerate PIDs (its plain stdout form is one PID
         per held FD, well-defined across psmisc and busybox).
      2. Resolve each PID's command name from ``/proc/<pid>/comm`` so the
         display does not depend on the often-locale-dependent ``fuser -v``
         column layout.
      3. On non-Linux hosts (no ``/proc``), fall back to ``lsof -Fpc``.

    Filters out the caller's own PID so that ``open_uart`` -> ``warn_if_*``
    does not warn about the user's own ``fft_stream`` invocation.
    """
    own_pid = str(os.getpid())
    pids: list[str] = []
    fuser = shutil.which("fuser")
    if fuser is not None:
        try:
            result = subprocess.run(
                [fuser, port],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
        except (OSError, subprocess.SubprocessError):
            result = None
        if result is not None:
            # fuser prints PIDs separated by whitespace (sometimes one per
            # line, sometimes space-separated, sometimes prefixed by
            # "<port>:" on stderr). Pull every plausible PID out and verify
            # against /proc.
            text = (result.stdout or "") + "\n" + (result.stderr or "")
            for token in re.findall(r"\b\d+\b", text):
                if token != own_pid and token not in pids:
                    pids.append(token)

    if pids and os.path.isdir("/proc"):
        return _verified_proc_holders(port, pids)

    lsof = shutil.which("lsof")
    if lsof is None:
        return []
    try:
        result = subprocess.run(
            [lsof, "-Fpc", port],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []

    holders: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for line in result.stdout.splitlines():
        if not line:
            continue
        tag, value = line[0], line[1:]
        if tag == "p":
            if current and current.get("pid") != own_pid:
                holders.append(current)
            current = {"pid": value}
        elif tag == "c":
            current["command"] = value
    if current and current.get("pid") != own_pid:
        holders.append(current)
    return holders


def _verified_proc_holders(port: str, pids: list[str]) -> list[dict[str, str]]:
    """Filter ``pids`` to ones still holding ``port`` and resolve their names.

    Looks up each PID in ``/proc`` so the displayed command is the real
    process name (``agetty``, ``minicom``, ``screen``, etc.) rather than
    whatever column ``fuser -v`` happened to land on for this locale.
    """
    target_paths = {os.path.realpath(port), port}
    holders: list[dict[str, str]] = []
    for pid in pids:
        comm_path = f"/proc/{pid}/comm"
        try:
            with open(comm_path, encoding="utf-8") as f:
                command = f.read().strip()
        except OSError:
            continue

        fd_dir = f"/proc/{pid}/fd"
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            holders.append({"pid": pid, "command": command or "unknown"})
            continue

        for fd in fds:
            try:
                target = os.readlink(os.path.join(fd_dir, fd))
            except OSError:
                continue
            if target in target_paths:
                holders.append({"pid": pid, "command": command or "unknown"})
                break

    return holders


def validate_uart_baud(baud: int, *, allow_nondefault: bool = False) -> None:
    """Reject baud settings that are known to disagree with this firmware tree."""
    if int(baud) <= 0:
        raise ValueError("--baud must be greater than 0")
    if int(baud) == DEFAULT_BAUD or allow_nondefault:
        return
    raise ValueError(
        f"--baud {baud} does not match the STM32 firmware UART_BAUD_RATE "
        f"({DEFAULT_BAUD}). At the wrong baud the Pi still receives bytes, "
        "but they decode as noise so no FFT4 frame magic is ever found. "
        f"Use --baud {DEFAULT_BAUD}, or rebuild/reflash the STM32 with the "
        "same baud and pass --allow-nondefault-baud."
    )


def print_serial_error(action: str, port: str, error: serial.SerialException) -> None:
    """Print actionable serial-port help instead of a traceback."""
    message = str(error)
    lower_message = message.lower()

    print(f"[error] Could not {action} {port}: {message}", file=sys.stderr)

    if "permission denied" in lower_message or "errno 13" in lower_message:
        print(
            "\nPermission fix:\n"
            "  sudo usermod -a -G dialout $USER\n"
            "  # then log out and back in, or reboot\n\n"
            "Temporary test without changing groups:\n"
            f"  sudo python3 main.py --port {port} --baud {DEFAULT_BAUD}\n",
            file=sys.stderr,
        )
        return

    if (
        "device or resource busy" in lower_message
        or "errno 16" in lower_message
    ):
        print(
            "\nAnother process already has an exclusive open on this port. "
            "Most often that's a previous fft_stream send that was suspended "
            "with Ctrl-Z, or a serial-getty login shell.\n\n"
            "Find and stop the holder:\n"
            f"  sudo fuser -v {port}\n"
            "  jobs -l           # 'Stopped' fft_stream? -> fg, then Ctrl-C\n"
            f"  kill <pid>        # from the fuser output above\n",
            file=sys.stderr,
        )
        return

    if (
        "returned no data" in lower_message
        or "device disconnected" in lower_message
        or "multiple access" in lower_message
    ):
        print(
            "\nThe Pi received bytes before the serial port stopped responding. "
            "That usually means the device disconnected/reset, another process "
            "opened the same port, or the serial console is still attached.\n\n"
            "Checks to run on the Pi:\n"
            f"  sudo fuser -v {port}\n"
            "  ls -l /dev/serial0\n"
            "  sudo raspi-config\n"
            "    Interface Options -> Serial Port -> login shell: No, hardware: Yes\n",
            file=sys.stderr,
        )


def read_exact(ser: serial.Serial, n: int) -> bytes:
    """Read exactly n bytes from the serial port, or raise on timeout."""
    buf = bytearray()
    while len(buf) < n:
        chunk = _read_serial(ser, n - len(buf))
        if not chunk:
            raise TimeoutError(f"UART timeout after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


class FrameDecodeError(ValueError):
    """An FFT frame was found but failed structural validation."""

    def __init__(
        self,
        reason: str,
        *,
        fft_size: int | None = None,
        bins: int | None = None,
        frame_sequence: int | None = None,
        trailer_bytes: bytes | None = None,
        actual_payload_bytes: int | None = None,
        payload_bytes_per_bin: int = 4,
    ) -> None:
        details: list[str] = []
        if frame_sequence is not None:
            details.append(f"seq={frame_sequence}")
        if fft_size is not None:
            details.append(f"N={fft_size}")
        if bins is not None:
            payload_bytes = int(bins) * payload_bytes_per_bin
            frame_bytes = HEADER_SIZE + payload_bytes + TRAILER_SIZE
            details.append(f"bins={bins}")
            details.append(f"bytes_per_bin={payload_bytes_per_bin}")
            details.append(f"payload_bytes={payload_bytes}")
            details.append(f"frame_bytes={frame_bytes}")
            if actual_payload_bytes is not None:
                details.append(f"actual_payload_bytes={actual_payload_bytes}")
                details.append(
                    f"missing_payload_bytes={payload_bytes - actual_payload_bytes}"
                )
                if actual_payload_bytes % payload_bytes_per_bin == 0:
                    details.append(
                        f"actual_bins={actual_payload_bytes // payload_bytes_per_bin}"
                    )
        if trailer_bytes is not None:
            details.append(f"trailer_hex={trailer_bytes.hex(' ')}")
            details.append(f"trailer_ascii={ascii_preview(trailer_bytes)}")
        message = reason
        if details:
            message = f"{reason} ({', '.join(details)})"
        super().__init__(message)


def _pushback_buffer(ser: serial.Serial) -> bytearray:
    buf = getattr(ser, PUSHBACK_ATTR, None)
    if buf is None:
        buf = bytearray()
        setattr(ser, PUSHBACK_ATTR, buf)
    return buf


def _read_serial(ser: serial.Serial, size: int = 1) -> bytes:
    """Read bytes, honoring parser pushback from a previous failed frame."""
    buf = _pushback_buffer(ser)
    if buf:
        chunk = bytes(buf[:size])
        del buf[:size]
        if len(chunk) == size:
            return chunk
        return chunk + ser.read(size - len(chunk))
    return ser.read(size)


def _pushback_serial(ser: serial.Serial, data: bytes) -> None:
    if not data:
        return
    buf = _pushback_buffer(ser)
    buf[:0] = data


def _recover_possible_frame_magic(ser: serial.Serial, data: bytes) -> bool:
    """Push back a possible frame magic prefix/suffix consumed during failure.

    A short/corrupt frame can make the fixed-size trailer read consume the
    first byte(s) of the next header. Preserving those bytes lets the next
    read_frame() call resync on that immediately following frame.
    """
    for start in range(len(data)):
        suffix = data[start:]
        if any(
            magic.startswith(suffix) or suffix.startswith(magic)
            for magic in FRAME_MAGICS + RAW_FRAME_MAGICS
        ):
            _pushback_serial(ser, suffix)
            return True
    return False


def ascii_preview(data: bytes) -> str:
    """Return a printable ASCII view for raw UART probe output."""
    return "".join(chr(b) if 32 <= b < 127 else "." for b in data)


def probe_raw_uart(ser: serial.Serial, chunk_size: int = 64) -> int:
    """Print raw bytes as they arrive so wiring/baud can be verified."""
    total = 0
    last_notice = time.monotonic()
    print("Raw UART probe active. Waiting for bytes. Ctrl-C to stop.")
    while True:
        try:
            chunk = ser.read(chunk_size)
        except serial.SerialException as e:
            if total:
                print(
                    f"[info] UART traffic was detected before the read stopped "
                    f"({total} total byte(s)).",
                    file=sys.stderr,
                )
            print_serial_error("read from", ser.portstr, e)
            return 2

        now = time.monotonic()
        if chunk:
            total += len(chunk)
            timestamp = datetime.now().isoformat(timespec="seconds")
            print(
                f"[{timestamp}] +{len(chunk)} bytes total={total} "
                f"hex={chunk.hex(' ')} ascii={ascii_preview(chunk)}"
            )
            last_notice = now
            continue
        if now - last_notice >= 5.0:
            print(
                "[wait] no UART bytes yet; check RS485 A/B polarity, common "
                "ground, HAT UART enable, port, and baud rate",
                file=sys.stderr,
            )
            last_notice = now


def sync_to_magic(ser: serial.Serial, *, idle_timeout: float | None = None) -> bytes:
    """Consume bytes until a RAW, FFT, or STA1 frame magic has been matched.
    Leaves the read pointer positioned right after the magic and returns it."""
    window = bytearray(max(len(magic) for magic in ALL_FRAME_MAGICS))
    discarded = 0
    started_at = time.monotonic()
    last_notice = time.monotonic()
    while True:
        b = _read_serial(ser, 1)
        now = time.monotonic()
        if not b:
            if idle_timeout is not None and now - started_at >= idle_timeout:
                raise TimeoutError("UART timeout waiting for FFT frame magic")
            if now - last_notice >= 5.0:
                baud = getattr(ser, "baudrate", "unknown")
                print(
                    "[wait] no RAW/FFT/STA1 frame yet; the STM32 only emits "
                    "RAW4/FFT4 after a TSSP58038-triggered capture and Pi bus "
                    "grant, so a quiet wire while idle is expected. If poll/status "
                    "mode also misses STA1 replies, check port/wiring and "
                    f"that baud matches firmware ({DEFAULT_BAUD}; current={baud})",
                    file=sys.stderr,
                )
                last_notice = now
            continue   # idle; keep trying
        # Shift-in the new byte (rolling 4-byte window).
        discarded += 1
        window[:-1] = window[1:]
        window[-1]  = b[0]
        for magic in ALL_FRAME_MAGICS:
            if bytes(window[-len(magic):]) == magic:
                if discarded > len(magic):
                    label = magic.decode("ascii", errors="replace")
                    skipped = discarded - len(magic)
                    print(
                        f"[sync] skipped {skipped} byte(s) before {label}",
                        file=sys.stderr,
                    )
                return magic
        if now - last_notice >= 5.0:
            baud = getattr(ser, "baudrate", "unknown")
            print(
                f"[wait] skipped {discarded} byte(s) while waiting for a RAW/FFT/STA1 "
                f"frame (check baud: firmware={DEFAULT_BAUD}, current={baud})",
                file=sys.stderr,
            )
            last_notice = now


def board_id_from_uid(uid: bytes | str | None) -> str:
    """Return a compact printable board ID from the 96-bit STM32 UID."""
    if uid is None:
        return "legacy"
    uid_hex = uid if isinstance(uid, str) else uid.hex().upper()
    return uid_hex[-8:] if uid_hex else "unknown"


def validate_frame_header(
    *,
    fft_size: int,
    bins: int,
    fs_hz: float,
    axis: int,
    fs_g: int,
    reserved: bytes = b"",
    board_uid: bytes | None = None,
) -> None:
    """Reject headers that are structurally valid but implausible."""
    if fft_size & (fft_size - 1) != 0:
        raise ValueError(f"implausible header: N={fft_size} is not a power of two")
    if bins != fft_size // 2 + 1 or not (MIN_FFT_SIZE <= fft_size <= MAX_FFT_SIZE):
        raise ValueError(f"implausible header: N={fft_size} bins={bins}")
    if not MIN_SAMPLE_RATE_HZ <= float(fs_hz) <= MAX_SAMPLE_RATE_HZ:
        raise ValueError(f"implausible sample_rate_hz={fs_hz:g}")
    if axis not in AXIS_NAMES:
        raise ValueError(f"invalid axis={axis}")
    if fs_g not in VALID_FS_G:
        raise ValueError(f"invalid fs_g={fs_g}")
    if reserved and any(reserved):
        raise ValueError(f"nonzero reserved header bytes: {reserved.hex()}")
    if board_uid is not None and (
        board_uid == (b"\x00" * len(board_uid))
        or board_uid == (b"\xff" * len(board_uid))
    ):
        raise ValueError(f"implausible board_uid={board_uid.hex().upper()}")


def validate_raw_header(
    *,
    sample_count: int,
    payload_bytes: int,
    fs_hz: float,
    axis: int,
    fs_g: int,
    reserved: bytes = b"",
    board_uid: bytes | None = None,
) -> None:
    """Reject RAW4 headers that are structurally valid but implausible."""
    if sample_count & (sample_count - 1) != 0:
        raise ValueError(
            f"implausible RAW4 header: sample_count={sample_count} is not a power of two"
        )
    if not (MIN_FFT_SIZE <= sample_count <= MAX_FFT_SIZE):
        raise ValueError(f"implausible RAW4 sample_count={sample_count}")
    if int(payload_bytes) != int(sample_count) * 2:
        raise ValueError(
            f"RAW4 payload_bytes={payload_bytes} does not match sample_count={sample_count}"
        )
    if not MIN_SAMPLE_RATE_HZ <= float(fs_hz) <= MAX_SAMPLE_RATE_HZ:
        raise ValueError(f"implausible RAW4 sample_rate_hz={fs_hz:g}")
    if axis not in AXIS_NAMES:
        raise ValueError(f"invalid RAW4 axis={axis}")
    if fs_g not in VALID_FS_G:
        raise ValueError(f"invalid RAW4 fs_g={fs_g}")
    if reserved and any(reserved):
        raise ValueError(f"nonzero RAW4 reserved header bytes: {reserved.hex()}")
    if board_uid is not None and (
        board_uid == (b"\x00" * len(board_uid))
        or board_uid == (b"\xff" * len(board_uid))
    ):
        raise ValueError(f"implausible RAW4 board_uid={board_uid.hex().upper()}")


def fnv1a32(data: bytes | bytearray | memoryview) -> int:
    """Return the 32-bit FNV-1a checksum used by RAW4 trailers."""
    checksum = FNV1A32_OFFSET
    for value in memoryview(data).cast("B"):
        checksum ^= int(value)
        checksum = (checksum * FNV1A32_PRIME) & 0xFFFFFFFF
    return checksum


def sensitivity_g_per_lsb(fs_g: int) -> float:
    """Return the IIS3DWB sensitivity for the configured full-scale."""
    sensitivities = {
        2: 0.061e-3,
        4: 0.122e-3,
        8: 0.244e-3,
        16: 0.488e-3,
    }
    try:
        return sensitivities[int(fs_g)]
    except KeyError as e:
        raise ValueError(f"invalid fs_g={fs_g}") from e


def fft_magnitude_from_raw(raw_samples: np.ndarray, fs_g: int) -> np.ndarray:
    """Mirror the STM32 FFT pipeline for validation.

    The firmware converts int16 counts to g, removes DC, applies a periodic
    Hann window, runs a real FFT, and compares single-sided magnitudes.
    """
    values = np.asarray(raw_samples, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("raw_samples must be a 1D array")
    sample_count = int(values.shape[0])
    validate_raw_header(
        sample_count=sample_count,
        payload_bytes=sample_count * 2,
        fs_hz=MIN_SAMPLE_RATE_HZ,
        axis=0,
        fs_g=int(fs_g),
    )

    values = values * np.float32(sensitivity_g_per_lsb(int(fs_g)))
    values = values - np.mean(values, dtype=np.float64).astype(np.float32)
    n = np.arange(sample_count, dtype=np.float32)
    window = np.float32(0.5) * (
        np.float32(1.0)
        - np.cos((np.float32(2.0 * np.pi) * n) / np.float32(sample_count))
    )
    spectrum = np.fft.rfft((values * window).astype(np.float32))
    return np.abs(spectrum).astype(np.float32)


def board_label(header: dict) -> str:
    """Return a short human label for a decoded board header."""
    board_id = str(header.get("board_id", "legacy"))
    slot = header.get("board_slot")
    if slot is None:
        return board_id
    return f"slot{int(slot)}:{board_id}"


def _fft_size_from_bins(bins: int) -> int:
    return 2 * (int(bins) - 1)


def _decode_ascii_field(data: bytes) -> str:
    return data.decode("ascii", errors="replace").rstrip("\x00")


def _trailer_magic_for_frame(frame_magic: bytes) -> bytes:
    return TRAILER_MAGIC_V4 if frame_magic == MAGIC_V4 else TRAILER_MAGIC


def _payload_bytes_per_bin(frame_magic: bytes) -> int:
    return 2 if frame_magic == MAGIC_V4 else 4


def _find_frame_trailer(
    data: bytes,
    frame_sequence: int,
    *,
    trailer_magic: bytes,
    alignment: int | None,
) -> int | None:
    """Return index of trailer magic + matching sequence inside data, if present."""
    search_from = 0
    while True:
        trailer_index = data.find(trailer_magic, search_from)
        if trailer_index == -1:
            return None
        if len(data) < trailer_index + TRAILER_SIZE:
            return None
        if alignment is not None and trailer_index % alignment != 0:
            search_from = trailer_index + 1
            continue

        _, trailer_sequence = struct.unpack(
            TRAILER_FMT,
            data[trailer_index : trailer_index + TRAILER_SIZE],
        )
        if trailer_sequence == frame_sequence:
            return trailer_index
        search_from = trailer_index + 1


def _recover_payload_to_trailer(
    ser: serial.Serial,
    *,
    bad_trailer_bytes: bytes,
    frame_sequence: int,
    declared_bins: int,
    trailer_magic: bytes,
    payload_bytes_per_bin: int,
) -> tuple[bytes | None, bool]:
    """Return extra payload bytes when the trailer appears after declared bins.

    This catches stale Pi/firmware FFT-size mismatches without accepting a
    frame unless the recovered trailer sequence matches the header.
    The bool is True when bytes from the next frame were pushed back.
    """
    max_bins = MAX_FFT_SIZE // 2 + 1
    max_extra_payload_bytes = (max_bins - int(declared_bins)) * payload_bytes_per_bin
    if max_extra_payload_bytes <= 0:
        return None, False

    scan = bytearray(bad_trailer_bytes)
    max_scan_bytes = max_extra_payload_bytes + TRAILER_SIZE
    search_from = 0

    while len(scan) <= max_scan_bytes:
        trailer_index = _find_frame_trailer(
            scan[search_from:],
            frame_sequence,
            trailer_magic=trailer_magic,
            alignment=payload_bytes_per_bin,
        )
        if trailer_index is not None:
            trailer_index += search_from
            if len(scan) < trailer_index + TRAILER_SIZE:
                try:
                    scan.extend(read_exact(ser, trailer_index + TRAILER_SIZE - len(scan)))
                except TimeoutError:
                    return None, False
                continue

            return bytes(scan[:trailer_index]), False

        next_magic_indexes = [
            index
            for magic in FRAME_MAGICS
            if (index := scan.find(magic)) != -1
        ]
        if next_magic_indexes:
            _pushback_serial(ser, bytes(scan[min(next_magic_indexes) :]))
            return None, True

        if len(scan) >= max_scan_bytes:
            break

        try:
            scan.extend(read_exact(ser, 1))
        except TimeoutError:
            return None, False

    return None, False


def axis_mask(axis: str | None) -> int:
    """Return the POL2 axis bitmask for X, Y, Z, or all."""
    if axis is None:
        return POLL_AXIS_MASKS["all"]
    axis_name = str(axis).strip().upper()
    if axis_name == "ALL":
        axis_name = "all"
    if axis_name not in POLL_AXIS_MASKS:
        raise ValueError("axis must be X, Y, Z, all, or None")
    return POLL_AXIS_MASKS[axis_name]


def expected_axes_from_mask(mask: int) -> tuple[str, ...]:
    """Return axis names expected from a POL2 request mask."""
    return tuple(
        axis_name
        for axis_name in AXIS_ORDER
        if (mask & POLL_AXIS_MASKS[axis_name]) != 0
    )


def poll_command_code(command: str | int = "send") -> int:
    """Return the POL2 command byte for status-only or bus-grant sends."""
    if isinstance(command, int):
        code = int(command)
    else:
        name = str(command).strip().lower()
        if name not in POLL_COMMANDS:
            raise ValueError("command must be status or send")
        code = POLL_COMMANDS[name]
    if code not in POLL_COMMANDS.values():
        raise ValueError("command must be status or send")
    return code


def build_poll_command(
    board_slot: int,
    axis: str | None = "all",
    *,
    command: str | int = "send",
) -> bytes:
    """Build a Pi-to-STM32 POL2 command for one board slot.

    command="status" refreshes heartbeat and requests STA1 only.
    command="send" grants the slot permission to transmit its stored capture.
    """
    slot = int(board_slot)
    if not 0 <= slot < MAX_MICROCONTROLLERS:
        raise ValueError(f"board_slot must be 0..{MAX_MICROCONTROLLERS - 1}")
    return struct.pack(
        POLL_FMT,
        POLL_MAGIC,
        POLL_PROTOCOL_VERSION,
        slot,
        axis_mask(axis),
        poll_command_code(command),
    )


def poll_board(
    ser: serial.Serial,
    board_slot: int,
    axis: str | None = "all",
    *,
    command: str | int = "send",
) -> None:
    """Send one POL2 command to a board slot."""
    ser.write(build_poll_command(board_slot, axis, command=command))
    ser.flush()


def parse_board_slots(value: str | None) -> tuple[int, ...] | None:
    """Parse a comma/range slot list such as '0', '0,2,4', or '0-6'."""
    if value is None:
        return None
    text = value.strip().lower()
    if not text or text in {"none", "off", "passive"}:
        return None
    if text == "all":
        return tuple(range(MAX_MICROCONTROLLERS))

    slots: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise ValueError("board slot ranges must be ascending")
            slots.extend(range(start, end + 1))
        else:
            slots.append(int(part))

    unique_slots = tuple(dict.fromkeys(slots))
    for slot in unique_slots:
        if not 0 <= slot < MAX_MICROCONTROLLERS:
            raise ValueError(f"board slots must be 0..{MAX_MICROCONTROLLERS - 1}")
    return unique_slots


def parse_status_flags(flags: int) -> dict[str, bool]:
    """Decode the STA1 flags bitfield into named booleans."""
    return {
        "sensor_active":       bool(flags & STATUS_FLAG_SENSOR_ACTIVE),
        "link_ok":             bool(flags & STATUS_FLAG_LINK_OK),
        "trigger_armed":       bool(flags & STATUS_FLAG_TRIGGER_ARMED),
        "cooldown":            bool(flags & STATUS_FLAG_COOLDOWN),
        "capture_in_progress": bool(flags & STATUS_FLAG_CAPTURE_IN_PROGRESS),
        "tssp_high":           bool(flags & STATUS_FLAG_TSSP_HIGH),
        "spi_busy":            bool(flags & STATUS_FLAG_SPI_BUSY),
        "capture_ready":       bool(flags & STATUS_FLAG_CAPTURE_READY),
        "transmitting":        bool(flags & STATUS_FLAG_TRANSMITTING),
    }


def _read_status_after_magic(ser: serial.Serial) -> dict:
    """Parse a STA1 frame whose 4-byte magic was already consumed."""
    rest = read_exact(ser, STATUS_SIZE - len(STATUS_FRAME_MAGIC))
    _, protocol_version, board_slot, flags, board_uid_bytes, captures = struct.unpack(
        STATUS_FMT, STATUS_FRAME_MAGIC + rest
    )
    if protocol_version != STATUS_PROTOCOL_VERSION:
        raise ValueError(
            f"unsupported STA1 protocol_version={protocol_version}"
        )
    if board_slot >= MAX_MICROCONTROLLERS:
        raise ValueError(f"invalid STA1 board_slot={board_slot}")
    board_uid = board_uid_bytes.hex().upper()
    decoded = {
        "kind":               "status",
        "protocol_version":   protocol_version,
        "board_slot":         board_slot,
        "flags":              flags,
        "board_uid":          board_uid,
        "board_id":           board_id_from_uid(board_uid),
        "captures_completed": captures,
    }
    decoded.update(parse_status_flags(flags))
    return decoded


def _read_raw_after_magic(ser: serial.Serial) -> dict:
    """Parse a RAW4 frame whose 4-byte magic was already consumed."""
    rest = read_exact(ser, HEADER_SIZE - len(RAW_MAGIC))
    reserved = rest[-3:]
    (
        _magic,
        protocol_version,
        board_slot,
        board_count,
        axis,
        sample_count,
        payload_bytes,
        fs_hz,
        frame_sequence,
        board_uid_bytes,
        fs_g,
    ) = struct.unpack(HEADER_FMT, RAW_MAGIC + rest)
    if protocol_version != RAW_PROTOCOL_VERSION:
        raise ValueError(f"unsupported RAW4 protocol_version={protocol_version}")
    if board_slot >= MAX_MICROCONTROLLERS:
        raise ValueError(f"invalid RAW4 board_slot={board_slot}")
    if not 1 <= board_count <= MAX_MICROCONTROLLERS:
        raise ValueError(f"invalid RAW4 board_count={board_count}")
    validate_raw_header(
        sample_count=sample_count,
        payload_bytes=payload_bytes,
        fs_hz=fs_hz,
        axis=axis,
        fs_g=fs_g,
        reserved=reserved,
        board_uid=board_uid_bytes,
    )

    payload = read_exact(ser, payload_bytes)
    trailer_bytes = read_exact(ser, RAW_TRAILER_SIZE)
    trailer_magic, trailer_sequence, payload_checksum = struct.unpack(
        RAW_TRAILER_FMT,
        trailer_bytes,
    )
    if trailer_magic != RAW_TRAILER_MAGIC:
        _recover_possible_frame_magic(ser, trailer_bytes)
        raise FrameDecodeError(
            f"bad RAW4 trailer magic: {_decode_ascii_field(trailer_magic)}",
            fft_size=sample_count,
            bins=sample_count,
            frame_sequence=frame_sequence,
            trailer_bytes=trailer_bytes,
            payload_bytes_per_bin=2,
        )
    if trailer_sequence != frame_sequence:
        raise FrameDecodeError(
            f"RAW4 trailer sequence mismatch: "
            f"header={frame_sequence} trailer={trailer_sequence}",
            fft_size=sample_count,
            bins=sample_count,
            frame_sequence=frame_sequence,
            trailer_bytes=trailer_bytes,
            payload_bytes_per_bin=2,
        )
    actual_checksum = fnv1a32(payload)
    if payload_checksum != actual_checksum:
        raise FrameDecodeError(
            f"RAW4 checksum mismatch: header=0x{payload_checksum:08X} "
            f"actual=0x{actual_checksum:08X}",
            fft_size=sample_count,
            bins=sample_count,
            frame_sequence=frame_sequence,
            trailer_bytes=trailer_bytes,
            payload_bytes_per_bin=2,
        )

    board_uid = board_uid_bytes.hex().upper()
    header = {
        "protocol_version": protocol_version,
        "sample_count":    sample_count,
        "payload_bytes":   payload_bytes,
        "sample_rate_hz":  fs_hz,
        "axis":            axis,
        "axis_name":       AXIS_NAMES.get(axis, f"?{axis}"),
        "fs_g":            fs_g,
        "board_slot":      board_slot,
        "board_count":     board_count,
        "board_uid":       board_uid,
        "board_id":        board_id_from_uid(board_uid),
        "frame_sequence":  frame_sequence,
        "payload_checksum": f"{payload_checksum:08X}",
    }
    samples = np.frombuffer(payload, dtype="<i2").copy()
    return {"kind": "raw", "header": header, "samples": samples}


def read_message(ser: serial.Serial, *, sync_timeout: float | None = None) -> dict:
    """Read one decoded frame off the wire and return a tagged dict.

    Each return value carries a ``kind`` field of ``"raw"``, ``"fft"``, or ``"status"``.
    FFT messages also have ``header`` (dict) and ``magnitudes`` (ndarray);
    RAW messages have ``header`` and int16 ``samples``; status messages have
    the parsed STA1 fields plus the boolean flag expansion from
    :func:`parse_status_flags`.
    """
    frame_magic = sync_to_magic(ser, idle_timeout=sync_timeout)
    if frame_magic == STATUS_FRAME_MAGIC:
        return _read_status_after_magic(ser)
    if frame_magic == RAW_MAGIC:
        return _read_raw_after_magic(ser)
    header, magnitudes = _read_fft_after_magic(ser, frame_magic)
    return {"kind": "fft", "header": header, "magnitudes": magnitudes}


def read_frame(ser: serial.Serial, *, sync_timeout: float | None = None):
    """Resync on magic, parse header, read magnitude payload.

    Returns ``(header_dict, magnitudes_ndarray)`` for the next FFT frame on
    the wire. STA1 status frames that arrive between FFT frames are silently
    consumed; callers who need them should use :func:`read_message` instead.
    """
    while True:
        frame_magic = sync_to_magic(ser, idle_timeout=sync_timeout)
        if frame_magic == STATUS_FRAME_MAGIC:
            try:
                _read_status_after_magic(ser)
            except ValueError as e:
                # Bad STA1 — keep the resync loop running. The bytes after
                # the magic have been consumed by read_exact, so resyncing
                # is the cheapest recovery.
                print(f"[warn] dropping malformed STA1 frame: {e}",
                      file=sys.stderr)
            continue
        if frame_magic == RAW_MAGIC:
            try:
                _read_raw_after_magic(ser)
            except ValueError as e:
                print(f"[warn] dropping malformed RAW4 frame: {e}",
                      file=sys.stderr)
            continue
        return _read_fft_after_magic(ser, frame_magic)


def _read_fft_after_magic(ser: serial.Serial, frame_magic: bytes):
    """Decode the FFT body whose 4-byte magic was already consumed."""
    declared_fft_size = None
    declared_bins = None
    recovered_extra_payload_bytes = 0
    # Magic already consumed; pull the remaining header bytes and stitch.
    if frame_magic in {MAGIC_V4, MAGIC_V3, MAGIC}:
        rest = read_exact(ser, HEADER_SIZE - len(MAGIC))
        reserved = rest[-3:]
        (
            magic,
            protocol_version,
            board_slot,
            board_count,
            axis,
            fft_size,
            bins,
            fs_hz,
            frame_sequence,
            board_uid_bytes,
            fs_g,
        ) = struct.unpack(HEADER_FMT, frame_magic + rest)
        if frame_magic == MAGIC_V4:
            expected_protocol = 4
        elif frame_magic == MAGIC_V3:
            expected_protocol = 3
        else:
            expected_protocol = 2
        if protocol_version != expected_protocol:
            raise ValueError(f"unsupported FFT protocol_version={protocol_version}")
        if board_slot >= MAX_MICROCONTROLLERS:
            raise ValueError(f"invalid board_slot={board_slot}")
        if not 1 <= board_count <= MAX_MICROCONTROLLERS:
            raise ValueError(f"invalid board_count={board_count}")
        validate_frame_header(
            fft_size=fft_size,
            bins=bins,
            fs_hz=fs_hz,
            axis=axis,
            fs_g=fs_g,
            reserved=reserved,
            board_uid=board_uid_bytes,
        )
        board_uid = board_uid_bytes.hex().upper()
        board_id = board_id_from_uid(board_uid)
    else:
        rest = read_exact(ser, LEGACY_HEADER_SIZE - len(LEGACY_MAGIC))
        reserved = rest[-2:]
        magic, fft_size, bins, fs_hz, axis, fs_g = struct.unpack(
            LEGACY_HEADER_FMT, LEGACY_MAGIC + rest
        )
        validate_frame_header(
            fft_size=fft_size,
            bins=bins,
            fs_hz=fs_hz,
            axis=axis,
            fs_g=fs_g,
            reserved=reserved,
        )
        protocol_version = 1
        board_slot = None
        board_count = None
        frame_sequence = None
        board_uid = None
        board_id = "legacy"

    payload_bytes_per_bin = _payload_bytes_per_bin(frame_magic)
    trailer_magic_expected = _trailer_magic_for_frame(frame_magic)
    frame_label = frame_magic.decode("ascii", errors="replace")

    mag_bytes = read_exact(ser, bins * payload_bytes_per_bin)
    if frame_magic in {MAGIC_V4, MAGIC_V3}:
        trailer_bytes = read_exact(ser, TRAILER_SIZE)
        trailer_magic, trailer_sequence = struct.unpack(TRAILER_FMT, trailer_bytes)
        if trailer_magic != trailer_magic_expected:
            early_stream = mag_bytes + trailer_bytes
            early_trailer_index = _find_frame_trailer(
                early_stream,
                frame_sequence,
                trailer_magic=trailer_magic_expected,
                alignment=None,
            )
            if early_trailer_index is not None:
                recovered_trailer = early_stream[
                    early_trailer_index : early_trailer_index + TRAILER_SIZE
                ]
                _pushback_serial(ser, early_stream[early_trailer_index + TRAILER_SIZE :])
                if early_trailer_index != bins * payload_bytes_per_bin:
                    raise FrameDecodeError(
                        f"short {frame_label} payload before trailer; UART bytes were dropped",
                        fft_size=fft_size,
                        bins=bins,
                        frame_sequence=frame_sequence,
                        trailer_bytes=recovered_trailer,
                        actual_payload_bytes=early_trailer_index,
                        payload_bytes_per_bin=payload_bytes_per_bin,
                    )
                mag_bytes = early_stream[:early_trailer_index]
                trailer_sequence = frame_sequence
            else:
                extra_payload, pushed_next_magic = _recover_payload_to_trailer(
                    ser,
                    bad_trailer_bytes=trailer_bytes,
                    frame_sequence=frame_sequence,
                    declared_bins=bins,
                    trailer_magic=trailer_magic_expected,
                    payload_bytes_per_bin=payload_bytes_per_bin,
                )
                if extra_payload is None:
                    if not pushed_next_magic:
                        _recover_possible_frame_magic(ser, trailer_bytes)
                    raise FrameDecodeError(
                        f"bad {frame_label} trailer magic: "
                        f"{_decode_ascii_field(trailer_magic)}",
                        fft_size=fft_size,
                        bins=bins,
                        frame_sequence=frame_sequence,
                        trailer_bytes=trailer_bytes,
                        payload_bytes_per_bin=payload_bytes_per_bin,
                    )

                mag_bytes += extra_payload
                recovered_extra_payload_bytes = len(extra_payload)
                actual_bins = len(mag_bytes) // payload_bytes_per_bin
                actual_fft_size = _fft_size_from_bins(actual_bins)
                validate_frame_header(
                    fft_size=actual_fft_size,
                    bins=actual_bins,
                    fs_hz=fs_hz,
                    axis=axis,
                    fs_g=fs_g,
                    board_uid=board_uid_bytes,
                )
                declared_fft_size = fft_size
                declared_bins = bins
                fft_size = actual_fft_size
                bins = actual_bins
                trailer_sequence = frame_sequence
        if trailer_sequence != frame_sequence:
            raise FrameDecodeError(
                f"{frame_label} trailer sequence mismatch: "
                f"header={frame_sequence} trailer={trailer_sequence}",
                fft_size=fft_size,
                bins=bins,
                frame_sequence=frame_sequence,
                trailer_bytes=trailer_bytes,
                payload_bytes_per_bin=payload_bytes_per_bin,
            )
    if frame_magic == MAGIC_V4:
        mag = np.frombuffer(mag_bytes, dtype="<f2").astype(np.float32)
    else:
        mag = np.frombuffer(mag_bytes, dtype="<f4").copy()  # writable copy

    hdr = {
        "protocol_version": protocol_version,
        "fft_size":       fft_size,
        "bins":           bins,
        "sample_rate_hz": fs_hz,
        "axis":           axis,
        "axis_name":      AXIS_NAMES.get(axis, f"?{axis}"),
        "fs_g":           fs_g,
        "board_slot":     board_slot,
        "board_count":    board_count,
        "board_uid":      board_uid,
        "board_id":       board_id,
        "frame_sequence": frame_sequence,
    }
    if declared_bins is not None:
        hdr["declared_fft_size"] = declared_fft_size
        hdr["declared_bins"] = declared_bins
        hdr["recovered_extra_payload_bytes"] = recovered_extra_payload_bytes
    return hdr, mag


def _polled_frame_reader(
    ser: serial.Serial,
    *,
    poll_slots: tuple[int, ...],
    poll_axis: str | None,
    poll_timeout: float,
):
    """Return a read_frame-compatible callable that grants one slot at a time.

    A POL2 SEND grant can make a board transmit a whole stored burst. Keep
    reading that slot until the stream goes idle, then grant the next slot.
    """
    slot_index = 0
    current_slot: int | None = None

    def reader(_ser: serial.Serial = ser):
        nonlocal slot_index, current_slot
        while True:
            if current_slot is None:
                current_slot = poll_slots[slot_index % len(poll_slots)]
                slot_index += 1
                poll_board(ser, current_slot, poll_axis, command="send")

            try:
                hdr, mag = read_frame(ser, sync_timeout=poll_timeout)
            except TimeoutError:
                current_slot = None
                continue
            except Exception:
                current_slot = None
                raise

            if hdr.get("board_slot") is not None and current_slot is not None:
                if int(hdr["board_slot"]) != current_slot:
                    print(
                        f"[warn] expected board slot {current_slot}, "
                        f"received {board_label(hdr)}",
                        file=sys.stderr,
                    )
                    current_slot = None
                    continue
            return hdr, mag

    return reader


def format_status_line(status: dict) -> str:
    """Render a STA1 dict as a one-line, copy-pastable summary.

    The flags are always rendered in the same fixed order so successive
    log lines line up vertically — easier to scan than a free-form list
    that drops keys when they are clear. Each label is prefixed with ``+``
    when set and ``-`` otherwise; the link health is broken out so a bad
    link is visible at a glance even in a long list.
    """
    flag_labels = (
        ("link", "link_ok"),
        ("armed", "trigger_armed"),
        ("ready", "capture_ready"),
        ("tx", "transmitting"),
        ("capture", "capture_in_progress"),
        ("cooldown", "cooldown"),
        ("sensor", "sensor_active"),
        ("spi", "spi_busy"),
        ("tssp", "tssp_high"),
    )
    flag_text = " ".join(
        f"{'+' if status.get(key, False) else '-'}{label}"
        for label, key in flag_labels
    )
    slot = status.get("board_slot")
    slot_label = "?" if slot is None else f"slot{slot}"
    return (
        f"[status] {slot_label}:{status.get('board_id', 'unknown')} "
        f"caps={status.get('captures_completed', 0)} {flag_text}"
    )


def monitor_status(
    ser: serial.Serial,
    *,
    ping_slots: tuple[int, ...] | None,
    ping_interval: float = DEFAULT_PING_INTERVAL_S,
    print_fft: bool = False,
) -> int:
    """Ping boards on a fixed cadence and print every STA1 we receive.

    The Pi-side test of UART6 health: each ping is a Pi → STM32 POL2 the
    firmware uses to refresh its link watchdog (PC_3 LED on the board), and
    every STA1 we read back proves the STM32 → Pi direction. A board that
    stops sending STA1 for more than a couple of intervals is unreachable
    in the STM32 → Pi direction; a board whose ``link_ok`` flag flips to
    false means the Pi → STM32 direction has stalled. Both halves of the
    UART6 wire are exercised by the same loop.
    """
    print(
        f"Status monitor: pinging slots {sorted(ping_slots) if ping_slots else 'none'} "
        f"every {ping_interval:.1f}s. STA1 frames printed as they arrive; "
        f"FFT4 frames are {'echoed' if print_fft else 'ignored'} so the log "
        "does not drown when a board is mid-capture."
    )

    next_ping = time.monotonic()
    while True:
        now = time.monotonic()
        if ping_slots and now >= next_ping:
            for slot in ping_slots:
                try:
                    poll_board(ser, slot, axis="all", command="status")
                except serial.SerialException as e:
                    print_serial_error("write to", ser.portstr, e)
                    return 2
            next_ping = now + ping_interval

        timeout = max(0.05, next_ping - time.monotonic()) if ping_slots else 1.0
        try:
            msg = read_message(ser, sync_timeout=timeout)
        except TimeoutError:
            continue
        except FrameDecodeError as e:
            print(f"[warn] {e}; resyncing", file=sys.stderr)
            continue
        except ValueError as e:
            print(f"[warn] {e}; resyncing", file=sys.stderr)
            continue
        except serial.SerialException as e:
            print_serial_error("read from", ser.portstr, e)
            return 2

        if msg["kind"] == "status":
            print(format_status_line(msg))
        elif print_fft and msg["kind"] == "fft":
            hdr = msg["header"]
            print(
                f"[fft] {board_label(hdr)} axis={hdr['axis_name']} "
                f"seq={hdr.get('frame_sequence')} bins={hdr['bins']}"
            )


def top_peaks(mag: np.ndarray, fs_hz: float, k: int = 3):
    """Return [(freq_hz, amplitude), ...] for the k largest non-DC bins."""
    if len(mag) < 2 or k <= 0:
        return []
    body = mag[1:]                          # drop DC
    k = min(k, len(body))
    idx = np.argpartition(body, -k)[-k:]
    idx = idx[np.argsort(-body[idx])]       # sort descending by amplitude
    bin_hz = fs_hz / (2.0 * (len(mag) - 1)) # fs / (2*(N/2)) = fs/N
    return [(float((i + 1) * bin_hz), float(body[i])) for i in idx]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--mode", choices=("probe", "fft", "spectrogram", "status"),
                    default="probe",
                    help="probe prints raw UART bytes; fft decodes FFT frames; "
                         "spectrogram saves FFT frames as an image; "
                         "status pings boards over POL2 and prints STA1 "
                         "link/sensor flags (default: probe)")
    ap.add_argument("--port",  default=None,
                    help="Serial device. If omitted, auto-detect among "
                         "Pi UART, USB serial, ST-LINK /dev/ttyACM*, "
                         "and /dev/serial/by-id/* paths.")
    ap.add_argument("--baud",  default=DEFAULT_BAUD, type=int,
                    help=f"Baud rate; must match the sender (default: {DEFAULT_BAUD})")
    ap.add_argument("--allow-nondefault-baud", action="store_true",
                    help="Allow a baud other than the firmware default after "
                         "you have rebuilt/reflashed the STM32 to match")
    ap.add_argument("--list-ports", action="store_true",
                    help="List detected candidate serial ports and exit")
    ap.add_argument("--chunk-size", default=64, type=int,
                    help="Bytes to read per raw probe line (default: 64)")
    ap.add_argument("--peaks", default=3, type=int,
                    help="How many spectral peaks to print per FFT frame")
    ap.add_argument("--save",  default=None, metavar="DIR",
                    help="In fft mode, save every frame as .npz into DIR")
    ap.add_argument("--frames", default=30, type=int,
                    help="In spectrogram mode, FFT frames to capture per axis "
                         "(default: 30)")
    ap.add_argument("--axis", choices=("X", "Y", "Z", "all"), default="X",
                    help="In spectrogram mode, axis to save (default: X)")
    ap.add_argument("--poll-slots", default="none", metavar="SLOTS",
                    help="Board slots to poll over UART RX sync, e.g. 0, 0-6, "
                         "all, or none for passive single-board receive "
                         "(default: none)")
    ap.add_argument("--poll-axis", choices=("X", "Y", "Z", "all"), default="X",
                    help="Axes requested per poll in fft mode "
                         "(default: X; use all to stream X/Y/Z)")
    ap.add_argument("--poll-timeout", default=2.0, type=float,
                    help="Seconds to wait for a polled board response "
                         "before trying the next slot (default: 2)")
    ap.add_argument("--output", default=None, metavar="PATH",
                    help="In spectrogram mode, output PNG path or directory. "
                         "Relative paths are saved under the repo root.")
    ap.add_argument("--dynamic-range-db", default=70.0, type=float,
                    help="In spectrogram mode, image contrast range in dB "
                         "(default: 70)")
    ap.add_argument("--no-npz", action="store_true",
                    help="In spectrogram mode, do not save the raw .npz sidecar")
    ap.add_argument("--ping-slots", default="0-6", metavar="SLOTS",
                    help="Board slots to ping in status mode (default: 0-6)")
    ap.add_argument("--ping-interval", default=DEFAULT_PING_INTERVAL_S, type=float,
                    help="Seconds between consecutive Pi → STM32 ping rounds in "
                         f"status mode (default: {DEFAULT_PING_INTERVAL_S:g})")
    ap.add_argument("--show-fft", action="store_true",
                    help="In status mode, also print a one-line summary for "
                         "each FFT4 frame (off by default to keep the log tight)")
    args = ap.parse_args()

    if args.list_ports:
        print_candidate_ports()
        return 0

    if args.chunk_size <= 0:
        ap.error("--chunk-size must be greater than 0")
    if args.mode == "spectrogram" and args.frames <= 0:
        ap.error("--frames must be greater than 0")
    if args.mode == "spectrogram" and args.dynamic_range_db <= 0:
        ap.error("--dynamic-range-db must be greater than 0")
    if args.poll_timeout <= 0:
        ap.error("--poll-timeout must be greater than 0")
    if args.ping_interval <= 0:
        ap.error("--ping-interval must be greater than 0")
    try:
        validate_uart_baud(
            args.baud,
            allow_nondefault=args.allow_nondefault_baud,
        )
    except ValueError as e:
        ap.error(str(e))
    try:
        poll_slots = parse_board_slots(args.poll_slots)
    except ValueError as e:
        ap.error(str(e))
    try:
        ping_slots = parse_board_slots(args.ping_slots)
    except ValueError as e:
        ap.error(str(e))

    if args.mode == "fft" and args.save:
        os.makedirs(args.save, exist_ok=True)

    port = pick_port(args.port)

    try:
        ser = open_uart(port, args.baud)
    except serial.SerialException as e:
        print_serial_error("open", port, e)
        return 2

    print(f"Listening on {port} @ {args.baud} baud in {args.mode} mode.")

    frame_no = 0
    try:
        if args.mode == "probe":
            return probe_raw_uart(ser, args.chunk_size)

        if args.mode == "status":
            try:
                return monitor_status(
                    ser,
                    ping_slots=ping_slots,
                    ping_interval=args.ping_interval,
                    print_fft=args.show_fft,
                )
            except KeyboardInterrupt:
                print("\nExiting...")
                return 0

        if args.mode == "spectrogram":
            try:
                try:
                    from ..Spectrogram import capture_spectrogram_from_stream
                except ImportError:
                    from Spectrogram import capture_spectrogram_from_stream

                frame_reader = read_frame
                if poll_slots:
                    frame_reader = _polled_frame_reader(
                        ser,
                        poll_slots=poll_slots,
                        poll_axis=args.axis,
                        poll_timeout=args.poll_timeout,
                    )

                capture_spectrogram_from_stream(
                    ser,
                    frame_reader=frame_reader,
                    frames=args.frames,
                    axis=args.axis,
                    output=args.output,
                    dynamic_range_db=args.dynamic_range_db,
                    save_npz=not args.no_npz,
                )
                return 0
            except serial.SerialException as e:
                print_serial_error("read from", port, e)
                return 2
            except (TimeoutError, ValueError) as e:
                print(f"[error] Could not build spectrogram: {e}", file=sys.stderr)
                return 2

        frame_reader = read_frame
        if poll_slots:
            frame_reader = _polled_frame_reader(
                ser,
                poll_slots=poll_slots,
                poll_axis=args.poll_axis,
                poll_timeout=args.poll_timeout,
            )

        while True:
            try:
                hdr, mag = frame_reader(ser)
            except (TimeoutError, ValueError) as e:
                print(f"[warn] {e}; resyncing", file=sys.stderr)
                continue
            except serial.SerialException as e:
                print_serial_error("read from", port, e)
                return 2

            peaks = top_peaks(mag, hdr["sample_rate_hz"], args.peaks)
            peaks_str = ", ".join(f"{f:7.1f} Hz @ {a:.3g}" for f, a in peaks)
            print(
                f"[{frame_no:06d}] board={board_label(hdr)} axis={hdr['axis_name']} "
                f"N={hdr['fft_size']} "
                f"fs={hdr['sample_rate_hz']:.0f} Hz "
                f"fullscale=\u00b1{hdr['fs_g']}g  "
                f"peaks: {peaks_str}"
            )

            if args.save:
                ts = datetime.utcnow().strftime("%Y%m%dT%H%M%S_%f")
                fname = os.path.join(
                    args.save, f"fft_{ts}_axis{hdr['axis_name']}.npz"
                )
                np.savez(fname,
                         magnitudes=mag,
                         sample_rate_hz=hdr["sample_rate_hz"],
                         fft_size=hdr["fft_size"],
                         axis=hdr["axis"],
                         fs_g=hdr["fs_g"],
                         board_slot=-1 if hdr["board_slot"] is None else hdr["board_slot"],
                         board_count=0 if hdr["board_count"] is None else hdr["board_count"],
                         board_uid="" if hdr["board_uid"] is None else hdr["board_uid"],
                         frame_sequence=-1 if hdr["frame_sequence"] is None else hdr["frame_sequence"])

            frame_no += 1

    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        ser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
