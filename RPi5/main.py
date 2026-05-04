"""Raspberry Pi 5 entrypoint for serial/UART checks."""

import sys

try:
    from .Serial.connection import main as serial_main
except ImportError:
    from Serial.connection import main as serial_main


def main() -> int:
    return serial_main()


if __name__ == "__main__":
    sys.exit(main())
