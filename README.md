# Capstone - University of Oklahoma

This repository contains the current bearing-fault prototype for the capstone
project. The working data path is:

```text
STM32H7A3 + IIS3DWB -> UART/RS485 -> Raspberry Pi 5
                                  -> websocket relay -> InfluxDB/Grafana
                                  -> CRNN classification from InfluxDB rows
```

The classifier labels each capture window as `healthy`, `outer_race`,
`inner_race`, or `cage`.

## Current State

- The STM32 firmware and Raspberry Pi code currently default to `921600` baud,
  8N1.
- The STM32 sends UART data in `256` byte chunks with a `1 ms` gap between
  chunks.
- The FFT size is `1024`, which produces `513` single-sided magnitude bins.
- Each board captures about 3 seconds of raw X/Y/Z accelerometer samples after
  its TSSP58038 trigger fires.
- Captured data is stored in RAM first. The board does not transmit until the
  Pi sends a `POL2 SEND` bus grant for that board's `BOARD_SLOT`.
- Up to seven STM32 boards are supported on the shared bus. Flash each board
  with one unique `BOARD_SLOT` from `0` to `6`, and keep
  `EXPECTED_BOARD_COUNT` at `7` for the full setup.
- `STA1` status frames are request/response only. The Pi asks for status by
  polling board slots.
- The websocket path is the preferred setup when InfluxDB is running on a
  laptop or desktop instead of directly on the Pi. The receiver stores
  `fft_magnitude` rows, and `Inference.classify_influx` can classify recent
  rows from InfluxDB 3.

Older notes may mention `115200` baud. That is not the current default in this
checkout. If the baud rate is changed, it must be changed on both sides: rebuild
and reflash the STM32, then pass the same `--baud` value to the Pi command with
`--allow-nondefault-baud`.

## How the Program Works

1. **STM32 capture and bus control.** `STM32/preprocessing/` is a
   STM32CubeIDE project for an STM32H7A3 connected to an IIS3DWB MEMS
   accelerometer. The TSSP58038 IR receiver is wired to `PC_12`; its output is
   active-low, so a capture starts when `PC_12` falls low while the board is
   armed. The firmware stores complete X/Y/Z raw sample windows in RAM, then
   waits in `READY` until the Pi grants that board's slot.

   During transmission, `RAW4` frames are sent first, followed by matching
   `FFT4` frames. `RAW4` includes raw int16 samples plus a checksum. `FFT4`
   includes the STM32-computed float16 FFT magnitudes. The Pi can recompute the
   FFT from `RAW4` and compare it with the matching `FFT4` before forwarding
   the result.

   Indicator LEDs:

   - `PC_0` blinks while `RAW4` data is being sent and stays solid while `FFT4`
     data is being sent.
   - `PC_3` turns on when the STM32 has not seen a recent Pi heartbeat.

2. **Raspberry Pi reception.** `RPi5/Serial/connection.py` handles the UART
   protocol. It can probe raw bytes, poll board status, send `POL2` commands,
   parse `RAW4`, parse `FFT4`, and decode `STA1` status frames. The normal Pi
   UART device is `/dev/serial0`.

3. **Websocket relay and InfluxDB.** `RPi5/WebSocket/fft_stream.py` is the
   current remote-ingestion path. The Pi reads UART frames and sends validated
   FFT messages to a receiving computer over websocket. The receiver writes one
   InfluxDB point per FFT bin using measurement `fft_magnitude`.

4. **Classification.** The current websocket workflow writes FFT bins first,
   then runs `RPi5/Inference/classify_influx.py` on the receiving computer to
   reconstruct the latest complete X/Y model window from InfluxDB 3. It prints
   the model prediction and can write one `fft_classification` point back for
   Grafana.

   `RPi5/Inference/inference.py` is still available for passive/direct UART
   inference on the Pi. It expects FFT frames to already be arriving on the
   serial port. The current multi-board firmware waits for `POL2 SEND`, so the
   websocket sender is the normal path for slot-polled captures.

5. **Training.** `Training/train_bearing_crnn.py` reproduces the STM32 FFT
   recipe on the XJTU-SY run-to-failure CSV files. Labels come from the bearing
   life stage: early files are treated as healthy, late files are treated as
   the bearing's documented fault type, and the ambiguous middle region is
   excluded.

## Compatibility Contract

The FFT recipe must stay aligned between firmware, training, and inference.
The shared recipe lives in `Training/spectrogram_features.py` and is duplicated
in `RPi5/Inference/spectrogram_features.py` because `Training` and `RPi5` are
separate `uv` projects.

- `FFT_SIZE = 1024`
- `bins = 513`
- `time_frames = 30`
- Window: periodic Hann
- Preprocessing: magnitudes -> dB -> per-spectrogram z-score
- Model channels: X and Y only
- STM32 sample rate: about `26666.7 Hz`
- Training sample rate: `25600 Hz`

Checkpoints store the expected FFT metadata. The Pi rejects incoming frames
whose layout does not match the checkpoint.

## Repository Layout

```text
capstone-usps/
├── STM32/preprocessing/      STM32CubeIDE firmware project
├── RPi5/                     Raspberry Pi 5 software, uv project
│   ├── Serial/connection.py     UART, polling, RAW4, FFT4, STA1 parsing
│   ├── Inference/               CRNN classifier, Influx classifier, writer
│   ├── Spectrogram/             Offline spectrogram export helpers
│   └── WebSocket/fft_stream.py  Pi sender, receiver-computer writer,
│                                diagnostics, and SSH tunnel helper
└── Training/                 Model training, uv project
    ├── train_bearing_crnn.py
    ├── crnn_model.py
    ├── spectrogram_features.py
    └── XJTU-SY_Bearing_Datasets/
```

## STM32 Setup

Open `STM32/preprocessing/` in STM32CubeIDE, build, and flash the H7A3.

Constants to check before flashing:

- `Core/Src/main.c`
  - `UART_BAUD_RATE = 921600`
  - `UART_TX_CHUNK_BYTES = 256`
  - `UART_TX_CHUNK_GAP_MS = 1`
  - `BOARD_SLOT = 6` in this checkout; change it per board
  - `EXPECTED_BOARD_COUNT = 7`
  - `CAPTURE_WINDOW_MS = 3000`
  - `CAPTURE_COOLDOWN_MS = 10000`
- `Core/Inc/fft_processor.h`
  - `FFT_SIZE = 1024u`
- `Core/Inc/iis3dwb.h`
  - `IIS3DWB_SAMPLE_RATE_HZ = 26666.7f`
- `Core/Inc/main.h`
  - `SENSOR_CS_Pin = PE4`
  - `LED_SPI_ACTIVE_Pin = PC0`
  - `LED_LINK_BAD_Pin = PC3`
  - `TSSP_TRIGGER_Pin = PC12`

For a multi-board setup, change only `BOARD_SLOT` between boards. Slot numbers
must be unique on the shared bus.

## Raspberry Pi 5 Setup

Install the Pi-side dependencies:

```bash
cd RPi5
uv sync
```

Enable the Pi hardware UART:

```bash
sudo raspi-config
```

Use:

```text
Interface Options -> Serial Port
login shell over serial: No
hardware serial port: Yes
```

On Raspberry Pi OS, `/boot/firmware/config.txt` should include one of these:

```text
dtparam=uart0=on
```

or:

```text
enable_uart=1
```

Remove serial console/getty access from the same UART before running the
project. If another process is holding the port, bytes can be stolen from the
middle of a frame.

Useful checks:

```bash
ls -l /dev/serial0
sudo fuser -v /dev/serial0
```

If `serial-getty` is attached to the real tty behind `/dev/serial0`, disable
it. Replace `<real-tty-device>` with the device shown by `ls -l`, such as
`ttyAMA0` or `ttyAMA10`.

```bash
sudo systemctl disable --now serial-getty@<real-tty-device>.service
```

Also check `/boot/firmware/cmdline.txt`. Remove any token like
`console=serial0,115200` or `console=ttyAMA0,115200`, then reboot.

Direct Pi header wiring:

```text
Pi GND                    <-> STM32 GND
Pi GPIO15 pin 10 RXD0     <-  STM32 PG14 USART6_TX
Pi GPIO14 pin 8  TXD0     ->  STM32 PG9 USART6_RX
```

For an RS485 HAT, use `/dev/serial0` on the Pi side and wire the HAT to the
RS485 bus instead of wiring the Pi pins directly to the STM32 UART pins.

## Pi-Side Checks

Raw byte probe:

```bash
cd RPi5
uv run python main.py --mode probe --port /dev/serial0
```

Status polling for all seven board slots:

```bash
uv run python main.py --mode status --port /dev/serial0 \
  --ping-slots 0-6 --ping-interval 2
```

Expected idle status is similar to:

```text
+link +armed -capture -ready -tx
```

During a trigger, the board should move through capture, ready, transmit, and
cooldown. If a board never answers status pings, check power, `BOARD_SLOT`,
UART/RS485 wiring, A/B polarity, and ground/reference wiring.

UART diagnostic:

```bash
uv run python -m WebSocket.fft_stream diagnose --port /dev/serial0
```

Pi UART loopback test:

```bash
# Disconnect the STM32 first.
# Jumper Pi TXD0 pin 8 to RXD0 pin 10.
uv run python -m WebSocket.fft_stream diagnose --port /dev/serial0 --loopback
```

To log decoded FFT frames from the current slot-polled firmware without sending
them over websocket:

```bash
uv run python main.py --mode fft --port /dev/serial0 \
  --poll-slots 0-6 --poll-axis all
```

## Receiving Computer Setup

Run these commands on the computer that can reach InfluxDB.

For the current InfluxDB 3 setup:

```bash
cd RPi5
uv sync

export INFLUX_URL=http://127.0.0.1:8181
export INFLUX_DATABASE=capstone-usps
export INFLUX_TOKEN=your-token

uv run python -m WebSocket.fft_stream receive --host 127.0.0.1 --port 8765
```

InfluxDB 3 does not use an organization for writes. The receiver passes an
ignored org value internally because the compatibility client still requires
one.

For a no-database smoke test:

```bash
uv run python -m WebSocket.fft_stream receive \
  --host 127.0.0.1 --port 8765 --dry-run
```

If the Pi and receiving computer are on the same LAN or Tailscale network and
no reverse tunnel is needed:

```bash
uv run python -m WebSocket.fft_stream receive --host 0.0.0.0 --port 8765
```

Then point the Pi sender at:

```text
ws://<receiving-computer-ip>:8765
```

If the receiving computer needs to open a reverse tunnel to the Pi, keep the
receiver bound to `127.0.0.1` and run this in a second terminal on the
receiving computer:

```bash
cd RPi5
uv run python -m WebSocket.fft_stream tunnel
```

That helper runs the reverse SSH tunnel to the configured Pi host. With the
tunnel active, the Pi can still send to `ws://127.0.0.1:8765`.

After enough FFT rows have been written, classify a board slot from the
receiving computer:

```bash
cd RPi5
export INFLUX_URL=http://127.0.0.1:8181
export INFLUX_DATABASE=capstone-usps
export INFLUX_TOKEN=your-token

uv run python -m Inference.classify_influx \
  --board-slot 0 \
  --write-result
```

Use the slot number that matches the flashed `BOARD_SLOT`.

## Raspberry Pi Websocket Sender

Run this on the Raspberry Pi after the receiver is listening:

```bash
cd RPi5
uv run python -m WebSocket.fft_stream send \
  --server ws://127.0.0.1:8765 \
  --port /dev/serial0 \
  --baud 921600 \
  --axis all \
  --poll-slots 0-6 \
  --pi-id raspberrypi-fft
```

Use `--poll-slots 0` for a single-board bench test. Use `--poll-slots none`
only when intentionally testing passive receive behavior.

## Passive Local Pi Inference

The trained checkpoint is packaged at `RPi5/Inference/crnn_bearing.pt`. This
path is for passive/direct UART streams. For the current multi-board firmware,
use the websocket sender or the `main.py --mode fft --poll-slots ...` check
above, because the board waits for a `POL2 SEND` grant before transmitting.

Print predictions only:

```bash
cd RPi5
uv run python -m Inference.inference --port /dev/serial0
```

Persist all three axes to InfluxDB while classifying X and Y:

```bash
uv run python -m Inference.inference \
  --port /dev/serial0 \
  --influx-url http://<host>:8086 \
  --influx-token <token> \
  --influx-org <org> \
  --influx-bucket <bucket>
```

`--hop` controls how many fresh cycles are accumulated between predictions.
By default it uses the checkpoint's `time_frames` value.

## Training

```bash
cd Training
uv sync
uv run python train_bearing_crnn.py \
  --data-root XJTU-SY_Bearing_Datasets \
  --epochs 15 \
  --checkpoint crnn_bearing.pt
```

Useful flags:

- `--fft-size`
- `--time-frames`
- `--segment-stride`
- `--val-bearings`

The defaults match the firmware and packaged Pi checkpoint. Change them only
when intentionally changing the firmware/inference contract.

## Baud Rate and RS485 Notes

The current firmware and host tools are set up for `921600` baud. The sender,
diagnostic tool, and status tools all validate against that default.

If you intentionally change the baud rate:

1. Change `UART_BAUD_RATE` in `STM32/preprocessing/Core/Src/main.c`.
2. Rebuild and reflash the STM32.
3. Run the Pi command with the same `--baud` value.
4. Add `--allow-nondefault-baud`.

Example stopgap at `9600` baud:

```bash
uv run python -m WebSocket.fft_stream send \
  --server ws://127.0.0.1:8765 \
  --port /dev/serial0 \
  --baud 9600 \
  --allow-nondefault-baud \
  --axis all \
  --poll-slots 0-6
```

At high baud rates, RS485 wiring matters. Non-isolated MAX485-class links can
drop bytes if the Pi side and STM32 side do not share a stable reference.
Preferred fixes:

1. Use galvanic isolation on the RS485 link.
2. Power both sides from one supply or otherwise provide a safe shared ground.
3. Drop baud rate only as a temporary workaround.

Do not blindly connect the cable ground if doing so causes the Pi to reset or
brown out. Measure ground-to-ground voltage first with both boards powered and
the cable open. Anything above about `0.5 V` needs isolation or a corrected
power setup before tying grounds together.

The shared bus is controlled by the Pi. For normal multi-board operation, keep
`--poll-slots 0-6` so only one board is granted permission to transmit at a
time.
