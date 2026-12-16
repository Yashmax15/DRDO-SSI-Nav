from __future__ import annotations

import time

import serial
import serial.tools.list_ports
from PyQt6.QtCore import QThread, pyqtSignal

from app.protocol import CMD_USB_RECORD

SERIAL_BAUD_RATE = 921600
# Opening a serial port toggles DTR on most USB-serial adapters, which
# resets the ESP32 (the same auto-reset circuit used for uploading
# sketches). Sending USBRECORD immediately after open lands while the
# chip is still in its bootloader/setup() - before loop() even starts
# reading Serial - so the command is silently dropped and nothing ever
# responds. Waiting for the board to finish booting before writing
# anything avoids that.
BOOT_SETTLE_SECONDS = 3.0
# Per-read timeout: the firmware sends a chunk roughly every ~13ms
# throughout the whole capture, so any individual read stalling this long
# means something is genuinely wrong, not just "still capturing."
READ_TIMEOUT_SECONDS = 10
# Keep only the first N seconds of the stream, then stop reading. Works with
# firmware that streams longer (old build streams 10s) - no reflash needed.
CAPTURE_SECONDS = 4.0


def list_serial_ports() -> list[str]:
    return [info.device for info in serial.tools.list_ports.comports()]


class SerialRecorderThread(QThread):
    """Captures one 4-mic GCC-PHAT recording over USB Serial.

    Wire format (see app/protocol.py): sends "USBRECORD\\n". The firmware
    streams continuously as it captures (not buffered-then-sent, since a
    multi-second 4-channel recording doesn't fit in the ESP32's RAM) - a
    "STREAM:<sampleRate>:<durationSeconds>\\n" header line, then many
    repeated "CH<n>:<byteLength>\\n" + that many raw 16-bit PCM bytes
    chunks (interleaved across channels 0-3, arriving continuously for
    the whole capture), terminated by "DONE\\n". Other lines (the
    firmware's own log output) are skipped. Runs on its own thread since
    serial reads block.
    """

    channels_received = pyqtSignal(dict, int)  # {channel: bytes}, sample_rate
    error = pyqtSignal(str)

    def __init__(self, port: str, baud_rate: int = SERIAL_BAUD_RATE) -> None:
        super().__init__()
        self._port = port
        self._baud_rate = baud_rate

    def run(self) -> None:
        try:
            with serial.Serial(self._port, self._baud_rate, timeout=READ_TIMEOUT_SECONDS) as connection:
                # Some USB-serial adapters hold the ESP32 in reset for as
                # long as DTR/RTS stay asserted, not just a brief pulse on
                # open - if that's what's happening, nothing will ever
                # respond no matter how long BOOT_SETTLE_SECONDS waits,
                # since the chip never actually gets to boot while we
                # hold the port. Releasing both explicitly lets it run.
                connection.dtr = False
                connection.rts = False
                time.sleep(BOOT_SETTLE_SECONDS)
                connection.reset_input_buffer()  # discard the boot banner that piled up during the wait
                connection.write((CMD_USB_RECORD + "\n").encode())

                channels: dict[int, bytearray] = {0: bytearray(), 1: bytearray(), 2: bytearray(), 3: bytearray()}
                sample_rate: int | None = None

                while True:
                    raw_line = connection.readline()
                    if not raw_line:
                        # pyserial returns b"" (as opposed to e.g. b"\n" for
                        # a genuinely blank line) only when its timeout
                        # elapsed with nothing received at all.
                        self.error.emit("Serial recording timed out waiting for the ESP32")
                        return
                    header = raw_line.decode("utf-8", errors="ignore").strip()
                    if not header:
                        continue  # blank line, e.g. a bare Serial.println()
                    if header == "DONE":
                        break
                    if header.startswith("STREAM:"):
                        parts = header.split(":")
                        if len(parts) >= 2:
                            try:
                                sample_rate = int(parts[1])
                            except ValueError:
                                pass
                        continue
                    if not header.startswith("CH") or ":" not in header:
                        continue  # stray firmware log line, e.g. "Recording started..."
                    try:
                        channel_str, length_str = header[2:].split(":", 1)
                        channel = int(channel_str)
                        length = int(length_str)
                    except ValueError:
                        continue
                    if channel not in channels:
                        continue

                    payload = connection.read(length)
                    if len(payload) != length:
                        self.error.emit(f"Serial recording: short read for channel {channel}")
                        return
                    channels[channel].extend(payload)

                    if sample_rate is not None:
                        target_bytes = int(sample_rate * CAPTURE_SECONDS) * 2
                        if all(len(buf) >= target_bytes for buf in channels.values()):
                            for buf in channels.values():
                                del buf[target_bytes:]
                            break  # got 4s on every mic; ignore the rest of the stream

                if sample_rate is None:
                    self.error.emit("Serial recording: missing STREAM sample-rate header")
                    return

                self.channels_received.emit({ch: bytes(buf) for ch, buf in channels.items()}, sample_rate)
        except serial.SerialException as exc:
            self.error.emit(f"Serial error: {exc}")
