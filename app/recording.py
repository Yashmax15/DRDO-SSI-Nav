from __future__ import annotations

import struct

from PyQt6.QtCore import QObject, pyqtSignal

_HEADER_SIZE = 5  # 1 byte channel + 4 bytes little-endian length
_TERMINATOR_CHANNEL = 0xFF
_META_CHANNEL = 0xFE  # length field carries the capture sample rate (Hz), no payload


class RecordingReceiver(QObject):
    """Reassembles the ESP32's bulk 4-mic recording transfer.

    Wire format of the concatenated FRAME_RECORDING payloads (see
    app/protocol.py): 5-byte headers (channel, then a little-endian uint32
    length) each followed by that many bytes of raw 16-bit PCM. A channel
    0xFE meta record (length = sample rate in Hz, no payload) comes first,
    then per-channel records (one per channel from the current firmware,
    which records first and sends after; repeats are appended), ending with a
    channel=0xFF/length=0 terminator. feed() takes whatever slices the Wi-Fi
    frames carry and reassembles across slice boundaries.
    """

    recording_complete = pyqtSignal(dict)  # {channel: bytes}

    def __init__(self) -> None:
        super().__init__()
        self._buffer = bytearray()
        # Per-channel PCM accumulated across records. bytearray avoids
        # repeated full-buffer copies while growing.
        self._channels: dict[int, bytearray] = {}
        self.bytes_seen = 0
        self.sample_rate: int | None = None

    def reset(self) -> None:
        self._buffer.clear()
        self._channels = {}
        self.bytes_seen = 0
        self.sample_rate = None

    def feed(self, data: bytes) -> None:
        self.bytes_seen += len(data)
        self._buffer.extend(data)
        while True:
            if len(self._buffer) < _HEADER_SIZE:
                return

            channel = self._buffer[0]
            length = struct.unpack_from("<I", self._buffer, 1)[0]

            if channel == _META_CHANNEL:
                self.sample_rate = int(length)
                del self._buffer[:_HEADER_SIZE]
                continue

            if channel == _TERMINATOR_CHANNEL:
                del self._buffer[:_HEADER_SIZE]
                completed = {ch: bytes(data) for ch, data in self._channels.items()}
                self._channels = {}
                self.recording_complete.emit(completed)
                continue

            if len(self._buffer) < _HEADER_SIZE + length:
                return

            payload = bytes(self._buffer[_HEADER_SIZE : _HEADER_SIZE + length])
            del self._buffer[: _HEADER_SIZE + length]
            if channel not in self._channels:
                self._channels[channel] = bytearray()
            self._channels[channel].extend(payload)
