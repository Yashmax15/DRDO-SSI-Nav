from __future__ import annotations

from typing import Callable

from PyQt6.QtCore import QIODevice, QObject, pyqtSignal
from PyQt6.QtMultimedia import QAudioFormat, QAudioSink

from app.protocol import AUDIO_SAMPLE_RATE, CMD_MIC_ALL, CMD_MIC_STOP, cmd_mic


class MicAudioPlayer(QObject):
    """Plays live mic audio: one channel at a time, or all 4 at once.

    Audio arrives as (channel, pcm_bytes) over Wi-Fi (see
    app/wifi_worker.py's audio_chunk_received signal, wired to feed()) -
    this class owns the QAudioSink playback side (one sink per active
    channel) and the MIC0../MICALL/MICSTOP command that tells the
    firmware what to stream.
    """

    playing_changed = pyqtSignal(object)  # int channel, "all", or None when stopped

    def __init__(self, send_command: Callable[[str], None]) -> None:
        super().__init__()
        self._send_command = send_command
        self._sinks: dict[int, QAudioSink] = {}
        self._devices: dict[int, QIODevice] = {}
        self._mode: int | str | None = None  # channel int, "all", or None

        self._format = QAudioFormat()
        self._format.setSampleRate(AUDIO_SAMPLE_RATE)
        self._format.setChannelCount(1)
        self._format.setSampleFormat(QAudioFormat.SampleFormat.Int16)

    def toggle(self, channel: int) -> None:
        if self._mode == channel:
            self.stop()
        else:
            self.play(channel)

    def toggle_all(self) -> None:
        if self._mode == "all":
            self.stop()
        else:
            self.play_all()

    def play(self, channel: int) -> None:
        self.stop()
        self._mode = channel
        self._start_sink(channel)
        self._send_command(cmd_mic(channel))
        self.playing_changed.emit(channel)

    def play_all(self) -> None:
        self.stop()
        self._mode = "all"
        for channel in range(4):
            self._start_sink(channel)
        self._send_command(CMD_MIC_ALL)
        self.playing_changed.emit("all")

    def _start_sink(self, channel: int) -> None:
        sink = QAudioSink(self._format)
        self._sinks[channel] = sink
        self._devices[channel] = sink.start()

    def stop(self) -> None:
        if self._mode is not None:
            self._send_command(CMD_MIC_STOP)
        for sink in self._sinks.values():
            sink.stop()
        self._sinks.clear()
        self._devices.clear()
        was_playing = self._mode is not None
        self._mode = None
        if was_playing:
            self.playing_changed.emit(None)

    def feed(self, channel: int, data: bytes) -> None:
        device = self._devices.get(channel)
        if device is not None:
            device.write(data)
