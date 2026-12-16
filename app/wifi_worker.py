"""Wi-Fi (TCP) transport to the ESP32 - drop-in replacement for the old ble_worker.py.

Exposes the same signals/methods the UI already used (scan, connect_to,
send_command, disconnect, line_received, audio_chunk_received,
recording_chunk_received, ...), so main_window.py only needed its imports
and a few labels changed. No third-party dependency: plain asyncio streams.

Wire format (see app/protocol.py): one TCP connection, every ESP32 -> host
message is a frame  [1 byte type][2 byte little-endian payload length][payload].
Host -> ESP32 is plain newline-terminated text commands.
"""
from __future__ import annotations

import asyncio
import struct
import threading
from dataclasses import dataclass

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from app.protocol import (
    DEFAULT_HOSTS,
    FRAME_AUDIO,
    FRAME_RECORDING,
    FRAME_TELEMETRY,
    NET_PORT,
)

CONNECT_TIMEOUT_S = 4.0
PING_INTERVAL_S = 2.0  # firmware drops a client silent for ~6s (half-open sockets)


@dataclass
class WifiDevice:
    name: str
    address: str  # "host" or "host:port"

    def __str__(self) -> str:
        return f"{self.name}  ({self.address})"


def split_address(address: str) -> tuple[str, int]:
    address = address.strip()
    if ":" in address:
        host, _, port = address.rpartition(":")
        if port.isdigit():
            return host, int(port)
    return address, NET_PORT


class WifiWorker(QObject):
    devices_found = pyqtSignal(list)
    connected = pyqtSignal(str)
    disconnected = pyqtSignal()
    line_received = pyqtSignal(str)
    audio_chunk_received = pyqtSignal(int, bytes)
    recording_chunk_received = pyqtSignal(bytes)
    error = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_ready = threading.Event()
        self._writer: asyncio.StreamWriter | None = None
        self._reader_task: asyncio.Task | None = None
        self._ping_task: asyncio.Task | None = None
        self._peer = ""
        self._expected_audio_seq: dict[int, int] = {}
        self.audio_lost = 0
        self.audio_total = 0

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._loop_ready.set()

    def _submit(self, coro) -> None:
        self._loop_ready.wait(timeout=5)
        if self._loop is None:
            self.error.emit("Network worker not ready")
            return
        asyncio.run_coroutine_threadsafe(coro, self._loop)

    # -- discovery ---------------------------------------------------------

    def scan(self) -> None:
        self._submit(self._scan())

    async def _scan(self) -> None:
        """Probe the usual ESP32 addresses; list the ones that answer."""
        if self._writer is not None:  # already connected: don't poke the ESP32
            self.devices_found.emit([WifiDevice("ESP32-BotConsole (connected)", self._peer)])
            return
        found: list[WifiDevice] = []
        for host in DEFAULT_HOSTS:
            try:
                _r, w = await asyncio.wait_for(
                    asyncio.open_connection(host, NET_PORT), timeout=1.5
                )
                w.close()
                found.append(WifiDevice("ESP32-BotConsole", host))
            except (OSError, asyncio.TimeoutError):
                continue
        if not found:
            self.error.emit(
                "No ESP32 found. Join the 'BotConsole' Wi-Fi network (or the same "
                "network as the ESP32) and try again, or add its IP manually."
            )
        self.devices_found.emit(found)

    # -- connection --------------------------------------------------------

    def connect_to(self, address: str) -> None:
        self._submit(self._connect(address))

    async def _connect(self, address: str) -> None:
        self._expected_audio_seq = {}
        self.audio_lost = 0
        self.audio_total = 0
        host, port = split_address(address)
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port), timeout=CONNECT_TIMEOUT_S
            )
        except (OSError, asyncio.TimeoutError) as exc:
            self.error.emit(f"Connect failed: {exc or 'timed out'}")
            return
        self._writer = writer
        self._peer = f"{host}:{port}"
        self._reader_task = asyncio.ensure_future(self._read_loop(reader))
        self._ping_task = asyncio.ensure_future(self._ping_loop())
        self.connected.emit(self._peer)

    async def _read_loop(self, reader: asyncio.StreamReader) -> None:
        try:
            while True:
                header = await reader.readexactly(3)
                ftype = header[0]
                length = struct.unpack_from("<H", header, 1)[0]
                payload = await reader.readexactly(length) if length else b""
                self._dispatch(ftype, payload)
        except (asyncio.IncompleteReadError, OSError, asyncio.CancelledError):
            pass
        finally:
            await self._drop()

    def _dispatch(self, ftype: int, payload: bytes) -> None:
        if ftype == FRAME_TELEMETRY:
            line = payload.decode("utf-8", errors="ignore").strip()
            if line:
                self.line_received.emit(line)
        elif ftype == FRAME_AUDIO:
            self._handle_audio(payload)
        elif ftype == FRAME_RECORDING:
            self.recording_chunk_received.emit(payload)

    def _handle_audio(self, data: bytes) -> None:
        # [1 byte channel][1 byte seq][2 byte LE length][PCM] - same layout as
        # the old BLE audio notification. TCP never drops/reorders, so
        # audio_lost stays 0 unless the firmware itself skips a sequence number.
        if len(data) < 4:
            return
        channel = data[0]
        seq = data[1]
        length = struct.unpack_from("<H", data, 2)[0]
        payload = bytes(data[4 : 4 + length])

        expected = self._expected_audio_seq.get(channel)
        if expected is not None:
            self.audio_lost += (seq - expected) % 256
        self._expected_audio_seq[channel] = (seq + 1) % 256
        self.audio_total += 1
        self.audio_chunk_received.emit(channel, payload)

    async def _ping_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(PING_INTERVAL_S)
                await self._write("PING")
        except asyncio.CancelledError:
            pass

    async def _drop(self) -> None:
        writer, self._writer = self._writer, None
        if self._ping_task is not None:
            self._ping_task.cancel()
            self._ping_task = None
        if writer is not None:
            try:
                writer.close()
            except OSError:
                pass
            self.disconnected.emit()

    # -- commands ----------------------------------------------------------

    async def _write(self, command: str) -> bool:
        writer = self._writer
        if writer is None:
            return False
        try:
            writer.write((command + "\n").encode())
            await writer.drain()
            return True
        except OSError:
            await self._drop()
            return False

    def send_command(self, command: str) -> None:
        self._submit(self._send(command))

    async def _send(self, command: str) -> None:
        if self._writer is None:
            self.error.emit("Not connected")
            return
        if not await self._write(command):
            self.error.emit("Send failed")

    def disconnect(self) -> None:
        self._submit(self._disconnect())

    async def _disconnect(self) -> None:
        if self._reader_task is not None:
            self._reader_task.cancel()  # its finally-block runs _drop()
            self._reader_task = None
        else:
            await self._drop()


class WifiThread(QThread):
    """Owns a private asyncio event loop that WifiWorker's coroutines run on."""

    def __init__(self, worker: WifiWorker) -> None:
        super().__init__()
        self._worker = worker
        self._loop = asyncio.new_event_loop()

    def run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._worker.attach_loop(self._loop)
        self._loop.run_forever()

    def stop(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self.wait(2000)
