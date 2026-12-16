"""mic_link.py - Qt-free, blocking client for the ESP32 mic board, used by the robot laptop script.

Same wire format as app/wifi_worker.py + app/recording.py (see app/protocol.py). One connection per recording,
so close the Bot Console (main.py) connection while the robot is seeking: both talk to the same ESP32 server.
"""
import socket
import struct
import time

import numpy as np

from app import protocol as P


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        try:
            part = sock.recv(n - len(buf))
        except socket.timeout:
            if not buf:
                return None                 # nothing started: let the caller ping / check deadlines
            continue
        if not part:
            raise ConnectionError("ESP32 closed the connection")
        buf.extend(part)
    return bytes(buf)


def record(host, rate_hz, seconds, port=P.NET_PORT, timeout_s=20.0):
    """Record all 4 mics for about `seconds` (STOPREC ends the firmware's 4 s capture early).
    Returns ({channel: float64 samples}, sample_rate). Raises OSError / ConnectionError / TimeoutError."""
    with socket.create_connection((host, port), timeout=4.0) as sock:
        sock.settimeout(0.2)
        sock.sendall(f"{P.cmd_record(rate_hz)}\n".encode())
        t0 = last_ping = last_data = time.monotonic()
        stop_sent = False
        stream, channels, rate = bytearray(), {}, int(rate_hz)
        while True:
            now = time.monotonic()
            if not stop_sent and seconds < P.RECORD_DURATION_SEC and now - t0 >= seconds:
                sock.sendall(f"{P.CMD_STOP_RECORD}\n".encode())
                stop_sent = True
            if now - last_ping >= 2.0:
                sock.sendall(b"PING\n")
                last_ping = now
            if now - last_data > timeout_s:
                raise TimeoutError("no recording data from the ESP32")
            header = _recv_exact(sock, 3)
            if header is None:
                continue
            kind, length = header[0], struct.unpack_from("<H", header, 1)[0]
            payload = b""
            while length and not payload:
                payload = _recv_exact(sock, length) or b""
                if time.monotonic() - last_data > timeout_s:
                    raise TimeoutError("ESP32 stopped in the middle of a frame")
            if kind != P.FRAME_RECORDING:
                continue
            last_data = time.monotonic()
            stream.extend(payload)
            while len(stream) >= 5:
                ch, n = stream[0], struct.unpack_from("<I", stream, 1)[0]
                if ch == P.RECORD_META_CHANNEL:
                    rate = int(n)
                    del stream[:5]
                elif ch == 0xFF:
                    return ({c: np.frombuffer(bytes(b[:len(b) // 2 * 2]), dtype="<i2").astype(np.float64)
                             for c, b in channels.items()}, rate)
                elif len(stream) >= 5 + n:
                    channels.setdefault(ch, bytearray()).extend(stream[5:5 + n])
                    del stream[:5 + n]
                else:
                    break
