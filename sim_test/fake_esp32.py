"""A stand-in for the mic board (protocol in app/protocol.py), to check mic_link.py + doa.py over a real socket.

    python sim_test/fake_esp32.py           # self-test
"""
import socket
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "sim_test")]
import gcc_phat_6pair_sim as sim                       # noqa: E402
import mic_link                                        # noqa: E402
import doa                                             # noqa: E402
from app import protocol as P                          # noqa: E402
from app.gcc_phat import MIC_POSITIONS_M               # noqa: E402

TRUE_DOA = 70.0      # speaker this far clockwise (right) of the robot's front


def frame(kind, payload):
    return bytes([kind]) + struct.pack("<H", len(payload)) + payload


def serve(server, honour_stop):
    conn, _ = server.accept()
    with conn:
        buf, rate, t0 = b"", None, 0.0
        conn.settimeout(0.05)
        while True:
            try:
                data = conn.recv(256)
                if not data:
                    return
                buf += data
            except socket.timeout:
                pass
            stop = False
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                words = line.decode().split()
                if words and words[0] == "RECORD":
                    rate, t0 = int(words[1]), time.monotonic()
                    conn.sendall(frame(P.FRAME_TELEMETRY, b'{"battery": 90}'))
                elif words == ["STOPREC"]:
                    stop = True
            if rate and ((stop and honour_stop) or time.monotonic() - t0 >= P.RECORD_DURATION_SEC):
                break
        sim.MIC_POSITIONS_M, sim.CAPTURE_S = MIC_POSITIONS_M, min(time.monotonic() - t0, 4.0)
        a = np.radians(TRUE_DOA)
        pos = np.array([2.0, 3.0])
        audio = sim.record(pos, 0.0, pos + 1.5 * np.array([np.sin(a), np.cos(a)]), np.random.default_rng(0))
        stream = struct.pack("<BI", P.RECORD_META_CHANNEL, rate)
        for ch in range(4):
            pcm = np.clip(audio[ch] * 3000, -32768, 32767).astype("<i2").tobytes()
            stream += struct.pack("<BI", ch, len(pcm)) + pcm
        stream += struct.pack("<BI", 0xFF, 0)
        for i in range(0, len(stream), 4093):          # odd size: records split across frames
            conn.sendall(frame(P.FRAME_RECORDING, stream[i:i + 4093]))
        time.sleep(0.3)


def run(honour_stop):
    server = socket.create_server(("127.0.0.1", 0))
    thread = threading.Thread(target=serve, args=(server, honour_stop), daemon=True)
    thread.start()
    t = time.monotonic()
    arrays, rate = mic_link.record("127.0.0.1", 44100, 0.6, port=server.getsockname()[1])
    angle, warnings = doa.bearing_from_capture(arrays, rate)
    print(f"STOPREC {'honoured' if honour_stop else 'ignored '}: {len(arrays[0]) / rate:.2f} s at {rate} Hz in "
          f"{time.monotonic() - t:.1f} s, DOA {angle:.1f} (true {TRUE_DOA}), warnings {warnings}")
    assert sorted(arrays) == [0, 1, 2, 3] and abs(sim.ang_err(angle, TRUE_DOA)) < 8
    server.close()


if __name__ == "__main__":
    run(True)
    run(False)
    print("OK")
