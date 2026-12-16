"""Wi-Fi (TCP) wire protocol shared with the ESP32 firmware.

The ESP32 runs a TCP server on NET_PORT (default 8888), either as its own
Wi-Fi access point ("BotConsole", ESP32 at 192.168.4.1) or joined to your
router (reachable as botconsole.local or by its IP). Everything - telemetry,
controls, live mic audio and 4-mic recordings - travels over that ONE TCP
connection. No Bluetooth is involved.

ESP32 -> host: a stream of frames  [1 byte type][uint16 LE length][payload]:

    FRAME_TELEMETRY (0)  payload = one JSON object (UTF-8, no newline)
    FRAME_AUDIO     (1)  payload = live-audio frame, laid out as below
    FRAME_RECORDING (2)  payload = a slice of the recording byte stream
                         (the framed records described below; slices may
                         split a record anywhere - the host just concatenates)

Host -> ESP32: plain newline-terminated text commands (and a "PING" every
2s so the ESP32 can drop a dead client).

Telemetry travels host<-ESP32 as newline-delimited JSON objects as FRAME_TELEMETRY frames. Any subset of keys may be present in a given line; the UI
keeps the last known value for keys that are missing. Recognised keys:

    battery       int, percent (0-100)
    distance      float, metres travelled
    speed         float, cm/s
    deviation     float, degrees, signed heading deviation from course
    heading       float, degrees, BNO055 absolute heading (0-360)
    roll          float, degrees, BNO055 roll
    pitch         float, degrees, BNO055 pitch
    accel_x       float, m/s^2, BNO055 gravity-vector X (~0 when level)
    accel_y       float, m/s^2, BNO055 gravity-vector Y (~0 when level)
    accel_z       float, m/s^2, BNO055 gravity-vector Z (~9.81 when level)
    calib         object {"sys": 0-3, "gyro": 0-3, "accel": 0-3, "mag": 0-3}
    tof_mm        float, VL53L1X range in millimetres
    tof_status    int, VL53L1X range status (0 = valid)
    us_cm         float, CH201 ultrasonic range in centimetres
    mics          array of 4 ints (0-100), levels per hardware channel, in MIC_LABELS order [FL, FR, RR, RL]

Commands travel host->ESP32 as plain newline-terminated strings on the RX
stream: "CLK", "ACLK", "STOP", "TEST" (bot controls), "MIC0".."MIC3"
/ "MICALL" / "MICSTOP" (start/stop live audio for one mic, or all 4 at
once), "RECORD <hz>" / "STOPREC" (start/early-stop a synchronized 4-mic
recording at <hz>, 2000-44100), and "PING" (keep-alive).

Live mic audio travels ESP32->host in FRAME_AUDIO frames as raw 16-bit
signed PCM, mono, at AUDIO_SAMPLE_RATE. Each FRAME_AUDIO payload is one
complete, self-delimiting audio frame with a 4-byte header: 1 byte channel
(0-3), 1 byte per-channel sequence number (wraps at 256), then a
little-endian uint16 payload length, followed by that many bytes of PCM
(at most 512). TCP never drops or reorders, so the sequence number only
reveals frames the firmware itself skipped - see WifiWorker.audio_lost /
audio_total. MIC0..MIC3 send only that channel; MICALL sends all 4
channels interleaved frame-by-frame (~4x the bandwidth of one mic; the
channels are read independently, so they are NOT sample-aligned).

A 4-mic "RECORD <hz>" capture (16-bit PCM at the requested rate, not
decimated like live audio) is first recorded into ESP32 RAM for
RECORD_DURATION_SEC (4s, or less if STOPREC arrives or RAM is short), and
only then sent in FRAME_RECORDING frames - no network I/O during capture.
The concatenated FRAME_RECORDING payloads form a byte stream of 5-byte
headers [1 byte channel][uint32 LE length] each followed by that many PCM
bytes: first a meta record (channel 0xFE, length = sample rate in Hz, no
payload), then per-channel records (channels 0-3; currently one per
channel, but the host appends repeats so chunked senders also work), then
a terminator (channel 0xFF, length 0). See app/recording.py.

Separately, over USB Serial (a different physical interface, not Wi-Fi),
"USBRECORD" sent as a plain line starts the GCC-PHAT capture. The ESP32
replies "STREAM:<rate>:<seconds>\n", then repeated text headers
"CH<n>:<byteLength>\n" each followed by exactly that many raw PCM bytes
(interleaved across channels 0-3), then "DONE\n". It streams for 4s,
boxcar-averaged 4:1 to 5kHz to fit the serial link - NOT full
RECORD_SAMPLE_RATE. See app/serial_recorder.py.
"""

from __future__ import annotations

NET_PORT = 8888
# Addresses probed by the console's "Find" button: the ESP32's own access
# point, then the mDNS name it announces when joined to a router.
DEFAULT_HOSTS = ("192.168.4.1", "botconsole.local")

FRAME_TELEMETRY = 0
FRAME_AUDIO = 1
FRAME_RECORDING = 2

MIC_LABELS = ("FL", "FR", "RR", "RL")  # index = hardware channel; ch2/ch3 are RR/RL on the board
AUDIO_SAMPLE_RATE = 10000  # decimated from the 20kHz I2S capture rate (set AUDIO_DECIMATION 1 in firmware + 20000 here for full rate)
RECORD_SAMPLE_RATE = 20000  # raw I2S rate (USBRECORD path)
# RECORD over Wi-Fi is rate-selectable: the host sends "RECORD <hz>" and the
# firmware answers with a meta record (channel 0xFE, length field = Hz)
# before the 4 channel records. This is only the fallback if no meta arrives.
NET_RECORD_SAMPLE_RATE = 20000
RECORD_DURATION_SEC = 4  # must match the firmware's RECORD_DURATION_SEC
RECORD_META_CHANNEL = 0xFE
RECORD_RATES_HZ = (44100, 32000, 22050, 20000, 16000, 12000, 10000, 8000, 5000)
RECORD_MIN_RATE_HZ = 2000
RECORD_MAX_RATE_HZ = 44100

CMD_CLOCKWISE = "CLK"
CMD_ANTICLOCKWISE = "ACLK"
CMD_STOP = "STOP"
CMD_TEST = "TEST"
CMD_MIC_STOP = "MICSTOP"
CMD_MIC_ALL = "MICALL"
CMD_RECORD = "RECORD"
CMD_STOP_RECORD = "STOPREC"
CMD_USB_RECORD = "USBRECORD"


def cmd_record(rate_hz: int) -> str:
    return f"{CMD_RECORD} {int(rate_hz)}"


def cmd_mic(channel: int) -> str:
    return f"MIC{channel}"
