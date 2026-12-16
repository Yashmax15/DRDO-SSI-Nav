"""fusion_logger.py - logs ONLY. One CSV row per telemetry packet, for the drift test.

Does no processing: it writes what the Pico measured (time, encoders, IMU, fused pose) plus the baseline pose
(the old encoder + raw-IMU-yaw algorithm, computed on the Pico from the same encoder data) so both can be compared
against your hand-measured ground truth afterwards.

    log = FusionLogger("logs")
    path = log.start()            # opens logs/fusion_YYYYmmdd_HHMMSS.csv
    log.log({...})                # keys = COLUMNS (missing keys are left blank); thread-safe
    log.stop()

Columns
  wall_time_s       laptop clock (time.time()) when the row arrived
  pico_t_us         Pico monotonic clock in microseconds: use THIS for dt between rows (laptop timing is jittery)
  seq               Pico telemetry counter (gaps = lost rows)
  frame             odometry frame id; changes on Pico reboot or RESET_ODO (a new start point!)
  enc_l_raw/_r_raw  AS5600 12-bit angle 0..4095
  enc_l_cum/_r_cum  cumulative encoder ticks (unwrapped, direction-corrected, +ve = wheel rolling forward)
  roll,pitch,yaw    IMU game rotation vector, degrees (yaw is absolute-ish, NOT relative to start)
  ax,ay,az          accelerometer, m/s^2
  gx,gy,gz          gyro, rad/s
  fused_x/_y/_heading   fused pose: metres, metres, degrees (0 = heading at start / RESET_ODO)
  base_x/_y/_heading    baseline pose (encoders + raw IMU yaw)
  speed_mps         filtered forward speed from the encoders
  imu_age_ms        age of the newest IMU rotation-vector sample at the time of the packet (large = IMU stalled)
"""
import csv
import os
import threading
import time

COLUMNS = [
    "wall_time_s", "pico_t_us", "seq", "frame",
    "enc_l_raw", "enc_r_raw", "enc_l_cum", "enc_r_cum",
    "roll", "pitch", "yaw", "ax", "ay", "az", "gx", "gy", "gz",
    "fused_x", "fused_y", "fused_heading",
    "base_x", "base_y", "base_heading",
    "speed_mps", "imu_age_ms",
]


class FusionLogger:
    def __init__(self, directory="logs", prefix="fusion"):
        self.directory = directory
        self.prefix = prefix
        self._lock = threading.Lock()
        self._f = None
        self._w = None
        self.path = None
        self.rows = 0

    @property
    def active(self):
        return self._f is not None

    def start(self):
        with self._lock:
            if self._f is not None:
                return self.path
            os.makedirs(self.directory, exist_ok=True)
            self.path = os.path.join(self.directory, time.strftime(f"{self.prefix}_%Y%m%d_%H%M%S.csv"))
            n = 1
            while os.path.exists(self.path):          # two starts within one second must not overwrite
                self.path = os.path.join(self.directory, time.strftime(f"{self.prefix}_%Y%m%d_%H%M%S") + f"_{n}.csv")
                n += 1
            self._f = open(self.path, "w", newline="")
            self._w = csv.DictWriter(self._f, fieldnames=COLUMNS, extrasaction="ignore", restval="")
            self._w.writeheader()
            self._f.flush()
            self.rows = 0
            return self.path

    def log(self, row):
        with self._lock:
            if self._f is None:
                return
            self._w.writerow(row)
            self.rows += 1
            if self.rows % 10 == 0:
                self._f.flush()

    def stop(self):
        with self._lock:
            if self._f is None:
                return None
            try:
                self._f.flush()
                self._f.close()
            finally:
                self._f = None
                self._w = None
            return self.path
