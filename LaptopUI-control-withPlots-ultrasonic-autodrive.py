# laptop_controller.py
# Laptop-side script: drive the robot, record DOA -> triangulate a sound source, build an ultrasonic obstacle
# map, log fused odometry for the drift test, and visualise it all.
#
# Needs next to it:  triangulation.py, obstacle_map.py, fusion_logger.py, plot_window.py, mic_link.py, doa.py,
# seek.py and the app/ folder of the mic code.   N = find the sound source on its own.

import socket
from pathlib import Path
import threading
import time
import math
import json
import importlib
from collections import deque

import os
import sys
import pickle
import struct
import subprocess
import tkinter as tk
import numpy as np

from triangulation import Triangulator, Estimate
from obstacle_map import OccupancyGrid
from fusion_logger import FusionLogger

import mic_link                       # ESP32 mic board over Wi-Fi
import doa as doa_est                 # 4-mic audio -> bearing (the estimator from gcc_phat_6pair_sim.py)
import seek                           # autonomous source seeking (the behaviour from gcc_phat_6pair_sim.py)
from app.tdoa_session import save_capture
from app.protocol import MIC_LABELS

# =============================
# CONFIGURATION
# =============================
PICO_IP = "192.168.137.173"  # <-- set to the IP the Pico prints in its startup banner
UDP_CMD_PORT = 1234  # UDP for motor commands (fast, non-blocking)
TCP_SENSOR_PORT = 8080  # TCP for sensor streaming
KEY_LIN = 0.6        # linear command while W/S held
KEY_ANG = 0.6        # angular command while A/D held
KEY_RELEASE_GRACE = 0.10   # s; hides key auto-repeat release/press glitches
USE_PYNPUT = False   # True = ALSO capture keys globally (even when the plot is not focused)
CLEAR_LOCATIONS_ON_QUIT = False  # True = Q empties robot_location.json (was True; it also wiped your DOA data)
DATA_TIMEOUT_S = 5.0 # reconnect TCP if no valid telemetry for this long

# ---- mic board (ESP32) ----
ESP32_HOST = "botconsole.local"  # <-- or its IP. Must be on the SAME network as the Pico and this laptop.
MIC_RATE_HZ = 44100              # the sim's rate
MIC_CAPTURE_S = 4.0              # audio per reading (robot stopped); 4 s = the firmware's full RECORD_DURATION_SEC
MIC_STRICT_TIMING = False        # True = discard captures that fail app/tdoa_session.check_timing(). Off by default:
                                 # in an echoey room it also fires on healthy hardware (10 % in simulation)
MIC_SAVE_DIR = "recordings"      # every reading is saved (same format as the Bot Console); None = don't

# ---- autonomous seek (N) ----
SEEK_AREA = (-6.0, 6.0, -6.0, 6.0)   # x_min, x_max, y_min, y_max (m, odometry
                                 # frame) that the source can be in. Tighten it to your room for faster locking.
LINK_LOSS_GIVE_UP_S = 60.0       # seek waits this long for Pico telemetry to come back before stopping
SEEK_SETTLE_S = 1.6              # stop this long before listening (also covers the Pico's 1.5 s TARGET lockout)

# ---- DOA / triangulation ----
# The mic code reports 0 = front, 90 = RIGHT (clockwise); the Pico heading is counter-clockwise, so
#     world bearing = heading - doa + MIC_MOUNT_YAW_DEG
# MIC_MOUNT_YAW_DEG = how far the array's FRONT is rotated LEFT (CCW) from the robot's front. CHECK ON THE ROBOT:
# speaker straight ahead must read about 0, speaker to the robot's right about 90.
MIC_MOUNT_YAW_DEG = 0.0
DOA_SIGN = -1
DOA_OFFSET_DEG = MIC_MOUNT_YAW_DEG
TRI_BEARING_SIGMA_DEG = 10.0   # how wrong a single DOA can be (drives the uncertainty / weighting)
TRI_MIN_MEASUREMENTS = 3       # lazy start: no estimate before this many recordings
TRI_CONVERGE_SIGMA_M = 0.50    # converged only if 1-sigma position uncertainty is below this ...
TRI_CONVERGE_RESID_M = 0.20    # ... the rays agree to within this (rms) ...
TRI_CONVERGE_SHIFT_M = 0.25    # ... and the last recording moved the estimate by less than this
DOA_SETTLE_S = 1.0             # after T the robot is stopped and given this long to stop rolling BEFORE its
                               # position is taken (and before RESET, which pulses GPIO22 on the Pico)
STANDOFF_M = 0.30              # G stops this far short of the estimated source
GOTO_ACK_TIMEOUT_S = 5.0       # a manual goal (Move / click) the Pico never acknowledges is dropped after this
GOTO_TIMEOUT_S = 90.0         # safety limit for one G drive (detours round obstacles take time; the Pico also
                               # aborts by itself after OBST_NO_PROGRESS_MS without getting closer)
AUTO_GO_ON_CONVERGE = False    # True = drive to the source automatically the moment it is converged
GOTO_BLOCK_CM = 0.0            # G refuses to start if any ultrasonic reads closer than this (0 = off). Off by default:
                               # the Pico now steers round obstacles on board (OBST_* settings in the Pico file).
                               # With OBST_AVOID = False on the Pico, set this back to ~25.
US_FRESH_S = 1.0               # an ultrasonic reading older than this is not trusted for that check

# ---- manual moves from the control window ----
# "Turn A deg, then drive D m" with D > 0 becomes one goal point for the Pico (it turns to face it, then drives,
# steering round obstacles). With D = 0 it is a turn on the spot, steered from here using the fused heading:
TURN_TOL_DEG = 4.0             # turn is done when within this of the wanted heading
TURN_KP = 0.012                # turn command per degree of heading error ...
TURN_MIN_ANG = 0.30            # ... but at least this (below it the motors only hum) ...
TURN_MAX_ANG = 0.60            # ... and at most this
TURN_TIMEOUT_S = 15.0
MIN_MOVE_M = 0.08              # shorter moves are refused (the Pico already counts them as "arrived")

# ---- ultrasonic map ----
# Mount of each sensor in the ROBOT frame: (x forward m, y left m, axis angle deg CCW). Order = Pico sensor index
# (0 = left, 1 = front, 2 = right).  !! PLACEHOLDERS: measure your robot and edit !!
# Keep identical to OBST_MOUNTS in the Pico file (the Pico uses them for its own obstacle avoidance).
US_MOUNTS = [(0.085, 0.055, 45.0), (0.11, 0.00, 0.0), (0.085, -0.055, -45.0)]
US_BEAM_HALF_DEG = 10.0        # HC-SR04 effective half-beam
MAP_HALF_SIZE_M = 6.0          # map covers +-this around the Pico's odometry origin
MAP_RES_M = 0.05

# ---- logging (drift test) ----
LOG_AUTOSTART = True           # start a CSV log as soon as telemetry arrives (L toggles / starts a new file)
LOG_DIR = "logs"

T_FIELDS = 25                  # number of comma-separated fields in a telemetry "T," line

# =============================
# GLOBAL STATE
# =============================
class RobotState:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame_id = None          # Pico odometry frame; everything position-like is only valid within one frame

        # fused pose (Pico)
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0              # heading deg
        self.speed = 0.0
        # baseline pose (encoders + raw IMU yaw)
        self.bx = 0.0
        self.by = 0.0
        self.btheta = 0.0

        self.seq = 0
        self.last_seq = None
        self.seq_gaps = 0
        self.t_us = 0
        self.imu_age_ms = 0
        self.bad_lines = 0

        self.left_enc = 0
        self.right_enc = 0
        self.cum_l = 0
        self.cum_r = 0

        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.ax = 0.0
        self.ay = 0.0
        self.az = 0.0
        self.gx = 0.0
        self.gy = 0.0
        self.gz = 0.0

        # latest ultrasonic reading per sensor: distance cm (-1 = no echo), pose at that moment, wall time
        self.us_dist = [-1.0, -1.0, -1.0]
        self.us_pose = [None, None, None]
        self.us_time = [0.0, 0.0, 0.0]

        self.path_x = deque(maxlen=5000)
        self.path_y = deque(maxlen=5000)
        self.base_x = deque(maxlen=5000)
        self.base_y = deque(maxlen=5000)

        self.estimate = None          # latest triangulation Estimate (or None)
        self.avoid_status = ""        # Pico onboard obstacle avoidance: "" = not avoiding, else e.g. "going round L"
        self.last_event = ""          # last ARRIVED / ABORT from the Pico
        self.ui_message = ""          # last result line shown in the control window

        self.connected = False
        self.last_data_time = 0
        self.sensor_packets = 0


state = RobotState()
triangulator = Triangulator(sigma_deg=TRI_BEARING_SIGMA_DEG, min_measurements=TRI_MIN_MEASUREMENTS,
                            converge_shift_m=TRI_CONVERGE_SHIFT_M, converge_sigma_m=TRI_CONVERGE_SIGMA_M,
                            converge_resid_m=TRI_CONVERGE_RESID_M)
obstacle_map = OccupancyGrid(half_size_m=MAP_HALF_SIZE_M, res_m=MAP_RES_M, mounts=US_MOUNTS,
                             beam_half_deg=US_BEAM_HALF_DEG)
fusion_log = FusionLogger(LOG_DIR)
log_enabled = LOG_AUTOSTART

# Location history (resets each script run)
location_history = []
location_event = threading.Event()
last_location_data = None
json_lock = threading.Lock()

# Global running flag for graceful shutdown
running = True

# =============================
# NETWORK COMMUNICATION
# =============================
udp_sock = None
tcp_sock = None
recv_buffer = ""
tcp_connect_time = 0.0


def connect_udp():
    """Initialize UDP socket for commands"""
    global udp_sock
    try:
        udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        print(f"UDP command socket ready for {PICO_IP}:{UDP_CMD_PORT}")
        return True
    except Exception as e:
        print(f"UDP socket error: {e}")
        return False


def connect_tcp():
    """Connect TCP socket for sensor streaming"""
    global tcp_sock, recv_buffer, tcp_connect_time
    retry_delay = 2.0
    while running:
        try:
            print(f"Connecting TCP to {PICO_IP}:{TCP_SENSOR_PORT}...")
            tcp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            tcp_sock.settimeout(5)
            tcp_sock.connect((PICO_IP, TCP_SENSOR_PORT))
            tcp_sock.settimeout(0.1)
            recv_buffer = ""
            tcp_connect_time = time.time()
            print("TCP connected!")
            with state.lock:
                state.connected = False
                state.last_seq = None
            return
        except Exception as e:
            print(f"TCP connection failed: {e}, retrying in {retry_delay:.1f}s...")
            time.sleep(retry_delay)
            retry_delay = min(retry_delay * 1.5, 10.0)


def send_command(linear, angular):
    """Send motor command via UDP (non-blocking, overwrites old commands)"""
    global udp_sock
    try:
        if udp_sock is None:
            connect_udp()
        if udp_sock:
            msg = f"{linear:.3f},{angular:.3f},1000.000,1000.000"
            udp_sock.sendto(msg.encode(), (PICO_IP, UDP_CMD_PORT))
    except Exception as e:
        print(f"UDP send error: {e}")
        udp_sock = None


def send_raw(text):
    """Send a one-off text command (e.g. MOTORTEST, RESET_ODO) to the Pico over UDP."""
    global udp_sock
    try:
        if udp_sock is None:
            connect_udp()
        if udp_sock:
            udp_sock.sendto(text.encode(), (PICO_IP, UDP_CMD_PORT))
    except Exception as e:
        print(f"UDP send error: {e}")
        udp_sock = None


# =============================
# TELEMETRY PARSING
# =============================
def parse_frame(line):
    """'payload*HH' -> payload if the checksum matches, else None (corrupted / truncated line)."""
    i = line.rfind('*')
    if i < 0 or len(line) - i != 3:
        return None
    try:
        want = int(line[i + 1:], 16)
    except ValueError:
        return None
    payload = line[:i]
    if (sum(payload.encode('ascii', 'ignore')) & 0xFF) != want:
        return None
    return payload


def sync_frame(frame):
    """Every position-like quantity belongs to one Pico odometry frame. If the frame changes (Pico rebooted,
    or RESET_ODO) the old path / map / DOA recordings are meaningless -> drop them. Call WITHOUT state.lock."""
    changed = False
    with state.lock:
        if state.frame_id is None:
            state.frame_id = frame
        elif state.frame_id != frame:
            changed = True
            state.frame_id = frame
            state.path_x.clear(); state.path_y.clear()
            state.base_x.clear(); state.base_y.clear()
            state.estimate = None
            state.last_seq = None
    if changed:
        print("\n*** Pico odometry frame changed (reboot or RESET_ODO): path, obstacle map and DOA recordings cleared ***\n")
        obstacle_map.clear()
        triangulator.clear()
        cancel_goal("frame changed")
        save_measurements()


_sign_chk = {"ref": None, "hist": deque(maxlen=8), "warned": False}
M_PER_TICK = 2 * math.pi * 0.035 / 4096        # only for the check below (same wheel as the Pico)


def encoder_sign_check(frame, cum_l, cum_r, heading):
    """Watch 0.5 s stretches. When the IMU says the robot went STRAIGHT and both wheels moved, they must have
    moved the SAME way (cum values arrive with the Pico's ENC_*_SIGN already applied). If most recent straight
    stretches disagree, an ENC_*_SIGN on the Pico is wrong and the plot shows far too little movement."""
    c = _sign_chk
    now = time.time()
    ref = c["ref"]
    if ref is None or ref[0] != frame:
        c["ref"] = (frame, now, cum_l, cum_r, heading)
        return
    if now - ref[1] < 0.5:
        return
    c["ref"] = (frame, now, cum_l, cum_r, heading)
    dl, dr = (cum_l - ref[2]) * M_PER_TICK, (cum_r - ref[3]) * M_PER_TICK
    dh = abs((heading - ref[4] + 180.0) % 360.0 - 180.0)
    if dh > 3.0 or abs(dl) < 0.03 or abs(dr) < 0.03:
        return                                   # turning, or not really moving: says nothing about the signs
    c["hist"].append(dl * dr < 0)
    bad = sum(c["hist"])
    if len(c["hist"]) >= 3 and bad >= 0.75 * len(c["hist"]) and not c["warned"]:
        c["warned"] = True
        notify("WARNING: while driving straight the two wheel encoders count in OPPOSITE directions "
               f"({bad}/{len(c['hist'])} checks). Flip ENC_RIGHT_SIGN (or ENC_LEFT_SIGN) on the Pico: "
               "the robot's position is badly under-reported.")
    elif c["warned"] and bad == 0 and len(c["hist"]) >= 4:
        c["warned"] = False


def process_telemetry(payload):
    global log_enabled
    parts = payload.split(",")
    if len(parts) != T_FIELDS:
        with state.lock:
            state.bad_lines += 1
        return
    try:
        seq = int(parts[1])
        t_us = int(parts[2])
        frame = int(parts[3])
        left_enc, right_enc, cum_l, cum_r = (int(p) for p in parts[4:8])
        (roll, pitch, yaw, ax, ay, az, gx, gy, gz,
         fx, fy, fth, ox, oy, oth, speed) = (float(p) for p in parts[8:24])
        imu_age = int(parts[24])
    except ValueError:
        with state.lock:
            state.bad_lines += 1
        return

    sync_frame(frame)
    with state.lock:
        if state.last_seq is not None and seq != state.last_seq + 1:
            state.seq_gaps += (seq - state.last_seq - 1) if seq > state.last_seq else 0
        state.last_seq = seq
        state.seq = seq
        state.t_us = t_us
        state.left_enc, state.right_enc, state.cum_l, state.cum_r = left_enc, right_enc, cum_l, cum_r
        state.roll, state.pitch, state.yaw = roll, pitch, yaw
        state.ax, state.ay, state.az = ax, ay, az
        state.gx, state.gy, state.gz = gx, gy, gz
        state.x, state.y, state.theta, state.speed = fx, fy, fth, speed
        state.bx, state.by, state.btheta = ox, oy, oth
        state.imu_age_ms = imu_age
        state.path_x.append(fx)
        state.path_y.append(fy)
        state.base_x.append(ox)
        state.base_y.append(oy)
        state.last_data_time = time.time()
        state.sensor_packets += 1
        state.connected = True

    encoder_sign_check(frame, cum_l, cum_r, fth)

    if log_enabled and not fusion_log.active:
        print(f"Logging fused odometry to {fusion_log.start()}")
    fusion_log.log({
        "wall_time_s": f"{time.time():.3f}", "pico_t_us": t_us, "seq": seq, "frame": frame,
        "enc_l_raw": left_enc, "enc_r_raw": right_enc, "enc_l_cum": cum_l, "enc_r_cum": cum_r,
        "roll": roll, "pitch": pitch, "yaw": yaw, "ax": ax, "ay": ay, "az": az, "gx": gx, "gy": gy, "gz": gz,
        "fused_x": fx, "fused_y": fy, "fused_heading": fth,
        "base_x": ox, "base_y": oy, "base_heading": oth,
        "speed_mps": speed, "imu_age_ms": imu_age,
    })


def process_ultrasonic(payload):
    # U,t_us,frame,sensor,dist_cm,x,y,heading
    parts = payload.split(",")
    if len(parts) != 8:
        with state.lock:
            state.bad_lines += 1
        return
    try:
        frame = int(parts[2])
        idx = int(parts[3])
        dist = float(parts[4])
        x, y, th = float(parts[5]), float(parts[6]), float(parts[7])
    except ValueError:
        with state.lock:
            state.bad_lines += 1
        return
    if not (0 <= idx < 3):
        return
    sync_frame(frame)
    with state.lock:
        state.us_dist[idx] = dist
        state.us_pose[idx] = (x, y, th)
        state.us_time[idx] = time.time()
    obstacle_map.add_reading(idx, dist, x, y, th)


def process_location(payload):
    global last_location_data
    # LOCATION:x,y,heading,frame,t_us
    parts = payload[9:].split(",")
    if len(parts) != 5:
        print(f"Malformed LOCATION line ignored: {payload!r}")
        return
    try:
        loc_x, loc_y, loc_angle = float(parts[0]), float(parts[1]), float(parts[2])
        frame = int(parts[3])
    except ValueError:
        print(f"Malformed LOCATION line ignored: {payload!r}")
        return
    sync_frame(frame)
    print("\n" + "=" * 50)
    print("CURRENT ROBOT LOCATION:")
    print(f"  X:     {loc_x:.4f} m")
    print(f"  Y:     {loc_y:.4f} m")
    print(f"  Angle: {loc_angle:.2f}°")
    print("=" * 50 + "\n")

    location_data = {
        "id": int(time.time() * 1000),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "x": loc_x,
        "y": loc_y,
        "angle": loc_angle,
        "frame": frame,
    }
    location_history.append(location_data)
    with json_lock:
        try:
            with open("robot_location.json", "r") as f:
                existing_data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            existing_data = []
        existing_data.append(location_data)
        with open("robot_location.json", "w") as f:
            json.dump(existing_data, f, indent=2)
        print(f"Location #{len(existing_data)} saved to robot_location.json")

    last_location_data = location_data
    location_event.set()


def process_nav(payload):
    """N,frame,id,state,reason - status of the onboard goal. Only this ends a goal: it names the goal, so a line
    that was stuck in a buffer during a Wi-Fi dropout can never be taken for the current one."""
    global goal_acked
    parts = payload.split(",")
    if len(parts) != 5:
        return
    try:
        frame, gid = int(parts[1]), int(parts[2])
    except ValueError:
        return
    sync_frame(frame)
    with goal_lock:
        if not drive_goal_active or gid != goal_id:
            return
        goal_acked = True
        label = goal_label
    status, reason = parts[3], parts[4]
    if status in ("arrived", "abort"):
        with state.lock:
            state.avoid_status = ""
            state.last_event = "ARRIVED" if status == "arrived" else "ABORT " + reason
        cancel_goal(status, quiet=True)
        if label != "seek":                         # seek reports its own progress
            notify(f"Goal {label}: arrived" if status == "arrived" else f"Goal {label}: Pico aborted ({reason})")


def process_event(payload):
    # EVT:ARRIVED | EVT:ABORT,reason | EVT:AVOID,side,clear_cm | EVT:AVOID_DONE
    ev = payload[4:]
    if ev.startswith("ARRIVED"):
        print("Pico: target reached")
        with state.lock:
            state.avoid_status = ""
    elif ev.startswith("ABORT"):
        reason = ev[6:] or 'unknown reason'
        print(f"Pico: auto-drive aborted ({reason})")
        with state.lock:
            state.avoid_status = ""
    elif ev.startswith("AVOID_DONE"):
        print("Pico: obstacle passed, heading for the goal again")
        with state.lock:
            state.avoid_status = ""
    elif ev.startswith("AVOID"):
        parts = ev.split(",")
        side = {"L": "left", "R": "right"}.get(parts[1] if len(parts) > 1 else "", "?")
        clear = parts[2] if len(parts) > 2 else "?"
        print(f"Pico: obstacle {clear} cm ahead - steering {side} round it")
        with state.lock:
            state.avoid_status = f"AVOIDING (steering {side}, obstacle was {clear} cm ahead)"
    else:
        print(f"Pico event: {ev}")


def process_line(line):
    line = line.strip()
    if not line:
        return
    if line.startswith("MT:"):                      # diagnostic text (I2C scan, motor test results)
        print("[Pico] " + line[3:])
        return
    payload = parse_frame(line)
    if payload is None:
        with state.lock:
            state.bad_lines += 1
        return
    if payload.startswith("T,"):
        process_telemetry(payload)
    elif payload.startswith("U,"):
        process_ultrasonic(payload)
    elif payload.startswith("LOCATION:"):
        process_location(payload)
    elif payload.startswith("EVT:"):
        process_event(payload)
    elif payload.startswith("N,"):
        process_nav(payload)
    else:
        with state.lock:
            state.bad_lines += 1


def receive_loop():
    """Background thread to receive sensor data via TCP"""
    global tcp_sock, recv_buffer, running

    while running:
        if tcp_sock is None:
            connect_tcp()
        if not running:
            break

        try:
            if tcp_sock is None:
                continue

            # Connected but no *valid* telemetry for a while (stale socket, wrong protocol, Pico rebooted...)
            # -> drop and reconnect.
            with state.lock:
                last_ok = state.last_data_time
            if time.time() - max(last_ok, tcp_connect_time) > DATA_TIMEOUT_S:
                raise ConnectionError(f"no valid telemetry for {DATA_TIMEOUT_S:.0f}s")

            data = tcp_sock.recv(1024)
            if not data:
                raise ConnectionError("TCP sensor socket closed by peer")

            recv_buffer += data.decode(errors="ignore")
            if len(recv_buffer) > 4096 and "\n" not in recv_buffer:
                recv_buffer = ""   # garbage with no line breaks; resync

            while "\n" in recv_buffer:
                line, recv_buffer = recv_buffer.split("\n", 1)
                try:
                    process_line(line)
                except Exception as e:      # a bad line must never kill the receive thread
                    print(f"Line handling error ({type(e).__name__}: {e}) on {line[:60]!r}")

        except socket.timeout:
            # nothing arrived within the recv timeout; the staleness check at the top of the loop decides
            # when to reconnect
            time.sleep(0.05)
        except KeyboardInterrupt:
            print("TCP receive loop interrupted, shutting down")
            break
        except Exception as e:
            print(f"TCP receive error: {e}")
            try:
                if tcp_sock:
                    tcp_sock.close()
            except Exception:
                pass
            tcp_sock = None
            with state.lock:
                state.connected = False
            time.sleep(1)


# =============================
# DOA RECORDING / TRIANGULATION
# =============================
def doa_to_world_bearing(doa_deg, heading_deg):
    return (DOA_SIGN * doa_deg + DOA_OFFSET_DEG + heading_deg) % 360.0


def update_angle_in_json(loc_id, angle, bearing):
    """Attach the DOA to the robot_location.json entry of THIS recording (matched by id).
    (The old code wrote it to whatever entry was last, i.e. one recording late.)"""
    with json_lock:
        try:
            with open("robot_location.json", "r") as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            print("robot_location.json missing/unreadable: DOA not attached")
            return
        for entry in reversed(data):
            if entry.get("id") == loc_id:
                entry["srp_angle"] = angle
                entry["goal_angle"] = bearing     # world bearing of the source from this location
                break
        else:
            print("Warning: location entry not found in robot_location.json: DOA not attached")
            return
        with open("robot_location.json", "w") as f:
            json.dump(data, f, indent=4)
    print(f"SRP angle saved: {angle}")


def save_measurements():
    with json_lock:
        try:
            with open("doa_measurements.json", "w") as f:
                json.dump(triangulator.measurements(), f, indent=2)
        except Exception as e:
            print(f"Could not save doa_measurements.json: {e}")


def refresh_estimate():
    est = triangulator.estimate()
    with state.lock:
        state.estimate = est
    return est


def save_capture_csv(path, arrays, rate):
    """One CSV per recording: sample, time_s, then one column per mic (raw int16 values). Channels of unequal
    length are padded with empty cells."""
    chans = sorted(arrays)
    cols = [np.asarray(arrays[c]).astype(np.int64) for c in chans]
    n = max((len(a) for a in cols), default=0)
    names = [f"mic{c}_{MIC_LABELS[c]}" if c < len(MIC_LABELS) else f"mic{c}" for c in chans]
    with open(path, "w", newline="") as f:
        f.write("sample,time_s," + ",".join(names) + "\n")
        for i in range(n):
            f.write(f"{i},{i / rate:.6f}," + ",".join(str(a[i]) if i < len(a) else "" for a in cols) + "\n")


def capture_doa():
    """Record on the ESP32 and return the array-local DOA in degrees. Raises on failure."""
    arrays, rate = mic_link.record(ESP32_HOST, MIC_RATE_HZ, MIC_CAPTURE_S)
    if MIC_SAVE_DIR and arrays:
        try:
            pcm = {c: a.astype("<i2").tobytes() for c, a in arrays.items()}
            name = f"seek_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}"
            out = Path(MIC_SAVE_DIR) / name
            save_capture(out, pcm, rate, "wifi-robot")
            save_capture_csv(out / f"{name}.csv", arrays, rate)
        except Exception as e:
            print(f"Could not save the recording: {e}")
    angle, warnings = doa_est.bearing_from_capture(arrays, rate, MIC_STRICT_TIMING)
    for w in warnings:
        print("  mic warning: " + w)
    print(f"  DOA {angle:.1f}° (0 = front, 90 = right)")
    return angle


def prompt_for_doa():
    """Ask what to do after the audio is recorded. Returns the DOA in degrees, or None if cancelled."""
    print("The robot is stopped. Type one of:")
    print("  done            record on the ESP32 and compute the DOA")
    print("  doa ANGLE       skip the mics, enter the DOA (0 = front, 90 = right) by hand")
    print("  cancel")
    while True:
        words = input("> ").strip().lower().split()
        if not words:
            continue
        if words[0] == "cancel":
            return None
        doa = None
        try:
            if words[0] == "doa" and len(words) == 2:
                doa = float(words[1])
            elif words[0] == "done" and len(words) == 1:
                print("Recording ...")
                doa = float(capture_doa())
            else:
                print("Not recognised. Use: done | doa ANGLE | cancel")
                continue
        except Exception as e:
            print(f"Could not get a DOA ({type(e).__name__}: {e}). Fix it and try again, or type cancel.")
            continue
        if not (doa == doa and abs(doa) < 1e6):
            print("DOA is not a finite number; try again or type cancel.")
            continue
        return doa


def report_estimate():
    n = len(triangulator)
    est = refresh_estimate()
    if est is None:
        print(f"Recording {n} saved. The first position estimate needs {TRI_MIN_MEASUREMENTS} recordings:"
              f" drive the robot (WASD) to a different spot and press T again.")
        return
    print("\n" + "=" * 50)
    print(f"SOURCE ESTIMATE from {est.n} recordings:  {est.summary()}")
    for m, r, t in zip(triangulator.measurements(), est.resid_m, est.t_along_m):
        print(f"   #{m['id']}: robot ({m['x']:.2f},{m['y']:.2f}) hdg {m['heading']:.0f}°  doa {m['doa']:.1f}°"
              f" -> bearing {m['bearing']:.1f}°   miss {r:+.2f} m   {'BEHIND' if t < 0 else ''}")
    if est.converged:
        print("CONVERGED. Press G to drive to it (stops %.2f m short)." % STANDOFF_M)
    else:
        print("NOT converged:")
        for r in est.reasons:
            print("   - " + r)
        print("Record from more spread-out positions, U = undo the last recording, or G = go anyway.")
    print("=" * 50 + "\n")
    if est.converged and AUTO_GO_ON_CONVERGE:
        start_goto()


def tdoa_task():
    """T key: stop, take the robot's pose, record + get the DOA, add it to the triangulation."""
    global recording
    recording = True              # motion keys are ignored and zero commands are sent while recording
    try:
        cancel_goal("recording started", quiet=True)
        print(f"Stopping; letting the robot settle for {DOA_SETTLE_S:.1f} s ...")
        time.sleep(DOA_SETTLE_S)          # zero commands are already streaming (recording flag)
        loc = request_reset(timeout=10, block=True)
        if not loc:
            print("DOA recording aborted: no location response from the Pico")
            return
        doa = prompt_for_doa()
        if doa is None:
            print("DOA recording cancelled.")
            return
        x, y = loc["x"], loc["y"]
        bearing = doa_to_world_bearing(doa, loc["angle"])
        triangulator.add(x, y, loc["angle"], doa, bearing, frame=loc["frame"],
                         extra={"loc_id": loc["id"], "timestamp": loc["timestamp"]})
        update_angle_in_json(loc["id"], doa, bearing)
        save_measurements()
        report_estimate()
    finally:
        recording = False


def undo_measurement():
    m = triangulator.undo()
    if m is None:
        print("No DOA recordings to undo")
        return
    save_measurements()
    est = refresh_estimate()
    print(f"Removed recording #{m['id']}. {len(triangulator)} left"
          + (f"; estimate now {est.summary()}" if est else "; no estimate (need %d)" % TRI_MIN_MEASUREMENTS))


def clear_measurements():
    triangulator.clear()
    save_measurements()
    refresh_estimate()
    print("All DOA recordings cleared")


# =============================
# GOAL DRIVE
# =============================
current_lin = 0.0
current_ang = 0.0
goal_x = None
goal_y = None
goal_set_time = None
drive_goal_active = False
recording = False
goal_lock = threading.Lock()
goal_id = int(time.time()) % 1000000      # unique per goal, also across restarts of this script
goal_acked = False
goal_msg = ""
goal_sent = 0.0
goal_label = ""               # what the current goal is ("source", "manual (1.00, 0.50)", ...)
turn_target = None            # wanted heading (deg) of an on-the-spot turn, or None
turn_set_time = None


def notify(text):
    """Print to the terminal AND show it in the control window."""
    print(text)
    with state.lock:
        state.ui_message = text


def cancel_goal(reason, quiet=False):
    global drive_goal_active, goal_set_time, turn_target, turn_set_time
    with goal_lock:
        was = drive_goal_active or turn_target is not None
        drive_goal_active = False
        goal_set_time = None
        turn_target = None
        turn_set_time = None
    with state.lock:
        state.avoid_status = ""
    if was and not quiet:
        notify(f"Goal stopped ({reason})")


def auto_ready():
    """None if a goal / turn may start, else the reason it may not."""
    with state.lock:
        connected, age, imu_age = state.connected, time.time() - state.last_data_time, state.imu_age_ms
    if not connected or age > 1.0:
        return "no live telemetry from the Pico"
    if imu_age > 300:
        return f"IMU stale ({imu_age} ms): heading unknown"
    if recording:
        return "busy recording a DOA"
    return None


def set_goal(x, y, label, tol=0.08, timeout_s=None):
    """Give the Pico a goal (x, y, odometry frame). It drives there and avoids obstacles on its own."""
    global goal_x, goal_y, goal_set_time, drive_goal_active, goal_label, turn_target
    global goal_id, goal_acked, goal_msg, goal_sent
    with state.lock:
        frame, d = state.frame_id, math.hypot(x - state.x, y - state.y)
    if timeout_s is None:
        timeout_s = min(15.0 + 15.0 * d, 60.0)
    with goal_lock:
        goal_id += 1
        goal_acked, goal_sent = False, 0.0
        goal_msg = f"GOTO {goal_id} {frame} {x:.3f} {y:.3f} {tol:.2f} {timeout_s:.0f}"
        goal_x, goal_y = x, y
        goal_set_time = time.time()
        drive_goal_active = True
        goal_label = label
        turn_target = None
    with state.lock:
        state.last_event = ""
        state.avoid_status = ""


def goto_absolute(x, y):
    seek_stop.set()
    why = auto_ready()
    if why:
        notify(f"Not started: {why}")
        return
    with state.lock:
        d = math.hypot(x - state.x, y - state.y)
    if d < MIN_MOVE_M:
        notify(f"Already there ({d * 100:.0f} cm away)")
        return
    cancel_goal("new goal", quiet=True)
    set_goal(x, y, f"manual ({x:.2f}, {y:.2f})")
    notify(f"Driving to ({x:.2f}, {y:.2f}), {d:.2f} m away. Any WASD key or P cancels.")


def move_relative(turn_deg, dist_m):
    """Turn turn_deg (+ = left / CCW) from the current heading, then drive dist_m straight (0 = only turn)."""
    global turn_target, turn_set_time
    seek_stop.set()
    why = auto_ready()
    if why:
        notify(f"Not started: {why}")
        return
    if dist_m < 0:
        notify("Distance must be >= 0 (to go backwards, turn 180 first)")
        return
    with state.lock:
        x, y, th = state.x, state.y, state.theta
    cancel_goal("new goal", quiet=True)
    if dist_m == 0.0:
        if abs(turn_deg) < TURN_TOL_DEG:
            notify("Nothing to do (turn smaller than the tolerance, distance 0)")
            return
        with goal_lock:
            turn_target = (th + turn_deg + 180.0) % 360.0 - 180.0
            turn_set_time = time.time()
        notify(f"Turning {abs(turn_deg):.0f}° {'left' if turn_deg > 0 else 'right'} on the spot "
               f"(to heading {turn_target:.0f}°)")
        return
    if dist_m < MIN_MOVE_M:
        notify(f"Distance too short (min {MIN_MOVE_M * 100:.0f} cm)")
        return
    h = math.radians(th + turn_deg)
    tx, ty = x + dist_m * math.cos(h), y + dist_m * math.sin(h)
    set_goal(tx, ty, f"{dist_m:.2f} m at {turn_deg:+.0f}°")
    side = "straight" if abs(turn_deg) < 0.5 else f"{abs(turn_deg):.0f}° {'left' if turn_deg > 0 else 'right'}"
    notify(f"Moving {dist_m:.2f} m {side} -> goal ({tx:.2f}, {ty:.2f}). Any WASD key or P cancels.")


def turn_command():
    """Angular command for an active on-the-spot turn (or None when no turn is active / it just finished)."""
    global turn_target, turn_set_time
    with goal_lock:
        tgt, t0 = turn_target, turn_set_time
    if tgt is None:
        return None
    with state.lock:
        th, age = state.theta, time.time() - state.last_data_time
    if age > 1.0:
        cancel_goal("telemetry lost during turn")
        return None
    if time.time() - t0 > TURN_TIMEOUT_S:
        cancel_goal(f"turn took longer than {TURN_TIMEOUT_S:.0f} s")
        return None
    err = (tgt - th + 180.0) % 360.0 - 180.0          # + = must turn left (CCW)
    if abs(err) <= TURN_TOL_DEG:
        with goal_lock:
            turn_target = None
        with state.lock:
            state.last_event = "TURN DONE"
        notify(f"Turn done (heading {th:.0f}°, error {err:+.1f}°)")
        return None
    mag = min(max(abs(err) * TURN_KP, TURN_MIN_ANG), TURN_MAX_ANG)
    return -mag if err > 0 else mag                    # robot command: ang > 0 = turn RIGHT


def obstacle_close():
    """(sensor name, cm) of the closest FRESH ultrasonic reading below GOTO_BLOCK_CM, else None."""
    if not GOTO_BLOCK_CM:
        return None
    now = time.time()
    worst = None
    with state.lock:
        for i, name in enumerate(("left", "front", "right")):
            d, t = state.us_dist[i], state.us_time[i]
            if d > 0 and now - t < US_FRESH_S and d < GOTO_BLOCK_CM and (worst is None or d < worst[1]):
                worst = (name, d)
    return worst


def start_goto():
    """G key: drive to the estimated source (stopping STANDOFF_M short), converged or not.
    Refuses to start while an ultrasonic sensor sees something closer than GOTO_BLOCK_CM."""
    global goal_x, goal_y, goal_set_time, drive_goal_active
    est = refresh_estimate()
    if est is None:
        print(f"No source estimate yet: need {TRI_MIN_MEASUREMENTS} DOA recordings (have {len(triangulator)})")
        return
    if est.sigma_m == float("inf"):
        print("Estimate unusable (rays parallel); record from other positions first")
        return
    if not est.converged:
        print("WARNING: estimate is NOT converged (" + "; ".join(est.reasons) + ") - going anyway as requested")
    with state.lock:
        rx, ry = state.x, state.y
    dx, dy = est.x - rx, est.y - ry
    d = math.hypot(dx, dy)
    if d <= STANDOFF_M + 0.05:
        print(f"Already within {STANDOFF_M:.2f} m of the estimated source ({d:.2f} m away)")
        return
    close = obstacle_close()
    if close is not None:
        print(f"G blocked: the {close[0]} ultrasonic reads {close[1]:.0f} cm (< {GOTO_BLOCK_CM:.0f} cm). "
              f"Back the robot away (S key) and press G again.")
        return
    now = time.time()
    with state.lock:
        have_us = any(now - t < US_FRESH_S for t in state.us_time)
    if GOTO_BLOCK_CM and not have_us:
        print("WARNING: no fresh ultrasonic readings - starting WITHOUT the obstacle pre-check")
    k = (d - STANDOFF_M) / d
    cancel_goal("new goal", quiet=True)
    set_goal(rx + dx * k, ry + dy * k, "sound source")
    notify(f"Driving to ({goal_x:.2f}, {goal_y:.2f}), {STANDOFF_M:.2f} m short of the source at "
           f"({est.x:.2f}, {est.y:.2f}). Any WASD key or P cancels.")


# =============================
# AUTONOMOUS SEEK  (N key)
# =============================
seek_stop = threading.Event()
seek_active = False


class SeekRobot:
    """seek.Seeker's view of the real robot: Pico for pose / driving / avoidance, ESP32 for listening."""

    def __init__(self):
        self.lost = False
        with state.lock:
            self.frame = state.frame_id

    def check(self):
        if seek_stop.is_set() or not running:
            raise seek.Cancelled("stopped by the user")
        with state.lock:
            frame, age = state.frame_id, time.time() - state.last_data_time
        if frame != self.frame:
            raise seek.Cancelled("the Pico odometry frame changed: it REBOOTED (check power) or RESET_ODO was sent")
        if age > LINK_LOSS_GIVE_UP_S:
            raise seek.Cancelled(f"no telemetry from the Pico for {LINK_LOSS_GIVE_UP_S:.0f} s")
        if age > 1.0 and not self.lost:
            self.lost = True
            notify("Pico telemetry lost - the robot finishes its current goal on its own; waiting")
        elif age <= 1.0 and self.lost:
            self.lost = False
            notify("Pico telemetry is back")

    def wait_telemetry(self):
        self.check()
        while self.lost:
            time.sleep(0.05)
            self.check()

    def wait(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            self.check()
            time.sleep(0.05)

    def say(self, text):
        notify(text)

    def pose(self):
        with state.lock:
            return state.x, state.y, state.theta

    def obstacle_points(self):
        return obstacle_map.occupied_points()

    def listen(self):
        self.wait(SEEK_SETTLE_S)
        self.wait_telemetry()                 # the heading must be current
        heading = self.pose()[2]
        try:
            angle = capture_doa()
        except Exception as e:
            notify(f"Recording unusable: {type(e).__name__}: {e}")
            return None
        self.check()
        return doa_to_world_bearing(angle, heading)

    def drive(self, goal, tol=0.12):
        """Send one onboard goal and wait for the Pico's verdict. A telemetry dropout only delays the answer."""
        self.wait_telemetry()
        why = auto_ready()
        if why:
            raise seek.Cancelled(why)
        start = self.pose()[:2]
        if math.hypot(goal[0] - start[0], goal[1] - start[1]) <= max(tol, MIN_MOVE_M):
            return 0.0, "arrived"
        with state.lock:
            state.last_event = ""
        set_goal(goal[0], goal[1], "seek", tol)
        unanswered = 0.0
        while drive_goal_active:
            time.sleep(0.05)
            self.check()
            if not goal_acked and not self.lost:
                unanswered += 0.05
                if unanswered > 5.0:
                    raise seek.Cancelled("the Pico does not answer GOTO - upload the new pico-final-working.py")
        self.wait_telemetry()
        with state.lock:
            event = state.last_event
        p = self.pose()[:2]
        moved = math.hypot(p[0] - start[0], p[1] - start[1])
        if event == "ARRIVED":
            return moved, "arrived"
        reason = event[6:] if event.startswith("ABORT") else "no answer in time"
        if "stale" in reason or "disabled" in reason or reason == "old_frame":
            raise seek.Cancelled("Pico: " + reason)
        return moved, "abort:" + reason


def publish_seek_reading(seeker, pos, bearing):
    """Show the seek's rays and grid estimate in the existing plot window (and keep G / U working)."""
    heading = state.theta
    triangulator.add(pos[0], pos[1], heading, (heading - bearing + MIC_MOUNT_YAW_DEG) % 360.0, bearing,
                     frame=state.frame_id)
    save_measurements()
    loc = seeker.loc
    e = Estimate()
    e.x, e.y, e.n, e.sigma_m = float(loc.est[0]), float(loc.est[1]), loc.n, loc.sigma
    e.converged = loc.converged
    e.reasons = [] if e.converged else [f"only {100 * loc.mass:.0f}% of the probability near the estimate"]
    with state.lock:
        state.estimate = e if loc.n >= 2 else None


def seek_task():
    global seek_active
    why = auto_ready()
    if why:
        notify(f"Seek not started: {why}")
        return
    seek_stop.clear()
    seek_active = True
    cancel_goal("seek", quiet=True)
    triangulator.clear()
    try:
        notify("SEEKING the sound source. Keep it playing continuously. P or any drive key stops.")
        r = seek.Seeker(SeekRobot(), SEEK_AREA, on_reading=publish_seek_reading).run()
        notify(f"{'ARRIVED at' if r['ok'] else 'GAVE UP; best guess'} ({r['est'][0]:.2f}, {r['est'][1]:.2f}) "
               f"after {r['reads']} readings")
    except seek.Cancelled as e:
        notify(f"Seek stopped: {e}")
    except Exception as e:
        notify(f"Seek failed: {type(e).__name__}: {e}")
    finally:
        seek_active = False
        cancel_goal("seek ended", quiet=True)


def toggle_seek():
    if seek_active:
        seek_stop.set()
        emergency_stop()
    else:
        run_in_background(seek_task)


def request_reset(timeout=None, block=False):
    """Send reset command via UDP and optionally block until LOCATION is received.

    If `block` is True, this will wait up to `timeout` seconds for a LOCATION message
    to arrive and return the location dict on success, or `None` on timeout/failure.
    If `block` is False, returns True on successful send, False on error.
    """
    global udp_sock, current_lin, current_ang, last_location_data
    current_lin = 0.0
    current_ang = 0.0

    if block:
        last_location_data = None
        location_event.clear()

    try:
        if udp_sock is None:
            connect_udp()
        if udp_sock:
            udp_sock.sendto(b"RESET", (PICO_IP, UDP_CMD_PORT))
            print("\n" + "=" * 50)
            print("RESET COMMAND SENT - Waiting for location...")
            print("=" * 50)

            if block:
                if location_event.wait(timeout):
                    return last_location_data
                print("Timeout waiting for location response")
                return None
            return True
        return False if not block else None
    except Exception as e:
        print(f"Reset send error: {e}")
        return False if not block else None


# =============================
# KEYBOARD / COMMAND HANDLING
# =============================
# Keys (legend also in the control window, KEY_HELP): W/S forward/back, A/D turn, R reset+location, T record DOA, G go to estimated source,
#       U undo last DOA, C clear DOA recordings, L logging on/off, O zero odometry, P stop, M motor test, Q quit.
# Held keys live in keys_state: key -> None while held, or the release timestamp
# (kept for KEY_RELEASE_GRACE so OS key auto-repeat doesn't make the robot stutter).
key_lock = threading.Lock()
keys_state = {}
_last_action = {}
_bg_lock = threading.Lock()
MOVE_KEYS = ('w', 'a', 's', 'd')


def update_keys_command():
    """Turn the held-key set into current_lin / current_ang (called at 20 Hz)."""
    global current_lin, current_ang
    now = time.time()
    with key_lock:
        for k, rel in list(keys_state.items()):
            if rel is not None and now - rel > KEY_RELEASE_GRACE:
                del keys_state[k]
        lin = 0.0
        ang = 0.0
        if not recording:
            if 'w' in keys_state:
                lin += KEY_LIN
            if 's' in keys_state:
                lin -= KEY_LIN
            if 'a' in keys_state:
                ang -= KEY_ANG
            if 'd' in keys_state:
                ang += KEY_ANG
    current_lin = lin
    current_ang = ang


def run_in_background(fn):
    """Run a slow action (R / T) off the GUI/keyboard thread; only one at a time."""
    def runner():
        if not _bg_lock.acquire(blocking=False):
            print("Busy: wait for the current R/T action to finish")
            return
        try:
            fn()
        except Exception as e:
            print(f"{fn.__name__} error: {e}")
        finally:
            _bg_lock.release()
    threading.Thread(target=runner, daemon=True).start()


def reset_task():
    # Block up to 10 s waiting for a LOCATION response
    if not request_reset(timeout=10, block=True):
        print("Timeout waiting for location response")


def emergency_stop():
    global current_lin, current_ang
    seek_stop.set()
    with key_lock:
        keys_state.clear()
    current_lin = 0.0
    current_ang = 0.0
    cancel_goal("pause", quiet=True)
    send_command(0.0, 0.0)
    print("Pause command: motors stopped")


def quit_app():
    global running
    emergency_stop()
    if CLEAR_LOCATIONS_ON_QUIT:
        try:
            open("robot_location.json", "w").close()
        except Exception as e:
            print(f"Could not clear robot_location.json: {e}")
    running = False


def toggle_logging():
    global log_enabled
    if fusion_log.active:
        log_enabled = False
        path = fusion_log.path
        rows = fusion_log.rows
        fusion_log.stop()
        print(f"Logging stopped: {rows} rows in {path}")
    else:
        log_enabled = True
        print("Logging will start with the next telemetry packet (new file)")


def _debounced(k, interval=1.0):
    now = time.time()
    if now - _last_action.get(k, 0.0) < interval:
        return False
    _last_action[k] = now
    return True


def handle_key_press(k):
    if k == 'n':
        if _debounced('n', 1.0):
            toggle_seek()
        return
    if k in ('g', 't', 'u', 'c') and seek_active:
        print("Seek is running: press P (or N) to stop it first")
        return
    if k in MOVE_KEYS:
        seek_stop.set()
        if recording:
            return
        cancel_goal("manual key")
        with key_lock:
            keys_state[k] = None
    elif k == 'r':
        if _debounced('r'):
            run_in_background(reset_task)
    elif k == 't':
        if _debounced('t'):
            run_in_background(tdoa_task)
    elif k == 'g':
        if _debounced('g', 0.5):
            if recording:
                print("Busy recording a DOA")
            else:
                start_goto()
    elif k == 'u':
        if _debounced('u', 0.5):
            undo_measurement()
    elif k == 'c':
        if _debounced('c', 0.5):
            clear_measurements()
    elif k == 'l':
        if _debounced('l', 0.5):
            toggle_logging()
    elif k == 'o':
        if _debounced('o', 1.0):
            emergency_stop()
            print("Zeroing odometry on the Pico (new frame: path, map and DOA recordings will be cleared)")
            send_raw("RESET_ODO")
    elif k == 'p':
        if _debounced('p', 0.3):
            emergency_stop()
    elif k == 'm':
        if _debounced('m', 3.0):
            emergency_stop()
            print("Running motor self-test on the Pico (wheels OFF the ground!) - results print below")
            send_raw("MOTORTEST")
    elif k == 'q':
        quit_app()


def handle_key_release(k):
    if k in MOVE_KEYS:
        with key_lock:
            if k in keys_state:
                keys_state[k] = time.time()


def keyboard_control():
    """Optional global (system-wide) key capture via pynput. Off by default: the
    plot window handles keys itself, and a global listener would also fire while
    you type in other windows (e.g. 'done' in the terminal drives the robot)."""
    if not USE_PYNPUT:
        print("Keyboard: click the control or plot window, then WASD to move (legend in the control window)")
        return
    try:
        from pynput import keyboard

        def _char(key):
            c = getattr(key, 'char', None)
            return c.lower() if c else None

        def on_press(key):
            k = _char(key)
            if k:
                handle_key_press(k)

        def on_release(key):
            k = _char(key)
            if k:
                handle_key_release(k)

        keyboard.Listener(on_press=on_press, on_release=on_release).start()
        print("Global keyboard control enabled (pynput)")
    except ImportError:
        print("pynput not installed (pip install pynput); using plot-window keys only")


def resend_goal():
    """Repeat GOTO until the Pico acknowledges it (UDP may lose it); after that nothing needs to be sent."""
    global goal_sent
    with goal_lock:
        due = not goal_acked and time.time() - goal_sent >= 0.25
        msg = goal_msg
        if due:
            goal_sent = time.time()
    if due:
        send_raw(msg)


def command_tick():
    update_keys_command()
    with goal_lock:
        active = drive_goal_active
        t0, acked, label = goal_set_time, goal_acked, goal_label
    if active and t0 is not None and time.time() - t0 > GOTO_TIMEOUT_S:
        cancel_goal(f"time limit {GOTO_TIMEOUT_S:.0f} s")
        active = False
    with state.lock:
        live = time.time() - state.last_data_time < 1.0
    if active and not acked and live and label != "seek" and t0 is not None and time.time() - t0 > GOTO_ACK_TIMEOUT_S:
        cancel_goal("no GOTO answer", quiet=True)    # (seek has its own check)
        notify(f"The Pico did not answer GOTO in {GOTO_ACK_TIMEOUT_S:.0f} s - upload the new pico-final-working.py "
               "(on-the-spot turns and WASD still work with the old one)")
        active = False
    ang = turn_command()
    if ang is not None and not recording:
        send_command(0.0, ang)               # on-the-spot turn steered from the laptop
    elif active and drive_goal_active:
        resend_goal()                        # the Pico drives by itself; sending motion zeros would cancel it
    else:
        send_command(current_lin, current_ang)


def command_loop():
    """Send commands at regular intervals"""
    while running:
        command_tick()
        time.sleep(0.05)  # 20Hz command rate


# =============================
# PLOT WINDOW (separate process: plot_window.py)
# =============================
# Drawing the 4 plots takes 100-400 ms per frame. In its own process it can never delay the WASD controls.
PLOT_HZ = 10


def make_snapshot():
    """Everything the plot window draws, as plain picklable data."""
    with state.lock:
        S = {k: getattr(state, k) for k in (
            "x", "y", "theta", "bx", "by", "btheta", "speed", "yaw", "roll", "pitch", "left_enc", "right_enc",
            "cum_l", "cum_r", "ax", "ay", "az", "connected", "last_data_time", "sensor_packets", "seq_gaps",
            "bad_lines", "frame_id", "imu_age_ms", "avoid_status", "last_event")}
        path = (np.array(state.path_x, np.float32), np.array(state.path_y, np.float32),
                np.array(state.base_x, np.float32), np.array(state.base_y, np.float32))
        us = (list(state.us_dist), list(state.us_pose), list(state.us_time))
        est = state.estimate
    with goal_lock:
        goal = (goal_x, goal_y, drive_goal_active, goal_label, turn_target)
    meas = [{"x": m["x"], "y": m["y"], "bearing": m["bearing"]} for m in triangulator.measurements()]
    est_d = None if est is None else {"x": est.x, "y": est.y, "n": est.n, "sigma_m": est.sigma_m,
                                      "converged": est.converged}
    prob = obstacle_map.probability()
    log = f"LOG {fusion_log.rows} rows -> {fusion_log.path}" if fusion_log.active else "LOG off (L to start)"
    return {"type": "snap", "now": time.time(), "S": S, "path": path, "us": us, "goal": goal, "meas": meas,
            "est": est_d, "map": np.clip(prob * 255.0 + 0.5, 0, 255).astype(np.uint8),
            "map_accepted": obstacle_map.accepted, "cmd": (current_lin, current_ang), "log": log}


class PlotProcess:
    """Starts plot_window.py and streams snapshots to it. Keys typed in the plot window come back on its stdout."""

    def __init__(self, left_px):
        self.left_px = left_px
        self.proc = None

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        if self.alive():
            return
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_window.py")
        try:
            self.proc = subprocess.Popen([sys.executable, script], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        except Exception as e:
            notify(f"Could not start the plot window: {e}")
            self.proc = None
            return
        self._write({"type": "config", "mounts": US_MOUNTS, "extent": tuple(obstacle_map.extent()),
                     "map_n": obstacle_map.n, "tri_min": TRI_MIN_MEASUREMENTS, "left": self.left_px})
        proc = self.proc
        threading.Thread(target=self._writer, args=(proc,), daemon=True).start()
        threading.Thread(target=self._keys, args=(proc,), daemon=True).start()

    def _write(self, msg):
        data = pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL)
        self.proc.stdin.write(struct.pack("<I", len(data)) + data)
        self.proc.stdin.flush()

    def _writer(self, proc):
        """Own thread: snapshot + send at PLOT_HZ. The plot process always reads and keeps only the newest,
        so this never backs up, and the control window's thread does no plot work at all."""
        while running and proc.poll() is None:
            t0 = time.time()
            try:
                self._write(make_snapshot())
            except (OSError, ValueError):
                break
            except Exception as e:
                print(f"Plot snapshot error: {type(e).__name__}: {e}")
            time.sleep(max(0.0, 1.0 / PLOT_HZ - (time.time() - t0)))

    def _keys(self, proc):
        for line in proc.stdout:
            parts = line.decode(errors="ignore").split()
            if len(parts) == 2 and len(parts[1]) == 1:
                (handle_key_press if parts[0] == "P" else handle_key_release)(parts[1])

    def stop(self):
        if self.proc is not None:
            try:
                self.proc.stdin.close()            # plot window sees EOF and closes itself
                self.proc.wait(timeout=2)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass


# =============================
# CONTROL WINDOW
# =============================
KEY_HELP = [
    ("W / S", "drive forward / backward (hold)"),
    ("A / D", "turn left / right (hold)"),
    ("W+A, W+D", "arc left / right"),
    ("P", "STOP everything (also cancels a goal)"),
    ("R", "stop + get location"),
    ("N", "FIND the sound source on its own (N/P stops)"),
    ("T", "record a DOA (answer in the terminal)"),
    ("G", "drive to the estimated sound source"),
    ("U / C", "undo last DOA / clear all DOAs"),
    ("L", "logging on / off"),
    ("O", "zero odometry (new frame, clears map)"),
    ("M", "motor self-test (wheels OFF the ground!)"),
    ("Q", "quit"),
    ("Esc", "leave a text box (so keys drive again)"),
    ("Enter", "in a text box: start that move"),
]

BG = "#1e1f22"
PANEL = "#2b2d31"
FG = "#e6e6e6"
DIM = "#9aa0a6"
ACCENT = "#4c8dff"
KEY_ON = "#3ba55d"
STOP_RED = "#d9443b"


class ControlWindow:
    def __init__(self, root, show_plots):
        self.root = root
        root.title("Robot control")
        root.configure(bg=BG)
        root.geometry("+20+30")
        root.resizable(False, False)
        font = ("Segoe UI", 10)
        mono = ("Consolas", 10)
        self.font, self.mono = font, mono

        left = tk.Frame(root, bg=BG)
        left.pack(side="left", fill="y", anchor="n")
        right = tk.Frame(root, bg=BG)
        right.pack(side="left", fill="y", anchor="n", pady=(8, 0))

        def section(title, parent=None):
            f = tk.LabelFrame(parent or left, text=title, bg=PANEL, fg=DIM, font=("Segoe UI", 9, "bold"),
                              bd=1, relief="groove", padx=8, pady=6)
            f.pack(fill="x", padx=(10, 4), pady=5)
            return f

        # ---- live status ----
        top = tk.Frame(left, bg=BG)
        top.pack(fill="x", padx=10, pady=(10, 2))
        self.conn = tk.Label(top, text="", font=("Segoe UI", 11, "bold"), bg=BG, fg=FG, anchor="w")
        self.conn.pack(side="left")
        tk.Button(top, text="Show plots", command=show_plots, bg=PANEL, fg=FG, activebackground=ACCENT,
                  relief="flat", font=font, padx=8).pack(side="right")
        self.status = tk.Label(left, text="", font=mono, bg=BG, fg=FG, justify="left", anchor="w")
        self.status.pack(fill="x", padx=10)

        # ---- held keys ----
        kf = section("Drive keys (click this window first)")
        grid = tk.Frame(kf, bg=PANEL)
        grid.pack(side="left")
        self.key_lbl = {}
        for k, r, c in (("w", 0, 1), ("a", 1, 0), ("s", 1, 1), ("d", 1, 2)):
            lb = tk.Label(grid, text=k.upper(), width=3, font=("Consolas", 14, "bold"), bg=BG, fg=FG,
                          relief="ridge", bd=2)
            lb.grid(row=r, column=c, padx=2, pady=2)
            self.key_lbl[k] = lb
        tk.Button(kf, text="STOP  (P)", command=emergency_stop, bg=STOP_RED, fg="white",
                  activebackground="#a8322b", font=("Segoe UI", 12, "bold"), relief="flat",
                  width=10, height=2).pack(side="right", padx=4)

        # ---- go to a position ----
        gf = section("Go to position  (odometry frame, metres)")
        tk.Label(gf, text="X", bg=PANEL, fg=FG, font=font).grid(row=0, column=0)
        self.ex = self._entry(gf, 0, 1)
        tk.Label(gf, text="Y", bg=PANEL, fg=FG, font=font).grid(row=0, column=2, padx=(8, 0))
        self.ey = self._entry(gf, 0, 3)
        self._button(gf, "Go", self.go_abs).grid(row=0, column=4, padx=(10, 0))
        tk.Label(gf, text="x = forward / y = left of where odometry was last zeroed (O)", bg=PANEL, fg=DIM,
                 font=("Segoe UI", 8)).grid(row=1, column=0, columnspan=5, sticky="w")
        for e in (self.ex, self.ey):
            e.bind("<Return>", lambda _e: self.go_abs())

        # ---- relative move ----
        rf = section("Relative move  (from where the robot is now)")
        tk.Label(rf, text="Turn", bg=PANEL, fg=FG, font=font).grid(row=0, column=0)
        self.ea = self._entry(rf, 0, 1)
        tk.Label(rf, text="° left, then drive", bg=PANEL, fg=FG, font=font).grid(row=0, column=2)
        self.ed = self._entry(rf, 0, 3)
        tk.Label(rf, text="m", bg=PANEL, fg=FG, font=font).grid(row=0, column=4)
        self._button(rf, "Go", self.go_rel).grid(row=0, column=5, padx=(10, 0))
        tk.Label(rf, text="negative angle = right;  distance 0 = only turn;  e.g. 45 and 2", bg=PANEL, fg=DIM,
                 font=("Segoe UI", 8)).grid(row=1, column=0, columnspan=6, sticky="w")
        self.ea.insert(0, "0")
        self.ed.insert(0, "1")
        for e in (self.ea, self.ed):
            e.bind("<Return>", lambda _e: self.go_rel())

        pf = tk.Frame(rf, bg=PANEL)
        pf.grid(row=2, column=0, columnspan=6, sticky="w", pady=(6, 0))
        presets = [("Fwd 0.5 m", 0, 0.5), ("Fwd 1 m", 0, 1.0), ("Fwd 2 m", 0, 2.0),
                   ("Left 45°", 45, 0), ("Left 90°", 90, 0), ("Right 45°", -45, 0), ("Right 90°", -90, 0),
                   ("Turn 180°", 180, 0)]
        for i, (txt, a, d) in enumerate(presets):
            self._button(pf, txt, lambda a=a, d=d: move_relative(a, d), small=True).grid(
                row=i // 4, column=i % 4, padx=2, pady=2, sticky="ew")

        # ---- other actions ----
        af = section("Actions")
        for i, (txt, k) in enumerate((("Find source (N)", 'n'), ("Go to source (G)", 'g'), ("Record DOA (T)", 't'),
                                      ("Location (R)", 'r'), ("Zero odometry (O)", 'o'))):
            self._button(af, txt, lambda k=k: handle_key_press(k), small=True).grid(
                row=i // 3, column=i % 3, padx=2, pady=2, sticky="ew")

        # ---- message ----
        self.msg = tk.Label(left, text="", font=font, bg=BG, fg="#f0c674", wraplength=430, justify="left",
                            anchor="w")
        self.msg.pack(fill="x", padx=10, pady=(2, 4))

        # ---- key legend ----
        lf = section("Keys", right)
        for i, (k, what) in enumerate(KEY_HELP):
            tk.Label(lf, text=k, font=("Consolas", 10, "bold"), bg=PANEL, fg=ACCENT, anchor="w",
                     width=9).grid(row=i, column=0, sticky="w")
            tk.Label(lf, text=what, font=font, bg=PANEL, fg=FG, anchor="w").grid(row=i, column=1, sticky="w")
        tk.Label(lf, text="Keys work in this window and in the plot window.\n"
                          "Click a window first so it has the keyboard.", font=("Segoe UI", 8), justify="left",
                 bg=PANEL, fg=DIM).grid(row=len(KEY_HELP), column=0, columnspan=2, sticky="w", pady=(4, 0))

    def _entry(self, parent, r, c):
        e = tk.Entry(parent, width=7, font=self.mono, bg=BG, fg=FG, insertbackground=FG, relief="flat",
                     justify="right")
        e.grid(row=r, column=c, padx=4, ipady=3)
        e.bind("<Escape>", lambda _e: self.root.focus_set())
        return e

    def _button(self, parent, text, cmd, small=False):
        return tk.Button(parent, text=text, command=cmd, bg=ACCENT if not small else "#3a3d44", fg="white",
                         activebackground=ACCENT, relief="flat", font=("Segoe UI", 9 if small else 10, "bold"),
                         padx=6 if small else 14, pady=2)

    @staticmethod
    def _num(entry, name):
        try:
            v = float(entry.get().strip().replace(",", "."))
            if math.isfinite(v):
                return v
        except ValueError:
            pass
        notify(f"{name}: '{entry.get()}' is not a number")
        return None

    def go_abs(self):
        x, y = self._num(self.ex, "X"), self._num(self.ey, "Y")
        if x is not None and y is not None:
            goto_absolute(x, y)
            self.root.focus_set()           # back to driving keys

    def go_rel(self):
        a, d = self._num(self.ea, "Angle"), self._num(self.ed, "Distance")
        if a is not None and d is not None:
            move_relative(a, d)
            self.root.focus_set()

    def refresh(self):
        now = time.time()
        with state.lock:
            conn, age = state.connected, now - state.last_data_time if state.last_data_time else -1
            x, y, th, v = state.x, state.y, state.theta, state.speed
            us = [(d if (d > 0 and now - t < 2.0) else None) for d, t in zip(state.us_dist, state.us_time)]
            avoid, last, msg = state.avoid_status, state.last_event, state.ui_message
        with goal_lock:
            g_active, gx, gy, g_label, t_tgt = drive_goal_active, goal_x, goal_y, goal_label, turn_target
        with key_lock:
            held = set(keys_state)

        live = conn and 0 <= age < 1.0
        self.conn.config(text="● CONNECTED" if live else "● NO DATA", fg=KEY_ON if live else STOP_RED)
        if t_tgt is not None:
            goal = f"turning to {t_tgt:.0f}°"
        elif g_active:
            goal = f"{g_label} -> ({gx:.2f}, {gy:.2f})" + (f"\n      {avoid}" if avoid else "")
        else:
            goal = "none" + (f"   (last: {last})" if last else "")
        us_s = "  ".join(f"{n}={'--' if d is None else '%.0f' % d}" for n, d in zip("LFR", us))
        self.status.config(text=f"pose  x={x:+.2f}  y={y:+.2f}  hdg={th:+.0f}°  v={v:.2f} m/s\n"
                                f"cmd   lin={current_lin:+.2f}  ang={current_ang:+.2f}\n"
                                f"US cm {us_s}\n"
                                f"goal  {goal}")
        for k, lb in self.key_lbl.items():
            lb.config(bg=KEY_ON if k in held else BG)
        self.msg.config(text=msg)


def _key_of(event):
    k = (event.keysym or "").lower()
    return k if len(k) == 1 else None


def run_gui():
    """Control window (this process, Tk) + plot window (plot_window.py, own process). Blocks until quit."""
    global running
    root = tk.Tk()
    plots = None

    def show_plots():
        if plots.alive():
            notify("The plot window is already open (check the taskbar)")
        else:
            plots.start()

    panel = ControlWindow(root, show_plots)
    root.update_idletasks()
    plots = PlotProcess(left_px=root.winfo_x() + root.winfo_width() + 20)
    plots.start()

    root.protocol("WM_DELETE_WINDOW", quit_app)

    # keys anywhere in the control window, except while typing in a text box
    def on_press(event):
        if isinstance(event.widget, tk.Entry):
            return
        k = _key_of(event)
        if k:
            handle_key_press(k)

    def on_release(event):
        if isinstance(event.widget, tk.Entry):
            return
        k = _key_of(event)
        if k:
            handle_key_release(k)

    root.bind_all("<KeyPress>", on_press)
    root.bind_all("<KeyRelease>", on_release)

    # a click anywhere except a text box (buttons, background, labels) hands the keyboard back to driving
    def on_click(event):
        if not isinstance(event.widget, tk.Entry):
            root.focus_set()

    root.bind_all("<Button-1>", on_click, add="+")
    root.after(300, root.focus_force)            # take the keyboard back from the plot window that just opened

    def tick():
        if not running:
            root.destroy()                       # Q pressed (or shutdown): leave mainloop
            return
        panel.refresh()
        root.after(100, tick)

    root.after(100, tick)
    try:
        root.mainloop()
    finally:
        running = False
        plots.stop()


# =============================
# MAIN
# =============================
def main():
    global running, current_lin, current_ang
    print("=" * 50)
    print("Robot Path Visualizer")
    print("=" * 50)
    print(f"UDP commands → {PICO_IP}:{UDP_CMD_PORT}")
    print(f"TCP sensors  ← {PICO_IP}:{TCP_SENSOR_PORT}")
    print("Two windows open: 'Robot control' (keys, manual goals, key legend) and 'Robot plots'.")
    print("Keys work in either window. T asks for the DOA here in the terminal.")
    print("=" * 50)

    # Initialize UDP socket
    connect_udp()

    # Start TCP receive thread
    recv_thread = threading.Thread(target=receive_loop, daemon=True)
    recv_thread.start()

    # Start command thread (sends via UDP)
    cmd_thread = threading.Thread(target=command_loop, daemon=True)
    cmd_thread.start()

    # Setup keyboard control
    keyboard_control()

    # Run visualization (blocks until user quits)
    try:
        run_gui()
    except KeyboardInterrupt:
        print("Main interrupt received, shutting down")
        running = False
    finally:
        running = False
        time.sleep(0.15)   # let the command thread exit, then tell the Pico to stop
        cancel_goal("shutdown", quiet=True)
        current_lin = 0.0
        current_ang = 0.0
        for _ in range(3):
            send_command(0.0, 0.0)
            time.sleep(0.02)
        path = fusion_log.stop()
        if path:
            print(f"Fusion log saved: {path}")
        try:
            if tcp_sock:
                tcp_sock.close()
        except Exception:
            pass
        try:
            if udp_sock:
                udp_sock.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
