# pico_robot.py
# Motors + IMU + encoders + FUSED odometry + ultrasonics, served to LaptopUI-control-withPlots.py
#
#   UDP 1234  <- commands from laptop   ("lin,ang,gx,gy" | "TARGET:x,y" | "RESET" | "PING" | ...)
#   TCP 8080  -> telemetry to laptop.  Every data line ends with "*HH" where HH = hex of
#                (sum of the bytes before the '*') & 0xFF, so the laptop can reject corrupted lines:
#
#     T,seq,t_us,frame,encL,encR,cumL,cumR,roll,pitch,yaw,ax,ay,az,gx,gy,gz,fx,fy,fth,ox,oy,oth,v,imu_age_ms
#     U,t_us,frame,sensor,dist_cm,x,y,heading_deg     (one line per ultrasonic reading, with the pose at that moment)
#     LOCATION:x,y,heading_deg,frame,t_us
#     EVT:ARRIVED | EVT:ABORT,reason
#     EVT:AVOID,side,clear_cm | EVT:AVOID_DONE            (onboard obstacle avoidance started / finished;
#                                                          side L = going round with the obstacle on the right)
#     MT:free text                                    (diagnostics, no checksum)
#
#   t_us  = Pico clock in microseconds since boot (monotonic, never wraps): THE time base for fusion/logging.
#   frame = id of the odometry frame. It changes on a Pico reboot or RESET_ODO; x/y from an older frame are
#           meaningless in the new one (the laptop clears its maps/measurements when it sees a change).
#   fx,fy,fth = FUSED pose (m, m, deg);  ox,oy,oth = baseline pose (encoders + raw IMU yaw, the old algorithm)
#
# Text commands (DRIVE / STOP / TARGET / RESET_ODO / RESET_GPIO / TELEM) also work over UDP and TCP.
#
# ONBOARD GOAL (keeps driving if the Wi-Fi link drops):
#     GOTO id frame x y tol_m timeout_s     sent once (repeated until acknowledged); the same id is never restarted
#     N,frame,id,state,reason*HH            every 200 ms: state = run | arrived | abort
# The goal ends on arrival, on an abort, after timeout_s, or when any drive / STOP command arrives.

import sys
import time
import os
import network
import socket
from machine import Pin, PWM, I2C, WDT
from micropython import const
from ustruct import unpack_from, pack_into
from math import asin, atan2, degrees, radians, cos, sin, pi
from utime import ticks_ms, ticks_us, ticks_add, sleep_ms, ticks_diff

# =============================
# CONFIG  (edit these)
# =============================
WIFI_NETWORKS = [
    ("demowifi_yash", "12345678"),
    # ("MyPhoneHotspot", "password"),     # extra networks are tried in turn
]
HOSTNAME = "pico-robot"

# Optional fixed IP so PICO_IP on the laptop never changes. None = use DHCP.
# Windows Mobile Hotspot example (gateway is the laptop at .137.1):
# STATIC_IFCONFIG = ("192.168.137.158", "255.255.255.0", "192.168.137.1", "192.168.137.1")
STATIC_IFCONFIG = None

CONNECT_TIMEOUT_MS = 20000     # give one join attempt this long (incl. DHCP)
UDP_PORT = 1234
TCP_PORT = 8080

CMD_TIMEOUT_MS = 1000          # motors stop if no command arrives for this long (manual driving / TARGET stream only)
GOTO_MAX_S = 60                # a GOTO goal may never run longer than this, link or no link
SENSOR_PAUSE_MS = 5000         # GOTO: stand still this long for a stalled IMU / ultrasonic to recover, then abort
NAV_INTERVAL_MS = 200          # how often the goal status line is sent
TELEM_INTERVAL_MS = 50         # 20 Hz telemetry (fusion itself runs every loop, much faster)
US_READ_INTERVAL_MS = 60       # one ultrasonic ping every 60 ms (round-robin over 3 sensors)
US_TIMEOUT_US = 30000          # give up on an echo after 30 ms (~5 m)

TX_LIMIT = 2048                # bytes queued for the laptop; beyond this NEW telemetry is dropped (never half a line)
TX_LIMIT_IMPORTANT = 4096      # same, for LOCATION / EVT / MT lines

TURN_SIGN = 1                  # flip to -1 if D turns the robot left / A turns it right
ENC_LEFT_SIGN = 1              # flip to -1 if an encoder counts DOWN while its wheel rolls forward
ENC_RIGHT_SIGN = 1             # was -1. Log fusion_20261210_170635: in ALL 142 stretches where the IMU says the
                               # robot drove straight, the right wheel was counted BACKWARDS with -1, so a 1 m drive
                               # showed as 0.11 m and an on-the-spot turn showed as a big forward/backward jump.
# Which physical side each AS5600 is on. Only the stall boost needs this (odometry uses the average of both).
# The same log shows the encoder on the "left" I2C bus (LEFT_ENC_I2C) turning forward in LEFT turns, i.e. it sits
# on the robot's RIGHT side. Check with M (wheels lifted): spinning P19 (an "L" motor) should move the encoder
# reported as "right" if this is True.
ENC_SIDES_SWAPPED = True

# Motors: (name, in1, in2, pwm, side, direction)
#   side      "L" or "R": which side of the robot the wheel is on
#   direction +1 / -1: set so a POSITIVE command rolls that wheel FORWARD
# NOTE: the comment in the old file said the GP19-21 + GP16-18 driver is the RIGHT side and GP10-15 the LEFT,
# but this table (unchanged here) puts one L and one R wheel on each driver. Verify with M (wheels lifted),
# then on the ground: D must rotate the robot clockwise, A counter-clockwise.
MOTOR_CFG = [
    ("P19", 19, 20, 21, "L", -1),   # front pair
    ("P17", 17, 18, 16, "R", -1),   # front pair
    ("P14", 14, 13, 15, "L", -1),   # rear pair
    ("P11", 11, 12, 10, "R", -1),   # rear pair
]

# ---- Motor torque / speed knobs ----
# A PWM duty of X % gives roughly X % of the motor's speed AND torque, so turning the speed down in code also
# weakens the motor. These knobs let the robot ask for a LOW speed while still pushing hard when a wheel
# is stuck (e.g. the inner side during an in-place turn, which has to drag its tyres sideways).
MOTOR_PWM_HZ = 200             # was 1000. L298N / brushed motors give more low-speed torque at 100-300 Hz
                               # (they hum more). Try 100..1000.
SPEED_SCALE = 1.0              # multiplies EVERY drive command: 0.7 = 70 % of the current top speed. Lowers
                               # speed only, torque comes back through KICK / STALL_BOOST below.
KICK_POWER = 1.0               # when a side starts moving or reverses: full power for KICK_MS to break it loose
KICK_MS = 150                  # 0 = off
STALL_BOOST = True             # raise a side's power while its encoder says its wheel isn't turning
STALL_WINDOW_MS = 60           # how often the stall check runs
STALL_MIN_TICKS = 8            # fewer encoder ticks than this in one window while powered = stalled
                               # (4096 ticks/rev: 8 ticks / 60 ms ~ 2 rev/min, i.e. basically stopped)
STALL_BOOST_STEP = 0.15        # added to that side's power every stalled window ...
STALL_BOOST_DECAY = 0.02       # ... and removed every window once the wheel turns again (slow, so it stays unstuck)
STALL_BOOST_MAX = 1.0          # power never goes above this (1.0 = 100 % duty)

# I2C wiring, from your original pi_old file: (bus id, SCL pin, SDA pin)
#   IMU (BNO08x) + LEFT encoder share bus 1 (GP3/GP2); RIGHT encoder is on bus 0 (GP5/GP4).
# At boot the Pico scans both buses and, if a device is on the other bus, uses it and says so.
IMU_I2C = (1, 3, 2)
LEFT_ENC_I2C = (1, 3, 2)
RIGHT_ENC_I2C = (0, 5, 4)      # None = no right encoder
I2C_CANDIDATES = [(0, 5, 4), (1, 3, 2)]

WHEEL_RADIUS_M = 0.035         # measured, exact
ODOM_SCALE = 1.0               # distance multiplier: calibrate after the drift test (true_distance / reported_distance)
RESET_GPIO_DURATION = 4000     # ms GPIO22 stays high after RESET

# ---- sensor rates / fusion ----
# WHY these were raised: the old settings (rotation vector 10 Hz, gyro 20 Hz) made the heading used for every
# position step up to 100 ms old. At 90 deg/s that is a 9 deg heading error baked into x/y during every turn.
IMU_GRV_HZ = 100               # game rotation vector (yaw)
IMU_GYRO_HZ = 100              # gyro, used to carry the heading between rotation-vector samples
IMU_ACCEL_HZ = 50              # telemetry/diagnostics only; NOT integrated (double-integrating MEMS accel drifts badly)
IMU_STALE_MS = 300             # no rotation-vector sample for this long => IMU considered dead (heading frozen)
# IMU auto-recovery: the BNO08x sometimes stops reporting (e.g. it reset itself and forgot its enabled reports).
# If no rotation-vector sample arrives for IMU_REINIT_MS, the Pico soft-resets it and re-enables the reports,
# WITHOUT blocking the loop (encoders + watchdog keep running), retrying every IMU_REINIT_RETRY_MS until it works.
IMU_REINIT_MS = 1000
IMU_REINIT_RETRY_MS = 3000
IMU_REINIT_SETTLE_MS = 900     # time between the soft reset and re-enabling the reports (boot + drain)
HEADING_GAIN = 1.0             # 1.0 = snap to the IMU rotation vector at every new sample, gyro in between
GYRO_MAX_DT_S = 0.1            # don't propagate the heading with the gyro across a gap longer than this
ENC_DEADBAND_TICKS = 2         # encoder jitter (+-1-2 LSB) smaller than this is ignored -> no creep while parked
LOOP_SLEEP_MS = 2              # was 10: the loop must run fast for fusion; real rate is printed in [status]

# ---- auto-drive (TARGET) ----
AUTO_MIN_LIN = 0.25            # below this the motors only hum -> floor for forward command (calibrate!)
AUTO_MIN_ANG = 0.25            # same for turning
AUTO_HEADING_DEADBAND_DEG = 3.0
AUTO_STOP_CM = 20              # ONLY used when OBST_AVOID = False: auto-drive aborts if any ultrasonic < this
TARGET_LOCKOUT_MS = 1500       # after ARRIVED/ABORT ignore the laptop's still-streaming TARGET commands this long

# ---- obstacle avoidance (TARGET / auto-drive only; manual WASD driving is never overridden) ----
# How it works: every ultrasonic echo is stored as obstacle points in the odometry frame (short-term memory, no
# map needed in advance). Several times a second the Pico checks a robot-wide corridor along candidate headings
# and steers along the free heading closest to the goal. It keeps going round the same side of an obstacle
# until the direct way to the goal is clear again.
OBST_AVOID = True              # False = old behaviour (abort at AUTO_STOP_CM)
OBST_THRESHOLD_CM = 35         # >>> MAIN KNOB <<< an obstacle closer than this (front of robot -> obstacle,
                               #     inside the robot-wide corridor ahead) makes the robot steer around it
OBST_STOP_CM = 20              # never drive forward with anything in the corridor closer than this: turn in place
OBST_SLOW_CM = 70              # forward speed ramps down from MAX_LIN to AUTO_MIN_LIN between this and OBST_STOP_CM
OBST_ROBOT_RADIUS_M = 0.15     # centre of the robot -> its FARTHEST corner (MEASURE IT). Used as the corridor half-width:
                               # the half-width alone lets a corner clip a wall end while turning round it
OBST_MARGIN_M = 0.05           # extra side clearance when passing an obstacle
# Sensor mounts in the robot frame: (x forward m, y left m, axis deg CCW), order = sensor index 0 left, 1 front,
# 2 right. Keep identical to US_MOUNTS in the laptop script. !! placeholders: measure your robot !!
OBST_MOUNTS = [(0.085, 0.055, 45.0), (0.11, 0.00, 0.0), (0.085, -0.055, -45.0)]
OBST_BEAM_DEG = 5.0            # an echo is stored as points at -this, 0, +this degrees around the sensor axis.
                               # Larger = more cautious about wide objects, but the 45-deg side sensors then put
                               # phantom points into the path when driving along a wall
OBST_MEMORY_MS = 15000         # forget obstacle points after this long ...
OBST_MEMORY_RANGE_CM = 150     # ... and don't store echoes farther than this
OBST_MEMORY_POINTS = 96        # size of the point memory (3 points per echo)
OBST_FORGET_M = 2.0            # points farther than this from the robot are dropped
OBST_STEP_DEG = 15             # resolution of the candidate headings
OBST_SIDE_RESET_MS = 1500      # direct way to the goal clear for this long = obstacle passed, forget the side
OBST_GOAL_TOL_CM = 25          # if the obstacle in the way is within this of the goal itself, the goal is taken
                               # to be ON the obstacle: the robot stops in front of it (EVT:ABORT,goal_blocked)
OBST_PLAN_MS = 100             # how often the heading is re-planned
OBST_STALE_MS = 800            # an ultrasonic with no new reading for this long -> auto-drive aborts (never blind)
OBST_TRAPPED_DEG = 400         # turned this much in place without finding any free heading -> ABORT,trapped
OBST_NO_PROGRESS_MS = 25000    # distance to goal not improved by OBST_PROGRESS_M within this -> ABORT,no_progress
OBST_PROGRESS_M = 0.10
# Ultrasonic firing order (sensor indices). The front sensor is fired twice as often as the side ones.
US_ORDER = (1, 0, 1, 2)

# ---- watchdog ----
USE_WDT = True                 # hardware watchdog: board resets (motors off) if the loop hangs. NOTE: once
WDT_MS = 5000                  # running it cannot be stopped; Ctrl-C in Thonny => board resets after 5 s.

# =============================
# SAFETY: USB ESCAPE WINDOW
# =============================
time.sleep(2)

kill = Pin(0, Pin.IN, Pin.PULL_UP)
if kill.value() == 0:
    print("Startup halted")
    while True:
        time.sleep(1)

# =============================
# LED & RESET GPIO
# =============================
led = Pin("LED", Pin.OUT)

reset_gpio = Pin(22, Pin.OUT)
reset_gpio.low()
reset_gpio_time = 0

# =============================
# WI-FI MANAGER (non-blocking state machine)
# =============================
WIFI_STATUS = {
    0: "link down / idle",
    1: "joining...",
    2: "joined, waiting for DHCP address",
    3: "connected",
    -1: "join failed",
    -2: "SSID not found (hotspot off, out of range, or 5 GHz only?)",
    -3: "authentication failed (wrong password, or WPA3-only hotspot?)",
}


class WifiManager:
    def __init__(self, networks):
        self.networks = networks
        self.wlan = network.WLAN(network.STA_IF)
        self.idx = 0
        self.state = "IDLE"          # IDLE -> CONNECTING -> UP, or BACKOFF
        self.t_state = ticks_ms()
        self.backoff_ms = 2000
        self.wait_ms = 2000
        self.fail_count = 0
        self.ip = None

    def _radio_on(self):
        self.wlan.active(True)
        try:
            self.wlan.config(pm=0xA11140)    # disable Wi-Fi power save (laggy/dropping links)
        except Exception:
            pass
        if STATIC_IFCONFIG:
            try:
                self.wlan.ifconfig(STATIC_IFCONFIG)
            except Exception as e:
                print("Static IP error:", e)

    def start(self):
        try:
            network.hostname(HOSTNAME)
        except Exception:
            pass
        self._radio_on()

    def _begin(self, now):
        ssid, pw = self.networks[self.idx]
        print("Wi-Fi: joining '{}' ...".format(ssid))
        try:
            self.wlan.disconnect()
        except Exception:
            pass
        self.wlan.connect(ssid, pw)
        self.state = "CONNECTING"
        self.t_state = now

    def _fail(self, now, rotate=True):
        self.fail_count += 1
        self.ip = None
        try:
            self.wlan.disconnect()
        except Exception:
            pass
        if self.fail_count % 3 == 0:
            print("Wi-Fi: power-cycling radio")
            self.wlan.active(False)
            sleep_ms(300)
            self._radio_on()
        if rotate and len(self.networks) > 1:
            self.idx = (self.idx + 1) % len(self.networks)
        self.wait_ms = self.backoff_ms
        print("Wi-Fi: retry in {:.1f}s".format(self.wait_ms / 1000))
        self.backoff_ms = min(int(self.backoff_ms * 1.5), 15000)
        self.state = "BACKOFF"
        self.t_state = now

    def update(self):
        """Call every loop. Returns True while the link is up with an IP."""
        now = ticks_ms()

        if self.state == "UP":
            if self.wlan.isconnected():
                return True
            print("Wi-Fi: link lost ({})".format(WIFI_STATUS.get(self.wlan.status(), "?")))
            self.backoff_ms = 1000
            self._fail(now, rotate=False)
            return False

        if self.state == "IDLE":
            self._begin(now)
            return False

        if self.state == "CONNECTING":
            if self.wlan.isconnected():
                self.ip = self.wlan.ifconfig()[0]
                self.state = "UP"
                self.fail_count = 0
                self.backoff_ms = 2000
                print("Wi-Fi: connected", self.wlan.ifconfig())
                return True
            elapsed = ticks_diff(now, self.t_state)
            st = self.wlan.status()
            if st < 0 and elapsed > 1500:      # ignore stale status right after connect()
                print("Wi-Fi: " + WIFI_STATUS.get(st, str(st)))
                self._fail(now)
            elif elapsed > CONNECT_TIMEOUT_MS:
                print("Wi-Fi: timed out ({})".format(WIFI_STATUS.get(st, str(st))))
                self._fail(now)
            return False

        # BACKOFF
        if ticks_diff(now, self.t_state) >= self.wait_ms:
            self.state = "IDLE"
        return False


# =============================
# MOTOR CLASS
# =============================
class Motor:
    def __init__(self, in1, in2, pwm, min_power=0.0):
        self.in1 = Pin(in1, Pin.OUT)
        self.in2 = Pin(in2, Pin.OUT)
        self.pwm = PWM(Pin(pwm))
        self.pwm.freq(MOTOR_PWM_HZ)
        self.min_power = min_power

    def set(self, v):
        v = max(min(v, 1.0), -1.0)
        if v != 0 and abs(v) < self.min_power:
            v = self.min_power if v > 0 else -self.min_power
        d = int(abs(v) * 65535)

        if v > 0:
            self.in1.high()
            self.in2.low()
            self.pwm.duty_u16(d)
        elif v < 0:
            self.in1.low()
            self.in2.high()
            self.pwm.duty_u16(d)
        else:
            self.stop()

    def stop(self):
        self.pwm.duty_u16(0)
        self.in1.low()
        self.in2.low()


# (name, Motor, side, direction)
motors = [(n, Motor(i1, i2, pw), side, d) for (n, i1, i2, pw, side, d) in MOTOR_CFG]

cur_lin = 0.0
cur_ang = 0.0


class SideDrive:
    """One side of the robot: requested power + start kick + encoder stall boost."""

    def __init__(self, side):
        self.side = side
        self.req = 0.0           # requested power, -1..1 (after SPEED_SCALE)
        self.out = None          # last power written to the motors
        self.kick_until = ticks_ms()
        self.boost = 0.0         # extra power from the stall check, 0..STALL_BOOST_MAX
        self.t_win = ticks_ms()
        self.c_win = 0

    def request(self, v, now):
        v = max(min(v * SPEED_SCALE, 1.0), -1.0)
        if v != 0.0 and (self.req == 0.0 or (v > 0) != (self.req > 0)):
            if KICK_MS > 0:
                self.kick_until = ticks_add(now, KICK_MS)
            self.boost = 0.0                     # a new motion starts from the plain request
        self.req = v
        if v == 0.0:
            self.boost = 0.0

    def power(self, now):
        v = self.req
        if v == 0.0:
            return 0.0
        mag = abs(v)
        if ticks_diff(self.kick_until, now) > 0:
            mag = max(mag, KICK_POWER)
        mag = min(max(mag, abs(v) + self.boost), max(STALL_BOOST_MAX, abs(v)))
        return mag if v > 0 else -mag

    def stall_check(self, ticks, now):
        """ticks = this side's cumulative encoder count (any direction). Runs every STALL_WINDOW_MS."""
        if ticks_diff(now, self.t_win) < STALL_WINDOW_MS:
            return
        moved = abs(ticks - self.c_win)
        self.t_win = now
        self.c_win = ticks
        if self.req == 0.0 or ticks_diff(self.kick_until, now) > 0:
            return
        if moved < STALL_MIN_TICKS:
            self.boost = min(self.boost + STALL_BOOST_STEP, STALL_BOOST_MAX)
        else:
            self.boost = max(self.boost - STALL_BOOST_DECAY, 0.0)


side_l = SideDrive("L")
side_r = SideDrive("R")


def apply_motors():
    now = ticks_ms()
    pl = side_l.power(now)
    pr = side_r.power(now)
    if pl == side_l.out and pr == side_r.out:
        return
    side_l.out = pl
    side_r.out = pr
    for _name, m, side, d in motors:
        m.set(d * (pl if side == "L" else pr))


def drive(lin=0.0, ang=0.0):
    """lin > 0 = forward.  ang > 0 = turn RIGHT (clockwise), matching the laptop's D key."""
    global cur_lin, cur_ang
    cur_lin = lin
    cur_ang = ang
    a = ang * TURN_SIGN
    now = ticks_ms()
    side_l.request(lin + a, now)
    side_r.request(lin - a, now)
    apply_motors()


_stall_fails = 0


def motor_task():
    """Every loop: end kicks, update the stall boost from the encoders, rewrite the PWM if it changed."""
    global _stall_fails
    if STALL_BOOST:
        now = ticks_ms()
        if encs.fail_count != _stall_fails:
            # encoder reads are failing: no new ticks would look like a stall -> never boost on that
            _stall_fails = encs.fail_count
            side_l.boost = side_r.boost = 0.0
            side_l.t_win = side_r.t_win = now
            side_l.c_win = encs.cum_r if ENC_SIDES_SWAPPED else encs.cum_l
            side_r.c_win = encs.cum_l if ENC_SIDES_SWAPPED else encs.cum_r
        else:
            # each motor side must watch the encoder that is physically on ITS side
            enc_on_l = (encs.right, encs.cum_r) if ENC_SIDES_SWAPPED else (encs.left, encs.cum_l)
            enc_on_r = (encs.left, encs.cum_l) if ENC_SIDES_SWAPPED else (encs.right, encs.cum_r)
            if enc_on_l[0] is not None:
                side_l.stall_check(enc_on_l[1], now)
            if enc_on_r[0] is not None:
                side_r.stall_check(enc_on_r[1], now)
    apply_motors()


drive(0.0, 0.0)

# =============================
# ULTRASONIC  (HC-SR04, interrupt-timed, never blocks the main loop)
# =============================
# The old version used time_pulse_us(), which blocks up to 30 ms whenever a sensor hears no echo (very common
# with a 45-degree-tilted sensor). That froze the fusion loop for half of every cycle. Here the echo edges are
# timestamped by a pin interrupt and the main loop just polls the result.
#
# !! HC-SR04 ECHO IS A 5 V SIGNAL. Pico GPIO are 3.3 V and NOT 5 V tolerant: use a divider
# !! (e.g. 1k + 2k) or a level shifter on each echo pin (GP7, GP9, GP27), or use 3.3 V-capable sensors.
class Ultrasonic:
    def __init__(self, trig_pin, echo_pin):
        self.trig = Pin(trig_pin, Pin.OUT)
        self.trig.low()
        self.echo = Pin(echo_pin, Pin.IN)
        self.state = 0          # 0 = waiting for echo start, 1 = echo high, 2 = echo finished
        self.t_rise = 0
        self.t_fall = 0
        self.t_trig = 0

    def _irq(self, pin):        # interrupt context: no allocation, no printing
        if pin.value():
            if self.state == 0:
                self.t_rise = ticks_us()
                self.state = 1
        elif self.state == 1:
            self.t_fall = ticks_us()
            self.state = 2

    def start(self):
        self.state = 0
        try:
            self.echo.irq(trigger=Pin.IRQ_RISING | Pin.IRQ_FALLING, handler=self._irq, hard=True)
        except TypeError:       # MicroPython build without hard-IRQ support: fall back to a scheduled IRQ
            self.echo.irq(trigger=Pin.IRQ_RISING | Pin.IRQ_FALLING, handler=self._irq)
        self.t_trig = ticks_us()
        self.trig.high()
        time.sleep_us(10)
        self.trig.low()

    def stop(self):
        self.echo.irq(handler=None)

    def result_cm(self):
        """Distance in cm, or -1.0 for no echo / out of range."""
        if self.state != 2:
            return -1.0
        dur = ticks_diff(self.t_fall, self.t_rise)
        if dur < 100 or dur > 25000:          # < 1.7 cm or > 4.3 m is not a valid HC-SR04 echo
            return -1.0
        return (dur * 0.0343) / 2.0


us_left = Ultrasonic(6, 7)       # tilted 45 deg left
us_front = Ultrasonic(8, 9)      # straight ahead
us_right = Ultrasonic(26, 27)    # tilted 45 deg right
us_sensors = [us_left, us_front, us_right]     # sensor index 0 / 1 / 2 in the U lines
us_vals = [-1.0, -1.0, -1.0]
us_t_ms = [ticks_ms(), ticks_ms(), ticks_ms()]   # when each sensor last finished a reading (echo or not)
us_slot = 0                                      # position in US_ORDER
us_idx = US_ORDER[0]
us_busy = False
us_disabled = False
last_us_trig = ticks_us()


def ultrasonic_task():
    """Non-blocking: trigger one sensor, come back later (next loops) to collect its echo."""
    global us_idx, us_slot, us_busy, last_us_trig, us_disabled
    if us_disabled:
        return
    now = ticks_us()
    s = us_sensors[us_idx]
    if us_busy:
        if s.state == 2 or ticks_diff(now, s.t_trig) > US_TIMEOUT_US:
            s.stop()
            d = s.result_cm()
            us_vals[us_idx] = d
            us_t_ms[us_idx] = ticks_ms()
            obst_mem.add_reading(us_idx, d, fusion.x, fusion.y, fusion.th, us_t_ms[us_idx])
            # pose at the moment of the reading travels with it, so the laptop never pairs it with a stale pose
            tcp_queue(frame("U,{},{},{},{:.1f},{:.4f},{:.4f},{:.2f}".format(
                clock_us(), frame_id, us_idx, d, fusion.x, fusion.y, fusion.th)))
            us_busy = False
            us_slot = (us_slot + 1) % len(US_ORDER)
            us_idx = US_ORDER[us_slot]
        return
    if ticks_diff(now, last_us_trig) >= US_READ_INTERVAL_MS * 1000:
        last_us_trig = now
        try:
            s.start()
            us_busy = True
        except Exception as e:
            us_disabled = True
            print("Ultrasonic disabled (interrupt setup failed):", e)


# =============================
# AS5600 ENCODER
# =============================
AS5600_id = const(0x36)
ANGLE = const(0x0E)


class AS5600:
    def __init__(self, i2c, device=AS5600_id):
        self.i2c = i2c
        self.device = device

    def angle(self):
        try:
            data = self.i2c.readfrom_mem(self.device, ANGLE, 2)
            return ((data[0] << 8) | data[1]) & 0xFFF
        except OSError:
            return None


# =============================
# BNO08X IMU
# =============================
DATA_BUFFER_SIZE = 512
BNO_CHANNEL_CONTROL = 0x02
BNO_CHANNEL_INPUT_SENSOR_REPORTS = 0x03
BNO_CHANNEL_EXE = 0x01

SET_FEATURE_COMMAND = 0xFD
GET_FEATURE_RESPONSE = 0xFC
BASE_TIMESTAMP = 0xFB
REBASE_TIMESTAMP = 0xFA

BNO_REPORT_ACCELEROMETER = 0x01
BNO_REPORT_GYROSCOPE = 0x02
BNO_REPORT_MAGNETOMETER = 0x03
BNO_REPORT_GAME_ROTATION_VECTOR = 0x08

Q_POINT_14_SCALAR = 2 ** (-14)
Q_POINT_9_SCALAR = 2 ** (-9)
Q_POINT_8_SCALAR = 2 ** (-8)
Q_POINT_4_SCALAR = 2 ** (-4)

AVAIL_SENSOR_REPORTS = {
    BNO_REPORT_ACCELEROMETER: (Q_POINT_8_SCALAR, 3, 10),
    BNO_REPORT_GYROSCOPE: (Q_POINT_9_SCALAR, 3, 10),
    BNO_REPORT_MAGNETOMETER: (Q_POINT_4_SCALAR, 3, 10),
    BNO_REPORT_GAME_ROTATION_VECTOR: (Q_POINT_14_SCALAR, 4, 12),
}

AVAIL_REPORT_FREQ = {
    BNO_REPORT_ACCELEROMETER: IMU_ACCEL_HZ,
    BNO_REPORT_GYROSCOPE: IMU_GYRO_HZ,
    BNO_REPORT_MAGNETOMETER: 20,
    BNO_REPORT_GAME_ROTATION_VECTOR: IMU_GRV_HZ,
}


class BNO08X_Simple:
    def __init__(self, i2c, address=0x4A):
        self.i2c = i2c
        self.address = address
        self._buffer = bytearray(DATA_BUFFER_SIZE)
        self._seq_nb = [0, 0, 0, 0, 0, 0]
        self._readings = {}
        self._quaternion_euler_vector = BNO_REPORT_GAME_ROTATION_VECTOR
        self._counts = {}      # report id -> number of samples parsed so far (lets the fusion see "new sample")
        self._stamp = {}       # report id -> ticks_us() when its latest sample was parsed
        self.i2c_errors = 0    # I2C exceptions the driver swallowed (they used to vanish silently)
        self.initialize()

    def initialize(self):
        self.soft_reset()
        sleep_ms(300)
        for _ in range(10):
            try:
                self._read_packet()
            except Exception:
                pass
            sleep_ms(50)

    def soft_reset(self):
        data = bytearray(1)
        data[0] = 1
        self._send_packet(BNO_CHANNEL_EXE, data)
        sleep_ms(300)

    def send_soft_reset(self):
        """Non-blocking soft reset (for the in-loop recovery: the caller waits, not this function)."""
        data = bytearray(1)
        data[0] = 1
        self._send_packet(BNO_CHANNEL_EXE, data)

    def enable_feature(self, feature_id, freq=None, wait=True):
        set_feature_report = bytearray(17)
        set_feature_report[0] = SET_FEATURE_COMMAND
        set_feature_report[1] = feature_id
        rate_hz = freq if freq is not None else AVAIL_REPORT_FREQ.get(feature_id, 20)
        report_interval = int(1_000_000 / rate_hz)
        pack_into("<I", set_feature_report, 5, report_interval)
        self._send_packet(BNO_CHANNEL_CONTROL, set_feature_report)
        if not wait:
            return None

        start_time = ticks_ms()
        while ticks_diff(ticks_ms(), start_time) < 2000:
            self._process_available_packets()
            if feature_id in self._readings:
                return True
            sleep_ms(10)
        return False

    def poll(self):
        """Drain pending sensor packets (call once per loop)."""
        self._process_available_packets()

    def set_quaternion_euler_vector(self, feature_id):
        self._quaternion_euler_vector = feature_id

    @property
    def euler(self):
        self._process_available_packets()
        quat = self._readings.get(self._quaternion_euler_vector, (0, 0, 0, 1))
        return self._quaternion_to_euler(quat)

    @property
    def acc(self):
        self._process_available_packets()
        return self._readings.get(BNO_REPORT_ACCELEROMETER, (0.0, 0.0, 0.0))

    @property
    def gyro(self):
        self._process_available_packets()
        return self._readings.get(BNO_REPORT_GYROSCOPE, (0.0, 0.0, 0.0))

    def _quaternion_to_euler(self, quat):
        if len(quat) < 4:
            return (0.0, 0.0, 0.0)
        i, j, k, real = quat
        sqi = i * i
        sqj = j * j
        sqk = k * k

        roll = degrees(atan2(2.0 * (real * i + j * k), 1.0 - 2.0 * (sqi + sqj)))
        sinp = 2.0 * (real * j - k * i)
        if abs(sinp) >= 1.0:
            pitch = 90.0 if sinp > 0 else -90.0
        else:
            pitch = degrees(asin(sinp))
        yaw = degrees(atan2(2.0 * (real * k + i * j), 1.0 - 2.0 * (sqj + sqk)))
        return (roll, pitch, yaw)

    def _process_available_packets(self):
        for _ in range(8):
            if not self._data_ready:
                break
            try:
                self._read_packet()
            except Exception:
                self.i2c_errors += 1
                break

    @property
    def _data_ready(self):
        try:
            header = self.i2c.readfrom(self.address, 4)
            length = (header[1] << 8 | header[0]) & 0x7FFF
            return length > 4
        except Exception:
            self.i2c_errors += 1
            return False

    def _send_packet(self, channel, data):
        length = len(data) + 4
        packet = bytearray(length)
        packet[0] = length & 0xFF
        packet[1] = (length >> 8) & 0xFF
        packet[2] = channel
        packet[3] = self._seq_nb[channel]
        packet[4:] = data
        self._seq_nb[channel] = (self._seq_nb[channel] + 1) % 256
        try:
            self.i2c.writeto(self.address, packet)
        except Exception:
            self.i2c_errors += 1

    def _parse_input_report(self, payload):
        idx = 0
        payload_len = len(payload)
        while idx < payload_len:
            report_id = payload[idx]

            if report_id in (BASE_TIMESTAMP, REBASE_TIMESTAMP):
                idx += 5 if payload_len >= idx + 5 else payload_len - idx
                continue

            if report_id not in AVAIL_SENSOR_REPORTS:
                break

            scalar, num_fields, report_len = AVAIL_SENSOR_REPORTS[report_id]
            if idx + report_len > payload_len:
                break

            raw_vals = unpack_from("<" + ("h" * num_fields), payload, idx + 4)
            self._readings[report_id] = tuple(v * scalar for v in raw_vals)
            self._counts[report_id] = self._counts.get(report_id, 0) + 1
            self._stamp[report_id] = ticks_us()
            idx += report_len

    def _read_packet(self):
        header = self.i2c.readfrom(self.address, 4)
        length = (header[1] << 8 | header[0]) & 0x7FFF
        if length <= 4:
            return None

        read_len = min(length, DATA_BUFFER_SIZE)
        packet = self.i2c.readfrom(self.address, read_len)
        if len(packet) < 4:
            return None

        channel = packet[2]
        payload = memoryview(packet)[4:]

        if channel == BNO_CHANNEL_INPUT_SENSOR_REPORTS:
            self._parse_input_report(payload)

        return packet


# =============================
# HELPERS
# =============================
def wrap_deg(a):
    """Wrap an angle to [-180, 180). Loop-free, so a NaN/inf can never hang the main loop."""
    return (a + 180.0) % 360.0 - 180.0


def finite(v):
    return v == v and -1e9 < v < 1e9


_clk_last = ticks_us()
_clk_total = 0


def clock_us():
    """Monotonic microseconds since boot, UNWRAPPED (ticks_us alone wraps every 17.9 min).
    Called every loop, so the wrap is always caught."""
    global _clk_last, _clk_total
    n = ticks_us()
    _clk_total += ticks_diff(n, _clk_last)
    _clk_last = n
    return _clk_total


wdt = None


def wdt_feed():
    if wdt is not None:
        wdt.feed()


def new_frame_id():
    try:
        return int.from_bytes(os.urandom(2), "little")
    except Exception:
        return ticks_us() & 0xFFFF


frame_id = new_frame_id()


# =============================
# ENCODERS (distance) + FUSION (pose)
# =============================
M_PER_TICK = (2.0 * pi * WHEEL_RADIUS_M) / 4096.0


def _tick_delta(curr, prev):
    diff = curr - prev
    if diff > 2048:
        diff -= 4096
    elif diff < -2048:
        diff += 4096
    return diff


class EncoderPair:
    """Reads both AS5600 once per loop and turns them into one travelled distance.

    * A wheel only 'moves' when it is more than ENC_DEADBAND_TICKS from its anchor, so sensor jitter can't
      make the pose creep while the robot is parked (the anchor only advances when motion is counted,
      so slow real motion is never lost, just delayed).
    * If a present encoder fails to read, the WHOLE cycle is skipped and nothing is consumed: the next good
      read covers the gap. (The old code then averaged only the surviving wheel, which invents distance
      during an in-place turn.)
    """

    def __init__(self, left, right):
        self.left = left
        self.right = right
        self.raw_l = 0           # latest raw angle 0..4095
        self.raw_r = 0
        self.cum_l = 0           # cumulative counted ticks, in the encoder's OWN direction (no sign flag)
        self.cum_r = 0
        self._anchor_l = None
        self._anchor_r = None
        self.fail_count = 0

    def read(self):
        """Returns ds in metres (+ = forward), or None if this cycle had to be skipped."""
        l = r = None
        if self.left is not None:
            l = self.left.angle()
            if l is None:
                self.fail_count += 1
                return None
        if self.right is not None:
            r = self.right.angle()
            if r is None:
                self.fail_count += 1
                return None

        dl = dr = 0
        if l is not None:
            self.raw_l = l
            if self._anchor_l is None:
                self._anchor_l = l
            else:
                d = _tick_delta(l, self._anchor_l)
                if abs(d) > ENC_DEADBAND_TICKS:
                    dl = d
                    self._anchor_l = l
        if r is not None:
            self.raw_r = r
            if self._anchor_r is None:
                self._anchor_r = r
            else:
                d = _tick_delta(r, self._anchor_r)
                if abs(d) > ENC_DEADBAND_TICKS:
                    dr = d
                    self._anchor_r = r
        self.cum_l += dl
        self.cum_r += dr

        n = (1 if l is not None else 0) + (1 if r is not None else 0)
        if n == 0:
            return 0.0
        total = ENC_LEFT_SIGN * dl + ENC_RIGHT_SIGN * dr
        return (total / n) * M_PER_TICK * ODOM_SCALE


class Fusion:
    """Pose from wheel distance + IMU heading.

    Heading (th, deg, 0 = heading at reset, CCW positive):
        - between IMU rotation-vector samples it is carried forward with the gyro z rate;
        - at every new rotation-vector sample it is pulled to that sample (HEADING_GAIN).
      => heading is never older than one loop, instead of up to 100 ms.
    Position: each wheel-distance step ds is applied along the MIDPOINT heading of that step (an arc),
      not the heading at the end of the step.
    The accelerometer is deliberately not integrated: double integration of a MEMS accelerometer drifts
      by metres within seconds; it is only reported for diagnostics.

    The 'baseline' pose (ox, oy, oth) is the OLD algorithm (raw IMU yaw at the end of the step, same
    encoder distance) kept side by side so the drift test shows exactly what the fusion buys you.
    """

    def __init__(self):
        self.t_us = None
        self.v = 0.0
        self.reset(None)

    def reset(self, yaw0):
        """yaw0 = IMU yaw (deg) that becomes heading 0, or None to latch it at the first valid IMU sample."""
        self.yaw0 = yaw0
        self.x = 0.0
        self.y = 0.0
        self.th = 0.0
        self.ox = 0.0
        self.oy = 0.0
        self.oth = 0.0

    def rebase(self):
        """After an IMU re-init its yaw has a NEW zero: re-latch yaw0 at the next sample so the heading
        continues from the current value instead of jumping. (Heading change while the IMU was dead is lost.)"""
        self.yaw0 = None

    def snapshot(self):
        return (self.x, self.y, self.th, self.ox, self.oy, self.oth)

    def restore(self, s):
        self.x, self.y, self.th, self.ox, self.oy, self.oth = s

    def step(self, t_us, yaw_deg, grv_new, gz_rads, imu_ok, ds):
        if self.t_us is None:
            self.t_us = t_us
            return
        dt = (t_us - self.t_us) / 1000000.0
        self.t_us = t_us
        prev = self.th
        th = prev

        if imu_ok and finite(yaw_deg):
            if self.yaw0 is None:
                # = yaw_deg right after reset() (th = 0); after rebase() the heading continues from th
                self.yaw0 = wrap_deg(yaw_deg - self.th)
            if dt <= GYRO_MAX_DT_S and finite(gz_rads):
                th = wrap_deg(prev + degrees(gz_rads) * dt)
            if grv_new:
                meas = wrap_deg(yaw_deg - self.yaw0)
                th = wrap_deg(th + HEADING_GAIN * wrap_deg(meas - th))
            self.oth = wrap_deg(yaw_deg - self.yaw0)

        if ds != 0.0:
            mid = prev + wrap_deg(th - prev) / 2.0
            self.x += ds * cos(radians(mid))
            self.y += ds * sin(radians(mid))
            self.ox += ds * cos(radians(self.oth))
            self.oy += ds * sin(radians(self.oth))

        if dt >= 0.001:
            self.v += 0.3 * (ds / dt - self.v)
        self.th = th


# =============================
# HARDWARE INIT (failures don't stop networking)
# =============================
wifi = WifiManager(WIFI_NETWORKS)
wifi.start()
wifi.update()          # kick off the join now; it proceeds while sensors initialise

# ---- I2C: scan both buses, then attach each sensor to the bus it is really on ----
boot_report = []     # also sent to the laptop (as "MT:" lines) when it connects


def note(text):
    print(text)
    boot_report.append(text)


_buses = {}


def get_bus(cfg):
    if cfg not in _buses:
        _buses[cfg] = I2C(cfg[0], scl=Pin(cfg[1]), sda=Pin(cfg[2]), freq=400_000)
    return _buses[cfg]


def scan_all():
    found = {}
    for cfg in I2C_CANDIDATES:
        try:
            found[cfg] = get_bus(cfg).scan()
        except Exception as e:
            found[cfg] = []
            note("I2C{} scan failed: {}".format(cfg[0], e))
    for cfg, devs in found.items():
        note("I2C{} (SCL=GP{}, SDA=GP{}): {}".format(
            cfg[0], cfg[1], cfg[2], [hex(d) for d in devs] if devs else "nothing found"))
    return found


def resolve(label, cfg, addrs, found, taken=(), keep=True):
    """Return the bus cfg where the device really is (configured bus preferred)."""
    if cfg is None:
        return None
    if any(a in found.get(cfg, []) for a in addrs):
        return cfg
    for other, devs in found.items():
        if other != cfg and other not in taken and any(a in devs for a in addrs):
            note("{}: not on I2C{} as configured, found on I2C{} -> using that".format(label, cfg[0], other[0]))
            return other
    note("WARNING: {} not found on any I2C bus (check wiring / power)".format(label))
    return cfg if keep else None


found = scan_all()
imu_cfg = resolve("IMU (BNO08x)", IMU_I2C, (0x4A, 0x4B), found)
left_cfg = resolve("Left encoder (AS5600)", LEFT_ENC_I2C, (0x36,), found, keep=False)
right_cfg = resolve("Right encoder (AS5600)", RIGHT_ENC_I2C, (0x36,), found, taken=(left_cfg,), keep=False)
if right_cfg is not None and right_cfg == left_cfg:
    note("Only one AS5600 encoder found: using it as the LEFT encoder (no right encoder)")
    right_cfg = None

imu_addr = 0x4A
if 0x4A not in found.get(imu_cfg, []) and 0x4B in found.get(imu_cfg, []):
    imu_addr = 0x4B

bno = None
try:
    bno = BNO08X_Simple(get_bus(imu_cfg), address=imu_addr)
    ok = [
        bno.enable_feature(BNO_REPORT_GAME_ROTATION_VECTOR),
        bno.enable_feature(BNO_REPORT_ACCELEROMETER),
        bno.enable_feature(BNO_REPORT_GYROSCOPE),
    ]
    if any(ok):
        note("IMU OK (address {})".format(hex(imu_addr)))
    else:
        note("WARNING: IMU gave no data (check wiring, power, address 0x4A/0x4B)")
except Exception as e:
    note("IMU init failed: {}".format(e))
    bno = None

enc_left = AS5600(get_bus(left_cfg)) if left_cfg is not None else None
enc_right = AS5600(get_bus(right_cfg)) if right_cfg is not None else None
note("Encoders: left={} right={}".format("OK" if enc_left and enc_left.angle() is not None else "none",
                                         "OK" if enc_right and enc_right.angle() is not None else "none"))

encs = EncoderPair(enc_left, enc_right)
fusion = Fusion()

# cached sensor values (updated once per loop)
roll = pitch = yaw = 0.0
ax = ay = az = 0.0
gx = gy = gz = 0.0
enc_l_val = 0
enc_r_val = 0
imu_age_ms = 99999
imu_ok = False
_last_grv_count = 0
_last_grv_ms = ticks_ms()      # when the last rotation-vector sample arrived (start the clock at boot)
imu_reinit_count = 0           # successful re-inits
imu_reinit_tries = 0           # attempts (incl. failed)
_reinit_state = 0              # 0 idle, 1 reset sent (settling), 2 reports enabled (waiting for data)
_reinit_t = ticks_ms()


def imu_note(text):
    """Print + forward to the laptop terminal (MT: line). Safe before the network code is defined."""
    print(text)
    try:
        tcp_queue("MT:" + text + "\n", True)
    except NameError:
        boot_report.append(text)


def imu_recover_task(now_ms):
    """Non-blocking BNO08x recovery state machine (called from sensors_task)."""
    global _reinit_state, _reinit_t, imu_reinit_count, imu_reinit_tries
    since_grv = ticks_diff(now_ms, _last_grv_ms)
    if _reinit_state == 0:
        if since_grv > IMU_REINIT_MS and ticks_diff(now_ms, _reinit_t) > IMU_REINIT_RETRY_MS:
            imu_reinit_tries += 1
            imu_note("IMU: no data for {} ms (i2c_err={}) -> soft reset #{}".format(
                since_grv, bno.i2c_errors, imu_reinit_tries))
            bno.send_soft_reset()
            _reinit_state, _reinit_t = 1, now_ms
    elif _reinit_state == 1:
        if ticks_diff(now_ms, _reinit_t) >= IMU_REINIT_SETTLE_MS:   # the normal poll drained it meanwhile
            for fid in (BNO_REPORT_GAME_ROTATION_VECTOR, BNO_REPORT_ACCELEROMETER, BNO_REPORT_GYROSCOPE):
                bno.enable_feature(fid, wait=False)
            _reinit_state = 2
    elif _reinit_state == 2:
        if since_grv < IMU_REINIT_MS:                                # data is flowing again
            imu_reinit_count += 1
            fusion.rebase()
            imu_note("IMU: recovered after re-init #{} (heading continues from {:.1f} deg)".format(
                imu_reinit_count, fusion.th))
            _reinit_state, _reinit_t = 0, now_ms
        elif ticks_diff(now_ms, _reinit_t) > IMU_REINIT_SETTLE_MS + 2000:
            imu_note("IMU: re-init #{} got no data, retrying in {} ms".format(
                imu_reinit_tries, IMU_REINIT_RETRY_MS))
            _reinit_state, _reinit_t = 0, now_ms


def sensors_task():
    """One fusion step: poll IMU, read both encoders ONCE, advance the pose. Called every loop."""
    global roll, pitch, yaw, ax, ay, az, gx, gy, gz
    global enc_l_val, enc_r_val, imu_age_ms, imu_ok, _last_grv_count, _last_grv_ms
    now = clock_us()
    grv_new = False
    if bno is not None:
        try:
            bno.poll()
            rd = bno._readings
            cnt = bno._counts.get(BNO_REPORT_GAME_ROTATION_VECTOR, 0)
            if cnt != _last_grv_count:                 # a new rotation-vector sample arrived
                _last_grv_count = cnt
                _last_grv_ms = ticks_ms()
                grv_new = True
                roll, pitch, yaw = bno._quaternion_to_euler(rd[BNO_REPORT_GAME_ROTATION_VECTOR])
            ax, ay, az = rd.get(BNO_REPORT_ACCELEROMETER, (0.0, 0.0, 0.0))
            gx, gy, gz = rd.get(BNO_REPORT_GYROSCOPE, (0.0, 0.0, 0.0))
            stamp = bno._stamp.get(BNO_REPORT_GAME_ROTATION_VECTOR)
            if stamp is not None:
                imu_age_ms = ticks_diff(ticks_us(), stamp) // 1000
        except Exception:
            bno.i2c_errors += 1
        try:
            imu_recover_task(ticks_ms())
        except Exception as e:
            print("IMU recover error:", e)
    imu_ok = bno is not None and imu_age_ms < IMU_STALE_MS
    ds = encs.read()
    if ds is None:
        ds = 0.0
    enc_l_val = encs.raw_l
    enc_r_val = encs.raw_r
    fusion.step(now, yaw, grv_new, gz, imu_ok, ds)


for _ in range(5):                 # let fresh IMU/encoder samples arrive, then define "heading 0"
    sensors_task()
    sleep_ms(20)
fusion.reset(yaw if imu_ok else None)


def heading_rel():
    return fusion.th


# =============================
# TARGET TRACKING & AUTO DRIVE
# =============================
target_position = None
target_lockout_until = ticks_ms()
MAX_LIN = 0.6
MAX_ANG = 0.8
POS_TOL = 0.05


class ObstacleMemory:
    """Short-term obstacle points (odometry frame) built from the ultrasonic echoes. Fixed-size ring buffer:
    no allocation per reading. A new echo at range r also DELETES older points that lie on that sensor's axis
    closer than r (they are not there any more, or were noise)."""

    def __init__(self, n):
        self.n = n
        self.px = [0.0] * n
        self.py = [0.0] * n
        self.pt = [0] * n
        self.ok = [False] * n
        self.i = 0
        self.spread = (-radians(OBST_BEAM_DEG), 0.0, radians(OBST_BEAM_DEG))
        self.clear_tan = 0.09            # ~5 deg half-width of the "this is now free" sliver

    def clear(self):
        for k in range(self.n):
            self.ok[k] = False

    def count(self):
        return sum(1 for v in self.ok if v)

    def add_reading(self, idx, d_cm, x, y, th_deg, now_ms):
        if d_cm <= 0:                    # no echo: no information (a tilted sensor often misses a real wall)
            return
        mx, my, ma = OBST_MOUNTS[idx]
        th = radians(th_deg)
        c = cos(th)
        s = sin(th)
        sx = x + mx * c - my * s
        sy = y + mx * s + my * c
        axis = th + radians(ma)
        ca = cos(axis)
        sa = sin(axis)
        r = d_cm / 100.0
        reach = r - 0.05
        px, py, ok, tn = self.px, self.py, self.ok, self.clear_tan
        for k in range(self.n):
            if ok[k]:
                dx = px[k] - sx
                dy = py[k] - sy
                along = dx * ca + dy * sa
                if 0.0 < along < reach and abs(dy * ca - dx * sa) < along * tn:
                    ok[k] = False
        if d_cm > OBST_MEMORY_RANGE_CM:
            return
        for off in self.spread:
            a = axis + off
            i = self.i
            px[i] = sx + r * cos(a)
            py[i] = sy + r * sin(a)
            self.pt[i] = now_ms
            ok[i] = True
            self.i = (i + 1) % self.n

    def relative(self, x, y, now_ms, near_m):
        """Live points within near_m as (dx, dy) relative to (x, y); expires old / far points."""
        out = []
        far2 = OBST_FORGET_M * OBST_FORGET_M
        near2 = near_m * near_m
        for k in range(self.n):
            if not self.ok[k]:
                continue
            dx = self.px[k] - x
            dy = self.py[k] - y
            d2 = dx * dx + dy * dy
            if d2 > far2 or ticks_diff(now_ms, self.pt[k]) > OBST_MEMORY_MS:
                self.ok[k] = False
            elif d2 <= near2:
                out.append((dx, dy))
        return out


obst_mem = ObstacleMemory(OBST_MEMORY_POINTS)

_OBST_W = OBST_ROBOT_RADIUS_M + OBST_MARGIN_M
_OBST_FRONT = OBST_MOUNTS[1][0]          # robot centre -> front (front sensor) distance


def corridor_clear_m(pts, heading_deg):
    """Free distance (m, from the robot's FRONT) along heading_deg within a robot-wide corridor. 99 = nothing."""
    h = radians(heading_deg)
    c = cos(h)
    s = sin(h)
    best = 99.0
    w = _OBST_W
    for dx, dy in pts:
        a = dx * c + dy * s
        if 0.0 < a < best + _OBST_FRONT and -w < dy * c - dx * s < w:
            best = a - _OBST_FRONT
    return best if best > 0.0 else 0.0


class Avoider:
    """Per-target avoidance state."""

    def __init__(self):
        self.reset(None)

    def reset(self, target):
        self.target = target
        self.side = 0            # 0 none, +1 going round with the obstacle on the RIGHT (turned left), -1 the opposite
        self.avoiding = False
        self.goal_clear_since = None
        self.desired = None      # planned heading (deg)
        self.clear_now = 99.0    # free distance along the current heading (m)
        self.blocked = False     # no free heading at all
        self.t_plan = ticks_add(ticks_ms(), -OBST_PLAN_MS)
        self.trap_deg = 0.0
        self.trap_th = None
        self.best_dist = None
        self.t_best = ticks_ms()


avoid = Avoider()


def avoid_event(text):
    tcp_queue(frame("EVT:" + text), True)
    print("Avoid:", text)


def avoid_plan(gx, gy, dist, now_ms):
    """Choose the heading to drive along. Sets avoid.desired / clear_now / blocked."""
    # only points that can matter: farther ones can't block a heading or change the speed (keeps the Pico fast)
    near = max(OBST_SLOW_CM, OBST_THRESHOLD_CM) / 100.0 + _OBST_FRONT + _OBST_W
    pts = obst_mem.relative(fusion.x, fusion.y, now_ms, near)
    goal = degrees(atan2(gy - fusion.y, gx - fusion.x))
    need = min(OBST_THRESHOLD_CM / 100.0, dist + OBST_STOP_CM / 100.0)
    avoid.clear_now = corridor_clear_m(pts, fusion.th)

    g_clear = corridor_clear_m(pts, goal)
    if g_clear >= need:
        avoid.desired = goal
        avoid.blocked = False
        if avoid.goal_clear_since is None:
            avoid.goal_clear_since = now_ms
        if avoid.avoiding and ticks_diff(now_ms, avoid.goal_clear_since) > OBST_SIDE_RESET_MS:
            avoid.avoiding = False
            avoid.side = 0
            avoid_event("AVOID_DONE")
        return None
    avoid.goal_clear_since = None

    # the obstacle blocking the way is AT the goal (e.g. the sound source sits on a box): can't get closer
    if g_clear + _OBST_FRONT + OBST_GOAL_TOL_CM / 100.0 >= dist:
        return "ABORT,goal_blocked_{:.0f}cm".format(g_clear * 100)

    # Pick the side ONCE per obstacle (the one needing the smaller turn away from the goal direction), then stick
    # to it like a Bug algorithm: sweep candidate headings from the goal direction round in that sense only (up to
    # a full turn). Switching sides whenever the other looks better makes the robot ping-pong inside a U-shape.
    step = OBST_STEP_DEG
    side = avoid.side
    if side == 0:
        best = {1: None, -1: None}
        k = 1
        while k * step <= 180 and best[1] is None and best[-1] is None:
            for sd in (1, -1):
                if corridor_clear_m(pts, goal + sd * k * step) >= need:
                    best[sd] = k * step
            k += 1
        if best[1] is None and best[-1] is None:
            avoid.blocked = True
            return None
        if best[1] is not None and best[-1] is not None:     # tie: keep turning the way the robot already faces
            side = 1 if wrap_deg(fusion.th - goal) >= 0 else -1
        else:
            side = 1 if best[1] is not None else -1
        turn = best[side]
    else:
        turn = None
        k = 1
        while k * step < 360:
            if corridor_clear_m(pts, goal + side * k * step) >= need:
                turn = k * step
                break
            k += 1
        if turn is None:
            avoid.blocked = True
            return None
    avoid.blocked = False
    if side != avoid.side or not avoid.avoiding:
        avoid.side = side
        avoid.avoiding = True
        avoid_event("AVOID,{},{:.0f}".format("L" if side > 0 else "R", g_clear * 100))
    avoid.desired = wrap_deg(goal + side * turn)
    return None


# ---- onboard goal (GOTO) state ----
nav_id = -1
nav_state = "idle"           # idle | run | arrived | abort
nav_reason = "-"
nav_latched = False          # True = the goal is ours: no command stream needed
nav_tol = 0.05
nav_deadline = ticks_ms()
nav_pause_since = None
nav_sent_ms = ticks_ms()


def nav_send():
    global nav_sent_ms
    nav_sent_ms = ticks_ms()
    tcp_queue(frame("N,{},{},{},{}".format(frame_id, nav_id, nav_state, nav_reason)), True)


def nav_finish(state_, reason="-"):
    global nav_state, nav_reason, nav_latched, nav_pause_since
    if not nav_latched:
        return
    nav_latched = False
    nav_pause_since = None
    nav_state, nav_reason = state_, reason.replace(",", "_")
    nav_send()


def nav_cancel(reason="cancelled"):
    """A manual command / STOP takes over from an onboard goal."""
    global target_position
    if nav_latched:
        target_position = None
        nav_finish("abort", reason)


def nav_start(gid, frame_wanted, tx, ty, tol, timeout_s):
    global nav_id, nav_state, nav_reason, nav_latched, nav_tol, nav_deadline, target_position, nav_pause_since
    if gid == nav_id:                    # a repeat of the goal we already have (or already finished)
        nav_send()
        return
    nav_cancel("replaced")
    nav_id = gid
    drive(0.0, 0.0)
    target_position = None
    if frame_wanted != frame_id:         # coordinates from before a reboot / RESET_ODO mean nothing now
        nav_state, nav_reason = "abort", "old_frame"
        nav_send()
        return
    avoid.reset(None)
    nav_state, nav_reason, nav_latched, nav_pause_since = "run", "-", True, None
    nav_tol = min(max(tol, 0.05), 0.5)
    nav_deadline = ticks_add(ticks_ms(), int(min(max(timeout_s, 1.0), GOTO_MAX_S) * 1000))
    target_position = (tx, ty)
    nav_send()


def sensor_wait(reason):
    """A sensor needed for driving is stale. Streamed TARGET: give up at once (old behaviour). Onboard GOTO:
    stand still and give it SENSOR_PAUSE_MS to come back."""
    global nav_pause_since
    if not nav_latched:
        end_target("ABORT," + reason)
        return
    drive(0.0, 0.0)
    if nav_pause_since is None:
        nav_pause_since = ticks_ms()
    elif ticks_diff(ticks_ms(), nav_pause_since) > SENSOR_PAUSE_MS:
        end_target("ABORT," + reason)


def command_watchdog():
    """Stop if the laptop goes quiet - except while an onboard goal is running."""
    global target_position
    if nav_latched:
        return
    if (cur_lin != 0.0 or cur_ang != 0.0 or target_position is not None) \
            and ticks_diff(ticks_ms(), last_cmd_ms) > CMD_TIMEOUT_MS:
        print("Command timeout: stopping motors")
        target_position = None
        drive(0.0, 0.0)


def end_target(event):
    """Stop auto-drive, tell the laptop why, and ignore its still-streaming TARGET commands for a moment."""
    global target_position, target_lockout_until
    target_position = None
    target_lockout_until = ticks_add(ticks_ms(), TARGET_LOCKOUT_MS)
    drive(0.0, 0.0)
    avoid.reset(None)
    tcp_queue(frame("EVT:" + event), True)
    if event == "ARRIVED":
        nav_finish("arrived")
    else:
        nav_finish("abort", event[6:] or "unknown")
    print("Auto-drive ended:", event)


def turn_cmd(heading_error):
    """Turn command for a heading error (deg, + = target to the left)."""
    if abs(heading_error) <= AUTO_HEADING_DEADBAND_DEG:
        return 0.0
    ang = -heading_error * 0.02      # error > 0 = target is to the left = turn left = negative ang
    ang = max(min(ang, MAX_ANG), -MAX_ANG)
    if abs(ang) < AUTO_MIN_ANG:
        ang = AUTO_MIN_ANG if ang > 0 else -AUTO_MIN_ANG
    return ang


def auto_drive_task():
    global nav_pause_since
    if target_position is None:
        return

    if nav_latched and ticks_diff(ticks_ms(), nav_deadline) > 0:
        end_target("ABORT,timeout")
        return

    if not imu_ok:                       # heading unknown -> never drive blind
        sensor_wait("imu_stale")
        return

    dx = target_position[0] - fusion.x
    dy = target_position[1] - fusion.y
    dist = (dx * dx + dy * dy) ** 0.5

    if dist <= (nav_tol if nav_latched else POS_TOL):
        end_target("ARRIVED")
        return

    if not OBST_AVOID:                   # ---- old behaviour: straight at the goal, abort near an obstacle ----
        if AUTO_STOP_CM:
            for v in us_vals:
                if 0 < v < AUTO_STOP_CM:
                    end_target("ABORT,obstacle_{:.0f}cm".format(v))
                    return
        heading_error = wrap_deg(degrees(atan2(dy, dx)) - fusion.th)
        if abs(heading_error) > 45:
            lin = 0.0
        else:
            lin = max(min(MAX_LIN, dist * 0.8), AUTO_MIN_LIN)
        drive(lin, turn_cmd(heading_error))
        return

    # ---- obstacle avoidance ----
    now = ticks_ms()
    if avoid.target != target_position:
        avoid.reset(target_position)
        avoid.best_dist = dist
    if us_disabled:
        end_target("ABORT,ultrasonic_disabled")
        return
    for i in range(3):
        if ticks_diff(now, us_t_ms[i]) > OBST_STALE_MS:
            sensor_wait("ultrasonic_{}_stale".format(i))
            return
    nav_pause_since = None
    if dist < avoid.best_dist - OBST_PROGRESS_M:
        avoid.best_dist = dist
        avoid.t_best = now
    elif ticks_diff(now, avoid.t_best) > OBST_NO_PROGRESS_MS:
        end_target("ABORT,no_progress")
        return

    if ticks_diff(now, avoid.t_plan) >= OBST_PLAN_MS:
        avoid.t_plan = now
        ev = avoid_plan(target_position[0], target_position[1], dist, now)
        if ev:
            end_target(ev)
            return

    if avoid.blocked:                    # nothing free anywhere: rotate in place to look around
        if avoid.trap_th is not None:
            avoid.trap_deg += abs(wrap_deg(fusion.th - avoid.trap_th))
        avoid.trap_th = fusion.th
        if avoid.trap_deg > OBST_TRAPPED_DEG:
            end_target("ABORT,trapped")
            return
        drive(0.0, -max(AUTO_MIN_ANG, 0.4) * (avoid.side or 1))   # side +1 = turn left = negative ang
        return
    avoid.trap_deg = 0.0
    avoid.trap_th = None

    heading_error = wrap_deg(avoid.desired - fusion.th)
    clear = avoid.clear_now
    f = us_vals[1]                       # the newest front echo always overrides the (100 ms old) plan
    if 0 < f < OBST_STOP_CM:
        clear = 0.0
    stop_m = OBST_STOP_CM / 100.0
    if abs(heading_error) > 45 or clear <= stop_m:
        lin = 0.0
    else:
        k = (clear - stop_m) / max(OBST_SLOW_CM / 100.0 - stop_m, 0.01)
        lin = AUTO_MIN_LIN + (MAX_LIN - AUTO_MIN_LIN) * min(k, 1.0)
        lin = max(min(lin, dist * 0.8), AUTO_MIN_LIN)
    ang = turn_cmd(heading_error)
    if lin == 0.0 and ang == 0.0:        # blocked straight ahead but the plan says "this way": nudge round
        ang = -AUTO_MIN_ANG * (avoid.side or 1)
    drive(lin, ang)


# =============================
# MOTOR / SENSOR SELF-TEST  (MOTORTEST command, M key in the laptop UI)
# =============================
def mt_report(text):
    print(text)
    tcp_queue("MT:" + text + "\n", True)
    tcp_flush()


def spin_and_measure(ms):
    """Wait ms (keeping telemetry + watchdog alive); return encoder ticks (left, right) counted meanwhile,
    AFTER ENC_LEFT_SIGN / ENC_RIGHT_SIGN: positive = counted as forward with the current flags."""
    c0l = encs.cum_l
    c0r = encs.cum_r
    t = ticks_ms()
    while ticks_diff(ticks_ms(), t) < ms:
        wdt_feed()
        sensors_task()
        telemetry_task()
        sleep_ms(10)
    return ENC_LEFT_SIGN * (encs.cum_l - c0l), ENC_RIGHT_SIGN * (encs.cum_r - c0r)


def motor_self_test(power=0.5):
    global target_position
    target_position = None
    drive(0.0, 0.0)
    saved_pose = fusion.snapshot()       # the wheels spin in the air: don't let that move the pose
    mt_report("MOTOR TEST - keep the wheels OFF the ground. Each wheel spins 1 s 'forward'.")
    for name, m, side, d in motors:
        mt_report("spinning {} (configured as {} side)...".format(name, side))
        m.set(d * power)
        dl, dr = spin_and_measure(1000)
        m.stop()
        spin_and_measure(300)
        mt_report("  {} done. encoder ticks: left={:+d} right={:+d}".format(name, dl, dr))
        spin_and_measure(600)
    drive(0.0, 0.0)
    fusion.restore(saved_pose)
    mt_report("TEST DONE. For each wheel: did it roll FORWARD? If not, flip its direction in MOTOR_CFG.")
    mt_report("Is the physical side right? If not, change its side (L/R). The ticks above are AFTER the")
    mt_report("ENC_LEFT_SIGN / ENC_RIGHT_SIGN flags: they must be POSITIVE when that wheel rolls forward;")
    mt_report("if one is negative, flip that flag (currently L={:+d} R={:+d}).".format(ENC_LEFT_SIGN, ENC_RIGHT_SIGN))


# =============================
# SOCKETS
# =============================
EAGAIN = 11

udp_sock = None
tcp_srv = None
tcp_client = None
sockets_ok = False
recv_buffer = ""
tx_buf = b""
udp_rx_count = 0
tcp_tx_count = 0
udp_peer_ip = None
last_cmd_ms = ticks_ms()


def close_client():
    global tcp_client, tx_buf, recv_buffer
    if tcp_client is not None:
        try:
            tcp_client.close()
        except Exception:
            pass
    tcp_client = None
    tx_buf = b""
    recv_buffer = ""


def close_sockets():
    global udp_sock, tcp_srv, sockets_ok
    close_client()
    for s in (udp_sock, tcp_srv):
        if s is not None:
            try:
                s.close()
            except Exception:
                pass
    udp_sock = None
    tcp_srv = None
    sockets_ok = False


def open_sockets():
    global udp_sock, tcp_srv, sockets_ok
    close_sockets()
    try:
        udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        except Exception:
            pass
        udp_sock.bind(("0.0.0.0", UDP_PORT))
        udp_sock.setblocking(False)

        tcp_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            tcp_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        except Exception:
            pass
        tcp_srv.bind(("0.0.0.0", TCP_PORT))
        tcp_srv.listen(2)
        tcp_srv.setblocking(False)

        sockets_ok = True
        print("Listening: UDP {} (commands), TCP {} (telemetry)".format(UDP_PORT, TCP_PORT))
    except Exception as e:
        print("Socket setup failed, will retry:", e)
        close_sockets()


tx_dropped = 0


def frame(payload):
    """Append the '*HH' checksum + newline the laptop verifies."""
    return "{}*{:02X}\n".format(payload, sum(payload.encode()) & 0xFF)


def tcp_queue(text, important=False):
    """Queue a COMPLETE line for the TCP client. If the laptop can't keep up, the NEW line is dropped.
    (The old code wiped the whole buffer, which could cut a half-sent line in two; the fragment then glued
    onto the next line and was parsed as a plausible but wrong telemetry sample.)"""
    global tx_buf, tx_dropped
    if tcp_client is None:
        return
    b = text.encode()
    if len(tx_buf) + len(b) > (TX_LIMIT_IMPORTANT if important else TX_LIMIT):
        tx_dropped += 1
        return
    tx_buf += b



def tcp_flush():
    global tx_buf, tcp_tx_count
    if tcp_client is None or not tx_buf:
        return
    try:
        n = tcp_client.send(tx_buf)
        if n:
            tx_buf = tx_buf[n:]
            tcp_tx_count += 1
    except OSError as e:
        if e.args and e.args[0] in (EAGAIN, 12, 105):     # also ENOMEM / ENOBUFS: lwIP is full, try again later
            return
        print("TCP send error, dropping client:", e)
        close_client()


def reply(text, src, addr):
    if src == "udp" and udp_sock is not None and addr is not None:
        try:
            udp_sock.sendto(text.encode(), addr)
        except Exception:
            pass
    else:
        tcp_queue(text)


# =============================
# COMMANDS
# =============================
def cmd_reset():
    """RESET: stop, pulse GPIO22, report current location (fused pose) over TCP."""
    global target_position, reset_gpio_time
    target_position = None
    drive(0.0, 0.0)
    reset_gpio.high()
    reset_gpio_time = ticks_ms()
    x, y, ang = fusion.x, fusion.y, fusion.th
    tcp_queue(frame("LOCATION:{:.4f},{:.4f},{:.2f},{},{}".format(x, y, ang, frame_id, clock_us())), True)
    print("RESET -> LOCATION {:.3f}, {:.3f}, {:.1f}".format(x, y, ang))


def handle_command(line, src="udp", addr=None):
    global target_position, last_cmd_ms, reset_gpio_time, frame_id
    line = line.strip()
    if not line:
        return
    if line.upper().startswith("TARGET:"):
        line = "TARGET " + line[7:]
    parts = line.replace(",", " ").split()
    cmd = parts[0].upper()

    try:
        if cmd == "GOTO" and len(parts) >= 7:
            vals = [float(p) for p in parts[3:7]]
            if not all(finite(v) for v in vals):
                raise ValueError("non-finite")
            nav_start(int(parts[1]), int(parts[2]), vals[0], vals[1], vals[2], vals[3])
            return
        if cmd not in ("PING", "TELEM", "I2CSCAN", "RESET_GPIO"):
            nav_cancel()                 # every other command moves, stops or re-zeros the robot
        if cmd == "RESET":
            cmd_reset()
        elif cmd == "PING":
            reply("PONG\n", src, addr)
        elif cmd == "MOTORTEST":
            motor_self_test()
        elif cmd == "I2CSCAN":
            for line_ in boot_report:
                tcp_queue("MT:" + line_ + "\n", True)
        elif cmd == "STOP":
            target_position = None
            drive(0.0, 0.0)
        elif cmd == "DRIVE" and len(parts) >= 3:
            lin = float(parts[1])
            ang = float(parts[2])
            if not (finite(lin) and finite(ang)):
                raise ValueError("non-finite")
            target_position = None
            drive(lin, ang)
            last_cmd_ms = ticks_ms()
        elif cmd == "TARGET" and len(parts) >= 3:
            tx = float(parts[1])
            ty = float(parts[2])
            if not (finite(tx) and finite(ty)):
                raise ValueError("non-finite")
            if ticks_diff(target_lockout_until, ticks_ms()) <= 0:     # not in the post-ARRIVED/ABORT lockout
                if target_position != (tx, ty):                        # new goal drive: fresh avoidance state
                    avoid.reset(None)
                target_position = (tx, ty)
            last_cmd_ms = ticks_ms()
        elif cmd == "RESET_ODO":
            for _ in range(3):
                sensors_task()
            fusion.reset(yaw if imu_ok else None)
            obst_mem.clear()                        # remembered obstacles were in the old frame
            old = frame_id
            while frame_id == old:                  # new frame id: the laptop must drop everything tied to the old one
                frame_id = new_frame_id()
        elif cmd == "RESET_GPIO":
            reset_gpio.high()
            reset_gpio_time = ticks_ms()
        elif cmd == "TELEM":
            reply("POS:{:.3f},{:.3f} HDG:{:.1f} YAW:{:.1f} US:{:.1f},{:.1f},{:.1f}\n".format(
                fusion.x, fusion.y, fusion.th, yaw, us_vals[0], us_vals[1], us_vals[2]), src, addr)
        else:
            # laptop format: lin,ang,gx,gy   (gx/gy are ignored sentinels)
            lin = float(parts[0])
            ang = float(parts[1])
            if not (finite(lin) and finite(ang)):
                raise ValueError("non-finite")
            target_position = None
            drive(lin, ang)
            last_cmd_ms = ticks_ms()
    except Exception as e:
        print("Bad command {!r}: {}".format(line, e))


def network_task(net_up):
    global tcp_client, recv_buffer, udp_rx_count, udp_peer_ip

    if not net_up:
        if sockets_ok or tcp_client is not None:
            print("Network down: closing sockets")
            close_sockets()
        return

    if not sockets_ok:
        open_sockets()
        if not sockets_ok:
            return

    # ---- UDP commands (drain everything queued) ----
    for _ in range(10):
        try:
            data, addr = udp_sock.recvfrom(128)
        except OSError:
            break
        udp_rx_count += 1
        if addr[0] != udp_peer_ip:
            udp_peer_ip = addr[0]
            print("UDP: receiving commands from", udp_peer_ip)
        try:
            text = data.decode()
        except Exception:
            continue
        handle_command(text, "udp", addr)

    # ---- TCP: accept (a new connection replaces a stale one) ----
    try:
        conn, addr = tcp_srv.accept()
        conn.setblocking(False)
        close_client()
        tcp_client = conn
        print("TCP client connected:", addr)
        for line_ in boot_report:          # sensor/I2C findings show up in the laptop terminal
            tcp_queue("MT:" + line_ + "\n")
    except OSError:
        pass

    # ---- TCP: read text commands ----
    if tcp_client is not None:
        try:
            data = tcp_client.recv(256)
            if data is None:
                pass
            elif not data:
                print("TCP client disconnected")
                close_client()
            else:
                try:
                    recv_buffer += data.decode()
                except Exception:
                    pass
                if len(recv_buffer) > 512 and "\n" not in recv_buffer:
                    recv_buffer = ""
                while "\n" in recv_buffer:
                    line, recv_buffer = recv_buffer.split("\n", 1)
                    handle_command(line, "tcp")
        except OSError as e:
            if not (e.args and e.args[0] == EAGAIN):
                print("TCP recv error, dropping client:", e)
                close_client()



# =============================
# TELEMETRY
# =============================
last_telem = ticks_ms()
telem_seq = 0


def telemetry_task():
    global last_telem, telem_seq
    if tcp_client is None:
        return
    now = ticks_ms()
    if ticks_diff(now, last_telem) >= TELEM_INTERVAL_MS:
        last_telem = now
        telem_seq += 1
        # T,seq,t_us,frame,encL,encR,cumL,cumR,roll,pitch,yaw,ax,ay,az,gx,gy,gz,fx,fy,fth,ox,oy,oth,v,imu_age_ms
        tcp_queue(frame(
            "T,{},{},{},{},{},{},{},{:.2f},{:.2f},{:.3f},{:.3f},{:.3f},{:.3f},{:.4f},{:.4f},{:.4f},"
            "{:.4f},{:.4f},{:.3f},{:.4f},{:.4f},{:.3f},{:.3f},{}".format(
                telem_seq, clock_us(), frame_id, enc_l_val, enc_r_val,
                ENC_LEFT_SIGN * encs.cum_l, ENC_RIGHT_SIGN * encs.cum_r,
                roll, pitch, yaw, ax, ay, az, gx, gy, gz,
                fusion.x, fusion.y, fusion.th, fusion.ox, fusion.oy, fusion.oth,
                fusion.v, imu_age_ms)))
    if nav_id >= 0 and ticks_diff(now, nav_sent_ms) >= NAV_INTERVAL_MS:
        nav_send()
    tcp_flush()


# =============================
# LED / STATUS
# =============================
last_status = ticks_ms()
loop_n = 0
loop_sum_us = 0
loop_max_us = 0


def led_task(net_up):
    now = ticks_ms()
    if not net_up:
        led.value((now // 150) % 2)              # fast blink: no Wi-Fi
    elif tcp_client is None:
        led.on()                                  # solid: Wi-Fi up, waiting for laptop
    else:
        led.value(0 if (now % 1000) < 100 else 1)  # solid with brief off-blink: laptop connected


def status_task(net_up):
    global last_status, loop_n, loop_sum_us, loop_max_us
    now = ticks_ms()
    el = ticks_diff(now, last_status)
    if el < 5000:
        return
    last_status = now
    print("[status] wifi={} ip={} udp_rx={} last_cmd={:.1f}s tcp={} x={:.2f} y={:.2f} hdg={:.1f}".format(
        "UP" if net_up else wifi.state, wifi.ip, udp_rx_count,
        ticks_diff(now, last_cmd_ms) / 1000.0,
        "client" if tcp_client is not None else "none",
        fusion.x, fusion.y, fusion.th))
    print("         loop={:.0f}Hz avg={:.1f}ms max={:.1f}ms  imu_age={}ms enc_fail={} tx_dropped={} us={:.0f},{:.0f},{:.0f}".format(
        loop_n * 1000.0 / el, (loop_sum_us / loop_n / 1000.0) if loop_n else 0.0, loop_max_us / 1000.0,
        imu_age_ms, encs.fail_count, tx_dropped, us_vals[0], us_vals[1], us_vals[2]))
    if bno is not None:
        print("         imu_i2c_err={} imu_reinit={}/{} tries".format(
            bno.i2c_errors, imu_reinit_count, imu_reinit_tries))
    if OBST_AVOID:
        print("         obst_points={} avoiding={} side={}".format(
            obst_mem.count(), avoid.avoiding, "L" if avoid.side > 0 else ("R" if avoid.side < 0 else "-")))
    if not imu_ok:
        print("         WARNING: IMU data stale/absent -> heading frozen, auto-drive disabled")
    loop_n = 0
    loop_sum_us = 0
    loop_max_us = 0


# =============================
# MAIN LOOP
# =============================
def main():
    global reset_gpio_time, target_position, wdt, loop_n, loop_sum_us, loop_max_us
    was_up = False
    print("Starting main loop...")

    if USE_WDT:
        try:
            wdt = WDT(timeout=WDT_MS)
            print("Watchdog armed: {} ms".format(WDT_MS))
        except Exception as e:
            wdt = None
            print("Watchdog unavailable:", e)

    try:
        while True:
            t0 = ticks_us()
            wdt_feed()
            try:
                net_up = wifi.update()

                if net_up and not was_up:
                    print("=" * 44)
                    print(" Pico online.  Set in laptop script:")
                    print('   PICO_IP = "{}"'.format(wifi.ip))
                    print("   UDP_CMD_PORT = {}   TCP_SENSOR_PORT = {}".format(UDP_PORT, TCP_PORT))
                    print("=" * 44)
                was_up = net_up

                if reset_gpio.value() and ticks_diff(ticks_ms(), reset_gpio_time) >= RESET_GPIO_DURATION:
                    reset_gpio.low()

                network_task(net_up)
                sensors_task()                # IMU + encoders + fusion, every loop
                ultrasonic_task()
                auto_drive_task()

                command_watchdog()            # stop if the laptop goes quiet (not during an onboard GOTO)

                motor_task()                  # start kick + stall boost (needs this loop's encoder read)
                telemetry_task()
                led_task(net_up)
                status_task(net_up)
            except KeyboardInterrupt:
                raise
            except Exception as e:
                drive(0.0, 0.0)
                sys.print_exception(e)
                sleep_ms(100)

            dt = ticks_diff(ticks_us(), t0)
            loop_n += 1
            loop_sum_us += dt
            if dt > loop_max_us:
                loop_max_us = dt
            sleep_ms(LOOP_SLEEP_MS)

    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        drive(0.0, 0.0)
        close_sockets()


if __name__ == "__main__":
    main()

