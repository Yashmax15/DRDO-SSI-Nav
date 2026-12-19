"""Robot Console: one PyQt6 window for the robot (Pico) AND the mic board (ESP32).

    python robot_console.py
    python robot_console.py --pico 192.168.137.173 --esp 192.168.137.50

Robot logic (driving, telemetry, seeking) is the same code as the Tk script, imported as a module; this file only
adds the window and keeps ONE connection to the ESP32 that live audio, recordings and seeking all share.
Do not run the Tk script or the Bot Console (main.py) at the same time.
"""
import argparse
import collections
import importlib.util
import math
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QEvent, QObject, QSettings, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (QApplication, QComboBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
                             QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget)

from app.audio_player import MicAudioPlayer
from app.gcc_phat_view import GccPhatDialog
from app.power_doa import GAIN_CAL_FILENAME, load_gain_calibration
from app.protocol import CMD_MIC_STOP, CMD_STOP_RECORD, RECORD_DURATION_SEC, RECORD_RATES_HZ, cmd_record
from app.recording import RecordingReceiver
from app.serial_recorder import SerialRecorderThread, list_serial_ports
from app.tdoa_session import analyze_capture, angular_error_deg, append_accuracy_row, save_capture, sweep_rates
from app.wifi_worker import WifiThread, WifiWorker
from console_widgets import AMBER, GREEN, RED, Card, MapView, MicArray, StatusDot, Values, section

HERE = Path(__file__).resolve().parent
RECORDINGS_DIR = HERE / "recordings"


def load_backend():
    spec = importlib.util.spec_from_file_location("robot_backend",
                                                  HERE / "LaptopUI-control-withPlots-ultrasonic-autodrive.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Tee:
    """Everything the robot code prints also goes to the window's log."""

    def __init__(self, stream, queue):
        self.stream, self.queue, self.part = stream, queue, ""

    def write(self, text):
        if self.stream:
            self.stream.write(text)
        *lines, self.part = (self.part + text).split("\n")
        self.queue.extend(line for line in lines if line.strip("= "))

    def flush(self):
        if self.stream:
            self.stream.flush()


class MicHub(QObject):
    """The single ESP32 connection. record() has the same signature as mic_link.record(), so the robot code uses it
    unchanged; it blocks the calling (background) thread, never the GUI."""
    recording_started = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.worker = WifiWorker()
        self.thread = WifiThread(self.worker)
        self.connected, self.last_rx, self.bytes = False, 0.0, 0
        self._busy = threading.Lock()
        self._done = threading.Event()
        self._receiver, self._result, self._active = RecordingReceiver(), None, False
        direct = Qt.ConnectionType.DirectConnection          # run on the network thread, no GUI involvement
        self._receiver.recording_complete.connect(self._complete, direct)
        self.worker.recording_chunk_received.connect(self._chunk, direct)
        self.worker.audio_chunk_received.connect(lambda _c, d: self._seen(len(d)), direct)
        self.worker.line_received.connect(lambda line: self._seen(len(line)), direct)
        self.worker.connected.connect(self._up, direct)
        self.worker.disconnected.connect(self._down, direct)
        self.thread.start()

    def _seen(self, n):
        self.last_rx = time.time()
        self.bytes += n

    def _up(self, _address):
        self.connected, self.last_rx = True, time.time()

    def _down(self):
        self.connected = False
        self._done.set()

    def _chunk(self, data):
        self._seen(len(data))
        if self._active:
            self._receiver.feed(data)

    def _complete(self, channels):
        self._result = channels
        self._done.set()

    def record(self, _host, rate_hz, seconds, **_kw):
        if not self.connected:
            raise ConnectionError("ESP32 not connected (use Connect in the console)")
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("a recording is already running")
        try:
            self.recording_started.emit()                    # GUI stops its speakers
            self.worker.send_command(CMD_MIC_STOP)
            self._receiver.reset()
            self._result = None
            self._done.clear()
            self._active = True
            self.worker.send_command(cmd_record(rate_hz))
            if seconds < RECORD_DURATION_SEC and not self._done.wait(seconds):
                self.worker.send_command(CMD_STOP_RECORD)
            if not self._done.wait(30.0):
                raise TimeoutError("no recording data from the ESP32")
            if not self._result:
                raise ConnectionError("recording failed (ESP32 disconnected or sent nothing)")
            rate = self._receiver.sample_rate or int(rate_hz)
            return ({c: np.frombuffer(b[:len(b) // 2 * 2], dtype="<i2").astype(np.float64)
                     for c, b in self._result.items()}, rate)
        finally:
            self._active = False
            self._busy.release()


def button(text, slot=None, height=30):
    b = QPushButton(text)
    b.setMinimumHeight(height)
    b.setFocusPolicy(Qt.FocusPolicy.NoFocus)                 # so WASD keeps driving after a click
    if slot:
        b.clicked.connect(lambda _checked=False: slot())
    return b


class Console(QMainWindow):
    capture_ready = pyqtSignal(object, int, str)
    capture_failed = pyqtSignal(str)

    def __init__(self, backend, pico=None, esp=None):
        super().__init__()
        self.L = L = backend
        self.setWindowTitle("Robot Console")
        self.resize(1380, 900)
        self.settings = QSettings("BotConsole", "RobotConsole")
        self.log_lines = collections.deque(maxlen=500)
        sys.stdout = Tee(sys.__stdout__, self.log_lines)

        self.hub = MicHub()
        L.mic_link = self.hub
        L.prompt_for_doa = self._record_doa_headless          # T: no terminal prompt
        self.player = MicAudioPlayer(self.hub.worker.send_command)
        self.hub.worker.audio_chunk_received.connect(self.player.feed)
        self.hub.worker.line_received.connect(self._on_esp_line)
        self.hub.worker.devices_found.connect(self._on_devices)
        self.hub.worker.error.connect(lambda m: print("ESP32: " + m))
        self.hub.recording_started.connect(self.player.stop)
        self.capture_ready.connect(self._show_analysis)
        self.capture_failed.connect(self._capture_error)
        self.want_esp, self.last_try = False, 0.0
        self.serial_thread = None
        self.dialog = None
        self.last_bearing = None                              # world bearing of the last sound heard
        self._rate_bytes, self._rate_t, self._kbps = 0, time.time(), 0.0
        self._travel, self._last_xy, self._meas_seen = 0.0, None, 0

        central = QWidget()
        central.setFocusPolicy(Qt.FocusPolicy.StrongFocus)    # holds the keyboard, so keys drive from the start
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        cols = QHBoxLayout()
        root.addLayout(cols, 1)
        cols.addWidget(self._left(pico or self.settings.value("pico", L.PICO_IP),
                                  esp or self.settings.value("esp", L.ESP32_HOST)))
        cols.addWidget(self._center(), 1)
        cols.addWidget(self._right())
        bar = QHBoxLayout()
        self.status = QLabel("Status: starting")
        self.status.setObjectName("statusIdle")
        self.status.setWordWrap(True)
        self.rate = QLabel()
        self.rate.setObjectName("statusIdle")
        bar.addWidget(self.status, 1)
        bar.addWidget(self.rate)
        root.addLayout(bar)

        central.setFocus()
        L.connect_udp()
        threading.Thread(target=L.receive_loop, daemon=True).start()
        threading.Thread(target=L.command_loop, daemon=True).start()
        QApplication.instance().installEventFilter(self)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(100)
        if esp or self.settings.contains("esp"):
            self.connect_esp()

    # ------------------------------------------------------------- layout
    def _left(self, pico, esp):
        L = self.L
        box = QWidget()
        box.setFixedWidth(310)
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)

        f, s = section("Connection Settings")
        self.esp_dot, self.pico_dot = StatusDot("Mic board (ESP32)"), StatusDot("Robot (Pico)")
        s.addWidget(self.esp_dot)
        row = QHBoxLayout()
        self.esp_addr = QComboBox()
        self.esp_addr.setEditable(True)
        self.esp_addr.setEditText(esp)
        row.addWidget(self.esp_addr, 1)
        row.addWidget(button("Find", self.hub.worker.scan))
        self.esp_button = button("Connect", self.toggle_esp)
        row.addWidget(self.esp_button)
        s.addLayout(row)
        s.addWidget(self.pico_dot)
        row = QHBoxLayout()
        self.pico_addr = QLineEdit(pico)
        row.addWidget(self.pico_addr, 1)
        row.addWidget(button("Connect", self.connect_pico))
        s.addLayout(row)
        v.addWidget(f)
        L.PICO_IP = pico

        f, s = section("Bot Controls   (keys: W A S D, P = stop, N = find)")
        grid = QGridLayout()
        self.drive_buttons = {}
        for text, key, r, c in (("▲  W", "w", 0, 1), ("◀  A", "a", 1, 0), ("▼  S", "s", 1, 1), ("▶  D", "d", 1, 2)):
            b = button(text, height=34)
            b.pressed.connect(lambda k=key: L.handle_key_press(k))
            b.released.connect(lambda k=key: L.handle_key_release(k))
            grid.addWidget(b, r, c)
            self.drive_buttons[key] = b
        stop = button("STOP", L.emergency_stop, 34)
        stop.setStyleSheet("background:#c0392b;color:white;font-weight:700")
        grid.addWidget(stop, 0, 0)
        grid.addWidget(button("Motor test", self.motor_test, 34), 0, 2)
        s.addLayout(grid)
        self.seek_button = button("Find sound source  (N)", lambda: L.handle_key_press("n"), 36)
        s.addWidget(self.seek_button)
        grid = QGridLayout()
        for i, (text, key) in enumerate((("Record DOA (T)", "t"), ("Go to source (G)", "g"), ("Undo DOA", "u"),
                                         ("Clear DOAs", "c"), ("Zero odometry", "o"), ("Log on/off", "l"))):
            grid.addWidget(button(text, lambda k=key: L.handle_key_press(k)), i // 2, i % 2)
        s.addLayout(grid)
        row = QHBoxLayout()
        self.turn, self.dist = QLineEdit("0"), QLineEdit("1")
        for label, widget in (("Turn °", self.turn), ("then m", self.dist)):
            row.addWidget(QLabel(label))
            row.addWidget(widget)
        row.addWidget(button("Move", self.move))
        s.addLayout(row)
        v.addWidget(f)

        f, s = section("GCC-PHAT (USB Serial)")
        row = QHBoxLayout()
        self.ports = QComboBox()
        row.addWidget(self.ports, 1)
        row.addWidget(button("Refresh", self.refresh_ports))
        s.addLayout(row)
        self.usb_button = button("Capture && Analyze", self.usb_capture)
        s.addWidget(self.usb_button)
        v.addWidget(f)
        self.refresh_ports()

        f, s = section("Log")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(1000)
        self.log.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        s.addWidget(self.log, 1)
        s.addWidget(button("Clear Log", self.log.clear, 24))
        v.addWidget(f, 1)
        return box

    def _center(self):
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        f, s = section("Main Display")
        self.map = MapView()
        s.addWidget(self.map, 1)
        v.addWidget(f, 1)
        row = QHBoxLayout()
        self.cards = {k: Card(t) for k, t in (("travel", "Distance driven"), ("speed", "Speed"),
                                              ("source", "To source"), ("reads", "Readings"))}
        for card in self.cards.values():
            card.setMinimumHeight(80)
            row.addWidget(card)
        v.addLayout(row)
        return box

    def _right(self):
        box = QWidget()
        box.setFixedWidth(300)
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        f, s = section("Mic Array   (click a mic to listen)")
        self.mics = MicArray()
        self.mics.mic_clicked.connect(self.play_mic)
        self.player.playing_changed.connect(self._on_playing)
        s.addWidget(self.mics)
        v.addWidget(f)
        self.play_all = button("Play All 4 Mics", lambda: self.play_mic("all"))
        v.addWidget(self.play_all)
        v.addWidget(QLabel("True source angle (optional, for accuracy):"))
        self.true_angle = QLineEdit()
        self.true_angle.setPlaceholderText("deg, 0=front 90=right  e.g. 45")
        v.addWidget(self.true_angle)
        v.addWidget(QLabel("Capture sample rate (Hz):"))
        self.rate_combo = QComboBox()
        for r in RECORD_RATES_HZ:
            self.rate_combo.addItem(str(r), r)
        self.rate_combo.setCurrentIndex(RECORD_RATES_HZ.index(20000))
        v.addWidget(self.rate_combo)
        self.record_button = button("Record 4 Mics + TDOA", self.record_tdoa)
        v.addWidget(self.record_button)
        self.tdoa = QLabel("TDOA: --")
        self.tdoa.setObjectName("fieldLabel")
        self.tdoa.setWordWrap(True)
        v.addWidget(self.tdoa)
        self.ranges = Values("Ultrasonics (HC-SR04)", [("0", "Left 45°"), ("1", "Front"), ("2", "Right 45°")])
        v.addWidget(self.ranges)
        self.imu = Values("IMU (BNO08x)", [("heading", "Heading"), ("roll", "Roll"), ("pitch", "Pitch"),
                                           ("ax", "Accel X"), ("ay", "Accel Y"), ("az", "Accel Z"),
                                           ("age", "Data age")])
        v.addWidget(self.imu)
        v.addStretch(1)
        return box

    # ------------------------------------------------------------- connections
    def toggle_esp(self):
        if self.want_esp:
            self.want_esp = False
            self.player.stop()
            self.hub.worker.disconnect()
        else:
            self.connect_esp()

    def connect_esp(self):
        address = self.esp_addr.currentData() if self.esp_addr.currentText() == self.esp_addr.itemText(
            self.esp_addr.currentIndex()) and self.esp_addr.currentData() else self.esp_addr.currentText().strip()
        if not address or self.hub.connected:               # connecting twice would drop the live link
            return
        self.esp_address = self.L.ESP32_HOST = address
        self.settings.setValue("esp", address)
        self.want_esp, self.last_try = True, time.time()
        self.centralWidget().setFocus()
        self.hub.worker.connect_to(address)

    def _on_devices(self, devices):
        for d in devices:
            self.esp_addr.addItem(str(d), d.address)
        if devices:
            self.esp_addr.setCurrentIndex(self.esp_addr.count() - 1)
        print(f"Found {len(devices)} ESP32(s)")

    def connect_pico(self):
        self.L.PICO_IP = self.pico_addr.text().strip()
        self.settings.setValue("pico", self.L.PICO_IP)
        sock = self.L.tcp_sock
        if sock is not None:
            try:
                sock.close()                                 # the receive thread reconnects to the new address
            except OSError:
                pass
        self.centralWidget().setFocus()
        print(f"Pico address set to {self.L.PICO_IP}")

    # ------------------------------------------------------------- actions
    def motor_test(self):
        if QMessageBox.question(self, "Motor test", "Are the wheels OFF the ground?") == QMessageBox.StandardButton.Yes:
            self.L.handle_key_press("m")

    def move(self):
        try:
            self.L.move_relative(float(self.turn.text()), float(self.dist.text()))
        except ValueError:
            self.L.notify("Turn / distance must be numbers")
        self.centralWidget().setFocus()

    def play_mic(self, channel):
        if not self.hub.connected:
            self.L.notify("Connect the mic board first")
        elif self.L.seek_active or self.L.recording:
            self.L.notify("Live listening is off while the robot is recording / seeking")
        elif channel == "all":
            self.player.toggle_all()
        else:
            self.player.toggle(channel)

    def _on_playing(self, channel):
        self.mics.playing = channel
        self.play_all.setText("Stop All 4 Mics" if channel == "all" else "Play All 4 Mics")

    def _on_esp_line(self, line):
        if '"mics"' in line:
            try:
                import json
                self.mics.levels = list(json.loads(line)["mics"])[:4]
            except (ValueError, KeyError, TypeError):
                pass

    def _record_doa_headless(self):
        try:
            return self.L.capture_doa()
        except Exception as e:
            self.L.notify(f"Recording unusable: {e}")
            return None

    def record_tdoa(self):
        if self.L.seek_active or self.L.recording:
            self.L.notify("Busy: the robot is recording / seeking")
            return
        rate = self.rate_combo.currentData()
        self.record_button.setEnabled(False)
        self.tdoa.setText("TDOA: recording 4 s on all 4 mics...")

        def work():
            try:
                arrays, got = self.hub.record(None, rate, RECORD_DURATION_SEC)
                self.capture_ready.emit(arrays, got, "wifi-sync")
            except Exception as e:
                self.capture_failed.emit(str(e))
        threading.Thread(target=work, daemon=True).start()

    def refresh_ports(self):
        self.ports.clear()
        self.ports.addItems(list_serial_ports())

    def usb_capture(self):
        port = self.ports.currentText()
        if not port or self.serial_thread is not None:
            self.L.notify("Select a USB serial port first" if not port else "USB capture already running")
            return
        self.usb_button.setEnabled(False)
        self.tdoa.setText("TDOA: USB capture (about 7 s)...")
        t = self.serial_thread = SerialRecorderThread(port)
        t.channels_received.connect(lambda ch, rate: self.capture_ready.emit(
            {c: np.frombuffer(b, dtype=np.int16).astype(np.float64) for c, b in ch.items()}, rate, "usb-serial"))
        t.error.connect(self.capture_failed)
        t.finished.connect(self._usb_done)
        t.start()

    def _usb_done(self):
        self.serial_thread = None
        self.usb_button.setEnabled(True)

    def _capture_error(self, message):
        self.record_button.setEnabled(True)
        self.tdoa.setText(f"TDOA: {message}")

    def _show_analysis(self, arrays, rate, source):
        """Same analysis, files and plots as the Bot Console."""
        self.record_button.setEnabled(True)
        try:
            truth = float(self.true_angle.text()) if self.true_angle.text().strip() else None
            gain = load_gain_calibration(RECORDINGS_DIR / GAIN_CAL_FILENAME)
            gcc, srp, summary = analyze_capture(arrays, rate, gain_cal_db=gain)
        except Exception as e:
            self.tdoa.setText(f"TDOA: {e}")
            return
        out = RECORDINGS_DIR / f"sync_{datetime.now():%Y%m%d_%H%M%S}"
        save_capture(out, {c: a.astype("<i2").tobytes() for c, a in arrays.items()}, rate, source, truth, summary)
        gcc_text = "unreliable" if summary.gcc_azimuth_deg is None else f"{summary.gcc_azimuth_deg:.1f}°"
        power = "clipped" if summary.power_azimuth_deg is None else f"{summary.power_azimuth_deg:.1f}°"
        text = (f"SRP-PHAT {summary.srp_azimuth_deg:.1f}°  |  GCC-PHAT {gcc_text}\n"
                f"Power {power}  |  Fused {summary.fused_azimuth_deg:.1f}°")
        if truth is not None:
            append_accuracy_row(RECORDINGS_DIR, out.name, summary, truth)
            text += f"\nTrue {truth:.1f}°, SRP error {angular_error_deg(summary.srp_azimuth_deg, truth):+.1f}°"
        if summary.check.warnings:
            text += "\n⚠ " + "; ".join(summary.check.warnings)
        try:
            text += "\nRate sweep: " + "  ".join(f"{r / 1000:.0f}k:{a:.0f}" for r, a in sweep_rates(arrays, rate)[:5])
        except Exception as e:
            text += f"\n(rate sweep failed: {e})"
        self.tdoa.setText(text)
        self.last_bearing = self.L.doa_to_world_bearing(summary.srp_azimuth_deg, self.L.state.theta)
        self.dialog = GccPhatDialog(arrays, gcc, srp, rate, summary.segment_seconds, parent=self, summary=summary,
                                    save_path=out / "analysis.png")
        self.dialog.show()

    # ------------------------------------------------------------- keyboard
    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == QEvent.Type.WindowDeactivate and obj is self:
            with self.L.key_lock:                            # a key released in another window is never reported
                self.L.keys_state.clear()
        if kind == QEvent.Type.MouseButtonPress and isinstance(obj, QWidget) and obj.window() is self \
                and not isinstance(obj, (QLineEdit, QComboBox)) and not isinstance(obj.parent(), QComboBox):
            self.centralWidget().setFocus()                   # a click outside a text box hands the keys back
        if kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and self.isActiveWindow():
            focus = QApplication.focusWidget()
            typing = isinstance(focus, QLineEdit) or (isinstance(focus, QComboBox) and focus.isEditable())
            if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Return, Qt.Key.Key_Enter) and typing:
                if kind == QEvent.Type.KeyPress and event.key() != Qt.Key.Key_Escape \
                        and focus in (self.turn, self.dist):
                    self.move()                               # Enter in "Turn ° / then m" = press Move
                    return True
                self.centralWidget().setFocus()
                return event.key() == Qt.Key.Key_Escape
            key = event.text().lower()
            if not typing and key in tuple("wasdpntgucolr"):
                if not event.isAutoRepeat():
                    (self.L.handle_key_press if kind == QEvent.Type.KeyPress else self.L.handle_key_release)(key)
                return True
        return False

    # ------------------------------------------------------------- refresh (10 Hz)
    def _tick(self):
        L, now = self.L, time.time()
        if not L.running:
            self.close()
            return
        while self.log_lines:
            self.log.appendPlainText(self.log_lines.popleft())
        with L.state.lock:
            st = L.state
            live = st.connected and now - st.last_data_time < 1.0
            pose = (st.x, st.y, st.theta)
            speed, message, imu_age = st.speed, st.ui_message, st.imu_age_ms
            imu = (st.roll, st.pitch, st.ax, st.ay, st.az)
            us = [(d, now - t) for d, t in zip(st.us_dist, st.us_time)]
            path = list(zip(st.path_x, st.path_y))
            est = st.estimate
        # connection status
        if self.hub.connected and now - self.hub.last_rx < 3.0:
            self.esp_dot.set(GREEN, "connected")
        elif self.hub.connected:
            self.esp_dot.set(AMBER, "connected, no data")
        else:
            self.esp_dot.set(RED, "reconnecting..." if self.want_esp else "not connected")
            self.mics.levels = [0, 0, 0, 0]
            if self.want_esp and now - self.last_try > 5.0:
                self.last_try = now
                self.hub.worker.connect_to(self.esp_address)
        self.esp_button.setText("Disconnect" if self.want_esp else "Connect")
        self.pico_dot.set(GREEN if live else RED, "connected" if live else "no data")

        meas = L.triangulator.measurements()
        if len(meas) != self._meas_seen:
            self._meas_seen = len(meas)
            if meas:
                self.last_bearing = meas[-1]["bearing"]
        # arrow: where that sound is NOW relative to the robot (it turns as the robot turns)
        doa = None if self.last_bearing is None else (pose[2] - self.last_bearing + L.MIC_MOUNT_YAW_DEG) % 360
        self.mics.bearing = doa
        if live:
            if self._last_xy is not None:
                step = math.hypot(pose[0] - self._last_xy[0], pose[1] - self._last_xy[1])
                self._travel += step if step < 0.5 else 0.0
            self._last_xy = pose[:2]
        with L.goal_lock:
            goal = (L.goal_x, L.goal_y) if L.drive_goal_active else None
        self.map.data = dict(pose=pose, path=path[::3], meas=meas, goal=goal, doa=doa,
                             obstacles=L.obstacle_map.occupied_points(),
                             est=None if est is None else (est.x, est.y, est.sigma_m, est.converged))
        self.map.update()
        self.mics.update()
        self.cards["travel"].value.setText(f"{self._travel:.1f} m" if live else "--")
        self.cards["speed"].value.setText(f"{speed * 100:.0f} cm/s" if live else "--")
        self.cards["source"].value.setText(
            "--" if est is None else f"{math.hypot(est.x - pose[0], est.y - pose[1]):.2f} m")
        self.cards["reads"].value.setText(str(len(meas)))
        for i, (d, age) in enumerate(us):
            self.ranges.set(str(i), "--" if age > 2 else "no echo" if d <= 0 else f"{d:.0f} cm")
        values = dict(heading=f"{pose[2]:.0f}°", roll=f"{imu[0]:.1f}°", pitch=f"{imu[1]:.1f}°",
                      ax=f"{imu[2]:.2f} m/s²", ay=f"{imu[3]:.2f} m/s²", az=f"{imu[4]:.2f} m/s²", age=f"{imu_age} ms")
        for key, text in values.items():
            self.imu.set(key, text if live else "--")
        self.seek_button.setText("STOP seeking  (N)" if L.seek_active else "Find sound source  (N)")
        with L.key_lock:
            held = set(L.keys_state)
        for key, b in self.drive_buttons.items():
            b.setStyleSheet("background:#2f6b3f" if key in held else "")
        self.status.setText(f"Status: {message or 'ready'}")
        if now - self._rate_t >= 0.5:
            self._kbps = (self.hub.bytes - self._rate_bytes) / 1024 / (now - self._rate_t)
            self._rate_bytes, self._rate_t = self.hub.bytes, now
        w = self.hub.worker
        self.rate.setText(f"Mic Wi-Fi: {self._kbps:.1f} KB/s | Packet loss: {w.audio_lost}/{w.audio_total}")

    def closeEvent(self, event):
        L = self.L
        self.timer.stop()
        L.emergency_stop()
        L.running = False
        for _ in range(3):
            L.send_raw("STOP")
            time.sleep(0.02)
        self.player.stop()
        L.fusion_log.stop()
        time.sleep(0.1)
        self.hub.thread.stop()
        sys.stdout = sys.__stdout__
        super().closeEvent(event)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pico", help="Pico IP")
    ap.add_argument("--esp", help="ESP32 IP or host name")
    args = ap.parse_args()
    app = QApplication(sys.argv)
    app.setStyleSheet((HERE / "app" / "style.qss").read_text())
    window = Console(load_backend(), args.pico, args.esp)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
