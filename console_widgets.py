"""Painted widgets for robot_console.py: mic array, map + direction arrow, value cards."""
import math

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from app.gcc_phat import MIC_DEPTH_M, MIC_WIDTH_M
from app.protocol import MIC_LABELS

BLUE, GREEN, RED, AMBER = QColor("#3d7ebd"), QColor("#3fae54"), QColor("#c0392b"), QColor("#e0a030")
DIM, FG, LINE = QColor("#9a9a9a"), QColor("#e8e8e8"), QColor("#2e2f33")
MIC_CORNERS = {0: (-1, -1), 1: (1, -1), 2: (1, 1), 3: (-1, 1)}      # screen signs for FL, FR, RR, RL


def section(title):
    frame = QFrame()
    frame.setObjectName("section")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(12, 8, 12, 10)
    layout.setSpacing(6)
    label = QLabel(title)
    label.setObjectName("sectionTitle")
    layout.addWidget(label)
    return frame, layout


class Card(QFrame):
    def __init__(self, title):
        super().__init__()
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        head = QLabel(title)
        head.setObjectName("cardTitle")
        self.value = QLabel("--")
        self.value.setObjectName("cardValue")
        self.value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(head)
        layout.addWidget(self.value)


class Values(QFrame):
    def __init__(self, title, rows):
        super().__init__()
        self.setObjectName("section")
        grid = QGridLayout(self)
        grid.setContentsMargins(12, 6, 12, 8)
        grid.setVerticalSpacing(2)
        head = QLabel(title)
        head.setObjectName("sectionTitle")
        grid.addWidget(head, 0, 0, 1, 2)
        self.labels = {}
        for i, (key, name) in enumerate(rows, 1):
            left = QLabel(name)
            left.setObjectName("rowLabel")
            right = QLabel("--")
            right.setObjectName("rowValue")
            right.setAlignment(Qt.AlignmentFlag.AlignRight)
            grid.addWidget(left, i, 0)
            grid.addWidget(right, i, 1)
            self.labels[key] = right

    def set(self, key, text):
        self.labels[key].setText(text)


class StatusDot(QWidget):
    """'● name: state' line."""

    def __init__(self, name):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.name = name
        self.label = QLabel()
        layout.addWidget(self.label)
        self.set(RED, "not connected")

    def set(self, color, text):
        self.label.setText(f"<span style='color:{color.name()};font-size:15px'>●</span> <b>{self.name}</b>: {text}")


class MicArray(QWidget):
    """Mic positions (to scale), live levels, click a mic to listen. The arrow is the latest bearing."""
    mic_clicked = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.levels, self.playing, self.bearing = [0, 0, 0, 0], None, None
        self.setMinimumHeight(200)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def _points(self):
        side = min((self.width() - 90) / MIC_WIDTH_M, (self.height() - 60) / MIC_DEPTH_M)
        hw, hd = MIC_WIDTH_M * side / 2, MIC_DEPTH_M * side / 2
        c = QPointF(self.width() / 2, self.height() / 2 - 4)
        return c, {ch: QPointF(c.x() + sx * hw, c.y() + sy * hd) for ch, (sx, sy) in MIC_CORNERS.items()}

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c, pts = self._points()
        p.setPen(QPen(QColor("#55565c"), 1, Qt.PenStyle.DashLine))
        p.drawPolygon(QPolygonF([pts[i] for i in (0, 1, 2, 3)]))
        p.setPen(DIM)
        p.setFont(QFont("Segoe UI", 8))
        p.drawText(QRectF(c.x() - 60, pts[0].y() - 18, 120, 14), Qt.AlignmentFlag.AlignCenter,
                   f"FRONT  ·  {MIC_WIDTH_M * 100:.2f} cm")
        p.drawText(QRectF(pts[1].x() + 6, c.y() - 8, 50, 16), Qt.AlignmentFlag.AlignLeft,
                   f"{MIC_DEPTH_M * 100:.1f} cm")
        if self.bearing is not None:
            a = math.radians(self.bearing)
            r = (pts[1].x() - pts[0].x()) * 0.38
            tip = QPointF(c.x() + r * math.sin(a), c.y() - r * math.cos(a))
            p.setPen(QPen(AMBER, 3))
            p.drawLine(c, tip)
            p.setBrush(AMBER)
            p.drawEllipse(tip, 4, 4)
            p.drawText(QRectF(c.x() - 40, pts[3].y() + 8, 80, 16), Qt.AlignmentFlag.AlignCenter, f"{self.bearing:.0f}°")
        p.setFont(QFont("Segoe UI", 10))
        for ch, pt in pts.items():
            active = self.playing in (ch, "all")
            level = max(0, min(100, self.levels[ch]))
            p.setPen(Qt.PenStyle.NoPen)
            halo = QColor(GREEN if active else BLUE)
            halo.setAlpha(60)
            p.setBrush(halo)
            p.drawEllipse(pt, 6 + level * 0.14, 6 + level * 0.14)
            p.setBrush(GREEN if active else BLUE)
            p.drawEllipse(pt, 6, 6)
            p.setPen(FG if active else DIM)
            dy = -4 if ch in (0, 1) else -12
            dx = -52 if ch in (0, 3) else 12
            p.drawText(QRectF(pt.x() + dx, pt.y() + (dy if ch in (0, 1) else 6), 44, 16),
                       Qt.AlignmentFlag.AlignCenter, f"{MIC_LABELS[ch]} {level:.0f}")

    def mousePressEvent(self, event):
        _, pts = self._points()
        ch, d = min(((ch, (pt - event.position()).manhattanLength()) for ch, pt in pts.items()), key=lambda t: t[1])
        if d < 45:
            self.mic_clicked.emit(ch)


class MapView(QWidget):
    """Odometry frame: x (forward at start) is up, y (left) is left."""

    def __init__(self):
        super().__init__()
        self.data = None
        self.setMinimumSize(420, 380)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#111214"))
        d = self.data
        if d is None:
            return
        x, y, th = d["pose"]
        xs = [x, 0.0] + [m["x"] for m in d["meas"]]
        ys = [y, 0.0] + [m["y"] for m in d["meas"]]
        for px, py in (d["path"][::10] if len(d["path"]) else []):
            xs.append(px)
            ys.append(py)
        for extra in (d["est"], d["goal"]):
            if extra:
                xs.append(extra[0])
                ys.append(extra[1])
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        span = max(max(xs) - min(xs), max(ys) - min(ys), 2.0) + 1.0
        s = min(self.width(), self.height()) / span

        def sc(wx, wy):
            return QPointF(self.width() / 2 - (wy - cy) * s, self.height() / 2 - (wx - cx) * s)

        reach = int(span * max(self.width(), self.height()) / min(self.width(), self.height()) / 2) + 2
        p.setPen(QPen(QColor("#222327"), 1))
        for k in range(-reach, reach + 1):
            p.drawLine(sc(round(cx) + k, cy - reach), sc(round(cx) + k, cy + reach))
            p.drawLine(sc(cx - reach, round(cy) + k), sc(cx + reach, round(cy) + k))
        cell = max(2.0, 0.05 * s)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#c9617f"))
        for wx, wy in d["obstacles"]:
            q = sc(wx, wy)
            p.drawRect(QRectF(q.x() - cell / 2, q.y() - cell / 2, cell, cell))
        p.setBrush(Qt.BrushStyle.NoBrush)
        for m in d["meas"][-12:]:
            a = math.radians(m["bearing"])
            ray = QColor(AMBER)
            ray.setAlpha(110)
            p.setPen(QPen(ray, 1.2))
            p.drawLine(sc(m["x"], m["y"]), sc(m["x"] + 1.5 * math.cos(a), m["y"] + 1.5 * math.sin(a)))
        if len(d["path"]) > 1:
            p.setPen(QPen(QColor("#4cc9f0"), 2))
            p.drawPolyline(QPolygonF([sc(px, py) for px, py in d["path"]]))
        if d["goal"]:
            p.setPen(QPen(GREEN, 2, Qt.PenStyle.DashLine))
            p.drawEllipse(sc(*d["goal"]), 9, 9)
        if d["est"]:
            ex, ey, sigma, converged = d["est"]
            q = sc(ex, ey)
            col = GREEN if converged else AMBER
            p.setPen(QPen(col, 3))
            p.drawLine(q + QPointF(-8, -8), q + QPointF(8, 8))
            p.drawLine(q + QPointF(-8, 8), q + QPointF(8, -8))
            if math.isfinite(sigma):
                p.setPen(QPen(col, 1, Qt.PenStyle.DotLine))
                p.drawEllipse(q, max(10.0, sigma * s), max(10.0, sigma * s))
        a = math.radians(th)
        size = max(9.0, 0.15 * s)
        q = sc(x, y)

        def turned(ang, r):
            return QPointF(q.x() - r * math.sin(a + ang), q.y() - r * math.cos(a + ang))

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#2ee59d"))
        p.drawPolygon(QPolygonF([turned(0, size * 1.3), turned(2.5, size), turned(-2.5, size)]))
        self._direction(p, d["doa"])
        p.setPen(DIM)
        p.setFont(QFont("Segoe UI", 9))
        p.drawText(10, self.height() - 10, "grid 1 m   ·   up = robot's start heading   ·   × source estimate")

    def _direction(self, p, doa):
        """The Bot Console's arrow box: where the last sound came from, relative to the robot (up = front)."""
        box = QRectF(self.width() - 104, 12, 92, 138)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(BLUE if doa is not None else QColor("#33353a"))
        p.drawRoundedRect(box, 6, 6)
        p.save()
        p.translate(box.center().x(), box.center().y() - 8)
        p.rotate(doa or 0.0)
        p.setBrush(QColor("white") if doa is not None else DIM)
        p.drawPolygon(QPolygonF([QPointF(0, -42), QPointF(18, -10), QPointF(7, -10), QPointF(7, 40),
                                 QPointF(-7, 40), QPointF(-7, -10), QPointF(-18, -10)]))
        p.restore()
        p.setPen(QColor("white"))
        p.setFont(QFont("Segoe UI", 9))
        p.drawText(QRectF(box.x(), box.bottom() - 20, box.width(), 18), Qt.AlignmentFlag.AlignCenter,
                   "sound: --" if doa is None else f"sound: {doa:.0f}°")
