"""AntFieldBench sculptural vector icon renderer and Qt icon factory.

Renders a crisp monochrome/accent squircle artwork depicting a dipole feed
element with symmetric far-field radiation lobes across all desktop sizes
(16 px toolbar/menu up to 512 px Retina icon).

Visual squircle/icon factory pattern adapted from FilterBench
``ui/branding.py`` (Apache-2.0).
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)

APP_ICON_SIZES: tuple[int, ...] = (16, 24, 32, 48, 64, 128, 256)


def render_logo_pixmap(size: int = 32, *, dpr: float = 2.0) -> QPixmap:
    """Render the AntFieldBench sculptural squircle icon at ``size`` px."""
    px = max(16, int(round(size * dpr)))
    pm = QPixmap(px, px)
    pm.fill(Qt.transparent)
    pm.setDevicePixelRatio(dpr)

    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setRenderHint(QPainter.SmoothPixmapTransform, True)

    s = float(size) / 256.0
    p.scale(s, s)

    tile = QRectF(22.0, 22.0, 212.0, 212.0)
    tile_r = 48.0

    bg = QLinearGradient(22.0, 22.0, 234.0, 234.0)
    bg.setColorAt(0.0, QColor("#2D3038"))
    bg.setColorAt(0.5, QColor("#1D1F25"))
    bg.setColorAt(1.0, QColor("#111217"))
    p.setBrush(bg)
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(tile, tile_r, tile_r)

    clip = QPainterPath()
    clip.addRoundedRect(tile, tile_r, tile_r)
    p.setClipPath(clip)

    cx, cy = 128.0, 128.0
    # Concentric subtle polar reference rings
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(QColor(255, 255, 255, 22), 3.0))
    for rr in (42.0, 74.0):
        p.drawEllipse(QPointF(cx, cy), rr, rr)

    # Sculptural figure-8 radiation lobes (cos^2 pattern contours)
    for scale, stroke, alpha in (
        (78.0, 7.5, 235),
        (56.0, 5.5, 165),
    ):
        lobe = QPainterPath()
        for i in range(181):
            th = 2.0 * math.pi * i / 180.0
            rad = scale * (math.cos(th) ** 2)
            x = cx + rad * math.cos(th)
            y = cy - rad * math.sin(th)
            if i == 0:
                lobe.moveTo(x, y)
            else:
                lobe.lineTo(x, y)
        lobe.closeSubpath()
        grad = QLinearGradient(cx - scale, cy - scale, cx + scale, cy + scale)
        grad.setColorAt(0.0, QColor(94, 158, 255, alpha))
        grad.setColorAt(0.5, QColor(235, 244, 255, alpha))
        grad.setColorAt(1.0, QColor(10, 132, 255, alpha))
        p.setPen(QPen(grad, stroke, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPath(lobe)

    # Vertical dipole rod & glowing feedpoint gap
    p.setPen(QPen(QColor("#F5F5F7"), 10.0, Qt.SolidLine, Qt.RoundCap))
    p.drawLine(QPointF(cx, 54.0), QPointF(cx, 114.0))
    p.drawLine(QPointF(cx, 142.0), QPointF(cx, 202.0))

    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#0A84FF"))
    p.drawEllipse(QPointF(cx, cy), 12.0, 12.0)
    p.setBrush(QColor("#FFFFFF"))
    p.drawEllipse(QPointF(cx, cy), 5.0, 5.0)

    # Crisp rim highlight
    p.setClipping(False)
    rim = QLinearGradient(22.0, 22.0, 234.0, 234.0)
    rim.setColorAt(0.0, QColor(255, 255, 255, 86))
    rim.setColorAt(0.5, QColor(180, 190, 210, 44))
    rim.setColorAt(1.0, QColor(255, 255, 255, 28))
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(rim, 3.0))
    p.drawRoundedRect(tile.adjusted(1.5, 1.5, -1.5, -1.5),
                      tile_r - 1.5, tile_r - 1.5)
    p.end()
    return pm


def create_app_icon() -> QIcon:
    """Create a multi-resolution AntFieldBench QIcon."""
    icon = QIcon()
    for sz in APP_ICON_SIZES:
        icon.addPixmap(render_logo_pixmap(sz, dpr=1.0))
    return icon
