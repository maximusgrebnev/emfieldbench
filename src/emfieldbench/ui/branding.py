"""EMFieldBench monochrome sculptural logo renderer and Qt application icon factory.

Loads the master 1024×1024 pure-monochrome sculptural squircle artwork
(``assets/emfieldbench_icon.png``, matching ``emfieldbench_icon.icns`` and
``emfieldbench_icon.ico``) with high-quality smooth scaling across every
macOS Dock size (16 px to 1024 px Retina magnification), Windows Taskbar,
Linux desktops, and headless CI.  Includes a matching anti-aliased QPainter
pure-monochrome dipole + radiation-lobe fallback if the PNG asset is absent.

Visual squircle/icon factory pattern adapted from FilterBench
``ui/branding.py`` (Apache-2.0).
"""
from __future__ import annotations

import math
import struct
import sys

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)

from ..runtime import ui_assets_dir

ASSETS_DIR = ui_assets_dir()
LOGO_PNG_PATH = ASSETS_DIR / "emfieldbench_icon.png"
LOGO_ICO_PATH = ASSETS_DIR / "emfieldbench_icon.ico"
LOGO_ICNS_PATH = ASSETS_DIR / "emfieldbench_icon.icns"

# Full multi-resolution icon ladder (16 px toolbar/menu up to 1024 px Retina Dock)
APP_ICON_SIZES: tuple[int, ...] = (16, 24, 32, 48, 64, 128, 256, 512, 1024)

_CACHED_MASTER_IMAGE: QImage | None = None
_CACHED_MASTER_PATH: str | None = None


def _load_master_image() -> QImage | None:
    """Load and cache the master 1024×1024 monochrome icon PNG if present."""
    global _CACHED_MASTER_IMAGE, _CACHED_MASTER_PATH
    path_str = str(LOGO_PNG_PATH)
    if path_str == _CACHED_MASTER_PATH and _CACHED_MASTER_IMAGE is not None:
        return _CACHED_MASTER_IMAGE
    if LOGO_PNG_PATH.is_file():
        img = QImage(path_str)
        if not img.isNull():
            _CACHED_MASTER_IMAGE = img
            _CACHED_MASTER_PATH = path_str
            return img
    return None


def _render_vector_fallback(size: int, dpr: float) -> QPixmap:
    """Pure QPainter monochrome sculptural dipole + concentric-lobe fallback."""
    px = max(16, int(round(size * dpr)))
    pm = QPixmap(px, px)
    pm.fill(Qt.transparent)
    pm.setDevicePixelRatio(dpr)

    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setRenderHint(QPainter.SmoothPixmapTransform, True)

    s = float(size) / 256.0
    p.scale(s, s)

    tile = QRectF(25.0, 25.0, 206.0, 206.0)
    tile_r = 46.0

    bg = QLinearGradient(25.0, 25.0, 231.0, 231.0)
    bg.setColorAt(0.0, QColor("#2D2D2F"))
    bg.setColorAt(0.5, QColor("#1E1E20"))
    bg.setColorAt(1.0, QColor("#111113"))
    p.setBrush(bg)
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(tile, tile_r, tile_r)

    clip = QPainterPath()
    clip.addRoundedRect(tile, tile_r, tile_r)
    p.setClipPath(clip)

    cx, cy = 128.0, 128.0
    # Concentric monochrome sculptural figure-8 radiation lobes
    for scale, stroke, c_hi, c_lo in (
        (82.0, 9.0, "#F2F2F2", "#CCCCCC"),
        (60.0, 7.5, "#DCDCDC", "#B4B4B4"),
        (38.0, 6.0, "#C4C4C4", "#9B9B9B"),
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
        grad.setColorAt(0.0, QColor(c_lo))
        grad.setColorAt(0.5, QColor(c_hi))
        grad.setColorAt(1.0, QColor(c_lo))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(grad, stroke, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPath(lobe)

    # Vertical matte-white ceramic dipole rod & central feedpoint sphere
    p.setPen(QPen(QColor("#F2F2F2"), 11.0, Qt.SolidLine, Qt.RoundCap))
    p.drawLine(QPointF(cx, 52.0), QPointF(cx, 108.0))
    p.drawLine(QPointF(cx, 148.0), QPointF(cx, 204.0))

    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#1A1A1C"))
    p.drawEllipse(QPointF(cx, cy), 17.0, 17.0)
    p.setBrush(QColor("#EFEFEF"))
    p.drawEllipse(QPointF(cx, cy), 10.5, 10.5)

    p.setClipping(False)
    rim = QLinearGradient(25.0, 25.0, 231.0, 231.0)
    rim.setColorAt(0.0, QColor(255, 255, 255, 86))
    rim.setColorAt(0.5, QColor(180, 180, 180, 48))
    rim.setColorAt(1.0, QColor(255, 255, 255, 32))
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(rim, 3.0))
    p.drawRoundedRect(
        tile.adjusted(1.5, 1.5, -1.5, -1.5), tile_r - 1.5, tile_r - 1.5
    )
    p.end()
    return pm


def render_logo_pixmap(size: int = 32, *, dpr: float = 2.0) -> QPixmap:
    """Render the monochrome sculptural EMFieldBench squircle icon at ``size`` logical px."""
    px = max(16, int(round(size * dpr)))
    master = _load_master_image()
    if master is not None:
        scaled = (
            master
            if (master.width() == px and master.height() == px)
            else master.scaled(px, px, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )
        pm = QPixmap.fromImage(scaled)
        pm.setDevicePixelRatio(dpr)
        return pm
    return _render_vector_fallback(size, dpr)


def _load_ico_pixmaps() -> list[QPixmap]:
    """Read PNG-encoded frames directly from ``emfieldbench_icon.ico`` (no qico plugin needed)."""
    if not LOGO_ICO_PATH.is_file():
        return []
    try:
        raw = LOGO_ICO_PATH.read_bytes()
        if len(raw) < 6:
            return []
        reserved, ico_type, count = struct.unpack_from("<HHH", raw, 0)
        if reserved != 0 or ico_type != 1 or count == 0:
            return []
        pixmaps: list[QPixmap] = []
        for i in range(count):
            entry_off = 6 + 16 * i
            if entry_off + 16 > len(raw):
                break
            _w, _h, _cc, _r, _pl, _bpp, size, offset = struct.unpack_from(
                "<BBBBHHII", raw, entry_off
            )
            if offset + size > len(raw):
                continue
            chunk = raw[offset : offset + size]
            if chunk[:8] != b"\x89PNG\r\n\x1a\n":
                continue
            img = QImage.fromData(chunk, "PNG")
            if not img.isNull():
                pixmaps.append(QPixmap.fromImage(img))
        return pixmaps
    except OSError:
        return []


def create_app_icon(*, platform: str | None = None) -> QIcon:
    """Create a multi-resolution monochrome QIcon tailored to the host platform.

    On Windows (``win32``), uses the full-bleed (~96% fill) multi-resolution
    ``emfieldbench_icon.ico`` frames so the running taskbar icon matches pinned
    Windows apps and the embedded ``.exe`` icon identically.  On macOS and
    other desktops, scales the Apple-HIG padded master PNG across 16–1024 px.
    """
    plat = sys.platform if platform is None else platform
    icon = QIcon()
    if plat == "win32":
        ico_pms = _load_ico_pixmaps()
        if ico_pms:
            for pm in ico_pms:
                icon.addPixmap(pm)
            return icon
    for sz in APP_ICON_SIZES:
        icon.addPixmap(render_logo_pixmap(sz, dpr=1.0))
    return icon
