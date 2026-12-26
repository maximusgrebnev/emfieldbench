"""Antigravity-style floating popovers & crisp vector icons for AI Copilot.

Provides three frameless floating popovers calibrated to ``ui/theme.py``:
- :class:`ModelPickerPopup`: Model selector with provider sparkle icons,
  context-window badges, active checkmark, and quick Settings link.
- :class:`ThreadPickerPopup`: Conversation switcher grouped into Pinned and
  Recent sections with inline Pin / Rename / Delete actions inside each row.
- :class:`AddContextPopup`: ``+`` Add Context menu for attaching files,
  folders, NanoVNA ``.s1p`` measurements, or the active ``.afb.json`` project.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..ai.commands import SlashCommandSpec
from ..ai.config import ChatThread, ModelEndpoint
from .controls import make_gear_icon

_SPARKLE_COLORS = (
    "#5E9EFF",
    "#A78BFA",
    "#34D399",
    "#F59E0B",
    "#F472B6",
    "#38BDF8",
)


def _provider_color(provider_id: str) -> str:
    h = sum(ord(ch) for ch in (provider_id or "local")) % len(_SPARKLE_COLORS)
    return _SPARKLE_COLORS[h]


def _fmt_ctx(limit: int) -> str:
    if limit <= 0:
        return ""
    if limit >= 1_000_000:
        return f"{limit // 1_000_000}M"
    if limit >= 1000:
        return f"{limit // 1000}K"
    return str(limit)


def _short_age(iso_ts: str | None, *, ru: bool) -> str:
    if not iso_ts:
        return ""
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        delta = max(0.0, (datetime.now(UTC) - dt).total_seconds())
    except Exception:
        return ""
    if delta < 60:
        return "1м" if ru else "now"
    if delta < 3600:
        m = int(delta // 60)
        return f"{m}м" if ru else f"{m}m"
    if delta < 86400:
        h = int(delta // 3600)
        return f"{h}ч" if ru else f"{h}h"
    d = int(delta // 86400)
    return f"{d}д" if ru else f"{d}d"


# ---------------------------------------------------------------------------
# Crisp vector QPainter icons (zero missing-glyph boxes across OSes)
# ---------------------------------------------------------------------------


_ICON_DPR = 2.0


def _new_hidpi_pixmap(size: int) -> tuple[QPixmap, QPainter]:
    """Create a 2x Retina-ready transparent QPixmap + antialiased QPainter."""
    px = max(16, int(round(float(size) * _ICON_DPR)))
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(_ICON_DPR)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    return pm, p


def make_copy_icon(color: str, size: int = 13) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), 1.25)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.drawRoundedRect(QRectF(s * 0.30, s * 0.30, s * 0.56, s * 0.56), 1.6, 1.6)
    back = QPainterPath()
    back.moveTo(s * 0.16, s * 0.62)
    back.lineTo(s * 0.16, s * 0.18)
    back.lineTo(s * 0.62, s * 0.18)
    p.drawPath(back)
    p.end()
    return QIcon(pm)


def make_stop_icon(color: str, size: int = 12) -> QIcon:
    """Crisp 2x HiDPI rounded stop-square icon matching muted Antigravity style."""
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    pad = s * 0.14
    side = s - 2.0 * pad
    p.drawRoundedRect(QRectF(pad, pad, side, side), s * 0.16, s * 0.16)
    p.end()
    return QIcon(pm)


def make_shield_icon(color: str, size: int = 14) -> QIcon:
    """Crisp 2x HiDPI security shield icon for inline permission approval cards."""
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), 1.35)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    path = QPainterPath()
    path.moveTo(s * 0.50, s * 0.12)
    path.lineTo(s * 0.82, s * 0.24)
    path.lineTo(s * 0.82, s * 0.52)
    path.cubicTo(s * 0.82, s * 0.72, s * 0.66, s * 0.84, s * 0.50, s * 0.90)
    path.cubicTo(s * 0.34, s * 0.84, s * 0.18, s * 0.72, s * 0.18, s * 0.52)
    path.lineTo(s * 0.18, s * 0.24)
    path.closeSubpath()
    p.drawPath(path)
    p.drawLine(QPointF(s * 0.50, s * 0.36), QPointF(s * 0.50, s * 0.56))
    p.drawPoint(QPointF(s * 0.50, s * 0.68))
    p.end()
    return QIcon(pm)


def detect_model_family(
    model_name: str = "",
    model_id: str = "",
    provider_id: str = "",
) -> str:
    """Identify the model brand/family so each gets its own distinct icon."""
    hay = f"{model_name} {model_id}".lower()
    prov = (provider_id or "").lower()
    if "qwen" in hay:
        return "qwen"
    if any(k in hay for k in ("mistral", "mixtral", "codestral", "devstral", "pixtral")):
        return "mistral"
    if "claude" in hay or "anthropic" in prov:
        return "claude"
    if "gemini" in hay or "gemma" in hay or "google" in prov:
        return "gemini"
    if (
        "gpt" in hay
        or "chatgpt" in hay
        or any(hay.startswith(p) or f" {p}" in hay or f"/{p}" in hay for p in ("o1", "o3", "o4"))
        or "openai" in prov
    ):
        return "openai"
    if "muse" in hay or "glimmer" in hay:
        return "muse"
    if "inkling" in hay:
        return "inkling"
    if "deepseek" in hay:
        return "deepseek"
    if "llama" in hay or "meta" in prov:
        return "llama"
    return "generic"


_MODEL_PIXMAP_CACHE: dict[tuple[str, int, bool], QPixmap] = {}


def make_model_pixmap(
    model_name: str = "",
    model_id: str = "",
    provider_id: str = "",
    *,
    size: int = 16,
    is_dark: bool = True,
) -> QPixmap:
    """Render a crisp 2x HiDPI brand/family vector QPixmap for a model endpoint."""
    fam = detect_model_family(model_name, model_id, provider_id)
    key = (fam, int(size), bool(is_dark))
    cached = _MODEL_PIXMAP_CACHE.get(key)
    if cached is not None:
        return cached

    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    c = s * 0.5

    if fam == "qwen":
        # Qwen: purple-indigo faceted hexagon with inner diamond cut
        grad = QLinearGradient(0.0, 0.0, s, s)
        grad.setColorAt(0.0, QColor("#6366F1"))
        grad.setColorAt(1.0, QColor("#8B5CF6"))
        hex_path = QPainterPath()
        r = s * 0.44
        for i in range(6):
            ang = math.radians(60 * i - 30)
            pt = QPointF(c + r * math.cos(ang), c + r * math.sin(ang))
            if i == 0:
                hex_path.moveTo(pt)
            else:
                hex_path.lineTo(pt)
        hex_path.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawPath(hex_path)
        # Inner crisp Q-aperture + tail
        inner_col = QColor("#1D1F26" if is_dark else "#FFFFFF")
        p.setBrush(inner_col)
        p.drawEllipse(QPointF(c, c), s * 0.16, s * 0.16)
        pen = QPen(inner_col, max(1.3, s * 0.10))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawLine(QPointF(c + s * 0.08, c + s * 0.08), QPointF(c + s * 0.30, c + s * 0.30))

    elif fam == "mistral":
        # Mistral: iconic 5-row warm-gradient pixel M
        rows = (
            ("#FACC15", ((0, 2), (5, 7))),
            ("#FBBF24", ((0, 3), (4, 7))),
            ("#F97316", ((0, 7),)),
            ("#EA580C", ((0, 2), (3, 4), (5, 7))),
            ("#DC2626", ((0, 2), (5, 7))),
        )
        margin = s * 0.10
        gw = (s - 2.0 * margin) / 7.0
        gh = (s - 2.0 * margin) / 5.0
        p.setPen(Qt.PenStyle.NoPen)
        for ri, (col, segs) in enumerate(rows):
            p.setBrush(QColor(col))
            y = margin + ri * gh
            for x0, x1 in segs:
                p.drawRect(QRectF(margin + x0 * gw, y, (x1 - x0) * gw, gh + 0.25))

    elif fam == "claude":
        # Anthropic / Claude: terracotta 8-spoke starburst
        pen = QPen(QColor("#D97757"), max(1.4, s * 0.115))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        r_in = s * 0.10
        r_out = s * 0.42
        for i in range(8):
            ang = math.radians(i * 45 + 11)
            r1 = r_out if i % 2 == 0 else r_out * 0.84
            p.drawLine(
                QPointF(c + r_in * math.cos(ang), c + r_in * math.sin(ang)),
                QPointF(c + r1 * math.cos(ang), c + r1 * math.sin(ang)),
            )

    elif fam == "gemini":
        # Google Gemini: 4-point blue-violet-cyan gradient star (ONLY for Gemini)
        grad = QLinearGradient(0.0, 0.0, s, s)
        grad.setColorAt(0.0, QColor("#4285F4"))
        grad.setColorAt(0.55, QColor("#A855F7"))
        grad.setColorAt(1.0, QColor("#06B6D4"))
        r = s * 0.44
        ir = s * 0.14
        path = QPainterPath()
        path.moveTo(c, c - r)
        path.quadTo(c + ir * 0.4, c - ir * 0.4, c + r, c)
        path.quadTo(c + ir * 0.4, c + ir * 0.4, c, c + r)
        path.quadTo(c - ir * 0.4, c + ir * 0.4, c - r, c)
        path.quadTo(c - ir * 0.4, c - ir * 0.4, c, c - r)
        path.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawPath(path)

    elif fam == "openai":
        # OpenAI: emerald interlocking 6-petal ring
        pen = QPen(QColor("#10A37F"), max(1.3, s * 0.10))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        r = s * 0.23
        for i in range(6):
            ang = math.radians(i * 60)
            cx = c + s * 0.15 * math.cos(ang)
            cy = c + s * 0.15 * math.sin(ang)
            p.drawEllipse(QPointF(cx, cy), r, r)

    elif fam == "muse":
        # Muse / Glimmer: warm amber-to-rose rounded prism with glowing core
        grad = QLinearGradient(0.0, 0.0, s, s)
        grad.setColorAt(0.0, QColor("#F59E0B"))
        grad.setColorAt(0.55, QColor("#F97316"))
        grad.setColorAt(1.0, QColor("#EC4899"))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawRoundedRect(QRectF(s * 0.12, s * 0.12, s * 0.76, s * 0.76), s * 0.24, s * 0.24)
        # Inner crisp twin-wave / M-arc
        pen = QPen(QColor("#FFFFFF"), max(1.3, s * 0.105))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        mpath = QPainterPath()
        mpath.moveTo(s * 0.28, s * 0.68)
        mpath.lineTo(s * 0.28, s * 0.34)
        mpath.lineTo(c, s * 0.56)
        mpath.lineTo(s * 0.72, s * 0.34)
        mpath.lineTo(s * 0.72, s * 0.68)
        p.drawPath(mpath)

    elif fam == "inkling":
        # Inkling: ocean-teal ink droplet / fountain nib
        grad = QLinearGradient(c, s * 0.08, c, s * 0.92)
        grad.setColorAt(0.0, QColor("#38BDF8"))
        grad.setColorAt(1.0, QColor("#0284C7"))
        drop = QPainterPath()
        drop.moveTo(c, s * 0.08)
        drop.cubicTo(s * 0.86, s * 0.46, s * 0.86, s * 0.90, c, s * 0.92)
        drop.cubicTo(s * 0.14, s * 0.90, s * 0.14, s * 0.46, c, s * 0.08)
        drop.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawPath(drop)
        # Nib slit & breather dot
        inner = QColor("#1D1F26" if is_dark else "#FFFFFF")
        p.setBrush(inner)
        p.drawEllipse(QPointF(c, s * 0.62), s * 0.095, s * 0.095)
        pen = QPen(inner, max(1.0, s * 0.075))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawLine(QPointF(c, s * 0.22), QPointF(c, s * 0.54))

    elif fam == "deepseek":
        # DeepSeek: royal blue wave crest badge
        grad = QLinearGradient(0.0, 0.0, s, s)
        grad.setColorAt(0.0, QColor("#3B82F6"))
        grad.setColorAt(1.0, QColor("#1D4ED8"))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawEllipse(QPointF(c, c), s * 0.43, s * 0.43)
        pen = QPen(QColor("#FFFFFF"), max(1.3, s * 0.10))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        wave = QPainterPath()
        wave.moveTo(s * 0.24, s * 0.56)
        wave.cubicTo(s * 0.38, s * 0.30, s * 0.60, s * 0.72, s * 0.76, s * 0.44)
        p.drawPath(wave)

    elif fam == "llama":
        # Meta / Llama: blue infinity loop
        pen = QPen(QColor("#0668E1"), max(1.4, s * 0.115))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        inf = QPainterPath()
        inf.moveTo(c, c)
        inf.cubicTo(s * 0.34, s * 0.20, s * 0.10, s * 0.26, s * 0.14, c)
        inf.cubicTo(s * 0.18, s * 0.76, s * 0.36, s * 0.74, c, c)
        inf.cubicTo(s * 0.64, s * 0.26, s * 0.82, s * 0.24, s * 0.86, c)
        inf.cubicTo(s * 0.90, s * 0.74, s * 0.66, s * 0.80, c, c)
        p.drawPath(inf)

    else:
        # Generic / custom endpoint: clean neutral AI chip icon (never Gemini star)
        col = QColor("#9CA3AF" if is_dark else "#64748B")
        pen = QPen(col, max(1.15, s * 0.085))
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(s * 0.24, s * 0.24, s * 0.52, s * 0.52), s * 0.10, s * 0.10)
        p.setBrush(col)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(s * 0.38, s * 0.38, s * 0.24, s * 0.24), s * 0.05, s * 0.05)
        p.setPen(pen)
        for offset in (0.38, 0.62):
            p.drawLine(QPointF(s * offset, s * 0.10), QPointF(s * offset, s * 0.23))
            p.drawLine(QPointF(s * offset, s * 0.77), QPointF(s * offset, s * 0.90))
            p.drawLine(QPointF(s * 0.10, s * offset), QPointF(s * 0.23, s * offset))
            p.drawLine(QPointF(s * 0.77, s * offset), QPointF(s * 0.90, s * offset))

    p.end()
    _MODEL_PIXMAP_CACHE[key] = pm
    return pm


def make_model_icon(
    model_name: str = "",
    model_id: str = "",
    provider_id: str = "",
    *,
    size: int = 15,
    is_dark: bool = True,
) -> QIcon:
    """Return a crisp 2x HiDPI brand/family QIcon for a model endpoint."""
    return QIcon(
        make_model_pixmap(
            model_name, model_id, provider_id, size=size, is_dark=is_dark
        )
    )


def make_sparkle_icon(color: str, size: int = 14) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    c = s * 0.5
    r = s * 0.42
    ir = s * 0.14
    path = QPainterPath()
    path.moveTo(c, c - r)
    path.quadTo(c + ir * 0.4, c - ir * 0.4, c + r, c)
    path.quadTo(c + ir * 0.4, c + ir * 0.4, c, c + r)
    path.quadTo(c - ir * 0.4, c + ir * 0.4, c - r, c)
    path.quadTo(c - ir * 0.4, c - ir * 0.4, c, c - r)
    path.closeSubpath()
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    p.drawPath(path)
    p.end()
    return QIcon(pm)


def make_pin_icon(color: str, *, filled: bool = False, size: int = 13) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    col = QColor(color)
    pen = QPen(col, 1.25)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    if filled:
        p.setBrush(col)
    # Minimal diagonal pushpin
    p.drawPolygon(
        [
            QPointF(s * 0.56, s * 0.16),
            QPointF(s * 0.84, s * 0.44),
            QPointF(s * 0.62, s * 0.66),
            QPointF(s * 0.34, s * 0.38),
        ]
    )
    p.drawLine(QPointF(s * 0.46, s * 0.54), QPointF(s * 0.18, s * 0.82))
    p.end()
    return QIcon(pm)


def make_pencil_icon(color: str, size: int = 13) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), 1.25)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.drawPolygon(
        [
            QPointF(s * 0.20, s * 0.80),
            QPointF(s * 0.27, s * 0.58),
            QPointF(s * 0.68, s * 0.17),
            QPointF(s * 0.83, s * 0.32),
            QPointF(s * 0.42, s * 0.73),
        ]
    )
    p.end()
    return QIcon(pm)


def make_trash_icon(color: str, size: int = 13) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), 1.25)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.drawLine(QPointF(s * 0.18, s * 0.29), QPointF(s * 0.82, s * 0.29))
    p.drawLine(QPointF(s * 0.39, s * 0.17), QPointF(s * 0.61, s * 0.17))
    p.drawRoundedRect(
        QRectF(s * 0.26, s * 0.30, s * 0.48, s * 0.54), 1.4, 1.4
    )
    p.end()
    return QIcon(pm)


def make_paperclip_icon(color: str, size: int = 14) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), 1.3)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    path = QPainterPath()
    path.moveTo(s * 0.62, s * 0.28)
    path.lineTo(s * 0.32, s * 0.58)
    path.quadTo(s * 0.18, s * 0.72, s * 0.32, s * 0.84)
    path.quadTo(s * 0.44, s * 0.94, s * 0.58, s * 0.80)
    path.lineTo(s * 0.84, s * 0.52)
    path.quadTo(s * 0.94, s * 0.40, s * 0.80, s * 0.26)
    path.quadTo(s * 0.68, s * 0.14, s * 0.54, s * 0.28)
    path.lineTo(s * 0.30, s * 0.52)
    p.drawPath(path)
    p.end()
    return QIcon(pm)


def make_folder_icon(color: str, size: int = 14) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), 1.25)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    path = QPainterPath()
    path.moveTo(s * 0.14, s * 0.30)
    path.lineTo(s * 0.14, s * 0.80)
    path.lineTo(s * 0.86, s * 0.80)
    path.lineTo(s * 0.86, s * 0.36)
    path.lineTo(s * 0.52, s * 0.36)
    path.lineTo(s * 0.42, s * 0.24)
    path.lineTo(s * 0.14, s * 0.24)
    path.closeSubpath()
    p.drawPath(path)
    p.end()
    return QIcon(pm)


def make_wave_icon(color: str, size: int = 14) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), 1.3)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    path = QPainterPath()
    path.moveTo(s * 0.12, s * 0.52)
    path.lineTo(s * 0.28, s * 0.52)
    path.lineTo(s * 0.40, s * 0.22)
    path.lineTo(s * 0.58, s * 0.82)
    path.lineTo(s * 0.72, s * 0.46)
    path.lineTo(s * 0.88, s * 0.46)
    p.drawPath(path)
    p.end()
    return QIcon(pm)


def make_target_icon(color: str, size: int = 14) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), 1.25)
    p.setPen(pen)
    p.drawEllipse(QPointF(s * 0.5, s * 0.5), s * 0.36, s * 0.36)
    p.drawEllipse(QPointF(s * 0.5, s * 0.5), s * 0.13, s * 0.13)
    p.end()
    return QIcon(pm)


# ---------------------------------------------------------------------------
# Base frameless floating popover container
# ---------------------------------------------------------------------------


class _FloatingPopover(QWidget):
    """Frameless rounded floating popup matching Antigravity's popover cards."""

    def __init__(self, pal: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pal = pal
        self.setObjectName("AgPopoverHost")
        self.setWindowFlags(
            Qt.WindowType.Popup
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAutoFillBackground(False)
        self.setStyleSheet(
            "QWidget#AgPopoverHost { background: transparent; border: none; }"
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.card = QFrame(self)
        self.card.setObjectName("AgPopoverCard")
        is_dark = bool(pal.get("is_dark", True))
        self._bg = str(
            pal.get("popup_bg", "#1D1F26" if is_dark else "#FFFFFF")
        )
        border = pal.get("border", "#30333F")
        self.card.setStyleSheet(
            f"QFrame#AgPopoverCard {{ background-color: {self._bg}; "
            f"border: 1px solid {border}; border-radius: 12px; }}"
        )
        outer.addWidget(self.card)

        self.body = QVBoxLayout(self.card)
        self.body.setContentsMargins(6, 6, 6, 6)
        self.body.setSpacing(2)

    def _add_divider(self) -> None:
        div = QFrame(self.card)
        div.setFixedHeight(1)
        div.setStyleSheet(
            f"background-color: {self._pal.get('hairline', '#23252E')}; border: none;"
        )
        self.body.addWidget(div)

    def _add_section_header(self, text: str) -> None:
        lbl = QLabel(text, self.card)
        lbl.setStyleSheet(
            f"background: transparent; color: {self._pal.get('muted', '#8E929E')}; "
            "font-size: 11px; font-weight: 600; padding: 4px 8px 3px 8px;"
        )
        self.body.addWidget(lbl)

    def show_anchored(
        self,
        anchor: QWidget,
        *,
        above: bool = True,
        min_width: int = 260,
        max_height: int = 380,
    ) -> None:
        self.setMinimumWidth(max(min_width, anchor.width()))
        self.adjustSize()
        sz = self.sizeHint()
        w = max(min_width, sz.width())
        h = min(max_height, sz.height())
        self.resize(w, h)

        top_left = anchor.mapToGlobal(QPoint(0, 0))
        x = top_left.x()
        y = top_left.y() - h - 6 if above else top_left.y() + anchor.height() + 6

        screen = QApplication.screenAt(top_left) or QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            x = max(avail.left() + 8, min(x, avail.right() - w - 8))
            if y < avail.top() + 8:
                y = top_left.y() + anchor.height() + 6
            elif y + h > avail.bottom() - 8:
                y = max(avail.top() + 8, top_left.y() - h - 6)
        self.move(x, y)
        self.show()
        self.raise_()


# ---------------------------------------------------------------------------
# 1. Model Picker Popover (Antigravity style)
# ---------------------------------------------------------------------------


class ModelPickerPopup(_FloatingPopover):
    model_selected = Signal(str)
    configure_requested = Signal()

    def __init__(
        self,
        models: list[ModelEndpoint],
        active_key: str,
        *,
        pal: dict[str, Any],
        lang: str = "en",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(pal, parent)
        ru = str(lang).lower().startswith("ru")
        fg = pal.get("text", "#ECEEF2")
        muted = pal.get("muted", "#8E929E")
        pill_bg = pal.get("pill_bg", "#23252E")
        accent = pal.get("accent", "#2E8BFF")

        self._add_section_header("Модель" if ru else "Model")

        scroll = QScrollArea(self.card)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet(
            f"QScrollArea {{ background: {self._bg}; border: none; }}"
        )
        scroll.viewport().setStyleSheet(f"background: {self._bg};")
        inner = QWidget(scroll)
        inner.setStyleSheet(f"background: {self._bg};")
        ilay = QVBoxLayout(inner)
        ilay.setContentsMargins(0, 0, 2, 0)
        ilay.setSpacing(2)

        for ep in models:
            is_active = ep.key == active_key
            row = QFrame(inner)
            row.setCursor(Qt.CursorShape.PointingHandCursor)
            row_bg = pill_bg if is_active else "transparent"
            row.setStyleSheet(
                f"QFrame {{ background: {row_bg}; border: none; border-radius: 8px; }} "
                f"QFrame:hover {{ background: {pill_bg}; }}"
            )
            rlay = QHBoxLayout(row)
            rlay.setContentsMargins(9, 6, 10, 6)
            rlay.setSpacing(8)

            ic_lbl = QLabel(row)
            ic_lbl.setFixedSize(16, 16)
            ic_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            ic_lbl.setPixmap(
                make_model_pixmap(
                    ep.model_name,
                    ep.model_id,
                    ep.provider_id,
                    size=16,
                    is_dark=bool(pal.get("is_dark", True)),
                )
            )
            ic_lbl.setStyleSheet("background: transparent; border: none;")
            rlay.addWidget(ic_lbl, 0)

            name_lbl = QLabel(ep.model_name, row)
            name_lbl.setStyleSheet(
                f"background: transparent; border: none; color: {fg}; "
                "font-size: 12px; font-weight: 600;"
            )
            rlay.addWidget(name_lbl, 0)

            meta_parts = [ep.provider_name]
            ctx = _fmt_ctx(ep.context_limit)
            if ctx:
                meta_parts.append(ctx)
            meta_lbl = QLabel(" · ".join(meta_parts), row)
            meta_lbl.setStyleSheet(
                f"background: transparent; border: none; color: {muted}; font-size: 11px;"
            )
            rlay.addWidget(meta_lbl, 1)

            chk = QLabel("✓" if is_active else "", row)
            chk.setStyleSheet(
                f"background: transparent; border: none; color: {accent}; "
                "font-size: 12px; font-weight: 700;"
            )
            rlay.addWidget(chk, 0)

            def _pick(event, key=ep.key):
                if event.button() == Qt.MouseButton.LeftButton:
                    self.model_selected.emit(key)
                    self.close()

            row.mousePressEvent = _pick  # type: ignore[method-assign]
            ilay.addWidget(row)

        if not models:
            empty = QLabel(
                "Нет настроенных моделей" if ru else "No models configured", inner
            )
            empty.setStyleSheet(
                f"background: transparent; color: {muted}; padding: 8px; font-size: 11.5px;"
            )
            ilay.addWidget(empty)

        ilay.addStretch(1)
        scroll.setWidget(inner)
        row_h = min(240, max(44, len(models) * 34 + 6))
        scroll.setFixedHeight(row_h)
        self.body.addWidget(scroll)

        self._add_divider()

        cfg_btn = QPushButton(
            "  Настроить JSON моделей…" if ru else "  Configure Models JSON…",
            self.card,
        )
        cfg_btn.setIconSize(QSize(13, 13))
        cfg_btn.setIcon(make_gear_icon(muted, 13))
        cfg_btn.setFlat(True)
        cfg_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cfg_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {muted}; "
            "text-align: left; padding: 6px 8px; border-radius: 7px; font-size: 11.5px; } "
            f"QPushButton:hover {{ background: {pill_bg}; color: {fg}; }}"
        )
        cfg_btn.clicked.connect(self._on_cfg)
        self.body.addWidget(cfg_btn)

    def _on_cfg(self) -> None:
        self.close()
        self.configure_requested.emit()


# ---------------------------------------------------------------------------
# 2. Thread Picker Popover (with inline Pin / Rename / Delete inside list)
# ---------------------------------------------------------------------------


class ThreadPickerPopup(_FloatingPopover):
    thread_selected = Signal(str)
    new_thread_requested = Signal()
    pin_toggled = Signal(str, bool)
    rename_requested = Signal(str)
    delete_requested = Signal(str)

    def __init__(
        self,
        threads: list[ChatThread],
        active_id: str,
        *,
        pal: dict[str, Any],
        lang: str = "en",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(pal, parent)
        self._ru = str(lang).lower().startswith("ru")
        fg = pal.get("text", "#ECEEF2")
        muted = pal.get("muted", "#8E929E")
        pill_bg = pal.get("pill_bg", "#23252E")
        accent = pal.get("accent", "#2E8BFF")
        err_col = pal.get("err_color", "#FF5A52")

        new_btn = QPushButton(
            "+  Новый диалог" if self._ru else "+  New Conversation", self.card
        )
        new_btn.setFlat(True)
        new_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        new_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {fg}; "
            "text-align: left; padding: 7px 9px; border-radius: 8px; "
            "font-size: 12px; font-weight: 600; } "
            f"QPushButton:hover {{ background: {pill_bg}; }}"
        )
        new_btn.clicked.connect(self._on_new)
        self.body.addWidget(new_btn)

        self._add_divider()

        scroll = QScrollArea(self.card)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet(
            f"QScrollArea {{ background: {self._bg}; border: none; }}"
        )
        scroll.viewport().setStyleSheet(f"background: {self._bg};")
        inner = QWidget(scroll)
        inner.setStyleSheet(f"background: {self._bg};")
        ilay = QVBoxLayout(inner)
        ilay.setContentsMargins(0, 2, 0, 2)
        ilay.setSpacing(2)

        pinned = [t for t in threads if t.pinned]
        recent = [t for t in threads if not t.pinned]

        def _add_group(title: str, items: list[ChatThread]) -> None:
            if not items:
                return
            if pinned:
                glbl = QLabel(title, inner)
                glbl.setStyleSheet(
                    f"background: transparent; color: {muted}; font-size: 10.5px; "
                    "font-weight: 600; padding: 4px 8px 2px 8px;"
                )
                ilay.addWidget(glbl)
            for t in items:
                is_cur = t.id == active_id
                row = QFrame(inner)
                row.setCursor(Qt.CursorShape.PointingHandCursor)
                row_bg = pill_bg if is_cur else "transparent"
                row.setStyleSheet(
                    f"QFrame {{ background: {row_bg}; border: none; border-radius: 8px; }} "
                    f"QFrame:hover {{ background: {pill_bg}; }}"
                )
                rlay = QHBoxLayout(row)
                rlay.setContentsMargins(8, 5, 6, 5)
                rlay.setSpacing(5)

                title_txt = t.title or "New Chat"
                if title_txt == "New Chat" and self._ru:
                    title_txt = "Новый диалог"
                tlbl = QLabel(title_txt, row)
                tlbl.setStyleSheet(
                    f"background: transparent; border: none; color: {fg}; "
                    f"font-size: 12px; font-weight: {'600' if is_cur else '400'};"
                )
                tlbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
                rlay.addWidget(tlbl, 1)

                age = _short_age(t.updated_at, ru=self._ru)
                if age:
                    albl = QLabel(age, row)
                    albl.setStyleSheet(
                        f"background: transparent; border: none; color: {muted}; "
                        "font-size: 10.5px; padding-right: 2px;"
                    )
                    rlay.addWidget(albl, 0)

                # Inline Pin / Rename / Delete action buttons (exact iconSize avoids scaling blur)
                btn_pin = QPushButton("", row)
                btn_pin.setFlat(True)
                btn_pin.setFixedSize(22, 22)
                btn_pin.setIconSize(QSize(13, 13))
                btn_pin.setCursor(Qt.CursorShape.PointingHandCursor)
                btn_pin.setIcon(
                    make_pin_icon(accent if t.pinned else muted, filled=t.pinned, size=13)
                )
                btn_pin.setToolTip(
                    ("Открепить" if t.pinned else "Закрепить")
                    if self._ru
                    else ("Unpin" if t.pinned else "Pin")
                )
                hov_bg = pal.get("hairline", "#2B2E37")
                icon_qss = (
                    "QPushButton { background: transparent; border: none; "
                    "border-radius: 5px; padding: 0px; } "
                    f"QPushButton:hover {{ background: {hov_bg}; }}"
                )
                btn_pin.setStyleSheet(icon_qss)
                btn_pin.clicked.connect(
                    lambda _=False, tid=t.id, want=not t.pinned: self._on_pin(tid, want)
                )
                rlay.addWidget(btn_pin, 0)

                btn_ren = QPushButton("", row)
                btn_ren.setFlat(True)
                btn_ren.setFixedSize(22, 22)
                btn_ren.setIconSize(QSize(13, 13))
                btn_ren.setCursor(Qt.CursorShape.PointingHandCursor)
                btn_ren.setIcon(make_pencil_icon(muted, 13))
                btn_ren.setToolTip("Переименовать" if self._ru else "Rename")
                btn_ren.setStyleSheet(icon_qss)
                btn_ren.clicked.connect(lambda _=False, tid=t.id: self._on_rename(tid))
                rlay.addWidget(btn_ren, 0)

                btn_del = QPushButton("", row)
                btn_del.setFlat(True)
                btn_del.setFixedSize(22, 22)
                btn_del.setIconSize(QSize(13, 13))
                btn_del.setCursor(Qt.CursorShape.PointingHandCursor)
                btn_del.setIcon(make_trash_icon(err_col, 13))
                btn_del.setToolTip("Удалить" if self._ru else "Delete")
                btn_del.setStyleSheet(icon_qss)
                btn_del.clicked.connect(lambda _=False, tid=t.id: self._on_delete(tid))
                rlay.addWidget(btn_del, 0)

                def _select(event, tid=t.id):
                    if event.button() == Qt.MouseButton.LeftButton:
                        self.thread_selected.emit(tid)
                        self.close()

                row.mousePressEvent = _select  # type: ignore[method-assign]
                ilay.addWidget(row)

        _add_group("Закреплённые" if self._ru else "Pinned", pinned)
        _add_group("Недавние" if self._ru else "Recent", recent)
        ilay.addStretch(1)
        scroll.setWidget(inner)
        est_h = len(threads) * 34 + (44 if pinned else 8)
        scroll.setFixedHeight(min(280, max(44, est_h)))
        self.body.addWidget(scroll)

    def _on_new(self) -> None:
        self.close()
        self.new_thread_requested.emit()

    def _on_pin(self, tid: str, pinned: bool) -> None:
        self.close()
        self.pin_toggled.emit(tid, pinned)

    def _on_rename(self, tid: str) -> None:
        self.close()
        self.rename_requested.emit(tid)

    def _on_delete(self, tid: str) -> None:
        self.close()
        self.delete_requested.emit(tid)


# ---------------------------------------------------------------------------
# 3. Add Context (+) Popover (Antigravity style)
# ---------------------------------------------------------------------------


class AddContextPopup(_FloatingPopover):
    action_selected = Signal(str)

    def __init__(
        self,
        *,
        pal: dict[str, Any],
        lang: str = "en",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(pal, parent)
        ru = str(lang).lower().startswith("ru")
        fg = pal.get("text", "#ECEEF2")
        muted = pal.get("muted", "#8E929E")
        pill_bg = pal.get("pill_bg", "#23252E")

        self._add_section_header("Добавить контекст" if ru else "Add Context")

        items = [
            ("files", make_paperclip_icon(fg, 14), "Файлы…" if ru else "Files"),
            ("folder", make_folder_icon(fg, 14), "Папка…" if ru else "Folder"),
            (
                "vna_s1p",
                make_wave_icon(fg, 14),
                "Измерение NanoVNA (.s1p)" if ru else "NanoVNA .s1p",
            ),
            (
                "active_project",
                make_target_icon(fg, 14),
                "Текущий проект" if ru else "Active Project",
            ),
        ]
        for action_key, icon, label in items:
            btn = QPushButton(f"  {label}", self.card)
            btn.setIconSize(QSize(14, 14))
            btn.setIcon(icon)
            btn.setFlat(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                f"QPushButton {{ background: transparent; border: none; color: {fg}; "
                "text-align: left; padding: 7px 10px; border-radius: 8px; "
                "font-size: 12px; font-weight: 500; } "
                f"QPushButton:hover {{ background: {pill_bg}; }}"
            )
            btn.clicked.connect(lambda _=False, k=action_key: self._pick(k))
            self.body.addWidget(btn)

        hint = QLabel(
            "Файлы .afb.json, .s1p, .maa, .stl, .csv"
            if ru
            else "Supports .afb.json, .s1p, .maa, .stl, .csv",
            self.card,
        )
        hint.setStyleSheet(
            f"background: transparent; color: {muted}; font-size: 10px; padding: 4px 10px 2px 10px;"
        )
        self.body.addWidget(hint)

    def _pick(self, action_key: str) -> None:
        self.close()
        self.action_selected.emit(action_key)


def make_context_ring_icon(
    ratio: float,
    track_color: str,
    fill_color: str,
    size: int = 13,
) -> QIcon:
    """Paint a crisp 2x HiDPI circular context-usage ring gauge."""
    dpr = 2
    px = size * dpr
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(float(dpr))
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pad = 2.0
    rect = QRectF(pad, pad, size - 2.0 * pad, size - 2.0 * pad)
    pen_bg = QPen(QColor(track_color), 1.8)
    pen_bg.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen_bg)
    p.drawEllipse(rect)

    frac = max(0.0, min(1.0, float(ratio)))
    if frac > 0.005:
        pen_fg = QPen(QColor(fill_color), 1.9)
        pen_fg.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen_fg)
        span = -int(round(frac * 360.0 * 16.0))
        p.drawArc(rect, 90 * 16, span)
    p.end()
    return QIcon(pm)


# ---------------------------------------------------------------------------
# 4. Inline Slash-Command Autocomplete Palette (OpenCode style)
# ---------------------------------------------------------------------------


class SlashCommandPalette(QFrame):
    """Non-focus-stealing inline slash-command menu anchored above the composer."""

    command_selected = Signal(str)

    def __init__(
        self,
        *,
        pal: dict[str, Any],
        lang: str = "en",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SlashCommandPalette")
        self._pal = pal
        self._ru = str(lang).lower().startswith("ru")
        self._commands: list[SlashCommandSpec] = []
        self._selected_idx: int = 0
        self._rows: list[QFrame] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(2)

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._inner = QWidget(self._scroll)
        self._lay = QVBoxLayout(self._inner)
        self._lay.setContentsMargins(0, 0, 2, 0)
        self._lay.setSpacing(1)
        self._scroll.setWidget(self._inner)
        outer.addWidget(self._scroll)

        self._apply_card_style()
        self.setVisible(False)

    def set_theme(self, pal: dict[str, Any], lang: str) -> None:
        self._pal = pal
        self._ru = str(lang).lower().startswith("ru")
        self._apply_card_style()
        if self._commands:
            self.set_commands(self._commands)

    def _apply_card_style(self) -> None:
        is_dark = bool(self._pal.get("is_dark", True))
        bg = str(self._pal.get("popup_bg", "#1D1F26" if is_dark else "#FFFFFF"))
        border = str(self._pal.get("border", "#30333F" if is_dark else "#D8DCE5"))
        self.setStyleSheet(
            f"QFrame#SlashCommandPalette {{ background-color: {bg}; "
            f"border: 1px solid {border}; border-radius: 12px; }}"
        )
        self._scroll.setStyleSheet(f"QScrollArea {{ background: {bg}; border: none; }}")
        self._scroll.viewport().setStyleSheet(f"background: {bg};")
        self._inner.setStyleSheet(f"background: {bg};")

    def set_commands(self, commands: list[SlashCommandSpec]) -> None:
        self._commands = list(commands)
        self._selected_idx = 0 if self._commands else -1
        self._rows.clear()
        while self._lay.count():
            item = self._lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        if not self._commands:
            self.setVisible(False)
            return

        fg = str(self._pal.get("text", "#ECEEF2"))
        muted = str(self._pal.get("muted", "#8E929E"))
        accent = str(self._pal.get("accent", "#2E8BFF"))
        last_cat = ""
        row_h = 0

        for spec in self._commands:
            if spec.category != last_cat:
                last_cat = spec.category
                if spec.category == "workflow":
                    hdr = QLabel(
                        "РЧ-рабочие процессы" if self._ru else "RF Workflows",
                        self._inner,
                    )
                    hdr.setStyleSheet(
                        f"background: transparent; color: {muted}; font-size: 10px; "
                        "font-weight: 700; padding: 6px 8px 2px 8px;"
                    )
                    self._lay.addWidget(hdr)
                    row_h += 22

            row = QFrame(self._inner)
            row.setCursor(Qt.CursorShape.PointingHandCursor)
            rlay = QHBoxLayout(row)
            rlay.setContentsMargins(9, 5, 9, 5)
            rlay.setSpacing(10)

            cmd_lbl = QLabel(spec.slash_name, row)
            cmd_color = accent if spec.category == "workflow" else fg
            cmd_lbl.setStyleSheet(
                f"background: transparent; border: none; color: {cmd_color}; "
                "font-size: 12px; font-weight: 600;"
            )
            rlay.addWidget(cmd_lbl, 0)

            desc_lbl = QLabel(spec.description(self._ru), row)
            desc_lbl.setStyleSheet(
                f"background: transparent; border: none; color: {muted}; font-size: 11.5px;"
            )
            desc_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            rlay.addWidget(desc_lbl, 1)

            def _click(event, name=spec.name):
                if event.button() == Qt.MouseButton.LeftButton:
                    self.command_selected.emit(name)

            row.mousePressEvent = _click  # type: ignore[method-assign]
            self._lay.addWidget(row)
            self._rows.append(row)
            row_h += 29

        self._scroll.setFixedHeight(min(248, max(34, row_h + 4)))
        self._refresh_selection_styles()
        self.setVisible(True)

    def _refresh_selection_styles(self) -> None:
        is_dark = bool(self._pal.get("is_dark", True))
        pill_bg = str(self._pal.get("pill_bg", "#23252E" if is_dark else "#EEF1F6"))
        for idx, row in enumerate(self._rows):
            bg = pill_bg if idx == self._selected_idx else "transparent"
            row.setStyleSheet(
                f"QFrame {{ background: {bg}; border: none; border-radius: 7px; }} "
                f"QFrame:hover {{ background: {pill_bg}; }}"
            )
        if 0 <= self._selected_idx < len(self._rows):
            self._scroll.ensureWidgetVisible(self._rows[self._selected_idx], 0, 8)

    def move_selection(self, delta: int) -> None:
        if not self._commands:
            return
        self._selected_idx = (self._selected_idx + int(delta)) % len(self._commands)
        self._refresh_selection_styles()

    def selected_command(self) -> SlashCommandSpec | None:
        if 0 <= self._selected_idx < len(self._commands):
            return self._commands[self._selected_idx]
        return None
