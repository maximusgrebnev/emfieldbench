"""FilterBench-style interactive antenna circuit schematic widget.

Renders antenna wires as clean horizontal schematic rails with inline
QPainter symbols for feed sources (``V1``) and lumped loads (``L``, ``C``,
``R``, ``RLC``, parallel ``LC`` trap, ``R+jX``, Laplace ``Z(s)``).

Interactions:
- Hover any component: accent halo, rich tooltip (wire, human position,
  pulse code, value, evaluated ``Z(f)``), and corner ``×`` delete button.
- Click a component: edit dialog signal (``source_edit_requested`` /
  ``load_edit_requested``).
- Click corner ``×`` or right-click → Delete: delete signal.
- Click an empty terminal tap (Start ``B0``, Center ``C0``, End ``E0``):
  context menu to attach a feed source, loading coil, capacitor, trap, or
  fixed ``R+jX`` impedance directly at that point.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QMenu, QSizePolicy, QToolTip, QWidget

from ..model.circuit import compute_circuit_markers, format_pulse_human
from ..model.elements import wire_real_dimensions
from .controls import polish_menu_popup
from .theme import DARK_PALETTE


@dataclass
class _CompHit:
    element_type: str  # "source" | "load"
    index: int
    wire_id: int
    rect: QRectF
    del_rect: QRectF
    marker: dict[str, Any]


@dataclass
class _TapHit:
    wire_id: int
    pulse: str
    center: QPointF
    rect: QRectF


_DOC_W = 540.0
_ROW_H = 104.0
_RAIL_X0 = 132.0
_RAIL_X1 = 486.0
_PAD_TOP = 18.0
_PAD_BOT = 18.0


class AntennaCircuitWidget(QWidget):
    """Interactive QPainter schematic editor for antenna feeds and loads."""

    MIN_ZOOM = 0.55
    MAX_ZOOM = 3.0

    source_edit_requested = Signal(int)
    source_delete_requested = Signal(int)
    load_edit_requested = Signal(int)
    load_delete_requested = Signal(int)
    add_element_requested = Signal(str, int, str)
    wire_selected = Signal(int)

    def __init__(
        self,
        *,
        palette: dict[str, Any] | None = None,
        lang: str = "en",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._pal = palette or DARK_PALETTE
        self._lang = lang if lang in ("en", "ru") else "en"
        self._doc_dict: dict[str, Any] | None = None
        self._freq_hz: float = 14.05e6
        self._show_all_wires: bool = False
        self._focus_wire_id: int | None = None
        self._markers: list[dict[str, Any]] = []
        self._visible_wires: list[dict[str, Any]] = []
        self._comp_hits: list[_CompHit] = []
        self._tap_hits: list[_TapHit] = []

        self._zoom = 1.0
        self._target_zoom = 1.0
        self._fit_mode: str = "all"  # "all" | "width"
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0
        self._zoom_timer = QTimer(self)
        self._zoom_timer.setInterval(16)
        self._zoom_timer.timeout.connect(self._step_zoom)

        self._hover_comp: _CompHit | None = None
        self._hover_del: _CompHit | None = None
        self._hover_tap: _TapHit | None = None
        self._press_pos: QPointF | None = None
        self._dragging: bool = False
        self._drag_start_pos: QPointF | None = None
        self._drag_start_pan: tuple[float, float] = (0.0, 0.0)

        self.setMinimumHeight(180)
        self.setMouseTracking(True)
        self.setAutoFillBackground(False)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, False)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    # -- public API ------------------------------------------------------
    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.update()

    def set_language(self, lang: str) -> None:
        self._lang = lang if lang in ("en", "ru") else "en"
        self._rebuild_layout()
        self.update()

    def set_show_all_wires(self, show_all: bool) -> None:
        self._show_all_wires = bool(show_all)
        self._rebuild_layout(auto_fit=True)
        self.update()

    def set_focus_wire(self, wire_id: int | None) -> None:
        self._focus_wire_id = int(wire_id) if wire_id is not None else None
        self._rebuild_layout()
        self.update()

    def set_document(
        self, doc_or_dict: Any | None, *, freq_hz: float | None = None
    ) -> None:
        if doc_or_dict is None:
            self._doc_dict = None
        elif hasattr(doc_or_dict, "to_dict"):
            self._doc_dict = doc_or_dict.to_dict()
        else:
            self._doc_dict = dict(doc_or_dict)
        if freq_hz is not None and freq_hz > 0.0:
            self._freq_hz = float(freq_hz)
        elif self._doc_dict is not None:
            self._freq_hz = float(
                (self._doc_dict.get("meta") or {}).get("freq_hz", 14.05e6)
            )
        self._hover_comp = None
        self._hover_del = None
        self._hover_tap = None
        self._dragging = False
        self._drag_start_pos = None
        self._rebuild_layout(auto_fit=True)
        self.update()

    def fit_all(self, *, animate: bool = True) -> None:
        self._fit_mode = "all"
        self._pan_x = 0.0
        self._pan_y = 0.0
        self.set_zoom(1.0, animate=animate)

    def fit_width(self, *, animate: bool = True) -> None:
        self._fit_mode = "width"
        self._pan_x = 0.0
        self._pan_y = 0.0
        self.set_zoom(1.0, animate=animate)

    def reset_zoom(self, *, animate: bool = True) -> None:
        self.fit_all(animate=animate)

    def scroll_by(self, dx: float, dy: float) -> None:
        self._pan_x += float(dx)
        self._pan_y += float(dy)
        self._clamp_pan()
        self.update()

    def view_state(self) -> dict[str, Any]:
        m = self._compute_metrics()
        return {
            "fit_mode": self._fit_mode,
            "zoom": float(self._zoom),
            "pan_x": float(self._pan_x),
            "pan_y": float(self._pan_y),
            "scale": float(m["scale"]),
            "can_scroll_x": bool(m["can_scroll_x"]),
            "can_scroll_y": bool(m["can_scroll_y"]),
            "content_w": float(m["content_w"]),
            "content_h": float(m["content_h"]),
            "avail_w": float(m["avail_w"]),
            "avail_h": float(m["avail_h"]),
        }

    def set_zoom(self, value: float, *, animate: bool = True) -> None:
        clamped = max(self.MIN_ZOOM, min(self.MAX_ZOOM, float(value)))
        self._target_zoom = clamped
        if not animate or abs(clamped - self._zoom) < 1e-4:
            self._zoom_timer.stop()
            self._zoom = clamped
            self._clamp_pan()
            self.update()
            return
        if not self._zoom_timer.isActive():
            self._zoom_timer.start()

    def _step_zoom(self) -> None:
        diff = self._target_zoom - self._zoom
        if abs(diff) < 0.002:
            self._zoom = self._target_zoom
            self._zoom_timer.stop()
        else:
            self._zoom += diff * 0.28
        self._clamp_pan()
        self.update()

    # -- programmatic test helpers ---------------------------------------
    def hit_items(self) -> dict[str, list[Any]]:
        return {
            "components": list(self._comp_hits),
            "taps": list(self._tap_hits),
            "visible_wires": [int(w["id"]) for w in self._visible_wires],
        }

    def click_component(self, element_type: str, index: int) -> bool:
        for ch in self._comp_hits:
            if ch.element_type == element_type and ch.index == index:
                if element_type == "source":
                    self.source_edit_requested.emit(index)
                else:
                    self.load_edit_requested.emit(index)
                return True
        return False

    def click_tap(
        self, wire_id: int, pulse: str, preset_kind: str = "coil"
    ) -> bool:
        for th in self._tap_hits:
            if th.wire_id == wire_id and th.pulse == pulse:
                self.add_element_requested.emit(preset_kind, wire_id, pulse)
                return True
        return False

    # -- layout & geometry -----------------------------------------------
    def _doc_height(self) -> float:
        n = max(1, len(self._visible_wires))
        return _PAD_TOP + _PAD_BOT + n * _ROW_H

    def _compute_metrics(self) -> dict[str, float | bool]:
        dh = self._doc_height()
        pad_x, pad_y = 8.0, 8.0
        hint_h = 18.0
        avail_w_full = max(40.0, self.width() - 2.0 * pad_x)
        avail_h = max(40.0, self.height() - 2.0 * pad_y - hint_h)

        def _calc(aw: float) -> tuple[float, float, float]:
            if self._fit_mode == "width":
                base_fit = min(aw / _DOC_W, 1.35)
            else:
                base_fit = min(aw / _DOC_W, avail_h / max(1.0, dh), 1.35)
            sc = base_fit * self._zoom
            return sc, _DOC_W * sc, dh * sc

        scale, content_w, content_h = _calc(avail_w_full)
        can_scroll_y = content_h > avail_h + 0.5
        avail_w = max(40.0, avail_w_full - (10.0 if can_scroll_y else 0.0))
        if can_scroll_y:
            scale, content_w, content_h = _calc(avail_w)
            can_scroll_y = content_h > avail_h + 0.5
        can_scroll_x = content_w > avail_w + 0.5
        return {
            "pad_x": pad_x,
            "pad_y": pad_y,
            "avail_w": avail_w,
            "avail_h": avail_h,
            "scale": scale,
            "content_w": content_w,
            "content_h": content_h,
            "can_scroll_x": can_scroll_x,
            "can_scroll_y": can_scroll_y,
        }

    def _clamp_pan(self) -> None:
        m = self._compute_metrics()
        if bool(m["can_scroll_x"]):
            max_px = float(m["content_w"]) - float(m["avail_w"])
            self._pan_x = max(-max_px, min(0.0, self._pan_x))
        else:
            self._pan_x = 0.0
        if bool(m["can_scroll_y"]):
            max_py = float(m["content_h"]) - float(m["avail_h"])
            self._pan_y = max(-max_py, min(0.0, self._pan_y))
        else:
            self._pan_y = 0.0

    def _compute_transform(self) -> tuple[float, float, float]:
        m = self._compute_metrics()
        pad_x = float(m["pad_x"])
        pad_y = float(m["pad_y"])
        avail_w = float(m["avail_w"])
        avail_h = float(m["avail_h"])
        content_w = float(m["content_w"])
        content_h = float(m["content_h"])
        scale = float(m["scale"])
        if bool(m["can_scroll_x"]):
            max_px = content_w - avail_w
            px = max(-max_px, min(0.0, self._pan_x))
            tx = pad_x + px
        else:
            tx = pad_x + (avail_w - content_w) * 0.5
        if bool(m["can_scroll_y"]):
            max_py = content_h - avail_h
            py = max(-max_py, min(0.0, self._pan_y))
            ty = pad_y + py
        else:
            ty = pad_y + (avail_h - content_h) * 0.5
        return (scale, tx, ty)

    def _widget_to_doc(self, pos: QPointF) -> tuple[float, float]:
        scale, tx, ty = self._compute_transform()
        if scale <= 1e-9:
            return (0.0, 0.0)
        return ((pos.x() - tx) / scale, (pos.y() - ty) / scale)

    def _rebuild_layout(self, *, auto_fit: bool = False) -> None:
        self._comp_hits.clear()
        self._tap_hits.clear()
        self._visible_wires.clear()
        self._markers.clear()

        if not self._doc_dict:
            return
        ants = self._doc_dict.get("antennas") or []
        if not ants:
            return
        ant = ants[0]
        all_wires = list(ant.get("wires") or [])
        if not all_wires:
            return

        self._markers = compute_circuit_markers(
            self._doc_dict, freq_hz=self._freq_hz, lang=self._lang
        )
        active_ids = {int(m["wire_id"]) for m in self._markers}
        if self._focus_wire_id is not None:
            active_ids.add(int(self._focus_wire_id))

        if self._show_all_wires or len(all_wires) <= 8:
            self._visible_wires = all_wires
        else:
            picked = [w for w in all_wires if int(w["id"]) in active_ids]
            self._visible_wires = picked if picked else all_wires[:1]

        if auto_fit:
            self._fit_mode = "width" if len(self._visible_wires) >= 4 else "all"
            self._pan_x = 0.0
            self._pan_y = 0.0
            self._zoom_timer.stop()
            self._zoom = 1.0
            self._target_zoom = 1.0

        by_wire: dict[int, list[dict[str, Any]]] = {}
        for m in self._markers:
            by_wire.setdefault(int(m["wire_id"]), []).append(m)

        rail_len = _RAIL_X1 - _RAIL_X0
        for row_i, w in enumerate(self._visible_wires):
            wid = int(w["id"])
            cy = _PAD_TOP + (row_i + 0.5) * _ROW_H
            w_markers = sorted(
                by_wire.get(wid, []),
                key=lambda m: (float(m["t_frac"]), 0 if m["element_type"] == "source" else 1),
            )
            # Compute horizontal positions and spread co-located elements cleanly
            xs = [
                _RAIL_X0 + 36.0 + max(0.0, min(1.0, float(m["t_frac"]))) * (rail_len - 72.0)
                for m in w_markers
            ]
            min_gap = 78.0
            for pass_i in range(4):
                for j in range(1, len(xs)):
                    if xs[j] - xs[j - 1] < min_gap:
                        push = 0.5 * (min_gap - (xs[j] - xs[j - 1]))
                        xs[j - 1] = max(_RAIL_X0 + 34.0, xs[j - 1] - push)
                        xs[j] = min(_RAIL_X1 - 34.0, xs[j] + push)
                _ = pass_i

            occupied_pulses = {str(m["pulse"]) for m in w_markers}
            for m, cx in zip(w_markers, xs, strict=True):
                sym = str(m["symbol_kind"])
                half_w = 34.0 if sym in ("trap", "rlc", "rjx", "laplace") else 28.0
                top_h = 38.0
                bot_h = 32.0
                rect = QRectF(cx - half_w, cy - top_h, 2.0 * half_w, top_h + bot_h)
                del_rect = QRectF(rect.right() - 15.0, rect.top() + 1.0, 14.0, 14.0)
                self._comp_hits.append(
                    _CompHit(
                        element_type=str(m["element_type"]),
                        index=int(m["index"]),
                        wire_id=wid,
                        rect=rect,
                        del_rect=del_rect,
                        marker=m,
                    )
                )

            # Empty tap targets at Start (B0), Center (C0), End (E0)
            tap_defs = (
                ("B0", _RAIL_X0 + 22.0),
                ("C0", 0.5 * (_RAIL_X0 + _RAIL_X1)),
                ("E0", _RAIL_X1 - 22.0),
            )
            for pulse, tx in tap_defs:
                if pulse in occupied_pulses:
                    continue
                if any(abs(tx - cx) < 30.0 for cx in xs):
                    continue
                self._tap_hits.append(
                    _TapHit(
                        wire_id=wid,
                        pulse=pulse,
                        center=QPointF(tx, cy),
                        rect=QRectF(tx - 14.0, cy - 14.0, 28.0, 28.0),
                    )
                )
        self._clamp_pan()

    # -- mouse & wheel events --------------------------------------------
    def _hit_test(
        self, dx: float, dy: float
    ) -> tuple[_CompHit | None, _CompHit | None, _TapHit | None]:
        pt = QPointF(dx, dy)
        for ch in reversed(self._comp_hits):
            if ch.rect.contains(pt):
                if ch is self._hover_comp and ch.del_rect.contains(pt):
                    return (ch, ch, None)
                return (ch, None, None)
        for th in self._tap_hits:
            if th.rect.contains(pt):
                return (None, None, th)
        return (None, None, None)

    def _component_tooltip(self, ch: _CompHit) -> str:
        m = ch.marker
        ru = self._lang == "ru"
        if ch.element_type == "source":
            kind_s = "Источник питания" if ru else "Feed Source"
        else:
            kind_s = "Сосредоточенная нагрузка" if ru else "Lumped Load"
        w_lbl = "Провод" if ru else "Wire"
        lines = [
            f"{m['refdes']} — {kind_s}",
            f"{w_lbl} #{m['wire_id']} · {m['pos_human']} ({m['pulse']})",
            f"{m['value_str']}" + (f"  ·  Z = {m['z_str']}" if m.get("z_str") else ""),
            "Клик: изменить · ×: удалить" if ru else "Click: edit · ×: remove",
        ]
        return "\n".join(lines)

    def mouseMoveEvent(self, event) -> None:
        m = self._compute_metrics()
        scrollable = bool(m["can_scroll_x"]) or bool(m["can_scroll_y"])
        if self._drag_start_pos is not None and (
            event.buttons()
            & (Qt.MouseButton.LeftButton | Qt.MouseButton.MiddleButton)
        ):
            delta = event.position() - self._drag_start_pos
            moved_far = (delta.x() ** 2 + delta.y() ** 2) > 25.0
            is_mid = bool(event.buttons() & Qt.MouseButton.MiddleButton)
            if scrollable and (self._dragging or is_mid or moved_far):
                self._dragging = True
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                QToolTip.hideText()
                self._pan_x = self._drag_start_pan[0] + float(delta.x())
                self._pan_y = self._drag_start_pan[1] + float(delta.y())
                self._clamp_pan()
                self.update()
                event.accept()
                return

        dx, dy = self._widget_to_doc(event.position())
        hc, hd, ht = self._hit_test(dx, dy)
        changed = (
            (hc is not self._hover_comp)
            or (hd is not self._hover_del)
            or (ht is not self._hover_tap)
        )
        self._hover_comp, self._hover_del, self._hover_tap = hc, hd, ht
        if hc is not None or ht is not None:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        elif scrollable:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
        if changed:
            if hd is not None:
                tip = "Удалить элемент" if self._lang == "ru" else "Remove element"
                QToolTip.showText(event.globalPosition().toPoint(), tip, self)
            elif hc is not None:
                QToolTip.showText(
                    event.globalPosition().toPoint(),
                    self._component_tooltip(hc),
                    self,
                )
            elif ht is not None:
                ru = self._lang == "ru"
                pos_h = format_pulse_human(ht.pulse, lang=self._lang)
                tip = (
                    f"Добавить на провод #{ht.wire_id} · {pos_h} ({ht.pulse})"
                    if ru
                    else f"Attach element on Wire #{ht.wire_id} · {pos_h} ({ht.pulse})"
                )
                QToolTip.showText(event.globalPosition().toPoint(), tip, self)
            else:
                QToolTip.hideText()
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover_comp = None
        self._hover_del = None
        self._hover_tap = None
        self._dragging = False
        self._drag_start_pos = None
        self.setCursor(Qt.CursorShape.ArrowCursor)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.RightButton,
            Qt.MouseButton.MiddleButton,
        ):
            self._press_pos = event.position()
        if event.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.MiddleButton,
        ):
            self._drag_start_pos = event.position()
            self._drag_start_pan = (self._pan_x, self._pan_y)
            self._dragging = False
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        was_dragging = self._dragging
        self._dragging = False
        self._drag_start_pos = None
        if was_dragging:
            self._press_pos = None
            m = self._compute_metrics()
            scrollable = bool(m["can_scroll_x"]) or bool(m["can_scroll_y"])
            self.setCursor(
                Qt.CursorShape.OpenHandCursor
                if scrollable
                else Qt.CursorShape.ArrowCursor
            )
            event.accept()
            return
        if self._press_pos is None:
            super().mouseReleaseEvent(event)
            return
        delta = event.position() - self._press_pos
        self._press_pos = None
        if (delta.x() ** 2 + delta.y() ** 2) > 36.0:
            super().mouseReleaseEvent(event)
            return
        dx, dy = self._widget_to_doc(event.position())
        hc, hd, ht = self._hit_test(dx, dy)
        gpos = event.globalPosition().toPoint()

        if event.button() == Qt.MouseButton.RightButton:
            if hc is not None:
                self._show_component_menu(hc, gpos)
                event.accept()
                return
            if ht is not None:
                self._show_tap_menu(ht.wire_id, ht.pulse, gpos)
                event.accept()
                return
            super().mouseReleaseEvent(event)
            return

        if event.button() == Qt.MouseButton.LeftButton:
            if hd is not None:
                if hd.element_type == "source":
                    self.source_delete_requested.emit(hd.index)
                else:
                    self.load_delete_requested.emit(hd.index)
                event.accept()
                return
            if hc is not None:
                self.wire_selected.emit(hc.wire_id)
                if hc.element_type == "source":
                    self.source_edit_requested.emit(hc.index)
                else:
                    self.load_edit_requested.emit(hc.index)
                event.accept()
                return
            if ht is not None:
                self.wire_selected.emit(ht.wire_id)
                self._show_tap_menu(ht.wire_id, ht.pulse, gpos)
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def _show_component_menu(self, ch: _CompHit, gpos) -> None:
        ru = self._lang == "ru"
        menu = polish_menu_popup(QMenu(self))
        act_edit = menu.addAction(
            f"Изменить {ch.marker['refdes']}…"
            if ru
            else f"Edit {ch.marker['refdes']}…"
        )
        act_del = menu.addAction(
            f"Удалить {ch.marker['refdes']}"
            if ru
            else f"Delete {ch.marker['refdes']}"
        )
        chosen = menu.exec(gpos)
        if chosen is act_edit:
            if ch.element_type == "source":
                self.source_edit_requested.emit(ch.index)
            else:
                self.load_edit_requested.emit(ch.index)
        elif chosen is act_del:
            if ch.element_type == "source":
                self.source_delete_requested.emit(ch.index)
            else:
                self.load_delete_requested.emit(ch.index)

    def _show_tap_menu(self, wire_id: int, pulse: str, gpos) -> None:
        ru = self._lang == "ru"
        menu = polish_menu_popup(QMenu(self))
        pos_h = format_pulse_human(pulse, lang=self._lang)
        hdr = menu.addAction(
            f"Провод #{wire_id} · {pos_h} ({pulse})"
            if ru
            else f"Wire #{wire_id} · {pos_h} ({pulse})"
        )
        hdr.setEnabled(False)
        menu.addSeparator()
        items = (
            ("source", "Источник питания (~)…" if ru else "+ Feed Source (~)…"),
            ("coil", "Катушка индуктивности (L)…" if ru else "+ Loading Coil (L)…"),
            ("cap", "Посл. конденсатор (C)…" if ru else "+ Series Capacitor (C)…"),
            ("trap", "Паралл. LC-трап…" if ru else "+ Parallel LC Trap…"),
            ("rjx", "Фикс. импеданс (R+jX)…" if ru else "+ Fixed Impedance (R+jX)…"),
        )
        act_map = {menu.addAction(label): code for code, label in items}
        chosen = menu.exec(gpos)
        if chosen in act_map:
            self.add_element_requested.emit(act_map[chosen], int(wire_id), pulse)

    def event(self, ev) -> bool:
        if (
            ev.type() == QEvent.Type.NativeGesture
            and getattr(ev, "gestureType", None)
            and ev.gestureType() == Qt.NativeGestureType.ZoomNativeGesture
        ):
                scale_delta = max(-0.12, min(0.12, float(ev.value()) * 0.45))
                self.set_zoom(self._target_zoom * (1.0 + scale_delta), animate=False)
                ev.accept()
                return True
        return super().event(ev)

    def wheelEvent(self, event) -> None:
        m = self._compute_metrics()
        can_x = bool(m["can_scroll_x"])
        can_y = bool(m["can_scroll_y"])
        mods = event.modifiers()
        ctrl_or_meta = bool(
            mods
            & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)
        )
        px = event.pixelDelta()
        ang = event.angleDelta()
        if not ctrl_or_meta and (can_x or can_y):
            if px.x() != 0 or px.y() != 0:
                dx = float(px.x())
                dy = float(px.y())
            else:
                dx = float(ang.x()) * 0.45
                dy = float(ang.y()) * 0.45
            if (
                (mods & Qt.KeyboardModifier.ShiftModifier)
                and can_x
                and dx == 0.0
                and dy != 0.0
            ):
                dx, dy = dy, 0.0
            self.scroll_by(dx, dy)
            event.accept()
            return

        px_y = px.y()
        ang_y = ang.y()
        if px_y != 0:
            step = max(-0.08, min(0.08, px_y * 0.0014))
            self.set_zoom(self._target_zoom * math.exp(step), animate=True)
        elif ang_y != 0:
            step = max(-0.08, min(0.08, (ang_y / 120.0) * 0.055))
            self.set_zoom(self._target_zoom * math.exp(step), animate=True)
        event.accept()

    # -- painting --------------------------------------------------------
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        pal = self._pal
        is_dark = bool(pal.get("is_dark", True))
        bg = QColor(pal.get("plot_bg", "#14161D"))
        border = QColor(pal.get("border", "#2B303A"))
        outer_rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(border, 1.0))
        p.setBrush(QBrush(bg))
        p.drawRoundedRect(outer_rect, 8.0, 8.0)

        inner_path = QPainterPath()
        inner_path.addRoundedRect(outer_rect.adjusted(0.5, 0.5, -0.5, -0.5), 7.5, 7.5)
        p.save()
        p.setClipPath(inner_path)

        if not self._visible_wires:
            p.setPen(QColor(pal.get("muted", "#8E96A8")))
            f = QFont(self.font())
            f.setPointSize(11)
            p.setFont(f)
            msg = (
                "Нет проводов для схемы (3D-поверхность питается через ребро RWG)."
                if self._lang == "ru"
                else "No wire rails to draw (3D surface uses an RWG edge feed)."
            )
            p.drawText(
                self.rect().adjusted(16, 12, -16, -12),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                msg,
            )
            p.restore()
            p.end()
            return

        metrics = self._compute_metrics()
        scale, tx, ty = self._compute_transform()
        p.save()
        clip_rect = QRectF(
            2.0, 2.0, max(1.0, self.width() - 4.0), max(1.0, self.height() - 20.0)
        )
        p.setClipRect(clip_rect, Qt.ClipOperation.IntersectClip)
        p.translate(tx, ty)
        p.scale(scale, scale)

        wire_col = QColor(pal.get("text", "#ECEFF5") if is_dark else "#2B303A")
        wire_pen = QPen(
            wire_col,
            2.0,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        inst = bool(pal.get("instrument_mode", False))
        muted_col = QColor(pal.get("muted", "#8E96A8"))
        card_bg = QColor(pal.get("card_bg", "#1D202A"))
        accent_col = QColor(pal.get("accent", "#3B82F6"))
        if inst:
            src_col = QColor("#FF5E1A")
            ld_col = QColor("#FFD166")
            trap_col = QColor("#FF9E1B")
        else:
            src_col = QColor("#FF375F" if is_dark else "#E11D48")
            ld_col = QColor("#30D158" if is_dark else "#059669")
            trap_col = QColor("#FF9F0A" if is_dark else "#D97706")

        f_ref = QFont("Menlo", 8.5, QFont.Weight.Bold)
        f_val = QFont("Menlo", 8.5, QFont.Weight.DemiBold)
        f_sub = QFont("Helvetica", 7.8)
        f_id = QFont("Menlo", 9.0, QFont.Weight.Bold)

        umode = str((self._doc_dict.get("meta") or {}).get("unit_mode", "m"))
        ru = self._lang == "ru"
        all_wires = ((self._doc_dict.get("antennas") or [{}])[0]).get("wires") or []

        # Build rail backgrounds & wires
        for row_i, w in enumerate(self._visible_wires):
            wid = int(w["id"])
            cy = _PAD_TOP + (row_i + 0.5) * _ROW_H
            # Subtle lane tint
            lane = QRectF(8.0, cy - _ROW_H * 0.44, _DOC_W - 16.0, _ROW_H * 0.88)
            lane_bg = QColor(card_bg)
            lane_bg.setAlpha(150 if is_dark else 190)
            p.setBrush(QBrush(lane_bg))
            p.setPen(QPen(border, 0.8))
            p.drawRoundedRect(lane, 8.0, 8.0)

            # Left wire badge (#ID, length, segs)
            info = wire_real_dimensions(
                w, unit_mode=umode, freq_hz=self._freq_hz
            )
            u_m = "м" if ru else "m"
            seg_s = "сег." if ru else "seg"
            p.setPen(QColor(pal.get("text", "#ECEFF5")))
            p.setFont(f_id)
            p.drawText(
                QRectF(18.0, cy - 18.0, 102.0, 16.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"{'Пр.' if ru else 'Wire'} #{wid}",
            )
            p.setPen(muted_col)
            p.setFont(f_sub)
            p.drawText(
                QRectF(18.0, cy + 1.0, 104.0, 15.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"{info['length_m']:.2f} {u_m} · {int(w.get('seg', 1))} {seg_s}",
            )

            # Conductor rail line
            p.setPen(wire_pen)
            p.drawLine(QPointF(_RAIL_X0, cy), QPointF(_RAIL_X1, cy))

            # Start / End terminal dots & subtle captions
            p.setBrush(QBrush(card_bg))
            p.setPen(QPen(wire_col, 1.8))
            p.drawEllipse(QPointF(_RAIL_X0, cy), 4.0, 4.0)
            p.drawEllipse(QPointF(_RAIL_X1, cy), 4.0, 4.0)
            p.setPen(muted_col)
            p.setFont(f_sub)
            p.drawText(
                QRectF(_RAIL_X0 - 16.0, cy + 20.0, 62.0, 13.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                "Нач." if ru else "Start",
            )
            p.drawText(
                QRectF(_RAIL_X1 - 46.0, cy + 20.0, 62.0, 13.0),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                "Кон." if ru else "End",
            )

        # Empty interactive tap points (+ rings)
        for th in self._tap_hits:
            hovered = th is self._hover_tap
            r_tap = 7.5 if hovered else 5.0
            fill_c = QColor(accent_col)
            fill_c.setAlpha(45 if hovered else 0)
            p.setBrush(QBrush(fill_c))
            p.setPen(
                QPen(
                    accent_col if hovered else muted_col,
                    1.6 if hovered else 1.1,
                    Qt.PenStyle.SolidLine if hovered else Qt.PenStyle.DashLine,
                )
            )
            p.drawEllipse(th.center, r_tap, r_tap)
            if hovered:
                p.setPen(QPen(accent_col, 1.6))
                cx_t, cy_t = th.center.x(), th.center.y()
                p.drawLine(QPointF(cx_t - 3.5, cy_t), QPointF(cx_t + 3.5, cy_t))
                p.drawLine(QPointF(cx_t, cy_t - 3.5), QPointF(cx_t, cy_t + 3.5))
            else:
                p.setPen(QPen(muted_col, 1.0))
                cx_t, cy_t = th.center.x(), th.center.y()
                p.drawLine(QPointF(cx_t - 2.3, cy_t), QPointF(cx_t + 2.3, cy_t))
                p.drawLine(QPointF(cx_t, cy_t - 2.3), QPointF(cx_t, cy_t + 2.3))

        # Components (inline FilterBench-style symbols)
        for ch in self._comp_hits:
            m = ch.marker
            cx = ch.rect.center().x()
            # Rail Y for this row
            cy = ch.rect.top() + 38.0
            sym = str(m["symbol_kind"])
            is_hov = ch is self._hover_comp

            # Clear the conductor behind the symbol
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(card_bg))
            clear_hw = 28.0 if sym in ("trap", "rlc", "rjx", "laplace") else 21.0
            p.drawRect(QRectF(cx - clear_hw, cy - 16.0, 2.0 * clear_hw, 32.0))

            if is_hov:
                halo = QColor(accent_col)
                halo.setAlpha(30)
                p.setBrush(QBrush(halo))
                p.setPen(QPen(accent_col, 1.3, Qt.PenStyle.DashLine))
                p.drawRoundedRect(ch.rect, 6.0, 6.0)

            p.setBrush(Qt.BrushStyle.NoBrush)
            if sym == "source":
                p.setBrush(QBrush(bg))
                p.setPen(QPen(src_col, 2.2))
                p.drawEllipse(QPointF(cx, cy), 14.0, 14.0)
                p.setBrush(Qt.BrushStyle.NoBrush)
                path = QPainterPath()
                path.moveTo(cx - 7.5, cy)
                path.quadTo(cx - 3.7, cy - 7.5, cx, cy)
                path.quadTo(cx + 3.7, cy + 7.5, cx + 7.5, cy)
                p.drawPath(path)
                lbl_col = src_col
            elif sym == "inductor":
                p.setPen(QPen(ld_col, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                n_loops = 4
                sp = 40.0
                step = sp / n_loops
                for k in range(n_loops):
                    rx = cx - sp * 0.5 + k * step
                    p.drawArc(QRectF(rx, cy - step * 0.55, step, step * 1.1), 0, 180 * 16)
                lbl_col = ld_col
            elif sym == "capacitor":
                gap = 4.5
                p.setPen(wire_pen)
                p.drawLine(QPointF(cx - clear_hw, cy), QPointF(cx - gap, cy))
                p.drawLine(QPointF(cx + gap, cy), QPointF(cx + clear_hw, cy))
                p.setPen(QPen(ld_col, 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(cx - gap, cy - 12.0), QPointF(cx - gap, cy + 12.0))
                p.drawLine(QPointF(cx + gap, cy - 12.0), QPointF(cx + gap, cy + 12.0))
                lbl_col = ld_col
            elif sym == "resistor":
                p.setPen(
                    QPen(
                        ld_col,
                        2.0,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                        Qt.PenJoinStyle.RoundJoin,
                    )
                )
                path = QPainterPath()
                sp = 38.0
                path.moveTo(cx - sp * 0.5, cy)
                n_zig = 6
                dx = sp / (n_zig + 1)
                for k in range(1, n_zig + 1):
                    path.lineTo(cx - sp * 0.5 + k * dx, cy + (-6.5 if k % 2 else 6.5))
                path.lineTo(cx + sp * 0.5, cy)
                p.drawPath(path)
                lbl_col = ld_col
            elif sym == "trap":
                # Parallel LC tank: L on upper rail, C on lower rail
                p.setPen(wire_pen)
                lx, rx = cx - 26.0, cx + 26.0
                p.drawLine(QPointF(lx, cy - 11.0), QPointF(lx, cy + 11.0))
                p.drawLine(QPointF(rx, cy - 11.0), QPointF(rx, cy + 11.0))
                # Junction dots
                p.setBrush(QBrush(wire_col))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(QPointF(lx, cy), 2.8, 2.8)
                p.drawEllipse(QPointF(rx, cy), 2.8, 2.8)
                p.setBrush(Qt.BrushStyle.NoBrush)
                # Top inductor
                p.setPen(QPen(trap_col, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                for k in range(4):
                    p.drawArc(QRectF(cx - 18.0 + k * 9.0, cy - 16.0, 9.0, 10.0), 0, 180 * 16)
                p.drawLine(QPointF(lx, cy - 11.0), QPointF(cx - 18.0, cy - 11.0))
                p.drawLine(QPointF(cx + 18.0, cy - 11.0), QPointF(rx, cy - 11.0))
                # Bottom capacitor
                p.setPen(wire_pen)
                p.drawLine(QPointF(lx, cy + 11.0), QPointF(cx - 3.5, cy + 11.0))
                p.drawLine(QPointF(cx + 3.5, cy + 11.0), QPointF(rx, cy + 11.0))
                p.setPen(QPen(trap_col, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(cx - 3.5, cy + 4.5), QPointF(cx - 3.5, cy + 17.5))
                p.drawLine(QPointF(cx + 3.5, cy + 4.5), QPointF(cx + 3.5, cy + 17.5))
                lbl_col = trap_col
            else:
                # rlc / rjx / laplace rounded impedance box
                box_c = trap_col if sym == "laplace" else ld_col
                p.setBrush(QBrush(bg))
                p.setPen(QPen(box_c, 1.9))
                p.drawRoundedRect(QRectF(cx - 24.0, cy - 12.0, 48.0, 24.0), 5.0, 5.0)
                p.setPen(box_c)
                p.setFont(QFont("Menlo", 7.8, QFont.Weight.Bold))
                inner = {"rlc": "RLC", "rjx": "R+jX", "laplace": "Z(s)"}.get(sym, "Z")
                p.drawText(
                    QRectF(cx - 24.0, cy - 12.0, 48.0, 24.0),
                    Qt.AlignmentFlag.AlignCenter,
                    inner,
                )
                lbl_col = box_c

            # Value label above, refdes badge below
            p.setPen(QColor(pal.get("text", "#ECEFF5")))
            p.setFont(f_val)
            val_y = cy - 35.0 if sym == "trap" else cy - 31.0
            p.drawText(
                QRectF(cx - 48.0, val_y, 96.0, 15.0),
                Qt.AlignmentFlag.AlignCenter,
                str(m["value_str"]),
            )
            p.setPen(lbl_col)
            p.setFont(f_ref)
            ref_y = cy + 18.0 if sym == "trap" else cy + 15.0
            p.drawText(
                QRectF(cx - 40.0, ref_y, 80.0, 14.0),
                Qt.AlignmentFlag.AlignCenter,
                str(m["refdes"]),
            )

            # Hover corner delete × button
            if is_hov:
                del_hot = ch is self._hover_del
                del_hex = str(pal.get("err_color", "#FF5714")) if inst else "#FF453A"
                hot_fg = str(pal.get("accent_fg", "#070401")) if inst else "#FFFFFF"
                p.setBrush(QBrush(QColor(del_hex) if del_hot else card_bg))
                p.setPen(QPen(QColor(del_hex), 1.2))
                p.drawEllipse(ch.del_rect)
                p.setPen(
                    QPen(
                        QColor(hot_fg if del_hot else del_hex),
                        1.5,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                    )
                )
                dc = ch.del_rect.center()
                p.drawLine(QPointF(dc.x() - 2.8, dc.y() - 2.8), QPointF(dc.x() + 2.8, dc.y() + 2.8))
                p.drawLine(QPointF(dc.x() + 2.8, dc.y() - 2.8), QPointF(dc.x() - 2.8, dc.y() + 2.8))

        p.restore()

        # Subtle overlay scrollbar thumbs when content overflows
        sb_col = QColor(muted_col)
        sb_col.setAlpha(115 if is_dark else 105)
        avail_w_m = float(metrics["avail_w"])
        avail_h_m = float(metrics["avail_h"])
        content_w_m = float(metrics["content_w"])
        content_h_m = float(metrics["content_h"])
        if bool(metrics["can_scroll_y"]):
            track_top = 8.0
            track_h = max(24.0, self.height() - 28.0)
            max_py = max(1.0, content_h_m - avail_h_m)
            frac = max(0.0, min(1.0, -self._pan_y / max_py))
            thumb_h = max(22.0, track_h * (avail_h_m / max(content_h_m, 1.0)))
            thumb_y = track_top + frac * (track_h - thumb_h)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(sb_col))
            p.drawRoundedRect(
                QRectF(self.width() - 8.5, thumb_y, 4.5, thumb_h), 2.25, 2.25
            )
        if bool(metrics["can_scroll_x"]):
            track_left = 8.0
            track_w = max(24.0, self.width() - (22.0 if metrics["can_scroll_y"] else 16.0))
            max_px = max(1.0, content_w_m - avail_w_m)
            frac_x = max(0.0, min(1.0, -self._pan_x / max_px))
            thumb_w = max(24.0, track_w * (avail_w_m / max(content_w_m, 1.0)))
            thumb_x = track_left + frac_x * (track_w - thumb_w)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(sb_col))
            p.drawRoundedRect(
                QRectF(thumb_x, self.height() - 23.0, thumb_w, 4.5), 2.25, 2.25
            )

        # Subtle bottom hint strip
        p.setPen(muted_col)
        p.setFont(QFont("Helvetica", 8.0))
        hidden_n = max(0, len(all_wires) - len(self._visible_wires))
        scrollable = bool(metrics["can_scroll_x"]) or bool(metrics["can_scroll_y"])
        if ru:
            h_txt = "Клик по элементу: правка · + на проводе: добавить · ПКМ: меню"
            if scrollable:
                h_txt = "Прокрутка / перетаскивание · " + h_txt
            if hidden_n > 0:
                h_txt = f"Скрыто {hidden_n} пустых пр. · " + h_txt
        else:
            h_txt = "Click symbol: edit · Click + tap: attach · Right-click: menu"
            if scrollable:
                h_txt = "Scroll / drag: pan · " + h_txt
            if hidden_n > 0:
                h_txt = f"{hidden_n} idle wires hidden · " + h_txt
        elided = p.fontMetrics().elidedText(
            h_txt, Qt.TextElideMode.ElideRight, max(40, self.width() - 16)
        )
        p.drawText(
            QRectF(8, self.height() - 18, self.width() - 16, 15),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            elided,
        )
        p.restore()
        p.end()


__all__ = ["AntennaCircuitWidget"]
