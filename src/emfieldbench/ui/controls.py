"""Custom modern desktop PySide6 controls for EMFieldBench.

Provides:
- :class:`ToggleSwitch`: modern pill toggle switch (``QCheckBox`` subclass)
- :class:`CleanComboBox`: ``QComboBox`` with clean macOS rounded popup
- :class:`ToastNotification`: transient auto-hiding notification pill
- :func:`disable_wheel_scroll`: prevent accidental wheel changes on inputs
- Vector icon generators for Undo, Redo, Settings gear, and Docs book

Adapted from FilterBench ``ui/controls.py`` (Apache-2.0).
"""
from __future__ import annotations

import contextlib
import math
from typing import Any

from PySide6.QtCore import (
    QEvent,
    QItemSelectionModel,
    QObject,
    QPointF,
    QRectF,
    QSize,
    Qt,
    QTimer,
)
from PySide6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QFontMetrics,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QRegion,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDial,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListView,
    QMenu,
    QMenuBar,
    QSizePolicy,
    QSlider,
    QSplitter,
    QSplitterHandle,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionComboBox,
    QStyleOptionViewItem,
    QStylePainter,
    QWidget,
)

from .theme import DARK_PALETTE


def _theme_colors(pal: dict[str, Any]) -> dict[str, str]:
    is_dark = bool(pal.get("is_dark", True))
    return {
        "accent": pal.get("accent", "#0A84FF"),
        "accent_hover": pal.get("accent_hover", "#409CFF"),
        "text": pal.get("text", "#F5F5F7"),
        "muted": pal.get("muted", "#9898A2"),
        "track_off": "#434652" if is_dark else "#C6CAD3",
        "track_off_hover": "#545867" if is_dark else "#B0B6C2",
        "knob": "#FFFFFF",
    }


class ToggleSwitch(QCheckBox):
    """Modern pill toggle switch (100% QCheckBox API compatible)."""

    def __init__(
        self,
        text: str = "",
        parent: QWidget | None = None,
        *,
        palette: dict[str, Any] | None = None,
        compact: bool = True,
    ):
        super().__init__(text, parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._hovered = False
        self._track_w = 30 if compact else 38
        self._track_h = 17 if compact else 22
        self.setCursor(Qt.PointingHandCursor)
        self.setMouseTracking(True)
        self.setSizePolicy(
            QSizePolicy.Fixed if not text else QSizePolicy.Minimum,
            QSizePolicy.Fixed,
        )

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        fm = QFontMetrics(self.font())
        txt = self.text().replace("&&", "&")
        h = max(self._track_h + 6, fm.height() + 4)
        if not txt:
            return QSize(self._track_w + 2, h)
        return QSize(self._track_w + 8 + fm.horizontalAdvance(txt) + 4, h)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return self.sizeHint()

    def hitButton(self, pos) -> bool:  # noqa: N802
        return self.rect().contains(pos)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        c = _theme_colors(self._pal)
        inst = bool(self._pal.get("instrument_mode", False))
        enabled = self.isEnabled()
        checked = self.isChecked()
        tw, th = float(self._track_w), float(self._track_h)
        y0 = (self.height() - th) / 2.0
        x0 = 1.0
        track_rect = QRectF(x0, y0, tw, th)
        radius = 2.0 if inst else (th / 2.0)

        if checked:
            bg_col = QColor(
                c["accent_hover"] if (self._hovered and enabled)
                else c["accent"]
            )
        elif inst:
            bg_col = QColor("#2C1A05" if (self._hovered and enabled) else "#1E1103")
        else:
            bg_col = QColor(
                c["track_off_hover"] if (self._hovered and enabled)
                else c["track_off"]
            )
        if not enabled:
            bg_col.setAlpha(110)

        if inst:
            bd_col = c["accent"] if checked else self._pal.get("border", "#5A360B")
            p.setPen(QPen(QColor(bd_col), 1.0))
        else:
            p.setPen(Qt.NoPen)
        p.setBrush(bg_col)
        p.drawRoundedRect(track_rect, radius, radius)

        margin = 2.5 if inst else 2.0
        knob_d = th - 2.0 * margin
        knob_x = (x0 + tw - margin - knob_d) if checked else (x0 + margin)
        knob_y = y0 + margin

        if inst:
            knob_col = QColor("#070401" if checked else self._pal.get("text", "#FFB81C"))
            if not enabled:
                knob_col.setAlpha(140)
            p.setPen(Qt.NoPen)
            p.setBrush(knob_col)
            p.drawRect(QRectF(knob_x, knob_y, knob_d, knob_d))
        else:
            p.setBrush(QColor(0, 0, 0, 42 if enabled else 20))
            p.drawEllipse(QRectF(knob_x, knob_y + 0.8, knob_d, knob_d))

            knob_col = QColor(c["knob"])
            if not enabled:
                knob_col.setAlpha(190)
            p.setBrush(knob_col)
            p.drawEllipse(QRectF(knob_x, knob_y, knob_d, knob_d))

        txt = self.text().replace("&&", "&")
        if txt:
            p.setFont(self.font())
            p.setPen(QColor(c["text"] if enabled else c["muted"]))
            tx = int(x0 + tw + 8)
            p.drawText(
                QRectF(tx, 0, max(0.0, self.width() - tx), self.height()),
                Qt.AlignVCenter | Qt.AlignLeft,
                txt,
            )
        p.end()


def polish_combo_popup(combo: QComboBox,
                       min_width: int | None = None) -> None:
    """Eliminate macOS black corner artifacts behind rounded popups."""
    view = combo.view()
    view.setObjectName("ComboPopupList")
    view.setFrameShape(view.Shape.NoFrame)
    if min_width is not None:
        view.setMinimumWidth(min_width)
    popup = view.window()
    if popup is not None and popup is not combo.window():
        _polish_combo_container(popup)


def _polish_combo_container(popup: QWidget) -> None:
    """Strip opaque square macOS frame from a QComboBox popup container."""
    popup.setObjectName("ComboPopupContainer")
    if not getattr(popup, "_emfb_popup_polished", False):
        popup._emfb_popup_polished = True
        popup.setWindowFlags(
            popup.windowFlags()
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        popup.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        popup.setAutoFillBackground(False)
    popup.setStyleSheet(
        "QFrame#ComboPopupContainer {"
        "  background: transparent; border: none;"
        "}"
    )


def _recolor_icon_pixmap(pm: QPixmap, color: QColor) -> QPixmap:
    out = QPixmap(pm.size())
    out.setDevicePixelRatio(pm.devicePixelRatio())
    out.fill(Qt.GlobalColor.transparent)
    p = QPainter(out)
    p.drawPixmap(0, 0, pm)
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
    p.fillRect(out.rect(), color)
    p.end()
    return out


def _tint_standard_menu_icons(
    menu: QMenu,
    fg_hex: str,
    sel_fg_hex: str,
    dis_fg_hex: str,
) -> None:
    """Ensure monochrome/standard Qt context-menu icons match the active Light/Dark theme."""
    if not fg_hex:
        return
    key = (fg_hex, sel_fg_hex, dis_fg_hex)
    fg_c = QColor(fg_hex)
    sel_c = QColor(sel_fg_hex or "#FFFFFF")
    dis_c = QColor(dis_fg_hex or fg_hex)
    for act in menu.actions():
        if act.isSeparator():
            continue
        base_ic = getattr(act, "_emfb_orig_icon", None)
        if base_ic is None:
            ic = act.icon()
            if ic.isNull():
                continue
            if not (ic.isMask() or bool(ic.name())):
                continue
            base_ic = QIcon(ic)
            act._emfb_orig_icon = base_ic
        if getattr(act, "_emfb_icon_theme_key", None) == key:
            continue
        pm = base_ic.pixmap(QSize(16, 16))
        if pm.isNull():
            continue
        tinted = QIcon()
        tinted.addPixmap(_recolor_icon_pixmap(pm, fg_c), QIcon.Mode.Normal, QIcon.State.Off)
        tinted.addPixmap(_recolor_icon_pixmap(pm, fg_c), QIcon.Mode.Normal, QIcon.State.On)
        tinted.addPixmap(_recolor_icon_pixmap(pm, sel_c), QIcon.Mode.Active, QIcon.State.Off)
        tinted.addPixmap(_recolor_icon_pixmap(pm, sel_c), QIcon.Mode.Active, QIcon.State.On)
        tinted.addPixmap(_recolor_icon_pixmap(pm, dis_c), QIcon.Mode.Disabled, QIcon.State.Off)
        act.setIcon(tinted)
        act._emfb_icon_theme_key = key


def set_global_menu_qss(
    qss: str,
    *,
    fg: str = "",
    sel_fg: str = "#FFFFFF",
    dis_fg: str = "",
    app: QApplication | None = None,
) -> None:
    """Persist the active theme's QMenu stylesheet and icon colors on ``QApplication``."""
    target_app = app or QApplication.instance()
    if target_app is None:
        return
    target_app._emfb_menu_qss = str(qss or "")
    target_app._emfb_menu_icon_colors = (str(fg or ""), str(sel_fg or "#FFFFFF"), str(dis_fg or ""))
    for tl in target_app.topLevelWidgets():
        if isinstance(tl, QMenu) and not isinstance(tl.parent(), QMenuBar):
            polish_menu_popup(tl)


def sync_app_theme_palette(
    pal: dict[str, Any],
    app: QApplication | None = None,
) -> None:
    """Sync QApplication's QPalette and Qt6 colorScheme hint with the active Light/Dark theme."""
    target_app = app or QApplication.instance()
    if target_app is None:
        return
    is_dark = bool(pal.get("is_dark", True))
    hints = target_app.styleHints() if hasattr(target_app, "styleHints") else None
    if hints is not None and hasattr(hints, "setColorScheme") and hasattr(Qt, "ColorScheme"):
        with contextlib.suppress(Exception):
            hints.setColorScheme(Qt.ColorScheme.Dark if is_dark else Qt.ColorScheme.Light)
    from .theme import _blend_hex

    popup_bg = str(pal.get("popup_bg", pal["card_bg"]))
    sel_bg = QColor(
        _blend_hex(
            str(pal["accent"]),
            str(pal.get("card_bg", pal["window_bg"])) if is_dark else popup_bg,
            0.42 if is_dark else 0.24,
        )
    )
    sel_fg = QColor(str(pal["text"]))
    win_bg = QColor(str(pal["window_bg"]))
    base_bg = QColor(str(pal.get("input_bg", popup_bg)))
    txt_fg = QColor(str(pal["text"]))
    qpal = target_app.palette()
    for grp in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        qpal.setColor(grp, QPalette.ColorRole.Window, win_bg)
        qpal.setColor(grp, QPalette.ColorRole.WindowText, txt_fg)
        qpal.setColor(grp, QPalette.ColorRole.Base, base_bg)
        qpal.setColor(grp, QPalette.ColorRole.Text, txt_fg)
        btn_bg = QColor(str(pal.get("pill_bg", base_bg.name())))
        qpal.setColor(grp, QPalette.ColorRole.Button, btn_bg)
        qpal.setColor(grp, QPalette.ColorRole.ButtonText, txt_fg)
        qpal.setColor(grp, QPalette.ColorRole.Highlight, sel_bg)
        qpal.setColor(grp, QPalette.ColorRole.HighlightedText, sel_fg)
    target_app.setPalette(qpal)


def polish_menu_popup(menu: QMenu) -> QMenu:
    """Remove opaque square corners and prevent parent CSS from blanking QMenu popups."""
    if not getattr(menu, "_emfb_popup_polished", False):
        menu._emfb_popup_polished = True
        menu.setWindowFlags(
            menu.windowFlags()
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        menu.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        menu.setAutoFillBackground(False)
    app = QApplication.instance()
    if app is not None and not getattr(menu, "_emfb_custom_menu_qss", False):
        menu_qss = getattr(app, "_emfb_menu_qss", "")
        if menu_qss and menu.styleSheet() != menu_qss:
            menu.setStyleSheet(menu_qss)
        ic_cols = getattr(app, "_emfb_menu_icon_colors", None)
        if isinstance(ic_cols, tuple) and len(ic_cols) == 3:
            _tint_standard_menu_icons(menu, ic_cols[0], ic_cols[1], ic_cols[2])
    return menu


def polish_tooltip_widget(tip: QWidget) -> None:
    """Remove macOS outer black frame and bloated default margin on QTipLabel."""
    if not getattr(tip, "_emfb_popup_polished", False):
        tip._emfb_popup_polished = True
        if not tip.isVisible():
            tip.setWindowFlags(
                Qt.WindowType.ToolTip
                | Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.NoDropShadowWindowHint
                | Qt.WindowType.BypassGraphicsProxyWidget
            )
        tip.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        tip.setAutoFillBackground(False)
    if hasattr(tip, "margin") and hasattr(tip, "setMargin") and tip.margin() != 0:
        tip.setMargin(0)
    if not tip.mask().isEmpty():
        tip.clearMask()


class GlobalPopupPolishFilter(QObject):
    """App-wide event filter eliminating macOS opaque corner/frame artifacts
    on ``QToolTip`` (``QTipLabel``), ``QMenu``, and ``QComboBox`` popups."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._polishing: set[int] = set()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        etype = event.type()
        if etype not in (
            QEvent.Type.Polish,
            QEvent.Type.Show,
            QEvent.Type.Resize,
            QEvent.Type.LayoutRequest,
        ):
            return False
        if not isinstance(obj, QWidget):
            return False
        oid = id(obj)
        if oid in self._polishing:
            return False
        cls_name = obj.metaObject().className()
        if cls_name == "QTipLabel":
            self._polishing.add(oid)
            try:
                was_margin = (
                    obj.margin() if hasattr(obj, "margin") else 0
                )
                polish_tooltip_widget(obj)
                if etype in (
                    QEvent.Type.Show,
                    QEvent.Type.Resize,
                    QEvent.Type.LayoutRequest,
                ):
                    hint = obj.sizeHint()
                    if (
                        hint.isValid()
                        and (
                            was_margin != 0
                            or obj.width() != hint.width()
                            or obj.height() != hint.height()
                        )
                    ):
                        obj.resize(hint)
                        if not obj.mask().isEmpty():
                            obj.clearMask()
            finally:
                self._polishing.discard(oid)
            return False
        if etype in (QEvent.Type.Polish, QEvent.Type.Show):
            if isinstance(obj, QMenu):
                if not isinstance(obj.parent(), QMenuBar):
                    self._polishing.add(oid)
                    try:
                        polish_menu_popup(obj)
                    finally:
                        self._polishing.discard(oid)
            elif etype == QEvent.Type.Polish and cls_name == "QComboBoxPrivateContainer":
                self._polishing.add(oid)
                try:
                    _polish_combo_container(obj)
                finally:
                    self._polishing.discard(oid)
        return False


def install_global_popup_polish(
    app: QApplication | None = None,
) -> GlobalPopupPolishFilter | None:
    """Install the idempotent app-wide popup polish filter on ``QApplication``."""
    target_app = app or QApplication.instance()
    if target_app is None:
        return None
    existing = getattr(target_app, "_global_popup_polish_filter", None)
    if isinstance(existing, GlobalPopupPolishFilter):
        return existing
    flt = GlobalPopupPolishFilter(target_app)
    target_app.installEventFilter(flt)
    target_app._global_popup_polish_filter = flt
    return flt


_NO_WHEEL_WIDGET_TYPES = (QAbstractSpinBox, QComboBox, QSlider, QDial)


def _is_no_wheel_target(obj: QObject) -> bool:
    """Return True if ``obj`` is an input field (or its inner line-edit)."""
    if getattr(obj, "_allow_wheel_scrub", False):
        return False
    if isinstance(obj, _NO_WHEEL_WIDGET_TYPES):
        return True
    if isinstance(obj, QLineEdit):
        parent = obj.parent()
        if isinstance(parent, (QAbstractSpinBox, QComboBox)):
            return True
    return False


class NoWheelEventFilter(QObject):
    """Ignore wheel/trackpad scroll on input fields so panels scroll."""

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.Wheel:
            event.ignore()
            return True
        return False


class GlobalNoWheelEventFilter(QObject):
    """App-wide wheel guard blocking scroll-to-change on ALL input fields.

    Blocks ``QEvent.Type.Wheel`` on every ``QAbstractSpinBox`` (``QSpinBox``,
    ``QDoubleSpinBox``, ``QDateTimeEdit``), ``QComboBox``, ``QSlider``,
    ``QDial``, and their internal ``QLineEdit`` — whether hovered, focused, or
    dynamically created — while forwarding the wheel event to ancestor
    containers so enclosing scroll areas still scroll smoothly.
    """

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._forwarding = False

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if (
            not self._forwarding
            and event.type() == QEvent.Type.Wheel
            and isinstance(obj, QWidget)
            and _is_no_wheel_target(obj)
        ):
            event.ignore()
            self._forwarding = True
            try:
                parent = obj.parentWidget()
                while parent is not None and not event.isAccepted():
                    if not _is_no_wheel_target(parent):
                        QApplication.sendEvent(parent, event)
                        if event.isAccepted():
                            break
                    parent = parent.parentWidget()
            finally:
                self._forwarding = False
            return True
        return False


def install_global_no_wheel_guard(
    app: QApplication | None = None,
) -> GlobalNoWheelEventFilter | None:
    """Install the idempotent app-wide wheel guard on ``QApplication``."""
    target_app = app or QApplication.instance()
    if target_app is None:
        return None
    existing = getattr(target_app, "_global_no_wheel_filter", None)
    if isinstance(existing, GlobalNoWheelEventFilter):
        return existing
    flt = GlobalNoWheelEventFilter(target_app)
    target_app.installEventFilter(flt)
    target_app._global_no_wheel_filter = flt
    return flt


def disable_wheel_scroll(root: QWidget) -> None:
    """Prevent accidental wheel changes on spinboxes, combos, and sliders."""
    install_global_no_wheel_guard()
    flt = getattr(root, "_no_wheel_filter", None)
    if flt is None:
        flt = NoWheelEventFilter(root)
        root._no_wheel_filter = flt

    targets: list[QWidget] = []
    if isinstance(root, _NO_WHEEL_WIDGET_TYPES):
        targets.append(root)
    for cls in _NO_WHEEL_WIDGET_TYPES:
        targets.extend(root.findChildren(cls))

    seen: set[int] = set()
    for w in targets:
        wid = id(w)
        if wid in seen or getattr(w, "_no_wheel_installed", False):
            continue
        seen.add(wid)
        w.setFocusPolicy(Qt.StrongFocus)
        w.installEventFilter(flt)
        w._no_wheel_installed = True
        le = w.lineEdit() if hasattr(w, "lineEdit") else None
        if le is not None and not getattr(le, "_no_wheel_installed", False):
            le.installEventFilter(flt)
            le._no_wheel_installed = True


class _CleanComboDelegate(QStyledItemDelegate):
    """Paints ``CleanComboBox`` popup items with a left ``✓`` checkmark on the
    currently/last selected row, optional icons (e.g. colormap swatches), and
    clean non-highlighted group headers / disabled items."""

    _GROUP_HEADER_ROLE = Qt.ItemDataRole.UserRole + 11

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        combo: QComboBox | None = None,
    ) -> None:
        super().__init__(parent)
        self._combo = combo

    @classmethod
    def _is_group_header(cls, index) -> bool:
        flags = index.flags()
        if (flags & Qt.ItemFlag.ItemIsEnabled) or (
            flags & Qt.ItemFlag.ItemIsSelectable
        ):
            return False
        if bool(index.data(cls._GROUP_HEADER_ROLE)):
            return True
        txt = str(index.data(Qt.ItemDataRole.DisplayRole) or "").strip()
        return index.data(Qt.ItemDataRole.UserRole) is None and txt.startswith("──")

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:  # noqa: N802
        sz = super().sizeHint(option, index)
        is_hdr = self._is_group_header(index)
        w = sz.width() if is_hdr else sz.width() + 20
        return QSize(w, max(sz.height(), 26 if is_hdr else 28))

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        is_enabled = bool(opt.state & QStyle.StateFlag.State_Enabled) and bool(
            index.flags() & Qt.ItemFlag.ItemIsEnabled
        )
        is_hdr = self._is_group_header(index)
        if not is_enabled:
            opt.state &= ~(
                QStyle.StateFlag.State_Selected | QStyle.StateFlag.State_MouseOver
            )
        elif not is_hdr:
            opt.state &= ~QStyle.StateFlag.State_MouseOver

        style = opt.widget.style() if opt.widget is not None else QApplication.style()
        painter.save()
        if style is not None:
            style.drawPrimitive(
                QStyle.PrimitiveElement.PE_PanelItemViewItem,
                opt,
                painter,
                opt.widget,
            )

        is_hi = is_enabled and bool(opt.state & QStyle.StateFlag.State_Selected)
        if is_hi:
            fg = opt.palette.color(
                QPalette.ColorGroup.Active, QPalette.ColorRole.HighlightedText
            )
        elif not is_enabled:
            fg = QColor(
                opt.palette.color(
                    QPalette.ColorGroup.Active, QPalette.ColorRole.Text
                )
            )
            fg.setAlphaF(0.42)
        else:
            fg = opt.palette.color(
                QPalette.ColorGroup.Active, QPalette.ColorRole.Text
            )

        if is_hdr:
            hdr_font = QFont(opt.font)
            hdr_font.setBold(True)
            hdr_fg_role = index.data(Qt.ItemDataRole.ForegroundRole)
            hdr_fg = hdr_fg_role.color() if hasattr(hdr_fg_role, "color") else fg
            painter.setFont(hdr_font)
            painter.setPen(hdr_fg)
            painter.drawText(
                opt.rect.adjusted(10, 0, -10, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                opt.text,
            )
            painter.restore()
            return

        is_current = (
            self._combo is not None and index.row() == self._combo.currentIndex()
        )
        if is_current:
            chk_font = QFont(opt.font)
            chk_font.setBold(True)
            chk_col = (
                fg
                if (is_hi or not is_enabled)
                else opt.palette.color(
                    QPalette.ColorGroup.Active, QPalette.ColorRole.Highlight
                )
            )
            painter.setFont(chk_font)
            painter.setPen(chk_col)
            painter.drawText(
                QRectF(opt.rect.left() + 8, opt.rect.top(), 16, opt.rect.height()),
                Qt.AlignmentFlag.AlignCenter,
                "✓",
            )

        left = opt.rect.left() + 28
        if not opt.icon.isNull():
            icon_sz = (
                self._combo.iconSize()
                if (self._combo is not None and self._combo.iconSize().isValid())
                else opt.decorationSize
            )
            icon_w = max(icon_sz.width(), 12)
            icon_h = max(icon_sz.height(), 12)
            icon_y = opt.rect.top() + (opt.rect.height() - icon_h) // 2
            mode = (
                QIcon.Mode.Active
                if is_hi
                else (QIcon.Mode.Normal if is_enabled else QIcon.Mode.Disabled)
            )
            opt.icon.paint(
                painter,
                int(left),
                int(icon_y),
                int(icon_w),
                int(icon_h),
                Qt.AlignmentFlag.AlignCenter,
                mode,
            )
            left += icon_w + 6

        painter.setFont(opt.font)
        painter.setPen(fg)
        painter.drawText(
            opt.rect.adjusted(int(left - opt.rect.left()), 0, -10, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            opt.text,
        )
        painter.restore()


class _PopupHoverSyncFilter(QObject):
    """Keep exactly one popup row selected under the cursor while scrolling."""

    def __init__(self, combo: QComboBox) -> None:
        super().__init__(combo)
        self._combo = combo
        view = combo.view()
        if view is not None:
            sb = view.verticalScrollBar()
            if sb is not None:
                sb.valueChanged.connect(lambda _v: self.sync_hover_to_cursor())

    def sync_hover_to_cursor(self) -> None:
        view = self._combo.view()
        if view is None or not view.isVisible():
            return
        vp = view.viewport()
        if vp is None:
            return
        sel = view.selectionModel()
        vp_pos = vp.mapFromGlobal(QCursor.pos())
        if not vp.rect().contains(vp_pos):
            vp.update()
            return
        idx = view.indexAt(vp_pos)
        if not idx.isValid():
            if sel is not None:
                sel.clearSelection()
            vp.update()
            return
        flags = idx.flags()
        is_group = bool(idx.data(PRESET_ROLE_IS_GROUP))
        selectable = (
            bool(flags & Qt.ItemFlag.ItemIsEnabled)
            and bool(flags & Qt.ItemFlag.ItemIsSelectable)
            and not is_group
        )
        if selectable:
            view.setCurrentIndex(idx)
            if sel is not None:
                sel.setCurrentIndex(
                    idx,
                    QItemSelectionModel.SelectionFlag.ClearAndSelect
                    | QItemSelectionModel.SelectionFlag.Rows,
                )
        elif sel is not None:
            sel.clearSelection()
        vp.update()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        et = event.type()
        if et in (QEvent.Type.Wheel, QEvent.Type.MouseMove):
            self.sync_hover_to_cursor()
        return super().eventFilter(obj, event)


class CleanComboBox(QComboBox):
    """QComboBox with clean macOS rounded popup and no wheel-scroll hijack."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        min_popup_width: int | None = None,
        align_right: bool = False,
    ):
        super().__init__(parent)
        self._min_popup_width = min_popup_width
        self._align_right = bool(align_right)
        self.setFocusPolicy(Qt.StrongFocus)
        lv = QListView(self)
        lv.setObjectName("ComboPopupList")
        self._clean_delegate = _CleanComboDelegate(lv, combo=self)
        lv.setItemDelegate(self._clean_delegate)
        lv.setFrameShape(QListView.NoFrame)
        lv.setVerticalScrollMode(QListView.ScrollPerPixel)
        self.setView(lv)
        self._hover_sync_filter = _PopupHoverSyncFilter(self)
        lv.viewport().installEventFilter(self._hover_sync_filter)

    def set_align_right(self, align_right: bool) -> None:
        self._align_right = bool(align_right)
        self.updateGeometry()
        self.update()

    def _align_right_min_width(self) -> int:
        fm = self.fontMetrics()
        icon_pad = (
            (max(self.iconSize().width(), 12) + 10)
            if not self.iconSize().isEmpty()
            else 0
        )
        max_w = 0
        for i in range(self.count()):
            txt = self.itemText(i)
            if txt:
                extra = icon_pad if not self.itemIcon(i).isNull() else 0
                max_w = max(max_w, fm.horizontalAdvance(txt) + extra)
        # Account for SettingsCombo/QComboBox left+right padding, drop-down
        # chevron subcontrol width, borders, and medium-weight font metrics.
        return max_w + 64 if max_w > 0 else 0

    def sizeHint(self):  # noqa: N802
        sz = super().sizeHint()
        if not self.isEditable() and (
            self._align_right
            or self.sizeAdjustPolicy()
            == QComboBox.SizeAdjustPolicy.AdjustToContents
        ):
            sz.setWidth(max(sz.width(), self._align_right_min_width()))
        return sz

    def minimumSizeHint(self):  # noqa: N802
        sz = super().minimumSizeHint()
        if (
            not self.isEditable()
            and self.sizeAdjustPolicy()
            == QComboBox.SizeAdjustPolicy.AdjustToContents
        ):
            sz.setWidth(max(sz.width(), self._align_right_min_width()))
        return sz

    def paintEvent(self, event) -> None:  # noqa: N802
        if not self._align_right or self.isEditable():
            super().paintEvent(event)
            return
        painter = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        text = opt.currentText
        icon = QIcon(opt.currentIcon)
        opt.currentText = ""
        opt.currentIcon = QIcon()
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt)
        edit_rect = self.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox,
            opt,
            QStyle.SubControl.SC_ComboBoxEditField,
            self,
        )
        text_rect = edit_rect.adjusted(0, 0, -2, 0)
        fm = painter.fontMetrics()
        icon_w = 0
        icon_h = 0
        icon_gap = 6
        if not icon.isNull():
            isz = self.iconSize()
            icon_w = isz.width() if isz.width() > 0 else 16
            icon_h = isz.height() if isz.height() > 0 else 16
            avail_text_w = max(0, text_rect.width() - icon_w - icon_gap)
        else:
            avail_text_w = max(0, text_rect.width())
        elided = fm.elidedText(
            text, Qt.TextElideMode.ElideRight, avail_text_w
        )
        painter.drawItemText(
            text_rect,
            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            opt.palette,
            self.isEnabled(),
            elided,
            QPalette.ColorRole.ButtonText,
        )
        if not icon.isNull() and icon_w > 0:
            tw = min(avail_text_w, fm.horizontalAdvance(elided))
            ix = text_rect.right() - tw - icon_gap - icon_w + 1
            iy = text_rect.top() + (text_rect.height() - icon_h) // 2
            mode = (
                QIcon.Mode.Normal
                if self.isEnabled()
                else QIcon.Mode.Disabled
            )
            icon.paint(
                painter,
                int(ix),
                int(iy),
                int(icon_w),
                int(icon_h),
                Qt.AlignmentFlag.AlignCenter,
                mode,
            )

    def wheelEvent(self, event) -> None:  # noqa: N802
        event.ignore()

    def required_popup_width(self) -> int:
        fm = QFontMetrics(self.view().font())
        max_w = 0
        has_icon = False
        for i in range(self.count()):
            max_w = max(max_w, fm.horizontalAdvance(self.itemText(i)))
            if not self.itemIcon(i).isNull():
                has_icon = True
        icon_pad = (max(self.iconSize().width(), 12) + 8) if has_icon else 0
        return max(
            self.width(), self._min_popup_width or 0, max_w + 68 + icon_pad
        )

    def showPopup(self) -> None:  # noqa: N802
        polish_combo_popup(self, min_width=self.required_popup_width())
        super().showPopup()
        cur = self.currentIndex()
        model = self.model()
        view = self.view()
        if view is not None and model is not None and 0 <= cur < model.rowCount():
            midx = model.index(cur, self.modelColumn(), self.rootModelIndex())
            if midx.isValid():
                view.scrollTo(midx, QAbstractItemView.ScrollHint.PositionAtCenter)


class BackendComboBox(CleanComboBox):
    """Solver method picker displaying grouped (Internal / External) localized
    human-readable method names while storing canonical backend codes
    (``galerkin_pws``, ``nec2c``, ``gpu_dense``, …) in ``UserRole`` data.
    Accepts canonical codes in ``setCurrentText`` / ``findText`` for API and
    test parity, and disables unavailable external or CUDA solvers cleanly."""

    _BASE_LABEL_ROLE = Qt.ItemDataRole.UserRole + 10
    _IS_GROUP_HEADER_ROLE = Qt.ItemDataRole.UserRole + 11

    def add_group_header(
        self, title: str, palette: dict[str, Any] | None = None
    ) -> int:
        """Insert a non-selectable bold accent section header row."""
        self.addItem(f"── {title} ──", None)
        idx = self.count() - 1
        model = self.model()
        if hasattr(model, "item"):
            it = model.item(idx)
            if it is not None:
                it.setFlags(Qt.ItemFlag.NoItemFlags)
                it.setData(True, self._IS_GROUP_HEADER_ROLE)
                it.setData(None, Qt.ItemDataRole.UserRole)
                fnt = QFont(it.font())
                fnt.setBold(True)
                it.setFont(fnt)
                acc = (palette or DARK_PALETTE).get("accent", "#0A84FF")
                it.setForeground(QColor(acc))
        return idx

    def is_group_header(self, idx: int) -> bool:
        model = self.model()
        if hasattr(model, "item") and 0 <= idx < self.count():
            it = model.item(idx)
            if it is not None:
                return bool(it.data(self._IS_GROUP_HEADER_ROLE))
        return False

    def set_palette(self, palette: dict[str, Any]) -> None:
        model = self.model()
        if not hasattr(model, "item"):
            return
        acc = QColor(palette.get("accent", "#0A84FF"))
        for i in range(self.count()):
            it = model.item(i)
            if it is not None and bool(it.data(self._IS_GROUP_HEADER_ROLE)):
                it.setForeground(acc)

    def backend_codes(self) -> list[str]:
        """Return canonical backend codes in display order (excluding headers)."""
        out: list[str] = []
        for i in range(self.count()):
            if self.is_group_header(i):
                continue
            code = self.itemData(i)
            if code:
                out.append(str(code))
        return out

    def backend_labels(self) -> list[str]:
        """Return display labels for real solver items (excluding headers)."""
        return [
            self.itemText(i)
            for i in range(self.count())
            if not self.is_group_header(i) and self.itemData(i)
        ]

    def current_backend(self) -> str:
        data = self.currentData()
        return str(data) if data else self.currentText()

    def is_backend_enabled(self, code: str) -> bool:
        idx = self.findData(str(code))
        if idx < 0:
            return False
        model = self.model()
        if hasattr(model, "item"):
            it = model.item(idx)
            if it is not None:
                return bool(it.flags() & Qt.ItemFlag.ItemIsEnabled)
        return True

    def set_backend_availability(
        self,
        available: dict[str, bool],
        *,
        unavailable_suffix: str = "",
        unavailable_tooltip: str = "",
        per_backend_suffix: dict[str, str] | None = None,
        per_backend_tooltip: dict[str, str] | None = None,
    ) -> None:
        """Enable/disable items by canonical backend code. Unavailable items
        are grayed out and non-selectable; group headers are untouched. If the
        active selection becomes unavailable, falls back cleanly to ``'auto'``."""
        model = self.model()
        if not hasattr(model, "item"):
            return
        cur_code = self.current_backend()
        for i in range(self.count()):
            it = model.item(i)
            if it is None or bool(it.data(self._IS_GROUP_HEADER_ROLE)):
                continue
            code = str(self.itemData(i) or "")
            if not code:
                continue
            base = it.data(self._BASE_LABEL_ROLE)
            if not base:
                base = it.text()
                it.setData(base, self._BASE_LABEL_ROLE)
            is_ok = bool(available.get(code, True))
            if is_ok:
                it.setFlags(
                    Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                )
                it.setText(str(base))
                it.setToolTip("")
            else:
                it.setFlags(Qt.ItemFlag.NoItemFlags)
                suf = (
                    per_backend_suffix.get(code, unavailable_suffix)
                    if per_backend_suffix
                    else unavailable_suffix
                )
                tip = (
                    per_backend_tooltip.get(code, unavailable_tooltip)
                    if per_backend_tooltip
                    else unavailable_tooltip
                )
                it.setText(f"{base}{suf}")
                it.setToolTip(tip)
        if not self.is_backend_enabled(cur_code):
            switched = False
            for fb_code in ("galerkin_pws", "auto"):
                fallback = self.findData(fb_code)
                if fallback >= 0 and self.is_backend_enabled(fb_code):
                    self.setCurrentIndex(fallback)
                    switched = True
                    break
            if not switched:
                for i in range(self.count()):
                    code = str(self.itemData(i) or "")
                    if code and self.is_backend_enabled(code):
                        self.setCurrentIndex(i)
                        break

    def reset_base_labels(self) -> None:
        """Record current item texts as clean base labels (call after
        retranslating items before re-applying availability suffixes)."""
        model = self.model()
        if not hasattr(model, "item"):
            return
        for i in range(self.count()):
            it = model.item(i)
            if it is not None and not bool(it.data(self._IS_GROUP_HEADER_ROLE)):
                it.setData(it.text(), self._BASE_LABEL_ROLE)

    def set_backend(self, code: str) -> None:
        idx = self.findData(str(code))
        if idx >= 0 and self.is_backend_enabled(str(code)):
            self.setCurrentIndex(idx)

    def setCurrentText(self, text: str) -> None:  # noqa: N802
        idx = self.findData(str(text))
        if idx >= 0:
            if self.is_backend_enabled(str(text)):
                self.setCurrentIndex(idx)
            return
        super().setCurrentText(text)

    def findText(self, text: str, *args, **kwargs) -> int:  # noqa: N802
        idx = self.findData(str(text))
        if idx >= 0:
            return idx
        return super().findText(text, *args, **kwargs)


PRESET_ROLE_IS_USER = Qt.ItemDataRole.UserRole + 1
PRESET_ROLE_LABEL = Qt.ItemDataRole.UserRole + 2
PRESET_ROLE_IS_ITEM = Qt.ItemDataRole.UserRole + 3
PRESET_ROLE_IS_LAST = Qt.ItemDataRole.UserRole + 4
PRESET_ROLE_IS_GROUP = Qt.ItemDataRole.UserRole + 5
PRESET_ROLE_GROUP_NAME = Qt.ItemDataRole.UserRole + 6
PRESET_ROLE_GROUP_COUNT = Qt.ItemDataRole.UserRole + 7


class PresetItemDelegate(QStyledItemDelegate):
    """Popup delegate matching FilterBench: collapsible group headers with
    ▾/▸ chevron & item count, uniform item indent, left-gutter accent ✓ on
    the last-applied preset, and right-aligned ★ on user presets."""

    def __init__(self, parent: QWidget | None = None,
                 palette: dict[str, Any] | None = None,
                 combo: PresetComboBox | None = None):
        super().__init__(parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._combo = combo

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:  # noqa: N802
        sz = super().sizeHint(option, index)
        if bool(index.data(PRESET_ROLE_IS_GROUP)):
            return QSize(sz.width(), max(sz.height(), 28))
        return QSize(sz.width(), max(sz.height(), 24))

    def paint(self, painter: QPainter, option: QStyleOptionViewItem,
              index) -> None:
        is_group = bool(index.data(PRESET_ROLE_IS_GROUP))
        if is_group:
            gname = str(index.data(PRESET_ROLE_GROUP_NAME) or "")
            gcount = int(index.data(PRESET_ROLE_GROUP_COUNT) or 0)
            collapsed = (
                self._combo.is_group_collapsed(gname)
                if self._combo is not None else False
            )
            has_active = (
                self._combo.group_contains_last_applied(gname)
                if self._combo is not None else False
            )
            is_dark = bool(self._pal.get("is_dark", True))
            hovered = bool(option.state & QStyle.State_MouseOver)
            painter.save()
            if hovered:
                bg = QColor("#313646" if is_dark else "#E2E8F2")
            else:
                bg = QColor("#20232D" if is_dark else "#F2F4F8")
            painter.fillRect(option.rect, bg)
            if index.row() > 1:
                sep = QColor(
                    self._pal.get("border", "#343948")
                    if is_dark else "#D8DEE9"
                )
                painter.setPen(QPen(sep, 1.0))
                painter.drawLine(
                    option.rect.left() + 6, option.rect.top(),
                    option.rect.right() - 6, option.rect.top(),
                )
            accent = QColor(self._pal.get("accent", "#0A84FF"))
            muted = QColor(self._pal.get("text_muted", "#8E93A2"))
            # Draw a crisp vector disclosure triangle (~11.6 x 7.6 px) instead of
            # tiny Unicode ▸/▾ glyphs that render inconsistently across fonts.
            cy = option.rect.center().y()
            cx = float(option.rect.left()) + 13.0
            tri = QPainterPath()
            if collapsed:
                tri.moveTo(cx - 3.2, cy - 5.6)
                tri.lineTo(cx + 4.4, cy)
                tri.lineTo(cx - 3.2, cy + 5.6)
            else:
                tri.moveTo(cx - 5.6, cy - 3.2)
                tri.lineTo(cx + 5.6, cy - 3.2)
                tri.lineTo(cx, cy + 4.4)
            tri.closeSubpath()
            painter.fillPath(tri, accent)
            hdr_font = QFont(option.font)
            hdr_font.setBold(True)
            painter.setFont(hdr_font)
            painter.setPen(accent)
            left_rect = option.rect.adjusted(26, 0, -48, 0)
            painter.drawText(
                left_rect,
                Qt.AlignLeft | Qt.AlignVCenter,
                gname,
            )
            cnt_font = QFont(option.font)
            cnt_font.setBold(False)
            painter.setFont(cnt_font)
            right_rect = option.rect.adjusted(8, 0, -10, 0)
            if collapsed and has_active:
                painter.setPen(accent)
                painter.drawText(
                    right_rect,
                    Qt.AlignRight | Qt.AlignVCenter,
                    f"✓  ({gcount})",
                )
            else:
                painter.setPen(muted)
                painter.drawText(
                    right_rect,
                    Qt.AlignRight | Qt.AlignVCenter,
                    f"({gcount})",
                )
            painter.restore()
            return

        is_item = bool(index.data(PRESET_ROLE_IS_ITEM))
        is_user = bool(index.data(PRESET_ROLE_IS_USER))
        is_last = bool(index.data(PRESET_ROLE_IS_LAST))
        if not is_item:
            super().paint(painter, option, index)
            return

        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        # Only State_Selected drives the blue pill on items (never stale hover)
        opt.state &= ~QStyle.StateFlag.State_MouseOver
        clean_label = str(index.data(PRESET_ROLE_LABEL) or opt.text)
        opt.text = f"    {clean_label}"
        style = (opt.widget.style() if opt.widget is not None
                 else QApplication.style())
        style.drawControl(QStyle.CE_ItemViewItem, opt, painter, opt.widget)

        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        if is_last:
            painter.save()
            chk_color = (
                QColor("#FFFFFF") if selected
                else QColor(self._pal.get("accent", "#0A84FF"))
            )
            chk_font = QFont(opt.font)
            chk_font.setBold(True)
            painter.setPen(chk_color)
            painter.setFont(chk_font)
            chk_rect = opt.rect.adjusted(8, 0, 0, 0)
            painter.drawText(chk_rect, Qt.AlignLeft | Qt.AlignVCenter, "✓")
            painter.restore()

        if is_user:
            painter.save()
            star_color = (
                QColor("#FFFFFF") if selected
                else QColor("#FF9F0A" if self._pal.get("is_dark", True)
                            else "#D97706")
            )
            painter.setPen(star_color)
            painter.setFont(opt.font)
            star_rect = opt.rect.adjusted(0, 0, -12, 0)
            painter.drawText(star_rect, Qt.AlignRight | Qt.AlignVCenter, "★")
            painter.restore()


class _PresetGroupClickFilter(QObject):
    """Intercept mouse clicks on collapsible group header rows inside the
    PresetComboBox popup viewport so clicking a header toggles collapse/expand
    smoothly without closing the popup."""

    def __init__(self, combo: PresetComboBox):
        super().__init__(combo)
        self._combo = combo
        self._pressed_group: str | None = None

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        et = event.type()
        if (
            et in (
                QEvent.Type.MouseButtonPress,
                QEvent.Type.MouseButtonRelease,
                QEvent.Type.MouseButtonDblClick,
            )
            and getattr(event, "button", lambda: None)() == Qt.MouseButton.LeftButton
        ):
                view = self._combo.view()
                pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
                idx = view.indexAt(pos)
                if idx.isValid() and bool(idx.data(PRESET_ROLE_IS_GROUP)):
                    gname = str(idx.data(PRESET_ROLE_GROUP_NAME) or "")
                    if et == QEvent.Type.MouseButtonPress:
                        self._pressed_group = gname
                        return True
                    if et == QEvent.Type.MouseButtonRelease:
                        if gname and (self._pressed_group in (None, gname)):
                            self._combo.toggle_group(gname)
                        self._pressed_group = None
                        return True
                    return True
                if et == QEvent.Type.MouseButtonRelease and self._pressed_group is not None:
                    self._pressed_group = None
                    return True
        return super().eventFilter(obj, event)


class PresetComboBox(CleanComboBox):
    """Preset selector with collapsible/expandable groups, ✓ marker on the
    last-applied preset, and auto-scroll onto it (adapted from FilterBench)."""

    def __init__(self, parent: QWidget | None = None, *,
                 palette: dict[str, Any] | None = None):
        super().__init__(parent)
        self._last_applied_key: str | None = None
        self._collapsed_groups: set[str] = set()
        self._on_collapsed_changed = None
        self.setMaxVisibleItems(80)
        self._delegate = PresetItemDelegate(
            self.view(), palette=palette, combo=self)
        self.view().setItemDelegate(self._delegate)
        self.view().setMouseTracking(True)
        self.view().setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._group_click_filter = _PresetGroupClickFilter(self)
        self.view().viewport().installEventFilter(self._group_click_filter)

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._delegate.set_palette(palette)

    def set_on_collapsed_changed(self, callback) -> None:
        self._on_collapsed_changed = callback

    def collapsed_groups(self) -> list[str]:
        return sorted(self._collapsed_groups)

    def is_group_collapsed(self, group: str) -> bool:
        return str(group) in self._collapsed_groups

    def group_contains_last_applied(self, group: str) -> bool:
        if not self._last_applied_key:
            return False
        model = self.model()
        if model is None:
            return False
        for row in range(model.rowCount()):
            idx = model.index(row, self.modelColumn(), self.rootModelIndex())
            if (
                bool(idx.data(PRESET_ROLE_IS_ITEM))
                and idx.data(Qt.ItemDataRole.UserRole) == self._last_applied_key
            ):
                return str(idx.data(PRESET_ROLE_GROUP_NAME) or "") == str(group)
        return False

    def set_collapsed_groups(
        self, groups, *, notify: bool = False
    ) -> None:
        cleaned = {str(g).strip() for g in (groups or ()) if str(g).strip()}
        changed = cleaned != self._collapsed_groups
        self._collapsed_groups = cleaned
        self._apply_group_visibility()
        if notify and changed and self._on_collapsed_changed is not None:
            self._on_collapsed_changed(self.collapsed_groups())

    def toggle_group(self, group: str) -> bool:
        """Toggle a preset group's collapsed state; returns True if now collapsed."""
        gname = str(group).strip()
        if not gname:
            return False
        if gname in self._collapsed_groups:
            self._collapsed_groups.remove(gname)
            now_collapsed = False
        else:
            self._collapsed_groups.add(gname)
            now_collapsed = True
        self._apply_group_visibility()
        if self._on_collapsed_changed is not None:
            self._on_collapsed_changed(self.collapsed_groups())
        return now_collapsed

    def _apply_group_visibility(self) -> None:
        view = self.view()
        model = self.model()
        if view is None or model is None:
            return
        for row in range(model.rowCount()):
            idx = model.index(row, self.modelColumn(), self.rootModelIndex())
            if bool(idx.data(PRESET_ROLE_IS_ITEM)):
                gname = str(idx.data(PRESET_ROLE_GROUP_NAME) or "")
                view.setRowHidden(row, gname in self._collapsed_groups)
            else:
                view.setRowHidden(row, False)
        view.doItemsLayout()
        view.viewport().update()
        self._resize_open_popup()

    def _resize_open_popup(self) -> None:
        view = self.view()
        if view is None or not view.isVisible():
            return
        popup = view.window()
        if popup is None or popup is self.window():
            return
        model = self.model()
        if model is None:
            return
        total_h = 12
        for row in range(model.rowCount()):
            if not view.isRowHidden(row):
                rh = view.sizeHintForRow(row)
                total_h += rh if rh > 0 else 26
        pw = self.required_popup_width()
        anchor_bl = self.mapToGlobal(self.rect().bottomLeft())
        px = anchor_bl.x()
        py = anchor_bl.y() + 4
        max_h = 720
        try:
            scr = self.screen() or QApplication.primaryScreen()
            if scr is not None:
                avail = scr.availableGeometry()
                space_below = avail.bottom() - py - 12
                if space_below >= 260:
                    max_h = space_below
                else:
                    # Fallback near bottom of screen: use full available screen height
                    max_h = max(320, avail.height() - 32)
                    py = max(avail.top() + 12, avail.bottom() - min(total_h, max_h) - 12)
                if px + pw > avail.right() - 8:
                    px = max(avail.left() + 8, avail.right() - pw - 8)
        except Exception:
            pass
        ph = min(max(total_h, 72), max_h)
        popup.setMinimumHeight(ph)
        popup.setMaximumHeight(ph)
        popup.setGeometry(px, py, pw, ph)

    def setModel(self, model) -> None:  # noqa: N802
        super().setModel(model)
        self._apply_group_visibility()

    def last_applied_key(self) -> str | None:
        return self._last_applied_key

    def set_last_applied_key(self, key: str | None) -> None:
        self._last_applied_key = str(key) if key else None
        model = self.model()
        if model is None:
            return
        for row in range(model.rowCount()):
            idx = model.index(row, self.modelColumn(), self.rootModelIndex())
            row_key = idx.data(Qt.ItemDataRole.UserRole)
            is_last = bool(
                self._last_applied_key and row_key == self._last_applied_key)
            model.setData(idx, is_last, PRESET_ROLE_IS_LAST)

    def required_popup_width(self) -> int:
        fm = QFontMetrics(self.view().font())
        max_w = 0
        for i in range(self.count()):
            max_w = max(max_w, fm.horizontalAdvance(self.itemText(i)))
        return max(self.width(), max_w + 76)

    def _target_popup_row(self) -> int:
        cur = self.currentIndex()
        if cur > 0 and self.itemData(cur) is not None:
            return cur
        if self._last_applied_key is not None:
            idx = self.findData(self._last_applied_key)
            if idx >= 0:
                return idx
        return cur

    def _focus_popup_on_target(self) -> None:
        view = self.view()
        model = self.model()
        if view is None or model is None:
            return
        row = self._target_popup_row()
        if row < 0 or row >= model.rowCount():
            return
        if view.isRowHidden(row):
            # Target preset sits inside a collapsed group -> scroll to its header
            idx_t = model.index(row, self.modelColumn(), self.rootModelIndex())
            gname = str(idx_t.data(PRESET_ROLE_GROUP_NAME) or "")
            for r in range(model.rowCount()):
                ix = model.index(r, self.modelColumn(), self.rootModelIndex())
                if (
                    bool(ix.data(PRESET_ROLE_IS_GROUP))
                    and str(ix.data(PRESET_ROLE_GROUP_NAME) or "") == gname
                ):
                    view.scrollTo(ix, QAbstractItemView.PositionAtCenter)
                    return
            return
        midx = model.index(row, self.modelColumn(), self.rootModelIndex())
        if not midx.isValid():
            return
        view.setCurrentIndex(midx)
        sel = view.selectionModel()
        if sel is not None:
            sel.setCurrentIndex(
                midx,
                QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows,
            )
        view.scrollTo(midx, QAbstractItemView.PositionAtCenter)

    def showPopup(self) -> None:  # noqa: N802
        self._apply_group_visibility()
        super().showPopup()
        self._resize_open_popup()
        self._focus_popup_on_target()
        QTimer.singleShot(
            0,
            lambda: (self._resize_open_popup(), self._focus_popup_on_target())
            if self.view().isVisible() else None,
        )


class _CheckedCategoryDelegate(QStyledItemDelegate):
    """Paints categorized combo items with a left ✓ gutter on the active row."""

    def __init__(self, parent: QWidget | None = None, *,
                 palette: dict[str, Any] | None = None,
                 combo: QComboBox | None = None) -> None:
        super().__init__(parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._combo = combo

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:  # noqa: N802
        sz = super().sizeHint(option, index)
        is_hdr = index.data(Qt.ItemDataRole.UserRole) is None
        return QSize(sz.width(), 24 if is_hdr else 26)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        is_dark = bool(self._pal.get("is_dark", True))
        is_hdr = index.data(Qt.ItemDataRole.UserRole) is None
        txt = str(index.data(Qt.ItemDataRole.DisplayRole) or "").strip()

        painter.save()
        if is_hdr:
            bg = QColor("#20242E" if is_dark else "#EEF1F6")
            fg = QColor("#8E98AC" if is_dark else "#5E687B")
            painter.fillRect(opt.rect, bg)
            fnt = QFont(opt.font)
            fnt.setBold(True)
            painter.setFont(fnt)
            painter.setPen(fg)
            painter.drawText(
                opt.rect.adjusted(10, 0, -8, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                txt,
            )
            painter.restore()
            return

        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        acc = QColor(self._pal.get("accent", "#0A84FF"))
        if selected:
            painter.fillRect(opt.rect, acc)
            fg = QColor("#FFFFFF")
        else:
            fg = QColor(self._pal.get("text", "#F5F5F7" if is_dark else "#1D2433"))

        is_checked = (
            self._combo is not None and index.row() == self._combo.currentIndex()
        )
        if is_checked:
            chk_font = QFont(opt.font)
            chk_font.setBold(True)
            painter.setFont(chk_font)
            painter.setPen(QColor("#FFFFFF") if selected else acc)
            painter.drawText(
                QRectF(opt.rect.left() + 6, opt.rect.top(), 18, opt.rect.height()),
                Qt.AlignmentFlag.AlignCenter,
                "✓",
            )

        painter.setFont(opt.font)
        painter.setPen(fg)
        painter.drawText(
            opt.rect.adjusted(26, 0, -10, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            txt,
        )
        painter.restore()


class CheckedCategoryComboBox(CleanComboBox):
    """Categorized combo displaying a ✓ tick on the current item and
    auto-scrolling the popup straight to it on open."""

    def __init__(self, parent: QWidget | None = None, *,
                 min_popup_width: int | None = None,
                 palette: dict[str, Any] | None = None) -> None:
        super().__init__(parent, min_popup_width=min_popup_width)
        self.setMaxVisibleItems(80)
        self._delegate = _CheckedCategoryDelegate(
            self.view(), palette=palette, combo=self
        )
        self.view().setItemDelegate(self._delegate)
        self.view().setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._delegate.set_palette(palette)
        self.view().viewport().update()

    def required_popup_width(self) -> int:
        fm = QFontMetrics(self.view().font())
        max_w = 0
        for i in range(self.count()):
            max_w = max(max_w, fm.horizontalAdvance(self.itemText(i)))
        return max(self.width(), self._min_popup_width or 0, max_w + 56)

    def _size_and_focus_popup(self) -> None:
        view = self.view()
        model = self.model()
        if view is None or model is None or not view.isVisible():
            return
        popup = view.window()
        if popup is not None and popup is not self.window():
            total_h = 12
            for r in range(model.rowCount()):
                rh = view.sizeHintForRow(r)
                total_h += rh if rh > 0 else 26
            pw = self.required_popup_width()
            anchor_bl = self.mapToGlobal(self.rect().bottomLeft())
            px, py = anchor_bl.x(), anchor_bl.y() + 4
            max_h = 640
            try:
                scr = self.screen() or QApplication.primaryScreen()
                if scr is not None:
                    avail = scr.availableGeometry()
                    max_h = min(640, max(320, avail.height() - 40))
                    if py + min(total_h, max_h) > avail.bottom() - 8:
                        py = max(
                            avail.top() + 12,
                            avail.bottom() - min(total_h, max_h) - 12,
                        )
                    if px + pw > avail.right() - 8:
                        px = max(avail.left() + 8, avail.right() - pw - 8)
            except Exception:
                pass
            ph = min(max(total_h, 80), max_h)
            popup.setMinimumHeight(ph)
            popup.setMaximumHeight(ph)
            popup.setGeometry(px, py, pw, ph)
        cur = self.currentIndex()
        if 0 <= cur < model.rowCount():
            midx = model.index(cur, self.modelColumn(), self.rootModelIndex())
            if midx.isValid():
                view.setCurrentIndex(midx)
                sel = view.selectionModel()
                if sel is not None:
                    sel.setCurrentIndex(
                        midx,
                        QItemSelectionModel.SelectionFlag.ClearAndSelect
                        | QItemSelectionModel.SelectionFlag.Rows,
                    )
                view.scrollTo(midx, QAbstractItemView.ScrollHint.PositionAtCenter)

    def showPopup(self) -> None:  # noqa: N802
        super().showPopup()
        self._size_and_focus_popup()
        QTimer.singleShot(
            0,
            lambda: self._size_and_focus_popup()
            if self.view().isVisible() else None,
        )


def make_gear_icon(color: str, size: int = 16) -> QIcon:
    """Render a crisp SF-Symbols-style Settings gear QIcon."""
    dpr = 2.0
    px = int(size * dpr)
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    col = QColor(color)
    cx = cy = size / 2.0
    p.setPen(QPen(col, 2.0, Qt.SolidLine, Qt.RoundCap))
    for k in range(8):
        ang = k * (math.pi / 4.0)
        p.drawLine(
            QPointF(cx + 4.2 * math.cos(ang), cy + 4.2 * math.sin(ang)),
            QPointF(cx + 6.0 * math.cos(ang), cy + 6.0 * math.sin(ang)),
        )
    p.setPen(QPen(col, 1.5))
    p.setBrush(Qt.NoBrush)
    p.drawEllipse(QPointF(cx, cy), 4.1, 4.1)
    p.setPen(QPen(col, 1.3))
    p.drawEllipse(QPointF(cx, cy), 1.6, 1.6)
    p.end()
    return QIcon(pm)


def make_undo_icon(color: str, size: int = 16, *, redo: bool = False) -> QIcon:
    """Render a curved Undo (or Redo) arrow QIcon."""
    dpr = 2.0
    px = int(size * dpr)
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    if redo:
        p.translate(size, 0)
        p.scale(-1.0, 1.0)
    pen = QPen(QColor(color), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    head = QPainterPath()
    head.moveTo(5.6, 3.0)
    head.lineTo(2.6, 5.8)
    head.lineTo(5.6, 8.6)
    p.drawPath(head)
    body = QPainterPath()
    body.moveTo(3.0, 5.8)
    body.lineTo(9.4, 5.8)
    body.arcTo(QRectF(5.8, 5.8, 7.2, 7.2), 90.0, -180.0)
    body.lineTo(5.2, 13.0)
    p.drawPath(body)
    p.end()
    return QIcon(pm)


def make_docs_icon(color: str, size: int = 16) -> QIcon:
    """Render a crisp open-book Documentation QIcon."""
    dpr = 2.0
    px = int(size * dpr)
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    pen = QPen(QColor(color), 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    p.drawRoundedRect(QRectF(2.2, 2.8, 5.6, 10.4), 1.4, 1.4)
    p.drawRoundedRect(QRectF(8.2, 2.8, 5.6, 10.4), 1.4, 1.4)
    p.end()
    return QIcon(pm)


def make_sidebar_icon(side: str, color: str, size: int = 16) -> QIcon:
    """Render an SF-Symbols-style ``sidebar.left`` or ``sidebar.right`` QIcon.

    Adapted from FilterBench ``ui/controls.py`` (Apache-2.0).
    """
    dpr = 2.0
    px = int(size * dpr)
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)

    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    col = QColor(color)
    pen = QPen(col, 1.35, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)

    outer = QRectF(1.5, 2.5, size - 3.0, size - 5.0)
    p.drawRoundedRect(outer, 2.6, 2.6)

    div_x = 6.2 if side == "left" else (size - 6.2)
    p.drawLine(QPointF(div_x, 2.7), QPointF(div_x, size - 2.7))

    p.setPen(QPen(col, 1.15, Qt.SolidLine, Qt.RoundCap))
    lx0 = 3.1 if side == "left" else (div_x + 1.5)
    lx1 = (div_x - 1.5) if side == "left" else (size - 3.1)
    for y in (5.3, 8.0, 10.7):
        p.drawLine(QPointF(lx0, y), QPointF(lx1, y))

    p.end()
    return QIcon(pm)


def make_maximize_icon(
    color: str, size: int = 16, *, restore: bool = False
) -> QIcon:
    """Render a crisp 4-corner expand / restore vector icon (2x HiDPI)."""
    dpr = 2.0
    px = int(size * dpr)
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)

    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    pen = QPen(QColor(color), 1.45, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)

    lo = 2.3
    hi = size - 2.3
    arm = 3.8
    if not restore:
        # Four outward corner brackets (fill screen)
        for cx, cy, sx, sy in (
            (lo, lo, 1.0, 1.0),
            (hi, lo, -1.0, 1.0),
            (lo, hi, 1.0, -1.0),
            (hi, hi, -1.0, -1.0),
        ):
            p.drawLine(QPointF(cx, cy), QPointF(cx + sx * arm, cy))
            p.drawLine(QPointF(cx, cy), QPointF(cx, cy + sy * arm))
    else:
        # Four inward corner brackets (restore size)
        ins = 5.4
        in_arm = 3.1
        for cx, cy, sx, sy in (
            (ins, ins, -1.0, -1.0),
            (size - ins, ins, 1.0, -1.0),
            (ins, size - ins, -1.0, 1.0),
            (size - ins, size - ins, 1.0, 1.0),
        ):
            p.drawLine(QPointF(cx, cy), QPointF(cx + sx * in_arm, cy))
            p.drawLine(QPointF(cx, cy), QPointF(cx, cy + sy * in_arm))

    p.end()
    return QIcon(pm)


def attach_dialog_fullscreen_button(
    dlg: QWidget,
    *,
    parent: QWidget | None = None,
    target_w: int = 1440,
    target_h: int = 960,
    color: str = "#F5F5F7",
    ru: bool = False,
):
    """Enable native Maximize/Minimize hints, clamp initial dialog size to fit
    the active monitor, and build a checkable Fill-Screen toggle button (+ F11).

    Returns ``(fullscreen_btn, toggle_fn)``.
    """
    from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
    from PySide6.QtWidgets import QPushButton

    # Enable native Maximize & Minimize buttons on QDialog windows
    dlg.setWindowFlags(
        dlg.windowFlags()
        | Qt.WindowType.WindowMaximizeButtonHint
        | Qt.WindowType.WindowMinimizeButtonHint
        | Qt.WindowType.WindowSystemMenuHint
        | Qt.WindowType.WindowCloseButtonHint
    )

    def _avail_rect():
        scr = None
        if parent is not None and hasattr(parent, "screen"):
            scr = parent.screen()
        if scr is None and hasattr(dlg, "screen"):
            scr = dlg.screen()
        if scr is None:
            scr = QGuiApplication.primaryScreen()
        return scr.availableGeometry() if scr is not None else None

    avail0 = _avail_rect()
    if (
        QGuiApplication.platformName() != "offscreen"
        and avail0 is not None
        and avail0.width() > 300
        and avail0.height() > 240
    ):
        fit_w = min(int(target_w), max(760, avail0.width() - 32))
        fit_h = min(int(target_h), max(540, avail0.height() - 48))
        dlg.resize(fit_w, fit_h)
        cx = avail0.x() + max(0, (avail0.width() - fit_w) // 2)
        cy = avail0.y() + max(0, (avail0.height() - fit_h) // 2)
        dlg.move(cx, cy)
    else:
        dlg.resize(int(target_w), int(target_h))

    tip_expand = "На весь экран (F11)" if ru else "Fill screen (F11)"
    tip_restore = (
        "Восстановить размер окна (F11)" if ru else "Restore window size (F11)"
    )

    btn = QPushButton("", dlg)
    btn.setObjectName("ToolButton")
    btn.setCheckable(True)
    btn.setFixedSize(28, 26)
    btn.setIcon(make_maximize_icon(color, 14, restore=False))
    btn.setIconSize(QSize(14, 14))
    btn.setToolTip(tip_expand)

    fs_state: dict[str, Any] = {"expanded": False, "saved_geom": None}

    def toggle_fill_screen(expanded: bool | None = None) -> bool:
        want = (not fs_state["expanded"]) if expanded is None else bool(expanded)
        if want == fs_state["expanded"]:
            btn.blockSignals(True)
            btn.setChecked(want)
            btn.blockSignals(False)
            return want
        if want:
            fs_state["saved_geom"] = dlg.geometry()
            avail = _avail_rect()
            dlg.showMaximized()
            if avail is not None and avail.isValid():
                dlg.setGeometry(avail)
            fs_state["expanded"] = True
            btn.setIcon(make_maximize_icon(color, 14, restore=True))
            btn.setToolTip(tip_restore)
        else:
            dlg.showNormal()
            sg = fs_state.get("saved_geom")
            if sg is not None and sg.isValid():
                dlg.setGeometry(sg)
            fs_state["expanded"] = False
            btn.setIcon(make_maximize_icon(color, 14, restore=False))
            btn.setToolTip(tip_expand)
        btn.blockSignals(True)
        btn.setChecked(fs_state["expanded"])
        btn.blockSignals(False)
        return fs_state["expanded"]

    btn.clicked.connect(lambda checked=False: toggle_fill_screen(bool(checked)))
    QShortcut(QKeySequence("F11"), dlg).activated.connect(
        lambda: toggle_fill_screen(None)
    )
    return btn, toggle_fill_screen


class ToastNotification(QFrame):
    """Floating transient confirmation pill that auto-hides."""

    def __init__(self, parent: QWidget, *,
                 palette: dict[str, Any] | None = None):
        super().__init__(parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._kind: str = "success"
        self.setObjectName("ToastPill")
        self.setCursor(Qt.PointingHandCursor)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 7, 14, 7)
        lay.setSpacing(8)

        self._icon_lbl = QLabel("✓", self)
        self._icon_lbl.setAlignment(Qt.AlignCenter)
        self._icon_lbl.setFixedSize(18, 18)
        lay.addWidget(self._icon_lbl)

        self._text_lbl = QLabel("", self)
        self._text_lbl.setWordWrap(False)
        lay.addWidget(self._text_lbl)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)

        self.hide()
        self._apply_style()

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self._apply_style()

    def _apply_style(self) -> None:
        pal = self._pal
        is_dark = bool(pal.get("is_dark", True))
        inst = bool(pal.get("instrument_mode", False))
        if self._kind == "error":
            badge_bg = pal.get("err_color", "#FF453A")
            border_col = badge_bg
            glyph = "!"
        elif self._kind == "info":
            badge_bg = pal.get("accent", "#0A84FF")
            border_col = badge_bg
            glyph = "i"
        else:
            if inst:
                badge_bg = pal.get("sync_fg", "#FFD040")
                border_col = pal.get("sync_border", "rgba(255, 184, 28, 0.45)")
            else:
                badge_bg = "#30D158" if is_dark else "#18964B"
                border_col = ("rgba(48, 209, 88, 0.55)" if is_dark
                              else "rgba(24, 150, 75, 0.45)")
            glyph = "✓"
        if inst:
            bg = "rgba(18, 10, 2, 0.97)"
            badge_fg = pal.get("accent_fg", "#070401")
        else:
            bg = ("rgba(32, 34, 42, 0.96)" if is_dark
                  else "rgba(255, 255, 255, 0.97)")
            badge_fg = "#FFFFFF"
        fg = pal.get("text", "#F5F5F7")
        self.setStyleSheet(
            f"QFrame#ToastPill {{ background-color: {bg};"
            f" border: 1.2px solid {border_col}; border-radius: 10px; }}"
        )
        self._icon_lbl.setText(glyph)
        self._icon_lbl.setStyleSheet(
            f"background-color: {badge_bg}; color: {badge_fg};"
            " border-radius: 9px; font-size: 11px; font-weight: 800;"
        )
        self._text_lbl.setStyleSheet(
            f"background: transparent; color: {fg};"
            " font-size: 12px; font-weight: 600;"
        )

    def show_message(self, text: str, *, kind: str = "success",
                     duration_ms: int = 2600) -> None:
        self._kind = kind
        self._apply_style()
        self._text_lbl.setText(text)
        self.adjustSize()
        self.reposition()
        self.show()
        self.raise_()
        self._timer.stop()
        if duration_ms > 0:
            self._timer.start(int(duration_ms))

    def reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        pw, ph = parent.width(), parent.height()
        max_w = max(160, pw - 40)
        self.setMaximumWidth(max_w)
        hint = self.sizeHint()
        w, h = min(hint.width(), max_w), hint.height()
        self.resize(w, h)
        self.move(max(12, (pw - w) // 2), max(56, ph - h - 34))

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        self.hide()
        super().mousePressEvent(event)


_CMAP_ICON_CACHE: dict[tuple[str, int, int], QIcon] = {}


def make_cmap_swatch_icon(
    cmap_name: str, width: int = 34, height: int = 12
) -> QIcon:
    """Render a Retina-crisp rounded horizontal gradient icon for a Matplotlib
    colormap name (cached in memory for instant dropdown population)."""
    key = (str(cmap_name), int(width), int(height))
    cached = _CMAP_ICON_CACHE.get(key)
    if cached is not None:
        return cached
    dpr = 2.0
    pm = QPixmap(int(width * dpr), int(height * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    grad = QLinearGradient(0.5, 0.0, float(width) - 0.5, 0.0)
    try:
        from matplotlib import colormaps as mpl_cmaps

        if cmap_name == "sodium_amber":
            from .theme import ensure_sodium_colormap

            ensure_sodium_colormap()
        elif cmap_name == "sodium_bipolar":
            from .theme import ensure_sodium_bipolar_colormap

            ensure_sodium_bipolar_colormap()
        cm = mpl_cmaps[cmap_name]
        n_stops = 16
        for i in range(n_stops + 1):
            t = i / n_stops
            r, g, b, a = cm(t)
            grad.setColorAt(
                t,
                QColor(int(round(r * 255)), int(round(g * 255)),
                       int(round(b * 255)), int(round(a * 255))),
            )
    except Exception:  # noqa: BLE001
        grad.setColorAt(0.0, QColor("#202430"))
        grad.setColorAt(1.0, QColor("#F5D76E"))
    rect = QRectF(0.5, 0.5, float(width) - 1.0, float(height) - 1.0)
    path = QPainterPath()
    path.addRoundedRect(rect, 3.0, 3.0)
    p.fillPath(path, grad)
    p.setPen(QPen(QColor(128, 134, 148, 120), 0.8))
    p.drawPath(path)
    p.end()
    icon = QIcon(pm)
    _CMAP_ICON_CACHE[key] = icon
    return icon


_DISCLOSURE_PIXMAP_CACHE: dict[tuple[bool, str, int], QPixmap] = {}
_DISCLOSURE_ICON_CACHE: dict[tuple[bool, str, int], QIcon] = {}


def make_disclosure_pixmap(
    expanded: bool,
    color: str = "#7A8294",
    size: int = 16,
) -> QPixmap:
    """Crisp 2x HiDPI filled expand/collapse disclosure triangle pixmap."""
    key = (bool(expanded), str(color), int(size))
    cached = _DISCLOSURE_PIXMAP_CACHE.get(key)
    if cached is not None:
        return cached
    dpr = 2.0
    px = max(16, int(round(size * dpr)))
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    c = float(size) * 0.5
    s = float(size) / 16.0
    tri = QPainterPath()
    if expanded:
        tri.moveTo(c - 5.6 * s, c - 3.1 * s)
        tri.lineTo(c + 5.6 * s, c - 3.1 * s)
        tri.lineTo(c, c + 4.3 * s)
    else:
        tri.moveTo(c - 3.1 * s, c - 5.6 * s)
        tri.lineTo(c + 4.3 * s, c)
        tri.lineTo(c - 3.1 * s, c + 5.6 * s)
    tri.closeSubpath()
    p.fillPath(tri, QColor(color))
    p.end()
    _DISCLOSURE_PIXMAP_CACHE[key] = pm
    return pm


def make_disclosure_icon(
    expanded: bool,
    color: str = "#7A8294",
    size: int = 16,
) -> QIcon:
    """Crisp HiDPI vector expand/collapse triangle icon (~11.6 × 7.6 px)."""
    key = (bool(expanded), str(color), int(size))
    cached = _DISCLOSURE_ICON_CACHE.get(key)
    if cached is not None:
        return cached
    icon = QIcon(make_disclosure_pixmap(expanded, color=color, size=size))
    _DISCLOSURE_ICON_CACHE[key] = icon
    return icon


def clear_widget_hover(widget: QWidget | None) -> None:
    """Clear stale macOS/Qt ``:hover`` / ``WA_UnderMouse`` state after a Popup closes."""
    if widget is None:
        return
    try:
        widget.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, False)
        if hasattr(widget, "setDown"):
            widget.setDown(False)
        QApplication.sendEvent(widget, QEvent(QEvent.Type.Leave))
        st = widget.style()
        if st is not None:
            st.unpolish(widget)
            st.polish(widget)
        widget.update()
    except RuntimeError:
        pass


def autosize_table_columns(
    table: Any,
    *,
    min_col_w: int = 40,
    max_col_w: int = 320,
    cell_pad: int = 22,
    header_pad: int = 24,
    min_widths: tuple[int, ...] | list[int] | None = None,
    stretch_last: bool | None = None,
    max_rows: int = 500,
) -> list[int]:
    """Fit every column of a ``QTableWidget`` to its widest header or cell value
    so numerical values and headers do not truncate with ``...``.

    Keeps columns ``Interactive`` so users can still drag-resize freely, and
    relies on horizontal scrolling when total width exceeds the viewport.
    """
    if table is None:
        return []
    n_cols = int(table.columnCount())
    if n_cols <= 0:
        return []
    hh = table.horizontalHeader()
    hh.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    if stretch_last is not None:
        hh.setStretchLastSection(bool(stretch_last))
    hh.setMinimumSectionSize(min(34, int(min_col_w)))

    tbl_font = QFont(table.font())
    cell_fm = QFontMetrics(tbl_font)
    mono_font = QFont(tbl_font)
    mono_font.setStyleHint(QFont.StyleHint.Monospace)
    px_sz = tbl_font.pixelSize()
    mono_font.setPixelSize(max(11, px_sz if px_sz > 0 else 11))
    mono_fm = QFontMetrics(mono_font)

    hdr_font = QFont(hh.font())
    hdr_font.setWeight(QFont.Weight.DemiBold)
    hdr_fm = QFontMetrics(hdr_font)

    n_rows = min(int(table.rowCount()), int(max_rows))
    widths: list[int] = []
    for c in range(n_cols):
        floor = int(min_col_w)
        if min_widths is not None and c < len(min_widths):
            floor = max(floor, int(min_widths[c]))
        w = floor

        hdr_item = (
            table.horizontalHeaderItem(c)
            if hasattr(table, "horizontalHeaderItem")
            else None
        )
        hdr_txt = hdr_item.text() if hdr_item is not None else ""
        if hdr_txt:
            for ln in hdr_txt.splitlines() or [""]:
                w = max(w, hdr_fm.horizontalAdvance(ln) + int(header_pad))
        sec_sz = hh.sectionSizeFromContents(c)
        if sec_sz.isValid() and sec_sz.width() > 0:
            w = max(w, sec_sz.width() + 8)

        for r in range(n_rows):
            cw = table.cellWidget(r, c) if hasattr(table, "cellWidget") else None
            if cw is not None:
                hint_w = cw.sizeHint().width()
                if hint_w > 0:
                    w = max(w, hint_w + 14)
                continue
            it = table.item(r, c) if hasattr(table, "item") else None
            if it is None:
                continue
            txt = it.text()
            if not txt:
                continue
            it_font = it.font()
            use_fm = QFontMetrics(it_font) if it_font.bold() else cell_fm
            for ln in txt.splitlines() or [""]:
                w = max(
                    w,
                    use_fm.horizontalAdvance(ln) + int(cell_pad),
                    mono_fm.horizontalAdvance(ln) + int(cell_pad),
                )

        if n_rows > 0 and hasattr(table, "sizeHintForColumn"):
            sh = int(table.sizeHintForColumn(c))
            if sh > 0:
                w = max(w, sh + 10)

        w = min(max(floor, w), max(floor, int(max_col_w)))
        table.setColumnWidth(c, w)
        widths.append(w)
    return widths


def polish_data_table(
    table: Any,
    *,
    row_height: int = 26,
    alternating: bool = True,
    show_vertical_header: bool | None = None,
    header_align: Qt.AlignmentFlag | None = None,
    show_grid: bool = True,
) -> None:
    """Apply unified EMFieldBench table chrome, row cadence, and headers."""
    table.setAlternatingRowColors(bool(alternating))
    table.setShowGrid(bool(show_grid))
    table.setFrameShape(QFrame.Shape.StyledPanel)
    table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    hh = table.horizontalHeader()
    hh.setHighlightSections(False)
    hh.setDefaultAlignment(
        header_align
        if header_align is not None
        else (Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    )
    vh = table.verticalHeader()
    vh.setHighlightSections(False)
    vh.setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
    vh.setMinimumSectionSize(min(int(row_height), 24))
    vh.setDefaultSectionSize(int(row_height))
    if show_vertical_header is not None:
        vh.setVisible(bool(show_vertical_header))


def polish_data_tree(
    tree: Any,
    *,
    alternating: bool = True,
    indentation: int = 16,
) -> None:
    """Apply unified EMFieldBench tree-table chrome and headers."""
    tree.setAlternatingRowColors(bool(alternating))
    tree.setUniformRowHeights(True)
    tree.setAllColumnsShowFocus(True)
    tree.setIndentation(int(indentation))
    tree.setFrameShape(QFrame.Shape.StyledPanel)
    tree.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    tree.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    hdr = tree.header()
    hdr.setHighlightSections(False)
    hdr.setDefaultAlignment(
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
    )


class HairlineSplitterHandle(QSplitterHandle):
    """6 px hit-target splitter handle painting a crisp 1 px hairline + grip."""

    def __init__(self, orientation: Qt.Orientation, parent: QSplitter) -> None:
        super().__init__(orientation, parent)
        self._hovered = False
        self._pressed = False
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setCursor(
            Qt.CursorShape.SplitHCursor
            if orientation == Qt.Orientation.Horizontal
            else Qt.CursorShape.SplitVCursor
        )

    def _palette(self) -> dict[str, Any]:
        sp = self.splitter()
        pal = getattr(sp, "_palette", None)
        return pal if isinstance(pal, dict) else DARK_PALETTE

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._pressed:
            self._pressed = False
            self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        pal = self._palette()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())
        horiz = self.orientation() == Qt.Orientation.Horizontal
        active = self._hovered or self._pressed

        line_col = QColor(
            pal.get("accent", "#2E8BFF")
            if active
            else pal.get("hairline", "#23252E")
        )
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(line_col)
        thickness = 2.0 if active else 1.0
        if horiz:
            p.drawRect(QRectF((w - thickness) * 0.5, 0.0, thickness, h))
        else:
            p.drawRect(QRectF(0.0, (h - thickness) * 0.5, w, thickness))

        # Subtle centered grip pill so side-panel resize edges are discoverable
        grip_col = QColor(
            pal.get("accent", "#2E8BFF")
            if active
            else pal.get("border", "#30333F")
        )
        p.setBrush(grip_col)
        if horiz and h >= 48.0:
            gw = 3.0 if active else 2.0
            gh = 30.0 if active else 22.0
            p.drawRoundedRect(
                QRectF((w - gw) * 0.5, (h - gh) * 0.5, gw, gh), 1.2, 1.2
            )
        elif not horiz and w >= 48.0:
            gw = 30.0 if active else 22.0
            gh = 3.0 if active else 2.0
            p.drawRoundedRect(
                QRectF((w - gw) * 0.5, (h - gh) * 0.5, gw, gh), 1.2, 1.2
            )
        p.end()


class HairlineSplitter(QSplitter):
    """QSplitter with an effortless 6 px grab zone and razor-clean 1 px line."""

    def __init__(
        self,
        orientation: Qt.Orientation = Qt.Orientation.Horizontal,
        parent: QWidget | None = None,
        *,
        palette: dict[str, Any] | None = None,
        handle_width: int = 6,
    ) -> None:
        super().__init__(orientation, parent)
        self._palette: dict[str, Any] = dict(palette or DARK_PALETTE)
        self.setObjectName("HairlineSplitter")
        self.setHandleWidth(int(handle_width))
        self.setChildrenCollapsible(False)

    def createHandle(self) -> QSplitterHandle:  # noqa: N802
        return HairlineSplitterHandle(self.orientation(), self)

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._palette = dict(palette or DARK_PALETTE)
        for idx in range(self.count()):
            h = self.handle(idx)
            if h is not None:
                h.update()
        self.update()


VIEWPORT_CORNER_RADIUS: float = 10.0


def build_rounded_region(
    width: int, height: int, radius: float = VIEWPORT_CORNER_RADIUS
) -> QRegion:
    """Return a smooth high-resolution rounded-rectangle ``QRegion`` mask."""
    if width <= 2 or height <= 2:
        return QRegion()
    r = max(0.0, min(float(radius), 0.5 * min(width, height)))
    path = QPainterPath()
    path.addRoundedRect(QRectF(0.0, 0.0, float(width), float(height)), r, r)
    return QRegion(path.toFillPolygon().toPolygon())


class _RoundedViewportOverlay(QWidget):
    """Mouse-transparent anti-aliased corner smoother over a viewport canvas.

    Paints smooth outer corner spandrels in the surrounding chart-section
    background (``panel_bg`` / ``window_bg``) without any harsh 1-bit ``setMask``
    staircase or unwanted box border.
    """

    def __init__(
        self,
        parent: QWidget,
        *,
        palette: dict[str, Any] | None = None,
        radius: float = VIEWPORT_CORNER_RADIUS,
        show_border: bool = False,
    ) -> None:
        super().__init__(parent)
        self._pal: dict[str, Any] = dict(palette or DARK_PALETTE)
        self._radius = float(radius)
        self._show_border = bool(show_border)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = dict(palette or DARK_PALETTE)
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        w, h = float(self.width()), float(self.height())
        if w <= 2.0 or h <= 2.0:
            return
        r = max(0.0, min(self._radius, 0.5 * min(w, h)))
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Fill only the 4 anti-aliased outer corner spandrels in the exact chart-section bg
        outer = QPainterPath()
        outer.addRect(QRectF(0.0, 0.0, w, h))
        inner = QPainterPath()
        inset = 0.5 if self._show_border else 0.0
        inner.addRoundedRect(
            QRectF(inset, inset, w - 2.0 * inset, h - 2.0 * inset), r, r
        )
        spandrels = outer.subtracted(inner)
        surround = str(
            self._pal.get(
                "panel_bg",
                self._pal.get("window_bg", "#111216"),
            )
        )
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(surround))
        p.drawPath(spandrels)

        if self._show_border:
            border_col = str(
                self._pal.get("hairline", self._pal.get("border", "#262934"))
            )
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(border_col), 1.0))
            p.drawPath(inner)
        p.end()


class RoundedViewportDecorator(QObject):
    """Applies smooth anti-aliased rounded corners (no jagged mask) to any canvas."""

    def __init__(
        self,
        canvas: QWidget,
        *,
        palette: dict[str, Any] | None = None,
        radius: float = VIEWPORT_CORNER_RADIUS,
        show_border: bool = False,
    ) -> None:
        super().__init__(canvas)
        self._canvas = canvas
        self._radius = float(radius)
        self._show_border = bool(show_border)
        self._overlay = _RoundedViewportOverlay(
            canvas,
            palette=palette,
            radius=self._radius,
            show_border=self._show_border,
        )
        canvas.clearMask()
        canvas.installEventFilter(self)
        self.sync()

    @property
    def radius(self) -> float:
        return self._radius

    @property
    def show_border(self) -> bool:
        return self._show_border

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._overlay.set_palette(palette)

    def sync(self) -> None:
        w, h = self._canvas.width(), self._canvas.height()
        if w > 2 and h > 2:
            self._overlay.setGeometry(0, 0, w, h)
            self._overlay.raise_()
            self._overlay.show()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if obj is self._canvas and event.type() in (
            QEvent.Type.Resize,
            QEvent.Type.Show,
            QEvent.Type.Polish,
        ):
            self.sync()
        return False


def install_rounded_viewport(
    canvas: QWidget,
    *,
    palette: dict[str, Any] | None = None,
    radius: float = VIEWPORT_CORNER_RADIUS,
    show_border: bool = False,
) -> RoundedViewportDecorator:
    """Attach smooth anti-aliased rounded corners to an OpenGL or Matplotlib canvas."""
    return RoundedViewportDecorator(
        canvas, palette=palette, radius=radius, show_border=show_border
    )
