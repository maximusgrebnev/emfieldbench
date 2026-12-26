"""Calibrated desktop IDE themes for AntFieldBench's PySide6 GUI.

Provides four calibrated palettes:
- ``dark``       — Midnight Dark (System Blue #0A84FF)
- ``dark_gray``  — Graphite Dark (Neutral Studio Charcoal)
- ``light``      — Clean Light (System Blue #007AFF)
- ``light_gray`` — Studio Aluminum (Low-Glare Light Gray)

Adapted from FilterBench ``ui/theme.py`` (Apache-2.0).
"""
from __future__ import annotations

import sys
from typing import Any

from ..runtime import ui_assets_dir

MONO_FONT_FAMILY: str = (
    "Menlo"
    if sys.platform == "darwin"
    else ("Consolas" if sys.platform == "win32" else "monospace")
)
UI_FONT_FAMILY: str = (
    '".AppleSystemUIFont"'
    if sys.platform == "darwin"
    else ('"Segoe UI"' if sys.platform == "win32" else "sans-serif")
)

_ASSETS_DIR = ui_assets_dir()


def _asset_url(name: str) -> str:
    return (ui_assets_dir() / name).as_posix()


DARK_PALETTE: dict[str, Any] = {
    "name": "dark",
    "label": "Dark",
    "is_dark": True,
    "window_bg": "#111216",
    "panel_bg": "#111216",
    "sidebar_bg": "#17181D",
    "toolbar_top": "#17181D",
    "toolbar_bot": "#17181D",
    "card_bg": "#1C1E24",
    "track_bg": "#1D1F26",
    "input_bg": "#1C1E24",
    "pill_bg": "#23252E",
    "border": "#30333F",
    "hairline": "#23252E",
    "text": "#ECEEF2",
    "muted": "#8E929E",
    "accent": "#2E8BFF",
    "accent_hover": "#52A0FF",
    "accent_fg": "#FFFFFF",
    "scroll_handle": "#3B3E4B",
    "scroll_hover": "#555A6B",
    "plot_bg": "#111216",
    "axes_bg": "#15161B",
    "grid": "#242731",
    "grid_major": "#3C4050",
    "spine": "#323644",
    "lobe_stroke": "#FF6B5B",
    "lobe_fill": "#FF6B5B",
    "smith_trace": "#5E9EFF",
    "smith_match": "#FF9F0A",
    "smith_gold": "#FFD60A",
    "smith_target": "#BF5AF2",
    "smith_low": "#30D158",
    "smith_high": "#FF6B5B",
    "r_trace": "#5E9EFF",
    "x_trace": "#FF9F0A",
    "swr_trace": "#30D158",
    "warn_bg": "rgba(255, 159, 10, 0.12)",
    "warn_fg": "#FFD60A",
    "warn_border": "rgba(255, 159, 10, 0.28)",
    "sync_bg": "rgba(48, 209, 88, 0.10)",
    "sync_fg": "#6EE78F",
    "sync_border": "rgba(48, 209, 88, 0.24)",
    "err_color": "#FF5A52",
    "vp_bg": "#111216",
    "table_bg": "#15171D",
    "table_alt_bg": "#191B22",
    "table_header_bg": "#1D2028",
    "table_grid": "#252834",
    "table_hover_bg": "#1D2028",
    "table_sel_bg": "#1C3252",
    "table_sel_inactive_bg": "#19263B",
    "table_sel_fg": "#ECEEF2",
    "popup_bg": "#1D1F26",
}

DARK_GRAY_PALETTE: dict[str, Any] = {
    "name": "dark_gray",
    "label": "Dark Gray",
    "is_dark": True,
    "window_bg": "#18181A",
    "panel_bg": "#18181A",
    "sidebar_bg": "#1F1F22",
    "toolbar_top": "#1F1F22",
    "toolbar_bot": "#1F1F22",
    "card_bg": "#252529",
    "track_bg": "#242428",
    "input_bg": "#242428",
    "pill_bg": "#2C2C31",
    "border": "#3B3B41",
    "hairline": "#2D2D33",
    "text": "#F0F0F4",
    "muted": "#9696A0",
    "accent": "#2E90FA",
    "accent_hover": "#53B1FD",
    "accent_fg": "#FFFFFF",
    "scroll_handle": "#4A4A52",
    "scroll_hover": "#666670",
    "plot_bg": "#18181A",
    "axes_bg": "#1C1C1F",
    "grid": "#2E2E34",
    "grid_major": "#46464F",
    "spine": "#3E3E46",
    "lobe_stroke": "#FF6B5B",
    "lobe_fill": "#FF6B5B",
    "smith_trace": "#60A5FA",
    "smith_match": "#FF9F0A",
    "smith_gold": "#FFD60A",
    "smith_target": "#BF5AF2",
    "smith_low": "#30D158",
    "smith_high": "#FF6B5B",
    "r_trace": "#60A5FA",
    "x_trace": "#FF9F0A",
    "swr_trace": "#30D158",
    "warn_bg": "rgba(255, 159, 10, 0.12)",
    "warn_fg": "#FFD60A",
    "warn_border": "rgba(255, 159, 10, 0.28)",
    "sync_bg": "rgba(48, 209, 88, 0.10)",
    "sync_fg": "#6EE78F",
    "sync_border": "rgba(48, 209, 88, 0.24)",
    "err_color": "#FF5A52",
    "vp_bg": "#18181A",
    "table_bg": "#1D1D21",
    "table_alt_bg": "#212126",
    "table_header_bg": "#26262C",
    "table_grid": "#2F2F37",
    "table_hover_bg": "#25252B",
    "table_sel_bg": "#223651",
    "table_sel_inactive_bg": "#202B3C",
    "table_sel_fg": "#F0F0F4",
    "popup_bg": "#25252B",
}

LIGHT_PALETTE: dict[str, Any] = {
    "name": "light",
    "label": "Light",
    "is_dark": False,
    "window_bg": "#FFFFFF",
    "panel_bg": "#FFFFFF",
    "sidebar_bg": "#FBFCFE",
    "toolbar_top": "#F8F9FB",
    "toolbar_bot": "#F8F9FB",
    "card_bg": "#F4F5F8",
    "track_bg": "#ECEEF2",
    "input_bg": "#FFFFFF",
    "pill_bg": "#ECEEF3",
    "border": "#D6DAE2",
    "hairline": "#E6E8EE",
    "text": "#18191D",
    "muted": "#666B75",
    "accent": "#007AFF",
    "accent_hover": "#0062CC",
    "accent_fg": "#FFFFFF",
    "scroll_handle": "#C2C7D0",
    "scroll_hover": "#969DA8",
    "plot_bg": "#FFFFFF",
    "axes_bg": "#FAFBFC",
    "grid": "#E2E5EC",
    "grid_major": "#B0B7C4",
    "spine": "#B4BBC6",
    "lobe_stroke": "#C62828",
    "lobe_fill": "#D70015",
    "smith_trace": "#0055D4",
    "smith_match": "#D97706",
    "smith_gold": "#CA8A04",
    "smith_target": "#9333EA",
    "smith_low": "#14804A",
    "smith_high": "#C62828",
    "r_trace": "#0055D4",
    "x_trace": "#C2410C",
    "swr_trace": "#14804A",
    "warn_bg": "rgba(217, 119, 6, 0.10)",
    "warn_fg": "#9A5B00",
    "warn_border": "rgba(217, 119, 6, 0.24)",
    "sync_bg": "rgba(20, 128, 74, 0.08)",
    "sync_fg": "#116B3A",
    "sync_border": "rgba(20, 128, 74, 0.22)",
    "err_color": "#D70015",
    "vp_bg": "#FAFBFC",
    "table_bg": "#FFFFFF",
    "table_alt_bg": "#F8F9FC",
    "table_header_bg": "#F1F3F7",
    "table_grid": "#E4E7EE",
    "table_hover_bg": "#F3F5F9",
    "table_sel_bg": "#DFEEFF",
    "table_sel_inactive_bg": "#EBF3FD",
    "table_sel_fg": "#18191D",
    "popup_bg": "#FFFFFF",
}

LIGHT_GRAY_PALETTE: dict[str, Any] = {
    "name": "light_gray",
    "label": "Light Gray",
    "is_dark": False,
    "window_bg": "#ECEEF2",
    "panel_bg": "#ECEEF2",
    "sidebar_bg": "#F4F6F9",
    "toolbar_top": "#E6E9EF",
    "toolbar_bot": "#E6E9EF",
    "card_bg": "#F4F5F8",
    "track_bg": "#D8DCE4",
    "input_bg": "#F8F9FB",
    "pill_bg": "#DDE1E8",
    "border": "#C1C6D0",
    "hairline": "#D1D5DE",
    "text": "#1D1D1F",
    "muted": "#52565E",
    "accent": "#007AFF",
    "accent_hover": "#0062CC",
    "accent_fg": "#FFFFFF",
    "scroll_handle": "#A0A6B2",
    "scroll_hover": "#7B8290",
    "plot_bg": "#EEF0F4",
    "axes_bg": "#F7F8FA",
    "grid": "#C5CBD6",
    "grid_major": "#8C93A0",
    "spine": "#8C93A0",
    "lobe_stroke": "#B91C1C",
    "lobe_fill": "#C41224",
    "smith_trace": "#004BB5",
    "smith_match": "#B45309",
    "smith_gold": "#A16207",
    "smith_target": "#7E22CE",
    "smith_low": "#0F7643",
    "smith_high": "#B91C1C",
    "r_trace": "#004BB5",
    "x_trace": "#B45309",
    "swr_trace": "#0F7643",
    "warn_bg": "rgba(180, 83, 9, 0.12)",
    "warn_fg": "#8A4B00",
    "warn_border": "rgba(180, 83, 9, 0.30)",
    "sync_bg": "rgba(15, 118, 67, 0.10)",
    "sync_fg": "#0B5D32",
    "sync_border": "rgba(15, 118, 67, 0.26)",
    "err_color": "#C41224",
    "vp_bg": "#E4E7ED",
    "table_bg": "#F9FAFC",
    "table_alt_bg": "#F1F3F7",
    "table_header_bg": "#E3E6EE",
    "table_grid": "#D6DAE3",
    "table_hover_bg": "#EDF0F5",
    "table_sel_bg": "#D8E9FC",
    "table_sel_inactive_bg": "#E6EFFA",
    "table_sel_fg": "#1D1D1F",
    "popup_bg": "#FFFFFF",
}

THEMES: dict[str, dict[str, Any]] = {
    "dark": DARK_PALETTE,
    "dark_gray": DARK_GRAY_PALETTE,
    "light": LIGHT_PALETTE,
    "light_gray": LIGHT_GRAY_PALETTE,
}

THEME_ORDER: tuple[str, ...] = ("dark", "dark_gray", "light", "light_gray")


def get_palette(name: str) -> dict[str, Any]:
    """Look up a theme palette by key (defaults to DARK_PALETTE)."""
    return THEMES.get(name, DARK_PALETTE)


def build_qss(pal: dict[str, Any]) -> str:
    """Generate the calibrated Qt6 stylesheet from a theme palette."""
    accent_fg = pal.get("accent_fg", "#FFFFFF")
    warn_bg = pal.get("warn_bg", "rgba(255, 159, 10, 0.14)")
    warn_fg = pal.get("warn_fg", "#FFD60A")
    warn_border = pal.get("warn_border", "rgba(255, 159, 10, 0.34)")
    sync_bg = pal.get("sync_bg", "rgba(48, 209, 88, 0.12)")
    sync_fg = pal.get("sync_fg", "#6EE78F")
    sync_border = pal.get("sync_border", "rgba(48, 209, 88, 0.28)")
    tb_top = pal.get("toolbar_top", pal["panel_bg"])
    sidebar_bg = pal.get("sidebar_bg", pal["panel_bg"])
    track_bg = pal.get("track_bg", pal["input_bg"])
    pill_bg = pal.get("pill_bg", pal["card_bg"])
    hairline = pal.get("hairline", pal["border"])
    scroll_h = pal.get("scroll_handle", pal["border"])
    scroll_hov = pal.get("scroll_hover", pal["muted"])
    is_dark = bool(pal.get("is_dark", True))
    subtle_surface = (
        "rgba(255, 255, 255, 0.03)" if is_dark else "rgba(15, 23, 42, 0.03)"
    )
    table_bg = pal.get("table_bg", pal["input_bg"])
    table_alt_bg = pal.get("table_alt_bg", subtle_surface)
    table_header_bg = pal.get("table_header_bg", pal["card_bg"])
    table_grid = pal.get("table_grid", hairline)
    table_hover_bg = pal.get(
        "table_hover_bg",
        "#1D2028" if is_dark else "#F3F5F9",
    )
    table_sel_bg = pal.get(
        "table_sel_bg",
        "#1C3252" if is_dark else "#DFEEFF",
    )
    table_sel_inactive_bg = pal.get(
        "table_sel_inactive_bg",
        "#19263B" if is_dark else "#EBF3FD",
    )
    table_sel_fg = pal.get("table_sel_fg", pal["text"])
    popup_bg = pal.get("popup_bg", pal["card_bg"])
    err_bg = ("rgba(255, 69, 58, 0.14)" if is_dark
              else "rgba(215, 0, 21, 0.09)")
    err_border = ("rgba(255, 69, 58, 0.38)" if is_dark
                  else "rgba(215, 0, 21, 0.28)")
    err_fg = "#FF7A72" if is_dark else "#B80012"
    solv_bg = ("rgba(10, 132, 255, 0.16)" if is_dark
               else "rgba(0, 122, 255, 0.10)")
    solv_border = ("rgba(10, 132, 255, 0.38)" if is_dark
                   else "rgba(0, 122, 255, 0.28)")
    dis_bg = ("rgba(255, 255, 255, 0.04)" if is_dark
              else "rgba(0, 0, 0, 0.04)")
    dis_fg = ("rgba(242, 242, 247, 0.34)" if is_dark
              else "rgba(29, 29, 31, 0.35)")
    dis_bd = ("rgba(255, 255, 255, 0.07)" if is_dark
              else "rgba(0, 0, 0, 0.09)")
    dis_chk_bg = "#4A4E5A" if is_dark else "#B6BCC7"
    suf = "dark" if is_dark else "light"
    up_svg = _asset_url(f"arrow_up_{suf}.svg")
    dn_svg = _asset_url(f"arrow_down_{suf}.svg")
    chv_svg = _asset_url(f"chevron_down_{suf}.svg")
    ud_svg = _asset_url(f"chevrons_updown_{suf}.svg")
    chk_svg = _asset_url("check_white.svg")
    return f"""
    QMainWindow, QDialog, QWidget {{
        background-color: {pal['window_bg']};
        color: {pal['text']};
        font-family: {UI_FONT_FAMILY};
        font-size: 12px;
    }}
    QWidget#RowWrap, QWidget#SidebarInner, QWidget#TabPage,
    QWidget#AgPopoverHost {{
        background-color: transparent;
    }}
    QFrame#ComboPopupContainer {{
        background-color: transparent;
        border: none;
    }}
    QMenuBar {{
        background-color: {tb_top};
        color: {pal['text']};
        border-bottom: 1px solid {hairline};
        padding: 2px 8px;
    }}
    QMenuBar::item {{
        background: transparent;
        padding: 4px 10px;
        border-radius: 6px;
    }}
    QMenuBar::item:selected {{
        background-color: {pill_bg};
        color: {pal['accent']};
    }}
    QMenu {{
        background-color: {popup_bg};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 10px;
        padding: 5px;
    }}
    QMenu::item {{
        background-color: transparent;
        padding: 5px 22px 5px 12px;
        border-radius: 6px;
    }}
    QMenu::item:selected:enabled {{
        background-color: {pal['accent']};
        color: {accent_fg};
    }}
    QMenu::item:disabled {{
        color: {dis_fg};
        background-color: transparent;
    }}
    QMenu::separator {{
        height: 1px;
        background-color: {hairline};
        margin: 4px 8px;
    }}

    /* Unified Flat Header Toolbar (Antigravity aesthetic) */
    QFrame#HeaderBar {{
        background-color: {sidebar_bg};
        border-bottom: 1px solid {hairline};
    }}
    QFrame#ActivityPill {{
        background-color: {subtle_surface};
        border: 1px solid {hairline};
        border-radius: 7px;
    }}
    QFrame#ActivityPill[pending="true"] {{
        background-color: {warn_bg};
        border: 1px solid {warn_border};
    }}
    QFrame#ActivityPill[state="error"] {{
        background-color: {err_bg};
        border: 1px solid {err_border};
    }}
    QFrame#SegTrack {{
        background-color: {track_bg};
        border: none;
        border-radius: 7px;
    }}
    QFrame#WorkPane {{
        background-color: {pal['panel_bg']};
        border: none;
        border-radius: 0px;
    }}
    QFrame#WorkPane[sidebar="true"], QFrame#SidebarPane {{
        background-color: {sidebar_bg};
        border: none;
        border-radius: 0px;
    }}
    QFrame#PendingBanner {{
        background-color: {sync_bg};
        border-bottom: 1px solid {sync_border};
    }}
    QFrame#PendingBanner[pending="true"] {{
        background-color: {warn_bg};
        border-bottom: 1px solid {warn_border};
    }}
    QFrame#PendingBanner[state="solving"] {{
        background-color: {solv_bg};
        border-bottom: 1px solid {solv_border};
    }}
    QFrame#PendingBanner[state="error"] {{
        background-color: {err_bg};
        border-bottom: 1px solid {err_border};
    }}
    QLabel#BannerBadge {{
        background-color: {sync_fg};
        color: {"#111318" if is_dark else "#FFFFFF"};
        border-radius: 4px;
        padding: 1px 7px;
        font-size: 9.5px;
        font-weight: 800;
        letter-spacing: 0.5px;
    }}
    QLabel#BannerBadge[pending="true"] {{
        background-color: {warn_fg};
        color: {"#111318" if is_dark else "#FFFFFF"};
    }}
    QLabel#BannerBadge[state="solving"] {{
        background-color: {pal['accent']};
        color: {accent_fg};
    }}
    QLabel#BannerBadge[state="error"] {{
        background-color: {err_fg};
        color: #FFFFFF;
    }}
    QLabel#PendingLabel {{
        background-color: transparent;
        color: {sync_fg};
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel#PendingLabel[pending="true"] {{
        color: {warn_fg};
    }}
    QLabel#PendingLabel[state="solving"] {{
        color: {pal['accent']};
    }}
    QLabel#PendingLabel[state="error"] {{
        color: {err_fg};
    }}
    QLabel#BannerMeta {{
        background-color: transparent;
        color: {pal['muted']};
        font-family: {MONO_FONT_FAMILY};
        font-size: 10.5px;
        font-weight: 600;
    }}
    QProgressBar#BannerProgress {{
        background-color: {track_bg};
        border: 1px solid {hairline};
        border-radius: 4px;
        text-align: center;
    }}
    QProgressBar#BannerProgress::chunk {{
        background-color: {pal['accent']};
        border-radius: 3px;
    }}
    QProgressBar#ViewProgress {{
        background-color: {track_bg};
        border: none;
        border-radius: 2px;
    }}
    QProgressBar#ViewProgress::chunk {{
        background-color: {pal['accent']};
        border-radius: 2px;
    }}
    QPushButton#BannerFixButton {{
        background-color: {warn_fg};
        color: {"#141519" if is_dark else "#FFFFFF"};
        border: none;
        border-radius: 5px;
        padding: 1px 10px;
        font-size: 10.5px;
        font-weight: 700;
    }}
    QPushButton#BannerFixButton:hover {{
        background-color: {pal['accent']};
        color: {accent_fg};
    }}
    QPushButton#BannerStopButton {{
        background-color: {err_bg};
        color: {err_fg};
        border: 1px solid {err_border};
        border-radius: 5px;
        padding: 1px 10px;
        font-size: 10.5px;
        font-weight: 700;
    }}
    QPushButton#BannerStopButton:hover {{
        background-color: {"#FF453A" if is_dark else "#D70015"};
        color: #FFFFFF;
        border-color: {"#FF453A" if is_dark else "#D70015"};
    }}
    QPushButton#BannerStopButton:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
    }}
    QComboBox#PresetCombo {{
        combobox-popup: 0;
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 7px;
        padding: 2px 24px 2px 9px;
        font-size: 11.5px;
        font-weight: 600;
    }}
    QComboBox#PresetCombo:enabled:hover {{
        border-color: {pal['accent']};
    }}
    QComboBox#PresetCombo:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
    }}
    QComboBox#CompactCombo {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 6px;
        padding: 1px 4px 1px 6px;
        min-height: 22px;
        max-height: 22px;
        font-size: 11px;
    }}
    QSpinBox#CompactSpin, QDoubleSpinBox#CompactSpin, QDoubleSpinBox#vf_spin {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 6px;
        padding: 1px 20px 1px 6px;
        min-height: 22px;
        max-height: 22px;
        font-size: 11px;
    }}
    QSpinBox#CompactSpin:disabled, QDoubleSpinBox#CompactSpin:disabled,
    QDoubleSpinBox#vf_spin:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
    }}
    QComboBox#CompactCombo::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 18px;
        border: none;
        background: transparent;
    }}
    QComboBox#CompactCombo:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
    }}
    QPushButton#PresetActionButton {{
        background-color: {pill_bg};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 7px;
        padding: 0px;
        font-size: 14px;
        font-weight: 700;
    }}
    QPushButton#PresetActionButton:enabled:hover {{
        border-color: {pal['accent']};
        color: {pal['accent']};
    }}
    QPushButton#PresetActionButton:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
    }}
    QPushButton#PaneActionButton {{
        background-color: {pill_bg};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 6px;
        padding: 1px 8px;
        font-size: 11px;
        font-weight: 600;
    }}
    QPushButton#PaneActionButton:enabled:hover {{
        border-color: {pal['accent']};
        color: {pal['accent']};
    }}
    QPushButton#PaneActionButton:checked {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border-color: {pal['accent']};
    }}
    QPushButton#PaneActionButton:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
    }}
    QPushButton#PaneActionButton::menu-indicator {{
        image: none;
        width: 0px;
    }}
    QLabel#HudValue {{
        background-color: transparent;
        color: {pal['text']};
        font-family: {MONO_FONT_FAMILY};
        font-size: 11px;
        font-weight: 600;
    }}
    QFrame#PresetCard, QFrame#InfoCard {{
        background-color: {subtle_surface};
        border: 1px solid {pal['border']};
        border-radius: 8px;
    }}
    QFrame#ContextHelpCard {{
        background-color: transparent;
        border: none;
        border-radius: 0px;
    }}
    QFrame#HelpTipBox {{
        background-color: transparent;
        border: none;
        border-top: 1px solid {hairline};
        border-radius: 0px;
    }}
    QFrame#KpiCard {{
        background-color: {subtle_surface};
        border: none;
        border-left: 2px solid {pal['accent']};
        border-radius: 6px;
    }}
    QScrollArea {{
        background-color: transparent;
        border: none;
    }}
    QWidget#TransparentBox, QFrame#InfoCard QWidget#CardBody {{
        background-color: transparent;
    }}
    QFrame#SectionHeaderBar {{
        background-color: {pill_bg};
        border: 1px solid {hairline};
        border-radius: 7px;
    }}
    QFrame#SectionHeaderBar:hover {{
        border-color: {pal['border']};
    }}
    QPushButton#SectionToggle {{
        background-color: transparent;
        border: none;
        border-radius: 5px;
        color: {pal['text']};
        font-size: 11.5px;
        font-weight: 700;
        letter-spacing: 0.25px;
        text-align: left;
        padding: 3px 8px 3px 4px;
    }}
    QPushButton#SectionToggle:enabled:hover {{
        color: {pal['accent']};
    }}
    QPushButton#SectionToggle:disabled {{
        color: {dis_fg};
    }}
    QPushButton#ChipBtn {{
        background-color: {pill_bg};
        color: {pal['text']};
        border: 1px solid {hairline};
        border-radius: 5px;
        padding: 1px 7px;
        font-size: 10.5px;
        font-weight: 600;
    }}
    QPushButton#ChipBtn:enabled:hover {{
        border-color: {pal['accent']};
    }}
    QPushButton#ChipBtn:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
    }}

    /* Sleek Thin Pill Scrollbars */
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px 1px;
    }}
    QScrollBar::handle:vertical {{
        background: {scroll_h};
        border-radius: 4px;
        min-height: 28px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {scroll_hov};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: transparent;
        height: 0px;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 8px;
        margin: 1px 2px;
    }}
    QScrollBar::handle:horizontal {{
        background: {scroll_h};
        border-radius: 4px;
        min-width: 28px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: {scroll_hov};
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: transparent;
        width: 0px;
    }}

    /* Section Dividers (Flat — no nested boxes) */
    QGroupBox {{
        background-color: transparent;
        border: none;
        border-top: 1px solid {hairline};
        border-radius: 0px;
        margin-top: 12px;
        padding: 12px 2px 4px 2px;
        font-weight: 600;
        color: {pal['text']};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 0px;
        padding: 0 6px 0 0;
        color: {pal['muted']};
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.5px;
    }}
    QLabel {{
        background-color: transparent;
        color: {pal['text']};
    }}
    QLabel:disabled {{
        color: {dis_fg};
    }}
    QLabel#MutedLabel {{
        color: {pal['muted']};
        font-size: 11px;
    }}
    QLabel#ActivityText {{
        background-color: transparent;
        color: {pal['text']};
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel#PaneCaption {{
        font-size: 10.5px;
        font-weight: 700;
        color: {pal['muted']};
        letter-spacing: 0.6px;
    }}
    QLabel#BrandTitle {{
        font-size: 14px;
        font-weight: 700;
        color: {pal['text']};
        letter-spacing: -0.2px;
    }}
    QLabel#BrandBadge {{
        background-color: {pill_bg};
        color: {pal['muted']};
        border: 1px solid {hairline};
        border-radius: 5px;
        padding: 1px 6px;
        font-size: 10px;
        font-weight: 600;
    }}
    QLabel#KpiValue {{
        font-family: {MONO_FONT_FAMILY};
        font-size: 12.5px;
        font-weight: 700;
        color: {pal['text']};
    }}
    QLabel#preset_info {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {hairline};
        border-radius: 8px;
        padding: 10px 12px;
        font-family: {MONO_FONT_FAMILY};
        font-size: 11px;
    }}

    /* Inputs & Controls */
    QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 7px;
        padding: 3px 8px;
        min-height: 22px;
    }}
    QSpinBox, QDoubleSpinBox, QComboBox {{
        padding-right: 22px;
    }}
    QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {{
        border-color: {scroll_hov};
    }}
    QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{
        border: 1.5px solid {pal['accent']};
    }}
    QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled,
    QLineEdit:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 20px;
        border: none;
        background: transparent;
    }}
    QComboBox::down-arrow {{
        image: url("{chv_svg}");
        width: 10px;
        height: 10px;
    }}
    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        width: 19px;
        border: none;
        border-left: 1px solid {hairline};
        border-top-right-radius: 6px;
        background: transparent;
        margin-top: 1px;
        margin-right: 1px;
    }}
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: border;
        subcontrol-position: bottom right;
        width: 19px;
        border: none;
        border-left: 1px solid {hairline};
        border-bottom-right-radius: 6px;
        background: transparent;
        margin-bottom: 1px;
        margin-right: 1px;
    }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
        image: url("{up_svg}");
        width: 8px;
        height: 5px;
    }}
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        image: url("{dn_svg}");
        width: 8px;
        height: 5px;
    }}
    QComboBox QAbstractItemView, QListView#ComboPopupList {{
        background-color: {popup_bg};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 9px;
        selection-background-color: {pal['accent']};
        selection-color: {accent_fg};
        padding: 4px;
        outline: 0px;
    }}
    QComboBox QAbstractItemView::item, QListView#ComboPopupList::item {{
        min-height: 24px;
        padding: 3px 10px;
        border-radius: 5px;
    }}
    QComboBox QAbstractItemView::item:disabled,
    QListView#ComboPopupList::item:disabled {{
        color: {dis_fg};
        background-color: transparent;
    }}
    QComboBox QAbstractItemView::item:selected:enabled,
    QListView#ComboPopupList::item:selected:enabled {{
        background-color: {pal['accent']};
        color: {accent_fg};
    }}

    /* Settings Dialog */
    QFrame#SettingsCard {{
        background-color: {pal['card_bg']};
        border: 1px solid {hairline};
        border-radius: 10px;
    }}
    QFrame#SettingsDivider {{
        background-color: {hairline};
        max-height: 1px;
        min-height: 1px;
        border: none;
    }}
    QLabel#SettingsSectionTitle {{
        font-size: 12.5px;
        font-weight: 700;
        color: {pal['text']};
        padding-left: 2px;
    }}
    QLabel#SettingsTitle {{
        font-size: 12.5px;
        font-weight: 500;
        color: {pal['text']};
    }}
    QLabel#SettingsDesc {{
        font-size: 11px;
        color: {pal['muted']};
    }}
    QComboBox#SettingsCombo {{
        background-color: transparent;
        color: {pal['text']};
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 3px 22px 3px 8px;
        font-size: 12px;
        font-weight: 500;
    }}
    QComboBox#SettingsCombo:enabled:hover {{
        background-color: {pill_bg};
        border-color: {hairline};
    }}
    QComboBox#SettingsCombo:disabled {{
        background-color: transparent;
        color: {dis_fg};
        border-color: transparent;
    }}
    QComboBox#SettingsCombo::down-arrow {{
        image: url("{ud_svg}");
        width: 11px;
        height: 13px;
    }}

    QPlainTextEdit#LogConsole {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {hairline};
        border-radius: 8px;
        font-family: {MONO_FONT_FAMILY};
        font-size: 11px;
        padding: 6px 8px;
    }}
    QLineEdit#CliBar {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {hairline};
        border-radius: 6px;
        font-family: {MONO_FONT_FAMILY};
        font-size: 11px;
        padding: 3px 8px;
        min-height: 20px;
    }}
    QTextBrowser {{
        background-color: {pal['card_bg']};
        color: {pal['text']};
        border: none;
    }}
    QCheckBox {{
        background-color: transparent;
        color: {pal['text']};
        spacing: 6px;
        padding-right: 6px;
        font-size: 11.5px;
    }}
    QCheckBox:disabled {{
        color: {dis_fg};
    }}
    QCheckBox::indicator {{
        width: 14px;
        height: 14px;
        border-radius: 4px;
        border: 1.5px solid {pal['border']};
        background-color: {pal['input_bg']};
    }}
    QCheckBox::indicator:hover {{
        border-color: {pal['accent']};
    }}
    QCheckBox::indicator:checked {{
        background-color: {pal['accent']};
        border-color: {pal['accent']};
        image: url("{chk_svg}");
    }}
    QCheckBox::indicator:disabled {{
        background-color: {dis_bg};
        border-color: {dis_bd};
    }}
    QCheckBox::indicator:checked:disabled {{
        background-color: {dis_chk_bg};
        border-color: {dis_chk_bg};
        image: url("{chk_svg}");
    }}

    /* Buttons */
    QPushButton {{
        background-color: {pill_bg};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 7px;
        padding: 5px 11px;
        font-weight: 600;
    }}
    QPushButton:enabled:hover {{
        border-color: {pal['accent']};
        color: {pal['accent']};
    }}
    QPushButton:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
    }}
    QPushButton#PrimaryButton {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border: 1px solid {pal['accent']};
        border-radius: 7px;
        padding: 4px 12px;
        font-size: 11.5px;
        font-weight: 600;
    }}
    QPushButton#PrimaryButton:enabled:hover {{
        background-color: {pal['accent_hover']};
        border-color: {pal['accent_hover']};
        color: {accent_fg};
    }}
    QPushButton#PrimaryButton:disabled {{
        background-color: {dis_bg};
        border-color: {dis_bd};
        color: {dis_fg};
    }}
    QPushButton#RunButton {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border: none;
        border-radius: 7px;
        padding: 4px 11px;
        font-size: 12px;
        font-weight: 700;
    }}
    QPushButton#RunButton:enabled:hover {{
        background-color: {pal['accent_hover']};
        color: {accent_fg};
    }}
    QPushButton#RunButton:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border: 1px solid {dis_bd};
    }}
    QPushButton#ToolButton {{
        background-color: transparent;
        color: {pal['text']};
        border: 1px solid transparent;
        border-radius: 7px;
        padding: 4px 9px;
        font-size: 11.5px;
        font-weight: 600;
    }}
    QPushButton#ToolButton:enabled:hover {{
        background-color: {pill_bg};
        border-color: {hairline};
        color: {pal['text']};
    }}
    QPushButton#ToolButton:checked {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border-color: {pal['accent']};
    }}
    QPushButton#ToolButton:checked:enabled:hover {{
        background-color: {pal['accent_hover']};
        color: {accent_fg};
        border-color: {pal['accent_hover']};
    }}
    QPushButton#ToolButton:disabled,
    QPushButton#ToolButton:checked:disabled {{
        background-color: transparent;
        color: {dis_fg};
        border-color: transparent;
    }}
    QPushButton#SegButton {{
        background-color: transparent;
        color: {pal['muted']};
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 2px 9px;
        font-size: 11px;
        font-weight: 600;
    }}
    QPushButton#SegButton:enabled:hover {{
        color: {pal['text']};
        background-color: {pill_bg};
    }}
    QPushButton#SegButton:checked {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border-color: {pal['accent']};
    }}
    QPushButton#SegButton:disabled,
    QPushButton#SegButton:checked:disabled {{
        background-color: transparent;
        color: {dis_fg};
        border-color: transparent;
    }}

    /* Sliders */
    QSlider {{
        background-color: transparent;
        border: none;
        min-height: 22px;
    }}
    QSlider::groove:horizontal {{
        height: 4px;
        border-radius: 2px;
        background-color: {pill_bg};
        border: 1px solid {pal['border']};
    }}
    QSlider::sub-page:horizontal {{
        height: 4px;
        border-radius: 2px;
        background-color: {pal['accent']};
        border: 1px solid {pal['accent']};
    }}
    QSlider::add-page:horizontal {{
        height: 4px;
        border-radius: 2px;
        background-color: {pill_bg};
        border: 1px solid {pal['border']};
    }}
    QSlider::handle:horizontal {{
        width: 14px;
        height: 14px;
        margin: -6px 0;
        border-radius: 7px;
        background-color: {pal['accent']};
        border: 1px solid {pal['accent']};
    }}
    QSlider::handle:horizontal:hover {{
        background-color: {pal['accent_hover']};
        border-color: {pal['accent_hover']};
    }}
    QSlider::groove:horizontal:disabled,
    QSlider::sub-page:horizontal:disabled,
    QSlider::add-page:horizontal:disabled {{
        background-color: {dis_bg};
        border-color: {dis_bd};
    }}
    QSlider::handle:horizontal:disabled {{
        background-color: {dis_chk_bg};
        border-color: {dis_bd};
    }}

    /* Modern Flat Underline Document Tabs (zero nested tab boxes) */
    QTabWidget::pane {{
        background-color: transparent;
        border: none;
        border-top: 1px solid {hairline};
        border-radius: 0px;
        top: 0px;
    }}
    QTabBar {{
        background: transparent;
    }}
    QTabBar::tab {{
        background-color: transparent;
        color: {pal['muted']};
        border: none;
        border-bottom: 2px solid transparent;
        border-radius: 0px;
        padding: 6px 8px;
        margin-right: 4px;
        margin-bottom: 0px;
        font-weight: 600;
        font-size: 11.5px;
    }}
    QTabBar::tab:hover:enabled {{
        color: {pal['text']};
        background-color: transparent;
    }}
    QTabBar::tab:selected {{
        background-color: transparent;
        color: {pal['text']};
        border-bottom: 2px solid {pal['accent']};
    }}
    QTabBar::tab:disabled {{
        color: {dis_fg};
        background-color: transparent;
        border: none;
    }}

    /* Tables & Tree Tables (Unified Antigravity Data Surface) */
    QTableWidget, QTableView, QTreeWidget, QTreeView {{
        background-color: {table_bg};
        alternate-background-color: {table_alt_bg};
        color: {pal['text']};
        gridline-color: {table_grid};
        border: 1px solid {hairline};
        border-radius: 7px;
        outline: 0px;
        selection-background-color: {table_sel_bg};
        selection-color: {table_sel_fg};
    }}
    QTableWidget, QTableView {{
        font-family: {MONO_FONT_FAMILY};
        font-size: 11px;
    }}
    QTreeWidget, QTreeView {{
        font-size: 11.5px;
    }}
    QTableWidget::item, QTableView::item {{
        padding: 2px 6px;
        border: none;
    }}
    QTreeWidget::item, QTreeView::item {{
        padding: 4px 6px;
        border: none;
    }}
    QTableWidget::item:hover, QTableView::item:hover,
    QTreeWidget::item:hover, QTreeView::item:hover,
    QTreeWidget::branch:hover, QTreeView::branch:hover {{
        background-color: {table_hover_bg};
    }}
    QTableWidget::item:selected:active, QTableView::item:selected:active,
    QTreeWidget::item:selected:active, QTreeView::item:selected:active {{
        background-color: {table_sel_bg};
        color: {table_sel_fg};
    }}
    QTableWidget::item:selected:!active, QTableView::item:selected:!active,
    QTreeWidget::item:selected:!active, QTreeView::item:selected:!active {{
        background-color: {table_sel_inactive_bg};
        color: {table_sel_fg};
    }}
    QTreeWidget::branch:selected:active, QTreeView::branch:selected:active {{
        background-color: {table_sel_bg};
    }}
    QTreeWidget::branch:selected:!active, QTreeView::branch:selected:!active {{
        background-color: {table_sel_inactive_bg};
    }}
    QTableWidget QLineEdit, QTableView QLineEdit {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1.5px solid {pal['accent']};
        border-radius: 0px;
        padding: 1px 5px;
        min-height: 18px;
    }}
    QTableWidget:disabled, QTableView:disabled,
    QTreeWidget:disabled, QTreeView:disabled {{
        background-color: {dis_bg};
        alternate-background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
        gridline-color: {dis_bd};
    }}
    QHeaderView {{
        background-color: {table_header_bg};
        border: none;
    }}
    QHeaderView::section {{
        background-color: {table_header_bg};
        color: {pal['muted']};
        border: none;
        border-bottom: 1px solid {pal['border']};
        border-right: 1px solid {table_grid};
        padding: 5px 8px;
        font-weight: 600;
        font-size: 11px;
    }}
    QHeaderView::section:horizontal:last {{
        border-right: none;
    }}
    QHeaderView::section:vertical {{
        background-color: {table_header_bg};
        color: {pal['muted']};
        border: none;
        border-bottom: 1px solid {table_grid};
        border-right: 1px solid {pal['border']};
        padding: 2px 6px;
        font-weight: 500;
        font-size: 10.5px;
    }}
    QHeaderView::section:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-bottom: 1px solid {dis_bd};
        border-right: 1px solid {dis_bd};
    }}
    QTableCornerButton::section {{
        background-color: {table_header_bg};
        border: none;
        border-bottom: 1px solid {pal['border']};
        border-right: 1px solid {pal['border']};
    }}

    /* Status Bar & Hairline Splitters */
    QStatusBar {{
        background-color: {sidebar_bg};
        color: {pal['muted']};
        border-top: 1px solid {hairline};
        font-family: {MONO_FONT_FAMILY};
        font-size: 11px;
    }}
    QSplitter::handle {{
        background-color: {hairline};
        height: 4px;
        width: 4px;
    }}
    QSplitter::handle:hover {{
        background-color: {pal['accent']};
        border-radius: 0px;
    }}
    QSplitter#HairlineSplitter::handle {{
        background-color: transparent;
        width: 6px;
        height: 6px;
    }}
    QSplitter#HairlineSplitter::handle:hover {{
        background-color: transparent;
    }}
    QToolTip {{
        background-color: {popup_bg};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 7px;
        padding: 4px 9px;
        font-size: 11.5px;
    }}
    """
