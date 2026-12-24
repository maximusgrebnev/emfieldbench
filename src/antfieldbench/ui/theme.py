"""Calibrated desktop IDE themes for AntFieldBench's PySide6 GUI.

Provides four calibrated palettes:
- ``dark``       — Midnight Dark (System Blue #0A84FF)
- ``dark_gray``  — Graphite Dark (Neutral Studio Charcoal)
- ``light``      — Clean Light (System Blue #007AFF)
- ``light_gray`` — Studio Aluminum (Low-Glare Light Gray)

Adapted from FilterBench ``ui/theme.py`` (Apache-2.0).
"""
from __future__ import annotations

from typing import Any

from ..runtime import ui_assets_dir

_ASSETS_DIR = ui_assets_dir()


def _asset_url(name: str) -> str:
    return (ui_assets_dir() / name).as_posix()


DARK_PALETTE: dict[str, Any] = {
    "name": "dark",
    "label": "Dark",
    "is_dark": True,
    "window_bg": "#141519",
    "panel_bg": "#1C1D22",
    "toolbar_top": "#262830",
    "toolbar_bot": "#1C1D23",
    "card_bg": "#23252C",
    "track_bg": "#16171C",
    "input_bg": "#17181D",
    "pill_bg": "#2A2D36",
    "border": "#333640",
    "hairline": "#2B2E37",
    "text": "#F5F5F7",
    "muted": "#9898A2",
    "accent": "#0A84FF",
    "accent_hover": "#409CFF",
    "accent_fg": "#FFFFFF",
    "scroll_handle": "#484B57",
    "scroll_hover": "#636776",
    "plot_bg": "#121318",
    "axes_bg": "#171920",
    "grid": "#2B2F3B",
    "grid_major": "#434857",
    "spine": "#3A3E4C",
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
    "warn_bg": "rgba(255, 159, 10, 0.14)",
    "warn_fg": "#FFD60A",
    "warn_border": "rgba(255, 159, 10, 0.34)",
    "sync_bg": "rgba(48, 209, 88, 0.12)",
    "sync_fg": "#6EE78F",
    "sync_border": "rgba(48, 209, 88, 0.28)",
    "err_color": "#FF453A",
    "vp_bg": "#141519",
}

DARK_GRAY_PALETTE: dict[str, Any] = {
    "name": "dark_gray",
    "label": "Dark Gray",
    "is_dark": True,
    "window_bg": "#1A1A1A",
    "panel_bg": "#222224",
    "toolbar_top": "#2D2D30",
    "toolbar_bot": "#232326",
    "card_bg": "#2B2B2E",
    "track_bg": "#1C1C1E",
    "input_bg": "#1F1F21",
    "pill_bg": "#323236",
    "border": "#3E3E42",
    "hairline": "#323236",
    "text": "#F2F2F7",
    "muted": "#9E9EA6",
    "accent": "#2E90FA",
    "accent_hover": "#53B1FD",
    "accent_fg": "#FFFFFF",
    "scroll_handle": "#525258",
    "scroll_hover": "#6E6E76",
    "plot_bg": "#171719",
    "axes_bg": "#1E1E20",
    "grid": "#323238",
    "grid_major": "#4C4C54",
    "spine": "#48484E",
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
    "warn_bg": "rgba(255, 159, 10, 0.14)",
    "warn_fg": "#FFD60A",
    "warn_border": "rgba(255, 159, 10, 0.34)",
    "sync_bg": "rgba(48, 209, 88, 0.12)",
    "sync_fg": "#6EE78F",
    "sync_border": "rgba(48, 209, 88, 0.28)",
    "err_color": "#FF453A",
    "vp_bg": "#1A1A1A",
}

LIGHT_PALETTE: dict[str, Any] = {
    "name": "light",
    "label": "Light",
    "is_dark": False,
    "window_bg": "#ECEEF2",
    "panel_bg": "#F5F6F8",
    "toolbar_top": "#FFFFFF",
    "toolbar_bot": "#F0F2F5",
    "card_bg": "#FFFFFF",
    "track_bg": "#E4E7EC",
    "input_bg": "#FFFFFF",
    "pill_bg": "#F0F2F6",
    "border": "#D1D5DC",
    "hairline": "#DFE2E8",
    "text": "#1D1D1F",
    "muted": "#6E6E73",
    "accent": "#007AFF",
    "accent_hover": "#0062CC",
    "accent_fg": "#FFFFFF",
    "scroll_handle": "#B8BEC8",
    "scroll_hover": "#8E96A4",
    "plot_bg": "#FFFFFF",
    "axes_bg": "#F8F9FB",
    "grid": "#D8DDE6",
    "grid_major": "#9EA6B4",
    "spine": "#A3AAB6",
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
    "warn_bg": "rgba(217, 119, 6, 0.11)",
    "warn_fg": "#9A5B00",
    "warn_border": "rgba(217, 119, 6, 0.30)",
    "sync_bg": "rgba(20, 128, 74, 0.09)",
    "sync_fg": "#116B3A",
    "sync_border": "rgba(20, 128, 74, 0.24)",
    "err_color": "#D70015",
    "vp_bg": "#F4F6F9",
}

LIGHT_GRAY_PALETTE: dict[str, Any] = {
    "name": "light_gray",
    "label": "Light Gray",
    "is_dark": False,
    "window_bg": "#D5D8DF",
    "panel_bg": "#E2E5EA",
    "toolbar_top": "#EEF0F4",
    "toolbar_bot": "#DFE2E8",
    "card_bg": "#ECEDF1",
    "track_bg": "#CFD3DC",
    "input_bg": "#F6F7F9",
    "pill_bg": "#E4E7ED",
    "border": "#BCC1CB",
    "hairline": "#C9CDD6",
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
    tb_bot = pal.get("toolbar_bot", pal["panel_bg"])
    track_bg = pal.get("track_bg", pal["input_bg"])
    pill_bg = pal.get("pill_bg", pal["card_bg"])
    hairline = pal.get("hairline", pal["border"])
    scroll_h = pal.get("scroll_handle", pal["border"])
    scroll_hov = pal.get("scroll_hover", pal["muted"])
    is_dark = bool(pal.get("is_dark", True))
    err_bg = ("rgba(255, 69, 58, 0.14)" if is_dark
              else "rgba(215, 0, 21, 0.09)")
    err_border = ("rgba(255, 69, 58, 0.38)" if is_dark
                  else "rgba(215, 0, 21, 0.28)")
    err_fg = "#FF7A72" if is_dark else "#B80012"
    solv_bg = ("rgba(10, 132, 255, 0.16)" if is_dark
               else "rgba(0, 122, 255, 0.10)")
    solv_border = ("rgba(10, 132, 255, 0.38)" if is_dark
                   else "rgba(0, 122, 255, 0.28)")
    dis_bg = ("rgba(255, 255, 255, 0.03)" if is_dark
              else "rgba(0, 0, 0, 0.03)")
    dis_fg = ("rgba(242, 242, 247, 0.32)" if is_dark
              else "rgba(29, 29, 31, 0.32)")
    dis_bd = ("rgba(255, 255, 255, 0.07)" if is_dark
              else "rgba(0, 0, 0, 0.08)")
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
        font-family: -apple-system, "SF Pro Text", BlinkMacSystemFont,
                     "Segoe UI", Inter, sans-serif;
        font-size: 12px;
    }}
    QWidget#RowWrap, QWidget#SidebarInner, QWidget#TabPage {{
        background-color: transparent;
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
        background-color: {pal['card_bg']};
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
    QMenu::item:selected {{
        background-color: {pal['accent']};
        color: {accent_fg};
    }}
    QMenu::separator {{
        height: 1px;
        background-color: {hairline};
        margin: 4px 8px;
    }}

    /* Unified Frosted Header Toolbar */
    QFrame#HeaderBar {{
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                    stop:0 {tb_top}, stop:1 {tb_bot});
        border-bottom: 1px solid {pal['border']};
    }}
    QFrame#ActivityPill {{
        background-color: {track_bg};
        border: 1px solid {pal['border']};
        border-radius: 8px;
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
        border: 1px solid {hairline};
        border-radius: 8px;
    }}
    QFrame#WorkPane {{
        background-color: {pal['panel_bg']};
        border: 1px solid {hairline};
        border-radius: 10px;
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
        font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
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
    QComboBox#PresetCombo:hover {{
        border-color: {pal['accent']};
    }}
    QComboBox#CompactCombo {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 6px;
        padding: 2px 4px 2px 6px;
        min-height: 20px;
        font-size: 11px;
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
    QPushButton#PresetActionButton:hover {{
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
    QPushButton#PaneActionButton:hover {{
        border-color: {pal['accent']};
        color: {pal['accent']};
    }}
    QPushButton#PaneActionButton:checked {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border-color: {pal['accent']};
    }}
    QLabel#HudValue {{
        background-color: transparent;
        color: {pal['text']};
        font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
        font-size: 11px;
        font-weight: 600;
    }}
    QFrame#PresetCard, QFrame#KpiCard, QFrame#InfoCard, QFrame#ContextHelpCard {{
        background-color: {pal['card_bg']};
        border: 1px solid {hairline};
        border-radius: 10px;
    }}
    QFrame#HelpTipBox {{
        background-color: {pill_bg};
        border: 1px solid {hairline};
        border-radius: 8px;
    }}
    QFrame#KpiCard {{
        border-left: 3px solid {pal['accent']};
    }}
    QScrollArea {{
        background-color: transparent;
        border: none;
    }}
    QWidget#TransparentBox, QFrame#InfoCard QWidget#CardBody {{
        background-color: transparent;
    }}
    QPushButton#SectionToggle {{
        background-color: transparent;
        border: none;
        color: {pal['muted']};
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.4px;
        text-align: left;
        padding: 2px 4px 2px 2px;
    }}
    QPushButton#SectionToggle:hover {{
        color: {pal['text']};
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
    QPushButton#ChipBtn:hover {{
        border-color: {pal['accent']};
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

    /* Section GroupBoxes & Labels */
    QGroupBox {{
        background-color: {pal['card_bg']};
        border: 1px solid {hairline};
        border-radius: 10px;
        margin-top: 14px;
        padding: 16px 10px 10px 10px;
        font-weight: 600;
        color: {pal['text']};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 10px;
        padding: 0 6px;
        color: {pal['muted']};
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.4px;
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
        font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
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
        font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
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
        background-color: {pal['card_bg']};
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
    QComboBox#SettingsCombo:hover {{
        background-color: {pill_bg};
        border-color: {hairline};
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
        font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
        font-size: 11px;
        padding: 6px 8px;
    }}
    QLineEdit#CliBar {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {hairline};
        border-radius: 6px;
        font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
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
    QPushButton:hover {{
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
    QPushButton#PrimaryButton:hover {{
        background-color: {pal['accent_hover']};
        border-color: {pal['accent_hover']};
        color: {accent_fg};
    }}
    QPushButton#PrimaryButton:disabled {{
        background-color: {dis_bg};
        border-color: {dis_bd};
        color: {pal['muted']};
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
    QPushButton#RunButton:hover {{
        background-color: {pal['accent_hover']};
        color: {accent_fg};
    }}
    QPushButton#ToolButton {{
        background-color: {pill_bg};
        color: {pal['text']};
        border: 1px solid {hairline};
        border-radius: 7px;
        padding: 4px 10px;
        font-size: 11.5px;
        font-weight: 600;
    }}
    QPushButton#ToolButton:enabled:hover {{
        border-color: {pal['accent']};
        color: {pal['accent']};
    }}
    QPushButton#ToolButton:checked {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border-color: {pal['accent']};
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
    QPushButton#SegButton:hover {{
        color: {pal['text']};
        background-color: {pill_bg};
    }}
    QPushButton#SegButton:checked {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border-color: {pal['accent']};
    }}

    /* Modern Flat Document Tabs */
    QTabWidget::pane {{
        background-color: {pal['card_bg']};
        border: 1px solid {hairline};
        border-radius: 8px;
        top: 2px;
    }}
    QTabBar {{
        background: transparent;
    }}
    QTabBar::tab {{
        background-color: transparent;
        color: {pal['muted']};
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 5px 11px;
        margin-right: 3px;
        margin-bottom: 2px;
        font-weight: 600;
        font-size: 11.5px;
    }}
    QTabBar::tab:hover {{
        color: {pal['text']};
        background-color: {pill_bg};
    }}
    QTabBar::tab:selected {{
        background-color: {pal['card_bg']};
        color: {pal['accent']};
        border: 1px solid {hairline};
    }}

    /* Tables */
    QTableWidget {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        gridline-color: {hairline};
        border: 1px solid {hairline};
        border-radius: 8px;
        font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
        font-size: 11px;
        selection-background-color: {pal['accent']};
        selection-color: {accent_fg};
    }}
    QHeaderView::section {{
        background-color: {pal['panel_bg']};
        color: {pal['muted']};
        border: none;
        border-bottom: 1px solid {hairline};
        border-right: 1px solid {hairline};
        padding: 5px 5px;
        font-weight: 600;
        font-size: 10.5px;
    }}
    QTableCornerButton::section {{
        background-color: {pal['panel_bg']};
        border: none;
        border-bottom: 1px solid {hairline};
        border-right: 1px solid {hairline};
    }}

    /* Status Bar & Splitters */
    QStatusBar {{
        background-color: {pal['panel_bg']};
        color: {pal['muted']};
        border-top: 1px solid {hairline};
        font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
        font-size: 11px;
    }}
    QSplitter::handle {{
        background-color: transparent;
        height: 6px;
        width: 6px;
    }}
    QSplitter::handle:hover {{
        background-color: {pal['accent']};
        border-radius: 3px;
    }}
    """
