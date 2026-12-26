"""Tests for geometry/preset-dependent disabled UI states and greyed-out QSS."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from antfieldbench.ui.theme import THEME_ORDER, build_qss, get_palette


def test_theme_qss_covers_all_disabled_widget_selectors() -> None:
    """Every styled button/tab/menu/table/slider class must declare explicit
    `:disabled` rules in all four themes so disabled controls always render grey."""
    required_selectors = (
        "QPushButton:disabled",
        "QPushButton#PrimaryButton:disabled",
        "QPushButton#RunButton:disabled",
        "QPushButton#ToolButton:disabled",
        "QPushButton#ToolButton:checked:disabled",
        "QPushButton#SegButton:disabled",
        "QPushButton#PresetActionButton:disabled",
        "QPushButton#PaneActionButton:disabled",
        "QPushButton#SectionToggle:disabled",
        "QPushButton#ChipBtn:disabled",
        "QTabBar::tab:disabled",
        "QMenu::item:disabled",
        "QTableWidget:disabled",
        "QHeaderView::section:disabled",
        "QSlider::groove:horizontal:disabled",
        "QSlider::handle:horizontal:disabled",
    )
    for tname in THEME_ORDER:
        qss = build_qss(get_palette(tname))
        for sel in required_selectors:
            assert sel in qss, f"Missing {sel!r} in theme {tname!r}"


def test_gui_capability_states_surface_single_wire_and_multiport() -> None:
    """Tabs, controls, and menus must disable and grey out strictly according
    to the active preset/geometry type and update dynamically on edits/undo."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        el_tabs, el_idx = win._tab_indices["tab_elements"]
        mp_tabs, mp_idx = win._tab_indices["tab_multiport"]

        # --- 1. Multi-source wire preset: Elements & Multi-Port both enabled ---
        win._load_preset_by_key("turnstile_2m", force_auto=False)
        app.processEvents()
        assert el_tabs.isTabEnabled(el_idx) is True
        assert mp_tabs.isTabEnabled(mp_idx) is True
        assert win.multiport_tab.compute_btn.isEnabled() is True
        assert win.multiport_tab.include_sweep_chk.isEnabled() is True
        assert win.multiport_tab.export_btn.isEnabled() is False
        assert win.src_edit_btn.isEnabled() is True
        assert win.src_del_btn.isEnabled() is True
        assert win._geom_del_btn.isEnabled() is True
        assert win.smith_resonate_btn.isEnabled() is True
        assert win.smith_clear_btn.isEnabled() is True
        assert win.smith_plot.is_scrub_enabled() is True
        assert win.v3d_chk_sources.isEnabled() is True
        assert win.v3d_anim_btn.isEnabled() is True
        assert win.tr_center_xy_btn.isEnabled() is True
        for k in (
            "m_match",
            "m_ladder",
            "m_pad",
            "m_optimizer",
            "m_param_scrub",
            "m_import_wires",
            "m_export_maa",
            "m_export_wires",
            "m_export_currents",
        ):
            assert win._menu_actions[k].isEnabled() is True, k
        # Pre-sweep touchstone/sweep exports stay disabled until swept
        assert win._menu_actions["m_export_s1p"].isEnabled() is False
        assert win._menu_actions["m_export_sweep"].isEnabled() is False
        assert win._menu_actions["m_undo"].isEnabled() is False
        assert win._menu_actions["m_redo"].isEnabled() is False

        # Navigate onto Elements and Multi-Port before switching to a 3D surface
        el_tabs.setCurrentIndex(el_idx)
        mp_tabs.setCurrentIndex(mp_idx)
        app.processEvents()

        # --- 2a. Multi-port 3D Solid Surface preset (38 integral RWG ports) ---
        # Elements tab stays enabled (read-only 3D RWG ports table);
        # Multi-Port / MIMO tab stays enabled for P >= 2 3D surfaces;
        # wire-only editing controls/tables/menus remain disabled!
        win._load_preset_by_key("leo_ku_hex_aesa_19el", force_auto=False)
        app.processEvents()
        assert el_tabs.isTabEnabled(el_idx) is True
        assert win._el_surf_ports_box.isHidden() is False
        assert win.surf_ports_table.rowCount() == 38
        assert win.el_splitter.isHidden() is True
        assert mp_tabs.isTabEnabled(mp_idx) is True
        assert win.multiport_tab.refusal_lbl.isHidden() is True
        assert win.multiport_tab.compute_btn.isEnabled() is True
        assert win.multiport_tab.include_sweep_chk.isEnabled() is True
        assert win.multiport_tab.export_btn.isEnabled() is False

        # Wire-only Elements controls all stay disabled on 3D surfaces
        for w in (
            win.src_edit_btn,
            win.src_add_btn,
            win.src_del_btn,
            win.ld_edit_btn,
            win.ld_add_btn,
            win.ld_del_btn,
            win.el_fit_btn,
            win.el_fit_width_btn,
            win.src_table,
            win.ld_table,
            win.circuit_widget,
            *win.el_quick_btns.values(),
        ):
            assert w.isEnabled() is False

        # Smith wire-matching actions + scrub disabled; feedline bar stays enabled
        for b in (
            win.smith_resonate_btn,
            win.smith_pad_btn,
            win.smith_ladder_btn,
            win.smith_apply_btn,
            win.smith_clear_btn,
        ):
            assert b.isEnabled() is False
        assert win.smith_plot.is_scrub_enabled() is False
        assert win.smith_feedline_bar.isEnabled() is True

        # Ground & 3D View surface guards (current animation + hotspots unlocked on 3D surfaces!)
        assert win.tr_center_xy_btn.isEnabled() is False
        assert win.tr_center_z_btn.isEnabled() is False
        assert win.v3d_chk_sources.isEnabled() is False
        assert win.v3d_anim_btn.isEnabled() is True
        assert win.v3d_phase_slider.isEnabled() is True
        assert win.v3d_scalar_combo.isEnabled() is True
        assert win.v3d_hotspots_chk.isEnabled() is True

        # Wire-only menus disabled; surface-capable exports/tools stay enabled
        for k in (
            "m_match",
            "m_ladder",
            "m_pad",
            "m_optimizer",
            "m_param_scrub",
            "m_import_wires",
            "m_export_maa",
            "m_export_wires",
            "m_export_currents",
        ):
            assert win._menu_actions[k].isEnabled() is False, k
        for k in ("m_export_pdf", "m_export_farfield", "m_compare", "m_limits"):
            assert win._menu_actions[k].isEnabled() is True, k

        # --- 2b. Single-port 3D Solid Surface preset (1 integral RWG port) ---
        # Elements tab shows 1 integral port; Multi-Port tab is disabled & refused.
        mp_tabs.setCurrentIndex(mp_idx)
        app.processEvents()
        win._load_preset_by_key("surface_patch_2450", force_auto=False)
        app.processEvents()
        assert el_tabs.isTabEnabled(el_idx) is True
        assert win.surf_ports_table.rowCount() == 1
        assert mp_tabs.isTabEnabled(mp_idx) is False
        assert mp_tabs.currentIndex() != mp_idx
        assert mp_tabs.tabToolTip(mp_idx) != ""
        assert win.multiport_tab.refusal_lbl.isHidden() is False
        assert win.multiport_tab.compute_btn.isEnabled() is False
        assert win.multiport_tab.include_sweep_chk.isEnabled() is False
        assert win.multiport_tab.export_btn.isEnabled() is False

        # Russian translation updates capability tooltips cleanly
        win.set_lang("ru")
        app.processEvents()
        assert "3D" in win.el_note_lbl.text()
        assert "3D" in win.src_add_btn.toolTip()
        assert "порт" in mp_tabs.tabToolTip(mp_idx).lower()
        win.set_lang("en")
        app.processEvents()

        # --- 3. Single-source wire preset (1 wire, 1 source, 0 loads) ---
        win._load_preset_by_key("dipole_20m", force_auto=False)
        app.processEvents()
        assert el_tabs.isTabEnabled(el_idx) is True
        assert mp_tabs.isTabEnabled(mp_idx) is False
        assert win.multiport_tab.compute_btn.isEnabled() is False
        assert win.multiport_tab.include_sweep_chk.isEnabled() is False
        assert win._geom_del_btn.isEnabled() is False  # only 1 wire
        assert win.src_edit_btn.isEnabled() is True
        assert win.src_del_btn.isEnabled() is False  # only 1 source
        assert win.ld_edit_btn.isEnabled() is False  # 0 loads
        assert win.ld_del_btn.isEnabled() is False  # 0 loads
        assert win.tr_center_xy_btn.isEnabled() is True
        assert win.tr_center_z_btn.isEnabled() is True  # free space
        assert win.v3d_chk_ground.isEnabled() is False  # free space

        # --- 4. Dynamic edit: adding a 2nd source unlocks Multi-Port; Undo re-locks ---
        dd = win.doc.to_dict()
        dd["antennas"][0]["wires"].append(
            {
                "id": 2,
                "p1": {"x": -5.0, "y": 2.0, "z": 0.0},
                "p2": {"x": 5.0, "y": 2.0, "z": 0.0},
                "radius_mm": 1.0,
                "seg": 21,
            }
        )
        dd["antennas"][0]["sources"].append(
            {"wire": 2, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 0.0}
        )
        assert win.apply_candidate(dd, "add second driven element") is True
        app.processEvents()
        assert mp_tabs.isTabEnabled(mp_idx) is True
        assert win.multiport_tab.compute_btn.isEnabled() is True
        assert win.src_del_btn.isEnabled() is True
        assert win._geom_del_btn.isEnabled() is True
        assert win._menu_actions["m_undo"].isEnabled() is True

        assert win.undo() is True
        app.processEvents()
        assert mp_tabs.isTabEnabled(mp_idx) is False
        assert win.multiport_tab.compute_btn.isEnabled() is False
        assert win.src_del_btn.isEnabled() is False
        assert win._menu_actions["m_redo"].isEnabled() is True
    finally:
        win.close()


def test_settings_dialog_combos_do_not_truncate_theme_or_labels_en_ru() -> None:
    """Right-aligned Settings combos (Color Theme, Language, Layout, Zref) must
    never elide their items (e.g. 'Dark Gray' -> 'Dark G...') in EN or RU."""
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionComboBox

    from antfieldbench.settings import AppSettings
    from antfieldbench.ui.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])
    for lang, theme in (("en", "dark_gray"), ("ru", "light_gray")):
        dlg = SettingsDialog(
            AppSettings(language=lang, theme=theme),
            palette=get_palette(theme),
            lang=lang,
        )
        try:
            dlg.show()
            app.processEvents()
            for name, cb in (
                ("cb_language", dlg.cb_language),
                ("cb_theme", dlg.cb_theme),
                ("cb_layout", dlg.cb_layout),
                ("cb_zref", dlg.cb_zref),
            ):
                opt = QStyleOptionComboBox()
                cb.initStyleOption(opt)
                edit_rect = cb.style().subControlRect(
                    QStyle.ComplexControl.CC_ComboBox,
                    opt,
                    QStyle.SubControl.SC_ComboBoxEditField,
                    cb,
                )
                avail_w = edit_rect.adjusted(0, 0, -2, 0).width()
                fm = cb.fontMetrics()
                for i in range(cb.count()):
                    txt = cb.itemText(i)
                    elided = fm.elidedText(
                        txt, Qt.TextElideMode.ElideRight, max(0, avail_w)
                    )
                    assert elided == txt, (
                        f"{lang}/{name}[{i}] truncated: {txt!r} -> {elided!r} "
                        f"(need {fm.horizontalAdvance(txt)}, avail {avail_w})"
                    )
        finally:
            dlg.close()

