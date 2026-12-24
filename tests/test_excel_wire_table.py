"""Tests for Excel-like wire table transforms, clipboard I/O, and XLSX/CSV import/export."""
from __future__ import annotations

import math
import zipfile
from pathlib import Path

import pytest

from antfieldbench.io.project import new_default_project
from antfieldbench.io.wires_table import (
    apply_imported_wires,
    export_wires_table,
    format_tsv_selection,
    import_wires_table,
    parse_tsv_clipboard,
)
from antfieldbench.model.elements import transform_wire_cells
from antfieldbench.ui.i18n import has_cyrillic


def _wire_len(w: dict) -> float:
    return math.dist(
        (w["p1"]["x"], w["p1"]["y"], w["p1"]["z"]),
        (w["p2"]["x"], w["p2"]["y"], w["p2"]["z"]),
    )


def _sample_three_wire_doc() -> dict:
    dd = new_default_project().to_dict()
    dd["antennas"][0]["wires"] = [
        {
            "id": 1,
            "p1": {"x": 0.0, "y": -5.0, "z": 10.0},
            "p2": {"x": 0.0, "y": 5.0, "z": 10.0},
            "radius_mm": 1.5,
            "seg": 41,
        },
        {
            "id": 2,
            "p1": {"x": 2.0, "y": -4.0, "z": 2.0},
            "p2": {"x": 2.0, "y": 4.0, "z": 2.0},
            "radius_mm": -2.0,
            "seg": 11,
        },
        {
            "id": 3,
            "p1": {"x": 4.0, "y": -3.0, "z": 4.0},
            "p2": {"x": 4.0, "y": 3.0, "z": 4.0},
            "radius_mm": 1.0,
            "seg": -1,
        },
    ]
    dd["antennas"][0]["sources"] = [
        {"wire": 1, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 0.0}
    ]
    return dd


def test_excel_transform_wire_cells_headless() -> None:
    dd = _sample_three_wire_doc()

    # Single column z1 (col 3) pct 150 -> only wire 1 p1.z changes
    d1 = transform_wire_cells(dd, [(1, 3)], op="pct", value=150)
    w1 = d1["antennas"][0]["wires"][0]
    assert w1["p1"]["z"] == pytest.approx(15.0)
    assert w1["p2"]["z"] == pytest.approx(10.0)
    assert d1["antennas"][0]["wires"][1]["p1"]["z"] == pytest.approx(2.0)

    # Multi-column z1 + z2 (cols 3, 6) across wires 1 and 2 with mul 2.0
    cells = [(1, 3), (1, 6), (2, 3), (2, 6)]
    d2 = transform_wire_cells(dd, cells, op="mul", value=2.0)
    assert d2["antennas"][0]["wires"][0]["p1"]["z"] == pytest.approx(20.0)
    assert d2["antennas"][0]["wires"][0]["p2"]["z"] == pytest.approx(20.0)
    assert d2["antennas"][0]["wires"][1]["p1"]["z"] == pytest.approx(4.0)
    assert d2["antennas"][0]["wires"][1]["p2"]["z"] == pytest.approx(4.0)
    assert d2["antennas"][0]["wires"][2]["p1"]["z"] == pytest.approx(4.0)

    # add & set on col 3
    d_add = transform_wire_cells(dd, [(1, 3)], op="add", value=0.5)
    assert d_add["antennas"][0]["wires"][0]["p1"]["z"] == pytest.approx(10.5)
    d_set = transform_wire_cells(dd, [(1, 3)], op="set", value=4.0)
    assert d_set["antennas"][0]["wires"][0]["p1"]["z"] == pytest.approx(4.0)

    # L [m] (col 9) pct 80 -> rescales around midpoint
    orig_len = _wire_len(dd["antennas"][0]["wires"][0])
    d_len = transform_wire_cells(dd, [(1, 9)], op="pct", value=80)
    w_len = d_len["antennas"][0]["wires"][0]
    assert _wire_len(w_len) == pytest.approx(0.8 * orig_len)
    assert (w_len["p1"]["y"] + w_len["p2"]["y"]) * 0.5 == pytest.approx(0.0)

    # Full-row selection (cols 1..10) mul 2.0 -> NOT double-scaled
    full_row = [(1, c) for c in range(1, 11)]
    d_full = transform_wire_cells(dd, full_row, op="mul", value=2.0)
    assert _wire_len(d_full["antennas"][0]["wires"][0]) == pytest.approx(2.0 * orig_len)

    # Ø [mm] (col 10) pct 50 on wire 2 -> preserves negative taper sign
    d_diam = transform_wire_cells(dd, [(2, 10)], op="pct", value=50)
    assert d_diam["antennas"][0]["wires"][1]["radius_mm"] == pytest.approx(-1.0)

    # proportional=True without vs with diameter column selected
    d_p_nod = transform_wire_cells(dd, [(1, 3), (1, 6)], op="pct", value=50, proportional=True)
    assert _wire_len(d_p_nod["antennas"][0]["wires"][0]) == pytest.approx(0.5 * orig_len)
    assert d_p_nod["antennas"][0]["wires"][0]["radius_mm"] == pytest.approx(1.5)
    assert _wire_len(d_p_nod["antennas"][0]["wires"][1]) == pytest.approx(
        _wire_len(dd["antennas"][0]["wires"][1])
    )

    d_p_d = transform_wire_cells(dd, [(1, 3), (1, 10)], op="pct", value=50, proportional=True)
    assert _wire_len(d_p_d["antennas"][0]["wires"][0]) == pytest.approx(0.5 * orig_len)
    assert d_p_d["antennas"][0]["wires"][0]["radius_mm"] == pytest.approx(0.75)

    # Read-only col 0 only, invalid op, non-positive radius scale factor
    with pytest.raises(ValueError):
        transform_wire_cells(dd, [(1, 0)], op="mul", value=2.0)
    with pytest.raises(ValueError):
        transform_wire_cells(dd, [(1, 3)], op="pow", value=2.0)
    with pytest.raises(ValueError):
        transform_wire_cells(dd, [(1, 7)], op="mul", value=0.0)


def test_excel_wires_table_io_roundtrip_and_compat(tmp_path: Path) -> None:
    dd = _sample_three_wire_doc()
    dd["antennas"][0]["wires"] = dd["antennas"][0]["wires"][:2]
    dd["antennas"][0]["loads"] = [
        {"kind": "R", "wire": 99, "pulse": "C0", "params": {"r_ohm": 50.0}},
        {"kind": "R", "wire": 1, "pulse": "C0", "params": {"r_ohm": 10.0}},
    ]

    # 1. XLSX export + ZIP structure + roundtrip
    xlsx_path = tmp_path / "wires.xlsx"
    assert export_wires_table(dd, xlsx_path) == 2
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        names = set(zf.namelist())
        for req in (
            "[Content_Types].xml",
            "xl/workbook.xml",
            "xl/styles.xml",
            "xl/worksheets/sheet1.xml",
        ):
            assert req in names
    parsed_xlsx = import_wires_table(xlsx_path)
    assert len(parsed_xlsx) == 2
    for orig, imp in zip(dd["antennas"][0]["wires"], parsed_xlsx, strict=True):
        assert imp["id"] == orig["id"]
        assert imp["p1"]["y"] == pytest.approx(orig["p1"]["y"])
        assert imp["p2"]["z"] == pytest.approx(orig["p2"]["z"])
        assert imp["radius_mm"] == pytest.approx(orig["radius_mm"])
        assert imp["seg"] == orig["seg"]

    # 2. Synthetic Excel XLSX with sharedStrings.xml and sparse cell refs
    ss_xlsx = tmp_path / "shared_strings.xlsx"
    headers = ["id", "x1", "y1", "z1", "x2", "y2", "z2", "r [mm]", "seg"]
    si = "".join(f"<si><t>{h}</t></si>" for h in headers)
    shared = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"{si}</sst>"
    )
    h_cells = "".join(
        f'<c r="{chr(65 + i)}1" t="s"><v>{i}</v></c>' for i in range(len(headers))
    )
    # Row 2 omits empty D2/E2? Provide all coords but sparse order to test ref mapping
    row2 = (
        '<c r="A2"><v>7</v></c><c r="B2"><v>0</v></c><c r="C2"><v>-1.5</v></c>'
        '<c r="D2"><v>3</v></c><c r="F2"><v>1.5</v></c><c r="E2"><v>0</v></c>'
        '<c r="G2"><v>3</v></c><c r="H2"><v>2.5</v></c><c r="I2"><v>15</v></c>'
    )
    sheet = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData><row r="1">{h_cells}</row><row r="2">{row2}</row></sheetData>'
        "</worksheet>"
    )
    wb = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/'
        '2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>'
    )
    with zipfile.ZipFile(ss_xlsx, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/workbook.xml", wb)
        zf.writestr("xl/_rels/workbook.xml.rels", rels)
        zf.writestr("xl/sharedStrings.xml", shared)
        zf.writestr("xl/worksheets/sheet1.xml", sheet)
    parsed_ss = import_wires_table(ss_xlsx)
    assert len(parsed_ss) == 1
    assert parsed_ss[0]["id"] == 7
    assert parsed_ss[0]["p1"]["y"] == pytest.approx(-1.5)
    assert parsed_ss[0]["p2"]["y"] == pytest.approx(1.5)
    assert parsed_ss[0]["radius_mm"] == pytest.approx(2.5)
    assert parsed_ss[0]["seg"] == 15

    # 3. CSV UTF-8-SIG roundtrip
    csv_path = tmp_path / "wires.csv"
    assert export_wires_table(dd, csv_path) == 2
    raw = csv_path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    assert "Ø [mm]" in raw.decode("utf-8-sig").splitlines()[0]
    parsed_csv = import_wires_table(csv_path)
    assert len(parsed_csv) == 2

    # 4. European semicolon CSV with decimal commas
    eu_csv = tmp_path / "eu.csv"
    eu_csv.write_text(
        "id;x1;y1;z1;x2;y2;z2;r [mm];seg\n1;0;0;1,25;0;2,5;1,25;1,5;11\n",
        encoding="utf-8",
    )
    parsed_eu = import_wires_table(eu_csv)
    assert len(parsed_eu) == 1
    assert parsed_eu[0]["p1"]["z"] == pytest.approx(1.25)
    assert parsed_eu[0]["p2"]["y"] == pytest.approx(2.5)
    assert parsed_eu[0]["radius_mm"] == pytest.approx(1.5)

    # 5. Clipboard TSV roundtrip
    tsv = format_tsv_selection([["1", "2.5"], ["3", "4.0"]])
    assert parse_tsv_clipboard(tsv) == [["1", "2.5"], ["3", "4.0"]]

    # 6. apply_imported_wires append & replace source/load repair & surface guard
    appended = apply_imported_wires(dd, parsed_eu, append=True)
    assert len(appended["antennas"][0]["wires"]) == 3
    assert appended["antennas"][0]["wires"][2]["id"] == 3

    replaced = apply_imported_wires(dd, parsed_ss, append=False)
    assert replaced["antennas"][0]["sources"][0]["wire"] == 7
    assert replaced["antennas"][0]["sources"][0]["pulse"] == "C0"
    assert replaced["antennas"][0]["loads"] == []

    replaced_keep = apply_imported_wires(dd, parsed_xlsx, append=False)
    assert [ld["wire"] for ld in replaced_keep["antennas"][0]["loads"]] == [1]

    with pytest.raises(ValueError):
        apply_imported_wires({"antennas": [{"surface": {"kind": "dish"}}]}, parsed_eu)


def test_excel_wire_table_gui_multiselect_clipboard_and_io(tmp_path: Path) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QItemSelectionModel
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("yagi_5el_20m", force_auto=False)
        app.processEvents()
        n_rows = win.wire_table.rowCount()
        assert n_rows >= 3

        def _select_cells(pairs: list[tuple[int, int]]) -> None:
            sm = win.wire_table.selectionModel()
            model = win.wire_table.model()
            assert sm is not None and model is not None
            sm.clearSelection()
            for r, c in pairs:
                sm.select(model.index(r, c), QItemSelectionModel.SelectionFlag.Select)
            win._update_wire_selection_bar()

        # Friendly selection label states & op-aware placeholders
        _select_cells([])
        assert win.tbl_sel_lbl.text() == "Select cells"
        _select_cells([(0, 1)])
        assert win.tbl_sel_lbl.text() == "1 cell · 1 wire"
        _select_cells([(0, c) for c in range(1, 11)])
        assert win.tbl_sel_lbl.text() == "10 cells · 1 wire"
        assert "w)" not in win.tbl_sel_lbl.text()
        win.tbl_op_combo.setCurrentIndex(win.tbl_op_combo.findData("pct"))
        assert win.tbl_val_edit.placeholderText() == "100"
        win.tbl_op_combo.setCurrentIndex(win.tbl_op_combo.findData("mul"))
        assert win.tbl_val_edit.placeholderText() == "1.0"
        win.tbl_op_combo.setCurrentIndex(win.tbl_op_combo.findData("add"))
        assert win.tbl_val_edit.placeholderText() == "0"
        win.tbl_op_combo.setCurrentIndex(win.tbl_op_combo.findData("set"))
        assert win.tbl_val_edit.placeholderText() == "value"

        # Ensure non-zero Z first via batch add +2.0 on cols 3 and 6
        z_cells = [(r, c) for r in range(n_rows) for c in (3, 6)]
        _select_cells(z_cells)
        win.tbl_op_combo.setCurrentIndex(win.tbl_op_combo.findData("add"))
        win.tbl_val_edit.setText("2")
        win.tbl_apply_btn.click()
        orig_z = [
            (w.p1.z, w.p2.z) for w in win.doc.antennas[0].wires
        ]
        assert all(z1 != 0.0 and z2 != 0.0 for z1, z2 in orig_z)

        # Multi-column mul 1.5 on z1+z2 + selection preserved + undo/redo
        _select_cells(z_cells)
        assert win.tbl_apply_btn.isEnabled() is True
        assert win.tbl_sel_lbl.text() == f"{n_rows * 2} cells · {n_rows} wires"
        win.tbl_op_combo.setCurrentIndex(win.tbl_op_combo.findData("mul"))
        win.tbl_val_edit.setText("1.5")
        win.tbl_apply_btn.click()
        scaled_z = [(w.p1.z, w.p2.z) for w in win.doc.antennas[0].wires]
        for (oz1, oz2), (sz1, sz2) in zip(orig_z, scaled_z, strict=True):
            assert sz1 == pytest.approx(oz1 * 1.5)
            assert sz2 == pytest.approx(oz2 * 1.5)
        assert len(win.wire_table.selectedIndexes()) == n_rows * 2
        assert win.undo() is True
        for (oz1, oz2), w in zip(orig_z, win.doc.antennas[0].wires, strict=True):
            assert w.p1.z == pytest.approx(oz1)
            assert w.p2.z == pytest.approx(oz2)
        assert win.redo() is True

        # Length column (col 9) pct 90 on wire 0
        w0 = win.doc.antennas[0].wires[0]
        l0 = math.dist((w0.p1.x, w0.p1.y, w0.p1.z), (w0.p2.x, w0.p2.y, w0.p2.z))
        _select_cells([(0, 9)])
        win.tbl_op_combo.setCurrentIndex(win.tbl_op_combo.findData("pct"))
        win.tbl_val_edit.setText("90")
        win.tbl_apply_btn.click()
        w0_after = win.doc.antennas[0].wires[0]
        l0_after = math.dist(
            (w0_after.p1.x, w0_after.p1.y, w0_after.p1.z),
            (w0_after.p2.x, w0_after.p2.y, w0_after.p2.z),
        )
        assert l0_after == pytest.approx(0.9 * l0, rel=1e-4)

        # Proportional scale pct 80 on rows 0 & 1 only
        w_last_before = win.doc.antennas[0].wires[-1]
        ll_before = math.dist(
            (w_last_before.p1.x, w_last_before.p1.y, w_last_before.p1.z),
            (w_last_before.p2.x, w_last_before.p2.y, w_last_before.p2.z),
        )
        w1_before = win.doc.antennas[0].wires[1]
        l1_before = math.dist(
            (w1_before.p1.x, w1_before.p1.y, w1_before.p1.z),
            (w1_before.p2.x, w1_before.p2.y, w1_before.p2.z),
        )
        _select_cells([(0, 1), (1, 1)])
        win.tbl_prop_chk.setChecked(True)
        win.tbl_val_edit.setText("80")
        win.tbl_apply_btn.click()
        w1_after = win.doc.antennas[0].wires[1]
        l1_after = math.dist(
            (w1_after.p1.x, w1_after.p1.y, w1_after.p1.z),
            (w1_after.p2.x, w1_after.p2.y, w1_after.p2.z),
        )
        w_last_after = win.doc.antennas[0].wires[-1]
        ll_after = math.dist(
            (w_last_after.p1.x, w_last_after.p1.y, w_last_after.p1.z),
            (w_last_after.p2.x, w_last_after.p2.y, w_last_after.p2.z),
        )
        assert l1_after == pytest.approx(0.8 * l1_before, rel=1e-4)
        assert ll_after == pytest.approx(ll_before, rel=1e-6)

        # Clipboard copy/paste & read-only col 0 guard
        _select_cells([(0, 1), (0, 2)])
        tsv = win._copy_wire_table_selection()
        assert "\t" in tsv
        assert win._paste_wire_table_selection("1.25\t2.5") is True
        assert win.doc.antennas[0].wires[0].p1.x == pytest.approx(1.25)
        assert win.doc.antennas[0].wires[0].p1.y == pytest.approx(2.5)
        orig_id = win.doc.antennas[0].wires[0].id
        _select_cells([(0, 0)])
        assert win._paste_wire_table_selection("999\t3.75") is True
        assert win.doc.antennas[0].wires[0].id == orig_id
        assert win.doc.antennas[0].wires[0].p1.x == pytest.approx(3.75)

        # Multi-row delete in one undoable step (pick non-feed rows)
        feed_wids = {s.wire for s in win.doc.antennas[0].sources}
        del_rows = [
            r for r in range(win.wire_table.rowCount())
            if win._wire_id_for_row(r) not in feed_wids
        ][:2]
        assert len(del_rows) == 2
        n_before_del = win.wire_table.rowCount()
        _select_cells([(del_rows[0], 1), (del_rows[1], 1)])
        assert win.delete_selected_wire(auto_solve=False) is True
        assert win.wire_table.rowCount() == n_before_del - 2
        assert win.undo() is True
        assert win.wire_table.rowCount() == n_before_del

        # Export & import dialogs (.xlsx and .csv)
        xlsx_p = tmp_path / "gui_wires.xlsx"
        csv_p = tmp_path / "gui_wires.csv"
        assert win.export_wires_table_dialog(str(xlsx_p)) is True
        assert win.export_wires_table_dialog(str(csv_p)) is True
        assert xlsx_p.exists() and csv_p.exists()
        assert win.delete_wire_row(del_rows[0], auto_solve=False) is True
        assert win.wire_table.rowCount() == n_before_del - 1
        assert win.import_wires_table_dialog(str(xlsx_p)) is True
        assert win.wire_table.rowCount() == n_before_del

        # Surface hides geom_table_bar; wire doc shows it
        win._load_preset_by_key("surface_dish_2450", force_auto=False)
        assert win.geom_table_bar.isHidden() is True
        win._load_preset_by_key("yagi_5el_20m", force_auto=False)
        assert win.geom_table_bar.isHidden() is False

        # Dynamic EN/RU re-translation
        win.set_lang("ru")
        assert has_cyrillic(win.tbl_apply_btn.text())
        assert has_cyrillic(win.tbl_prop_chk.text())
        win.set_lang("en")
        assert not has_cyrillic(win.tbl_apply_btn.text())
    finally:
        win.close()
