"""Wire-table import/export (CSV/TSV/XLSX) built on the Python stdlib only.

The wire table is the flat, spreadsheet-friendly view of an antenna's wires:

``id, x1, y1, z1, x2, y2, z2, r [mm], seg, L [m], Ø [mm]``

Coordinates are in metres, radius/diameter in millimetres, ``L [m]`` and
``Ø [mm]`` are derived convenience columns.  Export writes UTF-8 CSV/TSV or a
hand-rolled OOXML ``.xlsx`` ZIP (no openpyxl/pandas).  Import is tolerant of
header aliases, European decimal commas, sparse rows and shared strings.
"""

from __future__ import annotations

import copy
import csv
import io
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

__all__ = [
    "WIRE_TABLE_COLUMNS",
    "wires_to_rows",
    "export_wires_csv",
    "export_wires_xlsx",
    "export_wires_table",
    "parse_wires_from_rows",
    "import_wires_csv",
    "import_wires_xlsx",
    "import_wires_table",
    "apply_imported_wires",
    "format_tsv_selection",
    "parse_tsv_clipboard",
]

# --------------------------------------------------------------------------
# Table layout
# --------------------------------------------------------------------------

WIRE_TABLE_COLUMNS: tuple[str, ...] = (
    "id", "x1", "y1", "z1", "x2", "y2", "z2", "r [mm]", "seg", "L [m]", "Ø [mm]",
)

# Minimum wire length (metres) accepted when parsing imported tables.
_MIN_WIRE_LENGTH = 1e-9


# --------------------------------------------------------------------------
# Export helpers
# --------------------------------------------------------------------------

def _fmt_value(v: Any) -> str:
    """Format a cell value losslessly-ish for text/OOXML output."""
    if isinstance(v, float):
        return f"{v:.10g}"
    return str(v)


def wires_to_rows(doc_dict: dict[str, Any]) -> list[list[Any]]:
    """Flatten ``doc_dict["antennas"][*]["wires"]`` into table rows."""
    rows: list[list[Any]] = []
    for ant in doc_dict.get("antennas") or []:
        for w in ant.get("wires") or []:
            p1 = (float(w["p1"]["x"]), float(w["p1"]["y"]), float(w["p1"]["z"]))
            p2 = (float(w["p2"]["x"]), float(w["p2"]["y"]), float(w["p2"]["z"]))
            r = float(w.get("radius_mm", 1.0))
            rows.append([
                int(w["id"]),
                float(p1[0]), float(p1[1]), float(p1[2]),
                float(p2[0]), float(p2[1]), float(p2[2]),
                r,
                int(w.get("seg", -1)),
                math.dist(p1, p2),
                2.0 * abs(r),
            ])
    return rows


def export_wires_csv(doc_dict: dict[str, Any], path: str | Path, *,
                     delimiter: str = ",") -> int:
    """Write the wire table as CSV/TSV; returns the wire count."""
    path = Path(path)
    if path.parent != Path(""):
        path.parent.mkdir(parents=True, exist_ok=True)
    rows = wires_to_rows(doc_dict)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh, delimiter=delimiter)
        writer.writerow(list(WIRE_TABLE_COLUMNS))
        for row in rows:
            writer.writerow([_fmt_value(v) for v in row])
    return len(rows)


def _col_letter(idx: int) -> str:
    """0-based column index -> Excel column letters (0->A, 25->Z, 26->AA)."""
    letters = ""
    n = idx + 1
    while n:
        n, rem = divmod(n - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def _sanitize_sheet_name(name: str) -> str:
    """Excel forbids ``[ ] : * ? / \\`` in sheet names and caps at 31 chars."""
    cleaned = re.sub(r"[\[\]:*?/\\]", "_", str(name)).strip()
    cleaned = cleaned[:31]
    return cleaned or "Sheet"


def _sheet_xml(rows: Sequence[Sequence[Any]]) -> str:
    widths = (6, 12, 12, 12, 12, 12, 12, 10, 8, 12, 10)
    parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">',
        "<cols>",
    ]
    for i, w in enumerate(widths):
        parts.append(f'<col min="{i + 1}" max="{i + 1}" width="{w}" customWidth="1"/>')
    parts.append("</cols><sheetData>")
    header_cells = "".join(
        f'<c r="{_col_letter(i)}1" t="inlineStr" s="1"><is><t>{escape(str(h))}</t></is></c>'
        for i, h in enumerate(WIRE_TABLE_COLUMNS)
    )
    parts.append(f'<row r="1">{header_cells}</row>')
    for r_i, row in enumerate(rows, start=2):
        cells = "".join(
            f'<c r="{_col_letter(i)}{r_i}"><v>{_fmt_value(v)}</v></c>'
            for i, v in enumerate(row)
        )
        parts.append(f'<row r="{r_i}">{cells}</row>')
    parts.append("</sheetData></worksheet>")
    return "".join(parts)


def export_wires_xlsx(doc_dict: dict[str, Any], path: str | Path, *,
                      sheet_name: str = "Wires") -> int:
    """Write the wire table as a minimal valid OOXML ``.xlsx``; wire count."""
    path = Path(path)
    if path.parent != Path(""):
        path.parent.mkdir(parents=True, exist_ok=True)
    rows = wires_to_rows(doc_dict)
    name = _sanitize_sheet_name(sheet_name)

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.'
        'openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.'
        'openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/'
        'vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.'
        'openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        "</Types>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
        'relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/'
        'officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{escape(name)}" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )
    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
        'relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/'
        'officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/'
        'officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        "</Relationships>"
    )
    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2">'
        '<font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><name val="Calibri"/></font>'
        "</fonts>"
        '<fills count="2">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        "</fills>"
        '<borders count="1"><border><left/><right/><top/><bottom/>'
        '<diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" '
        'borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>'
        "</cellXfs>"
        "</styleSheet>"
    )

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        zf.writestr("xl/styles.xml", styles)
        zf.writestr("xl/worksheets/sheet1.xml", _sheet_xml(rows))
    return len(rows)


def export_wires_table(doc_dict: dict[str, Any], path: str | Path) -> int:
    """Dispatch on extension: ``.xlsx`` -> XLSX, ``.tsv`` -> TSV, else CSV."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        return export_wires_xlsx(doc_dict, path)
    if suffix == ".tsv":
        return export_wires_csv(doc_dict, path, delimiter="\t")
    return export_wires_csv(doc_dict, path, delimiter=",")


# --------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------

def _norm_header(s: Any) -> str:
    """Normalize a header cell: lowercase, underscores -> spaces, collapse ws."""
    s = str(s).strip().lower().replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


_HEADER_ALIAS_GROUPS: dict[str, tuple[str, ...]] = {
    "id": ("id", "wire", "wire_id", "wire id", "#"),
    "x1": ("x1", "x1 [m]", "x1(m)", "x1_m", "p1x", "p1_x"),
    "y1": ("y1", "y1 [m]", "y1(m)", "y1_m", "p1y", "p1_y"),
    "z1": ("z1", "z1 [m]", "z1(m)", "z1_m", "p1z", "p1_z"),
    "x2": ("x2", "x2 [m]", "x2(m)", "x2_m", "p2x", "p2_x"),
    "y2": ("y2", "y2 [m]", "y2(m)", "y2_m", "p2y", "p2_y"),
    "z2": ("z2", "z2 [m]", "z2(m)", "z2_m", "p2z", "p2_z"),
    "r": ("r", "r [mm]", "r(mm)", "r_mm", "radius", "radius [mm]", "radius_mm"),
    "seg": ("seg", "segs", "segment", "segments", "nseg"),
    "diam": ("ø", "ø [mm]", "ø(mm)", "o [mm]", "d", "d [mm]", "diam",
             "diam [mm]", "diameter", "diameter [mm]", "diameter_mm", "diam_mm"),
}
# Derived columns (``L [m]``, ``length``, ``length_m``) are intentionally not
# mapped: they are ignored during header parsing.

_ALIAS_TO_KEY: dict[str, str] = {}
for _key, _aliases in _HEADER_ALIAS_GROUPS.items():
    for _alias in _aliases:
        _ALIAS_TO_KEY[_norm_header(_alias)] = _key


def _parse_float(val: Any) -> float | None:
    """Parse a cell to a finite float, or ``None`` if not numeric.

    Accepts int/float directly and strings; a European single-comma decimal
    such as ``"1,25"`` is handled when plain ``float()`` fails.
    """
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    s = str(val).strip()
    if not s:
        return None
    try:
        f = float(s)
    except ValueError:
        if "," in s and "." not in s:
            try:
                f = float(s.replace(",", "."))
            except ValueError:
                return None
        else:
            return None
    return f if math.isfinite(f) else None


def _parse_seg(val: Any, row_no: int) -> int:
    """Parse a segment-count cell; empty -> -1, must be an integer >= -3."""
    if val is None or (isinstance(val, str) and not val.strip()):
        return -1
    f = _parse_float(val)
    if f is None or f != int(f):
        raise ValueError(f"wire table row {row_no}: invalid seg value {val!r}")
    seg = int(f)
    if seg < -3:
        raise ValueError(f"wire table row {row_no}: seg must be >= -3, got {seg}")
    return seg


def _make_wire(row_no: int, raw_id: Any, p1: list[float], p2: list[float],
               r: float, seg: int) -> dict[str, Any]:
    if any(v is None for v in p1) or any(v is None for v in p2):
        raise ValueError(f"wire table row {row_no}: coordinates must be finite numbers")
    if not all(math.isfinite(v) for v in (*p1, *p2)):
        raise ValueError(f"wire table row {row_no}: coordinates must be finite")
    length = math.dist(p1, p2)
    if length <= _MIN_WIRE_LENGTH:
        raise ValueError(
            f"wire table row {row_no}: zero-length wire (p1 == p2) is not allowed"
        )
    if r is None or not math.isfinite(r):
        raise ValueError(f"wire table row {row_no}: radius must be a finite number")
    wid: int | None = None
    if raw_id is not None and not isinstance(raw_id, bool):
        f_id = _parse_float(raw_id)
        if f_id is not None and math.isfinite(f_id) and f_id == int(f_id) and int(f_id) >= 1:
            wid = int(f_id)
    return {
        "id": wid,
        "p1": {"x": float(p1[0]), "y": float(p1[1]), "z": float(p1[2])},
        "p2": {"x": float(p2[0]), "y": float(p2[1]), "z": float(p2[2])},
        "radius_mm": r,
        "seg": seg,
    }


def _assign_unique_ids(wires: list[dict[str, Any]]) -> None:
    """Ensure unique positive integer IDs, auto-assigning where missing/dup."""
    seen: set[int] = set()
    nxt = 1
    for w in wires:
        wid = w.get("id")
        if not (isinstance(wid, int) and not isinstance(wid, bool)
                and wid >= 1 and wid not in seen):
            while nxt in seen:
                nxt += 1
            wid = nxt
        seen.add(wid)
        nxt = wid + 1
        w["id"] = wid


def parse_wires_from_rows(rows: Sequence[Sequence[Any]]) -> list[dict[str, Any]]:
    """Parse raw table rows (CSV/XLSX/clipboard) into wire dicts.

    Handles an optional header row with aliased column names, headerless
    positional layouts (7-9 columns), European decimal commas and sparse
    rows.  Raises ``ValueError`` with a descriptive message on bad data.
    """
    data_rows: list[list[Any]] = []
    for row in rows:
        if row is None:
            continue
        cells = list(row)
        if all(c is None or (isinstance(c, str) and not c.strip()) for c in cells):
            continue  # completely blank row
        data_rows.append(cells)
    if not data_rows:
        raise ValueError("wire table: no data rows found")

    header_map: dict[int, str] | None = None
    first = data_rows[0]
    nonempty = [c for c in first if c is not None and str(c).strip()]
    if nonempty and any(_parse_float(c) is None for c in nonempty):
        # First non-empty row looks like a header.
        header_map = {}
        for i, cell in enumerate(first):
            if cell is None:
                continue
            key = _norm_header(cell)
            if key and key in _ALIAS_TO_KEY:
                header_map[i] = _ALIAS_TO_KEY[key]
        body = data_rows[1:]
        if not body:
            raise ValueError("wire table: header row present but no data rows follow")
    else:
        body = data_rows

    wires: list[dict[str, Any]] = []
    if header_map is not None:
        cols_by_key: dict[str, int] = {}
        for i, key in header_map.items():
            cols_by_key.setdefault(key, i)
        required = ("x1", "y1", "z1", "x2", "y2", "z2")
        missing = [k for k in required if k not in cols_by_key]
        if missing:
            raise ValueError(
                "wire table: header is missing required column(s): "
                + ", ".join(missing)
            )
        if "r" not in cols_by_key and "diam" not in cols_by_key:
            raise ValueError(
                "wire table: header must provide a radius column (r) or a "
                "diameter column (diam)"
            )

        def _cell(row: Sequence[Any], key: str) -> Any:
            i = cols_by_key.get(key)
            if i is None or i >= len(row):
                return None
            return row[i]

        for row_no, row in enumerate(body, start=1):
            p1 = [_parse_float(_cell(row, k)) for k in ("x1", "y1", "z1")]
            p2 = [_parse_float(_cell(row, k)) for k in ("x2", "y2", "z2")]
            seg = _parse_seg(_cell(row, "seg"), row_no)
            r = _parse_float(_cell(row, "r"))
            if r is None:
                diam = _parse_float(_cell(row, "diam"))
                if diam is None:
                    raise ValueError(
                        f"wire table row {row_no}: radius/diameter must be a finite number"
                    )
                r = diam / 2.0
            wires.append(_make_wire(row_no, _cell(row, "id"), p1, p2, r, seg))
    else:
        ncols = max(len(r) for r in body)
        if ncols >= 9:
            keys = ("id", "x1", "y1", "z1", "x2", "y2", "z2", "r", "seg")
        elif ncols == 8:
            keys = ("x1", "y1", "z1", "x2", "y2", "z2", "r", "seg")
        elif ncols == 7:
            keys = ("x1", "y1", "z1", "x2", "y2", "z2", "r")
        else:
            raise ValueError(
                f"wire table: headerless rows have {ncols} columns; expected "
                "7-9 (or provide a header row)"
            )
        for row_no, row in enumerate(body, start=1):
            vals = {k: (row[i] if i < len(row) else None) for i, k in enumerate(keys)}
            p1 = [_parse_float(vals[k]) for k in ("x1", "y1", "z1")]
            p2 = [_parse_float(vals[k]) for k in ("x2", "y2", "z2")]
            seg = _parse_seg(vals["seg"], row_no)
            r = _parse_float(vals["r"])
            if r is None:
                raise ValueError(
                    f"wire table row {row_no}: radius must be a finite number"
                )
            wires.append(_make_wire(row_no, vals["id"], p1, p2, r, seg))

    if not wires:
        raise ValueError("wire table: no valid wires found")
    _assign_unique_ids(wires)
    return wires


# --------------------------------------------------------------------------
# Import helpers
# --------------------------------------------------------------------------

def import_wires_csv(path: str | Path) -> list[dict[str, Any]]:
    """Read a CSV/TSV wire table (utf-8-sig) into wire dicts."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read wire table {path}: {exc}") from exc
    delimiter = ","
    for line in text.splitlines():
        if line.strip():
            counts = {d: line.count(d) for d in (",", ";", "\t")}
            delimiter = max(counts, key=counts.get)
            break
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    return parse_wires_from_rows(rows)


def _local_tag(tag: str) -> str:
    """Strip the XML namespace: ``{ns}tag`` -> ``tag``."""
    return tag.rsplit("}", 1)[-1]


def _ref_col_index(ref: str | None) -> int:
    """Cell reference (``A1``..``ZZ9``) -> 0-based column index."""
    m = re.match(r"([A-Za-z]+)", ref or "")
    if not m:
        return 0
    idx = 0
    for ch in m.group(1).upper():
        idx = idx * 26 + (ord(ch) - 64)
    return idx - 1


def import_wires_xlsx(path: str | Path) -> list[dict[str, Any]]:
    """Read an OOXML ``.xlsx`` wire table into wire dicts (stdlib only)."""
    path = Path(path)
    try:
        zf = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValueError(f"cannot open xlsx wire table {path}: {exc}") from exc

    with zf:
        names = set(zf.namelist())

        # Shared strings: concatenate all descendant <t> text inside each <si>.
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            sst = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst.iter():
                if _local_tag(si.tag) == "si":
                    shared.append("".join(
                        t.text or "" for t in si.iter()
                        if _local_tag(t.tag) == "t"
                    ))

        # Resolve the first sheet's XML part via workbook + rels.
        sheet_path = "xl/worksheets/sheet1.xml"
        if "xl/workbook.xml" in names and "xl/_rels/workbook.xml.rels" in names:
            wb = ET.fromstring(zf.read("xl/workbook.xml"))
            rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            rel_map: dict[str, str] = {}
            for rel in rels.iter():
                if _local_tag(rel.tag) == "Relationship":
                    rel_map[rel.get("Id", "")] = rel.get("Target", "")
            rid: str | None = None
            for el in wb.iter():
                if _local_tag(el.tag) == "sheet":
                    for k, v in el.attrib.items():
                        if _local_tag(k) == "id" and v in rel_map:
                            rid = v
                            break
                if rid is not None:
                    break
            if rid is not None:
                target = rel_map[rid].lstrip("/")
                if not target.startswith("xl/"):
                    target = "xl/" + target
                if target in names:
                    sheet_path = target

        root = ET.fromstring(zf.read(sheet_path))
        rows: list[list[Any]] = []
        for row_el in root.iter():
            if _local_tag(row_el.tag) != "row":
                continue
            cells: dict[int, Any] = {}
            for c in row_el:
                if _local_tag(c.tag) != "c":
                    continue
                col = _ref_col_index(c.get("r"))
                t = c.get("t")
                value: Any = None
                if t == "inlineStr":
                    is_el = next((ch for ch in c if _local_tag(ch.tag) == "is"), None)
                    if is_el is not None:
                        value = "".join(
                            tt.text or "" for tt in is_el.iter()
                            if _local_tag(tt.tag) == "t"
                        )
                else:
                    v_el = next((ch for ch in c if _local_tag(ch.tag) == "v"), None)
                    vtext = v_el.text if v_el is not None else None
                    if t == "s" and vtext is not None:
                        try:
                            value = shared[int(vtext)]
                        except (ValueError, IndexError):
                            value = vtext
                    elif t == "b":
                        value = "TRUE" if vtext == "1" else "FALSE"
                    elif vtext is not None:
                        value = vtext  # numeric or t="str"
                cells[col] = value
            if cells:
                width = max(cells) + 1
                rows.append([cells.get(i) for i in range(width)])
            else:
                rows.append([])

    return parse_wires_from_rows(rows)


def import_wires_table(path: str | Path) -> list[dict[str, Any]]:
    """Dispatch on extension: ``.xlsx`` -> XLSX, otherwise CSV/TSV."""
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        return import_wires_xlsx(path)
    return import_wires_csv(path)


# --------------------------------------------------------------------------
# Document integration
# --------------------------------------------------------------------------

def apply_imported_wires(doc_dict: dict[str, Any], wires: Sequence[dict[str, Any]],
                         *, append: bool = False) -> dict[str, Any]:
    """Merge imported wires into a deep copy of ``doc_dict``.

    With ``append=False`` the wire list is replaced and ``sources``/``loads``
    are repaired against the new ID set; with ``append=True`` the incoming
    wires are renumbered after the existing maximum ID and appended.
    """
    if not wires:
        raise ValueError("apply_imported_wires: no wires to import")
    out = copy.deepcopy(doc_dict)
    antennas = out.setdefault("antennas", [])
    if not antennas:
        antennas.append({"name": "Imported", "wires": [], "sources": [], "loads": []})
    ant = antennas[0]
    if ant.get("surface") or out.get("surface"):
        raise ValueError(
            "cannot import a wire table onto a 3D solid surface model "
            "(surface is set)"
        )

    # Manual wire imports replace the dynamic curve re-tessellation metadata.
    ant.pop("parametric", None)

    if append:
        existing = ant.get("wires") or []
        next_id = max([int(w.get("id", 0)) for w in existing] or [0]) + 1
        new_wires: list[dict[str, Any]] = []
        for i, w in enumerate(wires):
            wc = copy.deepcopy(w)
            wc["id"] = next_id + i
            new_wires.append(wc)
        ant["wires"] = list(existing) + new_wires
    else:
        new_wires = [copy.deepcopy(w) for w in wires]
        _assign_unique_ids(new_wires)
        ant["wires"] = new_wires
        id_set = {int(w["id"]) for w in new_wires}
        anchor = int(new_wires[0]["id"])
        for src in ant.get("sources") or []:
            if src.get("wire") not in id_set:
                src["wire"] = anchor
                src["pulse"] = "C0"
        if ant.get("loads"):
            ant["loads"] = [
                ld for ld in ant["loads"] if ld.get("wire") in id_set
            ]
    return out


# --------------------------------------------------------------------------
# Clipboard helpers
# --------------------------------------------------------------------------

def format_tsv_selection(rows: Sequence[Sequence[Any]]) -> str:
    """Join rows with ``\\n`` and cells with ``\\t`` (None -> empty string)."""
    return "\n".join(
        "\t".join("" if c is None else str(c) for c in row) for row in rows
    )


def parse_tsv_clipboard(text: str) -> list[list[str]]:
    """Parse clipboard text: TSV if any tab, else ``;`` vs ``,`` detection."""
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return []
    if any("\t" in ln for ln in lines):
        return [ln.split("\t") for ln in lines]
    semi = sum(ln.count(";") for ln in lines)
    comma = sum(ln.count(",") for ln in lines)
    if semi > comma:
        delim = ";"
    elif comma:
        delim = ","
    else:
        return [[ln] for ln in lines]
    return [ln.split(delim) for ln in lines]
