"""M9f modal wire editor (MMANA-class): three 2D projection views with
draggable endpoints, numeric coordinate fields, optional grid +
snap-to-grid, connect-to-nearest and split-into-N.

Commit semantics (documented, not incidental):
- coordinate edits (fields or drags) are PENDING until Apply; the
  guard chain runs at Apply — a refusal keeps the dialog open with
  the reason visible, nothing commits;
- connect-to-nearest and split-into-N are STRUCTURAL actions that
  commit immediately through the SAME guarded path (therefore undoable
  via the M9d history); they operate on the SAVED model — pending
  field edits are not implicitly included;
- "connect" is MMANA's connectivity rule, not a fudge: the snapped
  endpoint takes EXACTLY the other endpoint's coordinates, so the
  junction clustering sees one shared cluster (no epsilon snapping).
"""
from __future__ import annotations

from .i18n import CATALOG

PLANES = (("xy", 0, 1), ("xz", 0, 2), ("yz", 1, 2))
AXIS_NAMES = ("x", "y", "z")


def build_wire_editor_dialog(win, row: int, lang: str = "en"):
    """Modal editor for the wire at table ``row``. Returns the QDialog,
    or None if the row cannot be resolved (logged)."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QPainter, QPen
    from PySide6.QtWidgets import (
        QCheckBox,
        QDialog,
        QDoubleSpinBox,
        QFormLayout,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QPushButton,
        QSizePolicy,
        QVBoxLayout,
        QWidget,
    )

    tr = CATALOG[lang if lang in CATALOG else "en"]

    wire = _resolve_wire(win, row)
    if wire is None:
        return None
    wire_id, data = wire

    class _View(QWidget):
        """One orthographic projection ('xy'|'xz'|'yz')."""

        def __init__(self, plane: str):
            super().__init__()
            self.plane = plane
            self.ia, self.ib = next((a, b) for n, a, b in PLANES
                                    if n == plane)
            self.ctx: list[list[dict]] = []
            self.main: list[dict] = []
            self.step = 0.0
            self.snap = False
            self.on_drag = None
            self._drag_idx = None
            self._tf = (1.0, 0.0, 0.0)  # scale, offset_a, offset_b
            self.setMinimumSize(180, 180)
            self.setSizePolicy(QSizePolicy.Expanding,
                               QSizePolicy.Expanding)

        def set_geometry(self, ctx, main) -> None:
            self.ctx, self.main = ctx, main
            self._fit()
            self.update()

        # -- transforms (world point dicts <-> view pixels) ------------
        def _mk(self, a: float, b: float) -> dict:
            p = {"x": 0.0, "y": 0.0, "z": 0.0}
            p[AXIS_NAMES[self.ia]] = a
            p[AXIS_NAMES[self.ib]] = b
            return p

        def _fit(self) -> None:
            pts = [p for w in self.ctx for p in w] + list(self.main)
            if not pts:
                return
            ax = [p[AXIS_NAMES[self.ia]] for p in pts]
            ay = [p[AXIS_NAMES[self.ib]] for p in pts]
            span_a = max(max(ax) - min(ax), 1e-9)
            span_b = max(max(ay) - min(ay), 1e-9)
            w, h = max(self.width(), 1), max(self.height(), 1)
            s = 0.8 * min(w / span_a, h / span_b)
            self._tf = (s, w / 2 - s * (min(ax) + max(ax)) / 2,
                        h / 2 - s * (min(ay) + max(ay)) / 2)

        def to_view(self, p: dict) -> tuple[float, float]:
            s, oa, ob = self._tf
            return (s * p[AXIS_NAMES[self.ia]] + oa,
                    self._h() - (s * p[AXIS_NAMES[self.ib]] + ob))

        def to_world(self, vx: float, vy: float) -> tuple[float, float]:
            s, oa, ob = self._tf
            return ((vx - oa) / s, (self._h() - vy - ob) / s)

        def _h(self) -> int:
            return max(self.height(), 1)

        def resizeEvent(self, event):  # noqa: N802
            self._fit()
            super().resizeEvent(event)

        # -- painting ---------------------------------------------------
        def paintEvent(self, event):  # noqa: N802
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            p.fillRect(self.rect(), QColor("#fbfbfd"))
            pts = [q for w in self.ctx for q in w] + list(self.main)
            if pts and self.step > 0:
                p.setPen(QPen(QColor("#e3e3ea"), 1))
                import math as _m

                da = [q[AXIS_NAMES[self.ia]] for q in pts]
                db = [q[AXIS_NAMES[self.ib]] for q in pts]
                lo_a, hi_a = min(da), max(da)
                lo_b, hi_b = min(db), max(db)
                for k in range(int(_m.floor(lo_a / self.step)) - 1,
                               int(_m.ceil(hi_a / self.step)) + 2):
                    a = k * self.step
                    x1, y1 = self.to_view(self._mk(a, lo_b))
                    x2, y2 = self.to_view(self._mk(a, hi_b))
                    p.drawLine(int(x1), int(y1), int(x2), int(y2))
                for k in range(int(_m.floor(lo_b / self.step)) - 1,
                               int(_m.ceil(hi_b / self.step)) + 2):
                    b = k * self.step
                    x1, y1 = self.to_view(self._mk(lo_a, b))
                    x2, y2 = self.to_view(self._mk(hi_a, b))
                    p.drawLine(int(x1), int(y1), int(x2), int(y2))
            p.setPen(QPen(QColor("#9aa0aa"), 2))
            for w in self.ctx:
                x1, y1 = self.to_view(w[0])
                x2, y2 = self.to_view(w[1])
                p.drawLine(int(x1), int(y1), int(x2), int(y2))
            if len(self.main) == 2:
                p.setPen(QPen(QColor("#c0392b"), 3))
                x1, y1 = self.to_view(self.main[0])
                x2, y2 = self.to_view(self.main[1])
                p.drawLine(int(x1), int(y1), int(x2), int(y2))
                p.setBrush(QColor("#2471a3"))
                p.setPen(QPen(QColor("#153f5e")))
                for i in (0, 1):
                    x, y = self.to_view(self.main[i])
                    p.drawEllipse(int(x) - 5, int(y) - 5, 10, 10)
            p.setPen(QColor("#555555"))
            p.drawText(6, 14, self.plane)
            p.end()

        # -- dragging ----------------------------------------------------
        def mousePressEvent(self, event):  # noqa: N802
            if len(self.main) != 2 or self.on_drag is None:
                return
            pos = event.position()
            best, bi = 1e18, None
            for i in (0, 1):
                vx, vy = self.to_view(self.main[i])
                d2 = (vx - pos.x()) ** 2 + (vy - pos.y()) ** 2
                if d2 < best:
                    best, bi = d2, i
            if best <= 144:  # 12 px pickup radius
                self._drag_idx = bi
                event.accept()
            else:
                event.ignore()

        def mouseMoveEvent(self, event):  # noqa: N802
            if self._drag_idx is None:
                return
            pos = event.position()
            a, b = self.to_world(pos.x(), pos.y())
            if self.step > 0 and self.snap:
                a = round(a / self.step) * self.step
                b = round(b / self.step) * self.step
            self.on_drag(self.plane, self._drag_idx, a, b)
            event.accept()

        def mouseReleaseEvent(self, event):  # noqa: N802
            self._drag_idx = None
            event.accept()

    # -- dialog assembly ------------------------------------------------
    dlg = QDialog(win)
    dlg.setWindowTitle(tr["we_title"].format(wire=wire_id))
    dlg.resize(820, 430)
    lay = QHBoxLayout(dlg)

    vgrid = QWidget()
    g = QGridLayout(vgrid)
    views: dict[str, _View] = {}
    for i, (plane, _ia, _ib) in enumerate(PLANES):
        v = _View(plane)
        views[plane] = v
        g.addWidget(v, 0, i)
    lay.addWidget(vgrid, 3)

    side = QWidget()
    slay = QVBoxLayout(side)
    form = QFormLayout()
    eds: dict[tuple[str, str], QLineEdit] = {}

    def _sync_from_fields() -> None:
        model = current_model()
        if all(model[pt][ax] is not None
               for pt in ("p1", "p2") for ax in AXIS_NAMES):
            draw_all(model)

    for pt in ("p1", "p2"):
        for ax in AXIS_NAMES:
            e = QLineEdit(_fmt(data[pt][ax]))
            e.textChanged.connect(lambda _=None: _sync_from_fields())
            eds[(pt, ax)] = e
            form.addRow(tr[f"we_{pt}{ax}"], e)
    r_ed = QLineEdit(_fmt(data["radius_mm"]))
    r_ed.textChanged.connect(lambda _=None: _sync_from_fields())
    form.addRow(tr["hdr_r"], r_ed)
    seg_ed = QLineEdit(str(data["seg"]))
    seg_ed.textChanged.connect(lambda _=None: _sync_from_fields())
    form.addRow(tr["hdr_seg"], seg_ed)
    slay.addLayout(form)

    brow = QHBoxLayout()
    brow.addWidget(_lbl_grid(tr))
    step_sp = QDoubleSpinBox()
    step_sp.setDecimals(4)
    step_sp.setRange(0.0, 1e6)
    step_sp.setValue(0.0)

    def _apply_grid() -> None:
        for v in views.values():
            v.step = float(step_sp.value())
            v.snap = snap_cb.isChecked()
            v.update()

    step_sp.valueChanged.connect(lambda _=None: _apply_grid())
    brow.addWidget(step_sp)
    snap_cb = QCheckBox(tr["we_snap"])
    snap_cb.stateChanged.connect(lambda _=None: _apply_grid())
    brow.addWidget(snap_cb)
    slay.addLayout(brow)

    msg = QLabel("")
    msg.setWordWrap(True)
    msg.setTextInteractionFlags(Qt.TextSelectableByMouse)
    slay.addWidget(msg)

    brow2 = QHBoxLayout()
    connect_btn = QPushButton(tr["we_connect"])
    split_btn = QPushButton(tr["we_split"])
    brow2.addWidget(connect_btn)
    brow2.addWidget(split_btn)
    slay.addLayout(brow2)

    brow3 = QHBoxLayout()
    ok_btn = QPushButton(tr["we_apply"])
    cancel_btn = QPushButton(tr["we_cancel"])
    brow3.addWidget(ok_btn)
    brow3.addWidget(cancel_btn)
    slay.addLayout(brow3)
    lay.addWidget(side, 2)

    # -- model plumbing --------------------------------------------------
    def ctx_wires():
        out = []
        for a in win.doc.to_dict()["antennas"]:
            for w in a["wires"]:
                if w["id"] != wire_id:
                    out.append([w["p1"], w["p2"]])
        return out

    def current_model():
        return {pt: {ax: _parse(eds[(pt, ax)].text())
                     for ax in AXIS_NAMES}
                for pt in ("p1", "p2")}

    def draw_all(model) -> None:
        for v in views.values():
            v.set_geometry(ctx_wires(), [model["p1"], model["p2"]])

    def on_drag(plane, idx, a, b) -> None:
        ia, ib = next((x, y) for n, x, y in PLANES if n == plane)
        pt = "p1" if idx == 0 else "p2"
        eds[(pt, AXIS_NAMES[ia])].setText(_fmt(a))
        eds[(pt, AXIS_NAMES[ib])].setText(_fmt(b))

    for v in views.values():
        v.on_drag = on_drag

    def fields_valid(model) -> bool:
        if any(model[pt][ax] is None
               for pt in ("p1", "p2") for ax in AXIS_NAMES):
            return False
        try:
            float(r_ed.text())
            int(seg_ed.text())
        except ValueError:
            return False
        return True

    def build_dd(model) -> dict:
        dd = win.doc.to_dict()
        for a in dd["antennas"]:
            for w in a["wires"]:
                if w["id"] == wire_id:
                    for ax in AXIS_NAMES:
                        w["p1"][ax] = model["p1"][ax]
                        w["p2"][ax] = model["p2"][ax]
                    w["radius_mm"] = float(r_ed.text())
                    w["seg"] = int(seg_ed.text())
        return dd

    # -- actions -----------------------------------------------------------
    def apply_coords() -> None:
        model = current_model()
        if not fields_valid(model):
            msg.setText(tr["we_err_fields"])
            return
        if win.apply_candidate(build_dd(model),
                               f"wire {wire_id} edited (modal)"):
            dlg.close()
        else:
            msg.setText(
                tr["we_err_refused"].format(reason=_last_error(win)))

    def connect_nearest() -> None:
        """Operates on the SAVED model (pending field edits excluded)."""
        saved = _resolve_wire(win, row)
        if saved is None:
            return
        sd = saved[1]
        target = None
        best = 1e18
        for other in ctx_wires():
            for op in other:
                for pt in ("p1", "p2"):
                    d = _dist3(sd[pt], op)
                    if d < best:
                        best, target = d, (pt, op)
        if target is None:
            msg.setText(tr["we_err_noother"])
            return
        pt, op = target
        if all(abs(sd[pt][ax] - float(op[ax])) == 0.0
               for ax in AXIS_NAMES):
            msg.setText(tr["we_already"])
            return
        dd = win.doc.to_dict()
        for a in dd["antennas"]:
            for w in a["wires"]:
                if w["id"] == wire_id:
                    # exact coordinate equality — the MMANA junction rule
                    for ax in AXIS_NAMES:
                        w[pt][ax] = float(op[ax])
        if win.apply_candidate(
                dd, f"wire {wire_id} connected to nearest "
                    f"(exact-XYZ junction)"):
            for ax in AXIS_NAMES:
                eds[(pt, ax)].setText(_fmt(op[ax]))
            msg.setText(tr["we_committed"])
        else:
            msg.setText(
                tr["we_err_refused"].format(reason=_last_error(win)))

    def split_into(n: int) -> None:
        """Structural, immediate, guarded, undoable. Uniform split:
        manual segment counts divide across sub-wires (min 1); auto/
        taper SEG codes repeat per sub-wire (documented)."""
        if n < 2:
            msg.setText(tr["we_err_split"])
            return
        dd = win.doc.to_dict()
        for a in dd["antennas"]:
            wires = a["wires"]
            w = next(x for x in wires if x["id"] == wire_id)
            base = max(x["id"] for x in wires)
            pts = [{ax: w["p1"][ax] + (w["p2"][ax] - w["p1"][ax]) * t
                    for ax in AXIS_NAMES} for t in
                   [i / n for i in range(n + 1)]]
            # the FIRST sub-wire keeps the original id: source/load
            # references stay valid (MMANA renumbering semantics)
            sub_ids = [wire_id] + [base + i for i in range(1, n)]
            # the audit requires an ODD per-wire segment count for
            # centre ("C") pulses — after the split the source stays
            # on the id-preserving first sub-wire, so ITS manual count
            # must be odd (slight over-refinement beats a refusal)
            centre_pulse = any(
                s["wire"] == wire_id and str(s.get("pulse", "C0")
                                             ).upper().startswith("C")
                for a in dd["antennas"] for s in a.get("sources", []))
            q0 = (max(1, int(round(w["seg"] / n)))
                  if w["seg"] > 0 else w["seg"])
            if centre_pulse and w["seg"] > 0 and q0 % 2 == 0:
                q0 += 1
            qrest = (max(1, int(round(w["seg"] / n)))
                     if w["seg"] > 0 else w["seg"])
            subs = [{
                "id": sub_ids[i],
                "p1": pts[i], "p2": pts[i + 1],
                "radius_mm": w["radius_mm"],
                # auto/taper codes repeat per sub; manual counts divide
                # (first sub keeps centre-pulse oddness)
                "seg": q0 if (i == 0 and w["seg"] > 0) else qrest,
            } for i in range(n)]
            a["wires"] = [x for x in wires if x["id"] != wire_id] + subs
        if win.apply_candidate(dd, f"wire {wire_id} split into {n}"):
            msg.setText(tr["we_committed"])
            dlg.close()
        # refusal: dialog stays open, reason visible, nothing changed

    def split_n() -> None:
        from PySide6.QtWidgets import QInputDialog

        n, ok = QInputDialog.getInt(dlg, tr["we_split"],
                                    tr["we_split_n"], 3, 2, 64, 1)
        if ok:
            split_into(n)

    ok_btn.clicked.connect(apply_coords)
    cancel_btn.clicked.connect(dlg.reject)
    connect_btn.clicked.connect(connect_nearest)
    split_btn.clicked.connect(split_n)
    # test seams (programmatic parity with the buttons)
    dlg.split_into = split_into
    dlg.fields = eds
    dlg.views = views
    dlg.msg_lbl = msg
    dlg.apply_btn = ok_btn
    dlg.cancel_btn = cancel_btn
    dlg.connect_btn = connect_btn
    dlg.split_btn = split_btn
    dlg.step_spin = step_sp
    dlg.snap_check = snap_cb

    draw_all({"p1": dict(data["p1"]), "p2": dict(data["p2"])})
    return dlg


# -- helpers ----------------------------------------------------------------

def _lbl_grid(tr):
    from PySide6.QtWidgets import QLabel

    return QLabel(tr["we_grid_step"])


def _fmt(v: float) -> str:
    return f"{v:.6g}"


def _parse(s: str):
    try:
        return float(s)
    except ValueError:
        return None


def _dist3(a, b) -> float:
    return sum((a[ax] - b[ax]) ** 2 for ax in ("x", "y", "z")) ** 0.5


def _resolve_wire(win, row: int):
    if win.doc is None or row < 0:
        win.log("error: select a wire row first")
        return None
    dd = win.doc.to_dict()
    wires = [w for a in dd["antennas"] for w in a["wires"]]
    if row >= len(wires):
        win.log("error: wire row out of range")
        return None
    return wires[row]["id"], wires[row]


def _last_error(win) -> str:
    for line in reversed(win.log_view.toPlainText().splitlines()):
        if line.startswith("error:"):
            return line[len("error:"):].split(" — document")[0].strip()
    return "?"
