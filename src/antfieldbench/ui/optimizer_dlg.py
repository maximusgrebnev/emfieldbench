"""M9e optimizer window — GUI front-end over analysis.optimizer.

The dialog is a thin shell: the M8b engine contract is untouched —
EVERY evaluation is a full gated solve, and a budget overrun is a
refusal (ModelGuardError), never a quietly truncated answer. The
reported result is the engine's fresh verification solve (the
optimizer's own last iteration is never displayed as the answer).

Language: built per-language like the HF tools (reopened on switch).
"""
from __future__ import annotations

from .i18n import CATALOG


def build_optimizer_dialog(win, parent=None, lang: str = "en"):
    """Return the dialog. ``win`` provides _start/_log_action/T."""
    from PySide6.QtWidgets import (
        QDialog,
        QFormLayout,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QPushButton,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
    )

    from ..settings import visible_backend_groups
    from ..solver.gpu_dense import is_cuda_available
    from ..solver.gpu_metal import is_metal_available
    from .controls import BackendComboBox, disable_wheel_scroll, polish_data_table
    from .theme import build_qss

    tr = CATALOG[lang if lang in CATALOG else "en"]
    dlg = QDialog(parent)
    dlg.setWindowTitle(tr["opt_title"])
    dlg.resize(680, 520)
    if getattr(win, "_pal", None) is not None:
        dlg.setStyleSheet(build_qss(win._pal))
    lay = QVBoxLayout(dlg)
    lay.setContentsMargins(14, 14, 14, 14)
    lay.setSpacing(10)

    # -- parameter rows: wire | endpoint | axis | lo | hi -------------
    dlg.param_table = QTableWidget(1, 5)
    polish_data_table(dlg.param_table, row_height=26, alternating=True)
    dlg.param_table.setHorizontalHeaderLabels(
        [tr["opt_hdr_wire"], tr["opt_hdr_endpoint"], tr["opt_hdr_axis"],
         tr["opt_hdr_lo"], tr["opt_hdr_hi"]])
    dlg.param_table.horizontalHeader().setSectionResizeMode(
        QHeaderView.Stretch)
    def _smart_default_row() -> list[str]:
        if win.doc is not None and win.doc.antennas and win.doc.antennas[0].wires:
            w0 = win.doc.antennas[0].wires[0]
            diffs = [
                ("x", abs(float(w0.p2.x) - float(w0.p1.x)), float(w0.p2.x)),
                ("y", abs(float(w0.p2.y) - float(w0.p1.y)), float(w0.p2.y)),
                ("z", abs(float(w0.p2.z) - float(w0.p1.z)), float(w0.p2.z)),
            ]
            ax, span, val = max(diffs, key=lambda t: t[1])
            margin = max(0.05 * max(span, 0.05), 0.01)
            lo = val - 0.35 * max(span, margin)
            hi = val + 0.35 * max(span, margin)
            if lo >= hi:
                lo, hi = val - margin, val + margin
            return [str(int(w0.id)), "p2", ax, f"{lo:.4g}", f"{hi:.4g}"]
        return ["1", "p2", "y", "0.3", "11.0"]

    defaults = _smart_default_row()
    for c, v in enumerate(defaults):
        dlg.param_table.setItem(0, c, QTableWidgetItem(v))
    note_lbl = QLabel(tr["opt_note_params"])
    note_lbl.setWordWrap(True)
    note_lbl.setObjectName("MutedLabel")
    lay.addWidget(note_lbl)

    pbtn_row = QHBoxLayout()
    dlg.add_param_btn = QPushButton(tr["opt_btn_add_param"])
    dlg.add_param_btn.setObjectName("ToolButton")
    dlg.del_param_btn = QPushButton(tr["opt_btn_del_param"])
    dlg.del_param_btn.setObjectName("ToolButton")
    pbtn_row.addWidget(dlg.add_param_btn)
    pbtn_row.addWidget(dlg.del_param_btn)
    pbtn_row.addStretch(1)
    lay.addLayout(pbtn_row)
    lay.addWidget(dlg.param_table)

    def _add_param_row() -> None:
        r = dlg.param_table.rowCount()
        dlg.param_table.insertRow(r)
        for c, v in enumerate(_smart_default_row()):
            dlg.param_table.setItem(r, c, QTableWidgetItem(v))

    def _del_param_row() -> None:
        r = dlg.param_table.currentRow()
        if r < 0:
            r = dlg.param_table.rowCount() - 1
        if r >= 0 and dlg.param_table.rowCount() > 1:
            dlg.param_table.removeRow(r)

    dlg.add_param_btn.clicked.connect(_add_param_row)
    dlg.del_param_btn.clicked.connect(_del_param_row)

    # -- run settings --------------------------------------------------
    form = QFormLayout()
    dlg.freq_edit = QLineEdit()
    dlg.zref_edit = QLineEdit()
    dlg.evals_edit = QLineEdit("120")
    dlg.backend_combo = BackendComboBox(min_popup_width=360)
    avail = (
        win._backend_availability()
        if hasattr(win, "_backend_availability")
        else {}
    )
    pal = getattr(win, "_pal", None)
    cur_win_b = win.backend_combo.current_backend()
    show_exp = bool(
        getattr(getattr(win, "_settings", None), "show_experimental_solvers", False)
    )
    groups = visible_backend_groups(
        show_experimental=show_exp,
        cuda_available=bool(is_cuda_available()),
        metal_available=bool(is_metal_available()),
        pinned_backend=cur_win_b if not show_exp else None,
    )
    for grp_key, codes in groups:
        dlg.backend_combo.add_group_header(tr[grp_key], pal)
        for code in codes:
            dlg.backend_combo.addItem(tr[f"backend_{code}"], code)
    dlg.backend_combo.reset_base_labels()
    dlg.backend_combo.set_backend_availability(
        avail,
        unavailable_suffix=tr["backend_not_installed"],
        unavailable_tooltip=tr["backend_not_installed_tip"],
        per_backend_suffix={
            "nec2c": tr["backend_not_installed"],
            "gpu_dense": tr["backend_cuda_unavailable"],
            "gpu_metal": tr["backend_metal_unavailable"],
        },
        per_backend_tooltip={
            "nec2c": tr["backend_not_installed_tip"],
            "gpu_dense": tr["backend_cuda_unavailable_tip"],
            "gpu_metal": tr["backend_metal_unavailable_tip"],
        },
    )
    dlg.backend_combo.set_backend(cur_win_b)
    form.addRow(tr["lbl_freq"], dlg.freq_edit)
    form.addRow(tr["lbl_zref"], dlg.zref_edit)
    form.addRow(tr["opt_lbl_evals"], dlg.evals_edit)
    form.addRow(tr["lbl_backend"], dlg.backend_combo)
    lay.addLayout(form)

    row = QHBoxLayout()
    dlg.run_btn = QPushButton(tr["opt_btn_run"])
    dlg.run_btn.setObjectName("PrimaryButton")
    dlg.apply_btn = QPushButton(tr["opt_btn_apply"])
    dlg.apply_btn.setEnabled(False)
    row.addWidget(dlg.run_btn)
    row.addWidget(dlg.apply_btn)
    lay.addLayout(row)
    dlg.status_lbl = QLabel(tr["opt_status_none"])
    dlg.status_lbl.setWordWrap(True)
    lay.addWidget(dlg.status_lbl)

    # -- history (every row = one full gated solve) --------------------
    dlg.hist_table = QTableWidget(0, 4)
    polish_data_table(dlg.hist_table, row_height=26, alternating=True)
    dlg.hist_table.setHorizontalHeaderLabels(
        [tr["opt_hdr_eval"], tr["opt_hdr_params"], tr["hdr_swr"],
         tr["opt_hdr_zin"]])
    dlg.hist_table.horizontalHeader().setSectionResizeMode(
        QHeaderView.Stretch)
    lay.addWidget(dlg.hist_table)

    def _seed() -> None:
        dlg._best_doc = None
        dlg._base_hash = None
        dlg.apply_btn.setEnabled(False)
        if win.doc is not None:
            dlg.freq_edit.setText(f"{win.doc.meta.freq_hz / 1e6:g}")
            dlg.zref_edit.setText(f"{win.doc.setup.zref_ohm:g}")

    _seed()

    def run() -> None:
        if win.optimize_start(dlg):
            dlg.status_lbl.setText(tr["opt_running"])
        else:
            dlg.status_lbl.setText(
                tr["opt_status_failed"].format(err="see log"))

    def apply_best() -> None:
        win.optimize_apply_best(dlg)

    dlg.run_btn.clicked.connect(run)
    dlg.apply_btn.clicked.connect(apply_best)
    dlg._tr = tr
    dlg._best_doc = None
    dlg._base_hash = None
    dlg.refresh_from_doc = _seed

    def show_result(res) -> None:
        dlg._best_doc = res.best_document
        dlg.hist_table.setRowCount(len(res.history))
        for i, h in enumerate(res.history):
            vals = [str(h["eval"]),
                    ", ".join(f"{v:.6g}" for v in h["params"]),
                    f"{h['swr']:.4f}",
                    f"{h['zin_re']:.4f}{h['zin_im']:+.4f}j"]
            for c, v in enumerate(vals):
                dlg.hist_table.setItem(i, c, QTableWidgetItem(v))
        dlg.status_lbl.setText(
            tr["opt_status_best"].format(
                swr=res.swr, evals=res.evals,
                params=", ".join(f"{v:.6g}" for v in res.best_params)))
        dlg.apply_btn.setEnabled(True)

    def show_failure(msg: str) -> None:
        dlg._best_doc = None
        dlg.apply_btn.setEnabled(False)
        first = msg.splitlines()[0] if msg else "?"
        dlg.status_lbl.setText(tr["opt_status_failed"].format(err=first))

    dlg.show_result = show_result
    dlg.show_failure = show_failure
    disable_wheel_scroll(dlg)
    return dlg
