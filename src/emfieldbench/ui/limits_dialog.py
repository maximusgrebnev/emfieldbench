"""AFB-02 — Pass/Fail specification limit masks editor dialog.

Table-based editor for ``setup.limits``: metric / ``<=``|``>=`` / threshold /
optional band (MHz). Rows are validated through
:func:`analysis.limits.parse_limits` on Apply — a bad mask can never reach
the solver. Band bounds are entered in MHz and stored as Hz (``* 1e6``);
an empty band cell means unbounded.
"""
from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ..analysis.limits import LIMIT_METRICS, LIMIT_OPS, parse_limits
from ..model.document import ProjectFileError
from .controls import CleanComboBox, autosize_table_columns, polish_data_table
from .i18n import CATALOG
from .theme import DARK_PALETTE, build_qss

_MHZ_TO_HZ = 1e6


class LimitsDialog(QDialog):
    """Editor for the ``setup.limits`` pass/fail rule table."""

    def __init__(
        self,
        rules: list[dict[str, Any]],
        parent=None,
        *,
        palette: dict[str, Any] | None = None,
        lang: str = "en",
    ) -> None:
        super().__init__(parent)
        self._lang = lang if lang in CATALOG else "en"
        self._pal = palette or DARK_PALETTE
        self._result_rules: list[dict[str, Any]] = [dict(r) for r in rules]

        tr = CATALOG[self._lang]
        self.setWindowTitle(tr["lim_title"])
        self.resize(720, 420)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        note = QLabel(tr["lim_note"], self)
        note.setObjectName("MutedLabel")
        note.setWordWrap(True)
        root.addWidget(note)

        self.table = QTableWidget(0, 6, self)
        polish_data_table(
            self.table,
            row_height=28,
            alternating=True,
            show_vertical_header=False,
        )
        self.table.setHorizontalHeaderLabels(
            [
                tr["lim_col_id"],
                tr["lim_col_metric"],
                tr["lim_col_op"],
                tr["lim_col_thresh"],
                tr["lim_col_fmin"],
                tr["lim_col_fmax"],
            ]
        )
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.ExtendedSelection)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(True)
        header.setMinimumSectionSize(48)
        for ci, cw in enumerate((84, 140, 62, 92, 92, 92)):
            self.table.setColumnWidth(ci, cw)
        root.addWidget(self.table, 1)

        tool_row = QHBoxLayout()
        tool_row.setSpacing(8)
        self.btn_add = QPushButton(tr["lim_btn_add"], self)
        self.btn_add.setObjectName("ToolButton")
        self.btn_add.setAutoDefault(False)
        self.btn_add.clicked.connect(lambda: self.add_rule_row())
        tool_row.addWidget(self.btn_add)
        self.btn_remove = QPushButton(tr["lim_btn_remove"], self)
        self.btn_remove.setObjectName("ToolButton")
        self.btn_remove.setAutoDefault(False)
        self.btn_remove.clicked.connect(self._remove_selected_rows)
        tool_row.addWidget(self.btn_remove)
        tool_row.addStretch(1)
        root.addLayout(tool_row)

        self.err_lbl = QLabel("", self)
        self.err_lbl.setWordWrap(True)
        self.err_lbl.setStyleSheet(f"color: {self._pal['err_color']};")
        self.err_lbl.hide()
        root.addWidget(self.err_lbl)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addStretch(1)
        self.btn_cancel = QPushButton(tr["lim_btn_cancel"], self)
        self.btn_cancel.setObjectName("ToolButton")
        self.btn_cancel.setAutoDefault(False)
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_cancel)
        self.btn_apply = QPushButton(tr["lim_btn_apply"], self)
        self.btn_apply.setObjectName("PrimaryButton")
        self.btn_apply.setAutoDefault(False)
        self.btn_apply.clicked.connect(self._on_apply)
        btn_row.addWidget(self.btn_apply)
        root.addLayout(btn_row)

        for rule in rules:
            self.add_rule_row(rule)
        autosize_table_columns(self.table, min_col_w=54, max_col_w=260)

        self.setStyleSheet(build_qss(self._pal))

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def rules(self) -> list[dict[str, Any]]:
        """Validated rule dicts (each via :meth:`LimitRule.to_dict`)."""
        return [dict(r) for r in self._result_rules]

    def add_rule_row(self, rule: dict[str, Any] | None = None) -> None:
        """Append one table row (default rule when ``rule`` is None)."""
        if rule is None:
            rule = {
                "id": self._next_auto_id("swr"),
                "metric": "swr",
                "op": "<=",
                "threshold": 1.5,
            }
        row = self.table.rowCount()
        self.table.insertRow(row)

        self.table.setItem(row, 0, QTableWidgetItem(str(rule.get("id", ""))))

        metric_box = CleanComboBox(self.table)
        for metric in LIMIT_METRICS:
            metric_box.addItem(CATALOG[self._lang][f"lim_metric_{metric}"], metric)
        metric = rule.get("metric", "swr")
        idx = metric_box.findData(metric)
        metric_box.setCurrentIndex(idx if idx >= 0 else 0)
        self.table.setCellWidget(row, 1, metric_box)

        op_box = CleanComboBox(self.table)
        for op in LIMIT_OPS:
            op_box.addItem(op, op)
        op_idx = op_box.findData(rule.get("op", "<="))
        op_box.setCurrentIndex(op_idx if op_idx >= 0 else 0)
        self.table.setCellWidget(row, 2, op_box)

        self.table.setItem(
            row, 3, QTableWidgetItem(f"{float(rule.get('threshold', 0.0)):g}")
        )
        f_min_hz = rule.get("f_min_hz")
        f_max_hz = rule.get("f_max_hz")
        self.table.setItem(
            row,
            4,
            QTableWidgetItem(
                "" if f_min_hz is None else f"{float(f_min_hz) / _MHZ_TO_HZ:g}"
            ),
        )
        self.table.setItem(
            row,
            5,
            QTableWidgetItem(
                "" if f_max_hz is None else f"{float(f_max_hz) / _MHZ_TO_HZ:g}"
            ),
        )
        autosize_table_columns(self.table, min_col_w=54, max_col_w=260)

    def collect_raw_rules(self) -> list[dict[str, Any]]:
        """Read table rows into raw rule dicts (MHz inputs converted to Hz).

        Raises :class:`ValueError` on malformed numeric cells.
        """
        raw: list[dict[str, Any]] = []
        for row in range(self.table.rowCount()):
            rule_id = self.table.item(row, 0)
            metric_box = self.table.cellWidget(row, 1)
            op_box = self.table.cellWidget(row, 2)
            thresh_item = self.table.item(row, 3)
            fmin_item = self.table.item(row, 4)
            fmax_item = self.table.item(row, 5)
            entry: dict[str, Any] = {
                "id": rule_id.text().strip() if rule_id is not None else "",
                "metric": metric_box.currentData() if metric_box is not None else "",
                "op": op_box.currentData() if op_box is not None else "",
                "threshold": self._cell_float(row, thresh_item, "threshold"),
            }
            f_min = self._cell_mhz_to_hz(row, fmin_item, "f_min_hz")
            f_max = self._cell_mhz_to_hz(row, fmax_item, "f_max_hz")
            if f_min is not None:
                entry["f_min_hz"] = f_min
            if f_max is not None:
                entry["f_max_hz"] = f_max
            raw.append(entry)
        return raw

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _next_auto_id(self, base: str) -> str:
        existing = set()
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None:
                existing.add(item.text().strip())
        n = 1
        while f"{base}_{n}" in existing:
            n += 1
        return f"{base}_{n}"

    @staticmethod
    def _cell_float(row: int, item: QTableWidgetItem | None, name: str) -> float:
        text = item.text().strip() if item is not None else ""
        try:
            return float(text)
        except ValueError as exc:
            raise ValueError(f"row {row + 1}: invalid {name} value {text!r}") from exc

    @staticmethod
    def _cell_mhz_to_hz(
        row: int, item: QTableWidgetItem | None, name: str
    ) -> float | None:
        text = item.text().strip() if item is not None else ""
        if not text:
            return None
        try:
            return float(text) * _MHZ_TO_HZ
        except ValueError as exc:
            raise ValueError(f"row {row + 1}: invalid {name} value {text!r}") from exc

    def _remove_selected_rows(self) -> None:
        for row in sorted(
            {idx.row() for idx in self.table.selectedIndexes()}, reverse=True
        ):
            self.table.removeRow(row)

    def _on_apply(self) -> None:
        try:
            parsed = parse_limits(self.collect_raw_rules())
        except (ProjectFileError, ValueError) as exc:
            self.err_lbl.setText(str(exc))
            self.err_lbl.show()
            return
        self._result_rules = [rule.to_dict() for rule in parsed]
        self.accept()


__all__ = ["LimitsDialog"]
