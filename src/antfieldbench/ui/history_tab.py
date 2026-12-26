"""AFB-01 History / История tab widget (docs/plans/v0.2.0/specs/AFB-01 §5).

Compact left-pane tab: branch badge + honest dirty indicator, commit message
bar, a branch-grouped DAG tree whose rows follow the real ``parent_id``
commit chain (via :func:`list_revisions` — never a faked graph), and a
bottom diff card rendering :func:`diff_revisions` output as a concise
human-readable summary.

All chrome strings come from :data:`antfieldbench.ui.i18n.CATALOG` (EN/RU);
all colors come from theme palette tokens — no hard-coded light/dark colors.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.revisions import diff_revisions, is_dirty, list_revisions
from ..model.errors import ModelGuardError
from .controls import polish_data_tree, polish_menu_popup
from .i18n import CATALOG
from .theme import DARK_PALETTE

#: Deterministic lane colors per branch, from theme palette tokens only.
LANE_TOKENS = (
    "accent",
    "swr_trace",
    "smith_match",
    "smith_target",
    "lobe_stroke",
    "smith_trace",
)

_REV_ROLE = Qt.ItemDataRole.UserRole
_BRANCH_ROLE = Qt.ItemDataRole.UserRole + 1


class HistoryTabWidget(QWidget):
    """Git-like revision history: commit bar, branch-grouped DAG tree, diff card."""

    commit_requested = Signal(str)
    branch_requested = Signal(str, object)
    preset_branch_requested = Signal()
    checkout_requested = Signal(str)
    pin_overlay_requested = Signal(object)

    def __init__(self, parent=None, *, palette=None, lang="en"):
        super().__init__(parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._lang = lang if lang in CATALOG else "en"
        self._doc = None
        self._pinned_rev_id: str | None = None
        self._build_ui()
        self._retranslate()

    # ------------------------------------------------------------------
    # i18n helper
    # ------------------------------------------------------------------

    def _tr(self, key: str, **fmt: Any) -> str:
        table = CATALOG.get(self._lang, CATALOG["en"])
        text = table.get(key, CATALOG["en"].get(key, key))
        return text.format(**fmt) if fmt else text

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.setObjectName("TabPage")
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # -- top bar card (compact layout for Model & Solve tab) -----------
        top = QFrame()
        top.setObjectName("InfoCard")
        top_lay = QVBoxLayout(top)
        top_lay.setContentsMargins(8, 8, 8, 8)
        top_lay.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(6)
        self.branch_badge = QLabel()
        self.branch_badge.setObjectName("BrandBadge")
        self.dirty_lbl = QLabel()
        self.dirty_lbl.setObjectName("MutedLabel")
        self.dirty_lbl.setWordWrap(True)
        row1.addWidget(self.branch_badge)
        row1.addWidget(self.dirty_lbl, 1)
        top_lay.addLayout(row1)

        pin_row = QHBoxLayout()
        pin_row.setSpacing(6)
        self.pinned_lbl = QLabel()
        self.pinned_lbl.setObjectName("MutedLabel")
        self.pinned_lbl.setWordWrap(True)
        self.btn_unpin = QPushButton()
        self.btn_unpin.setObjectName("ToolButton")
        self.btn_unpin.setFixedHeight(24)
        self.btn_unpin.clicked.connect(lambda: self.set_pinned_rev(None))
        pin_row.addWidget(self.pinned_lbl, 1)
        pin_row.addWidget(self.btn_unpin)
        top_lay.addLayout(pin_row)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.msg_edit = QLineEdit()
        self.msg_edit.returnPressed.connect(self._on_commit)
        self.btn_commit = QPushButton()
        self.btn_commit.setObjectName("PrimaryButton")
        self.btn_commit.setFixedHeight(26)
        self.btn_commit.clicked.connect(self._on_commit)
        btn_row.addWidget(self.msg_edit, 1)
        btn_row.addWidget(self.btn_commit)
        top_lay.addLayout(btn_row)

        branch_row = QHBoxLayout()
        branch_row.setSpacing(6)
        self.btn_branch = QPushButton()
        self.btn_branch.setObjectName("ToolButton")
        self.btn_branch.setFixedHeight(24)
        self.btn_branch.clicked.connect(self._on_branch_button)
        self.btn_preset_branch = QPushButton()
        self.btn_preset_branch.setObjectName("ToolButton")
        self.btn_preset_branch.setFixedHeight(24)
        self.btn_preset_branch.clicked.connect(
            lambda: self.preset_branch_requested.emit()
        )
        branch_row.addWidget(self.btn_branch)
        branch_row.addWidget(self.btn_preset_branch)
        branch_row.addStretch(1)
        top_lay.addLayout(branch_row)
        root.addWidget(top)

        # -- vertical splitter: DAG / branch tree + bottom diff card -------
        self.hist_splitter = QSplitter(Qt.Orientation.Vertical)
        self.hist_splitter.setChildrenCollapsible(False)
        self.hist_splitter.setHandleWidth(6)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setRootIsDecorated(True)
        self.tree.setSelectionMode(QTreeWidget.SelectionMode.SingleSelection)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        polish_data_tree(self.tree, alternating=True, indentation=16)
        hdr = self.tree.header()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hdr.setStretchLastSection(True)
        hdr.setMinimumSectionSize(56)
        self.tree.setColumnWidth(0, 182)
        self.tree.setColumnWidth(1, 124)
        self.tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.tree.itemSelectionChanged.connect(self._on_selection_changed)
        self.tree.customContextMenuRequested.connect(self._on_context_menu)
        self.hist_splitter.addWidget(self.tree)

        diff_card = QWidget()
        diff_card.setObjectName("TabPage")
        diff_lay = QVBoxLayout(diff_card)
        diff_lay.setContentsMargins(0, 4, 0, 0)
        diff_lay.setSpacing(4)
        self.diff_title_lbl = QLabel()
        self.diff_title_lbl.setObjectName("MutedLabel")
        self.diff_text = QPlainTextEdit()
        self.diff_text.setObjectName("LogConsole")
        self.diff_text.setReadOnly(True)
        self.diff_text.setMinimumHeight(72)
        diff_lay.addWidget(self.diff_title_lbl)
        diff_lay.addWidget(self.diff_text, 1)
        self.hist_splitter.addWidget(diff_card)

        self.hist_splitter.setStretchFactor(0, 3)
        self.hist_splitter.setStretchFactor(1, 1)
        self.hist_splitter.setSizes([380, 125])
        root.addWidget(self.hist_splitter, 1)

    # ------------------------------------------------------------------
    # chrome strings
    # ------------------------------------------------------------------

    def _retranslate(self) -> None:
        self.msg_edit.setPlaceholderText(self._tr("hist_msg_placeholder"))
        self.btn_commit.setText(self._tr("hist_btn_commit"))
        self.btn_branch.setText(self._tr("hist_btn_branch"))
        self.btn_preset_branch.setText(self._tr("hist_btn_preset_branch"))
        self.btn_preset_branch.setToolTip(
            self._tr("hist_btn_preset_branch_tip")
        )
        self.btn_unpin.setText(self._tr("hist_btn_unpin"))
        self.tree.setHeaderLabels([
            self._tr("hist_col_rev"),
            self._tr("hist_col_time"),
            self._tr("hist_col_msg"),
        ])
        self._refresh_badge()
        self._refresh_pinned()
        if self._doc is not None:
            self._refresh_tree()
        else:
            self._show_diff_empty()

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def set_document(self, doc, *, pinned_rev_id: str | None = None) -> None:
        """Bind a document and refresh badge, dirty label, tree and diff card."""
        self._doc = doc
        self._pinned_rev_id = pinned_rev_id
        self._refresh_badge()
        self._refresh_pinned()
        self._refresh_tree()
        self._show_diff_empty()

    def set_pinned_rev(self, rev_id: str | None, *, preview_hint: str = "") -> None:
        """Pin/unpin the compare overlay revision (UI state only, not persisted)."""
        self._pinned_rev_id = rev_id
        self._refresh_pinned()
        if rev_id and preview_hint:
            self.pinned_lbl.setText(
                self._tr("hist_pinned_badge", rev=rev_id) + f" — {preview_hint}"
            )
        self.pin_overlay_requested.emit(rev_id)
        if self._doc is not None:
            self._refresh_tree()

    def set_language(self, lang: str) -> None:
        """Switch chrome language (EN/RU) and retranslate all strings."""
        if lang not in CATALOG:
            return
        self._lang = lang
        self._retranslate()

    def set_palette(self, palette: dict[str, Any]) -> None:
        """Swap the theme palette; lane colors and tree refresh accordingly."""
        self._pal = palette or DARK_PALETTE
        if self._doc is not None:
            self._refresh_tree()

    # ------------------------------------------------------------------
    # badge / dirty / pinned state
    # ------------------------------------------------------------------

    def _refresh_badge(self) -> None:
        doc = self._doc
        if doc is None:
            self.branch_badge.setText("—")
            self.dirty_lbl.setText(self._tr("hist_no_commits"))
            return
        branch = (doc.head or {}).get("branch")
        br_lbl = branch if branch else self._tr("hist_detached")
        self.branch_badge.setText(f"{self._tr('hist_branch_lbl')} {br_lbl}")
        head_rev = (doc.head or {}).get("rev_id")
        if head_rev is None:
            self.dirty_lbl.setText(self._tr("hist_no_commits"))
        elif is_dirty(doc):
            self.dirty_lbl.setText(self._tr("hist_dirty_vs", rev=head_rev))
        else:
            self.dirty_lbl.setText(self._tr("hist_clean_at", rev=head_rev))

    def _refresh_pinned(self) -> None:
        pinned = self._pinned_rev_id is not None
        self.pinned_lbl.setVisible(pinned)
        self.btn_unpin.setVisible(pinned)
        if pinned:
            self.pinned_lbl.setText(
                self._tr("hist_pinned_badge", rev=self._pinned_rev_id)
            )

    # ------------------------------------------------------------------
    # tree population (real parent_id chain walk — no faked graph)
    # ------------------------------------------------------------------

    def _lane_color(self, branch: str, branch_names: list[str]) -> str:
        index = branch_names.index(branch)
        return self._pal.get(LANE_TOKENS[index % len(LANE_TOKENS)], self._pal["accent"])

    def _metric_pill(self, rec: dict) -> str:
        metrics = rec.get("metrics_summary")
        if not metrics:
            return self._tr("hist_no_solve")
        parts: list[str] = []
        if metrics.get("swr") is not None:
            parts.append(f"SWR {metrics['swr']:.2f}")
        if metrics.get("max_gain_dbi") is not None:
            parts.append(f"{metrics['max_gain_dbi']:.1f} dBi")
        return " · ".join(parts) if parts else self._tr("hist_no_solve")

    @staticmethod
    def _short_time(created: str) -> str:
        # ISO-8601 "2026-12-23T21:30:00Z" -> "2026-12-23 21:30"
        return created.replace("T", " ")[:16]

    @staticmethod
    def _format_tree_time(
        created: str, *, today: date | None = None
    ) -> str:
        """Format ISO timestamp for tree column: HH:MM if today, else YYYY-MM-DD HH:MM."""
        raw = str(created or "").strip()
        if not raw:
            return ""
        try:
            iso = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
            dt = datetime.fromisoformat(iso)
            if dt.tzinfo is not None:
                dt = dt.astimezone()
            ref_today = today if today is not None else datetime.now().astimezone().date()
            if dt.date() == ref_today:
                return dt.strftime("%H:%M")
            return dt.strftime("%Y-%m-%d %H:%M")
        except ValueError:
            return raw.replace("T", " ")[:16]

    def _add_rev_row(
        self,
        parent_item: QTreeWidgetItem,
        rec: dict,
        head_rev: str | None,
        color: str,
        *,
        is_current_branch: bool = False,
    ) -> QTreeWidgetItem:
        rev_id = rec.get("rev_id", "")
        is_active = bool(rev_id and rev_id == head_rev and is_current_branch)
        marks = ""
        if is_active:
            marks += " [HEAD]"
        if rev_id == self._pinned_rev_id:
            marks += " 📌"
        bullet = "▶" if is_active else "●"
        created_raw = str(rec.get("created", "") or "")
        time_txt = self._format_tree_time(created_raw)
        row = QTreeWidgetItem([
            f"{bullet} {rev_id}{marks}",
            time_txt,
            rec.get("message", ""),
        ])
        row.setData(0, _REV_ROLE, rev_id)
        row.setForeground(0, QColor(color))
        row.setForeground(1, QColor(self._pal.get("muted", "#98989D")))
        if created_raw:
            row.setToolTip(1, self._short_time(created_raw))
        if is_active:
            for col in (0, 1, 2):
                f = row.font(col)
                f.setBold(True)
                row.setFont(col, f)
            bg = QColor(self._pal.get("accent", "#0A84FF"))
            bg.setAlpha(30 if self._pal.get("is_dark", True) else 20)
            for col in (0, 1, 2):
                row.setBackground(col, bg)
            row.setForeground(1, QColor(self._pal.get("text", "#F5F5F7")))
            row.setForeground(2, QColor(self._pal.get("text", "#F5F5F7")))
        parent_item.addChild(row)
        return row

    def _refresh_tree(self) -> None:
        self.tree.clear()
        doc = self._doc
        if doc is None:
            return
        head = doc.head or {}
        head_rev = head.get("rev_id")
        head_branch = head.get("branch")
        branch_names = sorted(doc.branches)
        reachable: set[str] = set()
        for tip in doc.branches.values():
            cur = tip
            while cur is not None and cur in doc.revisions and cur not in reachable:
                reachable.add(cur)
                cur = doc.revisions[cur].get("parent_id")
        active_row: QTreeWidgetItem | None = None
        for branch in branch_names:
            color = self._lane_color(branch, branch_names)
            is_cur_br = branch == head_branch
            br_label = f"▶ {branch}" if is_cur_br else branch
            br_tag = "HEAD" if is_cur_br else ""
            group = QTreeWidgetItem([br_label, "", br_tag])
            group.setData(0, _BRANCH_ROLE, branch)
            group.setForeground(0, QColor(color))
            if is_cur_br:
                group.setForeground(2, QColor(self._pal.get("accent", "#0A84FF")))
            font = group.font(0)
            font.setBold(True)
            group.setFont(0, font)
            if is_cur_br:
                f2 = group.font(2)
                f2.setBold(True)
                group.setFont(2, f2)
            self.tree.addTopLevelItem(group)
            # Honest chain order: list_revisions walks parent_id from the tip.
            for rec in list_revisions(doc, branch=branch):
                is_active_here = bool(
                    rec.get("rev_id") == head_rev
                    and (is_cur_br or (head_branch is None and active_row is None))
                )
                r_item = self._add_rev_row(
                    group,
                    rec,
                    head_rev,
                    color,
                    is_current_branch=is_active_here,
                )
                if is_active_here:
                    active_row = r_item
            group.setExpanded(True)
        detached = [
            rec for rec in list_revisions(doc) if rec.get("rev_id") not in reachable
        ]
        if detached:
            is_det_active = head_branch is None
            det_lbl = (
                f"▶ {self._tr('hist_detached')}"
                if is_det_active
                else self._tr("hist_detached")
            )
            group = QTreeWidgetItem([det_lbl, "", "HEAD" if is_det_active else ""])
            group.setForeground(0, QColor(self._pal["muted"]))
            if is_det_active:
                group.setForeground(2, QColor(self._pal.get("accent", "#0A84FF")))
            self.tree.addTopLevelItem(group)
            for rec in detached:
                r_item = self._add_rev_row(
                    group,
                    rec,
                    head_rev,
                    self._pal["muted"],
                    is_current_branch=is_det_active,
                )
                if is_det_active and rec.get("rev_id") == head_rev:
                    active_row = r_item
            group.setExpanded(True)
        if active_row is not None:
            self.tree.scrollToItem(active_row)

    # ------------------------------------------------------------------
    # tree interaction
    # ------------------------------------------------------------------

    def _on_item_double_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        rev_id = item.data(0, _REV_ROLE)
        if rev_id:
            self.checkout_requested.emit(rev_id)
            return
        branch = item.data(0, _BRANCH_ROLE)
        if branch:
            self.checkout_requested.emit(branch)

    def _on_context_menu(self, pos) -> None:
        item = self.tree.itemAt(pos)
        if item is None:
            return
        rev_id = item.data(0, _REV_ROLE)
        if not rev_id:
            return
        menu = polish_menu_popup(QMenu(self))
        act_checkout = menu.addAction(self._tr("hist_act_checkout"))
        act_branch = menu.addAction(self._tr("hist_act_branch_here"))
        if rev_id == self._pinned_rev_id:
            act_pin = menu.addAction(self._tr("hist_act_unpin"))
        else:
            act_pin = menu.addAction(self._tr("hist_act_pin"))
        chosen = menu.exec(self.tree.mapToGlobal(pos))
        if chosen is act_checkout:
            self.checkout_requested.emit(rev_id)
        elif chosen is act_branch:
            self._prompt_branch_here(rev_id)
        elif chosen is act_pin:
            if rev_id == self._pinned_rev_id:
                self.set_pinned_rev(None)
            else:
                self.set_pinned_rev(rev_id)

    def _prompt_branch_here(self, rev_id: str) -> None:
        name, ok = QInputDialog.getText(
            self,
            self._tr("hist_dlg_branch_title"),
            self._tr("hist_dlg_branch_prompt", base=rev_id or "HEAD"),
        )
        if ok and name.strip():
            self.branch_requested.emit(name.strip(), rev_id)

    def _on_branch_button(self) -> None:
        base: str | None = None
        if self._doc is not None:
            base = (self._doc.head or {}).get("rev_id")
        name, ok = QInputDialog.getText(
            self,
            self._tr("hist_dlg_branch_title"),
            self._tr("hist_dlg_branch_prompt", base=base or "HEAD"),
        )
        if ok and name.strip():
            self.branch_requested.emit(name.strip(), base)

    def _on_commit(self) -> None:
        message = self.msg_edit.text().strip()
        if not message:
            return
        self.commit_requested.emit(message)
        self.msg_edit.clear()

    # ------------------------------------------------------------------
    # diff card
    # ------------------------------------------------------------------

    def _show_diff_empty(self) -> None:
        self.diff_title_lbl.setText("")
        self.diff_text.setPlainText(self._tr("hist_diff_empty"))

    def _format_rev_metadata(self, rec: dict[str, Any]) -> str:
        """Format full revision metadata (message, metrics, time, parent) for bottom card."""
        lines: list[str] = []
        msg = str(rec.get("message") or "").strip()
        if msg:
            lines.append(msg)
        created = self._short_time(str(rec.get("created") or ""))
        parent_id = rec.get("parent_id") or "root"
        meta_bits = []
        if created:
            meta_bits.append(f"{self._tr('hist_col_time')}: {created}")
        meta_bits.append(f"parent: {parent_id}")
        lines.append(" · ".join(meta_bits))

        metrics = rec.get("metrics_summary") or {}
        m_bits: list[str] = []
        if metrics.get("swr") is not None:
            m_bits.append(f"SWR {metrics['swr']:.2f}")
        zin = metrics.get("zin_ohm")
        if isinstance(zin, dict) and zin.get("r") is not None and zin.get("x") is not None:
            m_bits.append(f"Zin {zin['r']:.1f}{zin['x']:+.1f}j Ω")
        if metrics.get("max_gain_dbi") is not None:
            m_bits.append(f"Gain {metrics['max_gain_dbi']:.2f} dBi")
        if metrics.get("fb_db") is not None:
            m_bits.append(f"F/B {metrics['fb_db']:.1f} dB")
        lines.append(
            f"{self._tr('hist_col_metrics')}: "
            + (" · ".join(m_bits) if m_bits else self._tr("hist_no_solve"))
        )
        return "\n".join(lines)

    def _on_selection_changed(self) -> None:
        items = self.tree.selectedItems()
        if not items or self._doc is None:
            self._show_diff_empty()
            return
        rev_id = items[0].data(0, _REV_ROLE)
        if rev_id:
            self._update_diff(rev_id)
            return
        branch = items[0].data(0, _BRANCH_ROLE)
        if branch:
            tip = (self._doc.branches or {}).get(branch)
            if tip and tip in self._doc.revisions:
                self._update_diff(tip)
                return
        self._show_diff_empty()

    def _update_diff(self, rev_id: str) -> None:
        doc = self._doc
        head_rev = (doc.head or {}).get("rev_id")
        dirty = is_dirty(doc)
        target = "WORKTREE" if dirty else head_rev
        rec = (doc.revisions or {}).get(rev_id) or {}
        meta_block = self._format_rev_metadata(rec) if rec else ""
        try:
            diff = diff_revisions(doc, rev_id, target)
            diff_block = self._summarize_diff(diff)
        except ModelGuardError:
            diff_block = ""
        if dirty:
            self.diff_title_lbl.setText(self._tr("hist_diff_vs_active", sel=rev_id))
        else:
            self.diff_title_lbl.setText(
                self._tr("hist_diff_vs_head", sel=rev_id, head=head_rev)
            )
        if meta_block and diff_block:
            self.diff_text.setPlainText(f"{meta_block}\n───\n{diff_block}")
        elif meta_block:
            self.diff_text.setPlainText(meta_block)
        else:
            self.diff_text.setPlainText(diff_block or self._tr("hist_diff_empty"))

    def _summarize_diff(self, diff: dict[str, Any]) -> str:
        lines: list[str] = []
        wires = diff.get("wires") or {}
        added = wires.get("added") or []
        removed = wires.get("removed") or []
        modified = wires.get("modified") or []
        if added:
            lines.append(f"+ {len(added)} wire(s) added")
        if removed:
            lines.append(f"- {len(removed)} wire(s) removed")
        for entry in modified:
            wid = entry.get("wire_id")
            if "delta_length" in entry:
                lines.append(f"~ wire {wid}: ΔL {entry['delta_length']:+.4f} m")
            else:
                lines.append(f"~ wire {wid}: modified")
        for item in diff.get("loads") or []:
            lines.append(f"load {item.get('change')} @ wire {item.get('wire')}")
        for item in diff.get("sources") or []:
            lines.append(f"source {item.get('change')} @ wire {item.get('wire')}")
        surface = diff.get("surface")
        if surface:
            for kind in ("added", "removed", "modified", "parametric"):
                for entry in surface.get(kind) or []:
                    lines.append(
                        f"{kind} {entry.get('kind')} "
                        f"(antenna {entry.get('antenna_index')})"
                    )
        for field, change in (diff.get("ground") or {}).items():
            lines.append(f"ground.{field}: {change.get('before')} → {change.get('after')}")
        for field, change in (diff.get("setup") or {}).items():
            lines.append(f"{field}: {change.get('before')} → {change.get('after')}")
        metrics = diff.get("metrics")
        if metrics:
            zin = metrics.get("delta_zin_ohm")
            if zin:
                lines.append(f"ΔZin: ΔR {zin['r']:+.2f} Ω, ΔX {zin['x']:+.2f} Ω")
            if metrics.get("delta_swr") is not None:
                lines.append(f"ΔSWR {metrics['delta_swr']:+.3f}")
            if metrics.get("delta_max_gain_dbi") is not None:
                lines.append(f"ΔGain {metrics['delta_max_gain_dbi']:+.2f} dBi")
            if metrics.get("delta_fb_db") is not None:
                lines.append(f"ΔFB {metrics['delta_fb_db']:+.2f} dB")
        if not lines:
            return self._tr("hist_diff_none")
        return "\n".join(lines)
