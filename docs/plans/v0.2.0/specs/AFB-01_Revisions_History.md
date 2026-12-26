# AFB-01 — Git-Like Revisions, History Tree & Compare Overlays

**Source notes:** `AGENT_DESIGN_BRANCHES.md` (= `Git-Like.md`, deduplicated).
**Depends on:** nothing. **Unlocks:** AFB-04 (Apply→Commit), AFB-10 (rev MCP tools).
**Effort:** 4–6 days. **Phase gate:** §7 below, all items.

## 1. Goal

Zero-dependency, in-file version control for `.afb.json`: commits, branches,
checkout, structural + metric diff, a visual DAG in a new left-pane
**History / История** tab, and dashed compare overlays on Pattern / Sweep /
Smith charts. No external VCS, no new dependency, no schema major bump.

## 2. Verified anchors (do not re-derive)

- `model/document.py`: `AntennaDocument` fields are `meta, ground, setup,
  antennas, results, optimizer_history`; `TOP_LEVEL_KEYS` is exactly those
  plus `schema`; `from_dict` calls `_no_unknown_keys` — **new top-level keys
  must be added to `TOP_LEVEL_KEYS` and handled in `to_dict`/`from_dict` or
  every file breaks.** `document_model_hash()` in `model/hashing.py` hashes
  `freq_hz, unit_mode, ground, setup, antennas` and returns a **raw 64-char
  lowercase hex string** (without `"sha256:"` prefix — `Provenance` prepends
  `"sha256:"` at call sites). Reuse `document_model_hash()` directly and
  format consistently as `f"sha256:{document_model_hash(doc)}"`.
- `model/errors.py`: `ModelGuardError` (ill-posed model) and
  `ProjectFileError` (malformed file). Use them; do not add a new error type.
- Left pane tabs are built in `ui/main_window.py` via `_build_*_tab()` +
  `_add_tab(widget, key)` with i18n keys in `ui/i18n.py` `CATALOG`
  (`en`/`ru`, key-parity enforced by `tests/test_m9c_i18n.py`). Current
  order (`main_window.py:459-464`): **Geometry, Elements, Ground,
  Solve / Sweep, Presets, Logs**. **Insert History between Presets and Logs.**
- Undo today is a plain snapshot list (`_undo_stack: list[dict]` in
  `main_window.py`). Checkout/Apply must push a snapshot through the
  existing undo path — there is no `QUndoStack` to plug into.
- Solved metrics for pills/diff come from `Solution` /
  `analysis/sweep.py:SweepPoint` (`zin_ohm`, `swr`, `max_gain_dbi`, `fb_db`,
  `power_balance_rel`). A commit without a synced solve stores
  `metrics_summary: None` — never fabricate metrics.

## 3. Data model — `src/antfieldbench/core/revisions.py` (new, headless)

⚠ **FROZEN CONVENTION — additive fields, all optional on load:**

```python
# AntennaDocument gains (all defaulted in from_dict when absent):
head:       {"branch": str, "rev_id": str | None}          # default {"main", None}
branches:   dict[str, str | None]                          # name -> tip rev_id; default {"main": None}
revisions:  dict[str, dict]                                # rev_id -> record (see below)
```

Revision record (JSON-serializable, stored verbatim):

| Field | Type | Rule |
|---|---|---|
| `rev_id` | `str` | First 8 hex chars of `sha256(canonical_json({"model": snapshot, "parent_id":…, "created":…}))` — see §3.1. Must be unique in `revisions`; on collision (same content+parent+second) append a counter suffix deterministically (`-2`, `-3`…). |
| `parent_id` | `str \| None` | Previous `head.rev_id` on the same branch, or `None` for the root commit. |
| `branch` | `str` | Branch the commit was made on. |
| `created` | `str` | ISO-8601 UTC, e.g. `2026-12-23T21:30:00Z`. |
| `message` | `str` | Non-empty after strip; else `ModelGuardError`. |
| `model_hash` | `str` | `document_model_hash()` of the snapshot (`sha256:<hex>`). |
| `model_snapshot` | `dict` | Exactly `{"meta", "ground", "setup", "antennas"}` — **no `results`, no `optimizer_history`, no nested `head/branches/revisions`**. Deep-copied. |
| `metrics_summary` | `dict \| None` | Optional `{"freq_hz", "zin_ohm": {"r_ohm", "x_ohm"}, "swr", "max_gain_dbi", "fb_db"}`; `None` when no synced solve exists at commit time. |

### 3.1 `rev_id` algorithm

```
payload = {"model": snapshot_dict, "parent_id": parent_id, "created": created_iso}
rev_id  = sha256(canonical_json(payload).encode()).hexdigest()[:8]
```
`canonical_json` from `model/hashing.py` (sorted keys, compact separators,
`allow_nan=False`). ⚠ If `created` has second resolution, two commits in the
same second of identical models collide — handle with the deterministic
suffix above and a test for it (§6). Do **not** include `message` in the
hash (same model re-committed with a new message must be a new rev via the
suffix, not a different hash family).

### 3.2 Core operations (pure functions on `AntennaDocument`, return `str`/`dict`)

```python
def ensure_revision_state(doc) -> None          # initialize head/branches/revisions if absent
def commit_revision(doc, message: str, metrics: dict | None = None) -> str
def create_branch(doc, branch_name: str, from_rev_id: str | None = None) -> str
def checkout_revision(doc, target: str) -> dict  # returns the restored snapshot's metrics_summary
def diff_revisions(doc, rev_a: str, rev_b: str) -> dict
def list_revisions(doc, branch: str | None = None) -> list[dict]  # newest first
```

Rules:
- `commit_revision`: snapshot current `meta/ground/setup/antennas`; set
  `parent_id = head.rev_id`; append record; `branches[head.branch] = rev_id`;
  `head.rev_id = rev_id`. **Dirty check is the caller's job** — committing an
  unchanged model is legal (it records a checkpoint) but the GUI must show
  the dirty indicator honestly (see §5).
- `create_branch`: refuse empty/whitespace name, refuse duplicate name
  (`ModelGuardError` naming the branch). `from_rev_id` defaults to
  `head.rev_id`; unknown rev → `ModelGuardError`. Sets
  `branches[name] = from_rev_id` and **switches `head` to the new branch**
  (zip requirement). If `from_rev_id is None` (no commits yet) the branch
  tip is `None` — allowed.
- `checkout_revision`: resolve `target` as branch name first, then rev_id;
  unknown → `ModelGuardError`. Restore snapshot into `meta/ground/setup/
  antennas` (rebuild via `AntennaDocument.from_dict` on a merged dict so
  schema guards run). When checking out a **branch name** (or a `rev_id` that
  is the current tip of its branch), set `head = {"branch": branch_name,
  "rev_id": target_rev_id}`. When checking out a **non-tip `rev_id`**, set
  `head = {"branch": None, "rev_id": target_rev_id}` (detached HEAD) and
  refuse `commit_revision` while detached with a clear `ModelGuardError`
  telling the user to run `create_branch` first (prevents silently
  overwriting later commits on the original branch). **Must not touch
  `revisions`/`branches` themselves.** Push undo snapshot in the UI layer
  before checkout.
- `diff_revisions`: structural diff keyed by wire `id` (`int`):
  added/removed wires; per modified wire `ΔL`, coordinate deltas per
  endpoint; load/source changes keyed by `(wire, pulse)` / 0-based list index
  (`Source` and `Load` have **no `id` field** in `document.py:245-290`),
  listing changed fields; **3D surface (`antenna.surface`) and parametric
  (`antenna.parametric`) changes** (`template`, `params`, `offset_m`,
  `rotation_deg`, `kind`) so 3D surface presets never produce empty diffs;
  ground changes (mode/height/terrain fields); `setup`/`meta.freq_hz`
  changes. Metric deltas only when **both** sides have `metrics_summary`:
  `Δzin_ohm` (complex → `{"r":…, "x":…}`), `Δswr`, `Δmax_gain_dbi`, `Δfb_db`.
  Return `{"rev_a", "rev_b", "wires": {...}, "loads": [...], "sources": [...],
  "surface": {...} | None, "ground": {...}, "setup": {...},
  "metrics": {...} | None}`.
- All functions mutate `doc` in place and return values; **no file I/O in
  this module** — saving is the CLI/GUI's job (single write path).

## 4. CLI — `src/antfieldbench/cli.py`

```
antfieldbench rev log      <path> [--json] [--branch NAME]
antfieldbench rev commit   <path> -m "message" [--metrics-json FILE]
antfieldbench rev branch   <path> <name> [--from REV]
antfieldbench rev checkout <path> <branch_or_rev>
antfieldbench rev diff     <path> <rev_a> <rev_b> [--json]
```
*(Note: `--metrics-json FILE` accepts a JSON output file produced by
`antfieldbench solve --json` to populate `metrics_summary`; if omitted,
`metrics_summary` is stored as `None`. Create `src/antfieldbench/core/__init__.py`
and include `src/antfieldbench/core` in the headless-purity check.)*
Exit codes follow the existing convention: `0` ok, `2` guard/file error
(message on stderr, file untouched). `rev log` prints newest-first:
`rev_id  branch  created  message  [SWR … · … dBi]`; `--json` emits the
full `list_revisions()` records. `rev commit` loads, commits, saves
atomically via `io/project.save_project`. Human-readable output for
`log/diff` mirrors the GUI; `--json` is the machine contract (stable key
names as in §3.2). Register as a subparser group `rev` with sub-subparsers
(the existing flat `add_subparsers` pattern does not support nesting — add
`p_rev = sub.add_parser("rev")` + `p_rev.add_subparsers(dest="rev_cmd")`).
CLI parity log line for every GUI action: `rev commit <path> -m "…"`.

## 5. GUI — History tab (`src/antfieldbench/ui/history_tab.py`, new)

Built in `main_window.py` like the other `_build_*_tab()` methods; keep all
widget code in the new module, only wiring in `main_window.py`.

- **Top bar:** current-branch badge, message `QLineEdit` + **Commit**
  button, **+ Branch** button (prompt for name, `--from` = current tip),
  dirty indicator: "● Unsaved changes vs `<rev_id>`" when
  `document_model_hash(doc) != model_hash(head rev)` (or "No commits yet").
- **DAG tree:** `QTreeWidget` with a custom paint delegate is acceptable;
  a simpler honest first cut is a `QTreeWidget` grouped by branch (lane
  colour per branch, deterministic palette from `ui/theme.py` tokens) —
  **do not fake a graph**: rows must be ordered by commit chain
  (`parent_id` walk from branch tip), not by timestamp alone. Each row:
  node dot, short `rev_id`, branch tag, message, timestamp, metric pill
  (`SWR 1.15 · 7.8 dBi` or `no solve`). Context menu / double-click:
  **Checkout**, **Create Branch Here…**, **Pin as Compare Overlay**.
  Pinning is stored in UI state only (not persisted in the project file).
- **Bottom diff card:** selecting a node shows `diff_revisions(head_rev,
  selected)` vs the *active* model, or vs `head.rev_id` when dirty — label
  which. Empty state: "Select a revision to see what changed."
- **Compare overlay:** when pinned, `ui/sweep_plot.py`, `ui/smith_view.py`,
  and `ui/pattern_view.py` draw the pinned revision's last solved curve as
  a **dashed** reference series. ⚠ The pinned revision's curve must come
  from its stored `metrics_summary` + a **re-solve on demand** (checkout is
  destructive; instead solve a throwaway clone of the snapshot in a
  `ui/workers.py:ComputeWorker` and cache by `model_hash`). If no solve is
  available, show the pill only and say "Solve to preview" — never draw a
  guessed curve. Unpin on `head` change.
- All four themes via `ui/theme.py` tokens only (no hard-coded colours);
  EN/RU via new `CATALOG` keys (`tab_history`, `hist_commit`, `hist_branch`,
  …). RU: `История`, `Коммит`, `Ветка`, `Сравнить`, … (final wording in
  `ui/i18n.py`).

## 6. Tests — `tests/test_revisions.py`

Positive: commit → `head`/`branches` updated, `model_hash` matches
`document_model_hash`; branch from tip and from explicit rev; checkout
round-trip restores **bit-exact** `model_hash` (compare canonical JSON);
diff of a wire lengthened by 0.1 m + load changed reports `ΔL = 0.1`,
metric deltas present when both sides solved; `rev log/commit/branch/
checkout/diff` CLI parity (run CLI, reload file, assert state);
legacy `.afb.json` fixture without `head/branches/revisions` loads, solves,
saves, and first commit initialises state; GUI offscreen: History tab
renders, commit from UI updates badge, dirty indicator toggles.
Tamper/negative (must fail loudly): duplicate/empty branch name;
checkout unknown rev; commit with empty message; checkout a snapshot with
an injected invalid wire (guard must refuse and leave `doc` unchanged —
assert hash before/after); same-second duplicate commit gets suffixed id.
`tests/test_m9c_i18n.py` must pass unchanged (key parity + RU Cyrillic).

## 7. Acceptance

- [ ] All §6 tests pass; `ruff` clean; headless-purity grep clean.
- [ ] `antfieldbench rev …` works on a fresh `new dipole` file and on a
      pre-v0.2.0 fixture; file is byte-unchanged when a command is refused.
- [ ] History tab usable in EN and RU, all 4 themes, offscreen + on a real
      display (visual check recorded in the PR notes).
- [ ] Docs updated: `docs/FILE_FORMATS.md` (new fields), `docs/CLI_REFERENCE.md`,
      `ui/docs_dialog.py`, `CHANGELOG.md` Unreleased.

## 8. Non-goals / risks

- No merge, rebase, or conflict UI (branches are independent lines; merging
  two wire geometries is a physics decision, not a VCS one). No deletion of
  revisions in v0.2.0.
- Risk: snapshot bloat for large arrays. Mitigate: snapshots store only
  `meta/ground/setup/antennas`; document the size in `docs/FILE_FORMATS.md`.
  Pruning is a v0.3.0 decision.
- Risk: `rev_id` collision handling diverges between CLI and GUI — both go
  through `core/revisions.py` only.
