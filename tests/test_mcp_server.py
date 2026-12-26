"""Tests for AFB-10 MCP AI Connector, shared headless AI tools, OpenCode config,
ReAct Copilot loop, Settings AI panel, and Right-Sidebar AI Copilot integration.
"""
from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

from antfieldbench.ai.client import run_copilot_turn  # noqa: E402
from antfieldbench.ai.config import (  # noqa: E402
    DEFAULT_OPENCODE_CONFIG_JSON,
    ThreadStore,
    build_claude_cursor_mcp_snippet,
    build_opencode_mcp_snippet,
    expand_env_tokens,
    parse_opencode_config,
)
from antfieldbench.ai.tools import (  # noqa: E402
    ALL_TOOL_FUNCTIONS,
    EXTENDED_TOOL_NAMES,
    MUTATING_TOOL_NAMES,
    OPENAI_TOOL_SCHEMAS,
    REQUIRED_TOOL_NAMES,
    af_build_template,
    af_check_limits,
    af_edit_antenna,
    af_inspect_project,
    af_list_catalog,
    af_load_preset,
    af_match,
    af_optimize,
    af_rev_branch,
    af_rev_commit,
    af_s_params,
    af_set_limits,
    af_solve,
    af_sweep,
    af_tdr,
    af_tolerance,
    af_update_geometry,
    dispatch_tool,
)
from antfieldbench.io.project import load_project  # noqa: E402
from antfieldbench.mcp_server import create_mcp_server  # noqa: E402
from antfieldbench.model.hashing import document_model_hash  # noqa: E402
from antfieldbench.settings import AppSettings, load_settings, save_settings  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FORBIDDEN_HEADLESS_IMPORTS = {"PySide6", "pyvista", "vtk", "matplotlib"}


# ---------------------------------------------------------------------------
# 1. Headless purity & tool schema integrity
# ---------------------------------------------------------------------------


def test_ai_and_mcp_modules_are_headless():
    targets = [
        _REPO_ROOT / "src" / "antfieldbench" / "mcp_server.py",
        *sorted((_REPO_ROOT / "src" / "antfieldbench" / "ai").glob("*.py")),
    ]
    assert len(targets) >= 6
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".", 1)[0]
                    assert root_mod not in _FORBIDDEN_HEADLESS_IMPORTS, (
                        f"Headless leak {alias.name} in {path}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".", 1)[0]
                assert root_mod not in _FORBIDDEN_HEADLESS_IMPORTS, (
                    f"Headless leak {node.module} in {path}"
                )


def test_tool_registry_and_openai_schemas():
    assert len(REQUIRED_TOOL_NAMES) == 11
    assert len(EXTENDED_TOOL_NAMES) == 8
    assert len(ALL_TOOL_FUNCTIONS) == 19
    assert set(REQUIRED_TOOL_NAMES) | set(EXTENDED_TOOL_NAMES) == set(ALL_TOOL_FUNCTIONS)
    assert set(MUTATING_TOOL_NAMES) <= set(ALL_TOOL_FUNCTIONS)
    schema_names = [s["function"]["name"] for s in OPENAI_TOOL_SCHEMAS]
    assert len(schema_names) == 19
    assert set(schema_names) == set(ALL_TOOL_FUNCTIONS)


# ---------------------------------------------------------------------------
# 2. MCP server registration & live invocation
# ---------------------------------------------------------------------------


def test_mcp_server_tool_and_prompt_registration():
    anyio = pytest.importorskip("anyio")
    pytest.importorskip("mcp")

    srv_core = create_mcp_server(include_extended=False)
    srv_full = create_mcp_server(include_extended=True)

    async def _inspect():
        core_tools = await srv_core.list_tools()
        full_tools = await srv_full.list_tools()
        prompts = await srv_full.list_prompts()
        call_res = await srv_full.call_tool("af_list_catalog", {"kind": "templates"})
        return core_tools, full_tools, prompts, call_res

    core_tools, full_tools, prompts, call_res = anyio.run(_inspect)
    assert {t.name for t in core_tools} == set(REQUIRED_TOOL_NAMES)
    assert {t.name for t in full_tools} == set(ALL_TOOL_FUNCTIONS)
    assert any(p.name == "design_optimal_antenna" for p in prompts)
    assert call_res is not None


# ---------------------------------------------------------------------------
# 3. Core 11-tool round-trip, hash chain & provenance
# ---------------------------------------------------------------------------


def test_core_tool_roundtrip_and_hash_chain(tmp_path: Path):
    p = tmp_path / "dipole_opt.afb.json"

    r_build = af_build_template("dipole", str(p), 14.15e6)
    assert r_build["ok"] is True
    assert p.exists()
    assert r_build["model_hash"] == document_model_hash(load_project(p))

    r_insp = af_inspect_project(str(p))
    assert r_insp["ok"] is True
    assert r_insp["model_hash"] == r_build["model_hash"]
    assert r_insp["check"]["errors"] == []
    assert len(r_insp["document"]["antennas"][0]["wires"]) == 1

    # Update geometry slightly (half-length tweak within thin-wire guard)
    w0 = dict(r_insp["document"]["antennas"][0]["wires"][0])
    w0["p1"] = {"x": 0.0, "y": -5.05, "z": 0.0}
    w0["p2"] = {"x": 0.0, "y": 5.05, "z": 0.0}
    r_upd = af_update_geometry(str(p), wires=[w0])
    assert r_upd["ok"] is True
    assert r_upd["model_hash"] == document_model_hash(load_project(p))
    assert r_upd["model_hash"] != r_build["model_hash"]

    # CAD editor action: scale to 14.2 MHz
    r_edit = af_edit_antenna(str(p), "scale", {"target_freq_hz": 14.2e6})
    assert r_edit["ok"] is True
    assert r_edit["model_hash"] == document_model_hash(load_project(p))

    # Solve with default backend -> must be galerkin_pws with finite outputs
    r_solve = af_solve(str(p), include_farfield=True)
    assert r_solve["ok"] is True
    assert r_solve["provenance"]["backend"] == "galerkin_pws"
    assert math.isfinite(r_solve["zin_ohm"]["re"])
    assert math.isfinite(r_solve["zin_ohm"]["im"])
    assert math.isfinite(r_solve["swr"]) and r_solve["swr"] >= 1.0
    assert math.isfinite(r_solve["max_gain_dbi"])
    # Strict JSON-safety check (no NaN/Inf)
    json.dumps(r_solve, allow_nan=False)

    # Frequency sweep
    r_sw = af_sweep(str(p), 13.8e6, 14.6e6, n_points=5)
    assert r_sw["ok"] is True
    assert len(r_sw["points"]) == 5
    assert "bw_2to1_hz" in r_sw
    assert math.isfinite(r_sw["min_swr"])

    # Feedpoint match (apply to separate path)
    p_matched = tmp_path / "dipole_matched.afb.json"
    r_match = af_match(str(p), mode="series", apply_out_path=str(p_matched))
    assert r_match["ok"] is True
    assert p_matched.exists()
    assert r_match["model_hash"] == document_model_hash(load_project(p_matched))

    # Bounded optimization (single-param Nelder-Mead on wire 1 endpoint p2 y-coord)
    p_opt = tmp_path / "dipole_after_opt.afb.json"
    r_opt = af_optimize(
        str(p),
        params=[{"wire_id": 1, "endpoint": "p2", "axis": "y", "lo": 4.8, "hi": 5.3}],
        out_path=str(p_opt),
        max_evals=40,
    )
    assert r_opt["ok"] is True
    assert p_opt.exists()
    assert r_opt["model_hash"] == document_model_hash(load_project(p_opt))

    # Set & check limits
    r_lim_set = af_set_limits(
        str(p),
        rules=[{"metric": "swr", "op": "<=", "threshold": 10.0}],
    )
    assert r_lim_set["ok"] is True
    r_lim = af_check_limits(str(p))
    assert r_lim["ok"] is True
    assert r_lim["passed"] is True

    # Revisions: commit initial, create branch, commit again
    r_c0 = af_rev_commit(str(p), "baseline dipole")
    assert r_c0["ok"] is True
    r_br = af_rev_branch(str(p), "opt-try")
    assert r_br["ok"] is True
    assert r_br["branch"] == "opt-try"
    r_c1 = af_rev_commit(str(p), "tuned dipole")
    assert r_c1["ok"] is True
    assert r_c1["branch"] == "opt-try"


# ---------------------------------------------------------------------------
# 4. Extended tools smoke
# ---------------------------------------------------------------------------


def test_extended_tools_catalog_preset_tdr_sparams_tolerance(tmp_path: Path):
    cat = af_list_catalog("all")
    assert cat["ok"] is True
    assert "dipole" in cat["wire_templates"]
    assert len(cat["presets"]) >= 20

    p = tmp_path / "preset_dipole.afb.json"
    r_pre = af_load_preset("dipole_20m", str(p))
    assert r_pre["ok"] is True
    assert p.exists()

    # 1-port dipole refuses multi-port S-parameter analysis honestly
    r_sp_1p = af_s_params(str(p))
    assert r_sp_1p["ok"] is False
    assert r_sp_1p["error_type"] == "ModelGuardError"

    # 2-port phased array succeeds with S-matrix & MIMO ECC/TARC
    p_arr = tmp_path / "array_2p.afb.json"
    r_arr = af_load_preset("phased_verticals_2el_40m", str(p_arr))
    assert r_arr["ok"] is True
    r_sp = af_s_params(str(p_arr))
    assert r_sp["ok"] is True
    assert r_sp["n_ports"] >= 2
    assert "s_db" in r_sp
    assert "ecc" in r_sp

    r_tdr = af_tdr(str(p), 10e6, 20e6, n_points=8)
    assert r_tdr["ok"] is True
    assert r_tdr["resolution_m"] > 0.0

    r_tol = af_tolerance(str(p), specs=["wire_length:1:0.02"], trials=2, seed=7)
    assert r_tol["ok"] is True
    assert r_tol["n_trials"] == 2


# ---------------------------------------------------------------------------
# 5. Honest guard refusals leave disk byte-identical & server recovers
# ---------------------------------------------------------------------------


def test_honest_refusal_on_guard_violation_leaves_disk_identical(tmp_path: Path):
    p = tmp_path / "guarded.afb.json"
    assert af_build_template("dipole", str(p), 14.15e6)["ok"] is True
    raw_before = p.read_bytes()

    # Violate thin-wire delta/a guard with huge wire radius
    doc = load_project(p).to_dict()
    w0 = dict(doc["antennas"][0]["wires"][0])
    w0["radius_mm"] = 500.0
    r_bad = af_update_geometry(str(p), wires=[w0])
    assert r_bad["ok"] is False
    assert r_bad["error_type"] == "ModelGuardError"
    assert p.read_bytes() == raw_before

    # Unknown template & unknown preset
    r_unk_tpl = af_build_template("nonexistent_ant", str(tmp_path / "x.afb.json"), 14e6)
    assert r_unk_tpl["ok"] is False
    assert "valid_templates" in r_unk_tpl

    r_unk_pre = af_load_preset("nonexistent_preset_xyz", str(tmp_path / "y.afb.json"))
    assert r_unk_pre["ok"] is False

    # Next valid tool call still succeeds cleanly
    r_ok = af_solve(str(p), include_farfield=False)
    assert r_ok["ok"] is True


# ---------------------------------------------------------------------------
# 6. CLI `antfieldbench mcp` graceful degradation when `mcp` is missing
# ---------------------------------------------------------------------------


def test_cli_mcp_graceful_degradation_when_mcp_missing():
    code = (
        "import sys\n"
        "class _BlockMCP:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'mcp' or fullname.startswith('mcp.'):\n"
        "            raise ModuleNotFoundError(\"No module named 'mcp'\")\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockMCP())\n"
        "from antfieldbench.cli import main\n"
        "raise SystemExit(main(['mcp']))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "MCP support requires the 'ai' extra: uv sync --extra ai" in proc.stderr
    assert "Traceback" not in proc.stderr


# ---------------------------------------------------------------------------
# 7. OpenCode config parsing, MCP snippets & ThreadStore persistence
# ---------------------------------------------------------------------------


def test_opencode_config_and_thread_store(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TEST_AI_KEY", "sk-secret-123")
    assert expand_env_tokens("{env:TEST_AI_KEY}") == "sk-secret-123"
    assert expand_env_tokens("{env:MISSING_VAR_XYZ}") == ""

    parsed = parse_opencode_config(DEFAULT_OPENCODE_CONFIG_JSON)
    assert parsed.error == ""
    assert len(parsed.models) >= 2
    ep = parsed.resolve_model()
    assert ep is not None
    assert ep.key == "local/basalt-ada"

    custom_cfg = json.dumps(
        {
            "model": "custom/qwen",
            "provider": {
                "custom": {
                    "name": "Custom",
                    "options": {
                        "baseURL": "http://localhost:9000/v1/",
                        "apiKey": "{env:TEST_AI_KEY}",
                    },
                    "models": {"qwen": {"name": "Qwen"}},
                }
            },
        }
    )
    parsed2 = parse_opencode_config(custom_cfg)
    assert parsed2.error == ""
    ep2 = parsed2.resolve_model("custom/qwen")
    assert ep2 is not None
    assert ep2.base_url == "http://localhost:9000/v1"
    assert ep2.api_key == "sk-secret-123"

    bad = parse_opencode_config("{not json")
    assert bad.error != ""
    assert bad.models == []

    oc_snip = json.loads(build_opencode_mcp_snippet())
    assert "antfieldbench" in oc_snip["mcp"]
    assert oc_snip["mcp"]["antfieldbench"]["command"] == ["antfieldbench", "mcp"]

    oc_resolved = json.loads(build_opencode_mcp_snippet(resolve_command=True))
    cmd_argv = oc_resolved["mcp"]["antfieldbench"]["command"]
    assert cmd_argv[-1] == "mcp"
    assert Path(cmd_argv[0]).is_file() or cmd_argv[0] == "antfieldbench"

    cl_snip = json.loads(build_claude_cursor_mcp_snippet())
    assert "antfieldbench" in cl_snip["mcpServers"]
    cl_resolved = json.loads(build_claude_cursor_mcp_snippet(resolve_command=True))
    assert cl_resolved["mcpServers"]["antfieldbench"]["args"][-1] == "mcp"

    store = ThreadStore(tmp_path / "threads")
    t = store.create_thread(title="2m Yagi Design", model_key="custom/qwen")
    t.messages.append({"role": "user", "content": "Build 2m Yagi"})
    store.save_thread(t)
    t2 = store.create_thread(title="40m Dipole", model_key="custom/qwen")
    store.set_pinned(t.id, True)
    store.rename_thread(t.id, "Pinned 2m Yagi")
    listed = store.list_threads()
    assert len(listed) == 2
    assert listed[0].id == t.id
    assert listed[0].pinned is True
    assert listed[0].title == "Pinned 2m Yagi"
    loaded = store.load_thread(t.id)
    assert loaded is not None
    assert loaded.title == "Pinned 2m Yagi"
    assert len(loaded.messages) == 1
    assert store.delete_thread(t.id) is True
    assert store.delete_thread(t2.id) is True
    assert store.list_threads() == []


# ---------------------------------------------------------------------------
# 8. Headless ReAct Copilot loop with scripted fake LLM endpoint
# ---------------------------------------------------------------------------


def test_copilot_react_loop_builds_and_solves_antenna(tmp_path: Path):
    out_path = str(tmp_path / "ai_ant.afb.json")
    endpoint = parse_opencode_config(DEFAULT_OPENCODE_CONFIG_JSON).resolve_model()
    assert endpoint is not None

    call_idx = {"n": 0}

    def fake_request(_ep, messages, *, tools=None, **_kw):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "tc_1",
                                    "type": "function",
                                    "function": {
                                        "name": "af_build_template",
                                        "arguments": json.dumps(
                                            {
                                                "template": "dipole",
                                                "out_path": out_path,
                                                "freq_hz": 144.2e6,
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        if call_idx["n"] == 2:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "tc_2",
                                    "type": "function",
                                    "function": {
                                        "name": "af_solve",
                                        "arguments": json.dumps(
                                            {
                                                "project_path": out_path,
                                                "include_farfield": True,
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        # Extract real SWR from the tool message
        last_tool = json.loads(messages[-1]["content"])
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": (
                            f"Built and solved 2m dipole: SWR {last_tool['swr']:.2f}, "
                            f"Gmax {last_tool['max_gain_dbi']:.2f} dBi."
                        ),
                    }
                }
            ]
        }

    res = run_copilot_turn(
        endpoint,
        [],
        "Design a 2m dipole at 144.2 MHz",
        tool_schemas=OPENAI_TOOL_SCHEMAS,
        tool_executor=dispatch_tool,
        active_project_path=out_path,
        request_fn=fake_request,
    )
    assert not res.error
    assert len(res.tool_events) == 2
    assert Path(out_path).exists()
    assert "SWR" in res.final_text


# ---------------------------------------------------------------------------
# 9. Settings persistence + GUI right-sidebar Copilot live sync
# ---------------------------------------------------------------------------


def test_settings_and_gui_right_panel_copilot(tmp_path: Path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.main_window import build_main_window
    from antfieldbench.ui.settings_dialog import SettingsDialog

    # Factory defaults: Context Help on left (1-click toggle), AI Copilot open on right
    fresh = AppSettings().normalized()
    assert fresh.left_panel_mode == "help"
    assert fresh.right_panel_mode == "copilot"
    assert fresh.show_left_sidebar is False
    assert fresh.show_context_help is True

    # AppSettings round-trip (including left/right sidebars & conflict normalization)
    cfg_path = tmp_path / "settings.json"
    s0 = AppSettings(
        left_panel_mode="help",
        right_panel_mode="copilot",
        ai_opencode_config=DEFAULT_OPENCODE_CONFIG_JSON,
        ai_active_model="openai/gpt-4o",
        ai_max_steps=8,
    )
    save_settings(s0, cfg_path)
    s1 = load_settings(cfg_path)
    assert s1.left_panel_mode == "help"
    assert s1.right_panel_mode == "copilot"
    assert s1.ai_active_model == "openai/gpt-4o"
    assert s1.ai_max_steps == 8
    assert "basalt-ada" in s1.ai_opencode_config
    # Duplicate non-none sidebar normalizes left to none
    dup = AppSettings(left_panel_mode="copilot", right_panel_mode="copilot").normalized()
    assert dup.left_panel_mode == "none"
    assert dup.right_panel_mode == "copilot"

    app = QApplication.instance() or QApplication([])

    # SettingsDialog AI controls, automatic side-panel swap & live JSON validation
    dlg = SettingsDialog(s1, lang="en")
    try:
        assert dlg.cb_left_panel.currentData() == "help"
        assert dlg.cb_right_panel.currentData() == "copilot"
        assert dlg.sp_ai_max_steps.value() == 8
        assert "✓" in dlg.lbl_ai_json_status.text()

        # Selecting Copilot on Left automatically swaps Help to Right
        dlg.cb_left_panel.setCurrentIndex(dlg.cb_left_panel.findData("copilot"))
        app.processEvents()
        assert dlg.cb_left_panel.currentData() == "copilot"
        assert dlg.cb_right_panel.currentData() == "help"

        # Selecting Copilot on Right swaps Help back to Left
        dlg.cb_right_panel.setCurrentIndex(dlg.cb_right_panel.findData("copilot"))
        app.processEvents()
        assert dlg.cb_right_panel.currentData() == "copilot"
        assert dlg.cb_left_panel.currentData() == "help"

        dlg.ed_opencode_json.setPlainText("{invalid json")
        app.processEvents()
        assert "⚠" in dlg.lbl_ai_json_status.text()

        dlg.btn_ai_reset.click()
        app.processEvents()
        assert "✓" in dlg.lbl_ai_json_status.text()
    finally:
        dlg.close()

    # MainWindow dual sidebars (no inline Help/Copilot tabs) + live mutation + undo
    win = build_main_window(
        settings=AppSettings(
            language="en",
            theme="light",
            left_panel_mode="help",
            right_panel_mode="copilot",
            show_left_sidebar=True,
        ),
        auto_compute=False,
    )
    try:
        win.resize(1380, 860)
        win.show()
        app.processEvents()

        # Inline Help/Copilot selector was removed from sidebar header
        assert not hasattr(win, "btn_right_help")
        assert not hasattr(win, "btn_right_copilot")
        assert win.pane_left_sidebar.isVisible() is True
        assert win.pane_help.isVisible() is True
        assert win.lbl_left_sidebar_title.text().startswith("CONTEXT HELP")
        assert win.lbl_right_sidebar_title.text() == "AI COPILOT"

        # Auto-swap moves Copilot to Left and Help to Right seamlessly
        win.set_left_panel_mode("copilot", persist=False)
        app.processEvents()
        assert win._settings.left_panel_mode == "copilot"
        assert win._settings.right_panel_mode == "help"
        assert win.lbl_left_sidebar_title.text() == "AI COPILOT"
        assert win.lbl_right_sidebar_title.text().startswith("CONTEXT HELP")

        # Move Copilot back to Right
        win.set_right_panel_mode("copilot", persist=False)
        app.processEvents()
        assert win._settings.left_panel_mode == "help"
        assert win._settings.right_panel_mode == "copilot"

        win._load_preset_by_key("dipole_20m", force_auto=False)
        app.processEvents()
        orig_freq = win.doc.meta.freq_hz
        turn_calls = {"n": 0}

        # Attachments + Antigravity popovers smoke
        sample_s1p = tmp_path / "bench.s1p"
        sample_s1p.write_text("# MHz S RI R 50\n144.2 0.1 -0.05\n", encoding="utf-8")
        win.copilot_panel.attach_file(str(sample_s1p))
        app.processEvents()
        assert len(win.copilot_panel._attachments) == 1
        assert win.copilot_panel._attach_strip.isVisible() is True

        captured_prompts: list[str] = []

        def fake_gui_request(_ep, messages, *, tools=None, **_kw) -> dict[str, Any]:
            turn_calls["n"] += 1
            for msg in messages:
                if msg.get("role") == "user":
                    captured_prompts.append(str(msg.get("content") or ""))
            active_path = win.copilot_panel._active_project_path
            assert active_path
            if turn_calls["n"] == 1:
                return {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Building a 2m dipole now.",
                                "tool_calls": [
                                    {
                                        "id": "gui_tc_1",
                                        "type": "function",
                                        "function": {
                                            "name": "af_build_template",
                                            "arguments": json.dumps(
                                                {
                                                    "template": "dipole",
                                                    "out_path": active_path,
                                                    "freq_hz": 144.2e6,
                                                }
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": (
                                "Built a 2m dipole at **144.2 MHz**.\n\n"
                                "| Metric | Value |\n|---|---|\n| Freq | 144.2 MHz |"
                            ),
                        }
                    }
                ]
            }

        win.copilot_panel._request_fn = fake_gui_request
        assert win.copilot_panel.send_message("Build 2m dipole") is True
        assert win.copilot_panel._attachments == []

        deadline = time.monotonic() + 8.0
        while win.copilot_panel._busy and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()

        assert win.copilot_panel._busy is False
        assert any("bench.s1p" in p for p in captured_prompts)
        assert win.doc.meta.freq_hz == pytest.approx(144.2e6)
        assert win.undo() is True
        assert win.doc.meta.freq_hz == pytest.approx(orig_freq)

        # Popover creation smoke (Model, Thread, AddContext)
        win.copilot_panel._open_model_popup()
        assert win.copilot_panel._active_popup is not None
        win.copilot_panel._active_popup.close()
        win.copilot_panel._open_thread_popup()
        assert win.copilot_panel._active_popup is not None
        win.copilot_panel._active_popup.close()
        win.copilot_panel._open_add_context_popup()
        assert win.copilot_panel._active_popup is not None
        win.copilot_panel._active_popup.close()

        # Per-family HiDPI (2x Retina) model & action icons (no Gemini star for non-Gemini)
        from PySide6.QtCore import QSize

        from antfieldbench.ui.copilot_popovers import (
            detect_model_family,
            make_copy_icon,
            make_folder_icon,
            make_model_icon,
            make_model_pixmap,
            make_paperclip_icon,
            make_pencil_icon,
            make_pin_icon,
            make_target_icon,
            make_trash_icon,
            make_wave_icon,
        )

        assert detect_model_family("Qwen3.8 Flash-Next 256K") == "qwen"
        assert detect_model_family("Qwen4 1M") == "qwen"
        assert detect_model_family("Mistral 5 Nano 256K") == "mistral"
        assert detect_model_family("Muse Glimmer 1.5 256K") == "muse"
        assert detect_model_family("Inkling 2 Mini 1M") == "inkling"
        assert detect_model_family("Claude Sonnet 4") == "claude"
        assert detect_model_family("GPT-4o") == "openai"
        assert detect_model_family("Gemini 2.5 Pro") == "gemini"
        assert detect_model_family("Custom Finetune", "custom", "local") == "generic"
        for sample in (
            "Qwen4 1M",
            "Mistral 5 Nano 256K",
            "Muse Glimmer 1.5 256K",
            "Inkling 2 Mini 1M",
            "Claude Sonnet 4",
            "GPT-4o",
            "Gemini 2.5 Pro",
            "DeepSeek R1",
            "Llama 4",
            "Custom Model",
        ):
            pm = make_model_pixmap(sample, size=16, is_dark=False)
            assert not pm.isNull() and pm.devicePixelRatio() == 2.0 and pm.width() == 32
            ic = make_model_icon(sample, size=15, is_dark=False)
            assert not ic.isNull()
        for ic, sz in (
            (make_copy_icon("#666", 13), 13),
            (make_pin_icon("#666", size=13), 13),
            (make_pencil_icon("#666", 13), 13),
            (make_trash_icon("#D70015", 13), 13),
            (make_paperclip_icon("#666", 14), 14),
            (make_folder_icon("#666", 14), 14),
            (make_wave_icon("#666", 14), 14),
            (make_target_icon("#666", 14), 14),
        ):
            pm2 = ic.pixmap(QSize(sz, sz), 2.0)
            assert pm2.devicePixelRatio() == 2.0 and pm2.width() == sz * 2

        # Live EN <-> RU switch works cleanly across both sidebar headers
        win.set_lang("ru")
        app.processEvents()
        assert win.lbl_right_sidebar_title.text() == "ИИ-ПОМОЩНИК"
        assert win.lbl_left_sidebar_title.text().startswith("КОНТЕКСТНАЯ СПРАВКА")
        assert win.copilot_panel.btn_workspace_folder.text().startswith("Папка:")
        win.set_lang("en")
        app.processEvents()
        assert win.lbl_right_sidebar_title.text() == "AI COPILOT"
        assert win.lbl_left_sidebar_title.text().startswith("CONTEXT HELP")
        assert win.copilot_panel.btn_workspace_folder.text().startswith("Folder:")

        # Workspace folder & SettingsDialog round-trip
        custom_ws = tmp_path / "my_ai_projects"
        dlg = win.open_settings()
        dlg.ed_ai_workspace_dir.setText(str(custom_ws))
        dlg._emit_changed()
        app.processEvents()
        assert win._settings.ai_workspace_dir == str(custom_ws)
        t_new = win.copilot_panel.new_thread()
        art_dir = win.copilot_panel.current_thread_artifacts_dir(create=True)
        assert art_dir.parent == custom_ws
        assert art_dir.is_dir()
        assert t_new.artifacts_dir == str(art_dir)
        active_p, _ = win._copilot_project_provider()
        assert active_p is not None and Path(active_p).parent == art_dir
        dlg.close()
    finally:
        win.close()


def test_ai_workspace_settings_and_per_thread_artifacts(tmp_path: Path) -> None:
    """AI workspace setting persists; relative AI tool paths save per thread."""
    from antfieldbench.ai.client import build_system_prompt, run_copilot_turn
    from antfieldbench.ai.config import (
        DEFAULT_OPENCODE_CONFIG_JSON,
        ThreadStore,
        parse_opencode_config,
        resolve_ai_workspace_root,
        thread_artifacts_dir,
    )
    from antfieldbench.ai.tools import OPENAI_TOOL_SCHEMAS, dispatch_tool
    from antfieldbench.settings import (
        AppSettings,
        default_ai_workspace_dir,
        load_settings,
        save_settings,
    )
    from antfieldbench.ui.theme import THEMES, build_qss

    # 1. Default & persisted AppSettings.ai_workspace_dir
    assert default_ai_workspace_dir().name == "AI_Projects"
    ws_root = tmp_path / "AntProjects"
    cfg_file = tmp_path / "settings.json"
    save_settings(AppSettings(ai_workspace_dir=str(ws_root)), cfg_file)
    reloaded = load_settings(cfg_file)
    assert reloaded.ai_workspace_dir == str(ws_root)
    assert resolve_ai_workspace_root(reloaded.ai_workspace_dir) == ws_root

    # 2. Per-thread folder creation & stability across thread renames
    store = ThreadStore(tmp_path / "threads")
    t1 = store.create_thread("Starlink Ka Array")
    t2 = store.create_thread("2m Yagi Match")
    d1 = thread_artifacts_dir(t1, ws_root, create=True)
    d2 = thread_artifacts_dir(t2, ws_root, create=True)
    assert d1.is_dir() and d2.is_dir()
    assert d1 != d2
    assert d1.parent == ws_root and d2.parent == ws_root
    store.set_artifacts_dir(t1.id, d1)
    t1_renamed = store.rename_thread(t1.id, "Renamed Dish Study")
    assert t1_renamed is not None
    assert thread_artifacts_dir(t1_renamed, ws_root) == d1

    # 3. System prompt & relative path resolution inside run_copilot_turn
    prompt = build_system_prompt(artifacts_dir=str(d1))
    assert str(d1) in prompt
    assert "/var/folders" in prompt

    ep = parse_opencode_config(DEFAULT_OPENCODE_CONFIG_JSON).resolve_model()
    assert ep is not None
    step = {"n": 0}

    def fake_req(_ep, _msgs, **_kw) -> dict[str, Any]:
        step["n"] += 1
        if step["n"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "rel_1",
                                    "type": "function",
                                    "function": {
                                        "name": "af_build_template",
                                        "arguments": json.dumps(
                                            {
                                                "template": "dipole",
                                                "out_path": "candidate_2m.afb.json",
                                                "freq_hz": 145e6,
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        if step["n"] == 2:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "rel_2",
                                    "type": "function",
                                    "function": {
                                        "name": "af_inspect_project",
                                        "arguments": json.dumps(
                                            {"project_path": "candidate_2m.afb.json"}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {
            "choices": [
                {"message": {"role": "assistant", "content": "Saved inside thread folder."}}
            ]
        }

    turn = run_copilot_turn(
        ep,
        [],
        "Build 2m dipole candidate",
        tool_schemas=OPENAI_TOOL_SCHEMAS,
        tool_executor=dispatch_tool,
        artifacts_dir=str(d1),
        request_fn=fake_req,
    )
    expected_file = d1 / "candidate_2m.afb.json"
    assert turn.error is None
    assert expected_file.is_file()
    assert str(expected_file) in turn.mutated_paths
    assert len(turn.tool_events) == 2
    assert turn.tool_events[1]["ok"] is True

    # 4. InfoCard & PresetCard borders restored across all 4 themes
    for pal in THEMES.values():
        qss = build_qss(pal)
        assert "QFrame#PresetCard, QFrame#InfoCard {\n        background-color:" in qss
        assert f"border: 1px solid {pal['border']};" in qss


def test_ai_3d_surface_tools_end_to_end(tmp_path: Path) -> None:
    """All 3D surface AI tool paths (build, update_geometry, edit_antenna) succeed."""
    from antfieldbench.ai.tools import dispatch_tool

    # 1. af_build_template for a 3D surface (plain, flat options, nested params, & 'surface')
    p_plain = tmp_path / "sotm_30g.afb.json"
    r1 = dispatch_tool(
        "af_build_template",
        {"template": "sotm_phased_array", "out_path": str(p_plain), "freq_hz": 30e9},
    )
    assert r1["ok"] is True, r1
    assert p_plain.is_file()

    p_flat = tmp_path / "sotm_flat.afb.json"
    r2 = dispatch_tool(
        "af_build_template",
        {
            "template": "sotm_phased_array",
            "out_path": str(p_flat),
            "freq_hz": 20e9,
            "options": {"nx": 2, "ny": 2},
        },
    )
    assert r2["ok"] is True, r2

    p_surf = tmp_path / "hex_aesa.afb.json"
    r3 = dispatch_tool(
        "af_build_template",
        {
            "template": "surface",
            "out_path": str(p_surf),
            "freq_hz": 11.7e9,
            "options": {"kind": "hex_patch_aesa", "params": {"n_rings": 1}},
        },
    )
    assert r3["ok"] is True, r3

    # 2. af_update_geometry with partial surface payload (uses singular ant['surface'])
    r_upd = dispatch_tool(
        "af_update_geometry",
        {
            "project_path": str(p_flat),
            "freq_hz": 22e9,
            "surface": {"params": {"steer_theta_deg": 15.0}},
        },
    )
    assert r_upd["ok"] is True, r_upd

    # 3. af_edit_antenna: scale (target_freq_hz), translate, rotate, update_surface_params & alias
    r_scale = dispatch_tool(
        "af_edit_antenna",
        {
            "project_path": str(p_flat),
            "action": "scale",
            "params": {"target_freq_hz": 30e9},
        },
    )
    assert r_scale["ok"] is True, r_scale
    assert r_scale["freq_hz"] == pytest.approx(30e9)

    r_tr = dispatch_tool(
        "af_edit_antenna",
        {
            "project_path": str(p_flat),
            "action": "translate",
            "params": {"dx": 0.01, "dy": -0.02, "dz": 0.03},
        },
    )
    assert r_tr["ok"] is True, r_tr

    r_rot = dispatch_tool(
        "af_edit_antenna",
        {
            "project_path": str(p_flat),
            "action": "rotate",
            "params": {"axis": "z", "angle_deg": 30.0},
        },
    )
    assert r_rot["ok"] is True, r_rot

    r_up1 = dispatch_tool(
        "af_edit_antenna",
        {
            "project_path": str(p_flat),
            "action": "update_surface_params",
            "params": {"steer_theta_deg": 20.0},
        },
    )
    assert r_up1["ok"] is True, r_up1

    r_up2 = dispatch_tool(
        "af_edit_antenna",
        {
            "project_path": str(p_flat),
            "action": "update_surface",
            "params": {"surface": {"params": {"steer_phi_deg": 45.0}}},
        },
    )
    assert r_up2["ok"] is True, r_up2


def test_ai_ask_user_selection_card_stop_btn_and_resizable_input(tmp_path: Path) -> None:
    """Interactive af_ask_user cards, inline fallback parser, muted Stop icon, and input resize."""
    from antfieldbench.ai.client import (
        parse_inline_question_options,
        run_copilot_turn,
    )
    from antfieldbench.ai.config import (
        DEFAULT_OPENCODE_CONFIG_JSON,
        ThreadStore,
        parse_opencode_config,
    )
    from antfieldbench.ai.tools import OPENAI_TOOL_SCHEMAS, dispatch_tool

    # 1. Fallback parser extracts clickable options from numbered clarification text
    sample_reply = (
        "Please confirm:\n"
        "1. **Frequency:** Is it 1440 MHz (1.44 GHz), or a different band?\n"
        "2. **Link:** Downlink only, uplink only, or both?\n"
        "3. **Polarization:** RHCP, LHCP, or linear?\n"
        "4. **Form factor:** Flat patch panel (Starlink-like), wire Yagi, "
        "helix/QFH, or phased array?\n"
        "5. **Goals/limits:** Target gain, beam steering, and maximum size?\n"
        "If you want a quick starting point, I can default to: "
        "**1440 MHz, RHCP, 4x4 patch AESA** — then solve."
    )
    inferred = parse_inline_question_options(sample_reply)
    assert inferred is not None
    assert len(inferred["questions"]) == 5
    assert "RHCP" in inferred["questions"][2]["options"]
    assert "LHCP" in inferred["questions"][2]["options"]
    assert "1440 MHz" in inferred["default_summary"]

    # 2. run_copilot_turn with interactive_ask=True pauses cleanly on af_ask_user
    ep = parse_opencode_config(DEFAULT_OPENCODE_CONFIG_JSON).resolve_model()
    assert ep is not None
    seen_tool_names: list[str] = []

    ask_payload = {
        "title": "Bureau 1440 Antenna Specs",
        "default_summary": "Ka-band 20 GHz, RHCP, 4x4 patch AESA",
        "questions": [
            {
                "id": "band",
                "question": "Band / Frequency",
                "options": ["Ka-band (20 GHz)", "Ku-band (11.7 GHz)"],
            },
            {
                "id": "pol",
                "question": "Polarization",
                "options": ["RHCP", "LHCP", "Linear"],
            },
        ],
    }

    def fake_ask_req(_ep, _msgs, *, tools=None, **_kw) -> dict[str, Any]:
        seen_tool_names.extend(
            t["function"]["name"]
            for t in (tools or [])
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        )
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Let's confirm the satellite antenna requirements.",
                        "tool_calls": [
                            {
                                "id": "ask_1",
                                "type": "function",
                                "function": {
                                    "name": "af_ask_user",
                                    "arguments": json.dumps(ask_payload),
                                },
                            }
                        ],
                    }
                }
            ]
        }

    turn = run_copilot_turn(
        ep,
        [],
        "Create antenna for Bureau 1440 satellites",
        tool_schemas=OPENAI_TOOL_SCHEMAS,
        tool_executor=dispatch_tool,
        interactive_ask=True,
        request_fn=fake_ask_req,
    )
    assert "af_ask_user" in seen_tool_names
    assert turn.error is None
    assert turn.pending_questions is not None
    assert turn.pending_questions["title"] == "Bureau 1440 Antenna Specs"
    assert len(turn.pending_questions["questions"]) == 2
    assert turn.new_messages[-1]["role"] == "tool"
    assert turn.new_messages[-1]["name"] == "af_ask_user"

    # 3. GUI CopilotPanelWidget: interactive card, muted Stop icon, & drag-resizable input
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSize
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.copilot_panel import CopilotPanelWidget
    from antfieldbench.ui.copilot_popovers import make_stop_icon
    from antfieldbench.ui.theme import DARK_PALETTE

    app = QApplication.instance() or QApplication([])
    store = ThreadStore(tmp_path / "threads")
    sent_answers: list[str] = []

    def fake_panel_req(_ep, messages, **_kw) -> dict[str, Any]:
        last_u = next(
            (m.get("content", "") for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        sent_answers.append(str(last_u))
        if len(sent_answers) == 1:
            return fake_ask_req(_ep, messages)
        return {"choices": [{"message": {"role": "assistant", "content": "Got it, building now!"}}]}

    panel = CopilotPanelWidget(
        palette=DARK_PALETTE,
        lang="en",
        thread_store=store,
        workspace_dir=str(tmp_path / "ws"),
        request_fn=fake_panel_req,
    )
    try:
        # Muted circular Stop button (28x28, 2x icon, no garish vivid red border)
        assert panel.btn_stop.width() == 28 and panel.btn_stop.height() == 28
        assert panel.btn_stop.text() == ""
        assert "#ff5a52" not in panel.btn_stop.styleSheet().lower()
        stop_pm = make_stop_icon("#D95C5A", 12).pixmap(QSize(12, 12), 2.0)
        assert stop_pm.devicePixelRatio() == 2.0 and stop_pm.width() == 24

        # Adjustable prompt height clamping & drag handler
        assert panel.input_edit.height() == 52
        panel._on_input_drag_start()
        panel._on_input_drag_move(70)
        assert panel.input_edit.height() == 122
        assert panel.set_input_height(999) == 280
        assert panel.set_input_height(10) == 42
        panel.composer_resize_handle.reset_requested.emit()
        assert panel.input_edit.height() == 52

        # Send prompt -> receives af_ask_user -> renders interactive card -> submit selection
        assert panel.send_message("Bureau 1440 antenna") is True
        deadline = time.monotonic() + 8.0
        while panel._busy and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        assert panel._active_ask_card is not None
        assert panel._active_ask_card.select_option(0, "Ka-band (20 GHz)") is True
        assert panel._active_ask_card.select_option(1, "RHCP") is True
        assert panel._active_ask_card.submit() is True

        deadline = time.monotonic() + 8.0
        while panel._busy and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        assert len(sent_answers) == 2
        assert "Ka-band (20 GHz)" in sent_answers[1]
        assert "RHCP" in sent_answers[1]
        assert panel._active_ask_card is None
    finally:
        panel.close()


def test_ai_mmwave_wire_phased_array_and_permissions(tmp_path: Path) -> None:
    """30 GHz wire phased_array builds cleanly; AI permissions gate LAN/Internet/external files."""
    from antfieldbench.ai.client import run_copilot_turn
    from antfieldbench.ai.config import (
        DEFAULT_OPENCODE_CONFIG_JSON,
        ModelEndpoint,
        ThreadStore,
        parse_opencode_config,
    )
    from antfieldbench.ai.permissions import (
        classify_endpoint_scope,
        classify_tool_permissions,
        default_ai_permissions,
    )
    from antfieldbench.ai.tools import OPENAI_TOOL_SCHEMAS, dispatch_tool
    from antfieldbench.settings import AppSettings, load_settings, save_settings

    # 1. 30 GHz wire phased_array auto-scales thin-wire radius_mm and exposes accepted_options
    p_pa = tmp_path / "pa_30ghz.afb.json"
    r_pa = dispatch_tool(
        "af_build_template",
        {
            "template": "phased_array",
            "out_path": str(p_pa),
            "freq_hz": 30e9,
            "options": {"architecture": "planar", "nx": 2, "ny": 2},
        },
    )
    assert r_pa["ok"] is True, r_pa
    assert p_pa.is_file()

    r_bad = dispatch_tool(
        "af_build_template",
        {
            "template": "phased_array",
            "out_path": str(tmp_path / "bad.afb.json"),
            "freq_hz": 30e9,
            "options": {"n_elements": 4},
        },
    )
    assert r_bad["ok"] is False
    assert "accepted_options" in r_bad and any("nx=" in o for o in r_bad["accepted_options"])

    # 2. Endpoint & path permission classification + AppSettings persistence
    assert classify_endpoint_scope("http://127.0.0.1:8080/v1") == "local_network"
    assert classify_endpoint_scope("http://localhost:11434/v1") == "local_network"
    assert classify_endpoint_scope("http://192.168.1.50:8080/v1") == "local_network"
    assert classify_endpoint_scope("http://basalt.local:8080/v1") == "local_network"
    assert classify_endpoint_scope("https://api.openai.com/v1") == "internet"
    assert classify_endpoint_scope("https://api.anthropic.com/v1") == "internet"

    ws_dir = tmp_path / "thread_ws"
    ws_dir.mkdir()
    ext_file = tmp_path / "outside_project.afb.json"
    chk_in = classify_tool_permissions(
        "af_build_template",
        {"out_path": str(ws_dir / "inside.afb.json")},
        artifacts_dir=str(ws_dir),
    )
    assert chk_in and chk_in[0]["scope"] == "workspace_write"

    chk_ext = classify_tool_permissions(
        "af_build_template",
        {"out_path": str(ext_file)},
        artifacts_dir=str(ws_dir),
    )
    assert chk_ext and chk_ext[0]["scope"] == "external_files"

    cfg_path = tmp_path / "perm_settings.json"
    s0 = AppSettings(
        ai_permissions={
            "workspace_write": "ask",
            "external_files": "deny",
            "local_network": "auto",
            "internet": "ask",
        }
    )
    save_settings(s0, cfg_path)
    s1 = load_settings(cfg_path)
    assert s1.ai_permissions == {
        "workspace_write": "ask",
        "external_files": "deny",
        "local_network": "auto",
        "internet": "ask",
    }

    # 3. Headless permission gate: Internet denied BEFORE request_fn runs
    cloud_ep = ModelEndpoint(
        key="openai/gpt-4o",
        provider_id="openai",
        provider_name="OpenAI",
        model_id="gpt-4o",
        model_name="GPT-4o",
        base_url="https://api.openai.com/v1",
        api_key="test",
    )
    called_net = {"n": 0}

    def fake_cloud_req(_ep, _msgs, **_kw) -> dict[str, Any]:
        called_net["n"] += 1
        return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    res_denied = run_copilot_turn(
        cloud_ep,
        [],
        "hi",
        tool_schemas=OPENAI_TOOL_SCHEMAS,
        tool_executor=dispatch_tool,
        permission_policy=default_ai_permissions(),
        permission_checker=lambda _req: "deny",
        request_fn=fake_cloud_req,
    )
    assert called_net["n"] == 0
    assert res_denied.error and "internet" in res_denied.error.lower()

    # 4. Headless permission gate: external file write denied BEFORE touching disk
    local_ep = parse_opencode_config(DEFAULT_OPENCODE_CONFIG_JSON).resolve_model()
    assert local_ep is not None
    step_ext = {"n": 0}

    def fake_ext_write_req(_ep, _msgs, **_kw) -> dict[str, Any]:
        step_ext["n"] += 1
        if step_ext["n"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "ext_1",
                                    "type": "function",
                                    "function": {
                                        "name": "af_build_template",
                                        "arguments": json.dumps(
                                            {
                                                "template": "dipole",
                                                "out_path": str(ext_file),
                                                "freq_hz": 145e6,
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Understood."}}]}

    res_ext_deny = run_copilot_turn(
        local_ep,
        [],
        "Write outside",
        tool_schemas=OPENAI_TOOL_SCHEMAS,
        tool_executor=dispatch_tool,
        artifacts_dir=str(ws_dir),
        permission_policy=default_ai_permissions(),
        permission_checker=lambda _req: "deny",
        request_fn=fake_ext_write_req,
    )
    assert not ext_file.exists()
    assert res_ext_deny.tool_events[0]["ok"] is False
    assert res_ext_deny.tool_events[0]["result"]["error_type"] == "PermissionError"

    # Allowing external file write once creates the file cleanly
    step_ext["n"] = 0
    res_ext_ok = run_copilot_turn(
        local_ep,
        [],
        "Write outside",
        tool_schemas=OPENAI_TOOL_SCHEMAS,
        tool_executor=dispatch_tool,
        artifacts_dir=str(ws_dir),
        permission_policy=default_ai_permissions(),
        permission_checker=lambda _req: "allow_once",
        request_fn=fake_ext_write_req,
    )
    assert ext_file.is_file()
    assert res_ext_ok.tool_events[0]["ok"] is True

    # 5. GUI CopilotPanelWidget: inline permission card -> Always Allow persists
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.copilot_panel import CopilotPanelWidget
    from antfieldbench.ui.settings_dialog import SettingsDialog
    from antfieldbench.ui.theme import DARK_PALETTE

    app = QApplication.instance() or QApplication([])
    dlg = SettingsDialog(s1, lang="en")
    try:
        assert dlg.cb_perm_workspace.currentData() == "ask"
        assert dlg.cb_perm_external.currentData() == "deny"
        assert dlg.cb_perm_local_net.currentData() == "auto"
        assert dlg.cb_perm_internet.currentData() == "ask"
        assert dlg.current_settings().ai_permissions == s1.ai_permissions
    finally:
        dlg.close()

    emitted_perms: list[dict[str, str]] = []
    store = ThreadStore(tmp_path / "perm_threads")
    panel = CopilotPanelWidget(
        palette=DARK_PALETTE,
        lang="en",
        thread_store=store,
        opencode_json=DEFAULT_OPENCODE_CONFIG_JSON,
        active_model="openai/gpt-4o",
        max_steps=1,
        workspace_dir=str(ws_dir),
        permissions=default_ai_permissions(),
        request_fn=fake_cloud_req,
    )
    panel.permissions_changed.connect(lambda p: emitted_perms.append(dict(p)))
    try:
        assert panel.send_message("Check cloud API") is True
        deadline = time.monotonic() + 5.0
        while panel._active_perm_card is None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        assert panel._active_perm_card is not None
        panel._active_perm_card.choose("allow_always")
        deadline = time.monotonic() + 5.0
        while panel._busy and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        assert called_net["n"] == 1
        assert emitted_perms and emitted_perms[-1]["internet"] == "auto"
    finally:
        panel.close()


def test_ai_permission_gated_web_search_and_folder_tools(tmp_path: Path) -> None:
    """af_web_search / af_web_fetch / af_list_folder / af_read_text_file are permission-gated."""
    from antfieldbench.ai.client import build_system_prompt, run_copilot_turn
    from antfieldbench.ai.config import DEFAULT_OPENCODE_CONFIG_JSON, parse_opencode_config
    from antfieldbench.ai.permissions import classify_tool_permissions, default_ai_permissions
    from antfieldbench.ai.tools import OPENAI_TOOL_SCHEMAS, dispatch_tool
    from antfieldbench.ai.web_tools import af_list_folder, af_read_text_file

    # 1. System prompt documents permission-gated web & file tools when enabled
    prompt = build_system_prompt(interactive_tools=True)
    assert "af_web_search" in prompt and "af_web_fetch" in prompt
    assert "af_list_folder" in prompt and "af_read_text_file" in prompt

    # 2. Classification: af_web_search -> internet; af_web_fetch -> internet/local_network
    c_search = classify_tool_permissions("af_web_search", {"query": "Bureau 1440 Ka band"})
    assert len(c_search) == 1 and c_search[0]["scope"] == "internet"
    c_pub = classify_tool_permissions("af_web_fetch", {"url": "https://example.com/spec"})
    assert len(c_pub) == 1 and c_pub[0]["scope"] == "internet"
    c_lan = classify_tool_permissions("af_web_fetch", {"url": "http://192.168.1.50/spec"})
    assert len(c_lan) == 1 and c_lan[0]["scope"] == "local_network"

    # 3. Local folder/file tools work and respect external_files permission gate
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ext_dir = tmp_path / "ext_specs"
    ext_dir.mkdir()
    spec_file = ext_dir / "bureau1440.txt"
    spec_file.write_text("Downlink: 20 GHz Ka-band\nUplink: 30 GHz\n", encoding="utf-8")

    listed = af_list_folder(str(ext_dir))
    assert listed["ok"] is True and listed["entries"][0]["name"] == "bureau1440.txt"
    read_res = af_read_text_file(str(spec_file))
    assert read_res["ok"] is True and "20 GHz" in read_res["content"]

    # 4. End-to-end turn: local model calls af_web_search -> triggers internet permission gate!
    local_ep = parse_opencode_config(DEFAULT_OPENCODE_CONFIG_JSON).resolve_model()
    assert local_ep is not None
    perm_requests: list[dict[str, Any]] = []
    step = {"n": 0}

    def fake_search_turn(_ep, _msgs, *, tools=None, **_kw) -> dict[str, Any]:
        step["n"] += 1
        names = {t["function"]["name"] for t in (tools or []) if isinstance(t, dict)}
        assert {"af_web_search", "af_web_fetch", "af_list_folder", "af_read_text_file"} <= names
        if step["n"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "ws_1",
                                    "type": "function",
                                    "function": {
                                        "name": "af_web_search",
                                        "arguments": json.dumps({"query": "Bureau 1440 Ka band"}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Permission denied."}}]}

    def capture_deny(req: dict[str, Any]) -> str:
        perm_requests.append(dict(req))
        return "deny"

    turn = run_copilot_turn(
        local_ep,
        [],
        "Search the internet for Bureau 1440 frequencies",
        tool_schemas=OPENAI_TOOL_SCHEMAS,
        tool_executor=dispatch_tool,
        artifacts_dir=str(ws_dir),
        interactive_tools=True,
        permission_policy=default_ai_permissions(),
        permission_checker=capture_deny,
        request_fn=fake_search_turn,
    )
    assert len(perm_requests) == 1
    assert perm_requests[0]["scope"] == "internet"
    assert "Bureau 1440" in perm_requests[0]["detail"]
    assert turn.tool_events[0]["ok"] is False
    assert turn.tool_events[0]["result"]["error_type"] == "PermissionError"

    # External file read through interactive_tools also prompts external_files gate
    ext_reqs: list[dict[str, Any]] = []
    step["n"] = 0

    def fake_read_turn(_ep, _msgs, **_kw) -> dict[str, Any]:
        step["n"] += 1
        if step["n"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "rf_1",
                                    "type": "function",
                                    "function": {
                                        "name": "af_read_text_file",
                                        "arguments": json.dumps({"path": str(spec_file)}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Read specs."}}]}

    def capture_allow(req: dict[str, Any]) -> str:
        ext_reqs.append(dict(req))
        return "allow_once"

    turn2 = run_copilot_turn(
        local_ep,
        [],
        "Read external specs file",
        tool_schemas=OPENAI_TOOL_SCHEMAS,
        tool_executor=dispatch_tool,
        artifacts_dir=str(ws_dir),
        interactive_tools=True,
        permission_policy=default_ai_permissions(),
        permission_checker=capture_allow,
        request_fn=fake_read_turn,
    )
    assert len(ext_reqs) == 1 and ext_reqs[0]["scope"] == "external_files"
    assert turn2.tool_events[0]["ok"] is True
    assert "20 GHz" in turn2.tool_events[0]["result"]["content"]


def test_mcp_surface_farfield_limits_aliases_and_continuous_feed_offset(tmp_path: Path) -> None:
    """3D surface af_solve/af_check_limits return far-field metrics; aliases & feed offset work."""
    from antfieldbench.ai.tools import OPENAI_TOOL_SCHEMAS, dispatch_tool
    from antfieldbench.formulation.rwg import DEFAULT_MAX_SURFACE_RWG_EDGES
    from antfieldbench.formulation.rwg_satcom import build_sotm_phased_array

    # 1. patch_ground: feed_offset_frac 0.36 vs 0.38 yield distinct physical feed stations & Zin
    p36 = tmp_path / "pg_036.afb.json"
    p38 = tmp_path / "pg_038.afb.json"
    r36 = dispatch_tool(
        "af_build_template",
        {
            "template": "patch_ground",
            "out_path": str(p36),
            "freq_hz": 2.45e9,
            "options": {"feed_offset_frac": 0.36},
        },
    )
    r38 = dispatch_tool(
        "af_build_template",
        {
            "template": "patch_ground",
            "out_path": str(p38),
            "freq_hz": 2.45e9,
            "options": {"feed_offset_frac": 0.38},
        },
    )
    assert r36["ok"] is True and r38["ok"] is True

    s36 = dispatch_tool("af_solve", {"project_path": str(p36), "include_farfield": True})
    s38 = dispatch_tool("af_solve", {"project_path": str(p38), "include_farfield": True})
    assert s36["ok"] is True, s36
    assert s38["ok"] is True, s38
    assert s36["max_gain_dbi"] is not None and s36["max_gain_dbi"] > 6.5
    assert s36["max_gain_dir_deg"] is not None
    assert s36["fb_db"] is not None and s36["fb_db"] > 8.0
    assert s36["power_balance_rel"] is not None
    assert abs(s36["zin_ohm"]["re"] - s38["zin_ohm"]["re"]) > 0.1

    # 2. af_set_limits accepts shorthand aliases (type/max/min/freq_hz) & af_check_limits works
    lim_schema = next(
        s["function"]["parameters"]["properties"]["rules"]
        for s in OPENAI_TOOL_SCHEMAS
        if s["function"]["name"] == "af_set_limits"
    )
    assert "metric" in lim_schema["items"]["properties"]

    r_lim = dispatch_tool(
        "af_set_limits",
        {
            "project_path": str(p36),
            "rules": [
                {"type": "swr", "max": 5.0, "freq_hz": 2.45e9},
                {"type": "max_gain_dbi", "min": 6.0},
            ],
        },
    )
    assert r_lim["ok"] is True, r_lim
    assert r_lim["n_rules"] == 2

    chk = dispatch_tool("af_check_limits", {"project_path": str(p36)})
    assert chk["ok"] is True, chk
    assert chk["solve"]["max_gain_dbi"] is not None
    assert chk["n_rules"] == 2

    # 3. sotm_phased_array 8x8 fits under dense cap (6000); invalid surface params report bounds
    _v, _t, edges_8x8, _f, _m = build_sotm_phased_array(20e9, nx=8, ny=8, mesh_subdiv=2)
    assert len(edges_8x8) <= DEFAULT_MAX_SURFACE_RWG_EDGES

    bad_surf = dispatch_tool(
        "af_build_template",
        {
            "template": "sotm_phased_array",
            "out_path": str(tmp_path / "bad_sotm.afb.json"),
            "freq_hz": 20e9,
            "options": {"nx": 12},
        },
    )
    assert bad_surf["ok"] is False
    assert "accepted_options" in bad_surf and any("nx" in o for o in bad_surf["accepted_options"])


def test_mcp_layer1_guides_resources_prompts_and_metrics(tmp_path: Path) -> None:
    """Layer 1: universal MCP guides/resources/prompts + polarization, mesh, and bw_1p5_hz."""
    anyio = pytest.importorskip("anyio")
    pytest.importorskip("mcp")

    from antfieldbench.ai.guides import (
        ANTENNA_METHODOLOGY_INSTRUCTIONS,
        MCP_GUIDE_RESOURCES,
        MCP_WORKFLOW_PROMPTS,
    )
    from antfieldbench.ai.tools import dispatch_tool
    from antfieldbench.formulation.rwg_meshes import SURFACE_TEMPLATES

    srv = create_mcp_server(include_extended=True)
    instructions = getattr(srv, "instructions", "") or ""
    assert "Coarse -> Fine" in instructions
    assert "antfieldbench://guides/templates" in instructions
    assert "Bureau1440" not in instructions
    assert "Bureau1440" not in ANTENNA_METHODOLOGY_INSTRUCTIONS

    async def _inspect_guides():
        resources = await srv.list_resources()
        prompts = await srv.list_prompts()
        contents = {}
        for res in resources:
            uri = str(res.uri)
            raw = await srv.read_resource(uri)
            if isinstance(raw, list):
                text = "\n".join(str(getattr(c, "content", getattr(c, "text", c))) for c in raw)
            else:
                text = str(raw)
            contents[uri] = text
        p_match = await srv.get_prompt(
            "tune_match",
            {"project_path": "demo.afb.json", "target_freq_hz": "11700000000", "target_swr": "1.3"},
        )
        p_cp = await srv.get_prompt(
            "make_cp",
            {"project_path": "demo.afb.json", "sense": "RHCP", "target_ar_db": "3.0"},
        )
        return resources, prompts, contents, p_match, p_cp

    resources, prompts, contents, p_match, p_cp = anyio.run(_inspect_guides)

    expected_uris = {row[0] for row in MCP_GUIDE_RESOURCES}
    assert expected_uris <= {str(r.uri) for r in resources}

    expected_prompts = {fn.__name__ for fn in MCP_WORKFLOW_PROMPTS}
    assert expected_prompts <= {p.name for p in prompts}

    # Verify dynamic templates guide covers all 20 3D surface templates and guard bounds
    tpl_md = contents["antfieldbench://guides/templates"]
    for tpl in SURFACE_TEMPLATES:
        assert f"`{tpl}`" in tpl_md
    assert "feed_offset_frac" in tpl_md
    assert "Coarse -> Fine" in contents["antfieldbench://guides/methodology"]
    assert "tune_match" in contents["antfieldbench://guides/workflows"]
    assert "11700.000 MHz" in str(p_match)
    assert "RHCP" in str(p_cp)

    # Verify af_solve returns polarization + mesh counts on CP surface & wire dipole
    p_cp_file = tmp_path / "cp_patch.afb.json"
    b_cp = dispatch_tool(
        "af_build_template",
        {
            "template": "patch_truncated_cp",
            "out_path": str(p_cp_file),
            "freq_hz": 2.45e9,
            "options": {"pol_sense": 1, "n_patch": 4},
        },
    )
    assert b_cp["ok"] is True, b_cp

    s_cp = dispatch_tool("af_solve", {"project_path": str(p_cp_file), "include_farfield": True})
    assert s_cp["ok"] is True, s_cp
    assert isinstance(s_cp["polarization"], dict)
    assert s_cp["polarization"]["sense"]
    assert s_cp["polarization"]["ar_db"] is not None
    assert s_cp["polarization"]["g_rhcp_dbic"] is not None
    assert s_cp["polarization"]["g_lhcp_dbic"] is not None
    assert s_cp["mesh"]["is_surface"] is True
    assert s_cp["mesh"]["n_triangles"] > 0
    assert s_cp["mesh"]["n_rwg_edges"] > 0
    assert s_cp["mesh"]["max_rwg_edges"] >= s_cp["mesh"]["n_rwg_edges"]

    # Verify wire af_solve mesh counts + af_sweep bw_1p5_hz alongside bw_2to1_hz
    p_dip = tmp_path / "dip_bw.afb.json"
    assert dispatch_tool(
        "af_build_template",
        {"template": "dipole", "out_path": str(p_dip), "freq_hz": 14.15e6},
    )["ok"] is True
    s_dip = dispatch_tool("af_solve", {"project_path": str(p_dip), "include_farfield": True})
    assert s_dip["ok"] is True
    assert s_dip["mesh"]["is_surface"] is False
    assert s_dip["mesh"]["n_wires"] == 1
    assert s_dip["mesh"]["n_segments"] > 0
    assert "Linear" in s_dip["polarization"]["sense"]

    sw = dispatch_tool(
        "af_sweep",
        {
            "project_path": str(p_dip),
            "f_start_hz": 13.0e6,
            "f_stop_hz": 15.5e6,
            "n_points": 9,
        },
    )
    assert sw["ok"] is True, sw
    assert "bw_1p5_hz" in sw and "bw_2to1_hz" in sw
    assert sw["bw_1p5_hz"] is not None and sw["bw_2to1_hz"] is not None
    assert 0.0 <= sw["bw_1p5_hz"] <= sw["bw_2to1_hz"] + 1e-6

    # Verify af_list_catalog tool fallback exposes guides & structured guard specs
    cat_all = dispatch_tool("af_list_catalog", {"kind": "all"})
    assert cat_all["ok"] is True
    assert "guides_available" in cat_all and "methodology" in cat_all["guides_available"]
    assert "Coarse -> Fine" in cat_all["methodology_summary"]

    cat_tpl = dispatch_tool("af_list_catalog", {"kind": "templates", "query": "sotm"})
    assert cat_tpl["ok"] is True
    assert "sotm_phased_array" in cat_tpl["surface_param_specs"]
    nx_spec = next(
        row for row in cat_tpl["surface_param_specs"]["sotm_phased_array"] if row["name"] == "nx"
    )
    assert nx_spec["min"] == 2 and nx_spec["max"] == 8

    cat_guides = dispatch_tool("af_list_catalog", {"kind": "guides"})
    assert cat_guides["ok"] is True
    assert set(cat_guides["guides"]) == {"methodology", "templates", "workflows"}
    assert "Coarse -> Fine" in cat_guides["guides"]["methodology"]

    cat_meth = dispatch_tool("af_list_catalog", {"kind": "methodology"})
    cat_wf = dispatch_tool("af_list_catalog", {"kind": "workflows"})
    cat_specs = dispatch_tool(
        "af_list_catalog", {"kind": "template_specs", "query": "patch_ground"}
    )
    assert cat_meth["ok"] is True and "Coarse -> Fine" in cat_meth["methodology_guide_md"]
    assert cat_wf["ok"] is True and "tune_match" in cat_wf["workflows_guide_md"]
    assert cat_specs["ok"] is True and "patch_ground" in cat_specs["surface_param_specs"]


def test_configurable_rwg_edge_limit_settings_ram_bounds_and_ui(tmp_path: Path) -> None:
    """Dense RWG cap defaults to 8500 (covers 5x5 subdiv 4 & 6x6 subdiv 3), scales by RAM."""
    from PySide6.QtWidgets import QApplication

    from antfieldbench.formulation.rwg import (
        DEFAULT_MAX_SURFACE_RWG_EDGES,
        HARD_MAX_SURFACE_RWG_EDGES,
        MIN_SURFACE_RWG_EDGES,
        estimate_rwg_dense_ram_gb,
        get_max_surface_rwg_edges,
        recommended_max_surface_rwg_edges,
        set_max_surface_rwg_edges,
    )
    from antfieldbench.formulation.rwg_satcom import build_sotm_phased_array
    from antfieldbench.ui.settings_dialog import SettingsDialog

    assert MIN_SURFACE_RWG_EDGES == 6000
    assert DEFAULT_MAX_SURFACE_RWG_EDGES == 8500
    assert HARD_MAX_SURFACE_RWG_EDGES == 32000

    # Hardware-aware machine caps scale cleanly with system RAM (23% matrix budget)
    assert recommended_max_surface_rwg_edges(8.0) == 11000
    assert recommended_max_surface_rwg_edges(16.0) == 15500
    assert recommended_max_surface_rwg_edges(32.0) == 22000
    assert recommended_max_surface_rwg_edges(64.0) == 31000
    assert recommended_max_surface_rwg_edges(128.0) == HARD_MAX_SURFACE_RWG_EDGES
    assert recommended_max_surface_rwg_edges(0.0) == 16000
    assert (
        DEFAULT_MAX_SURFACE_RWG_EDGES
        <= recommended_max_surface_rwg_edges(None)
        <= HARD_MAX_SURFACE_RWG_EDGES
    )

    mat_gb, peak_gb = estimate_rwg_dense_ram_gb(8500)
    assert 0.9 < mat_gb < 1.2 and peak_gb > mat_gb

    # 6x6 SOTM subdiv=3 (6,305 edges) & 5x5 subdiv=4 (8,060 edges) fit under default 8,500 cap
    _v, _t, edges_6x6_s3, _f, _m = build_sotm_phased_array(19.95e9, nx=6, ny=6, mesh_subdiv=3)
    assert 6000 < len(edges_6x6_s3) <= DEFAULT_MAX_SURFACE_RWG_EDGES
    _v2, _t2, edges_5x5_s4, _f2, _m2 = build_sotm_phased_array(11.7e9, nx=5, ny=5, mesh_subdiv=4)
    assert 8000 < len(edges_5x5_s4) <= DEFAULT_MAX_SURFACE_RWG_EDGES

    # AppSettings normalization + disk round-trip
    assert AppSettings().normalized().max_surface_rwg_edges == 8500
    assert AppSettings(max_surface_rwg_edges=100).normalized().max_surface_rwg_edges == 6000
    assert AppSettings(max_surface_rwg_edges=999999).normalized().max_surface_rwg_edges == 32000

    cfg_path = tmp_path / "settings.json"
    save_settings(AppSettings(max_surface_rwg_edges=12500), cfg_path)
    assert load_settings(cfg_path).max_surface_rwg_edges == 12500

    # Runtime override flows into get_max_surface_rwg_edges() & af_list_catalog cleanly
    try:
        set_max_surface_rwg_edges(12000)
        assert get_max_surface_rwg_edges() == 12000
        cat_live = dispatch_tool("af_list_catalog", {"kind": "all"})
        assert cat_live["ok"] is True
        assert cat_live["solver_limits"]["max_surface_rwg_edges"] == 12000
        set_max_surface_rwg_edges(100)
        assert get_max_surface_rwg_edges() == MIN_SURFACE_RWG_EDGES
    finally:
        set_max_surface_rwg_edges(None)

    # SettingsDialog linear slider + spinbox sync, caution states, EN & RU
    app = QApplication.instance() or QApplication([])
    assert app is not None
    dlg = SettingsDialog(AppSettings(language="en", max_surface_rwg_edges=8500))
    try:
        assert dlg.sl_max_rwg_edges.minimum() == MIN_SURFACE_RWG_EDGES
        assert dlg.sp_max_rwg_edges.value() == 8500
        assert "Default safe range" in dlg.lbl_rwg_limit_desc.text()

        dlg.sl_max_rwg_edges.setValue(10000)
        assert dlg.sp_max_rwg_edges.value() == 10000
        assert dlg.current_settings().max_surface_rwg_edges == 10000
        assert "Caution" in dlg.lbl_rwg_limit_desc.text()

        if dlg.sl_max_rwg_edges.maximum() >= 16500:
            dlg.sp_max_rwg_edges.setValue(16500)
            assert dlg.sl_max_rwg_edges.value() == 16500
            assert "High memory" in dlg.lbl_rwg_limit_desc.text()

        dlg.retranslate_ui("ru")
        assert "ОЗУ" in dlg.lbl_rwg_limit_desc.text()
    finally:
        dlg.close()


def test_open_local_project_and_zref_updates_preserve_full_setup(tmp_path: Path) -> None:
    """af_open_project, af_update_geometry(zref_ohm), and af_edit_antenna(set_zref/load_file)."""
    from antfieldbench.ai.permissions import classify_tool_permissions
    from antfieldbench.ai.tools import dispatch_tool
    from antfieldbench.ai.web_tools import af_open_project

    ext_dir = tmp_path / "external"
    ws_dir = tmp_path / "thread_ws"
    ext_dir.mkdir()
    ws_dir.mkdir()

    # External 50-ohm project with limits
    src_file = ext_dir / "ka_v1.afb.json"
    assert dispatch_tool(
        "af_build_template",
        {
            "template": "patch_ground",
            "out_path": str(src_file),
            "freq_hz": 2.45e9,
            "options": {"zref_ohm": 50.0},
        },
    )["ok"] is True
    assert dispatch_tool(
        "af_set_limits",
        {
            "project_path": str(src_file),
            "rules": [{"metric": "swr", "op": "<=", "threshold": 2.0}],
        },
    )["ok"] is True

    # Active workbench project currently on 100-ohm dipole
    active_file = ws_dir / "active_project.afb.json"
    assert dispatch_tool(
        "af_build_template",
        {
            "template": "dipole",
            "out_path": str(active_file),
            "freq_hz": 14.15e6,
            "options": {"zref_ohm": 100.0},
        },
    )["ok"] is True
    assert load_project(active_file).setup.zref_ohm == 100.0

    # Permission check flags external_files read on source_path + workspace_write on target_path
    checks = classify_tool_permissions(
        "af_open_project",
        {"source_path": str(src_file), "target_path": str(active_file)},
        artifacts_dir=str(ws_dir),
        active_project_path=str(active_file),
    )
    assert any(c["scope"] == "external_files" and c["action"] == "read" for c in checks)
    assert any(c["scope"] == "workspace_write" and c["action"] == "write" for c in checks)

    # Loading copies full document (surface, freq, zref=50, limits) without keeping stale zref=100
    r_open = af_open_project(str(src_file), str(active_file))
    assert r_open["ok"] is True, r_open
    assert r_open["zref_ohm"] == 50.0
    assert r_open["n_limits"] == 1
    loaded = load_project(active_file)
    assert loaded.setup.zref_ohm == 50.0
    assert len(loaded.setup.limits) == 1
    assert loaded.primary_surface is not None

    # af_update_geometry(zref_ohm=...) and af_edit_antenna(set_zref / load_file) work too
    r_upd = dispatch_tool(
        "af_update_geometry", {"project_path": str(active_file), "zref_ohm": 75.0}
    )
    assert r_upd["ok"] is True and "zref_ohm" in r_upd["changed_sections"]
    assert load_project(active_file).setup.zref_ohm == 75.0

    r_setz = dispatch_tool(
        "af_edit_antenna",
        {"project_path": str(active_file), "action": "set_zref", "params": {"zref_ohm": 50.0}},
    )
    assert r_setz["ok"] is True and r_setz["zref_ohm"] == 50.0

    r_lf = dispatch_tool(
        "af_edit_antenna",
        {
            "project_path": str(active_file),
            "action": "load_file",
            "params": {"source_path": str(src_file)},
        },
    )
    assert r_lf["ok"] is True and r_lf["zref_ohm"] == 50.0


def test_top_preset_combo_resets_to_custom_when_geometry_unrelated(tmp_path: Path) -> None:
    """Top preset selector switches to Custom / Manual when loaded/mutated geometry diverges."""
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ai.tools import dispatch_tool
    from antfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    assert app is not None
    win = build_main_window(auto_compute=False)
    try:
        # 1. Start on Vivaldi TSA 4-El 6.0 GHz preset
        win._load_preset_by_key("vivaldi_tsa_4el_uwb", force_auto=False)
        assert win.top_preset_combo.currentData() == "vivaldi_tsa_4el_uwb"
        assert win._last_applied_preset_key == "vivaldi_tsa_4el_uwb"

        # 2. Copilot loads/mutates active project to a 6x6 Ka SOTM array (unrelated geometry)
        sotm_file = tmp_path / "panel_ka_sotm_6x6_v1.json"
        assert dispatch_tool(
            "af_build_template",
            {
                "template": "sotm_phased_array",
                "out_path": str(sotm_file),
                "freq_hz": 19.95e9,
                "options": {"nx": 6, "ny": 6, "mesh_subdiv": 2},
            },
        )["ok"] is True
        win._on_copilot_document_mutated(str(sotm_file), "copilot af_open_project")
        assert win._last_applied_preset_key is None
        assert win.top_preset_combo.currentIndex() == 0
        assert win.top_preset_combo.currentData() is None
        assert win.top_preset_combo.currentText() == "Custom / Manual"
        # Saved persistent project path adopted cleanly (no spurious "unsaved Untitled" prompt)
        assert win.project_path == str(sotm_file)
        assert win._project_dirty is False
        assert sotm_file.name in win.windowTitle()

        # Scratch mirror active_project.afb.json keeps dirty flag if no saved project open
        win.new_project()
        scratch_mirror = tmp_path / "active_project.afb.json"
        scratch_mirror.write_text(sotm_file.read_text(encoding="utf-8"), encoding="utf-8")
        win._on_copilot_document_mutated(str(scratch_mirror), "copilot af_update_geometry")
        assert win.project_path is None
        assert win._project_dirty is True

        # 3. Copilot loads an exact built-in preset -> combo syncs to that preset
        dip_file = tmp_path / "dip_exact.afb.json"
        assert dispatch_tool(
            "af_load_preset", {"preset_key": "dipole_20m", "out_path": str(dip_file)}
        )["ok"] is True
        win._on_copilot_document_mutated(str(dip_file), "copilot af_load_preset")
        assert win._last_applied_preset_key == "dipole_20m"
        assert win.top_preset_combo.currentData() == "dipole_20m"

        # 4. Replacing wire preset with a 3D surface via apply_candidate -> Custom / Manual
        surf_doc = load_project(sotm_file)
        assert win.apply_candidate(surf_doc.to_dict(), "replace with surface") is True
        assert win._last_applied_preset_key is None
        assert win.top_preset_combo.currentIndex() == 0
        assert win.top_preset_combo.currentText() == "Custom / Manual"

        # 5. RU localization displays "Свой / Вручную"
        win.set_lang("ru")
        assert win.top_preset_combo.currentIndex() == 0
        assert win.top_preset_combo.currentText() == "Свой / Вручную"
    finally:
        win.close()


def test_copilot_slash_commands_context_meter_and_auto_compaction(tmp_path: Path) -> None:
    """Slash commands, live context usage meter, manual /compact, and auto-compaction."""
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ai.client import run_copilot_turn
    from antfieldbench.ai.commands import (
        expand_workflow_command,
        filter_slash_commands,
        parse_slash_command,
    )
    from antfieldbench.ai.config import ModelEndpoint, ThreadStore
    from antfieldbench.ai.context import (
        compact_thread_messages,
        compute_context_usage,
        format_token_count,
    )
    from antfieldbench.ui.copilot_panel import CopilotPanelWidget

    # 1. Headless slash command parsing, filtering, aliases, and workflow expansion
    assert format_token_count(840) == "840"
    assert format_token_count(12400) == "12.4k"
    assert format_token_count(256000) == "256k"
    assert format_token_count(1_500_000) == "1.5M"

    spec_c, raw_c, args_c = parse_slash_command("/compact keep Ku SWR numbers")
    assert spec_c is not None and spec_c.name == "compact" and raw_c == "compact"
    assert args_c == "keep Ku SWR numbers"

    spec_rhcp, raw_rhcp, _ = parse_slash_command("/make-rhcp")
    assert spec_rhcp is not None and spec_rhcp.name == "make-cp"
    exp_cp = expand_workflow_command(
        spec_rhcp, "", active_project_path="demo.afb.json", active_freq_hz=11.7e9, raw_name=raw_rhcp
    )
    assert "RHCP" in exp_cp and "demo.afb.json" in exp_cp

    assert [c.name for c in filter_slash_commands("com")][0] == "compact"
    assert any(c.name == "tune-match" for c in filter_slash_commands("tune"))

    # 2. Headless deterministic & LLM-assisted compaction + auto-compaction in run_copilot_turn
    long_history = []
    for i in range(6):
        long_history.append({"role": "user", "content": f"Iteration {i}: " + ("tune patch " * 60)})
        long_history.append(
            {
                "role": "assistant",
                "content": f"Solved iteration {i}: SWR={1.8 - i * 0.05:.2f}, "
                + ("verified impedance and far-field gain " * 40),
            }
        )

    det_comp = compact_thread_messages(long_history, keep_recent_turns=2)
    assert det_comp.compacted is True
    assert det_comp.after_tokens < det_comp.before_tokens
    assert det_comp.messages[0]["_compacted"] is True
    assert det_comp.summarized_count == 8 and det_comp.kept_count == 4

    # Auto-compaction triggers automatically when approaching small context_limit
    small_ep = ModelEndpoint(
        key="local/small",
        provider_id="local",
        provider_name="Local",
        model_id="small",
        model_name="Small 4K",
        base_url="http://127.0.0.1:8080/v1",
        context_limit=4096,
    )
    seen_calls: list[list[dict[str, Any]]] = []
    events: list[dict[str, Any]] = []

    def _fake_req(ep, msgs, **kw):
        seen_calls.append(list(msgs))
        is_compact_req = any(
            "--- TRANSCRIPT ---" in str(m.get("content") or "") for m in msgs
        )
        if is_compact_req:
            return {
                "choices": [
                    {"message": {"role": "assistant", "content": "Concise summary: Ku SWR 1.5"}}
                ],
                "usage": {"prompt_tokens": 900, "completion_tokens": 40, "total_tokens": 940},
            }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Continued cleanly after compaction.",
                    }
                }
            ],
            "usage": {"prompt_tokens": 1150, "completion_tokens": 25, "total_tokens": 1175},
        }

    turn = run_copilot_turn(
        small_ep,
        long_history,
        "Now sweep 11.5 to 12.4 GHz",
        tool_schemas=[],
        tool_executor=dispatch_tool,
        auto_compact=True,
        compact_threshold=0.70,
        on_event=events.append,
        request_fn=_fake_req,
    )
    assert turn.error is None
    assert turn.compacted_history is not None
    assert turn.compaction_summary is not None and turn.compaction_summary["auto"] is True
    assert turn.prompt_tokens == 1150
    assert any(e.get("type") == "compacted" for e in events)
    assert any(e.get("type") == "usage" and e.get("used_tokens") == 1150 for e in events)
    assert len(seen_calls) == 2  # 1st = LLM summary, 2nd = main turn with compacted history
    assert "Concise summary: Ku SWR 1.5" in str(seen_calls[1][1]["content"])

    # Exact server token usage beats rough estimate when fresh
    u_exact = compute_context_usage(
        [{"role": "user", "content": "hi"}], context_limit=10000, reported_prompt_tokens=2500
    )
    assert u_exact.used_tokens == 2500 and u_exact.is_exact is True and u_exact.percent == 25.0

    # 3. GUI CopilotPanelWidget: palette autocomplete, context meter, and local slash commands
    app = QApplication.instance() or QApplication([])
    assert app is not None
    store = ThreadStore(tmp_path / "threads")
    ws_dir = tmp_path / "ai_ws"
    cfg_json = json.dumps(
        {
            "model": "local/m1",
            "provider": {
                "local": {
                    "name": "Local",
                    "options": {"baseURL": "http://127.0.0.1:8080/v1", "apiKey": "x"},
                    "models": {
                        "m1": {"name": "Model One", "limit": {"context": 32768, "output": 4096}},
                        "m2": {"name": "Model Two", "limit": {"context": 262144, "output": 8192}},
                    },
                }
            },
        }
    )
    panel = CopilotPanelWidget(
        thread_store=store,
        opencode_json=cfg_json,
        workspace_dir=str(ws_dir),
    )
    try:
        panel.show()
        # Typing '/' pops up inline slash palette; '/com' filters to /compact
        panel.input_edit.setPlainText("/")
        assert panel.slash_palette.isVisible() is True
        panel.input_edit.setPlainText("/com")
        sel = panel.slash_palette.selected_command()
        assert sel is not None and sel.name == "compact"

        # Seed conversation and verify live context usage pill
        panel._current_thread.messages = list(long_history)
        panel._sync_context_usage_ui()
        assert panel.btn_context_usage.text().endswith("%")
        pct_32k = panel.current_context_usage().percent

        # /model m2 switches model and lowers percentage on 256K window
        assert panel.send_message("/model m2") is True
        assert panel._active_model == "local/m2"
        assert panel.current_context_usage().percent < pct_32k

        # /fork duplicates conversation into a new thread
        orig_id = panel._current_thread.id
        assert panel.send_message("/fork") is True
        assert panel._current_thread.id != orig_id
        assert len(panel._current_thread.messages) == len(long_history)

        # /export writes valid transcript JSON
        exp_path = tmp_path / "exported_chat.json"
        assert panel.send_message(f"/export {exp_path}") is True
        assert exp_path.is_file()
        exp_data = json.loads(exp_path.read_text(encoding="utf-8"))
        assert len(exp_data["messages"]) == len(long_history)

        # /cd updates session artifacts folder
        new_dir = tmp_path / "custom_session_dir"
        assert panel.send_message(f"/cd {new_dir}") is True
        assert new_dir.is_dir()
        assert Path(panel._current_thread.artifacts_dir) == new_dir

        # /undo removes the last user+assistant exchange
        n_before_undo = len(panel._current_thread.messages)
        assert panel.send_message("/undo") is True
        assert len(panel._current_thread.messages) == n_before_undo - 2

        # Clicking the read-only context indicator must NOT trigger compaction
        n_before_click = len(panel._current_thread.messages)
        panel.btn_context_usage.click()
        assert len(panel._current_thread.messages) == n_before_click
        assert panel._current_thread.compactions == 0

        # Manual synchronous compaction via /compact shrinks messages and stores compacted summary
        # without emitting Qt stylesheet parse warnings on the compacted QFrame card.
        from PySide6.QtCore import qInstallMessageHandler

        qss_warnings: list[str] = []
        prev_handler = qInstallMessageHandler(
            lambda _t, _ctx, msg: qss_warnings.append(msg)
            if "stylesheet" in msg.lower()
            else None
        )
        try:
            assert panel.compact_current_thread(focus="keep SWR", synchronous=True) is True
            app.processEvents()
        finally:
            qInstallMessageHandler(prev_handler)
        assert qss_warnings == []
        assert panel._current_thread.messages[0]["_compacted"] is True
        assert panel._current_thread.compactions == 1

        # Clicking compact again on post-compaction tail condenses down to 1 summary
        panel._current_thread.messages = [
            {"role": "user", "content": "[Compacted]", "_compacted": True, "_summary_body": "old"},
            {"role": "assistant", "content": "working", "tool_calls": []},
            {"role": "tool", "name": "af_solve", "content": "{\"ok\": true}"},
            {"role": "assistant", "content": "final reply"},
        ]
        assert panel.compact_current_thread(synchronous=True) is True
        assert len(panel._current_thread.messages) == 1
        assert panel._current_thread.messages[0]["_compacted"] is True
        # Already 1 single summary -> returns False cleanly without stacking chat cards
        assert panel.compact_current_thread(synchronous=True) is False
        assert "single summary" in panel.status_lbl.text()
        assert "System & tools:" in panel.btn_context_usage.toolTip()

        # /clear empties thread; /new starts fresh thread
        assert panel.send_message("/clear") is True
        assert panel._current_thread.messages == []
        cleared_id = panel._current_thread.id
        assert panel.send_message("/new") is True
        assert panel._current_thread.id != cleared_id
    finally:
        panel.close()


def test_wire_table_selection_and_batch_bar_reset_on_project_load(tmp_path: Path) -> None:
    """Column selections & batch bar (× 1.4 Proportional) clear when loading another project."""
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ai.tools import dispatch_tool
    from antfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    assert app is not None
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("yagi_5el_20m", force_auto=False)
        # Select entire columns x1..y2 and configure batch bar to × 1.4 Proportional
        for col in range(1, 6):
            win.wire_table.selectColumn(col)
        idx_mul = win.tbl_op_combo.findData("mul")
        win.tbl_op_combo.setCurrentIndex(idx_mul)
        win.tbl_val_edit.setText("1.4")
        win.tbl_prop_chk.setChecked(True)
        win._update_wire_selection_bar()
        assert len(win.wire_table.selectedIndexes()) > 0
        assert win.tbl_apply_btn.isEnabled() is True

        # 1. Open another saved wire project -> selection & batch bar must be completely reset
        qfh_file = tmp_path / "qfh_loaded.afb.json"
        assert dispatch_tool(
            "af_build_template",
            {"template": "qfh", "out_path": str(qfh_file), "freq_hz": 137.5e6},
        )["ok"] is True
        assert win.open_project(str(qfh_file)) is True
        assert win.wire_table.selectedIndexes() == []
        assert win.tbl_apply_btn.isEnabled() is False
        assert win.tbl_op_combo.currentData() == "pct"
        assert win.tbl_val_edit.text() == "100"
        assert win.tbl_prop_chk.isChecked() is False

        # 2. Re-select columns and mutate via Copilot -> also clears cleanly
        win.wire_table.selectColumn(1)
        win.tbl_val_edit.setText("1.4")
        win.tbl_prop_chk.setChecked(True)
        win._update_wire_selection_bar()
        assert win.tbl_apply_btn.isEnabled() is True

        win._on_copilot_document_mutated(str(qfh_file), "copilot load")
        assert win.wire_table.selectedIndexes() == []
        assert win.tbl_apply_btn.isEnabled() is False
        assert win.tbl_val_edit.text() == "100"
        assert win.tbl_prop_chk.isChecked() is False
    finally:
        win.close()






