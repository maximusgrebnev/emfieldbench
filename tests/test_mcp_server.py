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

from emfieldbench.ai.client import run_copilot_turn  # noqa: E402
from emfieldbench.ai.config import (  # noqa: E402
    DEFAULT_OPENCODE_CONFIG_JSON,
    ThreadStore,
    build_claude_cursor_mcp_snippet,
    build_opencode_mcp_snippet,
    expand_env_tokens,
    parse_opencode_config,
)
from emfieldbench.ai.tools import (  # noqa: E402
    ALL_TOOL_FUNCTIONS,
    EXTENDED_TOOL_NAMES,
    MUTATING_TOOL_NAMES,
    OPENAI_TOOL_SCHEMAS,
    REQUIRED_TOOL_NAMES,
    dispatch_tool,
    em_build_template,
    em_check_limits,
    em_edit_antenna,
    em_inspect_project,
    em_list_catalog,
    em_load_preset,
    em_match,
    em_optimize,
    em_rev_branch,
    em_rev_commit,
    em_s_params,
    em_set_limits,
    em_solve,
    em_sweep,
    em_tdr,
    em_tolerance,
    em_update_geometry,
)
from emfieldbench.io.project import load_project  # noqa: E402
from emfieldbench.mcp_server import create_mcp_server  # noqa: E402
from emfieldbench.model.hashing import document_model_hash  # noqa: E402
from emfieldbench.settings import AppSettings, load_settings, save_settings  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FORBIDDEN_HEADLESS_IMPORTS = {"PySide6", "pyvista", "vtk", "matplotlib"}


# ---------------------------------------------------------------------------
# 1. Headless purity & tool schema integrity
# ---------------------------------------------------------------------------


def test_ai_and_mcp_modules_are_headless():
    targets = [
        _REPO_ROOT / "src" / "emfieldbench" / "mcp_server.py",
        *sorted((_REPO_ROOT / "src" / "emfieldbench" / "ai").glob("*.py")),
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
    assert len(EXTENDED_TOOL_NAMES) == 15
    assert len(ALL_TOOL_FUNCTIONS) == 26
    assert set(REQUIRED_TOOL_NAMES) | set(EXTENDED_TOOL_NAMES) == set(ALL_TOOL_FUNCTIONS)
    assert set(MUTATING_TOOL_NAMES) <= set(ALL_TOOL_FUNCTIONS)
    schema_names = [s["function"]["name"] for s in OPENAI_TOOL_SCHEMAS]
    assert len(schema_names) == 26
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
        call_res = await srv_full.call_tool("em_list_catalog", {"kind": "templates"})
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
    p = tmp_path / "dipole_opt.emfb.json"

    r_build = em_build_template("dipole", str(p), 14.15e6)
    assert r_build["ok"] is True
    assert p.exists()
    assert r_build["model_hash"] == document_model_hash(load_project(p))

    r_insp = em_inspect_project(str(p))
    assert r_insp["ok"] is True
    assert r_insp["model_hash"] == r_build["model_hash"]
    assert r_insp["check"]["errors"] == []
    assert len(r_insp["document"]["antennas"][0]["wires"]) == 1

    # Update geometry slightly (half-length tweak within thin-wire guard)
    w0 = dict(r_insp["document"]["antennas"][0]["wires"][0])
    w0["p1"] = {"x": 0.0, "y": -5.05, "z": 0.0}
    w0["p2"] = {"x": 0.0, "y": 5.05, "z": 0.0}
    r_upd = em_update_geometry(str(p), wires=[w0])
    assert r_upd["ok"] is True
    assert r_upd["model_hash"] == document_model_hash(load_project(p))
    assert r_upd["model_hash"] != r_build["model_hash"]

    # CAD editor action: scale to 14.2 MHz
    r_edit = em_edit_antenna(str(p), "scale", {"target_freq_hz": 14.2e6})
    assert r_edit["ok"] is True
    assert r_edit["model_hash"] == document_model_hash(load_project(p))

    # Solve with default backend -> must be galerkin_pws with finite outputs
    r_solve = em_solve(str(p), include_farfield=True)
    assert r_solve["ok"] is True
    assert r_solve["provenance"]["backend"] == "galerkin_pws"
    assert math.isfinite(r_solve["zin_ohm"]["re"])
    assert math.isfinite(r_solve["zin_ohm"]["im"])
    assert math.isfinite(r_solve["swr"]) and r_solve["swr"] >= 1.0
    assert math.isfinite(r_solve["max_gain_dbi"])
    # Strict JSON-safety check (no NaN/Inf)
    json.dumps(r_solve, allow_nan=False)

    # Frequency sweep
    r_sw = em_sweep(str(p), 13.8e6, 14.6e6, n_points=5)
    assert r_sw["ok"] is True
    assert len(r_sw["points"]) == 5
    assert "bw_2to1_hz" in r_sw
    assert math.isfinite(r_sw["min_swr"])

    # Feedpoint match (apply to separate path)
    p_matched = tmp_path / "dipole_matched.emfb.json"
    r_match = em_match(str(p), mode="series", apply_out_path=str(p_matched))
    assert r_match["ok"] is True
    assert p_matched.exists()
    assert r_match["model_hash"] == document_model_hash(load_project(p_matched))

    # Bounded optimization (single-param Nelder-Mead on wire 1 endpoint p2 y-coord)
    p_opt = tmp_path / "dipole_after_opt.emfb.json"
    r_opt = em_optimize(
        str(p),
        params=[{"wire_id": 1, "endpoint": "p2", "axis": "y", "lo": 4.8, "hi": 5.3}],
        out_path=str(p_opt),
        max_evals=40,
    )
    assert r_opt["ok"] is True
    assert p_opt.exists()
    assert r_opt["model_hash"] == document_model_hash(load_project(p_opt))

    # Set & check limits
    r_lim_set = em_set_limits(
        str(p),
        rules=[{"metric": "swr", "op": "<=", "threshold": 10.0}],
    )
    assert r_lim_set["ok"] is True
    r_lim = em_check_limits(str(p))
    assert r_lim["ok"] is True
    assert r_lim["passed"] is True

    # Revisions: commit initial, create branch, commit again
    r_c0 = em_rev_commit(str(p), "baseline dipole")
    assert r_c0["ok"] is True
    r_br = em_rev_branch(str(p), "opt-try")
    assert r_br["ok"] is True
    assert r_br["branch"] == "opt-try"
    r_c1 = em_rev_commit(str(p), "tuned dipole")
    assert r_c1["ok"] is True
    assert r_c1["branch"] == "opt-try"


# ---------------------------------------------------------------------------
# 4. Extended tools smoke
# ---------------------------------------------------------------------------


def test_extended_tools_catalog_preset_tdr_sparams_tolerance(tmp_path: Path):
    cat = em_list_catalog("all")
    assert cat["ok"] is True
    assert "dipole" in cat["wire_templates"]
    assert len(cat["presets"]) >= 20

    p = tmp_path / "preset_dipole.emfb.json"
    r_pre = em_load_preset("dipole_20m", str(p))
    assert r_pre["ok"] is True
    assert p.exists()

    # 1-port dipole refuses multi-port S-parameter analysis honestly
    r_sp_1p = em_s_params(str(p))
    assert r_sp_1p["ok"] is False
    assert r_sp_1p["error_type"] == "ModelGuardError"

    # 2-port phased array succeeds with S-matrix & MIMO ECC/TARC
    p_arr = tmp_path / "array_2p.emfb.json"
    r_arr = em_load_preset("phased_verticals_2el_40m", str(p_arr))
    assert r_arr["ok"] is True
    r_sp = em_s_params(str(p_arr))
    assert r_sp["ok"] is True
    assert r_sp["n_ports"] >= 2
    assert "s_db" in r_sp
    assert "ecc" in r_sp

    r_tdr = em_tdr(str(p), 10e6, 20e6, n_points=8)
    assert r_tdr["ok"] is True
    assert r_tdr["resolution_m"] > 0.0

    r_tol = em_tolerance(str(p), specs=["wire_length:1:0.02"], trials=2, seed=7)
    assert r_tol["ok"] is True
    assert r_tol["n_trials"] == 2


# ---------------------------------------------------------------------------
# 5. Honest guard refusals leave disk byte-identical & server recovers
# ---------------------------------------------------------------------------


def test_honest_refusal_on_guard_violation_leaves_disk_identical(tmp_path: Path):
    p = tmp_path / "guarded.emfb.json"
    assert em_build_template("dipole", str(p), 14.15e6)["ok"] is True
    raw_before = p.read_bytes()

    # Violate thin-wire delta/a guard with huge wire radius
    doc = load_project(p).to_dict()
    w0 = dict(doc["antennas"][0]["wires"][0])
    w0["radius_mm"] = 500.0
    r_bad = em_update_geometry(str(p), wires=[w0])
    assert r_bad["ok"] is False
    assert r_bad["error_type"] == "ModelGuardError"
    assert p.read_bytes() == raw_before

    # Unknown template & unknown preset
    r_unk_tpl = em_build_template("nonexistent_ant", str(tmp_path / "x.emfb.json"), 14e6)
    assert r_unk_tpl["ok"] is False
    assert "valid_templates" in r_unk_tpl

    r_unk_pre = em_load_preset("nonexistent_preset_xyz", str(tmp_path / "y.emfb.json"))
    assert r_unk_pre["ok"] is False

    # Next valid tool call still succeeds cleanly
    r_ok = em_solve(str(p), include_farfield=False)
    assert r_ok["ok"] is True


# ---------------------------------------------------------------------------
# 6. CLI `emfieldbench mcp` graceful degradation when `mcp` is missing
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
        "from emfieldbench.cli import main\n"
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
    assert "emfieldbench" in oc_snip["mcp"]
    assert oc_snip["mcp"]["emfieldbench"]["command"] == ["emfieldbench", "mcp"]

    oc_resolved = json.loads(build_opencode_mcp_snippet(resolve_command=True))
    cmd_argv = oc_resolved["mcp"]["emfieldbench"]["command"]
    assert cmd_argv[-1] == "mcp"
    assert Path(cmd_argv[0]).is_file() or cmd_argv[0] == "emfieldbench"

    cl_snip = json.loads(build_claude_cursor_mcp_snippet())
    assert "emfieldbench" in cl_snip["mcpServers"]
    cl_resolved = json.loads(build_claude_cursor_mcp_snippet(resolve_command=True))
    assert cl_resolved["mcpServers"]["emfieldbench"]["args"][-1] == "mcp"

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
    out_path = str(tmp_path / "ai_ant.emfb.json")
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
                                        "name": "em_build_template",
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
                                        "name": "em_solve",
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

    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.settings_dialog import SettingsDialog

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
    assert AppSettings().normalized().ai_max_steps == 32
    assert AppSettings(ai_max_steps=99).normalized().ai_max_steps == 99
    assert AppSettings(ai_max_steps=150).normalized().ai_max_steps == 99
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
        assert dlg.sp_ai_max_steps.maximum() == 99
        assert dlg.sp_ai_max_steps.keyboardTracking() is False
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
        assert dlg.ed_opencode_json.toPlainText().strip() == ""
        assert dlg.lbl_ai_json_status.text() == "No models added"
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
            ai_opencode_config=DEFAULT_OPENCODE_CONFIG_JSON,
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
                                            "name": "em_build_template",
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

        from emfieldbench.ui.copilot_popovers import (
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
        assert not hasattr(win.copilot_panel, "btn_workspace_folder")
        assert "Папка артефактов" in win.copilot_panel.btn_thread_picker.toolTip()
        win.set_lang("en")
        app.processEvents()
        assert win.lbl_right_sidebar_title.text() == "AI COPILOT"
        assert win.lbl_left_sidebar_title.text().startswith("CONTEXT HELP")
        assert "Thread artifacts folder" in win.copilot_panel.btn_thread_picker.toolTip()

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
    from emfieldbench.ai.client import build_system_prompt, run_copilot_turn
    from emfieldbench.ai.config import (
        DEFAULT_OPENCODE_CONFIG_JSON,
        ThreadStore,
        parse_opencode_config,
        resolve_ai_workspace_root,
        thread_artifacts_dir,
    )
    from emfieldbench.ai.tools import OPENAI_TOOL_SCHEMAS, dispatch_tool
    from emfieldbench.settings import (
        AppSettings,
        default_ai_workspace_dir,
        load_settings,
        save_settings,
    )
    from emfieldbench.ui.theme import THEMES, build_qss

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
                                        "name": "em_build_template",
                                        "arguments": json.dumps(
                                            {
                                                "template": "dipole",
                                                "out_path": "candidate_2m.emfb.json",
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
                                        "name": "em_inspect_project",
                                        "arguments": json.dumps(
                                            {"project_path": "candidate_2m.emfb.json"}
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
    expected_file = d1 / "candidate_2m.emfb.json"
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
    from emfieldbench.ai.tools import dispatch_tool

    # 1. em_build_template for a 3D surface (plain, flat options, nested params, & 'surface')
    p_plain = tmp_path / "sotm_30g.emfb.json"
    r1 = dispatch_tool(
        "em_build_template",
        {"template": "sotm_phased_array", "out_path": str(p_plain), "freq_hz": 30e9},
    )
    assert r1["ok"] is True, r1
    assert p_plain.is_file()

    p_flat = tmp_path / "sotm_flat.emfb.json"
    r2 = dispatch_tool(
        "em_build_template",
        {
            "template": "sotm_phased_array",
            "out_path": str(p_flat),
            "freq_hz": 20e9,
            "options": {"nx": 2, "ny": 2},
        },
    )
    assert r2["ok"] is True, r2

    p_surf = tmp_path / "hex_aesa.emfb.json"
    r3 = dispatch_tool(
        "em_build_template",
        {
            "template": "surface",
            "out_path": str(p_surf),
            "freq_hz": 11.7e9,
            "options": {"kind": "hex_patch_aesa", "params": {"n_rings": 1}},
        },
    )
    assert r3["ok"] is True, r3

    # 2. em_update_geometry with partial surface payload (uses singular ant['surface'])
    r_upd = dispatch_tool(
        "em_update_geometry",
        {
            "project_path": str(p_flat),
            "freq_hz": 22e9,
            "surface": {"params": {"steer_theta_deg": 15.0}},
        },
    )
    assert r_upd["ok"] is True, r_upd

    # 3. em_edit_antenna: scale (target_freq_hz), translate, rotate, update_surface_params & alias
    r_scale = dispatch_tool(
        "em_edit_antenna",
        {
            "project_path": str(p_flat),
            "action": "scale",
            "params": {"target_freq_hz": 30e9},
        },
    )
    assert r_scale["ok"] is True, r_scale
    assert r_scale["freq_hz"] == pytest.approx(30e9)

    r_tr = dispatch_tool(
        "em_edit_antenna",
        {
            "project_path": str(p_flat),
            "action": "translate",
            "params": {"dx": 0.01, "dy": -0.02, "dz": 0.03},
        },
    )
    assert r_tr["ok"] is True, r_tr

    r_rot = dispatch_tool(
        "em_edit_antenna",
        {
            "project_path": str(p_flat),
            "action": "rotate",
            "params": {"axis": "z", "angle_deg": 30.0},
        },
    )
    assert r_rot["ok"] is True, r_rot

    r_up1 = dispatch_tool(
        "em_edit_antenna",
        {
            "project_path": str(p_flat),
            "action": "update_surface_params",
            "params": {"steer_theta_deg": 20.0},
        },
    )
    assert r_up1["ok"] is True, r_up1

    r_up2 = dispatch_tool(
        "em_edit_antenna",
        {
            "project_path": str(p_flat),
            "action": "update_surface",
            "params": {"surface": {"params": {"steer_phi_deg": 45.0}}},
        },
    )
    assert r_up2["ok"] is True, r_up2


def test_ai_ask_user_selection_card_stop_btn_and_resizable_input(tmp_path: Path) -> None:
    """Interactive em_ask_user cards, inline fallback parser, muted Stop icon, and input resize."""
    from emfieldbench.ai.client import (
        parse_inline_question_options,
        run_copilot_turn,
    )
    from emfieldbench.ai.config import (
        DEFAULT_OPENCODE_CONFIG_JSON,
        ThreadStore,
        parse_opencode_config,
    )
    from emfieldbench.ai.tools import OPENAI_TOOL_SCHEMAS, dispatch_tool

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

    # 2. run_copilot_turn with interactive_ask=True pauses cleanly on em_ask_user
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
                                    "name": "em_ask_user",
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
    assert "em_ask_user" in seen_tool_names
    assert turn.error is None
    assert turn.pending_questions is not None
    assert turn.pending_questions["title"] == "Bureau 1440 Antenna Specs"
    assert len(turn.pending_questions["questions"]) == 2
    assert turn.new_messages[-1]["role"] == "tool"
    assert turn.new_messages[-1]["name"] == "em_ask_user"

    # 3. GUI CopilotPanelWidget: interactive card, muted Stop icon, & drag-resizable input
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSize
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.copilot_panel import CopilotPanelWidget
    from emfieldbench.ui.copilot_popovers import make_stop_icon
    from emfieldbench.ui.theme import DARK_PALETTE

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
        opencode_json=DEFAULT_OPENCODE_CONFIG_JSON,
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

        # Send prompt -> receives em_ask_user -> renders interactive card -> submit selection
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
    from emfieldbench.ai.client import run_copilot_turn
    from emfieldbench.ai.config import (
        DEFAULT_OPENCODE_CONFIG_JSON,
        ModelEndpoint,
        ThreadStore,
        parse_opencode_config,
    )
    from emfieldbench.ai.permissions import (
        classify_endpoint_scope,
        classify_tool_permissions,
        default_ai_permissions,
    )
    from emfieldbench.ai.tools import OPENAI_TOOL_SCHEMAS, dispatch_tool
    from emfieldbench.settings import AppSettings, load_settings, save_settings

    # 1. 30 GHz wire phased_array auto-scales thin-wire radius_mm and exposes accepted_options
    p_pa = tmp_path / "pa_30ghz.emfb.json"
    r_pa = dispatch_tool(
        "em_build_template",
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
        "em_build_template",
        {
            "template": "phased_array",
            "out_path": str(tmp_path / "bad.emfb.json"),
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
    ext_file = tmp_path / "outside_project.emfb.json"
    chk_in = classify_tool_permissions(
        "em_build_template",
        {"out_path": str(ws_dir / "inside.emfb.json")},
        artifacts_dir=str(ws_dir),
    )
    assert chk_in and chk_in[0]["scope"] == "workspace_write"

    chk_ext = classify_tool_permissions(
        "em_build_template",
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
                                        "name": "em_build_template",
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

    from emfieldbench.ui.copilot_panel import CopilotPanelWidget
    from emfieldbench.ui.settings_dialog import SettingsDialog
    from emfieldbench.ui.theme import DARK_PALETTE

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
    """em_web_search / em_web_fetch / em_list_folder / em_read_text_file are permission-gated."""
    from emfieldbench.ai.client import build_system_prompt, run_copilot_turn
    from emfieldbench.ai.config import DEFAULT_OPENCODE_CONFIG_JSON, parse_opencode_config
    from emfieldbench.ai.permissions import classify_tool_permissions, default_ai_permissions
    from emfieldbench.ai.tools import OPENAI_TOOL_SCHEMAS, dispatch_tool
    from emfieldbench.ai.web_tools import em_list_folder, em_read_text_file

    # 1. System prompt documents permission-gated web & file tools when enabled
    prompt = build_system_prompt(interactive_tools=True)
    assert "em_web_search" in prompt and "em_web_fetch" in prompt
    assert "em_list_folder" in prompt and "em_read_text_file" in prompt

    # 2. Classification: em_web_search -> internet; em_web_fetch -> internet/local_network
    c_search = classify_tool_permissions("em_web_search", {"query": "Bureau 1440 Ka band"})
    assert len(c_search) == 1 and c_search[0]["scope"] == "internet"
    c_pub = classify_tool_permissions("em_web_fetch", {"url": "https://example.com/spec"})
    assert len(c_pub) == 1 and c_pub[0]["scope"] == "internet"
    c_lan = classify_tool_permissions("em_web_fetch", {"url": "http://192.168.1.50/spec"})
    assert len(c_lan) == 1 and c_lan[0]["scope"] == "local_network"

    # 3. Local folder/file tools work and respect external_files permission gate
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ext_dir = tmp_path / "ext_specs"
    ext_dir.mkdir()
    spec_file = ext_dir / "bureau1440.txt"
    spec_file.write_text("Downlink: 20 GHz Ka-band\nUplink: 30 GHz\n", encoding="utf-8")

    listed = em_list_folder(str(ext_dir))
    assert listed["ok"] is True and listed["entries"][0]["name"] == "bureau1440.txt"
    read_res = em_read_text_file(str(spec_file))
    assert read_res["ok"] is True and "20 GHz" in read_res["content"]

    # 4. End-to-end turn: local model calls em_web_search -> triggers internet permission gate!
    local_ep = parse_opencode_config(DEFAULT_OPENCODE_CONFIG_JSON).resolve_model()
    assert local_ep is not None
    perm_requests: list[dict[str, Any]] = []
    step = {"n": 0}

    def fake_search_turn(_ep, _msgs, *, tools=None, **_kw) -> dict[str, Any]:
        step["n"] += 1
        names = {t["function"]["name"] for t in (tools or []) if isinstance(t, dict)}
        assert {"em_web_search", "em_web_fetch", "em_list_folder", "em_read_text_file"} <= names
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
                                        "name": "em_web_search",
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
                                        "name": "em_read_text_file",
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
    """3D surface em_solve/em_check_limits return far-field metrics; aliases & feed offset work."""
    from emfieldbench.ai.tools import OPENAI_TOOL_SCHEMAS, dispatch_tool
    from emfieldbench.formulation.rwg import DEFAULT_MAX_SURFACE_RWG_EDGES
    from emfieldbench.formulation.rwg_satcom import build_sotm_phased_array

    # 1. patch_ground: feed_offset_frac 0.36 vs 0.38 yield distinct physical feed stations & Zin
    p36 = tmp_path / "pg_036.emfb.json"
    p38 = tmp_path / "pg_038.emfb.json"
    r36 = dispatch_tool(
        "em_build_template",
        {
            "template": "patch_ground",
            "out_path": str(p36),
            "freq_hz": 2.45e9,
            "options": {"feed_offset_frac": 0.36},
        },
    )
    r38 = dispatch_tool(
        "em_build_template",
        {
            "template": "patch_ground",
            "out_path": str(p38),
            "freq_hz": 2.45e9,
            "options": {"feed_offset_frac": 0.38},
        },
    )
    assert r36["ok"] is True and r38["ok"] is True

    s36 = dispatch_tool("em_solve", {"project_path": str(p36), "include_farfield": True})
    s38 = dispatch_tool("em_solve", {"project_path": str(p38), "include_farfield": True})
    assert s36["ok"] is True, s36
    assert s38["ok"] is True, s38
    assert s36["max_gain_dbi"] is not None and s36["max_gain_dbi"] > 6.5
    assert s36["max_gain_dir_deg"] is not None
    assert s36["fb_db"] is not None and s36["fb_db"] > 8.0
    assert s36["power_balance_rel"] is not None
    assert abs(s36["zin_ohm"]["re"] - s38["zin_ohm"]["re"]) > 0.1

    # 2. em_set_limits accepts shorthand aliases (type/max/min/freq_hz) & em_check_limits works
    lim_schema = next(
        s["function"]["parameters"]["properties"]["rules"]
        for s in OPENAI_TOOL_SCHEMAS
        if s["function"]["name"] == "em_set_limits"
    )
    assert "metric" in lim_schema["items"]["properties"]

    r_lim = dispatch_tool(
        "em_set_limits",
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

    chk = dispatch_tool("em_check_limits", {"project_path": str(p36)})
    assert chk["ok"] is True, chk
    assert chk["solve"]["max_gain_dbi"] is not None
    assert chk["n_rules"] == 2

    # 3. sotm_phased_array 8x8 fits under dense cap (6000); invalid surface params report bounds
    _v, _t, edges_8x8, _f, _m = build_sotm_phased_array(20e9, nx=8, ny=8, mesh_subdiv=2)
    assert len(edges_8x8) <= DEFAULT_MAX_SURFACE_RWG_EDGES

    bad_surf = dispatch_tool(
        "em_build_template",
        {
            "template": "sotm_phased_array",
            "out_path": str(tmp_path / "bad_sotm.emfb.json"),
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

    from emfieldbench.ai.guides import (
        ANTENNA_METHODOLOGY_INSTRUCTIONS,
        MCP_GUIDE_RESOURCES,
        MCP_WORKFLOW_PROMPTS,
    )
    from emfieldbench.ai.tools import dispatch_tool
    from emfieldbench.formulation.rwg_meshes import SURFACE_TEMPLATES

    srv = create_mcp_server(include_extended=True)
    instructions = getattr(srv, "instructions", "") or ""
    assert "Coarse -> Fine" in instructions
    assert "dX/df" in instructions
    assert "max_gain_dir_deg" in instructions
    assert "Global -> Local" in instructions
    assert "emfieldbench://guides/optimization" in instructions
    assert "emfieldbench://guides/templates" in instructions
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
            {
                "project_path": "demo.emfb.json",
                "target_freq_hz": "11700000000",
                "target_swr": "1.3",
            },
        )
        p_cp = await srv.get_prompt(
            "make_cp",
            {"project_path": "demo.emfb.json", "sense": "RHCP", "target_ar_db": "3.0"},
        )
        return resources, prompts, contents, p_match, p_cp

    resources, prompts, contents, p_match, p_cp = anyio.run(_inspect_guides)

    expected_uris = {row[0] for row in MCP_GUIDE_RESOURCES}
    assert expected_uris <= {str(r.uri) for r in resources}

    expected_prompts = {fn.__name__ for fn in MCP_WORKFLOW_PROMPTS}
    assert expected_prompts <= {p.name for p in prompts}

    # Verify dynamic templates guide covers all 20 3D surface templates and guard bounds
    tpl_md = contents["emfieldbench://guides/templates"]
    for tpl in SURFACE_TEMPLATES:
        assert f"`{tpl}`" in tpl_md
    assert "feed_offset_frac" in tpl_md
    assert "Coarse -> Fine" in contents["emfieldbench://guides/methodology"]
    assert "Physics & Optimization Reasoning Checklist" in contents["emfieldbench://guides/methodology"]
    assert "Global -> Local" in contents["emfieldbench://guides/optimization"]
    assert "Secant interpolation" in contents["emfieldbench://guides/optimization"]
    assert "tune_match" in contents["emfieldbench://guides/workflows"]
    assert "11700.000 MHz" in str(p_match)
    assert "RHCP" in str(p_cp)

    # Verify em_solve returns polarization + mesh counts on CP surface & wire dipole
    p_cp_file = tmp_path / "cp_patch.emfb.json"
    b_cp = dispatch_tool(
        "em_build_template",
        {
            "template": "patch_truncated_cp",
            "out_path": str(p_cp_file),
            "freq_hz": 2.45e9,
            "options": {"pol_sense": 1, "n_patch": 4},
        },
    )
    assert b_cp["ok"] is True, b_cp

    s_cp = dispatch_tool("em_solve", {"project_path": str(p_cp_file), "include_farfield": True})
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

    # Verify wire em_solve mesh counts + em_sweep bw_1p5_hz alongside bw_2to1_hz
    p_dip = tmp_path / "dip_bw.emfb.json"
    assert dispatch_tool(
        "em_build_template",
        {"template": "dipole", "out_path": str(p_dip), "freq_hz": 14.15e6},
    )["ok"] is True
    s_dip = dispatch_tool("em_solve", {"project_path": str(p_dip), "include_farfield": True})
    assert s_dip["ok"] is True
    assert s_dip["mesh"]["is_surface"] is False
    assert s_dip["mesh"]["n_wires"] == 1
    assert s_dip["mesh"]["n_segments"] > 0
    assert "Linear" in s_dip["polarization"]["sense"]

    sw = dispatch_tool(
        "em_sweep",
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

    # Verify em_list_catalog tool fallback exposes guides & structured guard specs
    cat_all = dispatch_tool("em_list_catalog", {"kind": "all"})
    assert cat_all["ok"] is True
    assert "guides_available" in cat_all and "methodology" in cat_all["guides_available"]
    assert "Coarse -> Fine" in cat_all["methodology_summary"]

    cat_tpl = dispatch_tool("em_list_catalog", {"kind": "templates", "query": "sotm"})
    assert cat_tpl["ok"] is True
    assert "sotm_phased_array" in cat_tpl["surface_param_specs"]
    nx_spec = next(
        row for row in cat_tpl["surface_param_specs"]["sotm_phased_array"] if row["name"] == "nx"
    )
    assert nx_spec["min"] == 2 and nx_spec["max"] == 8

    cat_guides = dispatch_tool("em_list_catalog", {"kind": "guides"})
    assert cat_guides["ok"] is True
    assert set(cat_guides["guides"]) == {
        "methodology",
        "optimization",
        "templates",
        "workflows",
        "dielectrics_and_trust",
    }
    assert "Coarse -> Fine" in cat_guides["guides"]["methodology"]
    assert "Secant interpolation" in cat_guides["guides"]["optimization"]

    cat_opt = dispatch_tool("em_list_catalog", {"kind": "optimization"})
    assert cat_opt["ok"] is True
    assert "Global -> Local" in cat_opt["optimization_guide_md"]

    cat_meth = dispatch_tool("em_list_catalog", {"kind": "methodology"})
    cat_wf = dispatch_tool("em_list_catalog", {"kind": "workflows"})
    cat_specs = dispatch_tool(
        "em_list_catalog", {"kind": "template_specs", "query": "patch_ground"}
    )
    assert cat_meth["ok"] is True and "Coarse -> Fine" in cat_meth["methodology_guide_md"]
    assert cat_wf["ok"] is True and "tune_match" in cat_wf["workflows_guide_md"]
    assert cat_specs["ok"] is True and "patch_ground" in cat_specs["surface_param_specs"]


def test_configurable_rwg_edge_limit_settings_ram_bounds_and_ui(tmp_path: Path) -> None:
    """Dense RWG cap defaults to 8500 (covers 5x5 subdiv 4 & 6x6 subdiv 3), scales by RAM."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.formulation.rwg import (
        DEFAULT_MAX_SURFACE_RWG_EDGES,
        HARD_MAX_SURFACE_RWG_EDGES,
        MIN_SURFACE_RWG_EDGES,
        estimate_rwg_dense_ram_gb,
        get_max_surface_rwg_edges,
        recommended_max_surface_rwg_edges,
        set_max_surface_rwg_edges,
    )
    from emfieldbench.formulation.rwg_satcom import build_sotm_phased_array
    from emfieldbench.ui.settings_dialog import SettingsDialog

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

    # Runtime override flows into get_max_surface_rwg_edges() & em_list_catalog cleanly
    try:
        set_max_surface_rwg_edges(12000)
        assert get_max_surface_rwg_edges() == 12000
        cat_live = dispatch_tool("em_list_catalog", {"kind": "all"})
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
        assert "Applies only to dense" in dlg.lbl_rwg_limit_desc.text()
        assert "hmat" in dlg.lbl_rwg_limit_desc.text()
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
        assert "Применяется только к плотным" in dlg.lbl_rwg_limit_desc.text()
        assert "ОЗУ" in dlg.lbl_rwg_limit_desc.text()
    finally:
        dlg.close()


def test_open_local_project_and_zref_updates_preserve_full_setup(tmp_path: Path) -> None:
    """em_open_project, em_update_geometry(zref_ohm), and em_edit_antenna(set_zref/load_file)."""
    from emfieldbench.ai.permissions import classify_tool_permissions
    from emfieldbench.ai.tools import dispatch_tool
    from emfieldbench.ai.web_tools import em_open_project

    ext_dir = tmp_path / "external"
    ws_dir = tmp_path / "thread_ws"
    ext_dir.mkdir()
    ws_dir.mkdir()

    # External 50-ohm project with limits
    src_file = ext_dir / "ka_v1.emfb.json"
    assert dispatch_tool(
        "em_build_template",
        {
            "template": "patch_ground",
            "out_path": str(src_file),
            "freq_hz": 2.45e9,
            "options": {"zref_ohm": 50.0},
        },
    )["ok"] is True
    assert dispatch_tool(
        "em_set_limits",
        {
            "project_path": str(src_file),
            "rules": [{"metric": "swr", "op": "<=", "threshold": 2.0}],
        },
    )["ok"] is True

    # Active workbench project currently on 100-ohm dipole
    active_file = ws_dir / "active_project.emfb.json"
    assert dispatch_tool(
        "em_build_template",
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
        "em_open_project",
        {"source_path": str(src_file), "target_path": str(active_file)},
        artifacts_dir=str(ws_dir),
        active_project_path=str(active_file),
    )
    assert any(c["scope"] == "external_files" and c["action"] == "read" for c in checks)
    assert any(c["scope"] == "workspace_write" and c["action"] == "write" for c in checks)

    # Loading copies full document (surface, freq, zref=50, limits) without keeping stale zref=100
    r_open = em_open_project(str(src_file), str(active_file))
    assert r_open["ok"] is True, r_open
    assert r_open["zref_ohm"] == 50.0
    assert r_open["n_limits"] == 1
    loaded = load_project(active_file)
    assert loaded.setup.zref_ohm == 50.0
    assert len(loaded.setup.limits) == 1
    assert loaded.primary_surface is not None

    # em_update_geometry(zref_ohm=...) and em_edit_antenna(set_zref / load_file) work too
    r_upd = dispatch_tool(
        "em_update_geometry", {"project_path": str(active_file), "zref_ohm": 75.0}
    )
    assert r_upd["ok"] is True and "zref_ohm" in r_upd["changed_sections"]
    assert load_project(active_file).setup.zref_ohm == 75.0

    r_setz = dispatch_tool(
        "em_edit_antenna",
        {"project_path": str(active_file), "action": "set_zref", "params": {"zref_ohm": 50.0}},
    )
    assert r_setz["ok"] is True and r_setz["zref_ohm"] == 50.0

    r_lf = dispatch_tool(
        "em_edit_antenna",
        {
            "project_path": str(active_file),
            "action": "load_file",
            "params": {"source_path": str(src_file)},
        },
    )
    assert r_lf["ok"] is True and r_lf["zref_ohm"] == 50.0


def test_top_preset_combo_resets_to_custom_when_geometry_unrelated(tmp_path: Path) -> None:
    """Top preset selector switches to Custom / Manual when loaded/mutated geometry diverges."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ai.tools import dispatch_tool
    from emfieldbench.ui.main_window import build_main_window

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
            "em_build_template",
            {
                "template": "sotm_phased_array",
                "out_path": str(sotm_file),
                "freq_hz": 19.95e9,
                "options": {"nx": 6, "ny": 6, "mesh_subdiv": 2},
            },
        )["ok"] is True
        win._on_copilot_document_mutated(str(sotm_file), "copilot em_open_project")
        assert win._last_applied_preset_key is None
        assert win.top_preset_combo.currentIndex() == 0
        assert win.top_preset_combo.currentData() is None
        assert win.top_preset_combo.currentText() == "Custom / Manual"
        # Saved persistent project path adopted cleanly (no spurious "unsaved Untitled" prompt)
        assert win.project_path == str(sotm_file)
        assert win._project_dirty is False
        assert sotm_file.name in win.windowTitle()

        # Scratch mirror active_project.emfb.json keeps dirty flag if no saved project open
        win.new_project()
        scratch_mirror = tmp_path / "active_project.emfb.json"
        scratch_mirror.write_text(sotm_file.read_text(encoding="utf-8"), encoding="utf-8")
        win._on_copilot_document_mutated(str(scratch_mirror), "copilot em_update_geometry")
        assert win.project_path is None
        assert win._project_dirty is True

        # 3. Copilot loads an exact built-in preset -> combo syncs to that preset
        dip_file = tmp_path / "dip_exact.emfb.json"
        assert dispatch_tool(
            "em_load_preset", {"preset_key": "dipole_20m", "out_path": str(dip_file)}
        )["ok"] is True
        win._on_copilot_document_mutated(str(dip_file), "copilot em_load_preset")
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
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ai.client import run_copilot_turn
    from emfieldbench.ai.commands import (
        expand_workflow_command,
        filter_slash_commands,
        parse_slash_command,
    )
    from emfieldbench.ai.config import ModelEndpoint, ThreadStore
    from emfieldbench.ai.context import (
        compact_thread_messages,
        compute_context_usage,
        format_token_count,
    )
    from emfieldbench.ui.copilot_panel import CopilotPanelWidget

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
        spec_rhcp,
        "",
        active_project_path="demo.emfb.json",
        active_freq_hz=11.7e9,
        raw_name=raw_rhcp,
    )
    assert "RHCP" in exp_cp and "demo.emfb.json" in exp_cp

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
            {"role": "tool", "name": "em_solve", "content": "{\"ok\": true}"},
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
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ai.tools import dispatch_tool
    from emfieldbench.ui.main_window import build_main_window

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
        qfh_file = tmp_path / "qfh_loaded.emfb.json"
        assert dispatch_tool(
            "em_build_template",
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


def test_mcp_streamable_http_and_sse_transport_dispatch(capsys) -> None:
    """Verify stdio, streamable-http, and sse dispatch across mcp 2.x and 1.x APIs."""
    from emfieldbench import mcp_server

    calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeMcpV2:
        def run(self, transport: str = "stdio", **kwargs: Any) -> None:
            calls.append((transport, kwargs))

    mcp_server.run_mcp_server(_FakeMcpV2(), transport="stdio")
    assert calls[-1] == ("stdio", {})

    mcp_server.run_mcp_server(
        _FakeMcpV2(),
        transport="streamable-http",
        host="0.0.0.0",
        port=8765,
        path="custom-mcp",
        stateless_http=True,
    )
    assert calls[-1] == (
        "streamable-http",
        {
            "host": "0.0.0.0",
            "port": 8765,
            "streamable_http_path": "/custom-mcp",
            "stateless_http": True,
        },
    )
    err_out = capsys.readouterr().err
    assert "http://0.0.0.0:8765/custom-mcp" in err_out
    assert "no built-in authentication" in err_out

    mcp_server.run_mcp_server(_FakeMcpV2(), transport="sse", host="127.0.0.1", port=9001)
    assert calls[-1] == ("sse", {"host": "127.0.0.1", "port": 9001})

    # mcp 1.x FastMCP fallback (run accepts only transport=, configures .settings)
    class _FakeSettings:
        host = "127.0.0.1"
        port = 8000
        streamable_http_path = "/mcp"
        stateless_http = False

    v1_calls: list[str] = []

    class _FakeMcpV1:
        def __init__(self) -> None:
            self.settings = _FakeSettings()

        def run(self, transport: str = "stdio") -> None:
            v1_calls.append(transport)

    v1 = _FakeMcpV1()
    mcp_server.run_mcp_server(
        v1, transport="streamable-http", host="127.0.0.1", port=8899, path="/api/mcp"
    )
    assert v1_calls == ["streamable-http"]
    assert v1.settings.port == 8899
    assert v1.settings.streamable_http_path == "/api/mcp"

    with pytest.raises(ValueError, match="Unknown MCP transport"):
        mcp_server.run_mcp_server(_FakeMcpV2(), transport="grpc")
    with pytest.raises(ValueError, match="1..65535"):
        mcp_server.run_mcp_server(_FakeMcpV2(), transport="streamable-http", port=70000)

    # Real installed mcp SDK builds a live Starlette streamable-http ASGI app
    pytest.importorskip("mcp")
    srv = mcp_server.create_mcp_server()
    if hasattr(srv, "streamable_http_app"):
        asgi_app = srv.streamable_http_app(streamable_http_path="/mcp", host="127.0.0.1")
        assert asgi_app is not None


def test_mcp_harness_installer_all_harnesses_stdio_http_symlinks_and_toml(
    tmp_path: Path,
) -> None:
    """Safely install, update (stdio <-> HTTP), and remove across all 6 harnesses."""
    import os
    import stat
    import tomllib

    from emfieldbench.ai.mcp_install import (
        MCP_HARNESS_IDS,
        build_harness_mcp_snippet,
        inspect_all_mcp_harnesses,
        inspect_mcp_harness,
        install_mcp_harness,
        remove_mcp_harness,
    )

    home = tmp_path / "home"
    home.mkdir()
    env = {
        "XDG_CONFIG_HOME": str(home / ".config"),
        "CODEX_HOME": str(home / ".codex"),
        "DSH_HOME": str(home / ".dsh"),
        "ZCODE_HOME": str(home / ".zcode"),
    }

    # Pre-seed realistic configs with sibling servers, comments, permissions, and symlink
    oc_path = home / ".config" / "opencode" / "opencode.json"
    oc_path.parent.mkdir(parents=True)
    oc_path.write_text(
        json.dumps({"model": "local/m", "mcp": {"other": {"type": "local", "command": ["x"]}}}),
        encoding="utf-8",
    )

    cc_path = home / ".claude.json"
    cc_path.write_text(json.dumps({"theme": "dark"}), encoding="utf-8")
    os.chmod(cc_path, 0o600)

    cd_path = (
        home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    )
    cd_path.parent.mkdir(parents=True)
    cd_path.write_text(json.dumps({"preferences": {"quickEntry": True}}), encoding="utf-8")

    codex_path = home / ".codex" / "config.toml"
    codex_path.parent.mkdir(parents=True)
    codex_path.write_text(
        "# Keep user comment\nmodel = \"gpt-5\"\n\n"
        "[mcp_servers.node_repl]\ncommand = \"node\"\nargs = [\"repl.js\"]\n",
        encoding="utf-8",
    )
    os.chmod(codex_path, 0o600)

    ag_real = home / ".gemini" / "config" / "mcp_config.json"
    ag_real.parent.mkdir(parents=True)
    ag_real.write_text(
        json.dumps({"mcpServers": {"chrome-devtools": {"command": "npx", "args": ["cd"]}}}),
        encoding="utf-8",
    )
    ag_link = home / ".gemini" / "antigravity" / "mcp_config.json"
    ag_link.parent.mkdir(parents=True)
    ag_link.symlink_to(ag_real)

    dsh_path = home / ".dsh" / "profiles" / "desktop" / "cordis.patch.yml"
    dsh_path.parent.mkdir(parents=True)
    dsh_path.write_text(
        "# Keep DSH user comment\n"
        "- id: agent-default-model\n"
        '  name: "@deepseek-ai/dsh-agent-default-model"\n'
        "  config:\n"
        "    model: deepseek-flash\n"
        "    token: !!js process.env.DSH_TOKEN\n"
        "- insert:\n"
        "    - id: mcp-server-other\n"
        '      name: "@deepseek-ai/dsh-mcp-manager/server"\n'
        "      config:\n"
        "        serverName: other\n"
        "        transport: stdio\n"
        '        command: "echo"\n'
        "        args: []\n",
        encoding="utf-8",
    )
    os.chmod(dsh_path, 0o600)

    zcode_path = home / ".zcode" / "cli" / "config.json"
    zcode_path.parent.mkdir(parents=True)
    zcode_path.write_text(
        json.dumps(
            {
                "hooks": {"enabled": True},
                "mcp": {
                    "servers": {
                        "other": {"type": "stdio", "command": "npx", "args": ["-y", "other"]}
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # 1. Install stdio into all 8 harnesses (cursor auto-creates ~/.cursor/mcp.json)
    assert {"deepseek_harness", "zcode"} <= set(MCP_HARNESS_IDS)
    for hid in MCP_HARNESS_IDS:
        res = install_mcp_harness(hid, home=home, platform="darwin", env=env)
        assert res.action == "installed", (hid, res)

    statuses = {
        s.id: s for s in inspect_all_mcp_harnesses(home=home, platform="darwin", env=env)
    }
    for hid in MCP_HARNESS_IDS:
        assert statuses[hid].installed is True, hid
        assert statuses[hid].up_to_date is True, hid

    # Verify sibling entries, symlink, comments, !!js, nested mcp.servers, and 0600 permissions
    assert "other" in json.loads(oc_path.read_text(encoding="utf-8"))["mcp"]
    assert json.loads(cc_path.read_text(encoding="utf-8"))["theme"] == "dark"
    if os.name != "nt":
        assert stat.S_IMODE(cc_path.stat().st_mode) == 0o600
    assert json.loads(cd_path.read_text(encoding="utf-8"))["preferences"]["quickEntry"] is True
    assert ag_link.is_symlink() and ag_link.resolve() == ag_real.resolve()
    ag_data = json.loads(ag_real.read_text(encoding="utf-8"))
    assert "chrome-devtools" in ag_data["mcpServers"] and "emfieldbench" in ag_data["mcpServers"]

    codex_text = codex_path.read_text(encoding="utf-8")
    assert "# Keep user comment" in codex_text
    if os.name != "nt":
        assert stat.S_IMODE(codex_path.stat().st_mode) == 0o600
    codex_parsed = tomllib.loads(codex_text)
    assert "node_repl" in codex_parsed["mcp_servers"]
    assert codex_parsed["mcp_servers"]["emfieldbench"]["enabled"] is True

    dsh_text = dsh_path.read_text(encoding="utf-8")
    assert "# Keep DSH user comment" in dsh_text
    assert "!!js process.env.DSH_TOKEN" in dsh_text
    assert "mcp-server-other" in dsh_text
    assert "mcp-server-emfieldbench" in dsh_text
    assert "@deepseek-ai/dsh-mcp-manager/server" in dsh_text
    assert "enabled:" not in dsh_text.split("mcp-server-emfieldbench", 1)[1]
    if os.name != "nt":
        assert stat.S_IMODE(dsh_path.stat().st_mode) == 0o600

    zcode_data = json.loads(zcode_path.read_text(encoding="utf-8"))
    assert zcode_data["hooks"]["enabled"] is True
    assert "other" in zcode_data["mcp"]["servers"]
    assert zcode_data["mcp"]["servers"]["emfieldbench"]["type"] == "stdio"
    assert isinstance(zcode_data["mcp"]["servers"]["emfieldbench"]["command"], str)

    # 2. Switch to streamable-http across HTTP-capable harnesses
    http_url = "http://127.0.0.1:8765/mcp"
    for hid in (
        "opencode",
        "claude_code",
        "codex",
        "antigravity",
        "cursor",
        "deepseek_harness",
        "zcode",
    ):
        st_before = inspect_mcp_harness(
            hid, http_url=http_url, home=home, platform="darwin", env=env
        )
        assert st_before.installed is True and st_before.up_to_date is False
        res_http = install_mcp_harness(
            hid, http_url=http_url, home=home, platform="darwin", env=env
        )
        assert res_http.action == "updated", hid
        st_after = inspect_mcp_harness(
            hid, http_url=http_url, home=home, platform="darwin", env=env
        )
        assert st_after.installed is True and st_after.up_to_date is True, hid

    assert "url =" in build_harness_mcp_snippet("codex", http_url=http_url)
    assert "transport: streamable-http" in build_harness_mcp_snippet(
        "deepseek_harness", http_url=http_url
    )
    zcode_http_snip = json.loads(build_harness_mcp_snippet("zcode", http_url=http_url))
    assert zcode_http_snip["mcp"]["servers"]["emfieldbench"] == {
        "type": "http",
        "url": http_url,
    }
    with pytest.raises(ValueError, match="stdio"):
        install_mcp_harness(
            "claude_desktop", http_url=http_url, home=home, platform="darwin", env=env
        )

    # 3. Malformed config is refused cleanly without overwriting
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{ broken", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        install_mcp_harness("cursor", config_path=bad_json)
    assert bad_json.read_text(encoding="utf-8") == "{ broken"

    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("[broken\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed TOML"):
        install_mcp_harness("codex", config_path=bad_toml)
    assert bad_toml.read_text(encoding="utf-8") == "[broken\n"

    bad_yaml = tmp_path / "bad.yml"
    bad_yaml.write_text("not_a_list: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed YAML"):
        install_mcp_harness("deepseek_harness", config_path=bad_yaml)
    assert bad_yaml.read_text(encoding="utf-8") == "not_a_list: true\n"

    # Aliases resolve cleanly (deepseek/dsh -> deepseek_harness, zai/z.ai -> zcode)
    st_dsh_alias = inspect_mcp_harness(
        "dsh", http_url=http_url, home=home, platform="darwin", env=env
    )
    assert st_dsh_alias.id == "deepseek_harness"
    st_zai_alias = inspect_mcp_harness(
        "z.ai", http_url=http_url, home=home, platform="darwin", env=env
    )
    assert st_zai_alias.id == "zcode"

    # 4. Remove from all 8 -> cleanly gone while siblings, comments & !!js stay intact
    for hid in MCP_HARNESS_IDS:
        rem = remove_mcp_harness(hid, home=home, platform="darwin", env=env)
        assert rem.action == "removed", hid
        st_gone = inspect_mcp_harness(hid, home=home, platform="darwin", env=env)
        assert st_gone.installed is False, hid

    codex_after = codex_path.read_text(encoding="utf-8")
    assert "# Keep user comment" in codex_after
    assert "emfieldbench" not in tomllib.loads(codex_after).get("mcp_servers", {})
    assert "node_repl" in tomllib.loads(codex_after)["mcp_servers"]

    dsh_after = dsh_path.read_text(encoding="utf-8")
    assert "# Keep DSH user comment" in dsh_after
    assert "!!js process.env.DSH_TOKEN" in dsh_after
    assert "mcp-server-other" in dsh_after
    assert "mcp-server-emfieldbench" not in dsh_after

    zcode_after = json.loads(zcode_path.read_text(encoding="utf-8"))
    assert zcode_after["hooks"]["enabled"] is True
    assert "other" in zcode_after["mcp"]["servers"]
    assert "emfieldbench" not in zcode_after["mcp"]["servers"]


def test_settings_dialog_mcp_harness_buttons_and_i18n(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Settings dialog exposes one-click Add/Update/Remove/Copy buttons for all 6 harnesses."""
    pytest.importorskip("PySide6")
    import tomllib

    from PySide6.QtWidgets import QApplication

    import emfieldbench.ai.mcp_install as mcp_install_mod
    from emfieldbench.settings import default_settings
    from emfieldbench.ui.settings_dialog import SettingsDialog

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(fake_home / ".config"))
    monkeypatch.setenv("CODEX_HOME", str(fake_home / ".codex"))
    monkeypatch.setenv("DSH_HOME", str(fake_home / ".dsh"))
    monkeypatch.setenv("ZCODE_HOME", str(fake_home / ".zcode"))
    orig_resolve = mcp_install_mod.resolve_harness_config_path
    monkeypatch.setattr(
        mcp_install_mod,
        "resolve_harness_config_path",
        lambda hid, **kw: orig_resolve(
            hid, home=fake_home, platform="darwin", env=dict(os.environ)
        ),
    )

    app = QApplication.instance() or QApplication([])
    assert app is not None
    dlg = SettingsDialog(default_settings())
    try:
        assert set(dlg._mcp_harness_rows.keys()) == set(mcp_install_mod.MCP_HARNESS_IDS)
        assert "deepseek_harness" in dlg._mcp_harness_rows
        assert "zcode" in dlg._mcp_harness_rows
        codex_row = dlg._mcp_harness_rows["codex"]
        dsh_row = dlg._mcp_harness_rows["deepseek_harness"]
        zcode_row = dlg._mcp_harness_rows["zcode"]
        assert codex_row["btn_add"].isEnabled() is True
        assert codex_row["btn_remove"].isHidden() is True

        # 1. Click Add on Codex CLI, DeepSeek Harness, and ZCode -> writes valid configs
        codex_row["btn_add"].click()
        dsh_row["btn_add"].click()
        zcode_row["btn_add"].click()
        codex_cfg = fake_home / ".codex" / "config.toml"
        dsh_cfg = fake_home / ".dsh" / "profiles" / "desktop" / "cordis.patch.yml"
        zcode_cfg = fake_home / ".zcode" / "cli" / "config.json"
        assert codex_cfg.is_file() and dsh_cfg.is_file() and zcode_cfg.is_file()
        codex_doc = tomllib.loads(codex_cfg.read_text(encoding="utf-8"))
        assert "emfieldbench" in codex_doc["mcp_servers"]
        assert "mcp-server-emfieldbench" in dsh_cfg.read_text(encoding="utf-8")
        assert "emfieldbench" in json.loads(zcode_cfg.read_text(encoding="utf-8"))["mcp"]["servers"]
        assert codex_row["btn_add"].isEnabled() is False
        assert dsh_row["btn_add"].isEnabled() is False
        assert zcode_row["btn_add"].isEnabled() is False
        assert codex_row["btn_remove"].isHidden() is False
        assert dsh_row["btn_remove"].isHidden() is False
        assert zcode_row["btn_remove"].isHidden() is False

        # 2. Switch transport to streamable-http -> URL bar shows, Claude Desktop blocks HTTP
        idx_http = dlg.cb_mcp_transport.findData("streamable-http")
        dlg.cb_mcp_transport.setCurrentIndex(idx_http)
        assert dlg._mcp_http_row.isHidden() is False
        assert dlg._mcp_harness_rows["claude_desktop"]["btn_add"].isEnabled() is False
        assert codex_row["btn_add"].isEnabled() is True  # Update available (stdio -> HTTP)

        # Click Update on Codex CLI -> updates TOML to remote URL
        codex_row["btn_add"].click()
        parsed_http = tomllib.loads(codex_cfg.read_text(encoding="utf-8"))
        assert parsed_http["mcp_servers"]["emfieldbench"]["url"] == "http://127.0.0.1:8765/mcp"
        assert codex_row["btn_add"].isEnabled() is False

        # 3. RU localization renders cleanly
        dlg.retranslate_ui("ru")
        assert "Подключён" in codex_row["lbl_status"].text()
        assert "Удалить" in codex_row["btn_remove"].text()

        # 4. Click Remove -> cleanly removes entry
        codex_row["btn_remove"].click()
        assert "emfieldbench" not in tomllib.loads(
            codex_cfg.read_text(encoding="utf-8")
        ).get("mcp_servers", {})
        assert codex_row["btn_remove"].isHidden() is True
    finally:
        dlg.close()


def test_general_provider_url_api_key_upsert_discovery_and_json_import() -> None:
    """Headless URL+API-key upsert, /models discovery, and general JSON import."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from emfieldbench.ai.config import (
        DEFAULT_OPENCODE_CONFIG_JSON,
        PROVIDER_PRESETS,
        fetch_openai_models,
        import_models_json,
        normalize_openai_base_url,
        parse_opencode_config,
        upsert_provider_models_in_config,
    )

    assert any(p.id == "ollama" for p in PROVIDER_PRESETS)
    assert any(p.id == "deepseek" for p in PROVIDER_PRESETS)
    assert any(p.id == "zai" for p in PROVIDER_PRESETS)

    # 1. URL normalization strips full endpoint suffixes
    assert (
        normalize_openai_base_url("https://api.deepseek.com/v1/chat/completions/")
        == "https://api.deepseek.com/v1"
    )
    assert (
        normalize_openai_base_url("http://127.0.0.1:11434/v1/models")
        == "http://127.0.0.1:11434/v1"
    )
    with pytest.raises(ValueError, match="Invalid base URL"):
        normalize_openai_base_url("not-a-url")

    # 2. Upsert onto example config drops generic placeholders (no fake Basalt-Ada/GPT-4o);
    #    subsequent upserts preserve real user-configured providers & sibling models.
    cfg1, pk1 = upsert_provider_models_in_config(
        DEFAULT_OPENCODE_CONFIG_JSON,
        provider_id="deepseek",
        provider_name="DeepSeek",
        base_url="https://api.deepseek.com/v1/chat/completions",
        api_key="sk-test-key",
        models=[{"id": "deepseek-chat", "name": "DeepSeek Chat", "context_limit": 65536}],
        set_default=True,
    )
    assert pk1 == "deepseek/deepseek-chat"
    parsed1 = parse_opencode_config(cfg1)
    assert parsed1.error == ""
    assert parsed1.default_model == "deepseek/deepseek-chat"
    keys1 = {m.key for m in parsed1.models}
    assert keys1 == {"deepseek/deepseek-chat"}

    # Local provider with blank API key defaults cleanly to "not-needed"
    cfg2, pk2 = upsert_provider_models_in_config(
        cfg1,
        provider_name="My Ollama",
        base_url="http://127.0.0.1:11434/v1",
        api_key="",
        models=["qwen2.5-coder:14b", "llama3.1:8b"],
        set_default=False,
    )
    assert pk2 == "my-ollama/qwen2.5-coder:14b"
    parsed2 = parse_opencode_config(cfg2)
    assert parsed2.error == ""
    assert parsed2.default_model == "deepseek/deepseek-chat"  # preserved
    ep_ol = parsed2.resolve_model("my-ollama/qwen2.5-coder:14b")
    assert ep_ol is not None and ep_ol.api_key == "not-needed"

    # 3. General JSON import supports simple {url, apiKey, model} objects & lists
    simple_json = json.dumps(
        {
            "name": "Z.ai GLM",
            "url": "https://api.z.ai/api/paas/v4",
            "api_key": "{env:ZAI_API_KEY}",
            "model": "glm-4.7",
            "context_limit": 128000,
        }
    )
    cfg3, count3 = import_models_json(simple_json, cfg2, merge=True)
    assert count3 == 1
    parsed3 = parse_opencode_config(cfg3)
    assert parsed3.resolve_model("z-ai-glm/glm-4.7") is not None
    assert parsed3.resolve_model("deepseek/deepseek-chat") is not None

    list_json = json.dumps(
        [
            {
                "name": "Lab vLLM",
                "baseURL": "http://192.168.1.50:8000/v1",
                "models": ["qwen-32b", "mistral-24b"],
            }
        ]
    )
    cfg4, count4 = import_models_json(list_json, cfg3, merge=True)
    assert count4 == 2
    assert parse_opencode_config(cfg4).resolve_model("lab-vllm/mistral-24b") is not None

    with pytest.raises(ValueError, match="Invalid JSON"):
        import_models_json("{bad", cfg4)

    # 4. Live GET /models discovery against local HTTP stub (OpenAI & Ollama shapes)
    seen_auth: list[str | None] = []

    class _StubHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            seen_auth.append(self.headers.get("Authorization"))
            if self.path == "/v1/models":
                body = json.dumps(
                    {
                        "data": [
                            {"id": "deepseek-chat", "context_length": 65536},
                            {"id": "deepseek-reasoner"},
                        ]
                    }
                ).encode("utf-8")
            elif self.path == "/ollama/models":
                body = json.dumps({"models": [{"name": "qwen2.5-coder:14b"}]}).encode(
                    "utf-8"
                )
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_a: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _StubHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        m_openai = fetch_openai_models(f"http://127.0.0.1:{port}/v1", api_key="sk-xyz")
        assert [m["id"] for m in m_openai] == ["deepseek-chat", "deepseek-reasoner"]
        assert m_openai[0]["context_limit"] == 65536
        assert seen_auth[-1] == "Bearer sk-xyz"

        m_ollama = fetch_openai_models(f"http://127.0.0.1:{port}/ollama", api_key="")
        assert [m["id"] for m in m_ollama] == ["qwen2.5-coder:14b"]
        assert seen_auth[-1] is None
    finally:
        server.shutdown()
        server.server_close()


def test_add_model_provider_dialog_and_settings_wiring() -> None:
    """AddModelProviderDialog adds URL+API-key & multi-fetched models in EN & RU."""
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QLineEdit

    from emfieldbench.ai.config import DEFAULT_OPENCODE_CONFIG_JSON, parse_opencode_config
    from emfieldbench.settings import default_settings
    from emfieldbench.ui.model_import_dialog import AddModelProviderDialog
    from emfieldbench.ui.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])
    assert app is not None

    dlg = AddModelProviderDialog(DEFAULT_OPENCODE_CONFIG_JSON, lang="en")
    try:
        idx_ds = dlg.cb_preset.findData("deepseek")
        assert idx_ds >= 0
        dlg.cb_preset.setCurrentIndex(idx_ds)
        assert dlg.ed_url.text() == "https://api.deepseek.com/v1"
        assert dlg.ed_model_id.text() == "deepseek-chat"
        assert dlg.sp_context.value() == 65536

        # API key visibility toggle
        dlg.ed_api_key.setText("sk-secret")
        assert dlg.ed_api_key.echoMode() == QLineEdit.EchoMode.Password
        dlg.btn_toggle_key.setChecked(True)
        assert dlg.ed_api_key.echoMode() == QLineEdit.EchoMode.Normal

        # Simulate fetched models and check both
        dlg._on_models_fetched(
            [
                {"id": "deepseek-chat", "name": "DeepSeek Chat", "context_limit": 65536},
                {"id": "deepseek-reasoner", "name": "DeepSeek R1", "context_limit": 131072},
            ]
        )
        assert dlg.list_fetched.isHidden() is False
        assert dlg.list_fetched.count() == 2
        dlg.list_fetched.item(1).setCheckState(Qt.CheckState.Checked)
        assert "2" in dlg.btn_add.text()

        assert dlg.apply_current_inputs() is True
        parsed = parse_opencode_config(dlg.result_config_json)
        assert parsed.error == ""
        assert parsed.resolve_model("deepseek/deepseek-chat") is not None
        assert parsed.resolve_model("deepseek/deepseek-reasoner") is not None
        # Untouched generic example models are removed once user adds real models
        assert parsed.resolve_model("local/basalt-ada") is None
        assert parsed.resolve_model("openai/gpt-4o") is None
        assert dlg.result_primary_model == "deepseek/deepseek-chat"
    finally:
        dlg.close()

    # RU dialog + SettingsDialog starts empty (example JSON in placeholder only, 0 active models)
    dlg_ru = AddModelProviderDialog("", lang="ru")
    try:
        assert "URL" in dlg_ru.lbl_status.text() or "провайдер" in dlg_ru.windowTitle().lower()
    finally:
        dlg_ru.close()

    sdlg = SettingsDialog(default_settings())
    try:
        assert "URL" in sdlg.btn_ai_add_provider.text()
        assert sdlg.btn_ai_import.text() == "Import JSON…"
        assert sdlg.ed_opencode_json.toPlainText() == ""
        assert "basalt-ada" in sdlg.ed_opencode_json.placeholderText()
        assert sdlg.lbl_ai_json_status.text() == "No models added"
        # Verify tool path placeholders fit without clipping inside QLineEdit width
        for ed in (sdlg.ed_nec2c_path, sdlg.ed_brew_path, sdlg.ed_git_path):
            req_w = ed.fontMetrics().horizontalAdvance(ed.placeholderText()) + 28
            assert ed.minimumWidth() >= req_w, (
                f"Placeholder clipped: {ed.minimumWidth()} < {req_w} for {ed.placeholderText()!r}"
            )
        # Adding real models updates plural label cleanly in EN & RU
        sdlg.ed_opencode_json.setPlainText(dlg.result_config_json)
        assert sdlg.lbl_ai_json_status.text() == "✓ 2 models added"
        sdlg.retranslate_ui("ru")
        assert "URL" in sdlg.btn_ai_add_provider.text()
        assert sdlg.btn_ai_import.text() == "Импорт JSON…"
        assert sdlg.lbl_ai_json_status.text() == "✓ Добавлено 2 модели"
        sdlg.btn_ai_reset.click()
        assert sdlg.lbl_ai_json_status.text() == "Модели не добавлены"
    finally:
        sdlg.close()

    # Empty-by-default CopilotPanelWidget lists 0 models (never exposes fake hosted models)
    from emfieldbench.ui.copilot_panel import CopilotPanelWidget

    empty_panel = CopilotPanelWidget(opencode_json="", lang="en")
    try:
        assert empty_panel._parsed.models == []
        assert "Add Model" in empty_panel.btn_model_picker.text()
        assert empty_panel.send_message("Hello") is False
        assert "Settings" in empty_panel.status_lbl.text()
    finally:
        empty_panel.close()


def test_ai_copilot_reasoning_effort_variants_payload_and_ui(tmp_path: Path) -> None:
    """Reasoning effort variants, payload wiring, Settings persistence, and Copilot UI."""
    pytest.importorskip("PySide6")
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from PySide6.QtWidgets import QApplication

    from emfieldbench.ai.client import chat_completion_request, run_copilot_turn
    from emfieldbench.ai.config import ThreadStore, parse_opencode_config
    from emfieldbench.settings import AppSettings, default_settings, load_settings, save_settings
    from emfieldbench.ui.copilot_panel import CopilotPanelWidget
    from emfieldbench.ui.settings_dialog import SettingsDialog

    # 1. OpenCode variants parsing & payload mapping (reasoningEffort -> reasoning_effort)
    cfg_with_variants = json.dumps(
        {
            "model": "local/glimmer",
            "provider": {
                "local": {
                    "name": "Local GPU",
                    "options": {"baseURL": "http://127.0.0.1:8080/v1", "apiKey": "not-needed"},
                    "models": {
                        "glimmer": {
                            "name": "Muse Glimmer 1.5",
                            "variants": {
                                "none": {"reasoningEffort": "none"},
                                "low": {"reasoningEffort": "low"},
                                "high": {"reasoningEffort": "high"},
                                "xhigh": {"reasoningEffort": "xhigh"},
                            },
                        },
                        "mistral": {
                            "name": "Mistral 5 Nano",
                            "variants": {
                                "low": {"reasoningEffort": "low"},
                                "high": {"reasoningEffort": "high"},
                                "max": {"reasoningEffort": "max"},
                            },
                        },
                        "plain": {"name": "Plain Model"},
                    },
                }
            },
        }
    )
    parsed = parse_opencode_config(cfg_with_variants)
    assert parsed.error == ""
    ep_g = parsed.resolve_model("local/glimmer")
    ep_m = parsed.resolve_model("local/mistral")
    ep_p = parsed.resolve_model("local/plain")
    assert ep_g is not None and ep_m is not None and ep_p is not None
    assert ep_g.available_effort_levels() == ["auto", "none", "low", "high", "xhigh"]
    assert ep_m.available_effort_levels() == ["auto", "low", "high", "max"]
    assert ep_p.available_effort_levels() == ["auto", "none", "low", "medium", "high", "xhigh"]
    assert ep_g.resolve_effort_payload("auto") == {}
    assert ep_g.resolve_effort_payload("xhigh") == {"reasoning_effort": "xhigh"}
    assert ep_p.resolve_effort_payload("high") == {"reasoning_effort": "high"}

    # 2. HTTP payload verification: auto omits reasoning_effort, xhigh sends it
    captured_bodies: list[dict[str, Any]] = []

    class _ChatStub(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            nbytes = int(self.headers.get("Content-Length") or 0)
            captured_bodies.append(json.loads(self.rfile.read(nbytes).decode("utf-8")))
            resp = {
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode("utf-8"))

        def log_message(self, *_a: Any) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _ChatStub)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        ep_live = parse_opencode_config(
            cfg_with_variants.replace("8080", str(port))
        ).resolve_model("local/glimmer")
        assert ep_live is not None
        chat_completion_request(
            ep_live, [{"role": "user", "content": "hi"}], reasoning_effort="auto"
        )
        assert "reasoning_effort" not in captured_bodies[-1]
        chat_completion_request(
            ep_live, [{"role": "user", "content": "hi"}], reasoning_effort="xhigh"
        )
        assert captured_bodies[-1]["reasoning_effort"] == "xhigh"

        res = run_copilot_turn(
            ep_live,
            [],
            "hello",
            tool_schemas=[],
            tool_executor=lambda _n, _a: {"ok": True},
            reasoning_effort="high",
            max_steps=1,
        )
        assert res.error is None
        assert captured_bodies[-1]["reasoning_effort"] == "high"
    finally:
        srv.shutdown()
        srv.server_close()

    # 3. Settings persistence round-trip
    s_path = tmp_path / "settings.json"
    save_settings(AppSettings(ai_reasoning_effort="xhigh"), s_path)
    assert load_settings(s_path).ai_reasoning_effort == "xhigh"

    # 4. CopilotPanelWidget + cascading ModelPickerPopup + responsive composer bar
    app = QApplication.instance() or QApplication([])
    assert app is not None

    from emfieldbench.ui.copilot_popovers import ModelPickerPopup

    emitted: list[str] = []
    panel = CopilotPanelWidget(
        thread_store=ThreadStore(tmp_path / "threads"),
        opencode_json=cfg_with_variants,
        active_model="local/glimmer",
        reasoning_effort="xhigh",
        workspace_dir=str(tmp_path / "ws"),
    )
    try:
        panel.effort_changed.connect(emitted.append)
        # No separate effort button in composer — effort renders inline inside model button
        assert not hasattr(panel, "btn_effort_picker")
        assert "Muse Glimmer 1.5" in panel.btn_model_picker.text()
        assert "XHigh" in panel.btn_model_picker.text()
        assert panel._active_effort_choices() == ["auto", "none", "low", "high", "xhigh"]

        # Responsive width: compact (<360px) hides / and context meter; wider reveals them
        panel.resize(290, 600)
        panel._update_composer_responsive_layout()
        assert panel.btn_add_context.isHidden() is False
        assert panel.btn_model_picker.isHidden() is False
        assert panel.btn_slash_cmds.isHidden() is True
        assert panel.btn_context_usage.isHidden() is True

        panel.resize(380, 600)
        panel._update_composer_responsive_layout()
        assert panel.btn_slash_cmds.isHidden() is False
        assert panel.btn_context_usage.isHidden() is True

        panel.resize(480, 600)
        panel._update_composer_responsive_layout()
        assert panel.btn_slash_cmds.isHidden() is False
        assert panel.btn_context_usage.isHidden() is False

        # Double-card ModelPickerPopup: Thinking effort hidden on open/hover, shown on click
        picked_pairs: list[tuple[str, str]] = []
        popup = ModelPickerPopup(
            list(parsed.models),
            "local/glimmer",
            active_effort="xhigh",
            pal=panel._palette,
            lang="en",
        )
        try:
            popup.model_effort_selected.connect(
                lambda mk, ef: picked_pairs.append((mk, ef))
            )
            assert popup._effort_col.isHidden() is True
            assert popup.effort_placement == "none"
            assert popup._hovered_key == ""
            # Previously active model keeps its blue tick without a permanent gray fill
            act_row, act_ind = popup._row_widgets["local/glimmer"]
            assert "background: transparent;" in act_row.styleSheet()
            assert act_ind.text() == "✓"
            # Hovering a row does NOT open Thinking effort
            popup._row_widgets["local/mistral"][0].hovered.emit("local/mistral")
            assert popup._effort_col.isHidden() is True
            # Clicking a model opens Thinking effort and highlights only that model
            popup._on_model_row_clicked("local/mistral")
            assert popup._effort_col.isHidden() is False
            assert popup._hovered_key == "local/mistral"
            assert "background: transparent;" in act_row.styleSheet()
            assert act_ind.text() == "✓"
            sel_row = popup._row_widgets["local/mistral"][0]
            assert "background: transparent;" not in sel_row.styleSheet()
            popup._emit_selection("local/mistral", "max")
            assert picked_pairs == [("local/mistral", "max")]
        finally:
            popup.close()

        # Selecting model + effort together updates both state & inline label
        panel._select_model_and_effort("local/mistral", "max")
        assert panel._active_model == "local/mistral"
        assert panel._reasoning_effort == "max"
        assert "Mistral 5 Nano" in panel.btn_model_picker.text()
        assert "Max" in panel.btn_model_picker.text()
        assert emitted[-1] == "max"

        # Switching to a model that does not support max resets safely to auto (still shown!)
        panel._select_model("local/glimmer")
        assert panel._reasoning_effort == "auto"
        assert "Max" not in panel.btn_model_picker.text()
        assert "Auto" in panel.btn_model_picker.text()

        # RU localization keeps reasoning effort labels in canonical English (Auto / High / XHigh)
        panel.set_lang("ru")
        assert "Auto" in panel.btn_model_picker.text()
        panel.set_reasoning_effort("high")
        assert "High" in panel.btn_model_picker.text()

        # Empty ModelPickerPopup hides Thinking effort side card
        empty_pop = ModelPickerPopup([], "", pal=panel._palette, lang="en")
        try:
            assert empty_pop._effort_col.isHidden() is True
        finally:
            empty_pop.close()
    finally:
        panel.close()

    sdlg = SettingsDialog(default_settings())
    try:
        idx_xh = sdlg.cb_ai_effort.findData("xhigh")
        assert idx_xh >= 0
        sdlg.cb_ai_effort.setCurrentIndex(idx_xh)
        assert sdlg.current_settings().ai_reasoning_effort == "xhigh"
    finally:
        sdlg.close()


def test_rounded_chart_viewports_and_hidpi_copilot_chevrons() -> None:
    """All chart/3D viewports use 10px rounded corners and Copilot uses crisp 14-15px chevrons."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QLineEdit, QPushButton

    from emfieldbench.settings import default_settings
    from emfieldbench.ui.controls import VIEWPORT_CORNER_RADIUS
    from emfieldbench.ui.copilot_popovers import make_chevron_pixmap
    from emfieldbench.ui.model_import_dialog import AddModelProviderDialog
    from emfieldbench.ui.multiport_tab import SParamSweepPlot
    from emfieldbench.ui.pattern_view import PatternPlot
    from emfieldbench.ui.settings_dialog import SettingsDialog
    from emfieldbench.ui.smith_view import SmithPlot
    from emfieldbench.ui.sweep_plot import SweepPlotCanvas
    from emfieldbench.ui.tdr_view import TdrPlotWidget
    from emfieldbench.ui.theme import DARK_PALETTE, LIGHT_PALETTE
    from emfieldbench.ui.viewport_qt import Viewport3D

    app = QApplication.instance() or QApplication([])
    assert app is not None

    # 1. HiDPI 2x DPR vector chevrons (right & down) render crisply at 15-16px logical size
    for direction, sz in (("right", 15), ("down", 15), ("right", 16), ("down", 16)):
        pm = make_chevron_pixmap(direction, "#8E929E", size=sz)
        assert not pm.isNull()
        assert pm.devicePixelRatio() == 2.0
        assert pm.width() == sz * 2 and pm.height() == sz * 2

    # Upgraded QSS arrow dimensions for ComboBox, SettingsCombo, SpinBox, and Export menu
    from emfieldbench.ui.controls import make_disclosure_icon, make_disclosure_pixmap
    from emfieldbench.ui.theme import build_qss

    qss_chk = build_qss(DARK_PALETTE)
    assert "width: 14px;\n        height: 14px;" in qss_chk
    assert "width: 14px;\n        height: 16px;" in qss_chk
    assert "width: 11px;\n        height: 7px;" in qss_chk
    assert "QPushButton#PaneMenuButton::menu-indicator" in qss_chk
    disc_ic = make_disclosure_icon(True)
    assert not disc_ic.isNull()
    disc_pm = make_disclosure_pixmap(False, color="#4A6E96", size=15)
    assert not disc_pm.isNull() and disc_pm.devicePixelRatio() == 2.0

    # 2. Chart viewports match section background seamlessly, borderless, without harsh 1-bit masks
    from emfieldbench.ui.theme import THEMES

    for tname, tpal in THEMES.items():
        assert tpal["vp_bg"] == tpal["panel_bg"], tname
        assert tpal["plot_bg"] == tpal["panel_bg"], tname

    for cls in (Viewport3D, SweepPlotCanvas, TdrPlotWidget, SParamSweepPlot):
        w = cls(palette=DARK_PALETTE)
        try:
            w.resize(480, 320)
            w.show()
            app.processEvents()
            assert getattr(w, "_rounded_vp", None) is not None, cls.__name__
            assert w._rounded_vp.radius == VIEWPORT_CORNER_RADIUS == 10.0
            assert w._rounded_vp.show_border is False
            assert w._rounded_vp._canvas.mask().isEmpty()
            w.set_palette(LIGHT_PALETTE)
            app.processEvents()
        finally:
            w.close()

    # Pure QPainter chart viewports render cleanly with 10px rounded clipping
    for cls in (PatternPlot, SmithPlot):
        w = cls(palette=LIGHT_PALETTE)
        try:
            w.resize(420, 320)
            pm = w.grab()
            assert not pm.isNull()
        finally:
            w.close()

    # 3. Zero visible QLineEdit placeholder or button clipping in Settings & Add Model (EN & RU)
    for lang in ("en", "ru"):
        s = default_settings()
        s.language = lang
        dlg = SettingsDialog(s, lang=lang)
        try:
            dlg.show()
            app.processEvents()
            for mode in ("stdio", "streamable-http"):
                dlg.cb_mcp_transport.setCurrentIndex(dlg.cb_mcp_transport.findData(mode))
                app.processEvents()
                for ed in dlg.findChildren(QLineEdit):
                    if not ed.isVisible() or not ed.placeholderText():
                        continue
                    need = ed.fontMetrics().horizontalAdvance(ed.placeholderText()) + (
                        28 if ed.isClearButtonEnabled() else 14
                    )
                    assert ed.width() >= need, (lang, mode, ed.width(), need, ed.placeholderText())
                for btn in dlg.findChildren(QPushButton):
                    if not btn.isVisible() or len(btn.text().strip()) <= 2:
                        continue
                    icon_w = btn.iconSize().width() + 6 if not btn.icon().isNull() else 0
                    need = btn.fontMetrics().horizontalAdvance(btn.text().strip()) + icon_w + 12
                    assert btn.width() >= need - 2, (lang, mode, btn.width(), need, btn.text())
        finally:
            dlg.close()

        mdlg = AddModelProviderDialog("", lang=lang)
        try:
            mdlg.show()
            app.processEvents()
            for ed in mdlg.findChildren(QLineEdit):
                if not ed.isVisible() or not ed.placeholderText():
                    continue
                need = ed.fontMetrics().horizontalAdvance(ed.placeholderText()) + 14
                assert ed.width() >= need, (lang, ed.width(), need, ed.placeholderText())
        finally:
            mdlg.close()


def test_tables_autosize_hover_clear_auto_effort_and_dynamic_effort_card(
    tmp_path: Path,
) -> None:
    """Tables fit full values without truncation; hover clears after popup; Auto effort shows;
    Thinking effort card dynamically places right / left / overlap so it never disappears."""
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QRect, QSize, Qt
    from PySide6.QtGui import QFontMetrics
    from PySide6.QtWidgets import (
        QApplication,
        QLabel,
        QPushButton,
        QSizePolicy,
        QTableWidget,
        QTableWidgetItem,
        QWidget,
    )

    from emfieldbench.ai.config import ThreadStore, parse_opencode_config
    from emfieldbench.ui.controls import autosize_table_columns, polish_data_table
    from emfieldbench.ui.copilot_panel import CopilotPanelWidget
    from emfieldbench.ui.copilot_popovers import ModelPickerPopup
    from emfieldbench.ui.theme import LIGHT_PALETTE

    app = QApplication.instance() or QApplication([])
    assert app is not None

    # 1. Table autosizing fits every header and numerical cell without truncation
    tbl = QTableWidget(5, 11)
    polish_data_table(tbl, row_height=26, alternating=True)
    headers = [
        "id", "x1", "y1", "z1", "x2", "y2", "z2", "r [mm]", "seg", "L [m]", "Ø [mm]"
    ]
    tbl.setHorizontalHeaderLabels(headers)
    sample_rows = [
        ("1", "-3.812", "-5.248", "0", "-3.812", "5.248", "0", "1", "19", "10.496", "2"),
        ("2", "0", "-5.004", "0", "0", "5.004", "0", "1", "19", "10.008", "2"),
        ("3", "2.964", "-4.746", "0", "2.964", "4.746", "0", "1", "19", "9.492", "2"),
        ("4", "8.051", "-4.639", "0", "8.051", "4.639", "0", "1", "19", "9.280", "2"),
        ("5", "15.206", "-4.534", "0", "15.206", "4.534", "0", "1", "19", "9.068", "2"),
    ]
    for r_idx, vals in enumerate(sample_rows):
        for c_idx, txt in enumerate(vals):
            tbl.setItem(r_idx, c_idx, QTableWidgetItem(txt))
    widths = autosize_table_columns(tbl, min_col_w=42, max_col_w=180)
    assert len(widths) == 11
    fm = QFontMetrics(tbl.font())
    hdr_fm = QFontMetrics(tbl.horizontalHeader().font())
    for c_idx, hdr in enumerate(headers):
        need = hdr_fm.horizontalAdvance(hdr) + 16
        for r_idx in range(len(sample_rows)):
            need = max(need, fm.horizontalAdvance(sample_rows[r_idx][c_idx]) + 16)
        assert tbl.columnWidth(c_idx) >= need, (c_idx, hdr, tbl.columnWidth(c_idx), need)

    # 2. _ModelPickerButton hugs content, shows Auto effort, and clears stale hover on popup close
    cfg = json.dumps(
        {
            "$schema": "https://opencode.ai/config.json",
            "provider": {
                "gpu": {
                    "name": "RTX 4090",
                    "options": {"baseURL": "http://127.0.0.1:8080/v1", "apiKey": "k"},
                    "models": {
                        "glimmer": {
                            "name": "Muse Glimmer 1.5 256K",
                            "limit": {"context": 262144},
                            "variants": {
                                "low": {"reasoningEffort": "low"},
                                "high": {"reasoningEffort": "high"},
                                "xhigh": {"reasoningEffort": "xhigh"},
                            },
                        },
                        "mistral": {
                            "name": "Mistral 5 Nano 256K",
                            "limit": {"context": 262144},
                        },
                    },
                }
            },
        }
    )
    parsed = parse_opencode_config(cfg)
    panel = CopilotPanelWidget(
        palette=LIGHT_PALETTE,
        lang="en",
        thread_store=ThreadStore(tmp_path / "threads"),
        opencode_json=cfg,
        active_model="gpu/glimmer",
        reasoning_effort="auto",
        workspace_dir=str(tmp_path / "ws"),
    )
    try:
        panel.resize(760, 620)
        panel.show()
        app.processEvents()
        btn = panel.btn_model_picker
        # Hugs content instead of stretching across the entire wide composer bar
        assert btn.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Maximum
        assert btn.sizeHint().width() < 420
        assert btn.width() < 420
        # Auto effort is explicitly displayed (EN & RU)
        assert btn._eff_lbl.text() == "Auto"
        assert not btn._eff_lbl.isHidden()
        assert btn._chev_lbl.width() == 16
        # Thread picker uses crisp vector chevron (zero tiny Unicode ▾); folder bar moved to ⋮
        assert "▾" not in panel.btn_thread_picker.text()
        assert panel.btn_thread_picker._chev_lbl.width() == 16
        assert not hasattr(panel, "btn_workspace_folder")

        # Simulate stale macOS hover state before opening popup -> cleared when popup closes
        closed_hits: list[bool] = []
        btn.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, True)
        pop = ModelPickerPopup(
            list(parsed.models),
            "gpu/glimmer",
            active_effort="auto",
            pal=LIGHT_PALETTE,
            lang="en",
            parent=panel,
        )
        pop.closed.connect(lambda: closed_hits.append(True))
        try:
            # Active model row displays Auto inline
            row_labels = [lbl.text() for lbl in pop.card.findChildren(QLabel)]
            assert "Auto" in row_labels
            pop.show_anchored(
                btn,
                above=True,
                min_width=320,
                bounds=QRect(0, 0, 1440, 900),
                window_bounds=QRect(0, 0, 1200, 800),
            )
            app.processEvents()
            assert pop._effort_col.isVisible() is False
            assert pop.effort_placement == "none"
            pop._on_model_row_clicked("gpu/mistral")
            app.processEvents()
            assert pop._effort_col.isVisible() is True
            pop.close()
            app.processEvents()
            assert closed_hits == [True]
            assert btn.testAttribute(Qt.WidgetAttribute.WA_UnderMouse) is False
        finally:
            pop.close()

        # 3. Dynamic placement on model click: right, left (right-docked sidebar), and overlap
        host = QWidget()
        host.setGeometry(0, 0, 1200, 800)
        anchor = QWidget(host)

        # Case A: Left-docked anchor -> hidden on open, opens cleanly to the RIGHT on click
        anchor.setGeometry(30, 720, 220, 26)
        pop_r = ModelPickerPopup(
            list(parsed.models), "gpu/glimmer", active_effort="xhigh", pal=LIGHT_PALETTE
        )
        try:
            pop_r.show_anchored(
                anchor,
                bounds=QRect(0, 0, 1440, 900),
                window_bounds=QRect(0, 0, 1200, 800),
            )
            app.processEvents()
            assert pop_r.effort_placement == "none"
            assert pop_r._effort_col.isVisible() is False
            pop_r._on_model_row_clicked("gpu/mistral")
            app.processEvents()
            assert pop_r.effort_placement == "right"
            assert pop_r._effort_col.isVisible() is True
            assert pop_r.width() >= pop_r.card.width() + pop_r._effort_card.width() + 6
            assert pop_r._effort_col.x() > pop_r.card.x()
        finally:
            pop_r.close()

        # Case B: Right-docked AI Copilot anchor -> Thinking effort flips to the LEFT on click
        anchor.setGeometry(920, 720, 220, 26)
        pop_l = ModelPickerPopup(
            list(parsed.models), "gpu/glimmer", active_effort="xhigh", pal=LIGHT_PALETTE
        )
        try:
            pop_l.show_anchored(
                anchor,
                bounds=QRect(0, 0, 1440, 900),
                window_bounds=QRect(0, 0, 1200, 800),
            )
            app.processEvents()
            assert pop_l.effort_placement == "none"
            assert pop_l._effort_col.isVisible() is False
            pop_l._on_model_row_clicked("gpu/mistral")
            app.processEvents()
            assert pop_l.effort_placement == "left"
            assert pop_l._effort_col.isVisible() is True
            assert pop_l.width() >= pop_l.card.width() + pop_l._effort_card.width() + 6
            assert pop_l._effort_col.x() < pop_l.card.x()
        finally:
            pop_l.close()

        # Case C: Truly narrow viewport (< main + effort) -> dynamic OVERLAP on click
        anchor.setGeometry(20, 720, 200, 26)
        pop_o = ModelPickerPopup(
            list(parsed.models), "gpu/glimmer", active_effort="high", pal=LIGHT_PALETTE
        )
        try:
            pop_o.show_anchored(
                anchor,
                bounds=QRect(0, 0, 440, 800),
                window_bounds=QRect(0, 0, 440, 800),
            )
            app.processEvents()
            assert pop_o.effort_placement == "none"
            assert pop_o._effort_col.isVisible() is False
            pop_o._on_model_row_clicked("gpu/glimmer")
            app.processEvents()
            assert pop_o.effort_placement == "overlap"
            assert pop_o._effort_col.isVisible() is True
            assert pop_o.width() <= 440 - 16
            assert pop_o._effort_col.geometry().right() <= pop_o.width()
            # Clicking another model keeps the overlapping effort card visible & aligned
            pop_o._on_model_row_clicked("gpu/mistral")
            assert pop_o._effort_col.isVisible() is True
        finally:
            pop_o.close()
        # 3. ThreadPickerPopup 3-dots (⋮) cascading card (Pin / Rename / Folder / Delete)
        from emfieldbench.ui.copilot_popovers import ThreadPickerPopup, make_more_vert_icon

        mv_pm = make_more_vert_icon("#8E929E", size=15).pixmap(QSize(15, 15), 2.0)
        assert not mv_pm.isNull() and mv_pm.devicePixelRatio() == 2.0

        t1 = panel._current_thread
        assert t1 is not None
        t1.title = "Ku-band patch study"
        panel.thread_store.save_thread(t1)
        t2 = panel.thread_store.create_thread(model_key="gpu/glimmer")
        t2.title = "QFH 137.5 MHz"
        t2.pinned = True
        panel.thread_store.save_thread(t2)

        folder_events: list[tuple[str, str]] = []
        pin_events: list[tuple[str, bool]] = []
        ren_events: list[str] = []
        del_events: list[str] = []
        tp = ThreadPickerPopup(
            [t2, t1],
            t1.id,
            pal=LIGHT_PALETTE,
            lang="en",
            folder_label_fn=panel._folder_display_for_thread,
        )
        tp.folder_action_requested.connect(lambda tid, act: folder_events.append((tid, act)))
        tp.pin_toggled.connect(lambda tid, val: pin_events.append((tid, val)))
        tp.rename_requested.connect(ren_events.append)
        tp.delete_requested.connect(del_events.append)
        try:
            # Right-docked anchor -> ⋮ menu opens dynamically to the LEFT (never clipped)
            anchor.setGeometry(920, 60, 240, 28)
            tp.show_anchored(
                anchor,
                above=False,
                min_width=300,
                bounds=QRect(0, 0, 1440, 900),
                window_bounds=QRect(0, 0, 1200, 800),
            )
            app.processEvents()
            assert len(tp._more_buttons) == 2
            assert tp._menu_col.isVisible() is False

            # Click ⋮ on t1 -> cascading menu card appears on LEFT with Pin/Rename/Folder/Delete
            tp._more_buttons[t1.id].click()
            app.processEvents()
            assert tp._menu_col.isVisible() is True
            assert tp.menu_placement == "left"
            assert tp._menu_col.x() < tp.card.x()
            menu_btns = [b.text().strip() for b in tp._menu_card.findChildren(QPushButton)]
            assert any("Pin" in b for b in menu_btns)
            assert any("Rename" in b for b in menu_btns)
            assert any("Open Folder" in b for b in menu_btns)
            assert any("New Project Folder" in b for b in menu_btns)
            assert any("Choose Thread Folder" in b for b in menu_btns)
            assert any("Delete" in b for b in menu_btns)

            # Trigger folder action from menu -> emits (tid, action) and closes
            tp._on_folder(t1.id, "open")
            assert folder_events == [(t1.id, "open")]
        finally:
            tp.close()

        host.close()
    finally:
        panel.close()


def test_binary_context_limit_and_appearance_color_schemes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1024 binary context tiers (8K..2M) + Appearance color schemes & custom colors."""
    pytest.importorskip("PySide6")
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QApplication, QColorDialog, QLabel, QPushButton

    from emfieldbench.ai.config import parse_opencode_config
    from emfieldbench.ai.context import format_context_limit
    from emfieldbench.settings import (
        VALID_COLOR_SCHEMES,
        AppSettings,
        load_settings,
        normalize_hex_color,
        save_settings,
    )
    from emfieldbench.ui.copilot_popovers import ModelPickerPopup
    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.settings_dialog import SettingsDialog
    from emfieldbench.ui.theme import (
        COLOR_SCHEME_ORDER,
        DARK_PALETTE,
        LIGHT_PALETTE,
        build_qss,
        resolve_palette,
    )

    # 1. Binary 1024 context limit formatting + vendor decimal specs
    assert format_context_limit(4096) == "4K"
    assert format_context_limit(8192) == "8K"
    assert format_context_limit(16384) == "16K"
    assert format_context_limit(32768) == "32K"
    assert format_context_limit(65536) == "64K"
    assert format_context_limit(131072) == "128K"
    assert format_context_limit(262144) == "256K"
    assert format_context_limit(262000) == "256K"
    assert format_context_limit(524288) == "512K"
    assert format_context_limit(524000) == "512K"
    assert format_context_limit(1048576) == "1M"
    assert format_context_limit(2097152) == "2M"
    assert format_context_limit(128000) == "128K"
    assert format_context_limit(200000) == "200K"
    assert format_context_limit(1000000) == "1M"
    assert format_context_limit(0) == ""

    # 2. AppSettings persistence & normalization for color schemes + custom colors
    assert tuple(VALID_COLOR_SCHEMES) == tuple(COLOR_SCHEME_ORDER)
    assert normalize_hex_color("#abc") == "#AABBCC"
    assert normalize_hex_color("4a6e96") == "#4A6E96"
    assert normalize_hex_color("not-a-color") == ""
    s_path = tmp_path / "appearance_settings.json"
    s_in = AppSettings(
        theme="light",
        color_scheme="nordic_slate",
        accent_color="#4a6e96",
        text_color="#222731",
        muted_text_color="#626b7a",
    )
    save_settings(s_in, s_path)
    s_out = load_settings(s_path)
    assert s_out.color_scheme == "nordic_slate"
    assert s_out.accent_color == "#4A6E96"
    assert s_out.text_color == "#222731"
    assert s_out.muted_text_color == "#626B7A"

    # 3. resolve_palette across all curated schemes + custom color contrast derivation
    for scheme in COLOR_SCHEME_ORDER:
        for base in ("dark", "dark_gray", "light", "light_gray"):
            pal = resolve_palette(base, color_scheme=scheme)
            assert pal["color_scheme"] == scheme
            assert pal["accent"].startswith("#") and len(pal["accent"]) == 7
            assert pal["text"].startswith("#") and len(pal["text"]) == 7
            assert pal["muted"].startswith("#") and len(pal["muted"]) == 7
    pal_slate_l = resolve_palette("light", color_scheme="nordic_slate")
    assert pal_slate_l["accent"] != LIGHT_PALETTE["accent"]
    assert pal_slate_l["accent"] == "#4A6E96"
    qss_slate = build_qss(pal_slate_l)
    assert "#4A6E96" in qss_slate
    assert "rgba(74, 110, 150," in qss_slate

    pal_bright = resolve_palette("dark", accent_color="#FFE066", text_color="#E1E5EC")
    assert pal_bright["accent_fg"] == "#14161A"
    assert pal_bright["text"] == "#E1E5EC"
    assert pal_bright["table_sel_fg"] == "#E1E5EC"

    # 4. ModelPickerPopup shows 256K / 512K (not 262K / 524K) & literal '&' via '&&'
    app = QApplication.instance() or QApplication([])
    assert app is not None
    cfg = json.dumps(
        {
            "$schema": "https://opencode.ai/config.json",
            "provider": {
                "gpu": {
                    "name": "RTX 4090",
                    "options": {"baseURL": "http://127.0.0.1:8080/v1", "apiKey": "k"},
                    "models": {
                        "q256": {
                            "name": "Qwen3.8 256K",
                            "limit": {"context": 262144},
                        },
                        "g512": {
                            "name": "Muse Glimmer 512K",
                            "limit": {"context": 524288},
                        },
                    },
                }
            },
        }
    )
    parsed = parse_opencode_config(cfg)
    pop = ModelPickerPopup(list(parsed.models), "gpu/q256", pal=DARK_PALETTE, lang="en")
    try:
        lbl_texts = [lbl.text() for lbl in pop.card.findChildren(QLabel)]
        assert any("256K" in t for t in lbl_texts)
        assert any("512K" in t for t in lbl_texts)
        assert not any("262K" in t or "524K" in t for t in lbl_texts)
        btn_texts = [b.text() for b in pop.card.findChildren(QPushButton)]
        assert any("Providers && Models" in t for t in btn_texts)
    finally:
        pop.close()

    # 5. SettingsDialog Appearance controls + live WorkbenchWindow color scheme switch
    dlg = SettingsDialog(AppSettings(theme="light", color_scheme="default"), lang="en")
    try:
        dlg.show()
        app.processEvents()
        assert dlg.cb_color_scheme.count() == len(COLOR_SCHEME_ORDER)
        assert dlg.btn_reset_colors.isEnabled() is False

        # Pick Muted Slate Blue scheme
        idx_slate = dlg.cb_color_scheme.findData("nordic_slate")
        assert idx_slate >= 0
        dlg.cb_color_scheme.setCurrentIndex(idx_slate)
        assert dlg.current_settings().color_scheme == "nordic_slate"
        assert dlg._pal["accent"] == "#4A6E96"

        # Custom accent + dark text (light mode), then switch to dark -> illegible text clears
        dlg.set_custom_color("accent", "#5279A0")
        dlg.set_custom_color("text", "#20242C")
        assert dlg.btn_reset_colors.isEnabled() is True
        assert dlg.current_settings().accent_color == "#5279A0"
        assert dlg.current_settings().text_color == "#20242C"

        dlg.cb_theme.setCurrentIndex(dlg.cb_theme.findData("dark"))
        assert dlg.current_settings().theme == "dark"
        assert dlg.current_settings().text_color == ""
        assert dlg.current_settings().accent_color == "#5279A0"

        # Reset custom colors restores scheme colors and disables Reset button
        dlg._reset_custom_colors()
        assert dlg.current_settings().accent_color == ""
        assert dlg.btn_reset_colors.isEnabled() is False

        # Selecting OR canceling QColorDialog keeps Settings open & visible (macOS AppKit guard)
        def _fake_color_cancel(*_a: Any, **_kw: Any) -> QColor:
            dlg.reject()
            dlg.hide()
            return QColor()

        monkeypatch.setattr(QColorDialog, "getColor", staticmethod(_fake_color_cancel))
        dlg.btn_accent_color.click()
        app.processEvents()
        assert dlg.isVisible() is True
        assert dlg._browsing_file is False

        def _fake_color_ok(*_a: Any, **_kw: Any) -> QColor:
            dlg.reject()
            dlg.hide()
            return QColor("#4E6F92")

        monkeypatch.setattr(QColorDialog, "getColor", staticmethod(_fake_color_ok))
        dlg.btn_accent_color.click()
        app.processEvents()
        assert dlg.isVisible() is True
        assert dlg.current_settings().accent_color == "#4E6F92"
        assert dlg._pal["accent"] == "#4E6F92"

        # Clicking Done still closes Settings immediately
        dlg.btn_done.click()
        app.processEvents()
        assert dlg.isVisible() is False
    finally:
        dlg.close()

    # Live WorkbenchWindow applies color scheme change even when base theme stays unchanged
    win = build_main_window(
        settings=AppSettings(theme="light", color_scheme="default"),
        persist_settings=False,
    )
    try:
        assert win._pal["accent"] == LIGHT_PALETTE["accent"]
        win._apply_settings_object(
            AppSettings(theme="light", color_scheme="nordic_slate")
        )
        assert win._pal["accent"] == "#4A6E96"
        assert win._pal["color_scheme"] == "nordic_slate"
    finally:
        win.close()


def test_legacy_antfieldbench_compat(tmp_path: Path, monkeypatch) -> None:
    """Legacy .afb.json projects, af_* tool aliases, and ANTFIELDBENCH_* env vars stay supported."""
    from emfieldbench.ai.tools import dispatch_tool
    from emfieldbench.io.project import load_project
    from emfieldbench.model.document import SCHEMA_ID
    from emfieldbench.presets import find_preset, preset_document
    from emfieldbench.settings import (
        get_max_surface_rwg_edges,
        set_max_surface_rwg_edges,
    )

    # 1. Legacy project schema + version field loads cleanly and upgrades on save
    doc = preset_document(find_preset("dipole_20m"))
    legacy_payload = doc.to_dict()
    legacy_payload["schema"] = "antfieldbench/project@0.1"
    legacy_payload["meta"]["antfieldbench_version"] = "0.1.0"
    legacy_payload["meta"].pop("emfieldbench_version", None)

    legacy_file = tmp_path / "legacy_dipole.afb.json"
    legacy_file.write_text(json.dumps(legacy_payload), encoding="utf-8")

    loaded = load_project(legacy_file)
    assert loaded.to_dict()["schema"] == SCHEMA_ID
    assert loaded.meta.emfieldbench_version == "0.1.0"
    assert len(loaded.antennas) == len(doc.antennas)

    # 2. Legacy af_* tool alias dispatches identically to em_*
    res_new = dispatch_tool("em_list_catalog", {})
    res_old = dispatch_tool("af_list_catalog", {})
    assert res_old["ok"] is True
    assert res_old == res_new

    # 3. Legacy ANTFIELDBENCH_MAX_RWG_EDGES env var is honored when new var is unset
    set_max_surface_rwg_edges(None)
    monkeypatch.delenv("EMFIELDBENCH_MAX_RWG_EDGES", raising=False)
    monkeypatch.setenv("ANTFIELDBENCH_MAX_RWG_EDGES", "9200")
    assert get_max_surface_rwg_edges() == 9200


def test_copilot_write_downloadable_markdown_and_export(tmp_path: Path) -> None:
    """Copilot em_write_text_file tool, download card, reply .md button & thread .md export."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QFrame, QPushButton

    from emfieldbench.ai.client import run_copilot_turn
    from emfieldbench.ai.config import ModelEndpoint, ThreadStore, format_thread_markdown
    from emfieldbench.ai.permissions import classify_tool_permissions
    from emfieldbench.ai.tools import OPENAI_TOOL_SCHEMAS, dispatch_tool
    from emfieldbench.ai.web_tools import dispatch_interactive_tool, em_write_text_file
    from emfieldbench.ui.copilot_panel import CopilotPanelWidget
    from emfieldbench.ui.copilot_popovers import ThreadPickerPopup
    from emfieldbench.ui.theme import DARK_PALETTE

    _app = QApplication.instance() or QApplication([])

    ws = tmp_path / "em_ws"
    ws.mkdir()
    r_ok = em_write_text_file(str(ws / "antenna_summary"), "# Yagi 5el 20m\n\nGain: 10.4 dBi")
    assert r_ok["ok"] is True
    assert r_ok["downloadable"] is True
    assert r_ok["filename"] == "antenna_summary.md"
    assert Path(r_ok["path"]).read_text(encoding="utf-8").startswith("# Yagi 5el 20m")

    r_cyr = dispatch_interactive_tool(
        "em_write_text_file",
        {"out_path": str(ws / "отчёт_яги.md"), "content": "# Отчёт\nГотово."},
    )
    assert r_cyr["ok"] is True
    assert Path(r_cyr["path"]).name.isascii() and Path(r_cyr["path"]).suffix == ".md"

    assert em_write_text_file(str(ws / "antenna_summary.md"), "x", overwrite=False)["ok"] is False
    assert em_write_text_file(str(ws / "bad.py"), "import os")["ok"] is False

    chk_in = classify_tool_permissions(
        "em_write_text_file", {"out_path": str(ws / "dialog.md")}, artifacts_dir=str(ws)
    )
    assert chk_in and chk_in[0]["scope"] == "workspace_write" and chk_in[0]["action"] == "write"
    chk_out = classify_tool_permissions(
        "em_write_text_file", {"out_path": str(tmp_path / "outside.md")}, artifacts_dir=str(ws)
    )
    assert chk_out and chk_out[0]["scope"] == "external_files" and chk_out[0]["action"] == "write"

    ep = ModelEndpoint(
        key="local/test",
        provider_id="local",
        provider_name="Local",
        model_id="test",
        model_name="Test",
        base_url="http://127.0.0.1:11434/v1",
    )
    step = {"n": 0}

    def fake_req(_ep, _msgs, **_kw):
        step["n"] += 1
        if step["n"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_em_md",
                                    "type": "function",
                                    "function": {
                                        "name": "em_write_text_file",
                                        "arguments": json.dumps(
                                            {
                                                "path": "dialog.md",
                                                "content": "# Antenna Notes\n\nSWR 1.12",
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Created `dialog.md`."}}]}

    res = run_copilot_turn(
        ep,
        [],
        "Create dialog.md",
        tool_schemas=OPENAI_TOOL_SCHEMAS,
        tool_executor=dispatch_tool,
        artifacts_dir=str(ws),
        interactive_tools=True,
        permission_policy={
            "workspace_write": "auto",
            "external_files": "deny",
            "local_network": "auto",
            "internet": "ask",
        },
        request_fn=fake_req,
    )
    assert not res.error
    assert (ws / "dialog.md").is_file()

    store = ThreadStore(tmp_path / "threads")
    panel = CopilotPanelWidget(
        palette=DARK_PALETTE,
        lang="en",
        thread_store=store,
        workspace_dir=str(tmp_path / "ai_ws"),
    )
    try:
        th = panel._current_thread
        assert th is not None
        th.title = "Yagi 20m Trade Study"
        th.messages = [
            {"role": "user", "content": "Create dialog.md"},
            *res.new_messages,
        ]
        store.save_thread(th)
        panel._render_thread()
        assert len(panel._chat_inner.findChildren(QFrame, "CopilotDownloadCard")) >= 1
        assert len(panel._chat_inner.findChildren(QPushButton, "CopilotReplySaveMdBtn")) >= 1

        md_out = panel.export_thread_markdown(dest_path=tmp_path / "yagi_chat.md")
        assert md_out is not None and md_out.is_file()
        assert "# Yagi 20m Trade Study" in md_out.read_text(encoding="utf-8")
        assert "# Yagi 20m Trade Study" in format_thread_markdown(th)

        pop = ThreadPickerPopup([th], th.id, pal=DARK_PALETTE, lang="en", parent=panel)
        try:
            got: list[str] = []
            pop.export_md_requested.connect(got.append)
            pop.open_thread_menu(th.id)
            pop._on_export_md(th.id)
            assert got == [th.id]
        finally:
            pop.close()
    finally:
        panel.close()


def test_copilot_trace_summary_clean_truncation():
    """Error summaries in _ToolStepWidget headers truncate cleanly on word boundaries."""
    pytest.importorskip("PySide6")
    from emfieldbench.ui.copilot_panel import _trace_summary

    long_err = (
        "geometry validation failed: two wire segments intersect near the feedpoint "
        "inside the dipole arm (minimum separation exceeded), which cannot be meshed."
    )
    s = _trace_summary({"ok": False, "error": long_err})
    assert len(s) <= 120
    assert s.endswith("…")
    assert not s.endswith("wh…")


def test_sanitize_openai_history_repairs_dangling_tool_messages() -> None:
    """Interrupted tool exchanges are closed cleanly before the next user turn."""
    from emfieldbench.ai.client import _sanitize_openai_history

    tc1 = {"id": "c1", "type": "function", "function": {"name": "em_solve", "arguments": "{}"}}
    tc2 = {"id": "c2", "type": "function", "function": {"name": "em_sweep", "arguments": "{}"}}
    raw = [
        {"role": "user", "content": "audit"},
        {"role": "assistant", "content": "checking", "tool_calls": [tc1, tc2]},
        {"role": "tool", "tool_call_id": "c1", "name": "em_solve", "content": '{"ok": true}'},
        # c2 missing AND no assistant reply before end-of-history!
    ]
    cleaned = _sanitize_openai_history(raw)
    roles = [m["role"] for m in cleaned]
    assert roles == ["user", "assistant", "tool", "tool", "assistant"]
    assert cleaned[3]["tool_call_id"] == "c2"
    assert "interrupted" in cleaned[4]["content"].lower()

    # Completed turn stays untouched
    valid = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [tc1]},
        {"role": "tool", "tool_call_id": "c1", "name": "em_solve", "content": '{"ok": true}'},
        {"role": "assistant", "content": "done"},
    ]
    assert _sanitize_openai_history(valid) == valid


def test_imported_mesh_reports_contiguous_feed_port_grouping(tmp_path: Path) -> None:
    """Biconical 12-edge ring bridge explicitly reports n_feed_edges=12, n_ports=1."""
    from emfieldbench.ai.tools_core import em_inspect_project, em_solve
    from emfieldbench.ai.tools_extended import em_import_cad_mesh

    mesh_obj = Path("examples/cad_meshes/biconical_3d_3000mhz_mm.obj")
    if not mesh_obj.is_file():
        pytest.skip("biconical example OBJ not present")
    out_p = tmp_path / "bic.emfb.json"
    imp = em_import_cad_mesh(mesh_path=str(mesh_obj), out_path=str(out_p), freq_hz=3e9, unit="mm")
    assert imp["ok"] is True

    insp = em_inspect_project(str(out_p))
    assert insp["ok"] is True
    ms = insp["document"]["antennas"][0]["surface"]["mesh_summary"]
    assert ms["n_feed_edges"] == 12
    assert ms["n_ports"] == 1
    assert "integral port" in ms["port_grouping"]

    sol = em_solve(str(out_p), freq_hz=3e9, include_farfield=False)
    assert sol["ok"] is True
    assert sol["mesh"]["n_sources"] == 1
    assert sol["mesh"]["n_ports"] == 1
    assert sol["mesh"]["n_feed_edges"] == 12


def test_mid_turn_auto_compaction_and_overflow_retry() -> None:
    """Mid-turn compaction triggers proactively AND recovers from HTTP 400 context overflow."""
    from emfieldbench.ai.client import CopilotClientError, run_copilot_turn
    from emfieldbench.ai.config import ModelEndpoint

    ep = ModelEndpoint(
        key="local/mid",
        provider_id="local",
        provider_name="Local",
        model_id="mid",
        model_name="Mid 8K",
        base_url="http://127.0.0.1:8080/v1",
        context_limit=8192,
    )
    prior = [
        {"role": "user", "content": "Prior turn: " + ("baseline dipole " * 120)},
        {"role": "assistant", "content": "Prior result: " + ("SWR=1.20 Zin=50 Ohm " * 120)},
    ]

    # 1. Proactive mid-turn compaction when server reports prompt > 80% on step 1
    seen_proactive: list[list[dict[str, Any]]] = []
    ev_proactive: list[dict[str, Any]] = []
    step_i = {"n": 0}

    def _req_proactive(ep_, msgs, **kw):
        seen_proactive.append(list(msgs))
        if any("--- TRANSCRIPT ---" in str(m.get("content") or "") for m in msgs):
            return {"choices": [{"message": {"role": "assistant", "content": "Prior summary."}}]}
        step_i["n"] += 1
        if step_i["n"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Running sweep",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "fake_sweep", "arguments": "{}"},
                                }
                            ],
                        }
                    }
                ],
                # Server reports 6800 / 8192 (83% > 80% threshold)
                "usage": {"prompt_tokens": 6800, "completion_tokens": 30, "total_tokens": 6830},
            }
        return {
            "choices": [{"message": {"role": "assistant", "content": "Optimized cleanly."}}],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 20, "total_tokens": 1220},
        }

    def _exec_big(_name: str, _args: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "points": [{"f": i, "r": 50.1234, "x": 0.1234} for i in range(60)]}

    t1 = run_copilot_turn(
        ep,
        prior,
        "Optimize antenna",
        tool_schemas=[],
        tool_executor=_exec_big,
        auto_compact=True,
        compact_threshold=0.80,
        on_event=ev_proactive.append,
        request_fn=_req_proactive,
    )
    assert t1.error is None
    assert t1.final_text == "Optimized cleanly."
    assert t1.compacted_history is not None
    assert t1.compaction_summary is not None and t1.compaction_summary.get("mid_turn") is True
    assert any(e.get("type") == "compacted" for e in ev_proactive)
    # Wire payload never has two adjacent user messages after compaction
    final_wire_roles = [m["role"] for m in seen_proactive[-1]]
    assert not any(
        a == "user" and b == "user"
        for a, b in zip(final_wire_roles, final_wire_roles[1:], strict=False)
    )

    # 2. Reactive HTTP 400 overflow fallback compacts deterministically and retries
    overflow_hits = {"n": 0}
    calls_reactive = {"n": 0}

    def _req_overflow(ep_, msgs, **kw):
        calls_reactive["n"] += 1
        if calls_reactive["n"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_ov",
                                    "type": "function",
                                    "function": {"name": "fake_sweep", "arguments": "{}"},
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 2000, "completion_tokens": 20, "total_tokens": 2020},
            }
        if overflow_hits["n"] == 0:
            overflow_hits["n"] += 1
            raise CopilotClientError(
                'HTTP 400: {"error": {"message": "request exceeds the context window: '
                'prompt (268137 tokens) leaves no room to answer in the context (262144)"}}'
            )
        return {
            "choices": [{"message": {"role": "assistant", "content": "Recovered from overflow!"}}],
            "usage": {"prompt_tokens": 1400, "completion_tokens": 25, "total_tokens": 1425},
        }

    t2 = run_copilot_turn(
        ep,
        prior,
        "Run dense sweep",
        tool_schemas=[],
        tool_executor=_exec_big,
        auto_compact=True,
        compact_threshold=0.95,
        request_fn=_req_overflow,
    )
    assert t2.error is None
    assert t2.final_text == "Recovered from overflow!"
    assert t2.compacted_history is not None
    assert overflow_hits["n"] == 1


def test_em_optimize_3d_surfaces_and_imported_cad_mesh(tmp_path: Path) -> None:
    """Unified em_optimize supports Global->Local optimization on CAD meshes & 3D templates."""
    from emfieldbench.ai.tools_core import em_build_template, em_optimize
    from emfieldbench.ai.tools_extended import em_import_cad_mesh, em_set_limits

    # 1. Imported CAD mesh (biconical 3 GHz with 5 band-edge limits)
    mesh_obj = Path("examples/cad_meshes/biconical_3d_3000mhz_mm.obj")
    if mesh_obj.is_file():
        p_in = tmp_path / "bic_in.emfb.json"
        p_out = tmp_path / "bic_opt.emfb.json"
        assert (
            em_import_cad_mesh(
                mesh_path=str(mesh_obj), out_path=str(p_in), freq_hz=3.0e9, unit="mm"
            )["ok"]
            is True
        )
        assert (
            em_set_limits(
                project_path=str(p_in),
                rules=[
                    {
                        "id": "swr",
                        "metric": "swr",
                        "op": "<=",
                        "threshold": 2.0,
                        "f_min_hz": 2.9e9,
                        "f_max_hz": 3.1e9,
                    },
                    {
                        "id": "gain",
                        "metric": "gain_dbi",
                        "op": ">=",
                        "threshold": 0.0,
                        "f_min_hz": 2.9e9,
                        "f_max_hz": 3.1e9,
                    },
                    {
                        "id": "r",
                        "metric": "r_ohm",
                        "op": "<=",
                        "threshold": 75.0,
                        "f_min_hz": 2.9e9,
                        "f_max_hz": 3.1e9,
                    },
                    {
                        "id": "x_hi",
                        "metric": "x_ohm",
                        "op": "<=",
                        "threshold": 10.0,
                        "f_min_hz": 2.9e9,
                        "f_max_hz": 3.1e9,
                    },
                    {
                        "id": "x_lo",
                        "metric": "x_ohm",
                        "op": ">=",
                        "threshold": -10.0,
                        "f_min_hz": 2.9e9,
                        "f_max_hz": 3.1e9,
                    },
                ],
            )["ok"]
            is True
        )
        res = em_optimize(
            project_path=str(p_in),
            params=[
                {"name": "scale_xy", "lo": 0.15, "hi": 1.45},
                {"name": "scale_z", "lo": 0.45, "hi": 1.15},
            ],
            out_path=str(p_out),
            freq_hz=3.0e9,
            objective="swr_gain",
            max_evals=45,
        )
        assert res["ok"] is True, res
        assert p_out.is_file()
        assert res["final_swr"] < 1.35
        assert res["max_gain_dbi"] > 1.75
        assert res["max_gain_dir_deg"]["zenith"] == 90.0
        assert res["resonance_branch"] == "series (dX/df > 0)"
        assert res["limits"]["passed"] is True
        assert len(res["top_candidates"]) >= 2

        # Guarded refusal on bogus param name
        bad = em_optimize(
            project_path=str(p_in),
            params=[{"name": "patch_l_m", "lo": 0.04, "hi": 0.06}],
            out_path=str(tmp_path / "bad.emfb.json"),
        )
        assert bad["ok"] is False
        assert "scale_xy" in bad["error"]

    # 2. Parametric 3D surface (detuned patch_ground -> resonant matched)
    p_pat = tmp_path / "pat_in.emfb.json"
    p_pat_out = tmp_path / "pat_opt.emfb.json"
    assert (
        em_build_template(
            template="patch_ground",
            out_path=str(p_pat),
            freq_hz=2.45e9,
            options={"patch_l_m": 0.050, "feed_offset_frac": 0.35, "nx_patch": 10, "ny_patch": 10},
        )["ok"]
        is True
    )
    res_p = em_optimize(
        project_path=str(p_pat),
        params=[
            {"name": "patch_l_m", "lo": 0.048, "hi": 0.065},
            {"name": "feed_offset_frac", "lo": 0.05, "hi": 0.40},
        ],
        out_path=str(p_pat_out),
        freq_hz=2.45e9,
        objective="swr_gain",
        max_evals=30,
    )
    assert res_p["ok"] is True, res_p
    assert p_pat_out.is_file()
    assert res_p["final_swr"] < 1.35
    assert res_p["max_gain_dbi"] > 8.5


def test_em_open_project_triggers_copilot_mutation_and_chart_refresh(tmp_path: Path) -> None:
    """em_open_project emits document_mutated + turn_completed(True) so charts auto-solve."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ai.config import ThreadStore
    from emfieldbench.ai.tools_core import em_build_template
    from emfieldbench.ui.copilot_panel import CopilotPanelWidget

    app = QApplication.instance() or QApplication([])
    assert app is not None

    proj_file = tmp_path / "loaded_candidate.emfb.json"
    assert em_build_template(template="dipole", out_path=str(proj_file), freq_hz=144.2e6)["ok"]

    store = ThreadStore(tmp_path / "threads")
    panel = CopilotPanelWidget(
        thread_store=store,
        workspace_dir=str(tmp_path / "ai_ws"),
    )
    try:
        mutated: list[tuple[str, str]] = []
        completed: list[bool] = []
        panel.document_mutated.connect(lambda p, d: mutated.append((p, d)))
        panel.turn_completed.connect(completed.append)

        panel._on_event(
            {
                "type": "tool_result",
                "name": "em_open_project",
                "ok": True,
                "result": {
                    "ok": True,
                    "source_path": str(proj_file),
                    "path": str(tmp_path / "ai_ws" / "active_project.emfb.json"),
                },
            }
        )
        assert mutated == [(str(proj_file), "AI Copilot: em_open_project")]
        assert panel._turn_mutated is True
        panel._on_turn_finished(None)
        assert completed == [True]

        # Deleting a high-token thread immediately resets the context-usage meter
        th = panel._current_thread
        assert th is not None
        th.messages = [{"role": "user", "content": "x" * 20000}]
        th.last_prompt_tokens = 120000
        store.save_thread(th)
        panel._sync_context_usage_ui()
        assert "120k" in panel.btn_context_usage.text()
        panel._on_delete_thread_by_id(th.id)
        assert "120k" not in panel.btn_context_usage.text()
        assert panel.current_context_usage().chat_tokens == 0

        # Mid-turn compaction badge stays INSIDE _live_trace_group chronologically
        panel._on_event({"type": "tool_call", "name": "em_solve", "arguments": {}})
        panel._on_event(
            {
                "type": "tool_result",
                "name": "em_solve",
                "ok": True,
                "result": {"ok": True, "swr": 1.2, "zin_ohm": {"re": 50.0, "im": 0.0}},
            }
        )
        assert panel._live_trace_group is not None
        steps_before = panel._live_trace_group._body_lay.count()
        chat_cards_before = panel._chat_layout.count()
        panel._on_event(
            {
                "type": "compacted",
                "before_tokens": 213000,
                "after_tokens": 24000,
                "summarized_count": 120,
            }
        )
        assert panel._live_trace_group._body_lay.count() == steps_before + 1
        assert panel._chat_layout.count() == chat_cards_before

        # Mid-turn permission card stays chronologically INSIDE _live_trace_group (and expands it)
        panel._live_trace_group.set_expanded(False)
        assert panel._live_trace_group._expanded is False
        panel._on_permission_requested(
            {
                "scope": "external_files",
                "target": "/tmp/outside_folder",
                "detail": "Read external file (em_list_folder)",
            }
        )
        assert panel._live_trace_group._expanded is True
        assert panel._live_trace_group._body_lay.count() == steps_before + 2
        assert panel._chat_layout.count() == chat_cards_before
        perm_card = panel._active_perm_card
        assert perm_card is not None
        assert panel._live_trace_group._body_lay.itemAt(steps_before + 1).widget() is perm_card
        # Subsequent tool step appears BELOW the permission card chronologically
        panel._on_event(
            {
                "type": "tool_result",
                "name": "em_list_folder",
                "ok": True,
                "result": {"ok": True, "entries": []},
            }
        )
        assert panel._live_trace_group._body_lay.count() == steps_before + 3
        assert panel._live_trace_group._body_lay.itemAt(steps_before + 1).widget() is perm_card
        assert panel._chat_layout.count() == chat_cards_before
    finally:
        panel.close()


def test_em_check_limits_handles_single_frequency_pin_rules(tmp_path: Path) -> None:
    """em_check_limits samples single-frequency pin rules (f_min_hz == f_max_hz != f0)."""
    from emfieldbench.ai.tools_core import em_build_template, em_check_limits
    from emfieldbench.ai.tools_extended import em_set_limits

    p = tmp_path / "pin_rules.emfb.json"
    assert em_build_template(template="dipole", out_path=str(p), freq_hz=144.2e6)["ok"]
    assert em_set_limits(
        project_path=str(p),
        rules=[
            {
                "id": "swr_low_edge",
                "metric": "swr",
                "op": "<=",
                "threshold": 5.0,
                "f_min_hz": 140.0e6,
                "f_max_hz": 140.0e6,
            },
            {
                "id": "swr_high_edge",
                "metric": "swr",
                "op": "<=",
                "threshold": 5.0,
                "f_min_hz": 148.0e6,
                "f_max_hz": 148.0e6,
            },
        ],
    )["ok"]
    chk = em_check_limits(str(p), freq_hz=144.2e6)
    assert chk["ok"] is True, chk
    assert chk["n_rules"] == 2
    assert chk["n_freq_points"] == 3


def test_vivaldi_tsa_mouth_clamp_warnings_and_single_element_expansion(
    tmp_path: Path,
) -> None:
    """Single-element Vivaldi honors mouth_w_m; multi-element surfaces explicit clamp warnings."""
    from emfieldbench.ai.guides import (
        ANTENNA_METHODOLOGY_INSTRUCTIONS,
        render_methodology_guide,
    )
    from emfieldbench.ai.tools_core import (
        em_build_template,
        em_inspect_project,
        em_solve,
        em_update_geometry,
    )
    from emfieldbench.ai.tools_extended import em_edit_antenna

    # 1. Single element (n_elements=1): mouth_w_m=60 mm vs 120 mm must actually change mesh & SWR
    p60 = tmp_path / "v1_w60.emfb.json"
    p120 = tmp_path / "v1_w120.emfb.json"
    b60 = em_build_template(
        template="vivaldi_tsa",
        out_path=str(p60),
        freq_hz=5.8e9,
        options={
            "n_elements": 1,
            "pitch_m": 0.025,
            "mouth_w_m": 0.060,
            "flare_len_m": 0.070,
            "n_axial": 6,
            "n_fin": 2,
        },
    )
    b120 = em_build_template(
        template="vivaldi_tsa",
        out_path=str(p120),
        freq_hz=5.8e9,
        options={
            "n_elements": 1,
            "pitch_m": 0.025,
            "mouth_w_m": 0.120,
            "flare_len_m": 0.070,
            "n_axial": 6,
            "n_fin": 2,
        },
    )
    assert b60["ok"] and b120["ok"]
    assert any("pitch_m" in w for w in b60.get("warnings", []))
    s60 = em_solve(str(p60), freq_hz=5.8e9, include_farfield=False)
    s120 = em_solve(str(p120), freq_hz=5.8e9, include_farfield=False)
    assert s60["ok"] and s120["ok"]
    assert abs(float(s60["swr"]) - float(s120["swr"])) > 1e-3

    # 2. Multi-element (n_elements=4): mouth_w_m > 0.94*pitch_m clamps safely AND reports warnings
    p4 = tmp_path / "v4_clamped.emfb.json"
    b4 = em_build_template(
        template="vivaldi_tsa",
        out_path=str(p4),
        freq_hz=6.0e9,
        options={
            "n_elements": 4,
            "pitch_m": 0.024,
            "mouth_w_m": 0.060,
            "n_axial": 6,
            "n_fin": 2,
        },
    )
    assert b4["ok"] is True
    assert any("mouth_w_m" in w and "pitch_m" in w for w in b4.get("warnings", []))

    insp = em_inspect_project(str(p4))
    assert insp["ok"] is True
    assert any("mouth_w_m" in w for w in insp["check"]["warnings"])
    eff = insp["document"]["antennas"][0]["surface"]["effective_params"]
    assert abs(eff["mouth_w_m"] - 0.94 * 0.024) < 1e-6

    upd = em_update_geometry(
        str(p4),
        surface={"params": {"mouth_w_m": 0.080}},
    )
    assert upd["ok"] is True
    assert any("mouth_w_m" in w for w in upd.get("warnings", []))

    edt = em_edit_antenna(
        str(p4),
        action="update_surface_params",
        params={"mouth_w_m": 0.070},
    )
    assert edt["ok"] is True
    assert any("mouth_w_m" in w for w in edt.get("warnings", []))

    # 3. Guides encode loaded-geometry fidelity, end-fire checks, and clamp awareness
    assert "Stay faithful to the loaded geometry" in ANTENNA_METHODOLOGY_INSTRUCTIONS
    assert "back_len_m" in ANTENNA_METHODOLOGY_INSTRUCTIONS
    assert "find_edges" in ANTENNA_METHODOLOGY_INSTRUCTIONS
    assert "effective_params" in render_methodology_guide()


def test_em_inspect_project_find_edges_locates_cad_throats(tmp_path: Path) -> None:
    """em_inspect_project reports active_feeds and find_edges locates all 4 Vivaldi throats."""
    from emfieldbench.ai.tools_core import em_inspect_project
    from emfieldbench.ai.tools_extended import em_import_cad_mesh

    repo_root = Path(__file__).resolve().parents[1]
    vivaldi_stl = repo_root / "examples" / "cad_meshes" / "vivaldi_5800mhz_mm.stl"
    out_p = tmp_path / "vivaldi_imp.emfb.json"
    imp = em_import_cad_mesh(
        mesh_path=str(vivaldi_stl),
        out_path=str(out_p),
        unit="mm",
        freq_hz=5.8e9,
    )
    assert imp["ok"] is True, imp

    insp = em_inspect_project(
        str(out_p),
        find_edges={"bridge_only": True, "axis": "x", "top_k": 12},
    )
    assert insp["ok"] is True, insp
    ms = insp["document"]["antennas"][0]["surface"]["mesh_summary"]
    assert ms["active_feeds"] and ms["active_feeds"][0]["boundary_endpoints"] == 0
    assert "voltage_v" in ms["active_feeds"][0] and "phase_deg" in ms["active_feeds"][0]
    found_ids = {row["edge_idx"] for row in insp["matched_edges"]}
    # All 4 slot throat centerlines (edges 123, 248, 373, 487) are found in one call
    assert {123, 248, 373, 487}.issubset(found_ids)
    assert insp["n_total_rwg_edges"] == 489

    # em_update_geometry accepts canonical voltage_v/phase_deg and normalizes v_re/v_im
    from emfieldbench.ai.tools_core import em_update_geometry

    u_ok = em_update_geometry(
        str(out_p),
        surface={"feeds": [{"edge_idx": 123, "v_re": 0.0, "v_im": 1.0}]},
    )
    assert u_ok["ok"] is True, u_ok
    insp_f = em_inspect_project(str(out_p))
    af0 = insp_f["document"]["antennas"][0]["surface"]["mesh_summary"]["active_feeds"][0]
    assert af0["edge_idx"] == 123
    assert abs(af0["voltage_v"] - 1.0) < 1e-6
    assert abs(af0["phase_deg"] - 90.0) < 1e-6

    # em_align works natively on multi-feed imported_mesh CAD arrays
    from emfieldbench.ai.tools_extended import em_align

    assert em_update_geometry(
        str(out_p),
        surface={
            "feeds": [
                {"edge_idx": ei, "voltage_v": 1.0, "phase_deg": 0.0}
                for ei in (123, 248, 373, 487)
            ]
        },
    )["ok"]
    aligned_p = tmp_path / "vivaldi_aligned.emfb.json"
    al = em_align(
        str(out_p),
        weights="1@0deg,1@45deg,1@90deg,1@135deg",
        freq_hz=5.8e9,
        apply_out_path=str(aligned_p),
    )
    assert al["ok"] is True, al
    assert al["n_ports"] == 4
    assert al["swr"] is not None and al["max_gain_dbi"] is not None
    assert aligned_p.is_file()
    assert [f["phase_deg"] for f in al["applied_feeds"]] == [0.0, 45.0, 90.0, 135.0]

    # Zero-weight ports are treated as passive shorted bridges (leaving driven center elements)
    al_zero = em_align(
        str(out_p),
        weights="0@0deg,1@0deg,1@0deg,0@0deg",
        freq_hz=5.8e9,
    )
    assert al_zero["ok"] is True, al_zero
    assert al_zero["n_ports"] == 2
    assert [f["edge_idx"] for f in al_zero["applied_feeds"]] == [248, 373]
    assert al_zero["disabled_feed_edges"] == [123, 487]

    # Committed revisions must omit bulky embedded model_snapshot payloads
    from emfieldbench.ai.tools_core import em_rev_branch, em_rev_commit

    assert em_rev_branch(str(out_p), "rev_test")["ok"] is True
    assert em_rev_commit(str(out_p), "c1")["ok"] is True
    assert em_rev_commit(str(out_p), "c2")["ok"] is True
    assert em_rev_commit(str(out_p), "c3")["ok"] is True
    insp_rev = em_inspect_project(str(out_p))
    assert insp_rev["ok"] is True
    revs = insp_rev["document"]["revisions"]
    assert len(revs) == 3
    for rv in revs.values():
        assert "model_snapshot" not in rv
        assert rv.get("snapshot_omitted") is True
    assert len(json.dumps(insp_rev)) < 4500


def test_copilot_finish_reason_length_triggers_mid_turn_compaction_retry() -> None:
    """When fit-max-tokens truncates near 100% context (finish_reason='length'),
    run_copilot_turn compacts mid-turn and retries instead of saving a cut-off sentence."""
    from emfieldbench.ai.client import run_copilot_turn
    from emfieldbench.ai.config import ModelEndpoint

    ep = ModelEndpoint(
        key="local/nano-128",
        provider_id="local",
        provider_name="RTX 4090",
        model_id="nano-128",
        model_name="Nano 128K",
        base_url="http://127.0.0.1:8089/v1",
        api_key="k",
        context_limit=16_000,
    )
    calls: list[int] = []

    def fake_req(_ep, msgs, **_kw):
        calls.append(len(msgs))
        if len(calls) == 1:
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "Inspecting project.",
                            "tool_calls": [
                                {
                                    "id": "tc1",
                                    "type": "function",
                                    "function": {"name": "em_inspect_project", "arguments": "{}"},
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 4000, "completion_tokens": 40, "total_tokens": 4040},
            }
        if len(calls) == 2:
            return {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {
                            "role": "assistant",
                            "content": "I am making one final",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 15920, "completion_tokens": 80, "total_tokens": 16000},
            }
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "Completed full verified summary after compaction.",
                    },
                }
            ],
            "usage": {"prompt_tokens": 3500, "completion_tokens": 90, "total_tokens": 3590},
        }

    events: list[dict[str, Any]] = []
    res = run_copilot_turn(
        ep,
        [
            {"role": "user", "content": "earlier turn " + ("x" * 1200)},
            {"role": "assistant", "content": "earlier answer " + ("y" * 1200)},
        ],
        "continue and finish",
        tool_schemas=[],
        tool_executor=lambda _n, _a: {"ok": True, "blob": "z" * 12000},
        auto_compact=True,
        on_event=events.append,
        request_fn=fake_req,
    )
    assert res.error is None
    assert len(calls) == 3
    assert res.final_text == "Completed full verified summary after compaction."
    assert any(ev.get("type") == "compacted" for ev in events)
    assert not any(
        m.get("role") == "assistant" and m.get("content") == "I am making one final"
        for m in res.new_messages
    )


def test_mcp_25d_mom_pmchwt_and_validation_gates_roundtrip(tmp_path: Path):
    """End-to-end MCP verification of AFB-14 Validation Gates & AFB-15 Dielectric MoM:
    - Live MCP server exposes new tools, resource (`emfieldbench://guides/dielectrics_and_trust`),
      and prompts (`design_substrate_patch`, `verify_and_audit`);
    - `em_list_materials` + `em_build_template(..., substrate_material=...)` +
      `em_solve` / `em_sweep` / `em_edit_antenna('set_substrate', ...)` auto-route
      to `multilayer_25d_mom` and `pmchwt_rwg`;
    - `em_validity_audit`, `em_verify_mesh(..., apply_out_path=...)`,
      `em_hardware_benchmarks`, and `em_mie_rcs(..., compare_pmchwt=True)` all work
      and return strict JSON-safe payloads.
    """
    anyio = pytest.importorskip("anyio")
    pytest.importorskip("mcp")

    from emfieldbench.ai.commands import expand_workflow_command, parse_slash_command

    # 1. MCP server exposes new tools, guide resource, and prompts
    srv = create_mcp_server(include_extended=True)
    instructions = getattr(srv, "instructions", "") or ""
    assert "multilayer_25d_mom" in instructions
    assert "em_validity_audit" in instructions
    assert "em_verify_mesh" in instructions
    assert "em_hardware_benchmarks" in instructions
    assert "emfieldbench://guides/dielectrics_and_trust" in instructions

    async def _check_mcp_surface():
        tools = await srv.list_tools()
        resources = await srv.list_resources()
        prompts = await srv.list_prompts()
        raw_guide = await srv.read_resource("emfieldbench://guides/dielectrics_and_trust")
        if isinstance(raw_guide, list):
            guide_txt = "\n".join(
                str(getattr(c, "content", getattr(c, "text", c))) for c in raw_guide
            )
        else:
            guide_txt = str(raw_guide)
        p_sub = await srv.get_prompt(
            "design_substrate_patch",
            {"freq_hz": "2450000000", "material": "rogers_rt5880", "thickness_mm": "1.575"},
        )
        p_ver = await srv.get_prompt(
            "verify_and_audit",
            {"project_path": "demo.emfb.json", "refinement_factor": "1.4"},
        )
        return tools, resources, prompts, guide_txt, p_sub, p_ver

    tools, resources, prompts, guide_txt, p_sub, p_ver = anyio.run(_check_mcp_surface)
    tool_names = {t.name for t in tools}
    for req_t in (
        "em_list_materials",
        "em_verify_mesh",
        "em_validity_audit",
        "em_hardware_benchmarks",
        "em_mie_rcs",
    ):
        assert req_t in tool_names
    assert "emfieldbench://guides/dielectrics_and_trust" in {str(r.uri) for r in resources}
    assert {"design_substrate_patch", "verify_and_audit"} <= {p.name for p in prompts}
    assert "multilayer_25d_mom" in guide_txt and "em_hardware_benchmarks" in guide_txt
    assert "rogers_rt5880" in str(p_sub)
    assert "em_validity_audit" in str(p_ver)

    # Slash commands /substrate and /verify expand cleanly
    spec_sub, _, _ = parse_slash_command("/substrate fr4")
    assert spec_sub is not None and spec_sub.name == "substrate"
    assert "fr4" in expand_workflow_command(spec_sub, "fr4", active_freq_hz=5.8e9)
    spec_ver, _, _ = parse_slash_command("/verify benchmarks")
    assert spec_ver is not None and spec_ver.name == "verify"
    assert "em_hardware_benchmarks" in expand_workflow_command(
        spec_ver, "benchmarks", active_project_path="demo.emfb.json"
    )

    # 2. Material library & catalog discovery
    mats_all = dispatch_tool("em_list_materials", {})
    assert mats_all["ok"] is True and mats_all["count"] >= 8
    mats_rog = dispatch_tool("em_list_materials", {"query": "rogers"})
    assert mats_rog["ok"] is True and any(
        m["key"] == "rogers_rt5880" for m in mats_rog["materials"]
    )
    cat_mat = dispatch_tool("em_list_catalog", {"kind": "materials", "query": "fr4"})
    assert cat_mat["ok"] is True and any(
        m["key"] == "fr4_standard" for m in cat_mat["materials"]
    )
    assert any(m["key"] == "fr4_high_freq" for m in cat_mat["materials"])
    assert "dielectric_tools" in cat_mat

    # 3. 2.5D MoM substrate patch: build -> solve -> sweep -> set_substrate -> audit -> verify_mesh
    p_rog = tmp_path / "rogers_mcp.emfb.json"
    b_rog = dispatch_tool(
        "em_build_template",
        {
            "template": "patch_inset_substrate",
            "out_path": str(p_rog),
            "freq_hz": 2.45e9,
            "options": {
                "substrate_material": "rogers_rt5880",
                "substrate_h_mm": 1.575,
                "patch_l_m": 0.04062,
                "patch_w_m": 0.0484,
                "inset_depth_m": 0.0118,
                "nx_patch": 10,
                "ny_patch": 6,
            },
        },
    )
    assert b_rog["ok"] is True, b_rog
    s_rog = dispatch_tool("em_solve", {"project_path": str(p_rog), "include_farfield": True})
    assert s_rog["ok"] is True, s_rog
    assert s_rog["provenance"]["backend"] == "multilayer_25d_mom"
    assert s_rog["substrate"]["material"] == "rogers_rt5880"
    assert s_rog["substrate"]["eps_r"] == pytest.approx(2.20)
    assert s_rog["validity_status"] in ("trusted", "caution")
    json.dumps(s_rog, allow_nan=False)

    sw_rog = dispatch_tool(
        "em_sweep",
        {"project_path": str(p_rog), "f_start_hz": 2.40e9, "f_stop_hz": 2.50e9, "n_points": 3},
    )
    assert sw_rog["ok"] is True, sw_rog
    assert sw_rog["backend"] == "multilayer_25d_mom"

    # Switch substrate via em_edit_antenna('set_substrate') -> syncs thickness & material
    p_fr4 = tmp_path / "fr4_mcp.emfb.json"
    ed_sub = dispatch_tool(
        "em_edit_antenna",
        {
            "project_path": str(p_rog),
            "action": "set_substrate",
            "params": {"material": "fr4_high_freq"},
            "out_path": str(p_fr4),
        },
    )
    assert ed_sub["ok"] is True, ed_sub
    d_fr4 = load_project(p_fr4)
    assert d_fr4.primary_surface is not None and d_fr4.primary_surface.substrate is not None
    assert d_fr4.primary_surface.substrate.material == "fr4_high_freq"
    # Auto-filled default thickness 0.800 mm for fr4_high_freq
    assert d_fr4.primary_surface.params["height_m"] == pytest.approx(0.0008, abs=1e-7)

    # Validation gate 1: fast em_validity_audit
    va_res = dispatch_tool("em_validity_audit", {"project_path": str(p_rog), "run_solve": True})
    assert va_res["ok"] is True, va_res
    assert va_res["status"] in ("trusted", "caution")
    assert va_res["solve"]["backend"] == "multilayer_25d_mom"
    json.dumps(va_res, allow_nan=False)

    # Validation gate 2: em_verify_mesh with apply_out_path
    p_ref = tmp_path / "rogers_refined.emfb.json"
    vm_res = dispatch_tool(
        "em_verify_mesh",
        {"project_path": str(p_rog), "factor": 1.4, "apply_out_path": str(p_ref)},
    )
    assert vm_res["ok"] is True, vm_res
    assert vm_res["verdict"] in ("converged", "marginal", "not_converged")
    assert p_ref.exists()
    assert vm_res["applied_path"] == str(p_ref)
    assert vm_res["refined_model_hash"] == document_model_hash(load_project(p_ref))

    # 4. 3D PMCHWT DRA auto-routing + Mie RCS cross-check
    p_dra = tmp_path / "dra_mcp.emfb.json"
    lp_dra = dispatch_tool(
        "em_load_preset", {"preset_key": "alumina_dra_3500", "out_path": str(p_dra)}
    )
    assert lp_dra["ok"]
    s_dra = dispatch_tool("em_solve", {"project_path": str(p_dra), "include_farfield": True})
    assert s_dra["ok"] is True, s_dra
    assert s_dra["provenance"]["backend"] == "pmchwt_rwg"
    assert s_dra["swr"] < 1.35

    mie_res = dispatch_tool(
        "em_mie_rcs",
        {"radius_m": 0.015, "freq_hz": 3.0e9, "eps_r": 4.0, "compare_pmchwt": True, "subdiv": 1},
    )
    assert mie_res["ok"] is True, mie_res
    assert abs(mie_res["delta_monostatic_db"]) < 1.0
    assert abs(mie_res["delta_forward_db"]) < 1.0
    json.dumps(mie_res, allow_nan=False)

    # 5. Validation gate 3: em_hardware_benchmarks (AFB-15 dielectric cards + AFB-16 refusal)
    hw_res = dispatch_tool(
        "em_hardware_benchmarks",
        {
            "card_ids": ["hw-007", "hw-008", "hw-009"],
            "include_cross_solver": True,
        },
    )
    assert hw_res["ok"] is True, hw_res
    assert hw_res["n_cards"] == 3
    assert hw_res["n_pass"] == 2
    assert hw_res["n_fail"] == 0
    assert hw_res["n_refused"] == 1
    assert hw_res["all_passed"] is True
    assert "hw-008-rogers-patch-substrate-ref" in hw_res["markdown_table"]
    json.dumps(hw_res, allow_nan=False)













