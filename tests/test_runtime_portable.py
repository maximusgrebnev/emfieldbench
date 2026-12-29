"""Tests for portable frozen runtime helpers (emfieldbench.runtime)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from emfieldbench import runtime
from emfieldbench.settings import default_settings_path


def test_non_frozen_uses_native_paths(monkeypatch, tmp_path):
    monkeypatch.delenv("EMFIELDBENCH_PORTABLE", raising=False)
    monkeypatch.delenv("EMFIELDBENCH_DATA_DIR", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    (tmp_path / runtime.PORTABLE_DIR_NAME).mkdir()
    assert runtime.is_frozen() is False
    assert runtime.is_portable_mode(tmp_path) is False
    assert runtime.portable_data_dir(tmp_path) is None
    assert runtime.configure_portable_environment(tmp_path) is None


def test_portable_env_override_and_disable(monkeypatch, tmp_path):
    monkeypatch.delenv("EMFIELDBENCH_DATA_DIR", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("APPIMAGE", raising=False)
    monkeypatch.delenv("APPDIR", raising=False)

    monkeypatch.setenv("EMFIELDBENCH_PORTABLE", "1")
    data_dir = runtime.configure_portable_environment(tmp_path)
    assert data_dir == tmp_path / runtime.PORTABLE_DIR_NAME
    assert (data_dir / "config").is_dir()
    assert (data_dir / "mplconfig").is_dir()
    assert default_settings_path() == (
        data_dir / "config" / "emfieldbench" / "settings.json"
    )

    monkeypatch.setenv("EMFIELDBENCH_PORTABLE", "0")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert runtime.is_portable_mode(tmp_path) is False


def test_frozen_windows_onefile_auto_portable_without_existing_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("EMFIELDBENCH_PORTABLE", raising=False)
    monkeypatch.delenv("EMFIELDBENCH_DATA_DIR", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    fake_exe = tmp_path / "EMFieldBench.exe"
    fake_exe.write_bytes(b"")
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    expected = tmp_path.resolve() / runtime.PORTABLE_DIR_NAME
    assert not expected.exists()
    assert runtime.is_frozen() is True
    assert runtime.is_portable_mode() is True
    assert runtime.configure_portable_environment() == expected
    assert (expected / "config").is_dir()
    assert (expected / "mplconfig").is_dir()
    assert default_settings_path() == expected / "config" / "emfieldbench" / "settings.json"


def test_readonly_portable_dir_falls_back_to_os_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("EMFIELDBENCH_PORTABLE", raising=False)
    monkeypatch.delenv("EMFIELDBENCH_DATA_DIR", raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    fake_local = tmp_path / "LocalAppData"
    monkeypatch.setenv("LOCALAPPDATA", str(fake_local))
    monkeypatch.setattr(runtime, "_dir_is_writable", lambda _d: False)

    assert runtime.portable_data_dir(tmp_path / "readonly") == fake_local / "EMFieldBench"


def test_explicit_data_dir_override(monkeypatch, tmp_path):
    custom = tmp_path / "custom_data"
    monkeypatch.setenv("EMFIELDBENCH_DATA_DIR", str(custom))
    monkeypatch.setenv("EMFIELDBENCH_PORTABLE", "0")
    assert runtime.portable_data_dir(tmp_path) == custom.resolve()


def test_macos_app_bundle_stays_native_and_sets_mpl_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("EMFIELDBENCH_PORTABLE", "1")
    monkeypatch.delenv("EMFIELDBENCH_DATA_DIR", raising=False)
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))

    bundle_macos = tmp_path / "EMFieldBench.app" / "Contents" / "MacOS"
    bundle_macos.mkdir(parents=True)
    assert runtime.is_macos_app_bundle(bundle_macos) is True
    assert runtime.is_portable_mode(bundle_macos) is False
    assert runtime.portable_data_dir(bundle_macos) is None
    assert runtime.configure_portable_environment(bundle_macos) is None
    expected_mpl = fake_home / "Library" / "Caches" / "EMFieldBench" / "mplconfig"
    assert Path(os.environ["MPLCONFIGDIR"]) == expected_mpl
    assert expected_mpl.is_dir()


def test_linux_appimage_stays_native_and_sets_mpl_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("EMFIELDBENCH_PORTABLE", "1")
    monkeypatch.delenv("EMFIELDBENCH_DATA_DIR", raising=False)
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("APPIMAGE", "/tmp/EMFieldBench.AppImage")
    cache_home = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))

    assert runtime.is_linux_appimage() is True
    assert runtime.is_portable_mode(tmp_path) is False
    assert runtime.configure_portable_environment(tmp_path) is None
    expected_mpl = cache_home / "emfieldbench" / "mplconfig"
    assert Path(os.environ["MPLCONFIGDIR"]) == expected_mpl
    assert expected_mpl.is_dir()


def test_ui_assets_dir_prefers_meipass(monkeypatch, tmp_path):
    frozen_assets = tmp_path / "emfieldbench" / "ui" / "assets"
    frozen_assets.mkdir(parents=True)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert runtime.ui_assets_dir() == frozen_assets

    flat_root = tmp_path / "flat_mei"
    flat_assets = flat_root / "assets"
    flat_assets.mkdir(parents=True)
    monkeypatch.setattr(sys, "_MEIPASS", str(flat_root), raising=False)
    assert runtime.ui_assets_dir() == flat_assets

    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    assert runtime.ui_assets_dir().name == "assets"
    assert runtime.ui_assets_dir().is_dir()


def test_ensure_utf8_stdio_reconfigures_legacy_stream(monkeypatch):
    calls: list[dict] = []

    class _LegacyStream:
        encoding = "cp1252"

        def reconfigure(self, **kwargs):
            calls.append(kwargs)

    class _Utf8Stream:
        encoding = "utf-8"

        def reconfigure(self, **_kwargs):
            raise AssertionError("UTF-8 stream should not be reconfigured")

    monkeypatch.setattr(sys, "stdout", _LegacyStream())
    monkeypatch.setattr(sys, "stderr", _Utf8Stream())
    runtime.ensure_utf8_stdio()
    assert calls == [{"encoding": "utf-8", "errors": "replace"}]


def test_portable_entrypoint_covers_all_cli_subcommands_including_mcp(capsys):
    """emfieldbench_entry.py dispatches every CLI subcommand (including mcp) without Qt."""
    import importlib.util

    from emfieldbench.cli import build_parser

    entry_path = Path(__file__).resolve().parents[1] / "packaging" / "emfieldbench_entry.py"
    spec = importlib.util.spec_from_file_location("emfieldbench_entry_mcp", entry_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    parser = build_parser()
    subcommands: set[str] = set()
    for action in parser._actions:
        if hasattr(action, "choices") and isinstance(action.choices, dict):
            subcommands.update(action.choices.keys())
    assert "mcp" in subcommands
    assert subcommands.issubset(mod._CLI_SUBCOMMANDS)

    rc = mod.main(["mcp", "--status"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "opencode" in out


def test_resolve_mcp_command_when_frozen_prefers_app_or_appimage(monkeypatch, tmp_path):
    """Frozen desktop builds resolve MCP command to the binary itself (or APPIMAGE)."""
    from emfieldbench.ai.config import resolve_mcp_command

    fake_bin = tmp_path / "EMFieldBench.app" / "Contents" / "MacOS" / "EMFieldBench"
    fake_bin.parent.mkdir(parents=True)
    fake_bin.write_bytes(b"")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_bin))
    monkeypatch.delenv("APPIMAGE", raising=False)

    assert resolve_mcp_command() == [str(fake_bin), "mcp"]

    fake_appimage = tmp_path / "EMFieldBench-v0.2.1-linux-x86_64.AppImage"
    fake_appimage.write_bytes(b"")
    monkeypatch.setenv("APPIMAGE", str(fake_appimage))
    assert resolve_mcp_command() == [str(fake_appimage), "mcp"]


def test_packaging_specs_bundle_mcp_runtime():
    """All three platform specs collect mcp, anyio backends, and jsonschema schemas."""
    root = Path(__file__).resolve().parents[1]
    for spec_name in (
        "emfieldbench_macos.spec",
        "emfieldbench_linux.spec",
        "emfieldbench_win_portable.spec",
    ):
        txt = (root / "packaging" / spec_name).read_text(encoding="utf-8")
        assert 'collect_submodules(\n        "mcp"' in txt
        assert "jsonschema_specifications" in txt
        assert "anyio._backends._asyncio" in txt

