"""M8 packaging smoke tests (PLAN M8 gate: 'packaging smoke tests').

Cheap layer (always): the console-script entry point is registered and
the ui package is importable metadata-wise.

Heavy layer (gated, runs in CI/dev with ANTFIELDBENCH_PACKAGING=1):
uv builds sdist+wheel, a FRESH venv installs the wheel, and the
INSTALLED console script runs headless CLI commands (solve, convert)
with the same exit-code contract as the dev tree. The venv install is
deliberately WITHOUT the gui extra — this proves the headless-core
rule at the packaging level: numpy+scipy+matplotlib only, and the
GUI modules merely exist in the wheel (contents check), never get
imported.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / "benchmarks/bakeoffs/decks/free_u41.afb.json"


def test_console_script_registered():
    eps = [e for e in importlib.metadata.entry_points(
        group="console_scripts") if e.name == "antfieldbench"]
    assert eps, "console script 'antfieldbench' must be registered"
    assert eps[0].value.startswith("antfieldbench.cli:")


@pytest.mark.skipif(
    os.environ.get("ANTFIELDBENCH_PACKAGING") != "1" or not shutil.which("uv"),
    reason="set ANTFIELDBENCH_PACKAGING=1 (and have uv) to run the "
           "full packaging smoke: build + fresh-venv install + CLI runs",
)
def test_build_install_run_headless(tmp_path):
    dist = tmp_path / "dist"
    r = subprocess.run(["uv", "build", "--out-dir", str(dist)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    wheels = list(dist.glob("*.whl"))
    sdists = list(dist.glob("*.tar.gz"))
    assert wheels and sdists

    # ui/ must be IN the wheel but only in the optional layer
    listing = subprocess.run([sys.executable, "-c",
                              "import zipfile,sys;"
                              "print('\\n'.join(zipfile.ZipFile(sys.argv[1]).namelist()))",
                              str(wheels[0])],
                             capture_output=True, text=True)
    names = listing.stdout.splitlines()
    assert any(n.endswith("ui/main_window.py") for n in names)

    venv = tmp_path / "venv"
    r = subprocess.run(["uv", "venv", str(venv)], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
    bin_dir = venv / ("Scripts" if os.name == "nt" else "bin")
    py = bin_dir / ("python.exe" if os.name == "nt" else "python")
    r = subprocess.run(["uv", "pip", "install", "--python", str(py),
                        str(wheels[0])], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

    exe = bin_dir / ("antfieldbench.exe" if os.name == "nt" else "antfieldbench")
    assert exe.is_file(), "console script must be installed"
    r = subprocess.run([str(exe), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "nearfield" in r.stdout

    r = subprocess.run([str(exe), "solve", str(DECK)], capture_output=True,
                       text=True)
    assert r.returncode == 0 and "Zin" in r.stdout

    out_maa = tmp_path / "rt.maa"
    r = subprocess.run([str(exe), "convert", str(DECK), str(out_maa)],
                       capture_output=True, text=True)
    assert r.returncode == 0 and out_maa.is_file()

    # headless rule at packaging level: PySide6 must NOT be installed
    r = subprocess.run([str(py), "-c", "import importlib.util as u;"
                                        "print(u.find_spec('PySide6') is not None)"],
                       capture_output=True, text=True)
    assert r.stdout.strip() == "False", "gui extra leaked into base install"


def test_gui_extra_declared():
    meta = importlib.metadata.metadata("antfieldbench")
    extras = meta.get_all("Provides-Extra") or []
    assert "gui" in extras
    assert "gpu" in extras
    reqs = meta.get_all("Requires-Dist") or []
    assert any("pyside6" in r.lower() for r in reqs
               if "extra ==" in r and "gui" in r)
    assert any("cupy-cuda12x" in r.lower() for r in reqs
               if "extra ==" in r and "gpu" in r)
    gui_eps = [e for e in importlib.metadata.entry_points(
        group="gui_scripts") if e.name == "antfieldbench-gui"]
    assert gui_eps, "gui script 'antfieldbench-gui' must be registered"
    assert gui_eps[0].value.startswith("antfieldbench.ui.main_window:run_gui")


def _load_cuda_runtime_hook():
    path = ROOT / "packaging" / "cuda_runtime_hook.py"
    spec = importlib.util.spec_from_file_location("afb_cuda_runtime_hook_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cuda_runtime_hook_uses_bundled_paths_and_retains_handles(tmp_path, monkeypatch):
    hook = _load_cuda_runtime_hook()
    monkeypatch.setattr(hook, "_HANDLES", [])
    directory_handles = []
    loaded_libraries = []

    def add_directory(path):
        handle = object()
        directory_handles.append((path, handle))
        return handle

    def load_library(path):
        handle = object()
        loaded_libraries.append((path, handle))
        return handle

    monkeypatch.setattr(hook.os, "add_dll_directory", add_directory, raising=False)
    monkeypatch.setattr(hook.ctypes, "CDLL", load_library)
    monkeypatch.setenv("CUDA_PATH", str(tmp_path / "host-cuda"))
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "host-cuda"))

    runtime_bin = tmp_path / "nvidia" / "cuda_runtime" / "bin"
    cublas_bin = tmp_path / "nvidia" / "cublas" / "bin"
    nvrtc_bin = tmp_path / "nvidia" / "cuda_nvrtc" / "bin"
    for directory in (runtime_bin, cublas_bin, nvrtc_bin, tmp_path / "cupy_cuda12x.libs"):
        directory.mkdir(parents=True)
    (runtime_bin / "cudart64_12.dll").write_bytes(b"")
    (cublas_bin / "cublas64_12.dll").write_bytes(b"")
    (nvrtc_bin / "nvrtc64_120_0.dll").write_bytes(b"")
    (nvrtc_bin / "nvrtc64_120_0.alt.dll").write_bytes(b"")

    hook._configure_bundled_cuda(tmp_path)

    runtime_root = tmp_path / "nvidia" / "cuda_runtime"
    assert os.environ["CUDA_PATH"] == str(runtime_root)
    assert "CUDA_HOME" not in os.environ
    assert {Path(path).name for path, _ in directory_handles} >= {
        "cupy_cuda12x.libs",
        "bin",
    }
    loaded_names = {Path(path).name for path, _ in loaded_libraries}
    assert loaded_names == {"cudart64_12.dll", "cublas64_12.dll", "nvrtc64_120_0.dll"}
    assert len(hook._HANDLES) == len(directory_handles) + len(loaded_libraries)
    assert all(handle in hook._HANDLES for _, handle in directory_handles + loaded_libraries)


def test_cuda_spec_preserves_runtime_files_and_licenses():
    spec = (ROOT / "packaging" / "antfieldbench_win_portable.spec").read_text(encoding="utf-8")
    assert 'hiddenimports += ["graphlib"]' in spec
    assert "ANTFIELDBENCH_CUDA12_ROOT" in spec
    for libs_name in ("cupy_cuda12x.libs", "cuda_core.libs", "cuda_bindings.libs"):
        assert libs_name in spec
    assert "third_party_licenses" in spec
    assert "destination_root / relative.parent" in spec
    assert "runtime_hooks.append" in spec
    assert "source.is_relative_to(cuda12_root)" in spec
    assert "nvidia gpu computing toolkit" in spec


def test_bundle_cuda_build_uses_ignored_isolated_toolkit_target():
    script = (ROOT / "packaging" / "build_windows_portable.ps1").read_text(encoding="utf-8")
    assert "cuda-toolkit[cublas,cudart,cufft,curand,cusolver,cusparse,nvrtc]==12.9.2.0" in script
    assert '".build\\cuda12"' in script
    assert "--target $Cuda12Root" in script
    assert "ANTFIELDBENCH_CUDA12_ROOT" in script
    assert "ANTFIELDBENCH_HOST_CUDA" in script
    assert "[switch]$HostCuda" in script
    assert ".build/" in (ROOT / ".gitignore").read_text(encoding="utf-8")


def test_cuda_runtime_hook_discovers_host_cuda12_without_bundled_nvidia(
    tmp_path, monkeypatch
):
    hook = _load_cuda_runtime_hook()
    monkeypatch.setattr(hook, "_HANDLES", [])
    dirs: list[str] = []

    def add_directory(path):
        h = object()
        dirs.append(path)
        return h

    monkeypatch.setattr(hook.os, "add_dll_directory", add_directory, raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.delenv("CUDA_HOME", raising=False)

    meipass = tmp_path / "meipass"
    (meipass / "cupy_cuda12x.libs").mkdir(parents=True)
    host_pf = tmp_path / "ProgramFiles"
    v12_9 = host_pf / "NVIDIA GPU Computing Toolkit" / "CUDA" / "v12.9" / "bin"
    v12_4 = host_pf / "NVIDIA GPU Computing Toolkit" / "CUDA" / "v12.4" / "bin"
    v12_9.mkdir(parents=True)
    v12_4.mkdir(parents=True)
    (v12_9 / "cudart64_12.dll").write_bytes(b"")
    (v12_4 / "cudart64_12.dll").write_bytes(b"")
    monkeypatch.setenv("PROGRAMFILES", str(host_pf))

    found = hook._configure_host_cuda(meipass)
    assert found == v12_9.parent
    assert os.environ["CUDA_PATH"] == str(v12_9.parent)
    assert str(meipass / "cupy_cuda12x.libs") in dirs
    assert str(v12_9) in dirs
