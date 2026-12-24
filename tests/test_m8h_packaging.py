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
