"""Generate AntFieldBench desktop icon files (.png, .ico, .icns).

Uses :func:`antfieldbench.ui.branding.render_logo_pixmap` (pure Qt, zero
Pillow dependency). Multi-size ``.ico`` is written directly in pure Python
using PNG-in-ICO frames (supported by Windows Vista+ and PyInstaller).
``.icns`` is built via macOS ``iconutil`` when running on macOS.
"""
from __future__ import annotations

import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice
from PySide6.QtGui import QGuiApplication

from antfieldbench.ui.branding import render_logo_pixmap

ASSETS_DIR = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "antfieldbench"
    / "ui"
    / "assets"
)
ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)
ICONSET_SPECS = (
    (16, "icon_16x16.png"),
    (32, "icon_16x16@2x.png"),
    (32, "icon_32x32.png"),
    (64, "icon_32x32@2x.png"),
    (128, "icon_128x128.png"),
    (256, "icon_128x128@2x.png"),
    (256, "icon_256x256.png"),
    (512, "icon_256x256@2x.png"),
    (512, "icon_512x512.png"),
)


def _render_png_bytes(size: int) -> bytes:
    pm = render_logo_pixmap(size, dpr=1.0)
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    ok = pm.save(buf, "PNG")
    buf.close()
    if not ok:
        raise RuntimeError(f"Failed to encode {size}px icon as PNG")
    return bytes(buf.data())


def _write_ico(dest: Path, frames: list[tuple[int, bytes]]) -> None:
    """Write a Vista+ PNG-compressed ICO container using stdlib ``struct``."""
    count = len(frames)
    header = struct.pack("<HHH", 0, 1, count)
    offset = 6 + 16 * count
    entries: list[bytes] = []
    payloads: list[bytes] = []
    for size, png_data in frames:
        dim_byte = 0 if size >= 256 else size
        entry = struct.pack(
            "<BBBBHHII",
            dim_byte,
            dim_byte,
            0,  # color palette count
            0,  # reserved
            1,  # color planes
            32,  # bits per pixel
            len(png_data),
            offset,
        )
        entries.append(entry)
        payloads.append(png_data)
        offset += len(png_data)
    dest.write_bytes(header + b"".join(entries) + b"".join(payloads))


def _write_icns(dest: Path) -> bool:
    if sys.platform != "darwin" or not shutil.which("iconutil"):
        return False
    with tempfile.TemporaryDirectory(prefix="afb-iconset-") as tmp:
        iconset = Path(tmp) / "AntFieldBench.iconset"
        iconset.mkdir(parents=True, exist_ok=True)
        for size, fname in ICONSET_SPECS:
            (iconset / fname).write_bytes(_render_png_bytes(size))
        res = subprocess.run(
            ["iconutil", "-c", "icns", str(iconset), "-o", str(dest)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"iconutil failed: {res.stderr.strip()}")
    return True


def main() -> int:
    QGuiApplication.instance() or QGuiApplication(sys.argv[:1])
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    png_path = ASSETS_DIR / "antfieldbench_icon.png"
    ico_path = ASSETS_DIR / "antfieldbench_icon.ico"
    icns_path = ASSETS_DIR / "antfieldbench_icon.icns"

    png_256 = _render_png_bytes(256)
    png_path.write_bytes(png_256)
    print(f"Wrote {png_path} ({len(png_256)} bytes)")

    frames = [(sz, _render_png_bytes(sz)) for sz in ICO_SIZES]
    _write_ico(ico_path, frames)
    print(f"Wrote {ico_path} ({ico_path.stat().st_size} bytes)")

    if _write_icns(icns_path):
        print(f"Wrote {icns_path} ({icns_path.stat().st_size} bytes)")
    else:
        print("Skipped .icns generation (requires macOS iconutil)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
