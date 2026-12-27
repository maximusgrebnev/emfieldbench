"""Generate EMFieldBench desktop icon files (.png, .ico, .icns).

When the master 1024×1024 monochrome sculptural PNG
(``src/emfieldbench/ui/assets/emfieldbench_icon.png``) is already present,
preserves it as the single source of truth and builds:

- Windows multi-size ``emfieldbench_icon.ico`` (16..256 px PNG-in-ICO frames)
  cropped to full-bleed (~96% fill) to match pinned Windows taskbar icons.
- macOS ``emfieldbench_icon.icns`` (16..1024 px Retina iconset via ``iconutil``)
  preserving the Apple-HIG ~80% padded squircle & ambient drop shadow.

Falls back cleanly to :func:`emfieldbench.ui.branding.render_logo_pixmap`
when no master PNG exists on disk (zero Pillow dependency).
"""
from __future__ import annotations

import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, QRect, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter

from emfieldbench.ui.branding import render_logo_pixmap

ASSETS_DIR = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "emfieldbench"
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
    (1024, "icon_512x512@2x.png"),
)


def _encode_png(img: QImage) -> bytes:
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    ok = img.save(buf, "PNG")
    buf.close()
    if not ok:
        raise RuntimeError(f"Failed to encode {img.width()}x{img.height()} icon as PNG")
    return bytes(buf.data())


def _opaque_squircle_rect(master: QImage) -> QRect:
    """Find the opaque squircle bounding box (alpha > 200) inside ``master``."""
    w, h = master.width(), master.height()
    min_x, min_y, max_x, max_y = w, h, -1, -1
    for y in range(h):
        for x in range(w):
            if master.pixelColor(x, y).alpha() > 200:
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
    if max_x <= min_x or max_y <= min_y:
        return QRect(0, 0, w, h)
    return QRect(min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)


def _render_padded_png_bytes(master: QImage, size: int) -> bytes:
    scaled = (
        master
        if (master.width() == size and master.height() == size)
        else master.scaled(
            size,
            size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    )
    return _encode_png(scaled)


def _render_fullbleed_png_bytes(master: QImage, crop_rect: QRect, size: int) -> bytes:
    """Render full-bleed (~96% fill) Windows taskbar frame onto a transparent canvas."""
    cropped = master.copy(crop_rect)
    # Match FilterBench's ~95.5% Windows taskbar fill
    pad = max(0, int(round(size * 0.022)))
    inner = max(1, size - 2 * pad)
    scaled = cropped.scaled(
        inner,
        inner,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    canvas = QImage(size, size, QImage.Format.Format_ARGB32)
    canvas.fill(Qt.GlobalColor.transparent)
    p = QPainter(canvas)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    ox = (size - scaled.width()) // 2
    oy = (size - scaled.height()) // 2
    p.drawImage(ox, oy, scaled)
    p.end()
    return _encode_png(canvas)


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


def _write_icns(dest: Path, master: QImage) -> bool:
    if sys.platform != "darwin" or not shutil.which("iconutil"):
        return False
    with tempfile.TemporaryDirectory(prefix="emfb-iconset-") as tmp:
        iconset = Path(tmp) / "EMFieldBench.iconset"
        iconset.mkdir(parents=True, exist_ok=True)
        for size, fname in ICONSET_SPECS:
            (iconset / fname).write_bytes(_render_padded_png_bytes(master, size))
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

    png_path = ASSETS_DIR / "emfieldbench_icon.png"
    ico_path = ASSETS_DIR / "emfieldbench_icon.ico"
    icns_path = ASSETS_DIR / "emfieldbench_icon.icns"

    if png_path.is_file():
        master = QImage(str(png_path))
        if master.isNull():
            raise RuntimeError(f"Failed to load master icon PNG: {png_path}")
        print(f"Using master PNG {png_path} ({master.width()}x{master.height()})")
    else:
        master = render_logo_pixmap(1024, dpr=1.0).toImage()
        png_data = _encode_png(master)
        png_path.write_bytes(png_data)
        print(f"Generated master PNG {png_path} ({len(png_data)} bytes)")

    crop_rect = _opaque_squircle_rect(master)
    frames = [
        (sz, _render_fullbleed_png_bytes(master, crop_rect, sz)) for sz in ICO_SIZES
    ]
    _write_ico(ico_path, frames)
    print(f"Wrote {ico_path} ({ico_path.stat().st_size} bytes)")

    if _write_icns(icns_path, master):
        print(f"Wrote {icns_path} ({icns_path.stat().st_size} bytes)")
    else:
        print("Skipped .icns generation (requires macOS iconutil)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
