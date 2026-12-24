#!/usr/bin/env bash
# Register AntFieldBench desktop launcher, icon, and .afb.json/.maa/.nec
# MIME types for the current user (no root privileges required).
#
# Usage:
#   ./install_desktop_entry.sh [--uninstall]
#
# Pattern adapted from FilterBench (Apache-2.0).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

XDG_DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
APP_DIR="$XDG_DATA/applications"
ICON_PNG_DIR="$XDG_DATA/icons/hicolor/256x256/apps"
MIME_DIR="$XDG_DATA/mime/packages"

DESKTOP_DST="$APP_DIR/org.antfieldbench.workbench.desktop"
ICON_PNG_DST="$ICON_PNG_DIR/org.antfieldbench.workbench.png"
MIME_DST="$MIME_DIR/org.antfieldbench.workbench.xml"

if [[ "${1:-}" == "--uninstall" ]]; then
    rm -f "$DESKTOP_DST" "$ICON_PNG_DST" "$MIME_DST"
    command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APP_DIR" >/dev/null 2>&1 || true
    command -v update-mime-database >/dev/null 2>&1 && update-mime-database "$XDG_DATA/mime" >/dev/null 2>&1 || true
    command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t "$XDG_DATA/icons/hicolor" >/dev/null 2>&1 || true
    echo "Removed AntFieldBench desktop entry and icons from $XDG_DATA."
    exit 0
fi

if [[ -x "$SCRIPT_DIR/AntFieldBench" ]]; then
    BUNDLE_ROOT="$SCRIPT_DIR"
    EXE_PATH="$BUNDLE_ROOT/AntFieldBench"
    ASSETS_DIR="$BUNDLE_ROOT/_internal/antfieldbench/ui/assets"
    DESKTOP_SRC="$BUNDLE_ROOT/org.antfieldbench.workbench.desktop"
    MIME_SRC="$BUNDLE_ROOT/org.antfieldbench.workbench.xml"
elif [[ -x "$SCRIPT_DIR/../AntFieldBench" ]]; then
    BUNDLE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
    EXE_PATH="$BUNDLE_ROOT/AntFieldBench"
    ASSETS_DIR="$BUNDLE_ROOT/_internal/antfieldbench/ui/assets"
    DESKTOP_SRC="$SCRIPT_DIR/org.antfieldbench.workbench.desktop"
    MIME_SRC="$SCRIPT_DIR/org.antfieldbench.workbench.xml"
else
    REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
    EXE_PATH="$REPO_ROOT/.venv/bin/antfieldbench-gui"
    ASSETS_DIR="$REPO_ROOT/src/antfieldbench/ui/assets"
    DESKTOP_SRC="$SCRIPT_DIR/org.antfieldbench.workbench.desktop"
    MIME_SRC="$SCRIPT_DIR/org.antfieldbench.workbench.xml"
fi

if [[ ! -x "$EXE_PATH" ]]; then
    echo "error: AntFieldBench executable not found at $EXE_PATH" >&2
    exit 1
fi

mkdir -p "$APP_DIR" "$ICON_PNG_DIR" "$MIME_DIR"

if [[ -f "$ASSETS_DIR/antfieldbench_icon.png" ]]; then
    cp "$ASSETS_DIR/antfieldbench_icon.png" "$ICON_PNG_DST"
fi

sed "s|^Exec=.*|Exec=\"$EXE_PATH\" %F|" "$DESKTOP_SRC" > "$DESKTOP_DST"
chmod +x "$DESKTOP_DST"

if [[ -f "$MIME_SRC" ]]; then
    cp "$MIME_SRC" "$MIME_DST"
fi

command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APP_DIR" >/dev/null 2>&1 || true
command -v update-mime-database >/dev/null 2>&1 && update-mime-database "$XDG_DATA/mime" >/dev/null 2>&1 || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t "$XDG_DATA/icons/hicolor" >/dev/null 2>&1 || true

echo "Installed AntFieldBench desktop entry -> $DESKTOP_DST"
echo "Executable: $EXE_PATH"
