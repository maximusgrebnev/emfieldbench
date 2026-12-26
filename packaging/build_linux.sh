#!/usr/bin/env bash
# Build native Linux AntFieldBench portable .tar.gz archive and/or .AppImage.
#
# Usage:
#   ./packaging/build_linux.sh [--mode both|tarball|appimage|onefile] [--skip-tests]
#
# Pattern adapted from FilterBench (Apache-2.0).
set -euo pipefail

MODE="both"
SKIP_TESTS=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            MODE="${2:-}"
            shift 2
            ;;
        --skip-tests)
            SKIP_TESTS=1
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--mode both|tarball|appimage|onefile] [--skip-tests]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

case "$MODE" in
    both|tarball|appimage|onefile) ;;
    *)
        echo "error: invalid --mode '$MODE' (expected both|tarball|appimage|onefile)" >&2
        exit 2
        ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

ARCH="$(uname -m)"
echo "=== AntFieldBench Linux Build ==="
echo "Repo root : $REPO_ROOT"
echo "Arch      : $ARCH"
echo "Mode      : $MODE"

# 1. Sync Python environment (prefer uv)
if command -v uv >/dev/null 2>&1; then
    echo "[1/4] Syncing dependencies with uv..."
    uv sync --group dev --group packaging --extra gui
    PY_EXE="$REPO_ROOT/.venv/bin/python"
else
    PY_EXE="$REPO_ROOT/.venv/bin/python"
    if [[ ! -x "$PY_EXE" ]]; then
        echo "error: .venv not found and uv is not installed." >&2
        exit 1
    fi
fi

VERSION="$("$PY_EXE" -c 'import antfieldbench; print(antfieldbench.__version__)')"
echo "Package version: v$VERSION"

ICON_PNG="$REPO_ROOT/src/antfieldbench/ui/assets/antfieldbench_icon.png"
if [[ ! -f "$ICON_PNG" ]]; then
    echo "Generating missing icon assets..."
    QT_QPA_PLATFORM=offscreen "$PY_EXE" "$REPO_ROOT/packaging/generate_icons.py"
fi
if [[ ! -f "$ICON_PNG" ]]; then
    echo "error: icon asset missing: $ICON_PNG" >&2
    exit 1
fi
echo "App icon       : $ICON_PNG"

# Optional AFB-12 Rust native solver library (when cargo is present)
if command -v cargo >/dev/null 2>&1 || [[ -x "$HOME/.cargo/bin/cargo" ]]; then
    echo "Building optional native Rust solver kernels ($ARCH)..."
    PATH="$HOME/.cargo/bin:$PATH" "$PY_EXE" "$REPO_ROOT/scripts/build_native_rust.py"
fi

# 2. Smoke tests
if [[ "$SKIP_TESTS" -eq 0 ]]; then
    echo "[2/4] Running portable runtime & packaging smoke tests..."
    QT_QPA_PLATFORM=offscreen "$PY_EXE" -m pytest \
        tests/test_runtime_portable.py tests/test_m8h_packaging.py -q
fi

RELEASE_DIR="$REPO_ROOT/dist/release"
mkdir -p "$RELEASE_DIR"

if [[ "$MODE" == "onefile" ]]; then
    echo "[3/4] Building standalone single-file Linux ELF..."
    export ANTFIELDBENCH_BUNDLE_MODE="onefile"
    export ANTFIELDBENCH_EXE_NAME="AntFieldBench-Portable-v${VERSION}-linux-${ARCH}"
    "$PY_EXE" -m PyInstaller --clean --noconfirm "$REPO_ROOT/packaging/antfieldbench_linux.spec"

    OUT_BIN="$REPO_ROOT/dist/${ANTFIELDBENCH_EXE_NAME}"
    if [[ ! -x "$OUT_BIN" ]]; then
        echo "error: expected single-file binary not found: $OUT_BIN" >&2
        exit 1
    fi
    cp -f "$OUT_BIN" "$RELEASE_DIR/"
else
    echo "[3/4] Building Linux onedir bundle via PyInstaller..."
    export ANTFIELDBENCH_BUNDLE_MODE="onedir"
    export ANTFIELDBENCH_EXE_NAME="AntFieldBench"
    "$PY_EXE" -m PyInstaller --clean --noconfirm "$REPO_ROOT/packaging/antfieldbench_linux.spec"

    BUNDLE_DIR="$REPO_ROOT/dist/AntFieldBench"
    if [[ ! -x "$BUNDLE_DIR/AntFieldBench" ]]; then
        echo "error: expected executable not found: $BUNDLE_DIR/AntFieldBench" >&2
        exit 1
    fi

    cp -f "$REPO_ROOT/packaging/linux/org.antfieldbench.workbench.desktop" "$BUNDLE_DIR/"
    cp -f "$REPO_ROOT/packaging/linux/org.antfieldbench.workbench.xml" "$BUNDLE_DIR/"
    cp -f "$REPO_ROOT/packaging/linux/install_desktop_entry.sh" "$BUNDLE_DIR/"
    chmod +x "$BUNDLE_DIR/install_desktop_entry.sh"
    cp -f "$REPO_ROOT/LICENSE" "$REPO_ROOT/NOTICE" "$BUNDLE_DIR/"
    mkdir -p "$BUNDLE_DIR/AntFieldBench_Data"

    if [[ "$MODE" == "both" || "$MODE" == "tarball" ]]; then
        echo "[4/4] Packaging portable .tar.gz archive..."
        TAR_NAME="AntFieldBench-v${VERSION}-linux-${ARCH}.tar.gz"
        TAR_PATH="$RELEASE_DIR/$TAR_NAME"
        rm -f "$TAR_PATH"
        tar -C "$REPO_ROOT/dist" -czf "$TAR_PATH" "AntFieldBench"
        echo "Built portable tarball: $TAR_PATH"
    fi

    if [[ "$MODE" == "both" || "$MODE" == "appimage" ]]; then
        TOOL="${APPIMAGETOOL:-$(command -v appimagetool || true)}"
        if [[ -z "$TOOL" ]]; then
            if [[ "$MODE" == "appimage" ]]; then
                echo "error: appimagetool not found in PATH." >&2
                exit 1
            fi
            echo "note: appimagetool not found — skipping .AppImage (tarball built)."
        else
            echo "[4/4] Building AppImage with $TOOL..."
            APPDIR="$(mktemp -d "${TMPDIR:-/tmp}/antfieldbench-appdir.XXXXXX")"
            trap 'rm -rf "$APPDIR"' EXIT

            mkdir -p \
                "$APPDIR/usr/lib/antfieldbench" \
                "$APPDIR/usr/share/applications" \
                "$APPDIR/usr/share/icons/hicolor/256x256/apps" \
                "$APPDIR/usr/share/mime/packages"

            cp -a "$BUNDLE_DIR/." "$APPDIR/usr/lib/antfieldbench/"
            rm -rf "$APPDIR/usr/lib/antfieldbench/AntFieldBench_Data"

            cp -f "$REPO_ROOT/packaging/linux/org.antfieldbench.workbench.desktop" \
                "$APPDIR/org.antfieldbench.workbench.desktop"
            cp -f "$REPO_ROOT/packaging/linux/org.antfieldbench.workbench.desktop" \
                "$APPDIR/usr/share/applications/org.antfieldbench.workbench.desktop"
            cp -f "$REPO_ROOT/packaging/linux/org.antfieldbench.workbench.xml" \
                "$APPDIR/usr/share/mime/packages/org.antfieldbench.workbench.xml"

            cp -f "$ICON_PNG" "$APPDIR/org.antfieldbench.workbench.png"
            cp -f "$ICON_PNG" "$APPDIR/.DirIcon"
            cp -f "$ICON_PNG" "$APPDIR/usr/share/icons/hicolor/256x256/apps/org.antfieldbench.workbench.png"

            cat > "$APPDIR/AppRun" <<'APPRUN_EOF'
#!/usr/bin/env bash
HERE="$(dirname "$(readlink -f "${0}")")"
export XDG_DATA_DIRS="${HERE}/usr/share:${XDG_DATA_DIRS:-/usr/local/share:/usr/share}"
exec "${HERE}/usr/lib/antfieldbench/AntFieldBench" "$@"
APPRUN_EOF
            chmod +x "$APPDIR/AppRun"
            chmod 0755 "$APPDIR"
            chmod -R a+rX "$APPDIR"
            chmod a+rx "$APPDIR/AppRun"

            APPIMAGE_NAME="AntFieldBench-v${VERSION}-linux-${ARCH}.AppImage"
            APPIMAGE_PATH="$RELEASE_DIR/$APPIMAGE_NAME"
            rm -f "$APPIMAGE_PATH"

            ARCH="$ARCH" "$TOOL" --appimage-extract-and-run "$APPDIR" "$APPIMAGE_PATH" \
                || ARCH="$ARCH" "$TOOL" "$APPDIR" "$APPIMAGE_PATH"
            chmod +x "$APPIMAGE_PATH"
            echo "Built AppImage: $APPIMAGE_PATH"
        fi
    fi
fi

(
    cd "$RELEASE_DIR"
    shopt -s nullglob
    LINUX_FILES=(AntFieldBench-*-linux-* AntFieldBench-Portable-*-linux-*)
    if [[ ${#LINUX_FILES[@]} -gt 0 ]]; then
        if command -v sha256sum >/dev/null 2>&1; then
            sha256sum "${LINUX_FILES[@]}" > "SHA256SUMS-linux.txt"
        else
            shasum -a 256 "${LINUX_FILES[@]}" > "SHA256SUMS-linux.txt"
        fi
    fi
)

echo ""
echo "=== Build Complete ==="
ls -lh "$RELEASE_DIR"/*linux* 2>/dev/null || ls -lh "$RELEASE_DIR"
if [[ -f "$RELEASE_DIR/SHA256SUMS-linux.txt" ]]; then
    cat "$RELEASE_DIR/SHA256SUMS-linux.txt"
fi
