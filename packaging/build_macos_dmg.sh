#!/usr/bin/env bash
# Build native macOS EMFieldBench.app and compressed drag-to-Applications .dmg
# for Apple Silicon (arm64), Intel (x86_64 via native host or Rosetta 2), or both.
#
# Usage:
#   ./packaging/build_macos_dmg.sh [--arch arm64|x86_64|both] [--skip-tests]
#
# Build native macOS .app and .dmg bundles for EMFieldBench.
set -euo pipefail

HOST_ARCH="$(uname -m)"
ARCH_MODE="$HOST_ARCH"
SKIP_TESTS=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch)
            ARCH_MODE="${2:-}"
            shift 2
            ;;
        --skip-tests)
            SKIP_TESTS=1
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--arch arm64|x86_64|both] [--skip-tests]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

case "$ARCH_MODE" in
    arm64)  TARGETS=(arm64) ;;
    x86_64) TARGETS=(x86_64) ;;
    both)   TARGETS=(arm64 x86_64) ;;
    *)
        echo "error: invalid --arch '$ARCH_MODE' (expected arm64|x86_64|both)" >&2
        exit 2
        ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

RELEASE_DIR="$REPO_ROOT/dist/release"
mkdir -p "$RELEASE_DIR"

echo "=== EMFieldBench macOS .app / .dmg Build ==="
echo "Repo root : $REPO_ROOT"
echo "Host arch : $HOST_ARCH"
echo "Targets   : ${TARGETS[*]}"

build_for_arch() {
    local TARGET_ARCH="$1"
    local VENV_DIR PY_EXE USE_ROSETTA=0

    run_target() {
        if [[ "$USE_ROSETTA" -eq 1 ]]; then
            arch -x86_64 "$@"
        else
            "$@"
        fi
    }

    echo ""
    echo "------------------------------------------------------------"
    echo "Building macOS target: $TARGET_ARCH"
    echo "------------------------------------------------------------"

    if [[ "$TARGET_ARCH" == "$HOST_ARCH" ]]; then
        VENV_DIR="$REPO_ROOT/.venv"
        if command -v uv >/dev/null 2>&1; then
            echo "[1/4] Syncing native ($TARGET_ARCH) dependencies with uv..."
            UV_PROJECT_ENVIRONMENT="$VENV_DIR" uv sync --group dev --group packaging --extra gui --extra ai
        elif [[ ! -x "$VENV_DIR/bin/python" ]]; then
            echo "error: $VENV_DIR not found and uv is not installed." >&2
            exit 1
        fi
    elif [[ "$HOST_ARCH" == "arm64" && "$TARGET_ARCH" == "x86_64" ]]; then
        if ! arch -x86_64 /usr/bin/true 2>/dev/null; then
            echo "error: Rosetta 2 is required to build x86_64 on Apple Silicon." >&2
            exit 1
        fi
        if ! command -v uv >/dev/null 2>&1; then
            echo "error: uv is required to provision isolated x86_64 Python 3.12 environment." >&2
            exit 1
        fi
        VENV_DIR="$REPO_ROOT/.venv-x86_64"
        USE_ROSETTA=1
        echo "[1/4] Syncing isolated Intel (x86_64) dependencies via uv + Rosetta 2..."
        UV_PROJECT_ENVIRONMENT="$VENV_DIR" uv sync \
            --group dev --group packaging --extra gui --extra ai \
            --python cpython-3.12-macos-x86_64-none
    else
        echo "error: cannot build $TARGET_ARCH on host $HOST_ARCH." >&2
        exit 1
    fi

    PY_EXE="$VENV_DIR/bin/python"
    local PY_ARCH VERSION
    PY_ARCH="$(run_target "$PY_EXE" -c 'import platform; print(platform.machine())')"
    if [[ "$PY_ARCH" != "$TARGET_ARCH" ]]; then
        echo "error: expected Python arch '$TARGET_ARCH', got '$PY_ARCH' ($PY_EXE)" >&2
        exit 1
    fi
    VERSION="$(run_target "$PY_EXE" -c 'import emfieldbench; print(emfieldbench.__version__)')"
    echo "Python arch    : $PY_ARCH"
    echo "Package version: v$VERSION"

    if [[ ! -f "$REPO_ROOT/src/emfieldbench/ui/assets/emfieldbench_icon.icns" ]]; then
        echo "Generating missing icon assets..."
        QT_QPA_PLATFORM=offscreen run_target "$PY_EXE" "$REPO_ROOT/packaging/generate_icons.py"
    fi

    # Optional AFB-12 Rust native solver library (native host arch when cargo is present)
    if [[ "$TARGET_ARCH" == "$HOST_ARCH" ]]; then
        if command -v cargo >/dev/null 2>&1 || [[ -x "/opt/homebrew/opt/rustup/bin/cargo" ]]; then
            echo "Building optional native Rust solver kernels ($TARGET_ARCH)..."
            PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH" \
                "$PY_EXE" "$REPO_ROOT/scripts/build_native_rust.py"
        fi
    fi

    # 2. Smoke tests
    if [[ "$SKIP_TESTS" -eq 0 ]]; then
        echo "[2/4] Running portable runtime & packaging smoke tests ($TARGET_ARCH)..."
        QT_QPA_PLATFORM=offscreen run_target "$PY_EXE" -m pytest \
            tests/test_runtime_portable.py tests/test_m8h_packaging.py -q
    fi

    # 3. Build EMFieldBench.app via PyInstaller in isolated per-arch dirs
    local WORK_DIR="$REPO_ROOT/build/emfieldbench_macos_${TARGET_ARCH}"
    local DIST_DIR="$REPO_ROOT/dist/macos-${TARGET_ARCH}"
    echo "[3/4] Building EMFieldBench.app ($TARGET_ARCH)..."
    EMFIELDBENCH_VERSION="$VERSION" \
    EMFIELDBENCH_TARGET_ARCH="$TARGET_ARCH" \
        run_target "$PY_EXE" -m PyInstaller \
            --clean --noconfirm \
            --workpath "$WORK_DIR" \
            --distpath "$DIST_DIR" \
            "$REPO_ROOT/packaging/emfieldbench_macos.spec"

    local APP_BUNDLE="$DIST_DIR/EMFieldBench.app"
    if [[ ! -d "$APP_BUNDLE" ]]; then
        echo "error: expected bundle not found: $APP_BUNDLE" >&2
        exit 1
    fi

    local BIN_PATH="$APP_BUNDLE/Contents/MacOS/EMFieldBench"
    local BUILT_ARCHS
    BUILT_ARCHS="$(lipo -archs "$BIN_PATH")"
    echo "Mach-O archs   : $BUILT_ARCHS"
    if [[ "$BUILT_ARCHS" != *"$TARGET_ARCH"* ]]; then
        echo "error: binary $BIN_PATH lacks arch $TARGET_ARCH (got: $BUILT_ARCHS)" >&2
        exit 1
    fi

    echo "Ad-hoc signing EMFieldBench.app ($TARGET_ARCH)..."
    codesign --force --deep --sign - "$APP_BUNDLE"

    echo "Smoke-testing signed EMFieldBench binary ($TARGET_ARCH)..."
    QT_QPA_PLATFORM=offscreen run_target "$BIN_PATH" --help >/dev/null

    if [[ "$TARGET_ARCH" == "$HOST_ARCH" ]]; then
        rm -rf "$REPO_ROOT/dist/EMFieldBench.app"
        cp -R "$APP_BUNDLE" "$REPO_ROOT/dist/EMFieldBench.app"
    fi

    # 4. Package compressed drag-to-Applications .dmg
    echo "[4/4] Creating compressed .dmg image ($TARGET_ARCH)..."
    local DMG_NAME="EMFieldBench-v${VERSION}-macos-${TARGET_ARCH}.dmg"
    local DMG_PATH="$RELEASE_DIR/$DMG_NAME"
    rm -f "$DMG_PATH"

    local STAGE_DIR
    STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/emfieldbench-dmg-${TARGET_ARCH}.XXXXXX")"
    cp -R "$APP_BUNDLE" "$STAGE_DIR/EMFieldBench.app"
    ln -s /Applications "$STAGE_DIR/Applications"

    hdiutil create \
        -volname "EMFieldBench v${VERSION}" \
        -srcfolder "$STAGE_DIR" \
        -ov \
        -format UDZO \
        -imagekey zlib-level=9 \
        "$DMG_PATH"
    rm -rf "$STAGE_DIR"
    echo "Created: $DMG_PATH"
}

for tgt in "${TARGETS[@]}"; do
    build_for_arch "$tgt"
done

(
    cd "$RELEASE_DIR"
    shopt -s nullglob
    DMGS=(EMFieldBench-*-macos-*.dmg)
    if [[ ${#DMGS[@]} -gt 0 ]]; then
        shasum -a 256 "${DMGS[@]}" > "SHA256SUMS-macos.txt"
    fi
)

echo ""
echo "=== Build Complete ==="
ls -lh "$RELEASE_DIR"/*macos*.dmg
cat "$RELEASE_DIR/SHA256SUMS-macos.txt"
