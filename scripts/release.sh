#!/usr/bin/env bash
# M9b release rehearsal: every gate, then reproducible artifacts.
# Does NOT publish anything — publishes remain a human decision
# (docs/RELEASE.md). Exit code != 0 means "not releasable".
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== lint =="
uv run ruff check src tests

echo "== hermetic suite =="
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg uv run pytest -q

echo "== benchmark cards (v2, immutable) =="
uv run emfieldbench bench benchmarks/cards/*-v2.json

echo "== live NEC cross-validation (auto-detects managed/PATH nec2c; skips if absent) =="
if [[ -z "${EMFIELDBENCH_NEC2C:-}" && -x "$HOME/dev-tools/nec2c-master/nec2c" ]]; then
  export EMFIELDBENCH_NEC2C="$HOME/dev-tools/nec2c-master/nec2c"
fi
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg \
  uv run pytest tests/test_m2e_nec_adapter.py -q

echo "== packaging smoke (build -> fresh venv -> installed CLI) =="
EMFIELDBENCH_PACKAGING=1 uv run pytest tests/test_m8h_packaging.py -q

echo "== artifacts =="
rm -rf dist
uv build --out-dir dist

echo "== SBOM (exact resolved dependency set) =="
uv export --format requirements-txt --no-dev --no-emit-project --no-hashes -o dist/sbom-requirements.txt

echo "== checksums =="
if command -v sha256sum >/dev/null 2>&1; then
  (cd dist && sha256sum $(ls | grep -v SHA256SUMS) > SHA256SUMS)
else
  (cd dist && shasum -a 256 $(ls | grep -v SHA256SUMS) > SHA256SUMS)
fi

echo
echo "Artifacts in dist/:"
cat dist/SHA256SUMS
echo
echo "Rehearsal complete. Tagging & publishing are manual steps"
echo "(see docs/RELEASE.md)."
