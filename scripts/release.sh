#!/usr/bin/env bash
# M9b release rehearsal: every gate, then reproducible artifacts.
# Does NOT publish anything — publishes remain a human decision
# (docs/RELEASE.md). Exit code != 0 means "not releasable".
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== lint =="
uv run ruff check src tests

echo "== hermetic suite =="
uv run pytest -q

echo "== benchmark cards (v2, immutable) =="
uv run antfieldbench bench benchmarks/cards/*-v2.json

echo "== live NEC cross-validation (skips cleanly if engine absent) =="
ANTFIELDBENCH_NEC2C="${ANTFIELDBENCH_NEC2C:-$HOME/dev-tools/nec2c-master/nec2c}" \
  uv run pytest -q

echo "== packaging smoke (build -> fresh venv -> installed CLI) =="
ANTFIELDBENCH_PACKAGING=1 uv run pytest tests/test_m8h_packaging.py -q

echo "== artifacts =="
rm -rf dist
uv build --out-dir dist

echo "== SBOM (exact resolved dependency set) =="
uv export --format requirements-txt --no-hashes -o dist/sbom-requirements.txt

echo "== checksums =="
(cd dist && shasum -a 256 $(ls | grep -v SHA256SUMS) > SHA256SUMS)

echo
echo "Artifacts in dist/:"
cat dist/SHA256SUMS
echo
echo "Rehearsal complete. Tagging & publishing are manual steps"
echo "(see docs/RELEASE.md)."
