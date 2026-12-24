"""``Nec2cBackend`` — Strategy H external NEC-2 engine (M2e spike).

Implements the canonical :class:`SolverBackend` contract by driving the
external nec2c CLI: card translation (:mod:`.cardgen`), subprocess
(:mod:`.engine`), punch parsing (:mod:`.punch`) -> canonical ``Solution``.

Honesty rules (PLAN.md §4 Strategy H, §9):

* provenance says ``solver="nec2c"`` with the engine banner — results
  are never presented as AFB-engine output, and ``formulation`` is the
  external NEC-2 id, NOT ``AFB-EFIE-PULSE-1.0``;
* no AFB residual gate is possible on an external solve — instead
  ``diagnostics`` carries the card hash, segment-count cross-check and
  the pointer to the frozen comparison metadata
  (docs/NEC_ADAPTER.md) that every cross-solver gate must state;
* missing engine / outside-spike features are honest refusals
  (rc 3), never approximations.
"""
from __future__ import annotations

import hashlib

from ... import __version__
from ...model.errors import ModelGuardError
from ...model.hashing import document_model_hash
from ..protocol import Provenance, Solution, SolveProblem, SolverOptions
from .cardgen import nec_card
from .engine import (
    ENV_VAR,
    Nec2cNotFound,
    Nec2cPunchRunError,
    engine_version,
    find_engine,
    run_engine,
)
from .punch import Nec2cPunchError, parse_punch_full

#: formulation id recorded for external NEC-2 runs (never the AFB id)
EXTERNAL_FORMULATION_ID = "EXTERNAL-NEC2 (nec2c)"

#: outputs this adapter can deliver; others name their milestone
_SUPPORTED_OUTPUTS = frozenset(("zin", "currents"))


class Nec2cBackend:
    """External nec2c CLI behind the canonical solve contract."""

    name = "nec2c"

    def solve(self, problem: SolveProblem, options: SolverOptions) -> Solution:
        self._preflight(problem, options)

        engine = find_engine()
        if engine is None:
            raise Nec2cNotFound(
                "nec2c engine not found — Strategy H uses an externally installed "
                "nec2c (public-domain NEC-2 C translation; not bundled with "
                f"AntFieldBench). Put 'nec2c' on PATH or set {ENV_VAR}=/path/to/"
                "nec2c (docs/NEC_ADAPTER.md); AFB's own reference_dense backend "
                "needs no external engine"
            )

        doc = problem.document
        card = nec_card(doc, problem.freq_hz)
        n_segments = sum(int(w.seg) for ant in doc.antennas for w in ant.wires)

        try:
            punch_text = run_engine(engine, card)
        except Nec2cPunchRunError as exc:
            raise ModelGuardError(f"nec2c run failed: {exc}") from exc
        try:
            zin, zin_per_source, currents = parse_punch_full(
                punch_text, expected_segments=n_segments
            )
        except Nec2cPunchError as exc:
            raise ModelGuardError(f"nec2c punch error: {exc}") from exc

        n_sources = sum(len(ant.sources) for ant in doc.antennas)
        return Solution(
            currents=currents,
            zin=zin,
            diagnostics={
                "engine_path": engine,
                "engine_version": engine_version(engine),
                "card_sha256": hashlib.sha256(card.encode("utf-8")).hexdigest(),
                "n_segments": int(currents.size),
                "n_sources": n_sources,
                "zin_per_source": zin_per_source,
                "residual": None,  # external engine: no AFB residual gate possible
                "comparison_metadata": (
                    "pulse/delta-gap/kernel conventions differ from "
                    "AFB-EFIE-PULSE-1.0 by a documented offset family — "
                    "docs/NEC_ADAPTER.md §3 before interpreting any difference"
                ),
            },
            provenance=Provenance(
                solver="nec2c",
                precision="external (engine-fixed, NEC-2 double precision)",
                backend=self.name,
                model_hash=f"sha256:{document_model_hash(doc)}",
                antfieldbench_version=__version__,
                formulation=EXTERNAL_FORMULATION_ID,
            ),
            currents_total=currents if n_sources > 1 else None,
        )

    def _preflight(self, problem: SolveProblem, options: SolverOptions) -> None:
        unsupported = [o for o in problem.outputs if o not in _SUPPORTED_OUTPUTS]
        if unsupported:
            raise NotImplementedError(
                f"nec2c adapter spike: outputs {unsupported} not parsed from the "
                "punch yet — 'powers' is an AFB-side computation and far-field "
                "punch mapping land after the spike"
            )
        if options.precision != "fp64":
            raise NotImplementedError(
                f"nec2c adapter: precision must be 'fp64', got {options.precision!r} "
                "(the external NEC-2 engine is fixed double precision; reduced "
                "modes are an AFB-backend feature — see 'mixed_dense')"
            )
