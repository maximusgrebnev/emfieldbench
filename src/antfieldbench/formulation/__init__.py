"""Formulation: EFIE kernels, quadrature, self/near-singular terms, sign and
phasor conventions (M1). Frozen spec: docs/NUMERICAL_CONVENTIONS.md.

M1 lands formulation **AFB-EFIE-PULSE-1.0** (MININEC/NEC pulse-class thin-wire
EFIE): midpoint-sampled reduced-kernel vector term + four-corner charge-route
scalar term sharing one unified analytic coincidence constant; PEC image
ground; full-sphere radiation-power validation integral.
"""
from .efie import FORMULATION_ID, assemble_impedance
from .kernels import COINCIDENCE_REL_TOL, psi, psi_coincident, psi_mat
from .radiation import radiation_power

__all__ = [
    "FORMULATION_ID",
    "COINCIDENCE_REL_TOL",
    "assemble_impedance",
    "psi",
    "psi_coincident",
    "psi_mat",
    "radiation_power",
]
