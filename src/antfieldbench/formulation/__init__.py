"""Formulation: EFIE kernels, quadrature, self/near-singular terms, sign and
phasor conventions (M1), lumped-load impedance models (M2b). Frozen spec:
docs/NUMERICAL_CONVENTIONS.md.

M1 landed formulation **AFB-EFIE-PULSE-1.0** (MININEC/NEC pulse-class thin-wire
EFIE): midpoint-sampled reduced-kernel vector term + four-corner charge-route
scalar term sharing one unified analytic coincidence constant; PEC image
ground; full-sphere radiation-power validation integral. M2b adds the lumped
load impedance models (rlc / trap / rjx / laplace, §6) — pure functions;
diagonal insertion happens in the solver backend. M2d-A adds the real-ground
reflection algebra (:mod:`.ground` — MININEC/MMANA "real" ground: PEC-image Z,
Fresnel-weighted image fields; §4/§8). M2d-B adds the Sommerfeld compose
ground (:mod:`.sommerfeld` — NEC-style exact half-space Z: constant-C2 image
MINUS the Sommerfeld-integral remainder Q; §4/§11).
"""
from .efie import FORMULATION_ID, assemble_impedance
from .ground import (
    DEFAULT_PHI_MODE,
    PHI_MODES,
    a_term_weights,
    eps_tilde,
    far_field_specular_weights,
    field_dyad_apply,
    fresnel_rho,
    ground_medium,
    phi_mode_coeffs,
    phi_term_weights,
    specular_pair_tables,
    specular_ray_tables,
)
from .kernels import COINCIDENCE_REL_TOL, psi, psi_coincident, psi_mat
from .loads import load_impedance, trap_self_resonance_hz
from .radiation import radiation_power, radiation_power_real_ground
from .sommerfeld import (
    SommerfeldGrid,
    assemble_sommerfeld_remainder,
    far_surfaces,
    greens_free_space_check,
    iv_surfaces_direct,
    max_image_distance,
    remainder_field_proj,
)

__all__ = [
    "FORMULATION_ID",
    "COINCIDENCE_REL_TOL",
    "DEFAULT_PHI_MODE",
    "PHI_MODES",
    "SommerfeldGrid",
    "a_term_weights",
    "assemble_impedance",
    "assemble_sommerfeld_remainder",
    "eps_tilde",
    "far_field_specular_weights",
    "far_surfaces",
    "field_dyad_apply",
    "fresnel_rho",
    "greens_free_space_check",
    "ground_medium",
    "iv_surfaces_direct",
    "load_impedance",
    "max_image_distance",
    "phi_mode_coeffs",
    "phi_term_weights",
    "psi",
    "psi_coincident",
    "psi_mat",
    "radiation_power",
    "radiation_power_real_ground",
    "remainder_field_proj",
    "specular_pair_tables",
    "specular_ray_tables",
    "trap_self_resonance_hz",
]
