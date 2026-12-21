"""EFIE impedance-matrix assembly — formulation AFB-EFIE-PULSE-1.0 (M1 frozen).

Port of the frozen prototype ``m1_frozen_v3.py::frozen_Z`` (structural
fidelity ≤ 2e-9 ohm vs the validated reference, docs/M1_VALIDATION.md §2).
Frozen structure (docs/NUMERICAL_CONVENTIONS.md §4):

- **vector term** — midpoint-sampled reduced kernel, analytic pulse weighting::

      Zv[m,n] = j w mu0 * (t_m . t_n) * L_m * L_n * psi(|mid_m - mid_n|)

- **scalar term** — four-corner charge-route window difference, every corner
  passing through the SAME unified coincidence kernel::

      Zs[m,n] = [psi(hi_m,hi_n) - psi(lo_m,hi_n)
                 - psi(hi_m,lo_n) + psi(lo_m,lo_n)] / (j w eps0)

  (the self term therefore evaluates as
  ``[2 psi_coincident - 2 psi(Delta)] / (j w eps0)`` — the analytic
  coincidence limit is what keeps the pulse-class diagonal finite; the
  "naive pulse-window scalar without the coincidence limit" variant is
  refuted, NUMERICAL_CONVENTIONS.md §11 #4).

- **PEC ground** (``ground.mode == "perfect"``, and M2d-A ``"real"`` with
  ``ground_impedance_mode == "pec"`` — MININEC/MMANA semantics keep Z on
  the perfect-ground image) via image theory with the frozen sign rules:
  position flip (x,y,z) -> (x,y,-z); image tangent
  (tx,ty,tz) -> (-tx,-ty,tz); the vector image term uses the flipped image
  tangent directly (parametrisation-direction and image-current sign flips
  cancel); the scalar image term carries an overall MINUS sign (the mirrored
  segment's parametrisation amplitude is -I). Validated against the analytic
  half-dipole relation to ~0.05% and Z-symmetric to ~2e-16 (§4, M1_VALIDATION).

- **Sommerfeld compose ground** (M2d-B, ``ground.mode == "real"`` with
  ``ground_impedance_mode == "sommerfeld"`` — NEC2 gn-2 semantics): the
  SAME additive image block, corrected as ``z = z_free + C₂·(zv_i + zs_i) − Q``
  with the constant plane-wave coefficient C₂ = (ε̃−1)/(ε̃+1) applied to the
  image block in place (left-coefficient application) and Q the pulse-basis
  Galerkin remainder of the Sommerfeld surface integrals
  (``formulation/sommerfeld.py`` — NEC-2 theory manual NOSC TD-316 eqs 123,
  136–172; math core ported WITH attribution from momwire v0.108.0 MIT,
  NOTICE / DEPENDENCIES.md). Limits unit-tested: ε̃→∞ (C₂→1, Q→0) reproduces
  the PEC image to rel 9.964e-09; ε̃ = 1 (C₂ = 0, Q = 0 exactly) reproduces
  free space BITWISE. Ground contact is allowed in this mode (quadrature
  nodes strictly interior ⇒ h > 0 for every pair); sub-plane penetration
  stays refused (segment.py guards).

Z is symmetric by construction in every ground mode (reciprocity).
"""
from __future__ import annotations

import numpy as np

from ..constants import EPS0, MU0
from ..discretization.segment import DiscretizedModel
from .ground import ground_medium, phi_mode_coeffs
from .kernels import psi_mat, psi_pairs
from .sommerfeld import assemble_sommerfeld_remainder

#: formulation identifier recorded in every Solution's provenance/diagnostics
FORMULATION_ID = "AFB-EFIE-PULSE-1.0"

#: PEC image position flip and tangent flip (frozen sign rules, §4)
_IMAGE_FLIP = np.array([1.0, 1.0, -1.0])
_IMAGE_TANGENT_FLIP = np.array([-1.0, -1.0, 1.0])


def free_z_block(xp, los, his, mids, tans, lengths, radii, k, omega, rows):
    """Direct (free-space) impedance block for output ``rows``.

    Frozen composition (zv + zs, §4) — the SINGLE source of truth shared by
    the CPU reference (``xp=numpy``, full rows -> bit-identical to the M1
    frozen prototype port) and the M3 GPU assembly (``xp=cupy``, row blocks).
    Public within the solver/formulation layer: the Strategy B tiled
    assembler consumes exactly this function (no second kernel copy).
    """
    # --- vector (inductive) term -------------------------------------------
    tan_dot = tans[rows] @ tans.T
    zv = (
        1j
        * omega
        * MU0
        * xp.outer(lengths[rows], lengths)
        * tan_dot
        * psi_mat(mids[rows], mids, lengths[rows], lengths, radii[rows], radii, k, xp=xp)
    )

    # --- scalar (capacitive) term: four-corner charge-route window ---------
    # Validated sign: reproduces NEC-2-class published values, inductive
    # reactance approach at resonance, and closes the power balance.
    zs = (
        psi_mat(his[rows], his, lengths[rows], lengths, radii[rows], radii, k, xp=xp)
        - psi_mat(los[rows], his, lengths[rows], lengths, radii[rows], radii, k, xp=xp)
        - psi_mat(his[rows], los, lengths[rows], lengths, radii[rows], radii, k, xp=xp)
        + psi_mat(los[rows], los, lengths[rows], lengths, radii[rows], radii, k, xp=xp)
    ) / (1j * omega * EPS0)
    return zv, zs


def image_z_block(xp, los, his, mids, tans, lengths, radii, k, omega, rows):
    """PEC-image impedance block for output ``rows`` (frozen sign rules, §4).

    Vector image term: physical image current direction ``tans_i``. The
    parametrisation direction of the mirrored segment is ``-tans_i`` (the
    mirror flips z, the image rule flips x,y), so the basis amplitude in the
    parametrisation is ``-I``; direction x amplitude -> the two sign flips
    cancel -> use ``tans_i`` directly.

    Scalar image term: routes through charges/continuity in the
    mirror-segment parametrisation, whose current amplitude is ``-I``.
    Hence the overall MINUS sign relative to the direct-term bracket.
    """
    # xp.asarray keeps the numpy path bit-identical (no-op on ndarrays) and
    # makes the cupy path explicit (no implicit host->device mixing).
    los_i = los * xp.asarray(_IMAGE_FLIP)
    his_i = his * xp.asarray(_IMAGE_FLIP)
    mids_i = mids * xp.asarray(_IMAGE_FLIP)
    tans_i = tans * xp.asarray(_IMAGE_TANGENT_FLIP)
    zv_i = (
        1j
        * omega
        * MU0
        * xp.outer(lengths[rows], lengths)
        * (tans[rows] @ tans_i.T)
        * psi_mat(mids[rows], mids_i, lengths[rows], lengths, radii[rows], radii, k, xp=xp)
    )
    zs_i = -(
        psi_mat(his[rows], his_i, lengths[rows], lengths, radii[rows], radii, k, xp=xp)
        - psi_mat(los[rows], his_i, lengths[rows], lengths, radii[rows], radii, k, xp=xp)
        - psi_mat(his[rows], los_i, lengths[rows], lengths, radii[rows], radii, k, xp=xp)
        + psi_mat(los[rows], los_i, lengths[rows], lengths, radii[rows], radii, k, xp=xp)
    ) / (1j * omega * EPS0)
    return zv_i, zs_i


def assemble_impedance(model: DiscretizedModel) -> np.ndarray:
    """Complex FP64 impedance matrix Z [ohm] for a discretized model.

    Dense (N x N, complex128) — Strategy A reference. Size envelope:
    validated to N <= 2561 (~105 MB), docs/M1_VALIDATION.md §5.

    M3 note: the frozen composition now lives in :func:`free_z_block` /
    :func:`image_z_block` (also used by the GPU backend with ``xp=cupy``);
    this function is ``xp=numpy`` with full rows — output bit-identical to
    the pre-M3 implementation, pinned by the Z-byte checksum gate
    (tests/test_m3_gpu_dense.py).
    """
    los, his, mids = model.los, model.his, model.mids
    tans, radii, lengths = model.tangents, model.radii, model.lengths
    k, omega = model.k, model.omega
    full = slice(None)

    zv, zs = free_z_block(np, los, his, mids, tans, lengths, radii, k, omega, full)
    z = zv + zs

    # --- PEC ground: image terms (frozen sign rules) -------------------------
    # M2d-A: real ground with the 'pec' impedance mode reuses this exact
    # path — MININEC/MMANA semantics keep Z on the perfect-ground image and
    # let the half-space enter the FIELDS only (formulation/ground.py, §4).
    pec_image_ground = model.ground_mode == "perfect" or (
        model.ground_mode == "real" and model.ground_impedance_mode == "pec"
    )
    sommerfeld_ground = (
        model.ground_mode == "real"
        and model.ground_impedance_mode == "sommerfeld"
    )
    if pec_image_ground or sommerfeld_ground:
        zv_i, zs_i = image_z_block(
            np, los, his, mids, tans, lengths, radii, k, omega, full
        )
        if pec_image_ground:
            z = z + zv_i + zs_i
        else:
            # M2d-B Sommerfeld compose (NEC theory manual eqs 136-147):
            #   z = z_free + C2 * (zv_i + zs_i) - Q
            # with the CONSTANT plane-wave image coefficient
            # C2 = (eps~ - 1)/(eps~ + 1) applied to the existing additive
            # image block in place (left-coefficient application), and Q
            # the pulse-basis Galerkin remainder of the Sommerfeld
            # integrals. The two compose as ONE correction before a single
            # global application (bit-identity contract,
            # NUMERICAL_CONVENTIONS §11). Limits, unit-tested: eps~ -> inf
            # (C2 -> 1, Q -> 0) reproduces the PEC image; eps~ -> 1
            # (C2 = 0, Q = 0 exactly) reproduces free space.
            eps_t, ground_z = ground_medium(model)
            c2 = phi_mode_coeffs("image", eps_t)[0]
            rem = assemble_sommerfeld_remainder(
                los, his, tans, ground_z, eps_t, k, omega=omega
            )
            img = zv_i + zs_i
            np.multiply(c2, img, out=img)
            img -= rem
            z = z + img

    finite = np.isfinite(z.view(np.float64)).all()
    if not finite:
        raise np.linalg.LinAlgError(
            "impedance matrix contains non-finite entries — model or kernel failure"
        )
    return z


def z_pair(model: DiscretizedModel, i_sel: np.ndarray, j_sel: np.ndarray) -> np.ndarray:
    """Z[i, j] entrywise for index PAIRS (M5 band construction, M6 ACA).

    Vectorized pairwise evaluation with the EXACT frozen evaluation order
    of the blocks (associativity and subtraction order matter for the
    byte-parity gates — the dense Z is itself only ulp-symmetric because
    the zs bracket evaluates as (a - b - c) + d at (i, j) but
    (a - c - b) + d at (j, i); this function reproduces whichever order
    the (i_sel, j_sel) roles dictate, so Z[i,j] here is BYTE-equal to
    assemble_impedance(model)[i, j]).

    Ground envelope: free + PEC image (same as z_band); Sommerfeld
    refused by name (dense global remainder, M6 hierarchical territory).
    """
    if model.ground_mode == "real" and model.ground_impedance_mode == "sommerfeld":
        raise NotImplementedError(
            "z_pair: Sommerfeld ground is a dense global remainder (M2d-B) — "
            "pairwise entry evaluation is not valid for it; use the dense "
            "reference_dense/mixed_dense path (hierarchical treatment planned M6)"
        )
    los, his, mids = model.los, model.his, model.mids
    tans, radii, lengths = model.tangents, model.radii, model.lengths
    k, omega = model.k, model.omega
    pec_image = model.ground_mode == "perfect" or (
        model.ground_mode == "real" and model.ground_impedance_mode == "pec"
    )

    c_v = 1j * omega * MU0
    c_s = 1j * omega * EPS0
    zv = (c_v * (lengths[i_sel] * lengths[j_sel])
          * np.einsum("ij,ij->i", tans[i_sel], tans[j_sel])
          * psi_pairs(
              mids[i_sel], mids[j_sel], lengths[i_sel], lengths[j_sel],
              radii[i_sel], radii[j_sel], k,
          ))
    zs = (
        psi_pairs(his[i_sel], his[j_sel], lengths[i_sel], lengths[j_sel],
                  radii[i_sel], radii[j_sel], k)
        - psi_pairs(los[i_sel], his[j_sel], lengths[i_sel], lengths[j_sel],
                    radii[i_sel], radii[j_sel], k)
        - psi_pairs(his[i_sel], los[j_sel], lengths[i_sel], lengths[j_sel],
                    radii[i_sel], radii[j_sel], k)
        + psi_pairs(los[i_sel], los[j_sel], lengths[i_sel], lengths[j_sel],
                    radii[i_sel], radii[j_sel], k)
    ) / c_s
    val = zv + zs
    if pec_image:
        los_i = los * _IMAGE_FLIP
        his_i = his * _IMAGE_FLIP
        mids_i = mids * _IMAGE_FLIP
        tans_i = tans * _IMAGE_TANGENT_FLIP
        zv_i = (c_v * (lengths[i_sel] * lengths[j_sel])
                * np.einsum("ij,ij->i", tans[i_sel], tans_i[j_sel])
                * psi_pairs(
                    mids[i_sel], mids_i[j_sel], lengths[i_sel], lengths[j_sel],
                    radii[i_sel], radii[j_sel], k,
                ))
        zs_i = -(
            psi_pairs(his[i_sel], his_i[j_sel], lengths[i_sel], lengths[j_sel],
                      radii[i_sel], radii[j_sel], k)
            - psi_pairs(los[i_sel], his_i[j_sel], lengths[i_sel], lengths[j_sel],
                        radii[i_sel], radii[j_sel], k)
            - psi_pairs(his[i_sel], los_i[j_sel], lengths[i_sel], lengths[j_sel],
                        radii[i_sel], radii[j_sel], k)
            + psi_pairs(los[i_sel], los_i[j_sel], lengths[i_sel], lengths[j_sel],
                        radii[i_sel], radii[j_sel], k)
        ) / c_s
        val = val + zv_i + zs_i
    return val


def z_band(model: DiscretizedModel, half_width: int) -> np.ndarray:
    """LAPACK banded storage of the FROZEN impedance Z (M5, matrix-free).

    Returns ``(2*bw + 1, N)`` complex128 ``ab`` with
    ``ab[bw + i - j, j] == Z[i, j]`` for ``|i - j| <= bw`` (zeros elsewhere) —
    the layout :func:`scipy.linalg.solve_banded` consumes. Entries come from
    the SAME frozen composition as :func:`assemble_impedance` (same zv/zs
    brackets, same PEC-image sign rules) evaluated pairwise via
    :func:`~antfieldbench.formulation.kernels.psi_pairs` at cost O(N * bw);
    byte-equality to the dense assembly's diagonals is the anti-drift gate
    (``tests/test_m5_matrix_free.py``). Lumped loads are NOT included (the
    matrix-free backend folds its diagonal separately, mirroring the
    reference's load-insertion step).

    Ground envelope: free space and PEC-image (perfect, real+pec) — the
    same grounds the frozen block helpers cover. Sommerfeld ground is a
    dense global correction matrix at M2d-B: refused by name (M6).
    """
    if half_width < 0:
        raise ValueError(f"half_width must be >= 0, got {half_width}")
    if model.ground_mode == "real" and model.ground_impedance_mode == "sommerfeld":
        raise NotImplementedError(
            "z_band: Sommerfeld ground is a dense global remainder (M2d-B) — "
            "a banded representation is not valid for it; use the dense "
            "reference_dense/mixed_dense path (hierarchical treatment planned M6)"
        )

    n = model.n_segments
    bw = min(int(half_width), n - 1) if n else 0

    ab = np.zeros((2 * bw + 1, n), dtype=np.complex128)
    center = bw
    for off in range(0, bw + 1):
        m = n - off
        idx = np.arange(m)
        # upper diagonal Z[i, i+off] and lower diagonal Z[i+off, i] are
        # evaluated DIRECTLY (not mirrored): the ulp-level evaluation-order
        # asymmetry of the dense bracket is REAL and the byte-parity gate
        # preserves it
        ab[center - off, off:] = z_pair(model, idx, idx + off)
        if off > 0:
            ab[center + off, :m] = z_pair(model, idx + off, idx)
    return ab


__all__ = [
    "FORMULATION_ID",
    "assemble_impedance",
    "free_z_block",
    "image_z_block",
    "z_band",
    "z_pair",
]
