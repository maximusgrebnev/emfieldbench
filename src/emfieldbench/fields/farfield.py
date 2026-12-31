"""Far-field integrator — pattern amplitude ``F(θ, φ)`` from segment currents (M2).

Physics (frozen conventions, docs/NUMERICAL_CONVENTIONS.md §3–§4, §8):

With the ``e^{+jωt}`` convention and ``ψ(R) = e^{−jkR}/(4πR)``, the far field
of the pulse-basis segment currents is

    E(r) ≈ −j k η₀ /(4π) · [N_t] · e^{−jkR}/R,   N = Σ_n (amp_n · t_n) ∫ e^{+j k r̂·r'} dl

``N_t = N − r̂ (r̂·N)`` is the transverse pattern vector; the stored dataset
components are the spherical projections

    F_θ = −j k η₀/(4π) · (θ̂ · N),   F_φ = −j k η₀/(4π) · (φ̂ · N)   [V]

so that ``E_θ = F_θ e^{−jkR}/R`` [V/m]. Sign verified against the Balanis
infinitesimal-dipole field ``E_θ = jηkIℓ sinθ e^{−jkR}/(4πR)`` (tests carry
the oracle) and cross-validated against the frozen full-sphere radiation
integral: ``∮ |F|² dΩ / (2 η₀) == P_rad`` (independent-quadrature gate,
tests/test_m2_fields.py).

Ground handling:

- ``free``: physical segments only;
- ``perfect``: **combined arm + PEC image** segments (fields/pec_image.py,
  frozen §4 sign rules) — the image system reproduces the full free-space
  wire; the physical domain is the upper hemisphere, so samples with
  zenith > 90° are marked invalid (computed, never exported);
- ``real`` (M2d-A): the MININEC/MMANA reflection-coefficient ground — Z is
  the frozen PEC-image impedance and the half-space enters the **fields**
  only: the PEC image is weighted by the Fresnel dyad
  ``D(r̂) = ρ_v (I − p̂p̂) − ρ_h p̂p̂`` evaluated at the specular angle
  (formulation/ground.py, ported value-for-value from the MIT-licensed
  momwire reference), so ``N_total(r̂) = N_dir(r̂) + D(r̂)·N_img_pec(r̂)``.
  Valid domain: the upper hemisphere (zenith ≤ 90° + tol — the same mask
  as ``perfect``; below-horizon samples are computed-but-invalid). At
  exact zenith 90° the formula's grazing value ρ_v = ρ_h = −1 applies (a
  known reflection-coefficient artifact at exact grazing, shared with
  NEC2/MININEC; the PEC-limit reduction gate therefore compares strictly
  above-horizon samples). ``p_rad_w`` is the upper-hemisphere D-weighted
  radiated power (frozen 400×720 recipe, polar rule mapped to cos θ ∈
  [0, 1]); ``p_rad_combined_w`` is null — the full-sphere integral of the
  Fresnel-weighted image has no physical meaning below the horizon. The
  PEC-image Zin excludes ground absorption, so ``power_balance_rel`` stays
  honestly > 0 (never clamped).

Normalization and power bookkeeping (frozen §8, M2):

- currents are the *solved* ones (V = 1 V delta-gap), so ``F`` is directly
  usable: ``U = |F|²/(2 η₀)`` [W/sr] and ``Ga = 10 log10(4π U / P_acc)``
  [dBi] referenced to the **accepted power** ``P_acc = ½ |I_feed|² Re(Zin)``
  (§8 rule — with loads or real-ground loss this is gain including
  efficiency, not directivity);
- ``p_rad_w`` is the *validation* quantity from the frozen 400×720
  full-sphere recipe: free space integrates the physical segments; PEC
  integrates the combined arm+image system and is **halved** — the image
  system obeys ``M N(r̂_mirror) = −N(r̂)`` with ``M = diag(1, 1, −1)``
  (proof in the module tests), hence ``|F_θ|`` is even and ``|F_φ|`` odd
  under the zenith mirror: both hemispheres of the combined system carry
  equal power and only the upper hemisphere is physical (image principle);
- ``power_balance_rel = |p_rad − p_acc| / p_acc`` is the M1-style closure
  gate: ≈ quadrature error for lossless grounds, honestly > 0 once loads
  or real ground dissipate power (never clamped, never fabricated).
"""
from __future__ import annotations

import math
import threading
from collections.abc import Callable

import numpy as np

from ..constants import ETA0
from ..core.native_rust import (
    is_native_rust_available,
    rust_rwg_far_field_nvec,
    rust_wire_far_field_nvec,
)
from ..core.parallel import parallel_for_ranges
from ..discretization.segment import DiscretizedModel
from ..formulation.ground import (
    far_field_specular_weights,
    field_dyad_apply,
    ground_medium,
)
from ..formulation.radiation import radiation_power, radiation_power_real_ground
from .dataset import (
    AMPLITUDE_CONVENTION,
    FARFIELD_NORMALIZATION,
    FARFIELD_UNITS,
    FRAME_SPHERICAL,
    TIME_CONVENTION,
    FieldDataset,
    farfield_provenance_from,
)
from .pec_image import combined_arrays, pec_image_segments

#: direction chunks — bounds memory for large grids (N × chunk complex128)
_CHUNK = 1 << 14

#: PEC horizon tolerance [degrees]: zenith <= 90 + tol is physical
_HORIZON_TOL_DEG = 1e-9

#: default sampling grid (CLI/GUI defaults; explicit grids always win)
DEFAULT_ZENITH_STEP_DEG = 5.0
DEFAULT_AZIMUTH_STEP_DEG = 5.0

#: minimum direction * element count before offloading far-field to GPU
_GPU_FARFIELD_MIN_WORK = 250_000


def _gpu_wire_farfield_fn(
    provenance: object,
) -> Callable[..., np.ndarray | None] | None:
    """Return a GPU wire far-field evaluator iff *provenance* came from a GPU backend."""
    backend = getattr(provenance, "backend", None)
    if backend == "gpu_metal":
        from ..solver.gpu_metal.device import metal_status
        from ..solver.gpu_metal.metal_bridge import metal_wire_far_field_nvec

        if metal_status().get("metal_gpu"):
            return metal_wire_far_field_nvec
    elif backend == "gpu_dense":
        from ..solver.gpu_dense.device import get_cupy

        if get_cupy() is not None:
            from ..solver.gpu_dense.kernels import cuda_wire_far_field_nvec

            return cuda_wire_far_field_nvec
    return None


def _gpu_surface_farfield_fn(
    provenance: object,
) -> Callable[..., np.ndarray | None] | None:
    """Return a GPU RWG surface far-field evaluator iff *provenance* came from a GPU backend."""
    backend = getattr(provenance, "backend", None)
    if backend == "gpu_metal":
        from ..solver.gpu_metal.device import metal_status
        from ..solver.gpu_metal.metal_bridge import metal_rwg_far_field_nvec

        if metal_status().get("metal_gpu"):
            return metal_rwg_far_field_nvec
    elif backend == "gpu_dense":
        from ..solver.gpu_dense.device import get_cupy

        if get_cupy() is not None:
            from ..solver.gpu_dense.kernels import cuda_rwg_far_field_nvec

            return cuda_rwg_far_field_nvec
    return None


def _directions(zenith_deg: np.ndarray, azimuth_deg: np.ndarray) -> np.ndarray:
    """(M, 3) right-handed unit vectors: zenith from +z, azimuth from +x toward +y."""
    zth = np.radians(zenith_deg)
    az = np.radians(azimuth_deg)
    st = np.sin(zth)
    return np.stack([st * np.cos(az), st * np.sin(az), np.cos(zth)], axis=-1)


def _spherical_bases(rh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(M, 3) θ̂ and φ̂ unit vectors per direction (right-handed, z up)."""
    x, y, z = rh[:, 0], rh[:, 1], rh[:, 2]
    st = np.sqrt(np.clip(x * x + y * y, 0.0, None))  # sin(zenith)
    ct = np.clip(z, -1.0, 1.0)  # cos(zenith)
    # θ̂ = (cosθ cosφ, cosθ sinφ, −sinθ); φ̂ = (−sinφ, cosφ, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cp = np.where(st > 1e-15, x / np.where(st > 1e-15, st, 1.0), 1.0)
        sp = np.where(st > 1e-15, y / np.where(st > 1e-15, st, 1.0), 0.0)
    theta_hat = np.stack([ct * cp, ct * sp, -st], axis=-1)
    phi_hat = np.stack([-sp, cp, np.zeros_like(cp)], axis=-1)
    return theta_hat, phi_hat


def _spherical_bases_angles(
    zenith_deg: np.ndarray, azimuth_deg: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(M, 3) θ̂ and φ̂ unit vectors directly from ``(zenith_deg, azimuth_deg)``.

    Exact even at the poles (zenith = 0° / 180°), where reconstructing φ̂
    from Cartesian r̂ would lose the requested azimuth.
    """
    zth = np.radians(zenith_deg)
    az = np.radians(azimuth_deg)
    ct = np.cos(zth)
    st = np.sin(zth)
    cp = np.cos(az)
    sp = np.sin(az)
    theta_hat = np.stack([ct * cp, ct * sp, -st], axis=-1)
    phi_hat = np.stack([-sp, cp, np.zeros_like(cp)], axis=-1)
    return theta_hat, phi_hat


def _segment_pattern(
    los: np.ndarray,
    his: np.ndarray,
    tans: np.ndarray,
    lengths: np.ndarray,
    amps: np.ndarray,
    rhats: np.ndarray,
    k: float,
    *,
    progress_cb: Callable[[float], None] | None = None,
    gpu_nvec_fn: Callable[..., np.ndarray | None] | None = None,
) -> np.ndarray:
    """Pattern vector ``N(r̂)`` (M, 3) for one segment set.

    Midpoint-factored exact pulse-segment integral:
    ``∫_0^L exp(j k r̂·(lo + s t̂)) ds = L exp(j k r̂·mid) sinc(k L (r̂·t̂) / 2π)``,
    avoiding catastrophic cancellation near broadside (r̂·t̂ → 0).
    """
    m = rhats.shape[0]
    nvec = np.zeros((m, 3), dtype=np.complex128)
    n_seg = los.shape[0]
    if m == 0 or n_seg == 0:
        if progress_cb is not None:
            progress_cb(1.0)
        return nvec
    inv_2pi = 1.0 / (2.0 * math.pi)
    mids = los + (0.5 * lengths)[:, None] * tans
    kl_inv2pi = (k * inv_2pi) * lengths
    scaled_tans = (amps * lengths)[:, None] * tans
    if gpu_nvec_fn is not None and m * n_seg >= _GPU_FARFIELD_MIN_WORK:
        gpu_res = gpu_nvec_fn(rhats, mids, tans, kl_inv2pi, scaled_tans, k)
        if gpu_res is not None:
            if progress_cb is not None:
                progress_cb(1.0)
            return gpu_res
    elif gpu_nvec_fn is None and m * n_seg >= 16_384:
        rust_res = rust_wire_far_field_nvec(
            rhats, mids, tans, kl_inv2pi, scaled_tans, k
        )
        if rust_res is not None:
            if progress_cb is not None:
                progress_cb(1.0)
            return rust_res
    # Bound temporary (chunk, n_seg) complex128 buffers to ~8 MB even for 1 deg
    chunk = max(128, min(_CHUNK, 2048, (1 << 19) // max(n_seg, 1)))
    if m * n_seg < 65_536:
        for start in range(0, m, chunk):
            stop = min(start + chunk, m)
            rh = rhats[start:stop]
            kd = rh @ tans.T
            km = (k * rh) @ mids.T
            weights = np.exp(1j * km) * np.sinc(kd * kl_inv2pi[None, :])
            nvec[start:stop] = weights @ scaled_tans
            if progress_cb is not None:
                progress_cb(stop / m)
        return nvec

    prog_lock = threading.Lock()
    done_dirs = 0

    def _run_chunk(start: int, stop: int) -> None:
        nonlocal done_dirs
        rh = rhats[start:stop]
        kd = rh @ tans.T
        km = (k * rh) @ mids.T
        weights = np.exp(1j * km) * np.sinc(kd * kl_inv2pi[None, :])
        nvec[start:stop] = weights @ scaled_tans
        if progress_cb is not None:
            with prog_lock:
                done_dirs += stop - start
                progress_cb(done_dirs / m)

    parallel_for_ranges(m, chunk, _run_chunk, min_blocks=2)
    return nvec


def pattern_vector(
    model: DiscretizedModel,
    currents: np.ndarray,
    rhats: np.ndarray,
    *,
    progress_cb: Callable[[float], None] | None = None,
    gpu_nvec_fn: Callable[..., np.ndarray | None] | None = None,
) -> np.ndarray:
    """Pattern vector ``N(r̂)`` (M, 3) complex128 for the (ground-corrected) segments.

    ``free``: physical segments only. ``perfect``: **combined arm + PEC
    image** (frozen §4 rules via :func:`.pec_image.combined_arrays`).
    ``real`` (M2d-A): the SPLIT representation — direct segments plus the
    PEC image weighted per direction by the Fresnel dyad at the specular
    angle (R → ∞ limit of the per-pair ray geometry,
    :func:`~emfieldbench.formulation.ground.far_field_specular_weights`):

        N_total(r̂) = N_dir(r̂) + D(r̂) · N_img_pec(r̂)

    ``rhats``: (M, 3) unit observation directions.
    """
    rhats = np.asarray(rhats, dtype=float)
    k = model.k
    if model.ground_mode == "real":
        eps_t, _ground_z = ground_medium(model)
        img = pec_image_segments(model, currents)
        cb_dir = (lambda f: progress_cb(0.5 * f)) if progress_cb is not None else None
        cb_img = (lambda f: progress_cb(0.5 + 0.5 * f)) if progress_cb is not None else None
        n_dir = _segment_pattern(
            model.los, model.his, model.tangents, model.lengths, currents, rhats, k,
            progress_cb=cb_dir,
            gpu_nvec_fn=gpu_nvec_fn,
        )
        n_img = _segment_pattern(
            img.los, img.his, img.tangents, img.lengths, img.amplitudes, rhats, k,
            progress_cb=cb_img,
            gpu_nvec_fn=gpu_nvec_fn,
        )
        rho_v, rho_h, p_hat = far_field_specular_weights(rhats, eps_t)
        # p̂·r̂ = 0 => D commutes with the transverse projection, so this
        # spelling equals P_t·(D·N_img) + P_t·N_dir projected component-wise.
        nvec = n_dir + field_dyad_apply(n_img, rho_v, rho_h, p_hat)
    else:
        los, his, tans, lengths, amps, _radii = combined_arrays(model, currents)
        nvec = _segment_pattern(
            los,
            his,
            tans,
            lengths,
            amps,
            rhats,
            k,
            progress_cb=progress_cb,
            gpu_nvec_fn=gpu_nvec_fn,
        )
    if not np.isfinite(nvec.view(np.float64)).all():
        raise ValueError("far-field pattern contains non-finite values")
    return nvec


def radiation_power_combined(
    model: DiscretizedModel,
    currents: np.ndarray,
    *,
    progress_cb: Callable[[float], None] | None = None,
) -> float:
    """Full-sphere radiated power [W] over the physical (+ PEC image) segments.

    Free space: physical segments — the M1 gate semantics (2·P_rad at
    I_feed = 1 equals Re(Zin), docs/M1_VALIDATION.md). PEC: combined arm +
    image over the **full** sphere — that integral equals Re(Zin_mono) at
    I_feed = 1, i.e. twice the physical (upper-hemisphere) power of the
    solved currents; :func:`compute_far_field` applies the ½ factor there
    (proven horizon symmetry, module docstring + tests).
    """
    los, his, _tans, _lengths, amps, _radii = combined_arrays(model, currents)
    return radiation_power(los, his, amps, model.k, progress_cb=progress_cb)


def accepted_power(
    zin: complex,
    currents: np.ndarray,
    feed_segment: int,
    *,
    feeds: tuple[object, ...] | list[object] | None = None,
) -> float:
    """Accepted power [W] = ½·Σ_k Re(V_k · I_k*) (peak phasors, §3/§8).

    For a single feed this reduces identically to ½·|I_feed|²·Re(Zin).
    For multi-port phased antennas (Turnstile, phased arrays, radial stars)
    summing every driven port preserves exact P_acc == P_rad energy balance.
    With loads or real ground, Re(Zin) / port power already includes the loss —
    gain is referenced to accepted power by the frozen §8 rule.
    """
    if feeds is not None and len(feeds) > 1:
        p_acc = 0.0
        for f in feeds:
            vk = complex(f.voltage)
            ik = complex(currents[int(f.segment)])
            p_acc += 0.5 * float(np.real(vk * np.conj(ik)))
    else:
        i_feed = abs(complex(currents[feed_segment]))
        p_acc = 0.5 * i_feed * i_feed * float(np.real(zin))
    if not math.isfinite(p_acc) or p_acc < 0.0:
        raise ValueError(f"accepted power invalid: {p_acc!r} (Re(Zin) = {zin})")
    return p_acc


def compute_far_field(
    model: DiscretizedModel,
    currents: np.ndarray,
    provenance: object,
    *,
    zin: complex,
    feed_segment: int,
    zenith_step_deg: float = DEFAULT_ZENITH_STEP_DEG,
    azimuth_step_deg: float = DEFAULT_AZIMUTH_STEP_DEG,
    zenith_deg: np.ndarray | None = None,
    azimuth_deg: np.ndarray | None = None,
    rear_sector_deg: float | None = None,
    precomputed_p_rad: tuple[float, float | None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
    surface_mesh: tuple | None = None,
) -> FieldDataset:
    """Far-field ``FieldDataset`` on a (zenith, azimuth) grid or explicit angles.

    Either both ``zenith_deg``/``azimuth_deg`` (parallel arrays, any shape —
    flattened) or neither (regular grid with the given steps) must be given.
    ``extras`` carries ``ground_mode``, ``p_rad_w`` (physical radiated power,
    frozen recipe), ``p_rad_combined_w`` (full-sphere integral over the
    ground-corrected segments), ``p_acc_w``, ``power_balance_rel``,
    ``max_gain_dbi`` (accepted-power reference, §8) and its direction, and
    ``fb_db`` (rear sector ``rear_sector_deg``, default 120° per §8 /
    ``setup.fb_rear_sector_deg``) when computable.
    """
    from ..analysis.derived import (
        DEFAULT_REAR_SECTOR_DEG,
        canonical_peak_index,
        fb_ratio_db,
        gain_dbi,
        polarization_summary_at,
    )
    from ..model.errors import ModelGuardError

    sector = DEFAULT_REAR_SECTOR_DEG if rear_sector_deg is None else float(rear_sector_deg)

    if (zenith_deg is None) != (azimuth_deg is None):
        raise ModelGuardError(
            "far-field sampling needs both zenith_deg and azimuth_deg, or neither "
            "(regular grid)"
        )
    if zenith_deg is None:
        for name, step in (
            ("zenith_step_deg", zenith_step_deg),
            ("azimuth_step_deg", azimuth_step_deg),
        ):
            if not math.isfinite(step) or step <= 0.0:
                raise ModelGuardError(f"{name} must be finite and > 0, got {step!r}")
        n_zen = int(round(180.0 / zenith_step_deg))
        if abs(n_zen * zenith_step_deg - 180.0) > 1e-9:
            raise ModelGuardError(
                f"zenith_step_deg {zenith_step_deg} must divide 180° exactly "
                f"(got grid {n_zen} × {zenith_step_deg} = {n_zen * zenith_step_deg})"
            )
        n_az = int(round(360.0 / azimuth_step_deg))
        if abs(n_az * azimuth_step_deg - 360.0) > 1e-9:
            raise ModelGuardError(
                f"azimuth_step_deg {azimuth_step_deg} must divide 360° exactly"
            )
        zen = np.arange(n_zen + 1) * zenith_step_deg  # 0..180 inclusive
        az = np.arange(n_az) * azimuth_step_deg  # 0..<360
        zz, aa = np.meshgrid(zen, az, indexing="ij")
        zenith_deg = zz.ravel()
        azimuth_deg = aa.ravel()
    else:
        zenith_deg = np.asarray(zenith_deg, dtype=float).ravel()
        azimuth_deg = np.asarray(azimuth_deg, dtype=float).ravel()
        if zenith_deg.shape != azimuth_deg.shape:
            raise ModelGuardError("zenith_deg and azimuth_deg must have equal length")
        if zenith_deg.size == 0:
            raise ModelGuardError("far-field sampling needs at least one direction")
        if not (np.isfinite(zenith_deg).all() and np.isfinite(azimuth_deg).all()):
            raise ModelGuardError("far-field angles must be finite")
        if np.any((zenith_deg < -1e-9) | (zenith_deg > 180.0 + 1e-9)):
            raise ModelGuardError("zenith_deg must lie in [0, 180]")
        if np.any((azimuth_deg < -1e-9) | (azimuth_deg >= 360.0 + 1e-9)):
            raise ModelGuardError("azimuth_deg must lie in [0, 360)")

    zenith_deg = np.clip(zenith_deg, 0.0, 180.0)
    zenith_deg = np.where(zenith_deg == 0.0, 0.0, zenith_deg)
    azimuth_deg = np.mod(azimuth_deg, 360.0)
    rh = _directions(zenith_deg, azimuth_deg)
    need_prad = precomputed_p_rad is None
    if progress_cb is not None:
        pat_frac = (1.0 if not need_prad
                    else (0.45 if rh.shape[0] >= 4000 else 0.10))
        cb_pat = lambda f: progress_cb(pat_frac * f)  # noqa: E731
        cb_rad = lambda f: progress_cb(pat_frac + (1.0 - pat_frac) * f)  # noqa: E731
    else:
        cb_pat = cb_rad = None
    nvec = pattern_vector(
        model,
        currents,
        rh,
        progress_cb=cb_pat,
        gpu_nvec_fn=_gpu_wire_farfield_fn(provenance),
    )
    theta_hat, phi_hat = _spherical_bases_angles(zenith_deg, azimuth_deg)
    prefactor = -1j * model.k * ETA0 / (4.0 * math.pi)
    f_theta = prefactor * np.sum(nvec * theta_hat, axis=1)
    f_phi = prefactor * np.sum(nvec * phi_hat, axis=1)

    if model.ground_mode in ("perfect", "real"):
        # both ground modes have the upper half-space as their physical
        # domain: below-horizon samples are computed but masked invalid
        valid = zenith_deg <= 90.0 + _HORIZON_TOL_DEG
    else:
        valid = np.ones(zenith_deg.shape, dtype=bool)

    if precomputed_p_rad is not None:
        p_rad, p_rad_combined = precomputed_p_rad
    elif model.ground_mode == "real":
        # M2d-A: upper-hemisphere D-weighted radiated power — the physical
        # power leaving the upper half-space (frozen recipe, §8). The PEC-image
        # Zin does NOT include ground absorption, so the balance stays honestly
        # > 0; the full-sphere combined integral has no meaning for the
        # Fresnel-weighted image (null, never fabricated).
        eps_t, _ground_z = ground_medium(model)
        img = pec_image_segments(model, currents)
        p_rad = radiation_power_real_ground(
            model.k,
            eps_t,
            model.los,
            model.his,
            currents,
            img.los,
            img.his,
            img.amplitudes,
            progress_cb=cb_rad,
        )
        p_rad_combined = None
    else:
        p_rad_combined = radiation_power_combined(
            model, currents, progress_cb=cb_rad
        )
        # proven horizon symmetry (module docstring): the combined system
        # radiates equally into both hemispheres; only the upper one is
        # physical for a monopole over the image plane.
        p_rad = 0.5 * p_rad_combined if model.ground_mode == "perfect" else p_rad_combined
    p_acc = accepted_power(
        zin, currents, feed_segment, feeds=getattr(model, "feeds", None)
    )
    balance = abs(p_rad - p_acc) / p_acc if p_acc > 0.0 else float("nan")
    gain = gain_dbi(f_theta, f_phi, p_acc)  # §8: accepted-power reference
    pol_peak: dict[str, object] = {}
    if valid.any():
        g_max, g_idx = canonical_peak_index(gain, valid, zenith_deg, azimuth_deg)
        fb = fb_ratio_db(gain, valid, rh, rear_sector_deg=sector, forward_index=g_idx)
        g_dir_zen: float | None = float(zenith_deg[g_idx])
        g_dir_az: float | None = float(azimuth_deg[g_idx])
        pol_peak = polarization_summary_at(f_theta, f_phi, p_acc, g_idx)
    else:
        # every requested direction is outside the physical domain (e.g. an
        # explicit lower-hemisphere grid over PEC): summaries are undefined,
        # reported as null — never fabricated (fields/dataset.py contract).
        g_max, g_idx = float("nan"), -1
        fb = None
        g_dir_zen = g_dir_az = None

    extras: dict[str, object] = {
        "ground_mode": model.ground_mode,
        "p_rad_w": p_rad,
        "p_rad_combined_w": p_rad_combined,
        "p_acc_w": p_acc,
        "power_balance_rel": balance,
        "max_gain_dbi": g_max if math.isfinite(g_max) else None,
        "max_gain_direction_zenith_deg": g_dir_zen,
        "max_gain_direction_azimuth_deg": g_dir_az,
        "gain_valid_samples": int(valid.sum()),
        "fb_db": fb,
        "peak_ar_db": pol_peak.get("ar_db"),
        "peak_pol_sense": pol_peak.get("sense"),
        "peak_g_v_dbi": pol_peak.get("g_v_dbi"),
        "peak_g_h_dbi": pol_peak.get("g_h_dbi"),
        "peak_g_rhcp_dbic": pol_peak.get("g_rhcp_dbic"),
        "peak_g_lhcp_dbic": pol_peak.get("g_lhcp_dbic"),
    }
    if model.ground_mode == "real":
        # ground provenance (M2d-A §8): the half-space the Fresnel weights
        # came from — recorded so every exported pattern is self-describing.
        extras["ground_eps_r"] = model.ground_eps_r
        extras["ground_sigma_s_per_m"] = model.ground_sigma_s_per_m
        extras["ground_z"] = model.ground_z

    return FieldDataset(
        kind="farfield",
        frame=FRAME_SPHERICAL,
        freq_hz=model.freq_hz,
        time_convention=TIME_CONVENTION,
        amplitude_convention=AMPLITUDE_CONVENTION,
        normalization=FARFIELD_NORMALIZATION,
        units=dict(FARFIELD_UNITS),
        coords=rh,
        valid=valid,
        provenance=farfield_provenance_from(provenance, model.freq_hz),
        zenith_deg=zenith_deg,
        azimuth_deg=azimuth_deg,
        e_theta=f_theta,
        e_phi=f_phi,
        extras=extras,
    )


def compute_surface_far_field(
    doc: object,
    currents: np.ndarray,
    provenance: object,
    *,
    freq_hz: float,
    p_acc_w: float,
    zenith_step_deg: float = DEFAULT_ZENITH_STEP_DEG,
    azimuth_step_deg: float = DEFAULT_AZIMUTH_STEP_DEG,
    zenith_deg: np.ndarray | None = None,
    azimuth_deg: np.ndarray | None = None,
    rear_sector_deg: float | None = None,
    precomputed_p_rad: tuple[float, float | None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
    surface_mesh: tuple | None = None,
) -> FieldDataset:
    """Canonical far-field ``FieldDataset`` for a solid 3D metallic surface solve.

    Evaluates triangle surface currents ``J_s`` from RWG edge weights, computes
    far-field ``(E_theta, E_phi)`` in memory-bounded angle chunks (with optional
    ground image / Fresnel half-space weighting), integrates radiated power via
    Gauss-Legendre quadrature, and populates the exact same ``FieldDataset``
    contract (gain, F/B, polarization, efficiency) as wire antennas.
    """
    from ..analysis.derived import (
        DEFAULT_REAR_SECTOR_DEG,
        canonical_peak_index,
        fb_ratio_db,
        gain_dbi,
        polarization_summary_at,
    )
    from ..formulation.rwg import rwg_far_field, rwg_triangle_currents
    from ..formulation.rwg_meshes import build_surface_mesh_from_spec
    from ..model.errors import ModelGuardError

    sector = DEFAULT_REAR_SECTOR_DEG if rear_sector_deg is None else float(rear_sector_deg)
    if (zenith_deg is None) != (azimuth_deg is None):
        raise ModelGuardError(
            "far-field sampling needs both zenith_deg and azimuth_deg, or neither "
            "(regular grid)"
        )
    if zenith_deg is None:
        for name, step in (
            ("zenith_step_deg", zenith_step_deg),
            ("azimuth_step_deg", azimuth_step_deg),
        ):
            if not math.isfinite(step) or step <= 0.0:
                raise ModelGuardError(f"{name} must be finite and > 0, got {step!r}")
        n_zen = int(round(180.0 / zenith_step_deg))
        if abs(n_zen * zenith_step_deg - 180.0) > 1e-9:
            raise ModelGuardError(
                f"zenith_step_deg {zenith_step_deg} must divide 180° exactly"
            )
        n_az = int(round(360.0 / azimuth_step_deg))
        if abs(n_az * azimuth_step_deg - 360.0) > 1e-9:
            raise ModelGuardError(
                f"azimuth_step_deg {azimuth_step_deg} must divide 360° exactly"
            )
        zen = np.arange(n_zen + 1) * zenith_step_deg
        az = np.arange(n_az) * azimuth_step_deg
        zz, aa = np.meshgrid(zen, az, indexing="ij")
        zenith_deg = zz.ravel()
        azimuth_deg = aa.ravel()
    else:
        zenith_deg = np.asarray(zenith_deg, dtype=float).ravel()
        azimuth_deg = np.asarray(azimuth_deg, dtype=float).ravel()
        if zenith_deg.shape != azimuth_deg.shape or zenith_deg.size == 0:
            raise ModelGuardError("zenith_deg and azimuth_deg must be non-empty equal arrays")
        if not (np.isfinite(zenith_deg).all() and np.isfinite(azimuth_deg).all()):
            raise ModelGuardError("far-field angles must be finite")

    zenith_deg = np.clip(zenith_deg, 0.0, 180.0)
    zenith_deg = np.where(zenith_deg == 0.0, 0.0, zenith_deg)
    azimuth_deg = np.mod(azimuth_deg, 360.0)
    rh = _directions(zenith_deg, azimuth_deg)

    spec = getattr(doc, "primary_surface", None)
    if spec is None:
        raise ModelGuardError("compute_surface_far_field requires a document with a surface")

    sub = getattr(spec, "substrate", None)
    is_pmchwt = (
        getattr(spec, "template", "") == "dielectric_dra"
        or (sub is not None and getattr(sub, "model", "") == "pmchwt_3d")
    )
    is_sub25d = sub is not None and getattr(sub, "model", "") == "multilayer_25d"

    if is_pmchwt:
        from ..formulation.pmchwt import (
            build_dra_over_ground_mesh,
            pmchwt_absorbed_power,
            pmchwt_far_field,
        )

        design_freq_hz = float(doc.meta.freq_hz)  # type: ignore[attr-defined]
        p_d = dict(getattr(spec, "params", {}))
        vd, td, ed, vp, tp, ep, _feeds_p, _meta_d = build_dra_over_ground_mesh(
            design_freq_hz,
            dra_radius_m=p_d.get("dra_radius_m"),
            dra_height_m=p_d.get("dra_height_m"),
            probe_height_m=p_d.get("probe_height_m"),
            probe_gap_m=p_d.get("probe_gap_m"),
            probe_width_m=p_d.get("probe_width_m"),
            n_az=int(round(p_d.get("n_az", 12))),
            n_z=int(round(p_d.get("n_z", 3))),
        )
        mp, md = len(ep), len(ed)
        sol_c = np.asarray(currents, dtype=np.complex128).ravel()
        if sol_c.size != mp + 2 * md:
            raise ModelGuardError(
                f"pmchwt far-field expected {mp + 2 * md} unknowns, got {sol_c.size}"
            )
        i_pec = sol_c[:mp]
        i_j = sol_c[mp : mp + md]
        i_m_scaled = sol_c[mp + md :]
        gmode_p = "perfect" if str(doc.ground.mode) in ("perfect", "real") else "free"  # type: ignore[attr-defined]

        f_theta, f_phi = pmchwt_far_field(
            vd, td, ed, i_j, i_m_scaled, freq_hz, zenith_deg, azimuth_deg,
            verts_p=vp, tris_p=tp, edges_p=ep, i_pec=i_pec, ground_mode=gmode_p,
        )
        valid = (
            np.cos(np.deg2rad(zenith_deg)) >= -1.0e-12
            if gmode_p == "perfect"
            else np.ones(zenith_deg.size, dtype=bool)
        )
        if precomputed_p_rad is not None:
            p_rad, p_rad_combined = precomputed_p_rad
        else:
            gl_u, gl_w = np.polynomial.legendre.leggauss(24)
            u_q = 0.5 * (gl_u + 1.0) if gmode_p == "perfect" else gl_u
            w_u = 0.5 * gl_w if gmode_p == "perfect" else gl_w
            zen_q = np.rad2deg(np.arccos(np.clip(u_q, -1.0, 1.0)))
            n_phi_q = 48
            az_q = np.linspace(0.0, 360.0 - 360.0 / n_phi_q, n_phi_q)
            zq = np.repeat(zen_q, n_phi_q)
            aq = np.tile(az_q, zen_q.size)
            wq = np.repeat(w_u, n_phi_q) * (2.0 * math.pi / n_phi_q)
            eq_t, eq_p = pmchwt_far_field(
                vd, td, ed, i_j, i_m_scaled, freq_hz, zq, aq,
                verts_p=vp, tris_p=tp, edges_p=ep, i_pec=i_pec, ground_mode=gmode_p,
            )
            p_rad = float(np.sum(wq * (np.abs(eq_t) ** 2 + np.abs(eq_p) ** 2))) / (2.0 * ETA0)
            p_rad_combined = 2.0 * p_rad if gmode_p == "perfect" else p_rad
        p_abs = max(0.0, float(pmchwt_absorbed_power(vd, td, ed, i_j, i_m_scaled)))
        p_acc = float(p_acc_w)
        balance = abs((p_rad + p_abs) - p_acc) / p_acc if p_acc > 0.0 else float("nan")
        gain = gain_dbi(f_theta, f_phi, p_acc)
        if valid.any():
            g_max, g_idx = canonical_peak_index(gain, valid, zenith_deg, azimuth_deg)
            fb = fb_ratio_db(gain, valid, rh, rear_sector_deg=sector, forward_index=g_idx)
            g_dir_zen: float | None = float(zenith_deg[g_idx])
            g_dir_az: float | None = float(azimuth_deg[g_idx])
            pol_peak = polarization_summary_at(f_theta, f_phi, p_acc, g_idx)
        else:
            g_max, fb, g_dir_zen, g_dir_az, pol_peak = float("nan"), None, None, None, {}
        if progress_cb is not None:
            progress_cb(1.0)
        return FieldDataset(
            kind="farfield",
            frame=FRAME_SPHERICAL,
            freq_hz=float(freq_hz),
            time_convention=TIME_CONVENTION,
            amplitude_convention=AMPLITUDE_CONVENTION,
            normalization=FARFIELD_NORMALIZATION,
            units=dict(FARFIELD_UNITS),
            coords=rh,
            valid=valid,
            provenance=farfield_provenance_from(provenance, float(freq_hz)),
            zenith_deg=zenith_deg,
            azimuth_deg=azimuth_deg,
            e_theta=f_theta,
            e_phi=f_phi,
            extras={
                "ground_mode": gmode_p,
                "pmchwt_mode": True,
                "p_rad_w": p_rad,
                "p_rad_combined_w": p_rad_combined,
                "p_abs_w": p_abs,
                "p_acc_w": p_acc,
                "radiation_efficiency": (p_rad / p_acc) if p_acc > 0.0 else None,
                "power_balance_rel": balance,
                "max_gain_dbi": g_max if math.isfinite(g_max) else None,
                "max_gain_direction_zenith_deg": g_dir_zen,
                "max_gain_direction_azimuth_deg": g_dir_az,
                "gain_valid_samples": int(valid.sum()),
                "fb_db": fb,
                "peak_ar_db": pol_peak.get("ar_db"),
                "peak_pol_sense": pol_peak.get("sense"),
                "peak_g_v_dbi": pol_peak.get("g_v_dbi"),
                "peak_g_h_dbi": pol_peak.get("g_h_dbi"),
                "peak_g_rhcp_dbic": pol_peak.get("g_rhcp_dbic"),
                "peak_g_lhcp_dbic": pol_peak.get("g_lhcp_dbic"),
            },
        )

    if is_sub25d:
        from ..formulation.substrate_25d import (
            GroundedMultilayerSlab,
            compute_substrate_25d_far_field,
            compute_tm0_surface_wave_power,
            strip_finite_ground_for_25d,
        )

        design_freq_hz = float(doc.meta.freq_hz)  # type: ignore[attr-defined]
        if surface_mesh is not None and len(surface_mesh[2]) == len(currents):
            verts, tris, edges = surface_mesh[0], surface_mesh[1], surface_mesh[2]
        else:
            v_raw, t_raw, e_raw, f_raw, _m_raw = build_surface_mesh_from_spec(spec, design_freq_hz)
            verts, tris, edges, _f2, _ = strip_finite_ground_for_25d(v_raw, t_raw, e_raw, f_raw)
        cents, areas, j_tri = rwg_triangle_currents(
            verts, tris, edges, np.asarray(currents, dtype=np.complex128)
        )
        slab = GroundedMultilayerSlab(layers=sub.to_layer_specs(), freq_hz=float(freq_hz))
        f_theta, f_phi = compute_substrate_25d_far_field(
            cents, areas, j_tri, slab, zenith_deg, azimuth_deg
        )
        valid = np.cos(np.deg2rad(zenith_deg)) >= -1.0e-12
        if precomputed_p_rad is not None:
            p_rad, p_rad_combined = precomputed_p_rad
        else:
            gl_u, gl_w = np.polynomial.legendre.leggauss(28)
            u_q = 0.5 * (gl_u + 1.0)
            w_u = 0.5 * gl_w
            zen_q = np.rad2deg(np.arccos(np.clip(u_q, -1.0, 1.0)))
            n_phi_q = 48
            az_q = np.linspace(0.0, 360.0 - 360.0 / n_phi_q, n_phi_q)
            zq = np.repeat(zen_q, n_phi_q)
            aq = np.tile(az_q, zen_q.size)
            wq = np.repeat(w_u, n_phi_q) * (2.0 * math.pi / n_phi_q)
            eq_t, eq_p = compute_substrate_25d_far_field(cents, areas, j_tri, slab, zq, aq)
            p_rad = float(np.sum(wq * (np.abs(eq_t) ** 2 + np.abs(eq_p) ** 2))) / (2.0 * ETA0)
            p_rad_combined = 2.0 * p_rad
        p_sw = compute_tm0_surface_wave_power(cents, areas, j_tri, slab)
        p_acc = float(p_acc_w)
        balance = (
            abs((p_rad + p_sw) - p_acc) / p_acc
            if (p_acc > 0.0 and not slab.is_lossy)
            else (abs(p_rad - p_acc) / p_acc if p_acc > 0.0 else float("nan"))
        )
        gain = gain_dbi(f_theta, f_phi, p_acc)
        if valid.any():
            g_max, g_idx = canonical_peak_index(gain, valid, zenith_deg, azimuth_deg)
            fb = fb_ratio_db(gain, valid, rh, rear_sector_deg=sector, forward_index=g_idx)
            g_dir_zen = float(zenith_deg[g_idx])
            g_dir_az = float(azimuth_deg[g_idx])
            pol_peak = polarization_summary_at(f_theta, f_phi, p_acc, g_idx)
        else:
            g_max, fb, g_dir_zen, g_dir_az, pol_peak = float("nan"), None, None, None, {}
        if progress_cb is not None:
            progress_cb(1.0)
        return FieldDataset(
            kind="farfield",
            frame=FRAME_SPHERICAL,
            freq_hz=float(freq_hz),
            time_convention=TIME_CONVENTION,
            amplitude_convention=AMPLITUDE_CONVENTION,
            normalization=FARFIELD_NORMALIZATION,
            units=dict(FARFIELD_UNITS),
            coords=rh,
            valid=valid,
            provenance=farfield_provenance_from(provenance, float(freq_hz)),
            zenith_deg=zenith_deg,
            azimuth_deg=azimuth_deg,
            e_theta=f_theta,
            e_phi=f_phi,
            extras={
                "ground_mode": "perfect",
                "substrate_25d_mode": True,
                "substrate_eps_r": float(slab.top_layer.eps_r),
                "substrate_tan_delta": float(slab.top_layer.tan_delta),
                "p_rad_w": p_rad,
                "p_rad_combined_w": p_rad_combined,
                "p_sw_w": p_sw,
                "p_acc_w": p_acc,
                "radiation_efficiency": (p_rad / p_acc) if p_acc > 0.0 else None,
                "power_balance_rel": balance,
                "max_gain_dbi": g_max if math.isfinite(g_max) else None,
                "max_gain_direction_zenith_deg": g_dir_zen,
                "max_gain_direction_azimuth_deg": g_dir_az,
                "gain_valid_samples": int(valid.sum()),
                "fb_db": fb,
                "peak_ar_db": pol_peak.get("ar_db"),
                "peak_pol_sense": pol_peak.get("sense"),
                "peak_g_v_dbi": pol_peak.get("g_v_dbi"),
                "peak_g_h_dbi": pol_peak.get("g_h_dbi"),
                "peak_g_rhcp_dbic": pol_peak.get("g_rhcp_dbic"),
                "peak_g_lhcp_dbic": pol_peak.get("g_lhcp_dbic"),
            },
        )

    if surface_mesh is not None:
        verts, tris, edges = surface_mesh[0], surface_mesh[1], surface_mesh[2]
    else:
        design_freq_hz = float(doc.meta.freq_hz)  # type: ignore[attr-defined]
        verts, tris, edges, _feeds, _meta = build_surface_mesh_from_spec(spec, design_freq_hz)
    cents, areas, j_tri = rwg_triangle_currents(
        verts, tris, edges, np.asarray(currents, dtype=np.complex128)
    )

    gmode = str(doc.ground.mode)  # type: ignore[attr-defined]
    ground_eps_r: float | None = None
    ground_sigma_s_per_m: float | None = None
    if gmode == "real" and doc.ground.layers:  # type: ignore[attr-defined]
        layer = doc.ground.layers[0]  # type: ignore[attr-defined]
        ground_eps_r = float(layer["eps"])
        ground_sigma_s_per_m = float(layer["sigma_ms_per_m"]) * 1.0e-3

    n_dir = int(zenith_deg.size)
    n_tri = int(cents.shape[0])
    f_theta = np.empty(n_dir, dtype=np.complex128)
    f_phi = np.empty(n_dir, dtype=np.complex128)
    valid = np.empty(n_dir, dtype=bool)
    need_prad = precomputed_p_rad is None
    pat_frac = 1.0 if not need_prad else (0.70 if n_dir >= 4000 else 0.30)
    gpu_surf_fn = _gpu_surface_farfield_fn(provenance)
    if gpu_surf_fn is not None and n_dir * n_tri >= _GPU_FARFIELD_MIN_WORK:
        et, ep, va = rwg_far_field(
            cents,
            areas,
            j_tri,
            freq_hz,
            zenith_deg,
            azimuth_deg,
            ground_mode=gmode,
            ground_eps_r=ground_eps_r,
            ground_sigma_s_per_m=ground_sigma_s_per_m,
            nvec_fn=gpu_surf_fn,
        )
        f_theta[:] = et
        f_phi[:] = ep
        valid[:] = va
        if progress_cb is not None:
            progress_cb(pat_frac)
    elif gpu_surf_fn is None and n_dir * n_tri >= 16_384 and is_native_rust_available():
        et, ep, va = rwg_far_field(
            cents,
            areas,
            j_tri,
            freq_hz,
            zenith_deg,
            azimuth_deg,
            ground_mode=gmode,
            ground_eps_r=ground_eps_r,
            ground_sigma_s_per_m=ground_sigma_s_per_m,
            nvec_fn=rust_rwg_far_field_nvec,
        )
        f_theta[:] = et
        f_phi[:] = ep
        valid[:] = va
        if progress_cb is not None:
            progress_cb(pat_frac)
    else:
        chunk = 2048
        prog_lock = threading.Lock()
        done_dirs = 0

        def _surf_chunk(i0: int, i1: int) -> None:
            nonlocal done_dirs
            et, ep, va = rwg_far_field(
                cents,
                areas,
                j_tri,
                freq_hz,
                zenith_deg[i0:i1],
                azimuth_deg[i0:i1],
                ground_mode=gmode,
                ground_eps_r=ground_eps_r,
                ground_sigma_s_per_m=ground_sigma_s_per_m,
            )
            f_theta[i0:i1] = et
            f_phi[i0:i1] = ep
            valid[i0:i1] = va
            if progress_cb is not None:
                with prog_lock:
                    done_dirs += i1 - i0
                    progress_cb(pat_frac * (done_dirs / max(n_dir, 1)))

        parallel_for_ranges(n_dir, chunk, _surf_chunk, min_blocks=2)

    if precomputed_p_rad is not None:
        p_rad, p_rad_combined = precomputed_p_rad
    else:
        gl_u, gl_w = np.polynomial.legendre.leggauss(48)
        if gmode in ("perfect", "real"):
            u_q = 0.5 * (gl_u + 1.0)
            w_u = 0.5 * gl_w
        else:
            u_q = gl_u
            w_u = gl_w
        zen_q = np.rad2deg(np.arccos(np.clip(u_q, -1.0, 1.0)))
        n_phi_q = 72
        az_q = np.linspace(0.0, 360.0 - 360.0 / n_phi_q, n_phi_q)
        dphi = 2.0 * math.pi / n_phi_q
        zq = np.repeat(zen_q, n_phi_q)
        aq = np.tile(az_q, zen_q.size)
        wq = np.repeat(w_u, n_phi_q) * dphi
        eq_t, eq_p, _ = rwg_far_field(
            cents,
            areas,
            j_tri,
            freq_hz,
            zq,
            aq,
            ground_mode=gmode,
            ground_eps_r=ground_eps_r,
            ground_sigma_s_per_m=ground_sigma_s_per_m,
            nvec_fn=(
                gpu_surf_fn
                if (gpu_surf_fn is not None and zq.size * n_tri >= _GPU_FARFIELD_MIN_WORK)
                else None
            ),
        )
        p_rad = float(np.sum(wq * (np.abs(eq_t) ** 2 + np.abs(eq_p) ** 2))) / (
            2.0 * ETA0
        )
        p_rad_combined = (
            p_rad if gmode == "free" else (2.0 * p_rad if gmode == "perfect" else None)
        )
        if progress_cb is not None:
            progress_cb(1.0)

    p_acc = float(p_acc_w)
    balance = abs(p_rad - p_acc) / p_acc if p_acc > 0.0 else float("nan")
    gain = gain_dbi(f_theta, f_phi, p_acc)
    pol_peak: dict[str, object] = {}
    if valid.any():
        g_max, g_idx = canonical_peak_index(gain, valid, zenith_deg, azimuth_deg)
        fb = fb_ratio_db(gain, valid, rh, rear_sector_deg=sector, forward_index=g_idx)
        g_dir_zen: float | None = float(zenith_deg[g_idx])
        g_dir_az: float | None = float(azimuth_deg[g_idx])
        pol_peak = polarization_summary_at(f_theta, f_phi, p_acc, g_idx)
    else:
        g_max, g_idx = float("nan"), -1
        fb = None
        g_dir_zen = g_dir_az = None

    extras: dict[str, object] = {
        "ground_mode": gmode,
        "p_rad_w": p_rad,
        "p_rad_combined_w": p_rad_combined,
        "p_acc_w": p_acc,
        "power_balance_rel": balance,
        "max_gain_dbi": g_max if math.isfinite(g_max) else None,
        "max_gain_direction_zenith_deg": g_dir_zen,
        "max_gain_direction_azimuth_deg": g_dir_az,
        "gain_valid_samples": int(valid.sum()),
        "fb_db": fb,
        "peak_ar_db": pol_peak.get("ar_db"),
        "peak_pol_sense": pol_peak.get("sense"),
        "peak_g_v_dbi": pol_peak.get("g_v_dbi"),
        "peak_g_h_dbi": pol_peak.get("g_h_dbi"),
        "peak_g_rhcp_dbic": pol_peak.get("g_rhcp_dbic"),
        "peak_g_lhcp_dbic": pol_peak.get("g_lhcp_dbic"),
    }
    if gmode == "real":
        extras["ground_eps_r"] = ground_eps_r
        extras["ground_sigma_s_per_m"] = ground_sigma_s_per_m
        extras["ground_z"] = 0.0

    return FieldDataset(
        kind="farfield",
        frame=FRAME_SPHERICAL,
        freq_hz=float(freq_hz),
        time_convention=TIME_CONVENTION,
        amplitude_convention=AMPLITUDE_CONVENTION,
        normalization=FARFIELD_NORMALIZATION,
        units=dict(FARFIELD_UNITS),
        coords=rh,
        valid=valid,
        provenance=farfield_provenance_from(provenance, float(freq_hz)),
        zenith_deg=zenith_deg,
        azimuth_deg=azimuth_deg,
        e_theta=f_theta,
        e_phi=f_phi,
        extras=extras,
    )


__all__ = [
    "DEFAULT_AZIMUTH_STEP_DEG",
    "DEFAULT_ZENITH_STEP_DEG",
    "accepted_power",
    "compute_far_field",
    "compute_surface_far_field",
    "pattern_vector",
    "radiation_power_combined",
]
