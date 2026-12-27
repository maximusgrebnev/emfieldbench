"""GPU impedance assembly — full and tiled, with explicit transfer accounting.

Provides three ``xp``-parameterized FP64 assembly paths (``xp=cupy`` on NVIDIA
CUDA devices; testable with ``xp=numpy`` on CPU hosts):

1. :func:`assemble_pws_far_z2_device` — O(N^2) far-field PWS Galerkin blocks
   for ``AFB-EFIE-PWS-3.0`` (consumed via ``assemble_pws_impedance``'s
   ``far_z2_fn`` hook while exact cylindrical-surface near pairs stay FP64).
2. :func:`assemble_rwg_far_s0_device` — O(T^2) far-field triangle-pair Green's
   matrix for native 3D solid surfaces (``AFB-EFIE-RWG-3D-1.0``).
3. :func:`assemble_impedance_device` — frozen M1 pulse-basis composition
   (``AFB-EFIE-PULSE-1.0``) kept intact for the M3 frozen-Z bitwise gates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ...constants import C0, EPS0, MU0
from ...discretization.segment import DiscretizedModel
from ...formulation.conductor import surface_sheet_impedance
from ...formulation.efie import free_z_block, image_z_block
from ...formulation.pws import _W_FAR, _XI_FAR
from ...formulation.rwg import _BARY7, _IMAGE_FLIP, _NEAR_DIAM_FACTOR, _W7, RwgEdge
from .kernels import get_cuda_kernel, has_cuda_raw_kernel

#: geometry arrays transferred host->device once (float64)
_GEOM_ARRAYS = ("los", "his", "mids", "tangents", "radii", "lengths")


@dataclass
class TransferAccounting:
    """Explicit host<->device byte counters (PLAN.md §4 B: never implicit)."""

    h2d_bytes: int = 0
    d2h_bytes: int = 0
    notes: list[str] = field(default_factory=list)


def _to_host(xp, arr) -> np.ndarray:
    if hasattr(xp, "asnumpy"):
        return np.ascontiguousarray(xp.asnumpy(arr))
    return np.ascontiguousarray(np.asarray(arr))


def assemble_pws_far_z2_device(
    los: np.ndarray,
    his: np.ndarray,
    los_s: np.ndarray,
    his_s: np.ndarray,
    tans: np.ndarray,
    cur_tans_s: np.ndarray,
    lengths: np.ndarray,
    radii: np.ndarray,
    k: float,
    omega: float,
    scalar_sign: float,
    pm_f: np.ndarray,
    pp_f: np.ndarray,
    dpm_f: np.ndarray,
    dpp_f: np.ndarray,
    xp,
    *,
    block_rows: int | None = None,
    accounting: TransferAccounting | None = None,
) -> np.ndarray:
    """Assemble the ``(2N, 2N)`` FP64 far-field PWS Galerkin matrix on device.

    Matches the far-field 2x2 Gauss-Legendre loop in
    :func:`emfieldbench.formulation.pws.assemble_pws_segment_blocks` in full
    FP64 (``complex128``), supporting both ``full`` (``block_rows=None``) and
    ``tiled`` (bounded workspace) row blocks.
    """
    acc = accounting if accounting is not None else TransferAccounting()
    n = int(lengths.shape[0])
    step = n if block_rows is None or block_rows <= 0 else int(block_rows)

    def _upload(arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.float64)
        acc.h2d_bytes += a.nbytes
        return xp.asarray(a)

    los_d = _upload(los)
    his_d = _upload(his)
    los_s_d = _upload(los_s)
    his_s_d = _upload(his_s)
    tans_d = _upload(tans)
    cur_tans_s_d = _upload(cur_tans_s)
    lengths_d = _upload(lengths)
    radii_d = _upload(radii)
    pm_d = _upload(pm_f)
    pp_d = _upload(pp_f)
    dpm_d = _upload(dpm_f)
    dpp_d = _upload(dpp_f)

    d_m_all = his_d - los_d
    d_n_all = his_s_d - los_s_d
    inv4pi = 1.0 / (4.0 * math.pi)
    c_s = complex(scalar_sign) / (1j * float(omega) * EPS0)
    k_f = float(k)
    jw_mu = 1j * float(omega) * MU0

    xp_n_list = [los_s_d + float(_XI_FAR[q]) * d_n_all for q in range(_XI_FAR.size)]
    wm_q_list = [float(_W_FAR[q]) * pm_d[None, :, q] for q in range(_XI_FAR.size)]
    wp_q_list = [float(_W_FAR[q]) * pp_d[None, :, q] for q in range(_XI_FAR.size)]
    dm_q_list = [float(_W_FAR[q]) * dpm_d[None, :, q] for q in range(_XI_FAR.size)]
    dp_q_list = [float(_W_FAR[q]) * dpp_d[None, :, q] for q in range(_XI_FAR.size)]

    z2_dev = xp.empty((2 * n, 2 * n), dtype=xp.complex128)

    if has_cuda_raw_kernel(xp):
        kern = get_cuda_kernel(xp, "emfb_cuda_pws_far_z2")
        wm_d = xp.asarray(np.ascontiguousarray(0.5 * pm_f, dtype=np.float64))
        wp_d = xp.asarray(np.ascontiguousarray(0.5 * pp_f, dtype=np.float64))
        dm_d = xp.asarray(np.ascontiguousarray(0.5 * dpm_f, dtype=np.float64))
        dp_d = xp.asarray(np.ascontiguousarray(0.5 * dpp_f, dtype=np.float64))
        omega_mu0 = float(omega) * MU0
        inv_omega_eps0 = 1.0 / (float(omega) * EPS0)
        for r0 in range(0, n, step):
            r1 = min(r0 + step, n)
            nb = r1 - r0
            grid = (math.ceil(n / 16), math.ceil(nb / 16))
            kern(
                grid,
                (16, 16),
                (
                    n,
                    r0,
                    nb,
                    k_f,
                    omega_mu0,
                    inv_omega_eps0,
                    float(scalar_sign),
                    los_d,
                    his_d,
                    los_s_d,
                    his_s_d,
                    tans_d,
                    cur_tans_s_d,
                    lengths_d,
                    radii_d,
                    wm_d,
                    wp_d,
                    dm_d,
                    dp_d,
                    z2_dev,
                ),
            )
    else:
        for r0 in range(0, n, step):
            r1 = min(r0 + step, n)
            rows = slice(r0, r1)
            nb = r1 - r0
            a2_pair = xp.outer(radii_d[rows], radii_d)
            v00 = xp.zeros((nb, n), dtype=xp.complex128)
            v01 = xp.zeros((nb, n), dtype=xp.complex128)
            v10 = xp.zeros((nb, n), dtype=xp.complex128)
            v11 = xp.zeros((nb, n), dtype=xp.complex128)
            s00 = xp.zeros((nb, n), dtype=xp.complex128)
            s01 = xp.zeros((nb, n), dtype=xp.complex128)
            s10 = xp.zeros((nb, n), dtype=xp.complex128)
            s11 = xp.zeros((nb, n), dtype=xp.complex128)

            for p in range(_XI_FAR.size):
                xp_m = los_d[rows] + float(_XI_FAR[p]) * d_m_all[rows]
                wp = float(_W_FAR[p])
                wm_p = wp * pm_d[rows, p : p + 1]
                wp_p = wp * pp_d[rows, p : p + 1]
                dm_p = wp * dpm_d[rows, p : p + 1]
                dp_p = wp * dpp_d[rows, p : p + 1]
                for q in range(_XI_FAR.size):
                    xp_n = xp_n_list[q]
                    dx = xp_m[:, 0:1] - xp_n[None, :, 0]
                    dy = xp_m[:, 1:2] - xp_n[None, :, 1]
                    dz = xp_m[:, 2:3] - xp_n[None, :, 2]
                    r = xp.sqrt(dx * dx + dy * dy + dz * dz + a2_pair)
                    g = xp.exp(-1j * k_f * r) * (inv4pi / r)
                    v00 += (wm_p * wm_q_list[q]) * g
                    v01 += (wm_p * wp_q_list[q]) * g
                    v10 += (wp_p * wm_q_list[q]) * g
                    v11 += (wp_p * wp_q_list[q]) * g
                    s00 += (dm_p * dm_q_list[q]) * g
                    s01 += (dm_p * dp_q_list[q]) * g
                    s10 += (dp_p * dm_q_list[q]) * g
                    s11 += (dp_p * dp_q_list[q]) * g

            tan_dot = tans_d[rows] @ cur_tans_s_d.T
            c_v = jw_mu * xp.outer(lengths_d[rows], lengths_d) * tan_dot
            z2_dev[2 * r0 : 2 * r1 : 2, 0::2] = c_v * v00 + c_s * s00
            z2_dev[2 * r0 : 2 * r1 : 2, 1::2] = c_v * v01 + c_s * s01
            z2_dev[2 * r0 + 1 : 2 * r1 : 2, 0::2] = c_v * v10 + c_s * s10
            z2_dev[2 * r0 + 1 : 2 * r1 : 2, 1::2] = c_v * v11 + c_s * s11

    if not (bool(xp.isfinite(z2_dev.real).all()) and bool(xp.isfinite(z2_dev.imag).all())):
        raise xp.linalg.LinAlgError(
            "PWS far-field matrix contains non-finite entries — model or kernel failure"
        )
    z2_host = _to_host(xp, z2_dev)
    acc.d2h_bytes += z2_host.nbytes
    n_blocks = math.ceil(n / step)
    acc.notes.append(f"pws_far blocks: {n_blocks}")
    return z2_host


def assemble_rwg_far_s0_device(
    cents_o: np.ndarray,
    areas_o: np.ndarray,
    cents_s: np.ndarray,
    areas_s: np.ndarray,
    k: float,
    xp,
    *,
    block_rows: int | None = None,
    accounting: TransferAccounting | None = None,
) -> np.ndarray:
    """Assemble the ``(T, T)`` FP64 far-field RWG Green's matrix on device."""
    acc = accounting if accounting is not None else TransferAccounting()
    t = int(areas_o.shape[0])
    step = t if block_rows is None or block_rows <= 0 else int(block_rows)

    def _upload(arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.float64)
        acc.h2d_bytes += a.nbytes
        return xp.asarray(a)

    co_d = _upload(cents_o)
    ao_d = _upload(areas_o)
    cs_d = _upload(cents_s)
    as_d = _upload(areas_s)
    inv4pi = 1.0 / (4.0 * math.pi)
    k_f = float(k)

    s0_dev = xp.empty((t, t), dtype=xp.complex128)
    for r0 in range(0, t, step):
        r1 = min(r0 + step, t)
        rows = slice(r0, r1)
        dx = co_d[rows, 0:1] - cs_d[None, :, 0]
        dy = co_d[rows, 1:2] - cs_d[None, :, 1]
        dz = co_d[rows, 2:3] - cs_d[None, :, 2]
        r_c = xp.sqrt(dx * dx + dy * dy + dz * dz)
        g_c = xp.where(
            r_c > 0.0,
            xp.exp(-1j * k_f * r_c) * (inv4pi / xp.maximum(r_c, 1.0e-30)),
            0.0,
        )
        s0_dev[rows, :] = xp.outer(ao_d[rows], as_d) * g_c

    s0_host = _to_host(xp, s0_dev)
    acc.d2h_bytes += s0_host.nbytes
    return s0_host


def _sparse_rwg_sheet_loss_triplets(
    edges: list[RwgEdge],
    verts: np.ndarray,
    tris: np.ndarray,
    areas: np.ndarray,
    z_s: complex,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build unique ``(rows, cols, vals)`` for sparse metallic sheet loss."""
    tri_owners: dict[int, list[tuple[int, float, np.ndarray]]] = {}
    for idx, e in enumerate(edges):
        tri_owners.setdefault(e.t_plus, []).append(
            (idx, +e.length / (2.0 * areas[e.t_plus]), verts[e.opp_plus])
        )
        if e.t_minus >= 0:
            tri_owners.setdefault(e.t_minus, []).append(
                (idx, -e.length / (2.0 * areas[e.t_minus]), verts[e.opp_minus])
            )
    accum: dict[tuple[int, int], complex] = {}
    for ti, owners in tri_owners.items():
        v0 = verts[tris[ti, 0]]
        v1 = verts[tris[ti, 1]]
        v2 = verts[tris[ti, 2]]
        area = float(areas[ti])
        qpts = (
            _BARY7[:, 0:1] * v0[None, :]
            + _BARY7[:, 1:2] * v1[None, :]
            + _BARY7[:, 2:3] * v2[None, :]
        )
        for p_idx, c_p, r_p in owners:
            fp = c_p * (qpts - r_p[None, :])
            for q_idx, c_q, r_q in owners:
                fq = c_q * (qpts - r_q[None, :])
                dot_val = area * float(np.sum(_W7 * np.sum(fp * fq, axis=-1)))
                key = (p_idx, q_idx)
                accum[key] = accum.get(key, 0.0j) + z_s * dot_val
    if not accum:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.complex128),
        )
    rows = np.fromiter((k[0] for k in accum), dtype=np.int32, count=len(accum))
    cols = np.fromiter((k[1] for k in accum), dtype=np.int32, count=len(accum))
    vals = np.fromiter(accum.values(), dtype=np.complex128, count=len(accum))
    return rows, cols, vals


def assemble_rwg_impedance_device(
    verts: np.ndarray,
    tris: np.ndarray,
    edges: list[RwgEdge],
    freq_hz: float,
    xp,
    *,
    ground_mode: str = "free",
    sigma_s_per_m: float | None = None,
    accounting: TransferAccounting | None = None,
) -> tuple[object, float, int]:
    """Assemble the complete ``(M, M)`` FP64 RWG impedance matrix ON DEVICE.

    Runs far-field S0, exact analytic FP64 Wilton 1/R near-field moments, and
    direct + optional PEC-image edge accumulation entirely on the CUDA device
    with zero ``(M, M)`` host round-trips. Returns ``(z_dev, z_sym, n_calls)``.
    """
    acc = accounting if accounting is not None else TransferAccounting()
    m = len(edges)
    n_t = int(tris.shape[0])
    if m == 0 or n_t == 0:
        return xp.zeros((m, m), dtype=xp.complex128), 0.0, 0

    k = 2.0 * math.pi * float(freq_hz) / C0
    omega = 2.0 * math.pi * float(freq_hz)
    c_v = 1j * omega * MU0 / 4.0
    c_s = 1.0 / (1j * omega * EPS0)

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    cents = (v0 + v1 + v2) / 3.0
    diams = np.maximum(
        np.maximum(
            np.linalg.norm(v1 - v0, axis=-1),
            np.linalg.norm(v2 - v1, axis=-1),
        ),
        np.linalg.norm(v0 - v2, axis=-1),
    )

    tp = np.array([e.t_plus for e in edges], dtype=np.int32)
    tm = np.array([e.t_minus for e in edges], dtype=np.int32)
    op = np.array([e.opp_plus for e in edges], dtype=np.int64)
    om = np.array([e.opp_minus for e in edges], dtype=np.int64)
    el = np.array([e.length for e in edges], dtype=np.float64)

    has_minus = tm >= 0
    safe_tm = np.where(has_minus, tm, 0)
    safe_om = np.where(has_minus, om, 0)

    e_scp = np.ascontiguousarray(el / areas[tp], dtype=np.float64)
    e_scm = np.ascontiguousarray(
        np.where(has_minus, -el / areas[safe_tm], 0.0), dtype=np.float64
    )
    up_o = np.ascontiguousarray(cents[tp] - verts[op], dtype=np.float64)
    um_o = np.ascontiguousarray(cents[safe_tm] - verts[safe_om], dtype=np.float64)

    def _up(arr: np.ndarray, dtype=np.float64):
        a = np.ascontiguousarray(arr, dtype=dtype)
        acc.h2d_bytes += a.nbytes
        return xp.asarray(a)

    lv0_o_d = _up(v0 - cents)
    lv1_o_d = _up(v1 - cents)
    lv2_o_d = _up(v2 - cents)
    co_d = _up(cents)
    ao_d = _up(areas)
    do_d = _up(diams)

    tp_d = _up(tp, np.int32)
    tm_d = _up(tm, np.int32)
    scp_d = _up(e_scp)
    scm_d = _up(e_scm)
    upo_d = _up(up_o)
    umo_d = _up(um_o)

    s0_d = xp.empty((n_t, n_t), dtype=xp.complex128)
    nslot_d = xp.empty((n_t, n_t), dtype=xp.int32)
    npair_d = xp.empty((n_t * n_t, 2), dtype=xp.uint32)
    ncnt_d = xp.zeros(1, dtype=xp.uint32)
    z_dev = xp.empty((m, m), dtype=xp.complex128)

    k_far = get_cuda_kernel(xp, "emfb_cuda_rwg_far_and_near")
    k_wilton = get_cuda_kernel(xp, "emfb_cuda_rwg_near_wilton")
    k_accum = get_cuda_kernel(xp, "emfb_cuda_rwg_accumulate_z")

    kernel_calls = 0

    def _run_pass(
        add_to_z: int,
        cv_val: complex,
        cs_val: complex,
        lv0_s_d,
        lv1_s_d,
        lv2_s_d,
        cs_d,
        ups_d,
        ums_d,
    ) -> None:
        nonlocal kernel_calls
        ncnt_d.fill(0)
        g_far = (math.ceil(n_t / 16), math.ceil(n_t / 16))
        k_far(
            g_far,
            (16, 16),
            (
                n_t,
                n_t,
                float(k),
                float(_NEAR_DIAM_FACTOR),
                co_d,
                ao_d,
                do_d,
                cs_d,
                ao_d,
                do_d,
                s0_d,
                nslot_d,
                npair_d,
                ncnt_d,
            ),
        )
        kernel_calls += 1
        n_near = int(_to_host(xp, ncnt_d)[0])
        acc.d2h_bytes += 4

        alloc_n = max(n_near, 1)
        sm_d = xp.empty((alloc_n, 3), dtype=xp.complex128)
        sn_d = xp.empty((alloc_n, 3), dtype=xp.complex128)
        dd_d = xp.empty(alloc_n, dtype=xp.complex128)

        if n_near > 0:
            blk_w = 128
            g_w = (math.ceil(n_near / blk_w),)
            k_wilton(
                g_w,
                (blk_w,),
                (
                    n_t,
                    np.uint32(n_near),
                    float(k),
                    npair_d,
                    lv0_o_d,
                    lv1_o_d,
                    lv2_o_d,
                    co_d,
                    ao_d,
                    lv0_s_d,
                    lv1_s_d,
                    lv2_s_d,
                    cs_d,
                    ao_d,
                    s0_d,
                    sm_d,
                    sn_d,
                    dd_d,
                ),
            )
            kernel_calls += 1

        g_acc = (math.ceil(m / 16), math.ceil(m / 16))
        k_accum(
            g_acc,
            (16, 16),
            (
                m,
                n_t,
                int(add_to_z),
                float(cv_val.real),
                float(cv_val.imag),
                float(cs_val.real),
                float(cs_val.imag),
                tp_d,
                tm_d,
                scp_d,
                scm_d,
                upo_d,
                umo_d,
                ups_d,
                ums_d,
                s0_d,
                nslot_d,
                sm_d,
                sn_d,
                dd_d,
                z_dev,
            ),
        )
        kernel_calls += 1

    _run_pass(0, c_v, c_s, lv0_o_d, lv1_o_d, lv2_o_d, co_d, upo_d, umo_d)

    if ground_mode in ("perfect", "real"):
        flip = _IMAGE_FLIP[None, :]
        lv0_i_d = _up((v0 - cents) * flip)
        lv1_i_d = _up((v1 - cents) * flip)
        lv2_i_d = _up((v2 - cents) * flip)
        ci_d = _up(cents * flip)
        ups_i_d = _up(up_o * flip)
        ums_i_d = _up(um_o * flip)
        _run_pass(1, -c_v, -c_s, lv0_i_d, lv1_i_d, lv2_i_d, ci_d, ups_i_d, ums_i_d)

    if sigma_s_per_m is not None and sigma_s_per_m > 0.0:
        z_s = surface_sheet_impedance(omega, sigma_s_per_m)
        rows, cols, vals = _sparse_rwg_sheet_loss_triplets(
            edges, verts, tris, areas, z_s
        )
        if rows.size > 0:
            rows_d = _up(rows, np.int32)
            cols_d = _up(cols, np.int32)
            vals_d = _up(vals, np.complex128)
            z_dev[rows_d, cols_d] += vals_d

    if not (bool(xp.isfinite(z_dev.real).all()) and bool(xp.isfinite(z_dev.imag).all())):
        raise xp.linalg.LinAlgError(
            "RWG 3D CUDA impedance matrix contains non-finite entries"
        )

    z_max = float(xp.max(xp.abs(z_dev))) if z_dev.size else 0.0
    z_sym = (
        float(xp.max(xp.abs(z_dev - z_dev.T))) / z_max if z_max > 0.0 else 0.0
    )
    acc.d2h_bytes += 16
    z_dev = 0.5 * (z_dev + z_dev.T)
    acc.notes.append("rwg_full_gpu_fp64")
    return z_dev, z_sym, kernel_calls


def assemble_impedance_device(
    model: DiscretizedModel,
    xp,
    *,
    block_rows: int | None = None,
    accounting: TransferAccounting | None = None,
):
    """Assemble frozen M1 pulse-basis Z [ohm] as an ``xp`` array.

    ``block_rows=None`` -> single full block; otherwise row tiles of at
    most ``block_rows`` (bounded workspace ~ 4 * block_rows * N complex).
    """
    acc = accounting if accounting is not None else TransferAccounting()
    if model.ground_mode == "real" and model.ground_impedance_mode == "sommerfeld":
        raise NotImplementedError(
            "gpu_dense assembly: ground_impedance_mode 'sommerfeld' stays CPU-only "
            "at M3 (the Sommerfeld remainder Q is scipy quadrature) — "
            "docs/GPU_BASELINE.md §4"
        )

    dev_arrays = {}
    for name in _GEOM_ARRAYS:
        arr = getattr(model, name)
        acc.h2d_bytes += arr.nbytes
        dev_arrays[name] = xp.asarray(arr)
    los, his, mids = dev_arrays["los"], dev_arrays["his"], dev_arrays["mids"]
    tans, radii, lengths = dev_arrays["tangents"], dev_arrays["radii"], dev_arrays["lengths"]
    k, omega, n = model.k, model.omega, model.n_segments

    pec_image_ground = model.ground_mode == "perfect" or (
        model.ground_mode == "real" and model.ground_impedance_mode == "pec"
    )

    z = xp.empty((n, n), dtype=xp.complex128)
    step = n if block_rows is None or block_rows <= 0 else int(block_rows)
    for start in range(0, n, step):
        rows = slice(start, min(start + step, n))
        zv, zs = free_z_block(xp, los, his, mids, tans, lengths, radii, k, omega, rows)
        block = zv + zs
        if pec_image_ground:
            zv_i, zs_i = image_z_block(
                xp, los, his, mids, tans, lengths, radii, k, omega, rows
            )
            block = block + zv_i + zs_i
        z[rows, :] = block

    if not (bool(xp.isfinite(z.real).all()) and bool(xp.isfinite(z.imag).all())):
        raise xp.linalg.LinAlgError(
            "impedance matrix contains non-finite entries — model or kernel failure"
        )
    n_blocks = math.ceil(n / step)
    acc.notes.append(f"assembly blocks: {n_blocks}")
    return z
