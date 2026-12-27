"""Zero-copy ``ctypes`` bridge to the optional Rust ``emfieldbench_native`` library.

Pure headless core (zero Qt/VTK imports). When the compiled shared library
(``libemfieldbench_native.{dylib,so}`` or ``emfieldbench_native.dll``) is
present and enabled, CPU matrix assembly (RWG 3D surfaces, PWS thin wires) and
CPU 3D far-field integrals execute in multi-threaded FP64 Rust honoring
:func:`emfieldbench.core.parallel.resolved_cpu_workers`.

If the library is absent or disabled via ``EMFB_NATIVE_RUST=0`` or
:func:`set_native_rust_enabled`, every helper returns ``None`` and callers fall
back transparently to the verified pure-Python NumPy implementation.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .parallel import in_parallel_worker, resolved_cpu_workers

_EXPECTED_ABI_VERSION = 2
_c_double_p = ctypes.POINTER(ctypes.c_double)
_c_int64_p = ctypes.POINTER(ctypes.c_int64)
_c_size_p = ctypes.POINTER(ctypes.c_size_t)


def _rust_threads() -> int:
    """Return thread budget for Rust kernels without nesting oversubscription."""
    return 1 if in_parallel_worker() else int(resolved_cpu_workers())

_RUNTIME_ENABLED: bool | None = None
_LOADED_LIB: ctypes.CDLL | None = None
_LOADED_PATH: Path | None = None
_LOAD_ATTEMPTED: bool = False
_LOAD_ERROR: str | None = None


def _platform_lib_names() -> tuple[str, ...]:
    if sys.platform == "darwin":
        return ("libemfieldbench_native.dylib",)
    if sys.platform == "win32":
        return ("emfieldbench_native.dll", "libemfieldbench_native.dll")
    return ("libemfieldbench_native.so",)


def _candidate_library_paths() -> list[Path]:
    pkg_root = Path(__file__).resolve().parent.parent  # src/emfieldbench
    repo_root = pkg_root.parent.parent
    names = _platform_lib_names()
    dirs: list[Path] = []

    env_path = (
        os.environ.get("EMFB_NATIVE_RUST_PATH", "").strip()
        or os.environ.get("AFB_NATIVE_RUST_PATH", "").strip()
    )
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return [p]
        if p.is_dir():
            dirs.append(p)

    # PyInstaller frozen bundle location
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        dirs.append(Path(meipass) / "emfieldbench" / "_native")
        dirs.append(Path(meipass))

    # Installed package & local dev build locations
    dirs.append(pkg_root / "_native")
    dirs.append(repo_root / "native" / "emfieldbench_native" / "target" / "release")

    out: list[Path] = []
    for d in dirs:
        for name in names:
            cand = d / name
            if cand.is_file():
                out.append(cand)
    return out


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.emfb_native_abi_version.argtypes = []
    lib.emfb_native_abi_version.restype = ctypes.c_uint32

    lib.emfb_rwg_assemble_z.argtypes = [
        _c_double_p,      # verts
        ctypes.c_size_t,  # n_verts
        _c_int64_p,       # tris
        ctypes.c_size_t,  # n_tris
        _c_int64_p,       # edge_tp
        _c_int64_p,       # edge_tm
        _c_int64_p,       # edge_op
        _c_int64_p,       # edge_om
        _c_double_p,      # edge_len
        ctypes.c_size_t,  # m
        ctypes.c_double,  # k
        ctypes.c_double,  # c_v_re
        ctypes.c_double,  # c_v_im
        ctypes.c_double,  # c_s_re
        ctypes.c_double,  # c_s_im
        ctypes.c_int32,   # has_image
        ctypes.c_double,  # zs_re
        ctypes.c_double,  # zs_im
        ctypes.c_size_t,  # n_threads
        _c_double_p,      # z_out
    ]
    lib.emfb_rwg_assemble_z.restype = ctypes.c_int32

    lib.emfb_rwg_eval_block.argtypes = [
        _c_double_p,      # verts
        ctypes.c_size_t,  # n_verts
        _c_int64_p,       # tris
        ctypes.c_size_t,  # n_tris
        _c_int64_p,       # edge_tp
        _c_int64_p,       # edge_tm
        _c_int64_p,       # edge_op
        _c_int64_p,       # edge_om
        _c_double_p,      # edge_len
        ctypes.c_size_t,  # m
        _c_int64_p,       # row_edges
        ctypes.c_size_t,  # n_rows
        _c_int64_p,       # col_edges
        ctypes.c_size_t,  # n_cols
        ctypes.c_double,  # k
        ctypes.c_double,  # c_v_re
        ctypes.c_double,  # c_v_im
        ctypes.c_double,  # c_s_re
        ctypes.c_double,  # c_s_im
        ctypes.c_int32,   # has_image
        ctypes.c_double,  # zs_re
        ctypes.c_double,  # zs_im
        ctypes.c_size_t,  # n_threads
        _c_double_p,      # out_blk
    ]
    lib.emfb_rwg_eval_block.restype = ctypes.c_int32

    lib.emfb_pws_segment_blocks.argtypes = [
        _c_double_p,      # los
        _c_double_p,      # his
        _c_double_p,      # mids
        _c_double_p,      # tans
        _c_double_p,      # los_s
        _c_double_p,      # his_s
        _c_double_p,      # mids_s
        _c_double_p,      # cur_tans_s
        _c_double_p,      # lengths
        _c_double_p,      # radii
        ctypes.c_size_t,  # n
        ctypes.c_double,  # k
        ctypes.c_double,  # omega
        ctypes.c_double,  # scalar_sign
        ctypes.c_int32,   # exact_cylinder
        ctypes.c_double,  # mu0
        ctypes.c_double,  # eps0
        ctypes.c_size_t,  # n_threads
        _c_double_p,      # z2_out
    ]
    lib.emfb_pws_segment_blocks.restype = ctypes.c_int32

    lib.emfb_pws_rect_blocks.argtypes = [
        _c_double_p,      # los_m
        _c_double_p,      # his_m
        _c_double_p,      # mids_m
        _c_double_p,      # tans_m
        _c_double_p,      # lengths_m
        _c_double_p,      # radii_m
        ctypes.c_size_t,  # nm
        _c_double_p,      # los_s
        _c_double_p,      # his_s
        _c_double_p,      # mids_s
        _c_double_p,      # cur_tans_s
        _c_double_p,      # lengths_s
        _c_double_p,      # radii_s
        ctypes.c_size_t,  # ns
        ctypes.c_double,  # k
        ctypes.c_double,  # omega
        ctypes.c_double,  # scalar_sign
        ctypes.c_int32,   # exact_cylinder
        ctypes.c_double,  # mu0
        ctypes.c_double,  # eps0
        ctypes.c_size_t,  # n_threads
        _c_double_p,      # z2_out
    ]
    lib.emfb_pws_rect_blocks.restype = ctypes.c_int32

    lib.emfb_rwg_far_field_nvec.argtypes = [
        _c_double_p,      # r_hat
        _c_double_p,      # cents
        _c_double_p,      # mom
        ctypes.c_size_t,  # n_dirs
        ctypes.c_size_t,  # n_src
        ctypes.c_double,  # k
        ctypes.c_size_t,  # n_threads
        _c_double_p,      # out_nvec
    ]
    lib.emfb_rwg_far_field_nvec.restype = ctypes.c_int32

    lib.emfb_wire_far_field_nvec.argtypes = [
        _c_double_p,      # r_hat
        _c_double_p,      # mids
        _c_double_p,      # tans
        _c_double_p,      # kl_inv2pi
        _c_double_p,      # scaled_tans
        ctypes.c_size_t,  # n_dirs
        ctypes.c_size_t,  # n_segs
        ctypes.c_double,  # k
        ctypes.c_size_t,  # n_threads
        _c_double_p,      # out_nvec
    ]
    lib.emfb_wire_far_field_nvec.restype = ctypes.c_int32

    lib.emfb_wire_radiation_power_sum.argtypes = [
        _c_double_p,      # r_hat
        _c_double_p,      # weights
        _c_double_p,      # mids
        _c_double_p,      # tans
        _c_double_p,      # kl_inv2pi
        _c_double_p,      # scaled_tans
        ctypes.c_size_t,  # n_dirs
        ctypes.c_size_t,  # n_segs
        ctypes.c_double,  # k
        ctypes.c_size_t,  # n_threads
        _c_double_p,      # out_sum
    ]
    lib.emfb_wire_radiation_power_sum.restype = ctypes.c_int32

    lib.emfb_sommerfeld_assemble_q.argtypes = [
        _c_double_p,      # nodes
        _c_double_p,      # tang
        _c_double_p,      # w_basis
        ctypes.c_size_t,  # n_seg
        ctypes.c_size_t,  # n_basis
        ctypes.c_size_t,  # q_pts
        ctypes.c_double,  # ground_z
        ctypes.c_double,  # k2
        ctypes.c_double,  # r_break
        ctypes.c_double,  # r_near
        ctypes.c_double,  # r1_max
        _c_double_p,      # reg_r0
        _c_double_p,      # reg_dr
        _c_size_p,        # reg_nr
        _c_double_p,      # reg_th0
        _c_double_p,      # reg_dth
        _c_size_p,        # reg_nth
        _c_size_p,        # reg_offsets
        _c_double_p,      # reg_vals_flat
        ctypes.c_size_t,  # total_vals_complex
        ctypes.c_size_t,  # n_regions
        ctypes.c_size_t,  # n_threads
        _c_double_p,      # q_out
    ]
    lib.emfb_sommerfeld_assemble_q.restype = ctypes.c_int32


def _env_enabled() -> bool:
    raw = (
        os.environ.get("EMFB_NATIVE_RUST", "").strip().lower()
        or os.environ.get("AFB_NATIVE_RUST", "").strip().lower()
    )
    return raw not in ("0", "false", "no", "off")


def is_native_rust_enabled() -> bool:
    """Return True if native Rust acceleration is allowed by runtime/env flags."""
    if _RUNTIME_ENABLED is not None:
        return bool(_RUNTIME_ENABLED)
    return _env_enabled()


def set_native_rust_enabled(enabled: bool | None) -> None:
    """Enable, disable, or reset (``None``) runtime Rust acceleration override."""
    global _RUNTIME_ENABLED
    _RUNTIME_ENABLED = None if enabled is None else bool(enabled)


def _load_library() -> ctypes.CDLL | None:
    global _LOADED_LIB, _LOADED_PATH, _LOAD_ATTEMPTED, _LOAD_ERROR
    if not is_native_rust_enabled():
        return None
    if _LOAD_ATTEMPTED:
        return _LOADED_LIB
    _LOAD_ATTEMPTED = True
    for cand in _candidate_library_paths():
        try:
            lib = ctypes.CDLL(str(cand))
            _configure_signatures(lib)
            ver = int(lib.emfb_native_abi_version())
            if ver != _EXPECTED_ABI_VERSION:
                _LOAD_ERROR = f"ABI mismatch: got {ver}, expected {_EXPECTED_ABI_VERSION}"
                continue
            _LOADED_LIB = lib
            _LOADED_PATH = cand
            _LOAD_ERROR = None
            return _LOADED_LIB
        except OSError as exc:
            _LOAD_ERROR = str(exc)
    return None


def is_native_rust_available() -> bool:
    """Return True when the native Rust library is loaded and enabled."""
    return _load_library() is not None


def native_rust_status() -> dict[str, Any]:
    """Return structured diagnostic status for CLI/GUI/tests."""
    lib = _load_library()
    return {
        "enabled": is_native_rust_enabled(),
        "available": lib is not None,
        "abi_version": _EXPECTED_ABI_VERSION if lib is not None else None,
        "library_path": str(_LOADED_PATH) if _LOADED_PATH is not None else None,
        "error": _LOAD_ERROR,
    }


def _f64_ptr(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(_c_double_p)


def _i64_ptr(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(_c_int64_p)


def _size_ptr(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(_c_size_p)


def rust_rwg_assemble_z(
    verts: np.ndarray,
    tris: np.ndarray,
    edge_tp: np.ndarray,
    edge_tm: np.ndarray,
    edge_op: np.ndarray,
    edge_om: np.ndarray,
    edge_len: np.ndarray,
    k: float,
    c_v: complex,
    c_s: complex,
    *,
    has_image: bool = False,
    z_s: complex = 0.0j,
) -> np.ndarray | None:
    """Assemble ``(M, M)`` complex128 RWG impedance matrix in Rust, or ``None``."""
    lib = _load_library()
    if lib is None:
        return None
    m = int(edge_len.shape[0])
    n_tris = int(tris.shape[0])
    if m == 0 or n_tris == 0:
        return np.zeros((m, m), dtype=np.complex128)

    v_c = np.ascontiguousarray(verts, dtype=np.float64)
    t_c = np.ascontiguousarray(tris, dtype=np.int64)
    tp_c = np.ascontiguousarray(edge_tp, dtype=np.int64)
    tm_c = np.ascontiguousarray(edge_tm, dtype=np.int64)
    op_c = np.ascontiguousarray(edge_op, dtype=np.int64)
    om_c = np.ascontiguousarray(edge_om, dtype=np.int64)
    el_c = np.ascontiguousarray(edge_len, dtype=np.float64)

    z_out = np.empty((m, m), dtype=np.complex128)
    z_f64 = z_out.view(np.float64)
    rc = int(
        lib.emfb_rwg_assemble_z(
            _f64_ptr(v_c),
            int(v_c.shape[0]),
            _i64_ptr(t_c),
            n_tris,
            _i64_ptr(tp_c),
            _i64_ptr(tm_c),
            _i64_ptr(op_c),
            _i64_ptr(om_c),
            _f64_ptr(el_c),
            m,
            float(k),
            float(c_v.real),
            float(c_v.imag),
            float(c_s.real),
            float(c_s.imag),
            1 if has_image else 0,
            float(z_s.real),
            float(z_s.imag),
            _rust_threads(),
            _f64_ptr(z_f64),
        )
    )
    return z_out if rc == 0 else None


def rust_rwg_eval_block(
    verts: np.ndarray,
    tris: np.ndarray,
    edge_tp: np.ndarray,
    edge_tm: np.ndarray,
    edge_op: np.ndarray,
    edge_om: np.ndarray,
    edge_len: np.ndarray,
    row_edges: np.ndarray,
    col_edges: np.ndarray,
    k: float,
    c_v: complex,
    c_s: complex,
    *,
    has_image: bool = False,
    z_s: complex = 0.0j,
) -> np.ndarray | None:
    """Evaluate an arbitrary ``(n_rows, n_cols)`` 3D RWG sub-block in Rust."""
    lib = _load_library()
    if lib is None:
        return None
    m = int(edge_len.shape[0])
    n_tris = int(tris.shape[0])
    r_c = np.ascontiguousarray(row_edges, dtype=np.int64).ravel()
    c_c = np.ascontiguousarray(col_edges, dtype=np.int64).ravel()
    nr = int(r_c.shape[0])
    nc = int(c_c.shape[0])
    if nr == 0 or nc == 0 or m == 0 or n_tris == 0:
        return np.zeros((nr, nc), dtype=np.complex128)

    v_c = np.ascontiguousarray(verts, dtype=np.float64)
    t_c = np.ascontiguousarray(tris, dtype=np.int64)
    tp_c = np.ascontiguousarray(edge_tp, dtype=np.int64)
    tm_c = np.ascontiguousarray(edge_tm, dtype=np.int64)
    op_c = np.ascontiguousarray(edge_op, dtype=np.int64)
    om_c = np.ascontiguousarray(edge_om, dtype=np.int64)
    el_c = np.ascontiguousarray(edge_len, dtype=np.float64)

    out = np.empty((nr, nc), dtype=np.complex128)
    rc = int(
        lib.emfb_rwg_eval_block(
            _f64_ptr(v_c),
            int(v_c.shape[0]),
            _i64_ptr(t_c),
            n_tris,
            _i64_ptr(tp_c),
            _i64_ptr(tm_c),
            _i64_ptr(op_c),
            _i64_ptr(om_c),
            _f64_ptr(el_c),
            m,
            _i64_ptr(r_c),
            nr,
            _i64_ptr(c_c),
            nc,
            float(k),
            float(c_v.real),
            float(c_v.imag),
            float(c_s.real),
            float(c_s.imag),
            1 if has_image else 0,
            float(z_s.real),
            float(z_s.imag),
            _rust_threads(),
            _f64_ptr(out.view(np.float64)),
        )
    )
    return out if rc == 0 else None


def rust_pws_segment_blocks(
    los: np.ndarray,
    his: np.ndarray,
    mids: np.ndarray,
    tans: np.ndarray,
    los_s: np.ndarray,
    his_s: np.ndarray,
    mids_s: np.ndarray,
    cur_tans_s: np.ndarray,
    lengths: np.ndarray,
    radii: np.ndarray,
    k: float,
    omega: float,
    scalar_sign: float,
    exact_cylinder: bool,
    mu0: float,
    eps0: float,
) -> np.ndarray | None:
    """Assemble ``(2N, 2N)`` complex128 PWS segment blocks in Rust, or ``None``."""
    lib = _load_library()
    if lib is None:
        return None
    n = int(lengths.shape[0])
    if n == 0:
        return np.zeros((0, 0), dtype=np.complex128)

    los_c = np.ascontiguousarray(los, dtype=np.float64)
    his_c = np.ascontiguousarray(his, dtype=np.float64)
    mids_c = np.ascontiguousarray(mids, dtype=np.float64)
    tans_c = np.ascontiguousarray(tans, dtype=np.float64)
    los_sc = np.ascontiguousarray(los_s, dtype=np.float64)
    his_sc = np.ascontiguousarray(his_s, dtype=np.float64)
    mids_sc = np.ascontiguousarray(mids_s, dtype=np.float64)
    tans_sc = np.ascontiguousarray(cur_tans_s, dtype=np.float64)
    len_c = np.ascontiguousarray(lengths, dtype=np.float64)
    rad_c = np.ascontiguousarray(radii, dtype=np.float64)

    z2_out = np.empty((2 * n, 2 * n), dtype=np.complex128)
    z2_f64 = z2_out.view(np.float64)
    rc = int(
        lib.emfb_pws_segment_blocks(
            _f64_ptr(los_c),
            _f64_ptr(his_c),
            _f64_ptr(mids_c),
            _f64_ptr(tans_c),
            _f64_ptr(los_sc),
            _f64_ptr(his_sc),
            _f64_ptr(mids_sc),
            _f64_ptr(tans_sc),
            _f64_ptr(len_c),
            _f64_ptr(rad_c),
            n,
            float(k),
            float(omega),
            float(scalar_sign),
            1 if exact_cylinder else 0,
            float(mu0),
            float(eps0),
            _rust_threads(),
            _f64_ptr(z2_f64),
        )
    )
    return z2_out if rc == 0 else None


def rust_pws_rect_blocks(
    los_m: np.ndarray,
    his_m: np.ndarray,
    mids_m: np.ndarray,
    tans_m: np.ndarray,
    lengths_m: np.ndarray,
    radii_m: np.ndarray,
    los_s: np.ndarray,
    his_s: np.ndarray,
    mids_s: np.ndarray,
    cur_tans_s: np.ndarray,
    lengths_s: np.ndarray,
    radii_s: np.ndarray,
    k: float,
    omega: float,
    scalar_sign: float,
    exact_cylinder: bool,
    mu0: float,
    eps0: float,
) -> np.ndarray | None:
    """Assemble a rectangular ``(2M, 2S)`` PWS half-segment block in Rust."""
    lib = _load_library()
    if lib is None:
        return None
    nm = int(lengths_m.shape[0])
    ns = int(lengths_s.shape[0])
    if nm == 0 or ns == 0:
        return np.zeros((2 * nm, 2 * ns), dtype=np.complex128)

    los_mc = np.ascontiguousarray(los_m, dtype=np.float64)
    his_mc = np.ascontiguousarray(his_m, dtype=np.float64)
    mids_mc = np.ascontiguousarray(mids_m, dtype=np.float64)
    tans_mc = np.ascontiguousarray(tans_m, dtype=np.float64)
    len_mc = np.ascontiguousarray(lengths_m, dtype=np.float64)
    rad_mc = np.ascontiguousarray(radii_m, dtype=np.float64)

    los_sc = np.ascontiguousarray(los_s, dtype=np.float64)
    his_sc = np.ascontiguousarray(his_s, dtype=np.float64)
    mids_sc = np.ascontiguousarray(mids_s, dtype=np.float64)
    tans_sc = np.ascontiguousarray(cur_tans_s, dtype=np.float64)
    len_sc = np.ascontiguousarray(lengths_s, dtype=np.float64)
    rad_sc = np.ascontiguousarray(radii_s, dtype=np.float64)

    z2_out = np.empty((2 * nm, 2 * ns), dtype=np.complex128)
    rc = int(
        lib.emfb_pws_rect_blocks(
            _f64_ptr(los_mc),
            _f64_ptr(his_mc),
            _f64_ptr(mids_mc),
            _f64_ptr(tans_mc),
            _f64_ptr(len_mc),
            _f64_ptr(rad_mc),
            nm,
            _f64_ptr(los_sc),
            _f64_ptr(his_sc),
            _f64_ptr(mids_sc),
            _f64_ptr(tans_sc),
            _f64_ptr(len_sc),
            _f64_ptr(rad_sc),
            ns,
            float(k),
            float(omega),
            float(scalar_sign),
            1 if exact_cylinder else 0,
            float(mu0),
            float(eps0),
            _rust_threads(),
            _f64_ptr(z2_out.view(np.float64)),
        )
    )
    return z2_out if rc == 0 else None


def rust_rwg_far_field_nvec(
    r_hat: np.ndarray,
    cents: np.ndarray,
    mom: np.ndarray,
    k: float,
) -> np.ndarray | None:
    """Compute ``(K, 3)`` complex128 RWG far-field radiation vector in Rust."""
    lib = _load_library()
    if lib is None:
        return None
    n_dirs = int(r_hat.shape[0])
    n_src = int(cents.shape[0])
    if n_dirs == 0 or n_src == 0:
        return np.zeros((n_dirs, 3), dtype=np.complex128)

    rh_c = np.ascontiguousarray(r_hat, dtype=np.float64)
    ce_c = np.ascontiguousarray(cents, dtype=np.float64)
    mo_c = np.ascontiguousarray(mom, dtype=np.complex128)
    out = np.empty((n_dirs, 3), dtype=np.complex128)
    rc = int(
        lib.emfb_rwg_far_field_nvec(
            _f64_ptr(rh_c),
            _f64_ptr(ce_c),
            _f64_ptr(mo_c.view(np.float64)),
            n_dirs,
            n_src,
            float(k),
            _rust_threads(),
            _f64_ptr(out.view(np.float64)),
        )
    )
    return out if rc == 0 else None


def rust_wire_far_field_nvec(
    r_hat: np.ndarray,
    mids: np.ndarray,
    tans: np.ndarray,
    kl_inv2pi: np.ndarray,
    scaled_tans: np.ndarray,
    k: float,
) -> np.ndarray | None:
    """Compute ``(K, 3)`` complex128 thin-wire far-field radiation vector in Rust."""
    lib = _load_library()
    if lib is None:
        return None
    n_dirs = int(r_hat.shape[0])
    n_segs = int(mids.shape[0])
    if n_dirs == 0 or n_segs == 0:
        return np.zeros((n_dirs, 3), dtype=np.complex128)

    rh_c = np.ascontiguousarray(r_hat, dtype=np.float64)
    mi_c = np.ascontiguousarray(mids, dtype=np.float64)
    ta_c = np.ascontiguousarray(tans, dtype=np.float64)
    kl_c = np.ascontiguousarray(kl_inv2pi, dtype=np.float64)
    st_c = np.ascontiguousarray(scaled_tans, dtype=np.complex128)
    out = np.empty((n_dirs, 3), dtype=np.complex128)
    rc = int(
        lib.emfb_wire_far_field_nvec(
            _f64_ptr(rh_c),
            _f64_ptr(mi_c),
            _f64_ptr(ta_c),
            _f64_ptr(kl_c),
            _f64_ptr(st_c.view(np.float64)),
            n_dirs,
            n_segs,
            float(k),
            _rust_threads(),
            _f64_ptr(out.view(np.float64)),
        )
    )
    return out if rc == 0 else None


def rust_wire_radiation_power_sum(
    r_hat: np.ndarray,
    weights: np.ndarray,
    mids: np.ndarray,
    tans: np.ndarray,
    kl_inv2pi: np.ndarray,
    scaled_tans: np.ndarray,
    k: float,
) -> float | None:
    """Compute ``sum w * |N_perp(r_hat)|^2`` directly in Rust without allocating ``N(r)``."""
    lib = _load_library()
    if lib is None:
        return None
    n_dirs = int(r_hat.shape[0])
    n_segs = int(mids.shape[0])
    if n_dirs == 0 or n_segs == 0:
        return 0.0

    rh_c = np.ascontiguousarray(r_hat, dtype=np.float64)
    w_c = np.ascontiguousarray(weights, dtype=np.float64)
    mi_c = np.ascontiguousarray(mids, dtype=np.float64)
    ta_c = np.ascontiguousarray(tans, dtype=np.float64)
    kl_c = np.ascontiguousarray(kl_inv2pi, dtype=np.float64)
    st_c = np.ascontiguousarray(scaled_tans, dtype=np.complex128)
    out_val = ctypes.c_double(0.0)
    rc = int(
        lib.emfb_wire_radiation_power_sum(
            _f64_ptr(rh_c),
            _f64_ptr(w_c),
            _f64_ptr(mi_c),
            _f64_ptr(ta_c),
            _f64_ptr(kl_c),
            _f64_ptr(st_c.view(np.float64)),
            n_dirs,
            n_segs,
            float(k),
            _rust_threads(),
            ctypes.byref(out_val),
        )
    )
    return float(out_val.value) if rc == 0 else None


def rust_sommerfeld_assemble_q(
    nodes: np.ndarray,
    tang: np.ndarray,
    w_basis: np.ndarray,
    ground_z: float,
    k2: float,
    grid: Any,
) -> np.ndarray | None:
    """Assemble ``(N*B, N*B)`` complex128 Sommerfeld remainder matrix in Rust.

    Returns ``None`` if Rust is disabled/unavailable or if any pair exceeds
    ``grid.r1_max`` (letting the caller use the Python asymptotic continuation).
    """
    lib = _load_library()
    if lib is None:
        return None
    regions = getattr(grid, "_regions", None)
    if not regions or len(regions) not in (4, 6):
        return None

    nodes_c = np.ascontiguousarray(nodes, dtype=np.float64)
    tang_c = np.ascontiguousarray(tang, dtype=np.float64)
    wb_c = np.ascontiguousarray(w_basis, dtype=np.float64)
    n_seg, n_basis, q_pts = (int(wb_c.shape[0]), int(wb_c.shape[1]), int(wb_c.shape[2]))
    if n_seg == 0 or n_basis == 0 or q_pts == 0:
        return np.zeros((n_seg * n_basis, n_seg * n_basis), dtype=np.complex128)
    if n_basis > 2:
        return None

    n_reg = len(regions)
    size_dtype = np.uintp
    reg_r0 = np.empty(n_reg, dtype=np.float64)
    reg_dr = np.empty(n_reg, dtype=np.float64)
    reg_nr = np.empty(n_reg, dtype=size_dtype)
    reg_th0 = np.empty(n_reg, dtype=np.float64)
    reg_dth = np.empty(n_reg, dtype=np.float64)
    reg_nth = np.empty(n_reg, dtype=size_dtype)
    reg_offsets = np.empty(n_reg, dtype=size_dtype)
    flat_chunks: list[np.ndarray] = []
    offset = 0
    for idx, reg in enumerate(regions):
        nr = int(reg["n_r"])
        nth = int(reg["n_th"])
        if nr < 4 or nth < 4:
            return None
        vals_c = np.ascontiguousarray(reg["vals"], dtype=np.complex128).ravel()
        reg_r0[idx] = float(reg["r0"])
        reg_dr[idx] = float(reg["dr"])
        reg_nr[idx] = nr
        reg_th0[idx] = float(reg["th0"])
        reg_dth[idx] = float(reg["dth"])
        reg_nth[idx] = nth
        reg_offsets[idx] = offset
        flat_chunks.append(vals_c)
        offset += int(vals_c.size)

    reg_vals_flat = np.concatenate(flat_chunks) if flat_chunks else np.empty(0, dtype=np.complex128)
    r1_max = float(grid.r1_max)
    r_near_eff = r1_max if n_reg <= 4 else float(grid.r_near)

    dim = n_seg * n_basis
    q_out = np.empty((dim, dim), dtype=np.complex128)
    rc = int(
        lib.emfb_sommerfeld_assemble_q(
            _f64_ptr(nodes_c),
            _f64_ptr(tang_c),
            _f64_ptr(wb_c),
            n_seg,
            n_basis,
            q_pts,
            float(ground_z),
            float(k2),
            float(grid.r_break),
            r_near_eff,
            r1_max,
            _f64_ptr(reg_r0),
            _f64_ptr(reg_dr),
            _size_ptr(reg_nr),
            _f64_ptr(reg_th0),
            _f64_ptr(reg_dth),
            _size_ptr(reg_nth),
            _size_ptr(reg_offsets),
            _f64_ptr(reg_vals_flat.view(np.float64)),
            int(reg_vals_flat.size),
            n_reg,
            _rust_threads(),
            _f64_ptr(q_out.view(np.float64)),
        )
    )
    return q_out if rc == 0 else None
