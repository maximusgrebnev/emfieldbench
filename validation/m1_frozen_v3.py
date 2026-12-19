"""m1_frozen_v3.py — frozen pulse-class thin-wire EFIE: generalised validation.

Candidate M1 formulation "AFB-EFIE-PULSE-1.0" (e^{+jwt} phasors, peak values, SI):

  Basis   : pulse (piecewise-constant current) per segment, direction p1 -> p2.
  Vector  : Zv[m,n] = j*w*mu0 * (t_m . t_n) * L_m * L_n * psi(|mid_m - mid_n|)
            midpoint-sampled reduced kernel (validated == momwire pulse class:
            specimen 70.89-8.67j vs published 70.9-8.7j; power balance closes).
  Scalar  : Zs[m,n] = [psi(hi_m,hi_n) - psi(lo_m,hi_n)
                       - psi(hi_m,lo_n) + psi(lo_m,lo_n)] / (j*w*eps0)
            MININEC-class four-corner charge-route window difference.
  psi(R)  = exp(-jkR) / (4*pi*R)
  Coincid : R < min(L_m,L_n)*1e-6  ->  psi_self(ell, a)
            psi_self = ln(ell/a)/(2*pi*ell) - j*k/(4*pi)
            ell = sqrt(L_a * L_b)  (geometric mean of owning segment lengths;
            for uniform segmentation this is exactly the segment length, so the
            validated toy constants are recovered bit-for-bit).
  Feed    : delta gap, V = 1 V across the feed segment (C0/B0/E0 pulse code).
  Junct   : endpoint clusters spanning >= 2 distinct wires carry one charge-
            conservation row  sum(I_in) = sum(I_out)  (MININEC Report 516 §2.2:
            bends are junctions; collinear interior nodes of one wire stay
            pulse-discontinuous, as in the pulse basis class). Reduced solve
            via structured elimination (sparse, feed-clean T).
  Ground  : "pec" (plane z=0): add image-source kernel terms. Image current
            vector = I*(-tx,-ty,+tz) at the mirrored position (vertical wires
            image in-phase — completes the centre-fed dipole; horizontal wires
            image reversed). Observation points stay physical.

Validation targets in __main__:
  V1  dipole regression: uniform ladder must equal m1_toy values to ~1e-9.
  V2  loop (card-003): Rr vs closed form eta0 k^4 A^2/(6 pi); power balance
      2*P_rad = Re(Zin); junction constraint on/off sensitivity.
  V3  monopole (card-002): PEC image kernel vs free space; arm ladder.
"""
from __future__ import annotations

import math
import sys

import numpy as np

C0 = 299792458.0
MU0 = 4e-7 * math.pi
EPS0 = 1.0 / (MU0 * C0 * C0)
ETA0 = MU0 * C0
# Toy-provenance rounded constants (m1_toy.py) — V1 runs both to separate
# structural fidelity from constant provenance (expected shift ~1e-6 ohm).
MU0_TOY = 1.25663706127e-6
EPS0_TOY = 8.8541878188e-12


# ---------------------------------------------------------------- psi kernel
def psi_mat(A, B, La, Lb, aa, ab, k):
    """psi(|A-B|) with analytic thin-wire coincidence.

    A (na,3), B (nb,3); La/Lb (na,)/(nb,) owning segment lengths;
    aa/ab owning radii (pair radius = sqrt(aa*ab)).
    """
    R = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)
    Rsafe = np.where(R > 0.0, R, 1.0)
    out = np.exp(-1j * k * R) / (4.0 * math.pi * Rsafe)
    a_pair = np.sqrt(np.outer(aa, ab))
    ell = np.sqrt(np.outer(La, Lb))
    thresh = np.minimum(La[:, None], Lb[None, :]) * 1e-6
    same = R < thresh
    coinc = np.log(ell / a_pair) / (2.0 * math.pi * ell) - 1j * k / (4.0 * math.pi)
    return np.where(same, coinc, out)


# ---------------------------------------------------------------- assembly
def uniform_wire(p1, p2, n):
    p1 = np.asarray(p1, float)
    p2 = np.asarray(p2, float)
    d = p2 - p1
    L = float(np.linalg.norm(d))
    t = d / L
    los, his, mids = [], [], []
    for i in range(n):
        s0, s1 = i * L / n, (i + 1) * L / n
        los.append(p1 + s0 * t)
        his.append(p1 + s1 * t)
        mids.append(p1 + 0.5 * (s0 + s1) * t)
    return np.array(los), np.array(his), np.array(mids), t, L / n


def assemble(wires, n_per_wire):
    """wires: list of (p1, p2, radius_m). Flat segment arrays + wire map."""
    all_lo, all_hi, all_mid, all_t, all_r = [], [], [], [], []
    wire_of = []
    for wi, (p1, p2, rad) in enumerate(wires):
        lo, hi, mid, t, dz = uniform_wire(p1, p2, n_per_wire)
        all_lo.append(lo)
        all_hi.append(hi)
        all_mid.append(mid)
        all_t.append(np.tile(t, (n_per_wire, 1)))
        all_r.append(np.full(n_per_wire, rad))
        wire_of.extend([wi] * n_per_wire)
    return (np.vstack(all_lo), np.vstack(all_hi), np.vstack(all_mid),
            np.vstack(all_t), np.concatenate(all_r), np.array(wire_of))


# ---------------------------------------------------------------- Z builder
def frozen_Z(los, his, mids, tans, radii, Ls, k, omega, ground="free"):
    N = len(mids)
    tt = tans @ tans.T
    Zv = 1j * omega * MU0 * np.outer(Ls, Ls) * tt * psi_mat(
        mids, mids, Ls, Ls, radii, radii, k)
    # Four-corner charge-route window difference (validated sign: toy matches
    # NEC-2-class published values, inductive reactance, power balance).
    Zs = (psi_mat(his, his, Ls, Ls, radii, radii, k)
          - psi_mat(los, his, Ls, Ls, radii, radii, k)
          - psi_mat(his, los, Ls, Ls, radii, radii, k)
          + psi_mat(los, los, Ls, Ls, radii, radii, k)) / (1j * omega * EPS0)
    Z = Zv + Zs
    if ground == "pec":
        flip = np.array([1.0, 1.0, -1.0])
        tfac = np.array([-1.0, -1.0, 1.0])
        los_i, his_i, mids_i = los * flip, his * flip, mids * flip
        tans_i = tans * tfac
        ti = tans @ tans_i.T
        # Vector image term: physical image current direction tans_i.  The
        # parametrisation direction of the mirrored segment is -tans_i (the
        # mirror flips z, the image rule flips x,y), so the basis amplitude in
        # the parametrisation is -I.  Vector term: direction x amplitude ->
        # the two sign flips cancel -> use tans_i directly.
        Zv_i = 1j * omega * MU0 * np.outer(Ls, Ls) * ti * psi_mat(
            mids, mids_i, Ls, Ls, radii, radii, k)
        # Scalar image term: routes through charges/continuity in the
        # mirror-segment parametrisation, whose current amplitude is -I.
        # Hence the overall MINUS sign relative to the direct-term bracket.
        Zs_i = -(psi_mat(his, his_i, Ls, Ls, radii, radii, k)
                 - psi_mat(los, his_i, Ls, Ls, radii, radii, k)
                 - psi_mat(his, los_i, Ls, Ls, radii, radii, k)
                 + psi_mat(los, los_i, Ls, Ls, radii, radii, k)) / (1j * omega * EPS0)
        Z = Z + Zv_i + Zs_i
    return Z


# ---------------------------------------------------------------- junctions
def junction_constraints(los, his, wire_of, tol_digits=9):
    """One charge-conservation row per endpoint cluster spanning >=2 wires.

    KCL at a node where wire A's hi end meets wire B's lo end:
        +I(A-hi segment) - I(B-lo segment) = 0.
    Collinear interior nodes of one wire stay pulse-discontinuous (as in the
    validated pulse basis class); only multi-wire nodes get a row.
    """
    N = len(los)
    pts = np.vstack([los, his])
    keys = np.round(pts, tol_digits)
    order = {}
    for i in range(len(pts)):
        key = tuple(keys[i])
        order.setdefault(key, []).append(i)
    rows = []
    for key, members in order.items():
        if len(members) < 2:
            continue
        segs = [m if m < N else m - N for m in members]
        sgn = [1.0 if m >= N else -1.0 for m in members]  # hi: +1, lo: -1
        wires_here = {wire_of[s] for s in segs}
        if len(wires_here) < 2:
            continue
        rows.append((segs, sgn))
    # compact constraint matrix over segment dofs only
    C = np.zeros((len(rows), N))
    for r, (segs, sgn) in enumerate(rows):
        for s, g in zip(segs, sgn):
            C[r, s] += g
    return C


def constraint_T(C):
    """Structured elimination: returns T (N x Nk), C @ T = 0, feed-clean."""
    n_con, N = C.shape
    A = C.astype(float).copy()
    pivots = []
    row = 0
    for col in range(N):
        if row >= n_con:
            break
        pr = None
        for r in range(row, n_con):
            if abs(A[r, col]) > 1e-12:
                pr = r
                break
        if pr is None:
            continue
        if pr != row:
            A[[row, pr]] = A[[pr, row]]
        A[row] /= A[row, col]
        for r in range(n_con):
            if r != row and abs(A[r, col]) > 1e-12:
                A[r] -= A[r, col] * A[row]
        pivots.append(col)
        row += 1
    indep = [c for c in range(N) if c not in set(pivots)]
    Nk = len(indep)
    T = np.zeros((N, Nk))
    for ki, c in enumerate(indep):
        T[c, ki] = 1.0
    for r, pc in enumerate(pivots):
        for ki, c in enumerate(indep):
            T[pc, ki] = -A[r, c]
    return T


# ---------------------------------------------------------------- radiation
_xg, _wg = np.polynomial.legendre.leggauss(400)
_u = _xg
_wu = _wg
_nphi = 720
_phi = (np.arange(_nphi) + 0.5) * (2 * math.pi / _nphi)
_wphi = 2 * math.pi / _nphi


def radiation_power(seg_a, seg_b, currents, kk):
    """Validated: infinitesimal dipole 0.078897 vs 0.078957; toy closes power.

    Full-sphere integral of |N_perp|^2 for the given (normalised) currents.
    NOTE: the planned "upper hemisphere of the real arm only" gate for PEC
    monopoles is REFUTED (2026-12-19 run: 2*P_upper = 10.72 vs Re(Zin) =
    39.94).  The physical upper-half field is E_arm + E_image, so the image
    current must be included; see V3 in main() for the correct gate.
    """
    N = len(currents)
    ct = _u[:, None] * np.ones((1, _nphi))
    wu = _wu
    cp = np.ones((_u.size, 1)) * np.cos(_phi)[None, :]
    sp = np.ones((_u.size, 1)) * np.sin(_phi)[None, :]
    st = np.sqrt(np.clip(1.0 - ct * ct, 0.0, None))
    rhat = np.stack([st * cp, st * sp, ct], axis=-1)
    rh = rhat.reshape(-1, 3)
    Nvec = np.zeros((rh.shape[0], 3), dtype=complex)
    for i in range(N):
        pa_ = seg_a[i]
        d = seg_b[i] - pa_
        L = float(np.linalg.norm(d))
        t = d / L
        ph_a = 1j * kk * (rh @ pa_)
        ph_b = 1j * kk * (rh @ (pa_ + d))
        kd = rh @ t
        with np.errstate(divide="ignore", invalid="ignore"):
            integ = np.where(
                np.abs(kd) > 1e-12,
                (np.exp(ph_b) - np.exp(ph_a))
                / (1j * kk * np.where(np.abs(kd) > 1e-12, kd, 1.0)),
                L * np.exp(ph_a),
            )
        Nvec += currents[i] * integ[:, None] * t[None, :]
    Ndot = np.sum(Nvec * rh, axis=1)
    Nperp2 = np.sum(np.abs(Nvec) ** 2, axis=1) - np.abs(Ndot) ** 2
    w = np.outer(wu, np.full(_nphi, _wphi)).reshape(-1)
    return (kk * kk * ETA0 / (32 * math.pi ** 2)) * float(np.real(np.dot(Nperp2, w)))


# ---------------------------------------------------------------- solver
def solve(wires, n_per_wire, feed, ground="free", junction=True, power=False):
    """feed: (wire_index, pulse) with pulse in C0/B0/E0. Returns (Zin, I, Z).

    power=True prints the radiation gate for free-space / complete structures:
    2*P_rad (currents normalised to I_feed = 1 A) vs Re(Zin).  PEC monopoles
    need the arm+image combined-segment gate computed in main() instead (the
    real-arm-only upper-hemisphere integral is refuted — see radiation_power).
    """
    los, his, mids, tans, radii, wire_of = assemble(wires, n_per_wire)
    N = len(los)
    # per-segment lengths
    d = his - los
    Ls = np.linalg.norm(d, axis=1)
    # feed segment index (per-wire pulse position)
    wcount = [int((wire_of == w).sum()) for w in range(int(wire_of.max()) + 1)]
    wi, pulse = feed
    base = int(np.searchsorted(np.cumsum([0] + wcount), wi))
    nw = wcount[wi]
    if pulse == "C0":
        assert nw % 2 == 1, "C0 needs odd per-wire segment count"
        fseg = base + nw // 2
    elif pulse == "B0":
        fseg = base
    elif pulse == "E0":
        fseg = base + nw - 1
    else:
        raise ValueError(pulse)

    Z = frozen_Z(los, his, mids, tans, radii, Ls, _K, _OM, ground)
    V = np.zeros(N, dtype=complex)
    V[fseg] = 1.0
    if junction:
        C = junction_constraints(los, his, wire_of)
        if C.shape[0] > 0:
            T = constraint_T(C)
            assert np.allclose(C @ T, 0.0, atol=1e-12)
            Zr = T.conj().T @ Z @ T
            Vr = T.conj().T @ V
            Jr = np.linalg.solve(Zr, Vr)
            I = T @ Jr
        else:
            I = np.linalg.solve(Z, V)
    else:
        I = np.linalg.solve(Z, V)
    zin = 1.0 / I[fseg]
    if power:
        Prad = radiation_power(los, his, I / I[fseg], _K)
        res = 2 * Prad - zin.real
        print(f"    power [full-sphere]: 2*P_rad = {2*Prad:.6f}  "
              f"Re(Zin) = {zin.real:.6f}  |res| = {abs(res):.2e}")
    return zin, I, Z


_K = 0.0
_OM = 0.0


def main():
    global _K, _OM, MU0, EPS0
    from m1_toy import toy_dipole  # validated reference, full precision

    freq = 14.05e6
    lam = C0 / freq
    _K = 2 * math.pi / lam
    _OM = 2 * math.pi * freq
    a_w = 0.001
    print(f"lam = {lam:.6f} m  k = {_K:.6f}  omega = {_OM:.4e}")

    # ---- V1: dipole regression vs validated toy --------------------------
    # toy dict = values printed by m1_toy.py (summary record); the code-level
    # comparison below re-runs toy_dipole for full-precision matching.
    toy_printed = {161: (80.9453, 53.4665), 641: (79.9399, 47.3867),
                   1281: (79.7957, 46.4542), 2561: (79.7454, 46.0464)}
    wires_d = [(np.array([0, 0, -5.334386]), np.array([0, 0, 5.334386]), a_w)]
    Lh = 2 * 5.334386

    print("\n=== V1a: structural fidelity — toy constants, code-level match ===")
    MU0, EPS0 = MU0_TOY, EPS0_TOY
    worst = 0.0
    for N in (161, 641, 1281):
        zin, I, Z = solve(wires_d, N, (0, "C0"))
        zt, It, midt = toy_dipole(Lh, a_w, lam, N)
        d_re, d_im = zin.real - zt.real, zin.imag - zt.imag
        worst = max(worst, abs(d_re), abs(d_im))
        pr, pi = toy_printed[N]
        print(f"  N={N:>4}: v3 = {zin.real:+10.6f}{zin.imag:+10.6f}j   "
              f"toy = {zt.real:+10.6f}{zt.imag:+10.6f}j   "
              f"d = ({d_re:+.2e}, {d_im:+.2e})   printed = {pr:+.4f}{pi:+.4f}")
    print(f"  GATE V1a: worst structural |delta| = {worst:.2e} ohm "
          f"({'PASS' if worst < 1e-8 else 'FAIL'} — expect machine precision)")

    print("\n=== V1b: exact SI constants — provenance shift + power gate ===")
    MU0 = 4e-7 * math.pi
    EPS0 = 1.0 / (MU0 * C0 * C0)
    for N in (641, 1281):
        zin, I, Z = solve(wires_d, N, (0, "C0"), power=(N == 641))
        print(f"  N={N:>4}: Zin = {zin.real:+10.6f}{zin.imag:+10.6f}j")
    print("  (shift vs V1a = rounded-constant provenance, expected ~1e-6 ohm)")

    # ---- V2: loop (card-003) ----------------------------------------------
    side = 0.533438
    h = side / 2
    wires_l = [
        (np.array([-h, -h, 0.0]), np.array([h, -h, 0.0]), a_w),
        (np.array([h, -h, 0.0]), np.array([h, h, 0.0]), a_w),
        (np.array([h, h, 0.0]), np.array([-h, h, 0.0]), a_w),
        (np.array([-h, h, 0.0]), np.array([-h, -h, 0.0]), a_w),
    ]
    A_loop = side * side
    Rr_cf = ETA0 * _K ** 4 * A_loop ** 2 / (6 * math.pi)
    print(f"\n=== V2: loop C = {4*side:.6f} m = {4*side/lam:.5f} lam ===")
    print(f"  closed form Rr = eta0 k^4 A^2/(6 pi) = {Rr_cf:.6f} ohm "
          f"(= 121.76 (C/lam)^4 = {121.76 * (4*side/lam)**4:.6f})")
    I_chk = None
    I_free21 = None
    zin_j21 = None
    for Nps in (11, 21, 41):
        for junc in (True, False):
            zin, I, Z = solve(wires_l, Nps, (0, "C0"), junction=junc,
                              power=(junc or Nps == 21))
            tag = "junct" if junc else "free"
            print(f"  N/side={Nps:>3} {tag}: Zin = {zin.real:+.6f}{zin.imag:+.6f}j"
                  f"   Rr/Rr-cf = {zin.real/Rr_cf:.4f}")
            if junc and Nps == 21:
                I_chk = I
                zin_j21 = zin
            if (not junc) and Nps == 21:
                I_free21 = I
    if I_chk is not None and I_free21 is not None:
        n0 = 21
        print(f"    corner continuity (wire0 last -> wire1 first), Nps=21:")
        print(f"      junction ON : I[20] = {I_chk[20]:+.6e}, I[21] = {I_chk[21]:+.6e}"
              f"   |ratio-1| = {abs(I_chk[21]/I_chk[20]-1):.2e} (constraint: exact)")
        print(f"      junction OFF: I[20] = {I_free21[20]:+.6e}, I[21] = {I_free21[21]:+.6e}"
              f"   |ratio-1| = {abs(I_free21[21]/I_free21[20]-1):.2e}")
        print(f"    junction-on |I| spread: max/min = "
              f"{np.abs(I_chk).max()/np.abs(I_chk).min():.4f}   "
              f"phase wrap: {np.abs(np.angle(I_chk)).max():.4f} rad")
        # feed-wire profile: gap structure localisation (feed = seg 10)
        mag = np.abs(I_chk[:n0])
        ph = np.angle(I_chk[:n0])
        print("    wire-0 profile (feed = seg 10):")
        for s in range(n0):
            mark = " <== FEED" if s == n0 // 2 else ""
            print(f"      seg {s:>2}: |I| = {mag[s]:.6e}  phase = {ph[s]:+.4f}{mark}")
        # Rr decomposition: uniform-current control separates (a) radiation
        # machinery + geometry + asymptotic-cf error from (b) solved current
        # distribution + feed-gap effects.
        los21, his21, *_ = assemble(wires_l, 21)
        Rr_unif = 2 * radiation_power(los21, his21,
                                      np.full(4 * 21, 1.0, dtype=complex), _K)
        print(f"    Rr decomposition @ Nps=21: uniform-current Rr = {Rr_unif:.6f}"
              f" ({Rr_unif/Rr_cf:.4f} x closed form); "
              f"solved/uniform = {zin_j21.real / Rr_unif:.4f}")

    # ---- V3: monopole (card-002) ------------------------------------------
    wires_m = [(np.array([0, 0, 0.0]), np.array([0, 0, 5.334386]), a_w)]
    print("\n=== V3: monopole arm (base feed B0, PEC ground z=0) ===")
    print("  gate (corrected): the physical upper-half field is E_arm + E_image.")
    print("  Completed arm+image system == centre-fed dipole, so")
    print("  P_full_sphere(arm + mirrored image, feed-normalised) = Re(Zin_mono).")
    print("  (Image segment: z-mirrored, parametrisation amplitude -I, i.e.")
    print("   physical current +I along +z for the vertical arm — in-phase.)")
    for N in (321, 641):
        zf, _, _ = solve(wires_m, N, (0, "B0"), ground="free")
        zp, Ip, Zp = solve(wires_m, N, (0, "B0"), ground="pec")
        los, his, *_ = assemble(wires_m, N)
        flip = np.array([1.0, 1.0, -1.0])
        seg_a = np.vstack([los, los * flip])
        seg_b = np.vstack([his, his * flip])
        In = Ip / Ip[0]  # B0 feed -> fseg = 0
        Icomb = np.concatenate([In, -In])
        Prad = radiation_power(seg_a, seg_b, Icomb, _K)
        res = Prad - zp.real
        print(f"  arm N={N:>4}: PEC = {zp.real:+9.4f}{zp.imag:+9.4f}j   "
              f"open-arm(nonphysical ref) = {zf.real:+8.3f}{zf.imag:+11.3f}j")
        print(f"           power gate: P(arm+image) = {Prad:.6f}  "
              f"Re(Zin) = {zp.real:.6f}  |res| = {abs(res):.2e}")
    # continuum references: 1/2 x converged dipole limit (Richardson ~79.70+45.64j)
    print("  references: 1/2 x dipole(1281) = "
          f"{toy_printed[1281][0]/2:+.4f}{toy_printed[1281][1]/2:+.4f}j ; "
          "1/2 x Richardson limit = +39.8500+22.8200j ; "
          "published monopole = +36.5+21.2j")


if __name__ == "__main__":
    main()
