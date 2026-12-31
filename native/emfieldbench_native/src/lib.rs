//! C-ABI entry points for `emfieldbench_native` (`cdylib`).
//!
//! Loaded dynamically by `emfieldbench.core.native_rust` via zero-copy `ctypes`.

mod farfield;
mod pool;
mod pws;
mod radiation;
mod rwg;
mod rwg_hmat;
mod sommerfeld;

const ABI_VERSION: u32 = 3;

#[no_mangle]
pub extern "C" fn emfb_native_abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn emfb_rwg_assemble_z(
    verts_ptr: *const f64,
    n_verts: usize,
    tris_ptr: *const i64,
    n_tris: usize,
    edge_tp_ptr: *const i64,
    edge_tm_ptr: *const i64,
    edge_op_ptr: *const i64,
    edge_om_ptr: *const i64,
    edge_len_ptr: *const f64,
    m: usize,
    k: f64,
    c_v_re: f64,
    c_v_im: f64,
    c_s_re: f64,
    c_s_im: f64,
    has_image: i32,
    zs_re: f64,
    zs_im: f64,
    n_threads: usize,
    z_out_ptr: *mut f64,
) -> i32 {
    if m == 0 || n_tris == 0 {
        return 0;
    }
    if verts_ptr.is_null()
        || tris_ptr.is_null()
        || edge_tp_ptr.is_null()
        || edge_tm_ptr.is_null()
        || edge_op_ptr.is_null()
        || edge_om_ptr.is_null()
        || edge_len_ptr.is_null()
        || z_out_ptr.is_null()
    {
        return -1;
    }
    let verts = std::slice::from_raw_parts(verts_ptr, n_verts * 3);
    let tris = std::slice::from_raw_parts(tris_ptr, n_tris * 3);
    let edge_tp = std::slice::from_raw_parts(edge_tp_ptr, m);
    let edge_tm = std::slice::from_raw_parts(edge_tm_ptr, m);
    let edge_op = std::slice::from_raw_parts(edge_op_ptr, m);
    let edge_om = std::slice::from_raw_parts(edge_om_ptr, m);
    let edge_len = std::slice::from_raw_parts(edge_len_ptr, m);
    let z_out = std::slice::from_raw_parts_mut(z_out_ptr, m * m * 2);

    rwg::assemble_rwg_impedance_impl(
        verts,
        tris,
        n_tris,
        edge_tp,
        edge_tm,
        edge_op,
        edge_om,
        edge_len,
        m,
        k,
        c_v_re,
        c_v_im,
        c_s_re,
        c_s_im,
        has_image != 0,
        zs_re,
        zs_im,
        n_threads,
        z_out,
    );
    0
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn emfb_rwg_eval_block(
    verts_ptr: *const f64,
    n_verts: usize,
    tris_ptr: *const i64,
    n_tris: usize,
    edge_tp_ptr: *const i64,
    edge_tm_ptr: *const i64,
    edge_op_ptr: *const i64,
    edge_om_ptr: *const i64,
    edge_len_ptr: *const f64,
    m: usize,
    row_edges_ptr: *const i64,
    n_rows: usize,
    col_edges_ptr: *const i64,
    n_cols: usize,
    k: f64,
    c_v_re: f64,
    c_v_im: f64,
    c_s_re: f64,
    c_s_im: f64,
    has_image: i32,
    zs_re: f64,
    zs_im: f64,
    n_threads: usize,
    out_blk_ptr: *mut f64,
) -> i32 {
    if n_rows == 0 || n_cols == 0 || m == 0 || n_tris == 0 {
        return 0;
    }
    if verts_ptr.is_null()
        || tris_ptr.is_null()
        || edge_tp_ptr.is_null()
        || edge_tm_ptr.is_null()
        || edge_op_ptr.is_null()
        || edge_om_ptr.is_null()
        || edge_len_ptr.is_null()
        || row_edges_ptr.is_null()
        || col_edges_ptr.is_null()
        || out_blk_ptr.is_null()
    {
        return -1;
    }
    let verts = std::slice::from_raw_parts(verts_ptr, n_verts * 3);
    let tris = std::slice::from_raw_parts(tris_ptr, n_tris * 3);
    let edge_tp = std::slice::from_raw_parts(edge_tp_ptr, m);
    let edge_tm = std::slice::from_raw_parts(edge_tm_ptr, m);
    let edge_op = std::slice::from_raw_parts(edge_op_ptr, m);
    let edge_om = std::slice::from_raw_parts(edge_om_ptr, m);
    let edge_len = std::slice::from_raw_parts(edge_len_ptr, m);
    let row_edges = std::slice::from_raw_parts(row_edges_ptr, n_rows);
    let col_edges = std::slice::from_raw_parts(col_edges_ptr, n_cols);
    let out_blk = std::slice::from_raw_parts_mut(out_blk_ptr, n_rows * n_cols * 2);

    rwg::rwg_eval_block_impl(
        verts,
        tris,
        n_tris,
        edge_tp,
        edge_tm,
        edge_op,
        edge_om,
        edge_len,
        row_edges,
        col_edges,
        k,
        c_v_re,
        c_v_im,
        c_s_re,
        c_s_im,
        has_image != 0,
        zs_re,
        zs_im,
        n_threads,
        out_blk,
    );
    0
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn emfb_pws_segment_blocks(
    los_ptr: *const f64,
    his_ptr: *const f64,
    mids_ptr: *const f64,
    tans_ptr: *const f64,
    los_s_ptr: *const f64,
    his_s_ptr: *const f64,
    mids_s_ptr: *const f64,
    cur_tans_s_ptr: *const f64,
    lengths_ptr: *const f64,
    radii_ptr: *const f64,
    n: usize,
    k: f64,
    omega: f64,
    scalar_sign: f64,
    exact_cylinder: i32,
    mu0: f64,
    eps0: f64,
    n_threads: usize,
    z2_out_ptr: *mut f64,
) -> i32 {
    if n == 0 {
        return 0;
    }
    if los_ptr.is_null()
        || his_ptr.is_null()
        || mids_ptr.is_null()
        || tans_ptr.is_null()
        || los_s_ptr.is_null()
        || his_s_ptr.is_null()
        || mids_s_ptr.is_null()
        || cur_tans_s_ptr.is_null()
        || lengths_ptr.is_null()
        || radii_ptr.is_null()
        || z2_out_ptr.is_null()
    {
        return -1;
    }

    let los = std::slice::from_raw_parts(los_ptr, n * 3);
    let his = std::slice::from_raw_parts(his_ptr, n * 3);
    let mids = std::slice::from_raw_parts(mids_ptr, n * 3);
    let tans = std::slice::from_raw_parts(tans_ptr, n * 3);
    let los_s = std::slice::from_raw_parts(los_s_ptr, n * 3);
    let his_s = std::slice::from_raw_parts(his_s_ptr, n * 3);
    let mids_s = std::slice::from_raw_parts(mids_s_ptr, n * 3);
    let cur_tans_s = std::slice::from_raw_parts(cur_tans_s_ptr, n * 3);
    let lengths = std::slice::from_raw_parts(lengths_ptr, n);
    let radii = std::slice::from_raw_parts(radii_ptr, n);
    let z2_out = std::slice::from_raw_parts_mut(z2_out_ptr, (2 * n) * (2 * n) * 2);

    pws::assemble_pws_segment_blocks_impl(
        los,
        his,
        mids,
        tans,
        los_s,
        his_s,
        mids_s,
        cur_tans_s,
        lengths,
        radii,
        n,
        k,
        omega,
        scalar_sign,
        exact_cylinder != 0,
        mu0,
        eps0,
        n_threads,
        z2_out,
    );
    0
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn emfb_pws_rect_blocks(
    los_m_ptr: *const f64,
    his_m_ptr: *const f64,
    mids_m_ptr: *const f64,
    tans_m_ptr: *const f64,
    lengths_m_ptr: *const f64,
    radii_m_ptr: *const f64,
    nm: usize,
    los_s_ptr: *const f64,
    his_s_ptr: *const f64,
    mids_s_ptr: *const f64,
    cur_tans_s_ptr: *const f64,
    lengths_s_ptr: *const f64,
    radii_s_ptr: *const f64,
    ns: usize,
    k: f64,
    omega: f64,
    scalar_sign: f64,
    exact_cylinder: i32,
    mu0: f64,
    eps0: f64,
    n_threads: usize,
    z2_out_ptr: *mut f64,
) -> i32 {
    if nm == 0 || ns == 0 {
        return 0;
    }
    if los_m_ptr.is_null()
        || his_m_ptr.is_null()
        || mids_m_ptr.is_null()
        || tans_m_ptr.is_null()
        || lengths_m_ptr.is_null()
        || radii_m_ptr.is_null()
        || los_s_ptr.is_null()
        || his_s_ptr.is_null()
        || mids_s_ptr.is_null()
        || cur_tans_s_ptr.is_null()
        || lengths_s_ptr.is_null()
        || radii_s_ptr.is_null()
        || z2_out_ptr.is_null()
    {
        return -1;
    }

    let los_m = std::slice::from_raw_parts(los_m_ptr, nm * 3);
    let his_m = std::slice::from_raw_parts(his_m_ptr, nm * 3);
    let mids_m = std::slice::from_raw_parts(mids_m_ptr, nm * 3);
    let tans_m = std::slice::from_raw_parts(tans_m_ptr, nm * 3);
    let lengths_m = std::slice::from_raw_parts(lengths_m_ptr, nm);
    let radii_m = std::slice::from_raw_parts(radii_m_ptr, nm);

    let los_s = std::slice::from_raw_parts(los_s_ptr, ns * 3);
    let his_s = std::slice::from_raw_parts(his_s_ptr, ns * 3);
    let mids_s = std::slice::from_raw_parts(mids_s_ptr, ns * 3);
    let cur_tans_s = std::slice::from_raw_parts(cur_tans_s_ptr, ns * 3);
    let lengths_s = std::slice::from_raw_parts(lengths_s_ptr, ns);
    let radii_s = std::slice::from_raw_parts(radii_s_ptr, ns);

    let z2_out = std::slice::from_raw_parts_mut(z2_out_ptr, (2 * nm) * (2 * ns) * 2);

    pws::assemble_pws_rect_blocks_impl(
        los_m,
        his_m,
        mids_m,
        tans_m,
        lengths_m,
        radii_m,
        nm,
        los_s,
        his_s,
        mids_s,
        cur_tans_s,
        lengths_s,
        radii_s,
        ns,
        k,
        omega,
        scalar_sign,
        exact_cylinder != 0,
        mu0,
        eps0,
        n_threads,
        z2_out,
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn emfb_rwg_far_field_nvec(
    r_hat_ptr: *const f64,
    cents_ptr: *const f64,
    mom_ptr: *const f64,
    n_dirs: usize,
    n_src: usize,
    k: f64,
    n_threads: usize,
    out_nvec_ptr: *mut f64,
) -> i32 {
    if n_dirs == 0 {
        return 0;
    }
    if r_hat_ptr.is_null()
        || out_nvec_ptr.is_null()
        || (n_src > 0 && (cents_ptr.is_null() || mom_ptr.is_null()))
    {
        return -1;
    }
    let r_hat = std::slice::from_raw_parts(r_hat_ptr, n_dirs * 3);
    let cents = if n_src > 0 {
        std::slice::from_raw_parts(cents_ptr, n_src * 3)
    } else {
        &[]
    };
    let mom = if n_src > 0 {
        std::slice::from_raw_parts(mom_ptr, n_src * 6)
    } else {
        &[]
    };
    let out_nvec = std::slice::from_raw_parts_mut(out_nvec_ptr, n_dirs * 6);
    farfield::rwg_far_field_nvec_impl(r_hat, cents, mom, n_dirs, n_src, k, n_threads, out_nvec);
    0
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn emfb_wire_far_field_nvec(
    r_hat_ptr: *const f64,
    mids_ptr: *const f64,
    tans_ptr: *const f64,
    kl_inv2pi_ptr: *const f64,
    scaled_tans_ptr: *const f64,
    n_dirs: usize,
    n_segs: usize,
    k: f64,
    n_threads: usize,
    out_nvec_ptr: *mut f64,
) -> i32 {
    if n_dirs == 0 {
        return 0;
    }
    if r_hat_ptr.is_null()
        || out_nvec_ptr.is_null()
        || (n_segs > 0
            && (mids_ptr.is_null()
                || tans_ptr.is_null()
                || kl_inv2pi_ptr.is_null()
                || scaled_tans_ptr.is_null()))
    {
        return -1;
    }
    let r_hat = std::slice::from_raw_parts(r_hat_ptr, n_dirs * 3);
    let mids = if n_segs > 0 {
        std::slice::from_raw_parts(mids_ptr, n_segs * 3)
    } else {
        &[]
    };
    let tans = if n_segs > 0 {
        std::slice::from_raw_parts(tans_ptr, n_segs * 3)
    } else {
        &[]
    };
    let kl_inv2pi = if n_segs > 0 {
        std::slice::from_raw_parts(kl_inv2pi_ptr, n_segs)
    } else {
        &[]
    };
    let scaled_tans = if n_segs > 0 {
        std::slice::from_raw_parts(scaled_tans_ptr, n_segs * 6)
    } else {
        &[]
    };
    let out_nvec = std::slice::from_raw_parts_mut(out_nvec_ptr, n_dirs * 6);
    farfield::wire_far_field_nvec_impl(
        r_hat,
        mids,
        tans,
        kl_inv2pi,
        scaled_tans,
        n_dirs,
        n_segs,
        k,
        n_threads,
        out_nvec,
    );
    0
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn emfb_wire_radiation_power_sum(
    r_hat_ptr: *const f64,
    weights_ptr: *const f64,
    mids_ptr: *const f64,
    tans_ptr: *const f64,
    kl_inv2pi_ptr: *const f64,
    scaled_tans_ptr: *const f64,
    n_dirs: usize,
    n_segs: usize,
    k: f64,
    n_threads: usize,
    out_sum_ptr: *mut f64,
) -> i32 {
    if out_sum_ptr.is_null() {
        return -1;
    }
    if n_dirs == 0 || n_segs == 0 {
        *out_sum_ptr = 0.0;
        return 0;
    }
    if r_hat_ptr.is_null()
        || weights_ptr.is_null()
        || mids_ptr.is_null()
        || tans_ptr.is_null()
        || kl_inv2pi_ptr.is_null()
        || scaled_tans_ptr.is_null()
    {
        return -1;
    }
    let r_hat = std::slice::from_raw_parts(r_hat_ptr, n_dirs * 3);
    let weights = std::slice::from_raw_parts(weights_ptr, n_dirs);
    let mids = std::slice::from_raw_parts(mids_ptr, n_segs * 3);
    let tans = std::slice::from_raw_parts(tans_ptr, n_segs * 3);
    let kl_inv2pi = std::slice::from_raw_parts(kl_inv2pi_ptr, n_segs);
    let scaled_tans = std::slice::from_raw_parts(scaled_tans_ptr, n_segs * 6);
    *out_sum_ptr = radiation::wire_radiation_power_sum_impl(
        r_hat,
        weights,
        mids,
        tans,
        kl_inv2pi,
        scaled_tans,
        n_dirs,
        n_segs,
        k,
        n_threads,
    );
    0
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn emfb_sommerfeld_assemble_q(
    nodes_ptr: *const f64,
    tang_ptr: *const f64,
    w_basis_ptr: *const f64,
    n_seg: usize,
    n_basis: usize,
    q_pts: usize,
    ground_z: f64,
    k2: f64,
    r_break: f64,
    r_near: f64,
    r1_max: f64,
    reg_r0_ptr: *const f64,
    reg_dr_ptr: *const f64,
    reg_nr_ptr: *const usize,
    reg_th0_ptr: *const f64,
    reg_dth_ptr: *const f64,
    reg_nth_ptr: *const usize,
    reg_offsets_ptr: *const usize,
    reg_vals_flat_ptr: *const f64,
    total_vals_complex: usize,
    n_regions: usize,
    n_threads: usize,
    q_out_ptr: *mut f64,
) -> i32 {
    if n_seg == 0 || n_basis == 0 || q_pts == 0 {
        return 0;
    }
    if nodes_ptr.is_null()
        || tang_ptr.is_null()
        || w_basis_ptr.is_null()
        || reg_r0_ptr.is_null()
        || reg_dr_ptr.is_null()
        || reg_nr_ptr.is_null()
        || reg_th0_ptr.is_null()
        || reg_dth_ptr.is_null()
        || reg_nth_ptr.is_null()
        || reg_offsets_ptr.is_null()
        || reg_vals_flat_ptr.is_null()
        || q_out_ptr.is_null()
    {
        return -1;
    }

    let nodes = std::slice::from_raw_parts(nodes_ptr, n_seg * q_pts * 3);
    let tang = std::slice::from_raw_parts(tang_ptr, n_seg * 3);
    let w_basis = std::slice::from_raw_parts(w_basis_ptr, n_seg * n_basis * q_pts);
    let reg_r0 = std::slice::from_raw_parts(reg_r0_ptr, n_regions);
    let reg_dr = std::slice::from_raw_parts(reg_dr_ptr, n_regions);
    let reg_nr = std::slice::from_raw_parts(reg_nr_ptr, n_regions);
    let reg_th0 = std::slice::from_raw_parts(reg_th0_ptr, n_regions);
    let reg_dth = std::slice::from_raw_parts(reg_dth_ptr, n_regions);
    let reg_nth = std::slice::from_raw_parts(reg_nth_ptr, n_regions);
    let reg_offsets = std::slice::from_raw_parts(reg_offsets_ptr, n_regions);
    let reg_vals_flat = std::slice::from_raw_parts(reg_vals_flat_ptr, total_vals_complex * 2);
    let dim = n_seg * n_basis;
    let q_out = std::slice::from_raw_parts_mut(q_out_ptr, dim * dim * 2);

    sommerfeld::assemble_sommerfeld_q_impl(
        nodes,
        tang,
        w_basis,
        n_seg,
        n_basis,
        q_pts,
        ground_z,
        k2,
        r_break,
        r_near,
        r1_max,
        reg_r0,
        reg_dr,
        reg_nr,
        reg_th0,
        reg_dth,
        reg_nth,
        reg_offsets,
        reg_vals_flat,
        n_regions,
        n_threads,
        q_out,
    )
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn emfb_pws_near_pairs_overwrite(
    los_ptr: *const f64,
    his_ptr: *const f64,
    mids_ptr: *const f64,
    tans_ptr: *const f64,
    los_s_ptr: *const f64,
    his_s_ptr: *const f64,
    mids_s_ptr: *const f64,
    cur_tans_s_ptr: *const f64,
    lengths_ptr: *const f64,
    radii_ptr: *const f64,
    n: usize,
    k: f64,
    omega: f64,
    scalar_sign: f64,
    exact_cylinder: i32,
    mu0: f64,
    eps0: f64,
    n_threads: usize,
    z2_inout_ptr: *mut f64,
) -> i32 {
    if n == 0 {
        return 0;
    }
    if los_ptr.is_null()
        || his_ptr.is_null()
        || mids_ptr.is_null()
        || tans_ptr.is_null()
        || los_s_ptr.is_null()
        || his_s_ptr.is_null()
        || mids_s_ptr.is_null()
        || cur_tans_s_ptr.is_null()
        || lengths_ptr.is_null()
        || radii_ptr.is_null()
        || z2_inout_ptr.is_null()
    {
        return -1;
    }

    let los = std::slice::from_raw_parts(los_ptr, n * 3);
    let his = std::slice::from_raw_parts(his_ptr, n * 3);
    let mids = std::slice::from_raw_parts(mids_ptr, n * 3);
    let tans = std::slice::from_raw_parts(tans_ptr, n * 3);
    let los_s = std::slice::from_raw_parts(los_s_ptr, n * 3);
    let his_s = std::slice::from_raw_parts(his_s_ptr, n * 3);
    let mids_s = std::slice::from_raw_parts(mids_s_ptr, n * 3);
    let cur_tans_s = std::slice::from_raw_parts(cur_tans_s_ptr, n * 3);
    let lengths = std::slice::from_raw_parts(lengths_ptr, n);
    let radii = std::slice::from_raw_parts(radii_ptr, n);
    let z2_inout = std::slice::from_raw_parts_mut(z2_inout_ptr, (2 * n) * (2 * n) * 2);

    pws::overwrite_pws_near_pairs_impl(
        los,
        his,
        mids,
        tans,
        los_s,
        his_s,
        mids_s,
        cur_tans_s,
        lengths,
        radii,
        n,
        k,
        omega,
        scalar_sign,
        exact_cylinder != 0,
        mu0,
        eps0,
        n_threads,
        z2_inout,
    );
    0
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn emfb_rwg_hmat_create(
    verts_ptr: *const f64,
    n_verts: usize,
    tris_ptr: *const i64,
    n_tris: usize,
    edge_tp_ptr: *const i64,
    edge_tm_ptr: *const i64,
    edge_op_ptr: *const i64,
    edge_om_ptr: *const i64,
    edge_len_ptr: *const f64,
    m: usize,
    k: f64,
    c_v_re: f64,
    c_v_im: f64,
    c_s_re: f64,
    c_s_im: f64,
    has_image: i32,
    zs_re: f64,
    zs_im: f64,
    block_size: usize,
    eta: f64,
    tol: f64,
    max_rank: usize,
    max_memory_bytes: u64,
    n_threads: usize,
    out_handle_ptr: *mut *mut std::ffi::c_void,
    out_est_bytes_ptr: *mut u64,
) -> i32 {
    if out_handle_ptr.is_null() {
        return -1;
    }
    *out_handle_ptr = std::ptr::null_mut();
    if !out_est_bytes_ptr.is_null() {
        *out_est_bytes_ptr = 0;
    }
    if m == 0 || n_tris == 0 {
        return -1;
    }
    if verts_ptr.is_null()
        || tris_ptr.is_null()
        || edge_tp_ptr.is_null()
        || edge_tm_ptr.is_null()
        || edge_op_ptr.is_null()
        || edge_om_ptr.is_null()
        || edge_len_ptr.is_null()
    {
        return -1;
    }

    let verts = std::slice::from_raw_parts(verts_ptr, n_verts * 3);
    let tris = std::slice::from_raw_parts(tris_ptr, n_tris * 3);
    let edge_tp = std::slice::from_raw_parts(edge_tp_ptr, m);
    let edge_tm = std::slice::from_raw_parts(edge_tm_ptr, m);
    let edge_op = std::slice::from_raw_parts(edge_op_ptr, m);
    let edge_om = std::slice::from_raw_parts(edge_om_ptr, m);
    let edge_len = std::slice::from_raw_parts(edge_len_ptr, m);

    match rwg_hmat::rwg_hmat_create_impl(
        verts,
        tris,
        n_tris,
        edge_tp,
        edge_tm,
        edge_op,
        edge_om,
        edge_len,
        m,
        k,
        c_v_re,
        c_v_im,
        c_s_re,
        c_s_im,
        has_image != 0,
        zs_re,
        zs_im,
        block_size,
        eta,
        tol,
        max_rank,
        max_memory_bytes,
        n_threads,
    ) {
        Ok(boxed) => {
            *out_handle_ptr = Box::into_raw(boxed) as *mut std::ffi::c_void;
            0
        }
        Err(est_bytes) => {
            if !out_est_bytes_ptr.is_null() {
                *out_est_bytes_ptr = est_bytes;
            }
            2
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn emfb_rwg_hmat_matvec(
    handle: *const std::ffi::c_void,
    x_ptr: *const f64,
    y_out_ptr: *mut f64,
    n_threads: usize,
) -> i32 {
    if handle.is_null() || x_ptr.is_null() || y_out_ptr.is_null() {
        return -1;
    }
    let h = &*(handle as *const rwg_hmat::RwgHmatHandle);
    let x = std::slice::from_raw_parts(x_ptr, h.m * 2);
    let y = std::slice::from_raw_parts_mut(y_out_ptr, h.m * 2);
    h.matvec(x, y, n_threads);
    0
}

#[no_mangle]
pub unsafe extern "C" fn emfb_rwg_hmat_apply_precond(
    handle: *const std::ffi::c_void,
    mode: i32,
    r_ptr: *const f64,
    z_out_ptr: *mut f64,
    n_threads: usize,
) -> i32 {
    if handle.is_null() || r_ptr.is_null() || z_out_ptr.is_null() {
        return -1;
    }
    let h = &*(handle as *const rwg_hmat::RwgHmatHandle);
    let r = std::slice::from_raw_parts(r_ptr, h.m * 2);
    let z = std::slice::from_raw_parts_mut(z_out_ptr, h.m * 2);
    h.apply_precond(mode, r, z, n_threads);
    0
}

#[no_mangle]
pub unsafe extern "C" fn emfb_rwg_hmat_stats(
    handle: *const std::ffi::c_void,
    out_u64_ptr: *mut u64,
    n_u64: usize,
    out_stop_ratio_max_ptr: *mut f64,
) -> i32 {
    if handle.is_null() || out_u64_ptr.is_null() || n_u64 < 15 {
        return -1;
    }
    let h = &*(handle as *const rwg_hmat::RwgHmatHandle);
    let st = h.stats();
    let buf = std::slice::from_raw_parts_mut(out_u64_ptr, n_u64);
    buf[0] = st.n_blocks;
    buf[1] = st.n_tree_nodes;
    buf[2] = st.tree_depth;
    buf[3] = st.n_near;
    buf[4] = st.n_far;
    buf[5] = st.rank_min;
    buf[6] = st.rank_max;
    buf[7] = st.rank_sum;
    buf[8] = st.stop_by_tol;
    buf[9] = st.stop_by_max_rank;
    buf[10] = st.stop_by_zero;
    buf[11] = st.mem_near_bytes;
    buf[12] = st.mem_far_bytes;
    buf[13] = st.mem_precond_bytes;
    buf[14] = st.entry_evals;
    if !out_stop_ratio_max_ptr.is_null() {
        *out_stop_ratio_max_ptr = st.stop_ratio_max;
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn emfb_rwg_hmat_extract_near_topk(
    handle: *const std::ffi::c_void,
    k_keep: usize,
    rows_out_ptr: *mut i32,
    cols_out_ptr: *mut i32,
    vals_out_ptr: *mut f64,
    cap: usize,
    n_threads: usize,
    out_nnz_ptr: *mut usize,
) -> i32 {
    if handle.is_null()
        || rows_out_ptr.is_null()
        || cols_out_ptr.is_null()
        || vals_out_ptr.is_null()
        || out_nnz_ptr.is_null()
    {
        return -1;
    }
    let h = &*(handle as *const rwg_hmat::RwgHmatHandle);
    let rows_out = std::slice::from_raw_parts_mut(rows_out_ptr, cap);
    let cols_out = std::slice::from_raw_parts_mut(cols_out_ptr, cap);
    let vals_out = std::slice::from_raw_parts_mut(vals_out_ptr, cap * 2);
    let nnz = h.extract_near_topk(k_keep, rows_out, cols_out, vals_out, n_threads);
    *out_nnz_ptr = nnz;
    0
}

#[no_mangle]
pub unsafe extern "C" fn emfb_rwg_hmat_free(handle: *mut std::ffi::c_void) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut rwg_hmat::RwgHmatHandle));
    }
}
