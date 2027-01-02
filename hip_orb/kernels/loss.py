"""Fused Triton forward/backward kernels for the Stage-1 HIP-Orb composite block + HVP loss."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    from types import SimpleNamespace

    HAS_TRITON = False
    triton = SimpleNamespace(jit=lambda fn: fn, cdiv=lambda x, y: (x + y - 1) // y)
    tl = SimpleNamespace(constexpr=int)

from hip_orb.kernels.cartesian import is_sm89

# ==============================================================================
# KERNEL 10: FUSED STAGE-1 COMPOSITE LOSS (3x3 ROTATED CHARBONNIER + 12-MODE HVP)
# Eliminates target_blocks, upper[pair_upper] intermediate copy, and all
# (P, 3, 12) U_tilde[i/j] gathers & BMMs (44 MB -> ~3.6 MB transient VRAM!).
# ==============================================================================


@triton.jit
def _orb_loss_pair_fwd_kernel(
    PRED_BLK_ptr,
    UPPER_ptr,
    PAIR_UPPER_ptr,
    ROT_ptr,
    I_ptr,
    J_ptr,
    OWNER_ptr,
    INV_SM_ptr,
    MOL_SCALE_ptr,
    PAIR_W_ptr,
    ERR_BLK_ptr,
    PART_ptr,
    P_COUNT,
    CHARB_EPS,
    CHARB_EPS2,
    BLOCK_P: tl.constexpr,
):
    ps = tl.program_id(0).to(tl.int64) * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
    p_tot = P_COUNT.to(tl.int64)
    mask = ps < p_tot

    r00 = tl.load(ROT_ptr + 0).to(tl.float32)
    r01 = tl.load(ROT_ptr + 1).to(tl.float32)
    r02 = tl.load(ROT_ptr + 2).to(tl.float32)
    r10 = tl.load(ROT_ptr + 3).to(tl.float32)
    r11 = tl.load(ROT_ptr + 4).to(tl.float32)
    r12 = tl.load(ROT_ptr + 5).to(tl.float32)
    r20 = tl.load(ROT_ptr + 6).to(tl.float32)
    r21 = tl.load(ROT_ptr + 7).to(tl.float32)
    r22 = tl.load(ROT_ptr + 8).to(tl.float32)

    base = ps * 9
    u0 = tl.load(UPPER_ptr + tl.load(PAIR_UPPER_ptr + base + 0, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    u1 = tl.load(UPPER_ptr + tl.load(PAIR_UPPER_ptr + base + 1, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    u2 = tl.load(UPPER_ptr + tl.load(PAIR_UPPER_ptr + base + 2, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    u3 = tl.load(UPPER_ptr + tl.load(PAIR_UPPER_ptr + base + 3, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    u4 = tl.load(UPPER_ptr + tl.load(PAIR_UPPER_ptr + base + 4, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    u5 = tl.load(UPPER_ptr + tl.load(PAIR_UPPER_ptr + base + 5, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    u6 = tl.load(UPPER_ptr + tl.load(PAIR_UPPER_ptr + base + 6, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    u7 = tl.load(UPPER_ptr + tl.load(PAIR_UPPER_ptr + base + 7, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    u8 = tl.load(UPPER_ptr + tl.load(PAIR_UPPER_ptr + base + 8, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)

    x0 = r00 * u0 + r01 * u3 + r02 * u6
    x1 = r00 * u1 + r01 * u4 + r02 * u7
    x2 = r00 * u2 + r01 * u5 + r02 * u8
    y0 = r10 * u0 + r11 * u3 + r12 * u6
    y1 = r10 * u1 + r11 * u4 + r12 * u7
    y2 = r10 * u2 + r11 * u5 + r12 * u8
    z0 = r20 * u0 + r21 * u3 + r22 * u6
    z1 = r20 * u1 + r21 * u4 + r22 * u7
    z2 = r20 * u2 + r21 * u5 + r22 * u8

    e00 = tl.load(PRED_BLK_ptr + base + 0, mask=mask, other=0.0).to(tl.float32) - (x0 * r00 + x1 * r01 + x2 * r02)
    e01 = tl.load(PRED_BLK_ptr + base + 1, mask=mask, other=0.0).to(tl.float32) - (x0 * r10 + x1 * r11 + x2 * r12)
    e02 = tl.load(PRED_BLK_ptr + base + 2, mask=mask, other=0.0).to(tl.float32) - (x0 * r20 + x1 * r21 + x2 * r22)
    e10 = tl.load(PRED_BLK_ptr + base + 3, mask=mask, other=0.0).to(tl.float32) - (y0 * r00 + y1 * r01 + y2 * r02)
    e11 = tl.load(PRED_BLK_ptr + base + 4, mask=mask, other=0.0).to(tl.float32) - (y0 * r10 + y1 * r11 + y2 * r12)
    e12 = tl.load(PRED_BLK_ptr + base + 5, mask=mask, other=0.0).to(tl.float32) - (y0 * r20 + y1 * r21 + y2 * r22)
    e20 = tl.load(PRED_BLK_ptr + base + 6, mask=mask, other=0.0).to(tl.float32) - (z0 * r00 + z1 * r01 + z2 * r02)
    e21 = tl.load(PRED_BLK_ptr + base + 7, mask=mask, other=0.0).to(tl.float32) - (z0 * r10 + z1 * r11 + z2 * r12)
    e22 = tl.load(PRED_BLK_ptr + base + 8, mask=mask, other=0.0).to(tl.float32) - (z0 * r20 + z1 * r21 + z2 * r22)

    tl.store(ERR_BLK_ptr + base + 0, e00, mask=mask)
    tl.store(ERR_BLK_ptr + base + 1, e01, mask=mask)
    tl.store(ERR_BLK_ptr + base + 2, e02, mask=mask)
    tl.store(ERR_BLK_ptr + base + 3, e10, mask=mask)
    tl.store(ERR_BLK_ptr + base + 4, e11, mask=mask)
    tl.store(ERR_BLK_ptr + base + 5, e12, mask=mask)
    tl.store(ERR_BLK_ptr + base + 6, e20, mask=mask)
    tl.store(ERR_BLK_ptr + base + 7, e21, mask=mask)
    tl.store(ERR_BLK_ptr + base + 8, e22, mask=mask)

    sq = e00 * e00 + e01 * e01 + e02 * e02 + e10 * e10 + e11 * e11 + e12 * e12 + e20 * e20 + e21 * e21 + e22 * e22
    ab = tl.abs(e00) + tl.abs(e01) + tl.abs(e02) + tl.abs(e10) + tl.abs(e11) + tl.abs(e12) + tl.abs(e20) + tl.abs(e21) + tl.abs(e22)

    inv9 = 0.1111111111111111
    inv3 = 0.3333333333333333
    pair_w = tl.load(PAIR_W_ptr + ps, mask=mask, other=0.0).to(tl.float32)
    raw_term = tl.where(mask, tl.sqrt(sq) * inv3 * pair_w, 0.0)

    ii = tl.load(I_ptr + ps, mask=mask, other=0).to(tl.int64)
    jj = tl.load(J_ptr + ps, mask=mask, other=0).to(tl.int64)
    mol = tl.load(OWNER_ptr + ii, mask=mask, other=0).to(tl.int64)
    si = tl.load(INV_SM_ptr + ii, mask=mask, other=0.0).to(tl.float32)
    sj = tl.load(INV_SM_ptr + jj, mask=mask, other=0.0).to(tl.float32)
    mscale = tl.load(MOL_SCALE_ptr + mol, mask=mask, other=0.0).to(tl.float32)
    pw = tl.where(mask, 2.0 * mscale * (0.5 + 6.0 * si * sj), 0.0)

    charb = tl.sqrt(sq * inv9 + CHARB_EPS2) - CHARB_EPS
    blk_term = (charb + 0.5 * ab * inv9) * pw

    pid = tl.program_id(0).to(tl.int64)
    tl.store(PART_ptr + pid * 2 + 0, tl.sum(blk_term, axis=0))
    tl.store(PART_ptr + pid * 2 + 1, tl.sum(raw_term, axis=0))


@triton.jit
def _orb_loss_diag_fwd_kernel(
    PRED_DIAG_ptr,
    UPPER_ptr,
    DIAG_UPPER_ptr,
    ROT_ptr,
    OWNER_ptr,
    INV_SM_ptr,
    MOL_SCALE_ptr,
    DIAG_W_ptr,
    ERR_DIAG_ptr,
    PART_ptr,
    N_COUNT,
    CHARB_EPS,
    CHARB_EPS2,
    BLOCK_N: tl.constexpr,
):
    ns = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    n_tot = N_COUNT.to(tl.int64)
    mask = ns < n_tot

    r00 = tl.load(ROT_ptr + 0).to(tl.float32)
    r01 = tl.load(ROT_ptr + 1).to(tl.float32)
    r02 = tl.load(ROT_ptr + 2).to(tl.float32)
    r10 = tl.load(ROT_ptr + 3).to(tl.float32)
    r11 = tl.load(ROT_ptr + 4).to(tl.float32)
    r12 = tl.load(ROT_ptr + 5).to(tl.float32)
    r20 = tl.load(ROT_ptr + 6).to(tl.float32)
    r21 = tl.load(ROT_ptr + 7).to(tl.float32)
    r22 = tl.load(ROT_ptr + 8).to(tl.float32)

    base = ns * 9
    u0 = tl.load(UPPER_ptr + tl.load(DIAG_UPPER_ptr + base + 0, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    u1 = tl.load(UPPER_ptr + tl.load(DIAG_UPPER_ptr + base + 1, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    u2 = tl.load(UPPER_ptr + tl.load(DIAG_UPPER_ptr + base + 2, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    u3 = tl.load(UPPER_ptr + tl.load(DIAG_UPPER_ptr + base + 3, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    u4 = tl.load(UPPER_ptr + tl.load(DIAG_UPPER_ptr + base + 4, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    u5 = tl.load(UPPER_ptr + tl.load(DIAG_UPPER_ptr + base + 5, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    u6 = tl.load(UPPER_ptr + tl.load(DIAG_UPPER_ptr + base + 6, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    u7 = tl.load(UPPER_ptr + tl.load(DIAG_UPPER_ptr + base + 7, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    u8 = tl.load(UPPER_ptr + tl.load(DIAG_UPPER_ptr + base + 8, mask=mask, other=0).to(tl.int64), mask=mask, other=0.0).to(tl.float32)

    x0 = r00 * u0 + r01 * u3 + r02 * u6
    x1 = r00 * u1 + r01 * u4 + r02 * u7
    x2 = r00 * u2 + r01 * u5 + r02 * u8
    y0 = r10 * u0 + r11 * u3 + r12 * u6
    y1 = r10 * u1 + r11 * u4 + r12 * u7
    y2 = r10 * u2 + r11 * u5 + r12 * u8
    z0 = r20 * u0 + r21 * u3 + r22 * u6
    z1 = r20 * u1 + r21 * u4 + r22 * u7
    z2 = r20 * u2 + r21 * u5 + r22 * u8

    e00 = tl.load(PRED_DIAG_ptr + base + 0, mask=mask, other=0.0).to(tl.float32) - (x0 * r00 + x1 * r01 + x2 * r02)
    e01 = tl.load(PRED_DIAG_ptr + base + 1, mask=mask, other=0.0).to(tl.float32) - (x0 * r10 + x1 * r11 + x2 * r12)
    e02 = tl.load(PRED_DIAG_ptr + base + 2, mask=mask, other=0.0).to(tl.float32) - (x0 * r20 + x1 * r21 + x2 * r22)
    e10 = tl.load(PRED_DIAG_ptr + base + 3, mask=mask, other=0.0).to(tl.float32) - (y0 * r00 + y1 * r01 + y2 * r02)
    e11 = tl.load(PRED_DIAG_ptr + base + 4, mask=mask, other=0.0).to(tl.float32) - (y0 * r10 + y1 * r11 + y2 * r12)
    e12 = tl.load(PRED_DIAG_ptr + base + 5, mask=mask, other=0.0).to(tl.float32) - (y0 * r20 + y1 * r21 + y2 * r22)
    e20 = tl.load(PRED_DIAG_ptr + base + 6, mask=mask, other=0.0).to(tl.float32) - (z0 * r00 + z1 * r01 + z2 * r02)
    e21 = tl.load(PRED_DIAG_ptr + base + 7, mask=mask, other=0.0).to(tl.float32) - (z0 * r10 + z1 * r11 + z2 * r12)
    e22 = tl.load(PRED_DIAG_ptr + base + 8, mask=mask, other=0.0).to(tl.float32) - (z0 * r20 + z1 * r21 + z2 * r22)

    tl.store(ERR_DIAG_ptr + base + 0, e00, mask=mask)
    tl.store(ERR_DIAG_ptr + base + 1, e01, mask=mask)
    tl.store(ERR_DIAG_ptr + base + 2, e02, mask=mask)
    tl.store(ERR_DIAG_ptr + base + 3, e10, mask=mask)
    tl.store(ERR_DIAG_ptr + base + 4, e11, mask=mask)
    tl.store(ERR_DIAG_ptr + base + 5, e12, mask=mask)
    tl.store(ERR_DIAG_ptr + base + 6, e20, mask=mask)
    tl.store(ERR_DIAG_ptr + base + 7, e21, mask=mask)
    tl.store(ERR_DIAG_ptr + base + 8, e22, mask=mask)

    sq = e00 * e00 + e01 * e01 + e02 * e02 + e10 * e10 + e11 * e11 + e12 * e12 + e20 * e20 + e21 * e21 + e22 * e22
    ab = tl.abs(e00) + tl.abs(e01) + tl.abs(e02) + tl.abs(e10) + tl.abs(e11) + tl.abs(e12) + tl.abs(e20) + tl.abs(e21) + tl.abs(e22)

    inv9 = 0.1111111111111111
    inv3 = 0.3333333333333333
    diag_w = tl.load(DIAG_W_ptr + ns, mask=mask, other=0.0).to(tl.float32)
    raw_term = tl.where(mask, tl.sqrt(sq) * inv3 * diag_w, 0.0)

    mol = tl.load(OWNER_ptr + ns, mask=mask, other=0).to(tl.int64)
    sa = tl.load(INV_SM_ptr + ns, mask=mask, other=0.0).to(tl.float32)
    mscale = tl.load(MOL_SCALE_ptr + mol, mask=mask, other=0.0).to(tl.float32)
    dw = tl.where(mask, mscale * (0.5 + 6.0 * sa * sa), 0.0)

    charb = tl.sqrt(sq * inv9 + CHARB_EPS2) - CHARB_EPS
    blk_term = (charb + 0.5 * ab * inv9) * dw

    pid = tl.program_id(0).to(tl.int64)
    tl.store(PART_ptr + pid * 2 + 0, tl.sum(blk_term, axis=0))
    tl.store(PART_ptr + pid * 2 + 1, tl.sum(raw_term, axis=0))


@triton.jit
def _orb_loss_atom_hvp_fwd_kernel(
    ERR_BLK_ptr,
    ERR_DIAG_ptr,
    UTILDE_ptr,
    OWNER_ptr,
    ATOM_OFF_ptr,
    PAIR_OFF_ptr,
    INV_SM_ptr,
    RMW_ptr,
    MODE_SQ_ptr,
):
    atom = tl.program_id(0).to(tl.int64)
    mol = tl.load(OWNER_ptr + atom).to(tl.int64)
    off_m = tl.load(ATOM_OFF_ptr + mol).to(tl.int64)
    n_m = tl.load(ATOM_OFF_ptr + mol + 1).to(tl.int64) - off_m
    pair_off_m = tl.load(PAIR_OFF_ptr + mol).to(tl.int64)
    a = atom - off_m

    ks_1d = tl.arange(0, 16).to(tl.int64)
    km_1d = ks_1d < 12

    db = atom * 9
    ed00 = tl.load(ERR_DIAG_ptr + db + 0).to(tl.float32)
    ed01 = tl.load(ERR_DIAG_ptr + db + 1).to(tl.float32)
    ed02 = tl.load(ERR_DIAG_ptr + db + 2).to(tl.float32)
    ed10 = tl.load(ERR_DIAG_ptr + db + 3).to(tl.float32)
    ed11 = tl.load(ERR_DIAG_ptr + db + 4).to(tl.float32)
    ed12 = tl.load(ERR_DIAG_ptr + db + 5).to(tl.float32)
    ed20 = tl.load(ERR_DIAG_ptr + db + 6).to(tl.float32)
    ed21 = tl.load(ERR_DIAG_ptr + db + 7).to(tl.float32)
    ed22 = tl.load(ERR_DIAG_ptr + db + 8).to(tl.float32)

    ua_base = atom * 36 + ks_1d
    uax = tl.load(UTILDE_ptr + ua_base + 0, mask=km_1d, other=0.0).to(tl.float32)
    uay = tl.load(UTILDE_ptr + ua_base + 12, mask=km_1d, other=0.0).to(tl.float32)
    uaz = tl.load(UTILDE_ptr + ua_base + 24, mask=km_1d, other=0.0).to(tl.float32)

    yx_d = ed00 * uax + ed01 * uay + ed02 * uaz
    yy_d = ed10 * uax + ed11 * uay + ed12 * uaz
    yz_d = ed20 * uax + ed21 * uay + ed22 * uaz

    bl = tl.arange(0, 4).to(tl.int64)[:, None]
    ks = ks_1d[None, :]
    k_mask = ks < 12

    acc_x = tl.zeros([4, 16], dtype=tl.float32)
    acc_y = tl.zeros([4, 16], dtype=tl.float32)
    acc_z = tl.zeros([4, 16], dtype=tl.float32)

    # 1. Row pairs (a < b < n_m): contiguous slice starting at row_start_a
    row_start_a = (a * (2 * n_m - a - 1)) // 2
    for b_base in range(a + 1, n_m, 4):
        b = b_base + bl
        bm = b < n_m
        b_safe = tl.where(bm, b, a + 1)
        p = pair_off_m + row_start_a + (b_safe - a - 1)
        pb = p * 9
        e00 = tl.load(ERR_BLK_ptr + pb + 0, mask=bm, other=0.0).to(tl.float32)
        e01 = tl.load(ERR_BLK_ptr + pb + 1, mask=bm, other=0.0).to(tl.float32)
        e02 = tl.load(ERR_BLK_ptr + pb + 2, mask=bm, other=0.0).to(tl.float32)
        e10 = tl.load(ERR_BLK_ptr + pb + 3, mask=bm, other=0.0).to(tl.float32)
        e11 = tl.load(ERR_BLK_ptr + pb + 4, mask=bm, other=0.0).to(tl.float32)
        e12 = tl.load(ERR_BLK_ptr + pb + 5, mask=bm, other=0.0).to(tl.float32)
        e20 = tl.load(ERR_BLK_ptr + pb + 6, mask=bm, other=0.0).to(tl.float32)
        e21 = tl.load(ERR_BLK_ptr + pb + 7, mask=bm, other=0.0).to(tl.float32)
        e22 = tl.load(ERR_BLK_ptr + pb + 8, mask=bm, other=0.0).to(tl.float32)

        ub_base = (off_m + b_safe) * 36 + ks
        ubm = bm & k_mask
        ux = tl.load(UTILDE_ptr + ub_base + 0, mask=ubm, other=0.0).to(tl.float32)
        uy = tl.load(UTILDE_ptr + ub_base + 12, mask=ubm, other=0.0).to(tl.float32)
        uz = tl.load(UTILDE_ptr + ub_base + 24, mask=ubm, other=0.0).to(tl.float32)

        acc_x += e00 * ux + e01 * uy + e02 * uz
        acc_y += e10 * ux + e11 * uy + e12 * uz
        acc_z += e20 * ux + e21 * uy + e22 * uz

    # 2. Column pairs (0 <= c < a): closed-form upper-triangle index p(c, a) with E^T @ U_c
    for c_base in range(0, a, 4):
        c = c_base + bl
        cm = c < a
        c_safe = tl.where(cm, c, 0)
        p = pair_off_m + (c_safe * (2 * n_m - c_safe - 1)) // 2 + (a - c_safe - 1)
        pb = p * 9
        e00 = tl.load(ERR_BLK_ptr + pb + 0, mask=cm, other=0.0).to(tl.float32)
        e01 = tl.load(ERR_BLK_ptr + pb + 1, mask=cm, other=0.0).to(tl.float32)
        e02 = tl.load(ERR_BLK_ptr + pb + 2, mask=cm, other=0.0).to(tl.float32)
        e10 = tl.load(ERR_BLK_ptr + pb + 3, mask=cm, other=0.0).to(tl.float32)
        e11 = tl.load(ERR_BLK_ptr + pb + 4, mask=cm, other=0.0).to(tl.float32)
        e12 = tl.load(ERR_BLK_ptr + pb + 5, mask=cm, other=0.0).to(tl.float32)
        e20 = tl.load(ERR_BLK_ptr + pb + 6, mask=cm, other=0.0).to(tl.float32)
        e21 = tl.load(ERR_BLK_ptr + pb + 7, mask=cm, other=0.0).to(tl.float32)
        e22 = tl.load(ERR_BLK_ptr + pb + 8, mask=cm, other=0.0).to(tl.float32)

        uc_base = (off_m + c_safe) * 36 + ks
        ucm = cm & k_mask
        ux = tl.load(UTILDE_ptr + uc_base + 0, mask=ucm, other=0.0).to(tl.float32)
        uy = tl.load(UTILDE_ptr + uc_base + 12, mask=ucm, other=0.0).to(tl.float32)
        uz = tl.load(UTILDE_ptr + uc_base + 24, mask=ucm, other=0.0).to(tl.float32)

        acc_x += e00 * ux + e10 * uy + e20 * uz
        acc_y += e01 * ux + e11 * uy + e21 * uz
        acc_z += e02 * ux + e12 * uy + e22 * uz

    s_a = tl.load(INV_SM_ptr + atom).to(tl.float32)
    rx = s_a * (yx_d + tl.sum(acc_x, axis=0))
    ry = s_a * (yy_d + tl.sum(acc_y, axis=0))
    rz = s_a * (yz_d + tl.sum(acc_z, axis=0))

    tl.store(RMW_ptr + ua_base + 0, rx, mask=km_1d)
    tl.store(RMW_ptr + ua_base + 12, ry, mask=km_1d)
    tl.store(RMW_ptr + ua_base + 24, rz, mask=km_1d)

    tl.atomic_add(MODE_SQ_ptr + mol * 12 + ks_1d, rx * rx + ry * ry + rz * rz, mask=km_1d)


@triton.jit
def _orb_loss_pair_bwd_kernel(
    ERR_BLK_ptr,
    I_ptr,
    J_ptr,
    OWNER_ptr,
    INV_SM_ptr,
    MOL_SCALE_ptr,
    UTILDE_ptr,
    GATOM_ptr,
    GRAD_LOSS_ptr,
    DPRED_BLK_ptr,
    P_COUNT,
    CHARB_EPS2,
    HAS_HVP: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    ps = tl.program_id(0).to(tl.int64) * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
    p_tot = P_COUNT.to(tl.int64)
    mask = ps < p_tot
    g_scale = tl.load(GRAD_LOSS_ptr).to(tl.float32)

    base = ps * 9
    e00 = tl.load(ERR_BLK_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
    e01 = tl.load(ERR_BLK_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
    e02 = tl.load(ERR_BLK_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
    e10 = tl.load(ERR_BLK_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
    e11 = tl.load(ERR_BLK_ptr + base + 4, mask=mask, other=0.0).to(tl.float32)
    e12 = tl.load(ERR_BLK_ptr + base + 5, mask=mask, other=0.0).to(tl.float32)
    e20 = tl.load(ERR_BLK_ptr + base + 6, mask=mask, other=0.0).to(tl.float32)
    e21 = tl.load(ERR_BLK_ptr + base + 7, mask=mask, other=0.0).to(tl.float32)
    e22 = tl.load(ERR_BLK_ptr + base + 8, mask=mask, other=0.0).to(tl.float32)

    ii = tl.load(I_ptr + ps, mask=mask, other=0).to(tl.int64)
    jj = tl.load(J_ptr + ps, mask=mask, other=0).to(tl.int64)
    mol = tl.load(OWNER_ptr + ii, mask=mask, other=0).to(tl.int64)
    si = tl.load(INV_SM_ptr + ii, mask=mask, other=0.0).to(tl.float32)
    sj = tl.load(INV_SM_ptr + jj, mask=mask, other=0.0).to(tl.float32)
    mscale = tl.load(MOL_SCALE_ptr + mol, mask=mask, other=0.0).to(tl.float32)
    pw = 2.0 * mscale * (0.5 + 6.0 * si * sj)

    inv9 = 0.1111111111111111
    sq = e00 * e00 + e01 * e01 + e02 * e02 + e10 * e10 + e11 * e11 + e12 * e12 + e20 * e20 + e21 * e21 + e22 * e22
    c_fac = pw * inv9 * tl.rsqrt(sq * inv9 + CHARB_EPS2)
    l1_fac = pw * (0.5 * inv9)

    d00 = c_fac * e00 + l1_fac * tl.where(e00 > 0.0, 1.0, tl.where(e00 < 0.0, -1.0, 0.0))
    d01 = c_fac * e01 + l1_fac * tl.where(e01 > 0.0, 1.0, tl.where(e01 < 0.0, -1.0, 0.0))
    d02 = c_fac * e02 + l1_fac * tl.where(e02 > 0.0, 1.0, tl.where(e02 < 0.0, -1.0, 0.0))
    d10 = c_fac * e10 + l1_fac * tl.where(e10 > 0.0, 1.0, tl.where(e10 < 0.0, -1.0, 0.0))
    d11 = c_fac * e11 + l1_fac * tl.where(e11 > 0.0, 1.0, tl.where(e11 < 0.0, -1.0, 0.0))
    d12 = c_fac * e12 + l1_fac * tl.where(e12 > 0.0, 1.0, tl.where(e12 < 0.0, -1.0, 0.0))
    d20 = c_fac * e20 + l1_fac * tl.where(e20 > 0.0, 1.0, tl.where(e20 < 0.0, -1.0, 0.0))
    d21 = c_fac * e21 + l1_fac * tl.where(e21 > 0.0, 1.0, tl.where(e21 < 0.0, -1.0, 0.0))
    d22 = c_fac * e22 + l1_fac * tl.where(e22 > 0.0, 1.0, tl.where(e22 < 0.0, -1.0, 0.0))

    if HAS_HVP:
        gi_b = ii * 36
        gj_b = jj * 36
        for k in tl.static_range(0, 12):
            gix = tl.load(GATOM_ptr + gi_b + 0 + k, mask=mask, other=0.0).to(tl.float32)
            giy = tl.load(GATOM_ptr + gi_b + 12 + k, mask=mask, other=0.0).to(tl.float32)
            giz = tl.load(GATOM_ptr + gi_b + 24 + k, mask=mask, other=0.0).to(tl.float32)

            ujx = tl.load(UTILDE_ptr + gj_b + 0 + k, mask=mask, other=0.0).to(tl.float32)
            ujy = tl.load(UTILDE_ptr + gj_b + 12 + k, mask=mask, other=0.0).to(tl.float32)
            ujz = tl.load(UTILDE_ptr + gj_b + 24 + k, mask=mask, other=0.0).to(tl.float32)

            uix = tl.load(UTILDE_ptr + gi_b + 0 + k, mask=mask, other=0.0).to(tl.float32)
            uiy = tl.load(UTILDE_ptr + gi_b + 12 + k, mask=mask, other=0.0).to(tl.float32)
            uiz = tl.load(UTILDE_ptr + gi_b + 24 + k, mask=mask, other=0.0).to(tl.float32)

            gjx = tl.load(GATOM_ptr + gj_b + 0 + k, mask=mask, other=0.0).to(tl.float32)
            gjy = tl.load(GATOM_ptr + gj_b + 12 + k, mask=mask, other=0.0).to(tl.float32)
            gjz = tl.load(GATOM_ptr + gj_b + 24 + k, mask=mask, other=0.0).to(tl.float32)

            d00 += gix * ujx + uix * gjx
            d01 += gix * ujy + uix * gjy
            d02 += gix * ujz + uix * gjz
            d10 += giy * ujx + uiy * gjx
            d11 += giy * ujy + uiy * gjy
            d12 += giy * ujz + uiy * gjz
            d20 += giz * ujx + uiz * gjx
            d21 += giz * ujy + uiz * gjy
            d22 += giz * ujz + uiz * gjz

    tl.store(DPRED_BLK_ptr + base + 0, g_scale * d00, mask=mask)
    tl.store(DPRED_BLK_ptr + base + 1, g_scale * d01, mask=mask)
    tl.store(DPRED_BLK_ptr + base + 2, g_scale * d02, mask=mask)
    tl.store(DPRED_BLK_ptr + base + 3, g_scale * d10, mask=mask)
    tl.store(DPRED_BLK_ptr + base + 4, g_scale * d11, mask=mask)
    tl.store(DPRED_BLK_ptr + base + 5, g_scale * d12, mask=mask)
    tl.store(DPRED_BLK_ptr + base + 6, g_scale * d20, mask=mask)
    tl.store(DPRED_BLK_ptr + base + 7, g_scale * d21, mask=mask)
    tl.store(DPRED_BLK_ptr + base + 8, g_scale * d22, mask=mask)


@triton.jit
def _orb_loss_diag_bwd_kernel(
    ERR_DIAG_ptr,
    OWNER_ptr,
    INV_SM_ptr,
    MOL_SCALE_ptr,
    UTILDE_ptr,
    GATOM_ptr,
    GRAD_LOSS_ptr,
    DPRED_DIAG_ptr,
    N_COUNT,
    CHARB_EPS2,
    HAS_HVP: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    ns = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    n_tot = N_COUNT.to(tl.int64)
    mask = ns < n_tot
    g_scale = tl.load(GRAD_LOSS_ptr).to(tl.float32)

    base = ns * 9
    e00 = tl.load(ERR_DIAG_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
    e01 = tl.load(ERR_DIAG_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
    e02 = tl.load(ERR_DIAG_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
    e10 = tl.load(ERR_DIAG_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
    e11 = tl.load(ERR_DIAG_ptr + base + 4, mask=mask, other=0.0).to(tl.float32)
    e12 = tl.load(ERR_DIAG_ptr + base + 5, mask=mask, other=0.0).to(tl.float32)
    e20 = tl.load(ERR_DIAG_ptr + base + 6, mask=mask, other=0.0).to(tl.float32)
    e21 = tl.load(ERR_DIAG_ptr + base + 7, mask=mask, other=0.0).to(tl.float32)
    e22 = tl.load(ERR_DIAG_ptr + base + 8, mask=mask, other=0.0).to(tl.float32)

    mol = tl.load(OWNER_ptr + ns, mask=mask, other=0).to(tl.int64)
    sa = tl.load(INV_SM_ptr + ns, mask=mask, other=0.0).to(tl.float32)
    mscale = tl.load(MOL_SCALE_ptr + mol, mask=mask, other=0.0).to(tl.float32)
    dw = mscale * (0.5 + 6.0 * sa * sa)

    inv9 = 0.1111111111111111
    sq = e00 * e00 + e01 * e01 + e02 * e02 + e10 * e10 + e11 * e11 + e12 * e12 + e20 * e20 + e21 * e21 + e22 * e22
    c_fac = dw * inv9 * tl.rsqrt(sq * inv9 + CHARB_EPS2)
    l1_fac = dw * (0.5 * inv9)

    d00 = c_fac * e00 + l1_fac * tl.where(e00 > 0.0, 1.0, tl.where(e00 < 0.0, -1.0, 0.0))
    d01 = c_fac * e01 + l1_fac * tl.where(e01 > 0.0, 1.0, tl.where(e01 < 0.0, -1.0, 0.0))
    d02 = c_fac * e02 + l1_fac * tl.where(e02 > 0.0, 1.0, tl.where(e02 < 0.0, -1.0, 0.0))
    d10 = c_fac * e10 + l1_fac * tl.where(e10 > 0.0, 1.0, tl.where(e10 < 0.0, -1.0, 0.0))
    d11 = c_fac * e11 + l1_fac * tl.where(e11 > 0.0, 1.0, tl.where(e11 < 0.0, -1.0, 0.0))
    d12 = c_fac * e12 + l1_fac * tl.where(e12 > 0.0, 1.0, tl.where(e12 < 0.0, -1.0, 0.0))
    d20 = c_fac * e20 + l1_fac * tl.where(e20 > 0.0, 1.0, tl.where(e20 < 0.0, -1.0, 0.0))
    d21 = c_fac * e21 + l1_fac * tl.where(e21 > 0.0, 1.0, tl.where(e21 < 0.0, -1.0, 0.0))
    d22 = c_fac * e22 + l1_fac * tl.where(e22 > 0.0, 1.0, tl.where(e22 < 0.0, -1.0, 0.0))

    if HAS_HVP:
        ga_b = ns * 36
        for k in tl.static_range(0, 12):
            gax = tl.load(GATOM_ptr + ga_b + 0 + k, mask=mask, other=0.0).to(tl.float32)
            gay = tl.load(GATOM_ptr + ga_b + 12 + k, mask=mask, other=0.0).to(tl.float32)
            gaz = tl.load(GATOM_ptr + ga_b + 24 + k, mask=mask, other=0.0).to(tl.float32)

            uax = tl.load(UTILDE_ptr + ga_b + 0 + k, mask=mask, other=0.0).to(tl.float32)
            uay = tl.load(UTILDE_ptr + ga_b + 12 + k, mask=mask, other=0.0).to(tl.float32)
            uaz = tl.load(UTILDE_ptr + ga_b + 24 + k, mask=mask, other=0.0).to(tl.float32)

            d00 += gax * uax
            d01 += gax * uay
            d02 += gax * uaz
            d10 += gay * uax
            d11 += gay * uay
            d12 += gay * uaz
            d20 += gaz * uax
            d21 += gaz * uay
            d22 += gaz * uaz

    tl.store(DPRED_DIAG_ptr + base + 0, g_scale * d00, mask=mask)
    tl.store(DPRED_DIAG_ptr + base + 1, g_scale * d01, mask=mask)
    tl.store(DPRED_DIAG_ptr + base + 2, g_scale * d02, mask=mask)
    tl.store(DPRED_DIAG_ptr + base + 3, g_scale * d10, mask=mask)
    tl.store(DPRED_DIAG_ptr + base + 4, g_scale * d11, mask=mask)
    tl.store(DPRED_DIAG_ptr + base + 5, g_scale * d12, mask=mask)
    tl.store(DPRED_DIAG_ptr + base + 6, g_scale * d20, mask=mask)
    tl.store(DPRED_DIAG_ptr + base + 7, g_scale * d21, mask=mask)
    tl.store(DPRED_DIAG_ptr + base + 8, g_scale * d22, mask=mask)


class _FusedEquivariantCompositeLossFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        pred_blocks: torch.Tensor,
        pred_diag: torch.Tensor,
        upper: torch.Tensor,
        rotation: torch.Tensor,
        i_idx: torch.Tensor,
        j_idx: torch.Tensor,
        node_owner: torch.Tensor,
        pair_upper: torch.Tensor,
        diag_upper: torch.Tensor,
        pair_weight: torch.Tensor,
        diag_weight: torch.Tensor,
        sizes_gpu: torch.Tensor,
        inv_sqrt_m: torch.Tensor,
        u_tilde: torch.Tensor | None,
        n_mols: int,
        charb_eps: float,
        hvp_eps: float,
        lambda_rot: float,
        lambda_hvp: float,
    ):
        device = pred_diag.device
        pb_c = pred_blocks.contiguous()
        pd_c = pred_diag.contiguous()
        up_c = upper.contiguous()
        rot_c = rotation.contiguous()
        i_c = i_idx.contiguous()
        j_c = j_idx.contiguous()
        owner_c = node_owner.contiguous()
        pu_c = pair_upper.reshape(-1, 9).contiguous()
        du_c = diag_upper.reshape(-1, 9).contiguous()
        pw_c = pair_weight.contiguous()
        dw_c = diag_weight.contiguous()
        ism_c = inv_sqrt_m.contiguous()

        p_count = int(pb_c.shape[0])
        n_count = int(pd_c.shape[0])

        # O(N) closed-form molecule mass-normalization denominator:
        # sum_{a in m} base_dw + sum_{i<j in m} base_pw = (0.5 * N_m^2 + 6 * (sum_{a in m} s_a)^2) / (B * N_m^2)
        s_sum = torch.zeros(n_mols, device=device, dtype=torch.float32).index_add_(0, owner_c, ism_c)
        sizes_i64 = sizes_gpu.to(device=device, dtype=torch.int64)
        n_f = sizes_i64.to(torch.float32)
        den = (0.5 * n_f * n_f + 6.0 * s_sum * s_sum).clamp_min(1e-12)
        mol_scale = ((1.0 / float(n_mols)) / den).contiguous()

        err_blk = torch.empty((p_count, 9), device=device, dtype=torch.float32)
        err_diag = torch.empty((n_count, 9), device=device, dtype=torch.float32)
        n_p_tiles = triton.cdiv(p_count, 128) if p_count > 0 else 0
        n_d_tiles = triton.cdiv(n_count, 128) if n_count > 0 else 0
        partials = torch.zeros((max(1, n_p_tiles + n_d_tiles), 2), device=device, dtype=torch.float32)
        charb_eps_f = float(charb_eps)
        charb_eps2_f = charb_eps_f * charb_eps_f

        if p_count > 0:
            _orb_loss_pair_fwd_kernel[(n_p_tiles,)](
                pb_c,
                up_c,
                pu_c,
                rot_c,
                i_c,
                j_c,
                owner_c,
                ism_c,
                mol_scale,
                pw_c,
                err_blk,
                partials,
                p_count,
                charb_eps_f,
                charb_eps2_f,
                BLOCK_P=128,
                num_warps=4,
            )
        if n_count > 0:
            _orb_loss_diag_fwd_kernel[(n_d_tiles,)](
                pd_c,
                up_c,
                du_c,
                rot_c,
                owner_c,
                ism_c,
                mol_scale,
                dw_c,
                err_diag,
                partials[n_p_tiles:],
                n_count,
                charb_eps_f,
                charb_eps2_f,
                BLOCK_N=128,
                num_warps=4,
            )

        acc = partials.sum(dim=0)
        block_loss = acc[0]
        raw_block_rmse = acc[1]
        has_hvp = u_tilde is not None

        if not has_hvp:
            z = block_loss.new_zeros(())
            empty_u = pb_c.new_empty((0,))
            ctx.save_for_backward(err_blk, err_diag, i_c, j_c, owner_c, ism_c, mol_scale, empty_u, empty_u)
            ctx.has_hvp = False
            ctx.charb_eps2 = charb_eps2_f
            ctx.p_count = p_count
            ctx.n_count = n_count
            ctx.mark_non_differentiable(block_loss, z, z, raw_block_rmse)
            return block_loss.clone(), block_loss, z, z, raw_block_rmse

        ut_c = u_tilde.contiguous()
        atom_off = torch.zeros(n_mols + 1, device=device, dtype=torch.int64)
        torch.cumsum(sizes_i64, dim=0, out=atom_off[1:])
        pair_counts = (sizes_i64 * (sizes_i64 - 1)) // 2
        pair_off = torch.zeros(n_mols + 1, device=device, dtype=torch.int64)
        torch.cumsum(pair_counts, dim=0, out=pair_off[1:])

        rmw = torch.empty((n_count, 3, 12), device=device, dtype=torch.float32)
        mode_sq = torch.zeros((n_mols, 12), device=device, dtype=torch.float32)
        if n_count > 0:
            _orb_loss_atom_hvp_fwd_kernel[(n_count,)](
                err_blk,
                err_diag,
                ut_c,
                owner_c,
                atom_off,
                pair_off,
                ism_c,
                rmw,
                mode_sq,
                num_warps=2,
            )

        hvp_eps_f = float(hvp_eps)
        denom_mode = torch.sqrt(mode_sq + hvp_eps_f * hvp_eps_f)
        mode_charb = denom_mode - hvp_eps_f
        rot_loss = mode_charb[:, :3].mean()
        hvp_loss = mode_charb[:, 3:].mean()
        total = block_loss + float(lambda_rot) * rot_loss + float(lambda_hvp) * hvp_loss

        w_modes = mode_sq.new_empty(12)
        w_modes[:3] = float(lambda_rot) / (3.0 * float(n_mols))
        w_modes[3:] = float(lambda_hvp) / (9.0 * float(n_mols))
        mode_coeff = (w_modes[None, :] / denom_mode).index_select(0, owner_c)  # (N, 12)
        g_atom = (ism_c[:, None, None] * rmw * mode_coeff[:, None, :]).contiguous()

        ctx.save_for_backward(err_blk, err_diag, i_c, j_c, owner_c, ism_c, mol_scale, ut_c, g_atom)
        ctx.has_hvp = True
        ctx.charb_eps2 = charb_eps2_f
        ctx.p_count = p_count
        ctx.n_count = n_count
        ctx.mark_non_differentiable(block_loss, rot_loss, hvp_loss, raw_block_rmse)
        return total, block_loss, rot_loss, hvp_loss, raw_block_rmse

    @staticmethod
    def backward(ctx, grad_total, _gb, _gr, _gh, _graw):
        err_blk, err_diag, i_c, j_c, owner_c, ism_c, mol_scale, ut_c, g_atom = ctx.saved_tensors
        p_count = ctx.p_count
        n_count = ctx.n_count
        has_hvp = ctx.has_hvp
        charb_eps2_f = ctx.charb_eps2
        g_loss = grad_total.to(torch.float32).contiguous()

        d_pb = None
        if ctx.needs_input_grad[0]:
            d_pb = torch.empty((p_count, 3, 3), device=err_diag.device, dtype=torch.float32)
            if p_count > 0:
                _orb_loss_pair_bwd_kernel[(triton.cdiv(p_count, 128),)](
                    err_blk,
                    i_c,
                    j_c,
                    owner_c,
                    ism_c,
                    mol_scale,
                    ut_c,
                    g_atom,
                    g_loss,
                    d_pb,
                    p_count,
                    charb_eps2_f,
                    HAS_HVP=has_hvp,
                    BLOCK_P=128,
                    num_warps=4,
                )

        d_pd = None
        if ctx.needs_input_grad[1]:
            d_pd = torch.empty((n_count, 3, 3), device=err_diag.device, dtype=torch.float32)
            if n_count > 0:
                _orb_loss_diag_bwd_kernel[(triton.cdiv(n_count, 128),)](
                    err_diag,
                    owner_c,
                    ism_c,
                    mol_scale,
                    ut_c,
                    g_atom,
                    g_loss,
                    d_pd,
                    n_count,
                    charb_eps2_f,
                    HAS_HVP=has_hvp,
                    BLOCK_N=128,
                    num_warps=4,
                )

        return (d_pb, d_pd) + (None,) * 17


def fused_equivariant_composite_loss(
    pred_blocks: torch.Tensor,
    pred_diag: torch.Tensor,
    upper: torch.Tensor,
    rotation: torch.Tensor,
    masses: torch.Tensor,
    indices: dict[str, torch.Tensor],
    n_mols: int,
    *,
    u_tilde: torch.Tensor | None,
    charb_eps: float = 1e-3,
    hvp_eps: float = 5e-4,
    lambda_rot: float = 0.5,
    lambda_hvp: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    inv_sqrt_m = masses.to(dtype=torch.float32).clamp_min(1.0).rsqrt()
    return _FusedEquivariantCompositeLossFn.apply(
        pred_blocks,
        pred_diag,
        upper,
        rotation,
        indices["i"],
        indices["j"],
        indices["node_owner"],
        indices["pair_upper"],
        indices["diag_upper"],
        indices["pair_weight"],
        indices["diag_weight"],
        indices["sizes_gpu"],
        inv_sqrt_m,
        u_tilde,
        int(n_mols),
        float(charb_eps),
        float(hvp_eps),
        float(lambda_rot),
        float(lambda_hvp),
    )
