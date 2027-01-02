"""TorchInductor & CUDA-Graph compatible `torch.library.custom_op` wrappers for HIP-Orb Triton kernels."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import torch
from torch.nn import functional as F

from hip_orb.kernels.cartesian import (
    BidirectionalCSR,
    _cartesian_undir_pair_block_v2_eager,
    _cartesian_undir_pair_cf_v2_eager,
    _cartesian_undir_pair_invariants_v2_eager,
    _csr_cartesian_mp_eager,
    _csr_mp_fwd_kernel,
    _undir_pair_block_v2_split_fwd_kernel,
    _undir_pair_cf_v2_fwd_kernel,
    _undir_pair_inv_v2_fwd_kernel,
    is_sm89,
)
from hip_orb.kernels.gemm import get_gpu_arch, row_rrms_op

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    from types import SimpleNamespace

    HAS_TRITON = False
    triton = SimpleNamespace(jit=lambda fn: fn, cdiv=lambda x, y: (x + y - 1) // y)
    tl = SimpleNamespace(constexpr=int)

# ==============================================================================
# TRITON KERNELS FOR FACTORED EDGE MLPS, STATIC COMPACTION & 64-BIT ASSEMBLY
# ==============================================================================


@triton.jit
def _factored_bb_l0_silu_kernel(
    PRE_E_ptr,
    PROJ_S_ptr,
    PROJ_R_ptr,
    SENDERS_ptr,
    RECEIVERS_ptr,
    OUT_ptr,
    N_ACTIVE_ptr,
    E_ROWS,
    H_DIM: tl.constexpr,
    HAS_N_ACTIVE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    cols = h_blk * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    col_mask = cols < H_DIM
    if e >= E_ROWS:
        return
    out_base = e * H_DIM + cols
    if HAS_N_ACTIVE:
        n_act = tl.load(N_ACTIVE_ptr).to(tl.int64)
        if e >= n_act:
            tl.store(OUT_ptr + out_base, 0.0, mask=col_mask)
            return

    s = tl.load(SENDERS_ptr + e).to(tl.int64)
    r = tl.load(RECEIVERS_ptr + e).to(tl.int64)
    pe = tl.load(PRE_E_ptr + out_base, mask=col_mask, other=0.0).to(tl.float32)
    ps = tl.load(PROJ_S_ptr + s * H_DIM + cols, mask=col_mask, other=0.0).to(tl.float32)
    pr = tl.load(PROJ_R_ptr + r * H_DIM + cols, mask=col_mask, other=0.0).to(tl.float32)
    z = pe + ps + pr
    val = z * tl.sigmoid(z)
    tl.store(OUT_ptr + out_base, val, mask=col_mask)


@triton.jit
def _factored_head_gate_l0_silu_kernel(
    EC_PROJ_ptr,
    S_EC_ptr,
    P_SRC_ptr,
    P_DST_ptr,
    S_TR_ptr,
    BIAS_ptr,
    SRC_ptr,
    DST_ptr,
    OUT_ptr,
    N_ACTIVE_ptr,
    INV_DIM,
    EPS,
    E_ROWS,
    H_DIM: tl.constexpr,
    HAS_N_ACTIVE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    cols = h_blk * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    col_mask = cols < H_DIM
    if e >= E_ROWS:
        return
    out_base = e * H_DIM + cols
    if HAS_N_ACTIVE:
        n_act = tl.load(N_ACTIVE_ptr).to(tl.int64)
        if e >= n_act:
            tl.store(OUT_ptr + out_base, 0.0, mask=col_mask)
            return

    a = tl.load(SRC_ptr + e).to(tl.int64)
    b = tl.load(DST_ptr + e).to(tl.int64)
    sec = tl.load(S_EC_ptr + e).to(tl.float32)
    sa = tl.load(S_TR_ptr + a).to(tl.float32)
    sb = tl.load(S_TR_ptr + b).to(tl.float32)
    rrms = tl.rsqrt((sec + sa + sb) * INV_DIM + EPS)

    ec_v = tl.load(EC_PROJ_ptr + out_base, mask=col_mask, other=0.0).to(tl.float32)
    pa_v = tl.load(P_SRC_ptr + a * H_DIM + cols, mask=col_mask, other=0.0).to(tl.float32)
    pb_v = tl.load(P_DST_ptr + b * H_DIM + cols, mask=col_mask, other=0.0).to(tl.float32)
    bias_v = tl.load(BIAS_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)

    z = (ec_v + pa_v + pb_v) * rrms + bias_v
    val = z * tl.sigmoid(z)
    tl.store(OUT_ptr + out_base, val, mask=col_mask)


@triton.jit
def _compact_mask_static_kernel(
    MASK_ptr,
    PREFIX_ptr,
    OUT_IDX_ptr,
    N_TOTAL,
    CAP,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    in_bounds = offs < N_TOTAL
    active = tl.load(MASK_ptr + offs, mask=in_bounds, other=0).to(tl.int32) != 0
    pos = tl.load(PREFIX_ptr + offs, mask=in_bounds, other=0).to(tl.int64) - 1
    write_mask = in_bounds & active & (pos >= 0) & (pos < CAP)
    tl.store(OUT_IDX_ptr + pos, offs.to(tl.int64), mask=write_mask)


@triton.jit
def _assemble_equal_dense_pairs_kernel(
    BLOCKS_ptr,
    LOCAL_I_ptr,
    LOCAL_J_ptr,
    PAIR_MOL_ptr,
    OUT_ptr,
    N_PAIRS,
    DIM3: tl.constexpr,
    STRIDE_MOL,
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    p = pid * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
    m = p < N_PAIRS
    mol = tl.load(PAIR_MOL_ptr + p, mask=m, other=0).to(tl.int64)
    li = tl.load(LOCAL_I_ptr + p, mask=m, other=0).to(tl.int64)
    lj = tl.load(LOCAL_J_ptr + p, mask=m, other=0).to(tl.int64)
    mol_base = mol * STRIDE_MOL
    ri = 3 * li
    rj = 3 * lj
    b_base = p * 9
    for r in tl.static_range(3):
        for c in tl.static_range(3):
            val = tl.load(BLOCKS_ptr + b_base + (r * 3 + c), mask=m, other=0.0)
            tl.store(OUT_ptr + mol_base + (ri + r) * DIM3 + (rj + c), val, mask=m)
            tl.store(OUT_ptr + mol_base + (rj + c) * DIM3 + (ri + r), val, mask=m)


@triton.jit
def _assemble_equal_dense_diag_kernel(
    DIAG_ptr,
    OUT_ptr,
    B_MOLS,
    N_ATOMS,
    DIM3: tl.constexpr,
    STRIDE_MOL,
    BLOCK_A: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    a = pid * BLOCK_A + tl.arange(0, BLOCK_A).to(tl.int64)
    total_atoms = B_MOLS * N_ATOMS
    m = a < total_atoms
    mol = a // N_ATOMS
    la = a - mol * N_ATOMS
    mol_base = mol * STRIDE_MOL
    ra = 3 * la
    d_base = a * 9
    for r in tl.static_range(3):
        for c in tl.static_range(3):
            val = tl.load(DIAG_ptr + d_base + (r * 3 + c), mask=m, other=0.0)
            tl.store(OUT_ptr + mol_base + (ra + r) * DIM3 + (ra + c), val, mask=m)


@triton.jit
def _undir_pair_inv_v2_masked_kernel(
    H_ptr,
    I_ptr,
    J_ptr,
    EU_ptr,
    EVEN_ptr,
    ODD_ptr,
    N_ACTIVE_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    C_FAST: tl.constexpr = False,
    NC_BLOCKS: tl.constexpr = 1,
):
    if C_FAST:
        pid = tl.program_id(0).to(tl.int64)
        e = pid // NC_BLOCKS
        c_blk = pid % NC_BLOCKS
    else:
        e = tl.program_id(0).to(tl.int64)
        c_blk = tl.program_id(1).to(tl.int64)
    cs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = cs < C
    ev_base = e * 9 * C + cs
    od_base = e * 5 * C + cs

    n_act = tl.load(N_ACTIVE_ptr).to(tl.int64)
    if e >= n_act:
        for k in tl.static_range(9):
            tl.store(EVEN_ptr + ev_base + k * C, 0.0, mask=mask)
        for k in tl.static_range(5):
            tl.store(ODD_ptr + od_base + k * C, 0.0, mask=mask)
        return

    i = tl.load(I_ptr + e).to(tl.int64)
    j = tl.load(J_ptr + e).to(tl.int64)
    ux = tl.load(EU_ptr + e * 3 + 0).to(tl.float32)
    uy = tl.load(EU_ptr + e * 3 + 1).to(tl.float32)
    uz = tl.load(EU_ptr + e * 3 + 2).to(tl.float32)

    ib = i * 12 * C + cs
    jb = j * 12 * C + cs
    xi00 = tl.load(H_ptr + ib + 0 * C, mask=mask, other=0.0).to(tl.float32)
    xi01 = tl.load(H_ptr + ib + 1 * C, mask=mask, other=0.0).to(tl.float32)
    xi02 = tl.load(H_ptr + ib + 2 * C, mask=mask, other=0.0).to(tl.float32)
    xi10 = tl.load(H_ptr + ib + 3 * C, mask=mask, other=0.0).to(tl.float32)
    xi11 = tl.load(H_ptr + ib + 4 * C, mask=mask, other=0.0).to(tl.float32)
    xi12 = tl.load(H_ptr + ib + 5 * C, mask=mask, other=0.0).to(tl.float32)
    xi20 = tl.load(H_ptr + ib + 6 * C, mask=mask, other=0.0).to(tl.float32)
    xi21 = tl.load(H_ptr + ib + 7 * C, mask=mask, other=0.0).to(tl.float32)
    xi22 = tl.load(H_ptr + ib + 8 * C, mask=mask, other=0.0).to(tl.float32)
    pix = tl.load(H_ptr + ib + 9 * C, mask=mask, other=0.0).to(tl.float32)
    piy = tl.load(H_ptr + ib + 10 * C, mask=mask, other=0.0).to(tl.float32)
    piz = tl.load(H_ptr + ib + 11 * C, mask=mask, other=0.0).to(tl.float32)

    xj00 = tl.load(H_ptr + jb + 0 * C, mask=mask, other=0.0).to(tl.float32)
    xj01 = tl.load(H_ptr + jb + 1 * C, mask=mask, other=0.0).to(tl.float32)
    xj02 = tl.load(H_ptr + jb + 2 * C, mask=mask, other=0.0).to(tl.float32)
    xj10 = tl.load(H_ptr + jb + 3 * C, mask=mask, other=0.0).to(tl.float32)
    xj11 = tl.load(H_ptr + jb + 4 * C, mask=mask, other=0.0).to(tl.float32)
    xj12 = tl.load(H_ptr + jb + 5 * C, mask=mask, other=0.0).to(tl.float32)
    xj20 = tl.load(H_ptr + jb + 6 * C, mask=mask, other=0.0).to(tl.float32)
    xj21 = tl.load(H_ptr + jb + 7 * C, mask=mask, other=0.0).to(tl.float32)
    xj22 = tl.load(H_ptr + jb + 8 * C, mask=mask, other=0.0).to(tl.float32)
    pjx = tl.load(H_ptr + jb + 9 * C, mask=mask, other=0.0).to(tl.float32)
    pjy = tl.load(H_ptr + jb + 10 * C, mask=mask, other=0.0).to(tl.float32)
    pjz = tl.load(H_ptr + jb + 11 * C, mask=mask, other=0.0).to(tl.float32)

    third = 0.3333333333333333
    tri = (xi00 + xi11 + xi22) * third
    trj = (xj00 + xj11 + xj22) * third

    viu_x = xi00 * ux + xi01 * uy + xi02 * uz
    viu_y = xi10 * ux + xi11 * uy + xi12 * uz
    viu_z = xi20 * ux + xi21 * uy + xi22 * uz
    wiu_x = xi00 * ux + xi10 * uy + xi20 * uz
    wiu_y = xi01 * ux + xi11 * uy + xi21 * uz
    wiu_z = xi02 * ux + xi12 * uy + xi22 * uz

    vju_x = xj00 * ux + xj01 * uy + xj02 * uz
    vju_y = xj10 * ux + xj11 * uy + xj12 * uz
    vju_z = xj20 * ux + xj21 * uy + xj22 * uz
    wju_x = xj00 * ux + xj10 * uy + xj20 * uz
    wju_y = xj01 * ux + xj11 * uy + xj21 * uz
    wju_z = xj02 * ux + xj12 * uy + xj22 * uz

    uxi = viu_x * ux + viu_y * uy + viu_z * uz
    uxj = vju_x * ux + vju_y * uy + vju_z * uz
    upi = pix * ux + piy * uy + piz * uz
    upj = pjx * ux + pjy * uy + pjz * uz

    tr_ij = (
        xi00 * xj00 + xi01 * xj10 + xi02 * xj20
        + xi10 * xj01 + xi11 * xj11 + xi12 * xj21
        + xi20 * xj02 + xi21 * xj12 + xi22 * xj22
    )
    tr_ijt = (
        xi00 * xj00 + xi01 * xj01 + xi02 * xj02
        + xi10 * xj10 + xi11 * xj11 + xi12 * xj12
        + xi20 * xj20 + xi21 * xj21 + xi22 * xj22
    )

    vv_dot = viu_x * vju_x + viu_y * vju_y + viu_z * vju_z
    ww_dot = wiu_x * wju_x + wiu_y * wju_y + wiu_z * wju_z
    pp_dot = pix * pjx + piy * pjy + piz * pjz
    pi_vj = pix * vju_x + piy * vju_y + piz * vju_z
    pj_vi = pjx * viu_x + pjy * viu_y + pjz * viu_z

    # Must match `_undir_pair_inv_v2_fwd_kernel` & `_cartesian_undir_pair_invariants_v2_eager` verbatim!
    tl.store(EVEN_ptr + ev_base + 0 * C, tri + trj, mask=mask)
    tl.store(EVEN_ptr + ev_base + 1 * C, uxi + uxj, mask=mask)
    tl.store(EVEN_ptr + ev_base + 2 * C, upi - upj, mask=mask)
    tl.store(EVEN_ptr + ev_base + 3 * C, tr_ijt, mask=mask)
    tl.store(EVEN_ptr + ev_base + 4 * C, tr_ij, mask=mask)
    tl.store(EVEN_ptr + ev_base + 5 * C, vv_dot, mask=mask)
    tl.store(EVEN_ptr + ev_base + 6 * C, ww_dot, mask=mask)
    tl.store(EVEN_ptr + ev_base + 7 * C, pp_dot, mask=mask)
    tl.store(EVEN_ptr + ev_base + 8 * C, pi_vj - pj_vi, mask=mask)

    tl.store(ODD_ptr + od_base + 0 * C, tri - trj, mask=mask)
    tl.store(ODD_ptr + od_base + 1 * C, uxi - uxj, mask=mask)
    tl.store(ODD_ptr + od_base + 2 * C, upi + upj, mask=mask)
    tl.store(
        ODD_ptr + od_base + 3 * C,
        (viu_x * wju_x + viu_y * wju_y + viu_z * wju_z) - (vju_x * wiu_x + vju_y * wiu_y + vju_z * wiu_z),
        mask=mask,
    )
    tl.store(ODD_ptr + od_base + 4 * C, pi_vj + pj_vi, mask=mask)


@triton.jit
def _undir_pair_inv_v2_norm_kernel(
    H_ptr,
    I_ptr,
    J_ptr,
    EU_ptr,
    EVEN_ptr,
    ODD_ptr,
    N_ACTIVE_ptr,
    INV_9C,
    INV_5C,
    EVEN_EPS,
    ODD_EPS,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_N_ACTIVE: tl.constexpr = False,
):
    """Fused undirected V2 pair-invariant extraction + in-register RMSNorm (rrms) across all C <= 256 channels.

    Eliminates 2 full-tensor `F.rms_norm` HBM read+write passes (~1.85 GB/chunk at C=256) while keeping
    normalized outputs at exact unit RMS = 1.0 (zero FP16 subnormal underflow when `gamma` is folded into W).
    """
    e = tl.program_id(0).to(tl.int64)
    cs = tl.arange(0, BLOCK_C).to(tl.int64)
    mask = cs < C
    ev_base = e * 9 * C + cs
    od_base = e * 5 * C + cs

    if HAS_N_ACTIVE:
        n_act = tl.load(N_ACTIVE_ptr).to(tl.int64)
        if e >= n_act:
            for k in tl.static_range(9):
                tl.store(EVEN_ptr + ev_base + k * C, 0.0, mask=mask)
            for k in tl.static_range(5):
                tl.store(ODD_ptr + od_base + k * C, 0.0, mask=mask)
            return

    i = tl.load(I_ptr + e).to(tl.int64)
    j = tl.load(J_ptr + e).to(tl.int64)
    ux = tl.load(EU_ptr + e * 3 + 0).to(tl.float32)
    uy = tl.load(EU_ptr + e * 3 + 1).to(tl.float32)
    uz = tl.load(EU_ptr + e * 3 + 2).to(tl.float32)

    ib = i * 12 * C + cs
    jb = j * 12 * C + cs
    xi00 = tl.load(H_ptr + ib + 0 * C, mask=mask, other=0.0).to(tl.float32)
    xi01 = tl.load(H_ptr + ib + 1 * C, mask=mask, other=0.0).to(tl.float32)
    xi02 = tl.load(H_ptr + ib + 2 * C, mask=mask, other=0.0).to(tl.float32)
    xi10 = tl.load(H_ptr + ib + 3 * C, mask=mask, other=0.0).to(tl.float32)
    xi11 = tl.load(H_ptr + ib + 4 * C, mask=mask, other=0.0).to(tl.float32)
    xi12 = tl.load(H_ptr + ib + 5 * C, mask=mask, other=0.0).to(tl.float32)
    xi20 = tl.load(H_ptr + ib + 6 * C, mask=mask, other=0.0).to(tl.float32)
    xi21 = tl.load(H_ptr + ib + 7 * C, mask=mask, other=0.0).to(tl.float32)
    xi22 = tl.load(H_ptr + ib + 8 * C, mask=mask, other=0.0).to(tl.float32)
    pix = tl.load(H_ptr + ib + 9 * C, mask=mask, other=0.0).to(tl.float32)
    piy = tl.load(H_ptr + ib + 10 * C, mask=mask, other=0.0).to(tl.float32)
    piz = tl.load(H_ptr + ib + 11 * C, mask=mask, other=0.0).to(tl.float32)

    xj00 = tl.load(H_ptr + jb + 0 * C, mask=mask, other=0.0).to(tl.float32)
    xj01 = tl.load(H_ptr + jb + 1 * C, mask=mask, other=0.0).to(tl.float32)
    xj02 = tl.load(H_ptr + jb + 2 * C, mask=mask, other=0.0).to(tl.float32)
    xj10 = tl.load(H_ptr + jb + 3 * C, mask=mask, other=0.0).to(tl.float32)
    xj11 = tl.load(H_ptr + jb + 4 * C, mask=mask, other=0.0).to(tl.float32)
    xj12 = tl.load(H_ptr + jb + 5 * C, mask=mask, other=0.0).to(tl.float32)
    xj20 = tl.load(H_ptr + jb + 6 * C, mask=mask, other=0.0).to(tl.float32)
    xj21 = tl.load(H_ptr + jb + 7 * C, mask=mask, other=0.0).to(tl.float32)
    xj22 = tl.load(H_ptr + jb + 8 * C, mask=mask, other=0.0).to(tl.float32)
    pjx = tl.load(H_ptr + jb + 9 * C, mask=mask, other=0.0).to(tl.float32)
    pjy = tl.load(H_ptr + jb + 10 * C, mask=mask, other=0.0).to(tl.float32)
    pjz = tl.load(H_ptr + jb + 11 * C, mask=mask, other=0.0).to(tl.float32)

    third = 0.3333333333333333
    tri = (xi00 + xi11 + xi22) * third
    trj = (xj00 + xj11 + xj22) * third

    viu_x = xi00 * ux + xi01 * uy + xi02 * uz
    viu_y = xi10 * ux + xi11 * uy + xi12 * uz
    viu_z = xi20 * ux + xi21 * uy + xi22 * uz
    wiu_x = xi00 * ux + xi10 * uy + xi20 * uz
    wiu_y = xi01 * ux + xi11 * uy + xi21 * uz
    wiu_z = xi02 * ux + xi12 * uy + xi22 * uz

    vju_x = xj00 * ux + xj01 * uy + xj02 * uz
    vju_y = xj10 * ux + xj11 * uy + xj12 * uz
    vju_z = xj20 * ux + xj21 * uy + xj22 * uz
    wju_x = xj00 * ux + xj10 * uy + xj20 * uz
    wju_y = xj01 * ux + xj11 * uy + xj21 * uz
    wju_z = xj02 * ux + xj12 * uy + xj22 * uz

    uxi = viu_x * ux + viu_y * uy + viu_z * uz
    uxj = vju_x * ux + vju_y * uy + vju_z * uz
    upi = pix * ux + piy * uy + piz * uz
    upj = pjx * ux + pjy * uy + pjz * uz

    tr_ij = (
        xi00 * xj00 + xi01 * xj10 + xi02 * xj20
        + xi10 * xj01 + xi11 * xj11 + xi12 * xj21
        + xi20 * xj02 + xi21 * xj12 + xi22 * xj22
    )
    tr_ijt = (
        xi00 * xj00 + xi01 * xj01 + xi02 * xj02
        + xi10 * xj10 + xi11 * xj11 + xi12 * xj12
        + xi20 * xj20 + xi21 * xj21 + xi22 * xj22
    )

    vv_dot = viu_x * vju_x + viu_y * vju_y + viu_z * vju_z
    ww_dot = wiu_x * wju_x + wiu_y * wju_y + wiu_z * wju_z
    pp_dot = pix * pjx + piy * pjy + piz * pjz
    pi_vj = pix * vju_x + piy * vju_y + piz * vju_z
    pj_vi = pjx * viu_x + pjy * viu_y + pjz * viu_z

    ev0 = tri + trj
    ev1 = uxi + uxj
    ev2 = upi - upj
    ev3 = tr_ijt
    ev4 = tr_ij
    ev5 = vv_dot
    ev6 = ww_dot
    ev7 = pp_dot
    ev8 = pi_vj - pj_vi

    ev_sq = (
        ev0 * ev0 + ev1 * ev1 + ev2 * ev2 + ev3 * ev3 + ev4 * ev4
        + ev5 * ev5 + ev6 * ev6 + ev7 * ev7 + ev8 * ev8
    )
    rrms_ev = tl.rsqrt(tl.sum(tl.where(mask, ev_sq, 0.0), axis=0) * INV_9C + EVEN_EPS)

    tl.store(EVEN_ptr + ev_base + 0 * C, ev0 * rrms_ev, mask=mask)
    tl.store(EVEN_ptr + ev_base + 1 * C, ev1 * rrms_ev, mask=mask)
    tl.store(EVEN_ptr + ev_base + 2 * C, ev2 * rrms_ev, mask=mask)
    tl.store(EVEN_ptr + ev_base + 3 * C, ev3 * rrms_ev, mask=mask)
    tl.store(EVEN_ptr + ev_base + 4 * C, ev4 * rrms_ev, mask=mask)
    tl.store(EVEN_ptr + ev_base + 5 * C, ev5 * rrms_ev, mask=mask)
    tl.store(EVEN_ptr + ev_base + 6 * C, ev6 * rrms_ev, mask=mask)
    tl.store(EVEN_ptr + ev_base + 7 * C, ev7 * rrms_ev, mask=mask)
    tl.store(EVEN_ptr + ev_base + 8 * C, ev8 * rrms_ev, mask=mask)

    od0 = tri - trj
    od1 = uxi - uxj
    od2 = upi + upj
    od3 = (viu_x * wju_x + viu_y * wju_y + viu_z * wju_z) - (vju_x * wiu_x + vju_y * wiu_y + vju_z * wiu_z)
    od4 = pi_vj + pj_vi

    od_sq = od0 * od0 + od1 * od1 + od2 * od2 + od3 * od3 + od4 * od4
    rrms_od = tl.rsqrt(tl.sum(tl.where(mask, od_sq, 0.0), axis=0) * INV_5C + ODD_EPS)

    tl.store(ODD_ptr + od_base + 0 * C, od0 * rrms_od, mask=mask)
    tl.store(ODD_ptr + od_base + 1 * C, od1 * rrms_od, mask=mask)
    tl.store(ODD_ptr + od_base + 2 * C, od2 * rrms_od, mask=mask)
    tl.store(ODD_ptr + od_base + 3 * C, od3 * rrms_od, mask=mask)
    tl.store(ODD_ptr + od_base + 4 * C, od4 * rrms_od, mask=mask)


# ==============================================================================
# PYTORCH CUSTOM OPS (ZERO GRAPH BREAKS UNDER torch.compile(fullgraph=True))
# ==============================================================================


@torch.library.custom_op("hip_orb::csr_mp_infer", mutates_args=())
def csr_mp_infer_op(
    U: torch.Tensor,
    V: torch.Tensor,
    G: torch.Tensor,
    edge_u: torch.Tensor,
    src_raw: torch.Tensor,
    dst_raw: torch.Tensor,
    dst_ptr: torch.Tensor,
    dst_eid: torch.Tensor,
    dst_src: torch.Tensor,
) -> torch.Tensor:
    U_c = U.contiguous()
    V_c = V.contiguous()
    G_c = G.contiguous()
    eu_c = edge_u.contiguous()
    n, _, c = U_c.shape
    e = G_c.shape[0]
    if not (HAS_TRITON and U_c.is_cuda):
        if e == 0 or n == 0:
            return torch.zeros_like(U_c)
        src = src_raw.long()
        dst = dst_raw.long()
        Uf = U_c.float()
        Vf = V_c.float()
        Gf = G_c.float()
        X = Uf.index_select(0, src)[:, :9, :].permute(0, 2, 1).reshape(e, c, 3, 3)
        p = Uf.index_select(0, src)[:, 9:12, :].permute(0, 2, 1)
        Y = Vf.index_select(0, dst)[:, :9, :].permute(0, 2, 1).reshape(e, c, 3, 3)
        u = eu_c.float()
        eye = torch.eye(3, device=U_c.device, dtype=torch.float32)
        e2 = u[:, :, None] * u[:, None, :] - (1.0 / 3.0) * eye[None]
        M = torch.matmul(X, Y)
        pu = p[:, :, :, None] * u[:, None, None, :]
        dX = (
            Gf[:, 0, :, None, None] * M
            + Gf[:, 1, :, None, None] * X
            + Gf[:, 2, :, None, None] * pu
            + Gf[:, 3, :, None, None] * e2[:, None]
            + Gf[:, 4, :, None, None] * eye[None, None]
        )
        xu = torch.matmul(X, u[:, None, :, None]).squeeze(-1)
        dp = Gf[:, 5, :, None] * xu + Gf[:, 6, :, None] * p + Gf[:, 7, :, None] * u[:, None, :]
        msg = torch.cat((dX.reshape(e, c, 9), dp), dim=-1).permute(0, 2, 1).to(U_c.dtype)
        out = torch.zeros_like(U_c)
        out.index_add_(0, dst, msg)
        return out
    out = torch.zeros_like(U_c)
    if e > 0 and n > 0:
        arch = get_gpu_arch(U_c.device)
        block_c = 128 if c >= 128 else 64
        warps = 4 if block_c == 128 else 2
        stages = 2 if arch == "sm89" else 3
        nc_blocks = triton.cdiv(c, block_c)
        _csr_mp_fwd_kernel[(n * nc_blocks,)](
            U_c,
            V_c,
            G_c,
            eu_c,
            dst_ptr,
            dst_eid,
            dst_src,
            out,
            C=c,
            BLOCK_C=block_c,
            C_FAST=True,
            NC_BLOCKS=nc_blocks,
            num_warps=warps,
            num_stages=stages,
        )
    return out


@csr_mp_infer_op.register_fake
def _(U, V, G, edge_u, src_raw, dst_raw, dst_ptr, dst_eid, dst_src):
    return torch.empty_like(U)


@torch.library.custom_op("hip_orb::undir_pair_inv_v2_infer", mutates_args=())
def undir_pair_inv_v2_infer_op(
    H: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    pair_u: torch.Tensor,
    n_active: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    H_c = H.contiguous()
    c = H_c.shape[2]
    p = int(pair_i.shape[0])
    if p == 0:
        return H_c.new_empty((0, 9 * c)), H_c.new_empty((0, 5 * c))
    if not (HAS_TRITON and H_c.is_cuda):
        ev, od = _cartesian_undir_pair_invariants_v2_eager(H_c, pair_i.long(), pair_j.long(), pair_u)
        if n_active.numel() > 0:
            mask = (torch.arange(p, device=H_c.device) < n_active[0]).unsqueeze(-1)
            ev = torch.where(mask, ev, torch.zeros_like(ev))
            od = torch.where(mask, od, torch.zeros_like(od))
        return ev, od
    i32 = pair_i if pair_i.dtype == torch.int32 and pair_i.is_contiguous() else pair_i.to(torch.int32).contiguous()
    j32 = pair_j if pair_j.dtype == torch.int32 and pair_j.is_contiguous() else pair_j.to(torch.int32).contiguous()
    eu_c = pair_u.contiguous()
    inv_even = H_c.new_empty((p, 9, c))
    inv_odd = H_c.new_empty((p, 5, c))
    has_act = n_active.numel() > 0
    arch = get_gpu_arch(H_c.device)
    block_c = 256 if c >= 256 else (128 if c >= 128 else 64)
    warps = 8 if block_c == 256 else (4 if block_c == 128 else 2)
    stages = 2 if arch == "sm89" else 3
    nc_blocks = triton.cdiv(c, block_c)
    if has_act:
        _undir_pair_inv_v2_masked_kernel[(p * nc_blocks,)](
            H_c, i32, j32, eu_c, inv_even, inv_odd, n_active,
            C=c, BLOCK_C=block_c, C_FAST=True, NC_BLOCKS=nc_blocks, num_warps=warps, num_stages=stages,
        )
    else:
        _undir_pair_inv_v2_fwd_kernel[(p * nc_blocks,)](
            H_c, i32, j32, eu_c, inv_even, inv_odd,
            C=c, BLOCK_C=block_c, C_FAST=True, NC_BLOCKS=nc_blocks, num_warps=warps, num_stages=stages,
        )
    return inv_even.reshape(p, 9 * c), inv_odd.reshape(p, 5 * c)


@undir_pair_inv_v2_infer_op.register_fake
def _(H, pair_i, pair_j, pair_u, n_active):
    c = H.shape[2]
    p = pair_i.shape[0]
    return H.new_empty((p, 9 * c)), H.new_empty((p, 5 * c))


@torch.library.custom_op("hip_orb::undir_pair_inv_v2_norm_infer", mutates_args=())
def undir_pair_inv_v2_norm_infer_op(
    H: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    pair_u: torch.Tensor,
    n_active: torch.Tensor,
    even_eps: float,
    odd_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused undirected V2 pair-invariant extraction + unit-RMS row normalization across sm80/sm89/sm90."""
    H_c = H.contiguous()
    c = int(H_c.shape[2])
    p = int(pair_i.shape[0])
    if p == 0:
        return H_c.new_empty((0, 9 * c), dtype=torch.float32), H_c.new_empty((0, 5 * c), dtype=torch.float32)
    if not (HAS_TRITON and H_c.is_cuda):
        ev, od = _cartesian_undir_pair_invariants_v2_eager(H_c.float(), pair_i.long(), pair_j.long(), pair_u.float())
        ev = ev * torch.rsqrt(ev.square().mean(dim=-1, keepdim=True) + float(even_eps))
        od = od * torch.rsqrt(od.square().mean(dim=-1, keepdim=True) + float(odd_eps))
        if n_active.numel() > 0:
            mask = (torch.arange(p, device=H_c.device) < n_active[0]).unsqueeze(-1)
            ev = torch.where(mask, ev, torch.zeros_like(ev))
            od = torch.where(mask, od, torch.zeros_like(od))
        return ev, od

    if c > 256:
        ev, od = undir_pair_inv_v2_infer_op(H_c, pair_i, pair_j, pair_u, n_active)
        ev_f = ev.float()
        od_f = od.float()
        r_ev = row_rrms_op(ev_f, float(even_eps))
        r_od = row_rrms_op(od_f, float(odd_eps))
        return ev_f * r_ev.unsqueeze(-1), od_f * r_od.unsqueeze(-1)

    i32 = pair_i if pair_i.dtype == torch.int32 and pair_i.is_contiguous() else pair_i.to(torch.int32).contiguous()
    j32 = pair_j if pair_j.dtype == torch.int32 and pair_j.is_contiguous() else pair_j.to(torch.int32).contiguous()
    eu_c = pair_u.contiguous()
    inv_even = torch.empty((p, 9 * c), device=H_c.device, dtype=torch.float32)
    inv_odd = torch.empty((p, 5 * c), device=H_c.device, dtype=torch.float32)
    has_act = n_active.numel() > 0
    arch = get_gpu_arch(H_c.device)
    block_c = max(32, triton.next_power_of_2(c))
    warps = 8 if block_c == 256 else (4 if block_c == 128 else 2)
    stages = 2 if arch == "sm89" else 3
    _undir_pair_inv_v2_norm_kernel[(p,)](
        H_c,
        i32,
        j32,
        eu_c,
        inv_even,
        inv_odd,
        n_active if has_act else i32,
        1.0 / float(9 * c),
        1.0 / float(5 * c),
        float(even_eps),
        float(odd_eps),
        C=c,
        BLOCK_C=block_c,
        HAS_N_ACTIVE=has_act,
        num_warps=warps,
        num_stages=stages,
    )
    return inv_even, inv_odd


@undir_pair_inv_v2_norm_infer_op.register_fake
def _(H, pair_i, pair_j, pair_u, n_active, even_eps, odd_eps):
    c = H.shape[2]
    p = pair_i.shape[0]
    return (
        H.new_empty((p, 9 * c), dtype=torch.float32),
        H.new_empty((p, 5 * c), dtype=torch.float32),
    )


@torch.library.custom_op("hip_orb::undir_pair_block_v2_infer", mutates_args=())
def undir_pair_block_v2_infer_op(
    H: torch.Tensor,
    w_sym: torch.Tensor,
    w_asym: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    pair_u: torch.Tensor,
) -> torch.Tensor:
    p = int(pair_i.shape[0])
    if p == 0:
        return H.new_empty((0, 3, 3), dtype=torch.float32)
    if not (HAS_TRITON and H.is_cuda):
        wa, wb = w_asym.chunk(2, dim=0)
        return _cartesian_undir_pair_block_v2_eager(
            H, torch.cat((w_sym, wa, wb), dim=-1), pair_i.long(), pair_j.long(), pair_u
        )
    H_c = H.contiguous()
    c = H_c.shape[2]
    ws = w_sym if w_sym.stride(-1) == 1 else w_sym.contiguous()
    wa = w_asym if (w_asym.stride(-1) == 1 and w_asym.stride(0) == 7 * c) else w_asym.contiguous()
    i32 = pair_i if pair_i.dtype == torch.int32 and pair_i.is_contiguous() else pair_i.to(torch.int32).contiguous()
    j32 = pair_j if pair_j.dtype == torch.int32 and pair_j.is_contiguous() else pair_j.to(torch.int32).contiguous()
    eu_c = pair_u.contiguous()
    B_out = torch.empty((p, 9), device=H_c.device, dtype=torch.float32)
    arch = get_gpu_arch(H_c.device)
    block_c = 256 if c >= 256 else (128 if c >= 128 else 64)
    warps = 8 if block_c == 256 else (4 if block_c == 128 else 2)
    stages = 2 if arch == "sm89" else 3
    _undir_pair_block_v2_split_fwd_kernel[(p,)](
        H_c, ws, ws.stride(0), wa, p, i32, j32, eu_c, B_out,
        C=c, BLOCK_C=block_c, num_warps=warps, num_stages=stages,
    )
    return B_out.reshape(p, 3, 3)


@undir_pair_block_v2_infer_op.register_fake
def _(H, w_sym, w_asym, pair_i, pair_j, pair_u):
    return H.new_empty((pair_i.shape[0], 3, 3), dtype=torch.float32)


@torch.library.custom_op("hip_orb::undir_pair_cf_v2_infer", mutates_args=())
def undir_pair_cf_v2_infer_op(
    H: torch.Tensor,
    W_cf: torch.Tensor,
    cf_i: torch.Tensor,
    cf_j: torch.Tensor,
    cf_u: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    p = int(cf_i.shape[0])
    if p == 0:
        z = H.new_empty((0, 3), dtype=torch.float32)
        return z, z
    if not (HAS_TRITON and H.is_cuda):
        return _cartesian_undir_pair_cf_v2_eager(H, W_cf, cf_i.long(), cf_j.long(), cf_u)
    H_c = H.contiguous()
    c = H_c.shape[2]
    W_c = W_cf.reshape(p, 8, c).contiguous()
    i32 = cf_i if cf_i.dtype == torch.int32 and cf_i.is_contiguous() else cf_i.to(torch.int32).contiguous()
    j32 = cf_j if cf_j.dtype == torch.int32 and cf_j.is_contiguous() else cf_j.to(torch.int32).contiguous()
    eu_c = cf_u.contiguous()
    qij = torch.empty((p, 3), device=H_c.device, dtype=torch.float32)
    qji = torch.empty((p, 3), device=H_c.device, dtype=torch.float32)
    arch = get_gpu_arch(H_c.device)
    block_c = 256 if c >= 256 else (128 if c >= 128 else 64)
    warps = 8 if block_c == 256 else (4 if block_c == 128 else 2)
    stages = 2 if arch == "sm89" else 3
    _undir_pair_cf_v2_fwd_kernel[(p,)](
        H_c, W_c, i32, j32, eu_c, qij, qji, C=c, BLOCK_C=block_c, num_warps=warps, num_stages=stages
    )
    return qij, qji


@undir_pair_cf_v2_infer_op.register_fake
def _(H, W_cf, cf_i, cf_j, cf_u):
    p = cf_i.shape[0]
    return H.new_empty((p, 3), dtype=torch.float32), H.new_empty((p, 3), dtype=torch.float32)


@torch.library.custom_op("hip_orb::factored_bb_l0_silu", mutates_args=())
def factored_bb_l0_silu_op(
    pre_e: torch.Tensor,
    proj_s: torch.Tensor,
    proj_r: torch.Tensor,
    senders: torch.Tensor,
    receivers: torch.Tensor,
    n_active: torch.Tensor,
) -> torch.Tensor:
    e_rows, h_dim = pre_e.shape
    if e_rows == 0:
        return torch.empty_like(pre_e)
    if not (HAS_TRITON and pre_e.is_cuda):
        z = pre_e.float() + proj_s.index_select(0, senders.long()).float() + proj_r.index_select(0, receivers.long()).float()
        out = F.silu(z).to(pre_e.dtype)
        if n_active.numel() > 0:
            mask = (torch.arange(e_rows, device=pre_e.device) < n_active[0]).unsqueeze(-1)
            out = torch.where(mask, out, torch.zeros_like(out))
        return out
    pe_c = pre_e.contiguous()
    ps_c = proj_s.contiguous()
    pr_c = proj_r.contiguous()
    s_c = senders.contiguous()
    r_c = receivers.contiguous()
    out = torch.empty_like(pe_c)
    block_h = 256 if h_dim >= 256 else 128
    has_act = n_active.numel() > 0
    _factored_bb_l0_silu_kernel[(e_rows, triton.cdiv(h_dim, block_h))](
        pe_c, ps_c, pr_c, s_c, r_c, out,
        n_active if has_act else pe_c,
        e_rows, H_DIM=h_dim, HAS_N_ACTIVE=has_act, BLOCK_H=block_h,
        num_warps=4 if block_h == 128 else 8,
    )
    return out


@factored_bb_l0_silu_op.register_fake
def _(pre_e, proj_s, proj_r, senders, receivers, n_active):
    return torch.empty_like(pre_e)


@torch.library.custom_op("hip_orb::factored_head_gate_l0_silu", mutates_args=())
def factored_head_gate_l0_silu_op(
    ec_proj: torch.Tensor,
    s_ec: torch.Tensor,
    p_src: torch.Tensor,
    p_dst: torch.Tensor,
    s_tr: torch.Tensor,
    bias: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    n_active: torch.Tensor,
    inv_dim: float,
    eps: float,
) -> torch.Tensor:
    e_rows, h_dim = ec_proj.shape
    if e_rows == 0:
        return torch.empty_like(ec_proj)
    if not (HAS_TRITON and ec_proj.is_cuda):
        sl = src.long()
        dl = dst.long()
        rrms = torch.rsqrt((s_ec.float() + s_tr.index_select(0, sl).float() + s_tr.index_select(0, dl).float()) * inv_dim + eps)
        z = (
            ec_proj.float()
            + p_src.index_select(0, sl).float()
            + p_dst.index_select(0, dl).float()
        ) * rrms.unsqueeze(-1) + bias.float()
        out = F.silu(z).to(ec_proj.dtype)
        if n_active.numel() > 0:
            mask = (torch.arange(e_rows, device=ec_proj.device) < n_active[0]).unsqueeze(-1)
            out = torch.where(mask, out, torch.zeros_like(out))
        return out
    ec_c = ec_proj.contiguous()
    sec_c = s_ec.contiguous()
    ps_c = p_src.contiguous()
    pd_c = p_dst.contiguous()
    str_c = s_tr.contiguous()
    b_c = bias.contiguous()
    s_c = src.contiguous()
    d_c = dst.contiguous()
    out = torch.empty_like(ec_c)
    block_h = 256 if h_dim >= 256 else 128
    has_act = n_active.numel() > 0
    _factored_head_gate_l0_silu_kernel[(e_rows, triton.cdiv(h_dim, block_h))](
        ec_c, sec_c, ps_c, pd_c, str_c, b_c, s_c, d_c, out,
        n_active if has_act else ec_c,
        float(inv_dim), float(eps), e_rows,
        H_DIM=h_dim, HAS_N_ACTIVE=has_act, BLOCK_H=block_h,
        num_warps=4 if block_h == 128 else 8,
    )
    return out


@factored_head_gate_l0_silu_op.register_fake
def _(ec_proj, s_ec, p_src, p_dst, s_tr, bias, src, dst, n_active, inv_dim, eps):
    return torch.empty_like(ec_proj)


@torch.library.custom_op("hip_orb::assemble_equal_dense", mutates_args=())
def _assemble_equal_dense_op(
    blocks: torch.Tensor,
    diagonal: torch.Tensor,
    local_i: torch.Tensor,
    local_j: torch.Tensor,
    pair_mol: torch.Tensor,
    b_mols: int,
    n_atoms: int,
) -> torch.Tensor:
    dim3 = 3 * n_atoms
    out = blocks.new_zeros((b_mols, dim3, dim3))
    n_pairs = int(blocks.shape[0])
    if not (HAS_TRITON and blocks.is_cuda):
        p_per_mol = n_atoms * (n_atoms - 1) // 2
        if n_pairs > 0 and p_per_mol > 0:
            for p_idx in range(b_mols):
                st = p_idx * p_per_mol
                ed = st + p_per_mol
                li = local_i[st:ed].long()
                lj = local_j[st:ed].long()
                bm = blocks[st:ed]
                hm = out[p_idx].view(n_atoms, 3, n_atoms, 3)
                hm[li, :, lj, :] = bm
                hm[lj, :, li, :] = bm.transpose(-1, -2)
        idx = torch.arange(n_atoms, device=blocks.device)
        for p_idx in range(b_mols):
            st = p_idx * n_atoms
            ed = st + n_atoms
            hm = out[p_idx].view(n_atoms, 3, n_atoms, 3)
            hm[idx, :, idx, :] = diagonal[st:ed]
        return out

    blk_c = blocks.contiguous()
    diag_c = diagonal.contiguous()
    stride_mol = dim3 * dim3
    if n_pairs > 0:
        block_p = 128
        _assemble_equal_dense_pairs_kernel[(triton.cdiv(n_pairs, block_p),)](
            blk_c, local_i, local_j, pair_mol, out,
            n_pairs, DIM3=dim3, STRIDE_MOL=stride_mol, BLOCK_P=block_p, num_warps=4,
        )
    total_atoms = b_mols * n_atoms
    if total_atoms > 0:
        block_a = 128
        _assemble_equal_dense_diag_kernel[(triton.cdiv(total_atoms, block_a),)](
            diag_c, out, b_mols, n_atoms, DIM3=dim3, STRIDE_MOL=stride_mol, BLOCK_A=block_a, num_warps=4,
        )
    return out


@_assemble_equal_dense_op.register_fake
def _(blocks, diagonal, local_i, local_j, pair_mol, b_mols, n_atoms):
    dim3 = 3 * n_atoms
    return blocks.new_empty((b_mols, dim3, dim3))


def fused_assemble_equal_dense(
    blocks: torch.Tensor,
    diagonal: torch.Tensor,
    local_i: torch.Tensor,
    local_j: torch.Tensor,
    pair_mol: torch.Tensor,
    b_mols: int,
    n_atoms: int,
) -> torch.Tensor:
    """Assemble (B, 3N, 3N) dense Hessians using 64-bit Triton indexing (zero giant scatter tables)."""
    return _assemble_equal_dense_op(blocks, diagonal, local_i, local_j, pair_mol, int(b_mols), int(n_atoms))



# ==============================================================================
# ZERO-SYNC GPU COMPACTION & DESTINATION-ONLY CSR SCHEDULES
# ==============================================================================


@torch.library.custom_op("hip_orb::compact_mask_scatter", mutates_args=())
def _compact_mask_scatter_op(
    mask: torch.Tensor,
    prefix: torch.Tensor,
    cap: int,
) -> torch.Tensor:
    device = mask.device
    m = int(mask.numel())
    out_idx = torch.zeros(cap, device=device, dtype=torch.long)
    if m == 0 or cap == 0:
        return out_idx
    if HAS_TRITON and mask.is_cuda:
        block = 256
        _compact_mask_static_kernel[(triton.cdiv(m, block),)](
            mask, prefix, out_idx, m, cap, BLOCK=block, num_warps=4
        )
    else:
        pos = (prefix.long() - 1).clamp(min=0, max=max(cap - 1, 0))
        src_ids = torch.arange(m, device=device, dtype=torch.long)
        keep = mask & (prefix <= cap)
        out_idx[pos[keep]] = src_ids[keep]
    return out_idx


@_compact_mask_scatter_op.register_fake
def _(mask, prefix, cap):
    return torch.empty(cap, device=mask.device, dtype=torch.long)


def compact_mask_static_functional(
    mask: torch.Tensor,
    cap: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Purely functional static compaction (zero input tensor mutations for TorchInductor)."""
    device = mask.device
    m = int(mask.numel())
    if m == 0 or cap == 0:
        n_act = torch.zeros(1, device=device, dtype=torch.int32)
        ov_inc = mask.to(torch.int32).sum().unsqueeze(0) if m > 0 else n_act
        return (
            torch.zeros(cap, device=device, dtype=torch.long),
            torch.zeros(cap, device=device, dtype=torch.bool),
            n_act,
            ov_inc,
        )

    mask_i32 = mask.to(torch.int32)
    prefix = torch.cumsum(mask_i32, dim=0, dtype=torch.int32)
    n_act = prefix[-1:]
    ov_inc = (n_act > cap).to(torch.int32)
    out_idx = _compact_mask_scatter_op(mask, prefix, int(cap))
    slots = torch.arange(cap, device=device, dtype=torch.int32)
    valid = slots < n_act
    return out_idx, valid, n_act, ov_inc


def compact_mask_static(
    mask: torch.Tensor,
    cap: int,
    overflow_accum: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compact boolean `mask` of fixed length M into static `(cap,)` int64 indices with zero CPU sync."""
    out_idx, valid, n_act, ov_inc = compact_mask_static_functional(mask, cap)
    if overflow_accum is not None:
        overflow_accum.add_(ov_inc)
    return out_idx, valid, n_act


def build_dst_csr_inference(
    src: torch.Tensor,
    dst: torch.Tensor,
    num_nodes: int,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build destination-grouped CSR `(dst_ptr, dst_edge_id, dst_src)` with ZERO CPU sync & NO src sort."""
    device = src.device
    e = int(src.numel())
    if e == 0:
        z_ptr = torch.zeros(num_nodes + 1, device=device, dtype=torch.int32)
        z_empty = torch.empty(0, device=device, dtype=torch.int32)
        return z_ptr, z_empty, z_empty

    src32 = src.to(torch.int32)
    dst32 = dst.to(torch.int32)
    z0 = torch.zeros(1, device=device, dtype=torch.int32)
    if valid_mask is not None:
        sentinel = torch.full_like(dst32, num_nodes)
        dst_key = torch.where(valid_mask, dst32, sentinel)
        dst_order = torch.argsort(dst_key, stable=True)
        counts = torch.zeros(num_nodes + 1, device=device, dtype=torch.int32)
        counts.scatter_add_(0, dst_key.long(), torch.ones_like(dst32))
        dst_ptr = torch.cat((z0, torch.cumsum(counts[:-1], dim=0, dtype=torch.int32)), dim=0)
    else:
        dst_order = torch.argsort(dst32, stable=True)
        counts = torch.zeros(num_nodes, device=device, dtype=torch.int32)
        counts.scatter_add_(0, dst32.long(), torch.ones_like(dst32))
        dst_ptr = torch.cat((z0, torch.cumsum(counts, dim=0, dtype=torch.int32)), dim=0)

    dst_eid = dst_order.to(torch.int32).contiguous()
    dst_src = src32.index_select(0, dst_order).contiguous()
    return dst_ptr, dst_eid, dst_src


@lru_cache(maxsize=64)
def equal_size_layout_cache(b_mols: int, n_atoms: int, device_str: str) -> dict[str, Any]:
    """Lightweight O(B * N^2) pair & local-coordinate cache WITHOUT multi-GiB dense_forward/reverse tables."""
    device = torch.device(device_str)
    li_single, lj_single = torch.triu_indices(n_atoms, n_atoms, offset=1, device=device)
    p_single = int(li_single.numel())
    mol_ids = torch.arange(b_mols, device=device, dtype=torch.long)
    atom_offsets = mol_ids * n_atoms

    if p_single > 0:
        i_all = (li_single[None, :] + atom_offsets[:, None]).reshape(-1)
        j_all = (lj_single[None, :] + atom_offsets[:, None]).reshape(-1)
        local_i = li_single.repeat(b_mols).to(torch.int32).contiguous()
        local_j = lj_single.repeat(b_mols).to(torch.int32).contiguous()
        pair_mol = mol_ids.repeat_interleave(p_single).to(torch.int32).contiguous()
    else:
        i_all = torch.empty(0, device=device, dtype=torch.long)
        j_all = torch.empty(0, device=device, dtype=torch.long)
        local_i = torch.empty(0, device=device, dtype=torch.int32)
        local_j = torch.empty(0, device=device, dtype=torch.int32)
        pair_mol = torch.empty(0, device=device, dtype=torch.int32)

    node_owner = mol_ids.repeat_interleave(n_atoms)
    local_atom = torch.arange(n_atoms, device=device, dtype=torch.long).repeat(b_mols)
    sizes_gpu = torch.full((b_mols,), n_atoms, device=device, dtype=torch.long)
    return {
        "b_mols": b_mols,
        "n_atoms": n_atoms,
        "p_single": p_single,
        "sizes": [n_atoms] * b_mols,
        "sizes_gpu": sizes_gpu,
        "i": i_all,
        "j": j_all,
        "local_i": local_i,
        "local_j": local_j,
        "pair_mol": pair_mol,
        "node_owner": node_owner,
        "local_atom": local_atom,
    }


