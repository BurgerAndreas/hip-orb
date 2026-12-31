"""End-to-end fast inference engine for CartesianTensorHIPOrb (Pure-Cartesian V2).

Combines four orthogonal optimizations without changing model parameters, state_dict keys,
or strict-FP32 reference semantics:
  1. FP16/BF16-Fused & Layer-0-Factored OrbMol-v2 Backbone (`FusedOrbBackbone`):
     - Pre-packs frozen GNS weights, precomputes all 5 layers' system charge/spin conditioning
       on B system rows (instead of 5 * B * N atom rows), eliminates @torch.jit.script spherical
       harmonics and sync-inducing repeat_interleave calls, factors _edge_mlp Layer-0 into
       W_e @ edges + (W_s @ nodes)[s] + (W_r @ nodes)[r] + b0 (avoiding (E, 768) gathers/cats
       and cutting Layer-0 FLOPs by 3x), accumulates neighbor sums in FP32, and keeps the
       lightweight charge/energy readouts in FP32 for exact molecular charge conservation.
  2. Fused & Chunked Pure-Cartesian V2 Head (`FusedCartesianHeadInference`):
     - Computes intramolecular pairwise displacements/distances ONCE per batch and derives the
       canonical <6 A backbone graph (with O(1) inverse-permutation edge lookup instead of
       sort + 2x searchsorted), centered electrostatics, <7 A message graph, <12 A readout graph,
       <6 A charge-flux, fixed-charge Coulomb, and <6 A pre-filtered FP64 ZBL.
     - Pre-merges (src_lin, dst_lin) -> 2*C and (lin_u, lin_w, lin_skip) -> 3*C equivariant
       linear projections and factors CartesianMessageBlock's RMSNorm(797) + Linear(797, 768)
       edge gate across all 3 layers (eliminating 3x (E_msg, 797) concatenations & norms).
     - Streams large-batch readout pairs (P > readout_pair_chunk) and sub-batches charge-flux
       polarization bmm calls so B=128 completes through 350 atoms without OOM.
  3. Custom Op Registration (`@torch.library.custom_op`) & Full-Graph `torch.compile`:
     - Wraps all forward Triton kernels as pure-Tensor PyTorch custom ops with FakeTensor meta
       kernels (no Python dataclass arguments), enabling zero-graph-break `torch.compile`.
  4. End-to-End `torch.cuda.CUDAGraph` Capture (`CUDAGraphHIPOrbEngine`):
     - For latency-bound small/medium batches (e.g. B=1..8), captures the ENTIRE pipeline from
       raw GPU (positions, atomic_numbers, total_charge, spin_multiplicity) to dense (B, 3N, 3N)
       Hessians as a single CUDA Graph replay (~30 us CPU launch, zero D2H stream syncs), using
       GPU-only prefix-sum stream compaction into tight static edge buffers with an async 4-byte
       pinned overflow check that transparently grows capacity and recaptures if ever exceeded.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hip_orb.block_layout import assemble, layout
from hip_orb.cartesian_kernels import (
    _cartesian_undir_pair_block_v2_eager,
    _cartesian_undir_pair_cf_v2_eager,
    _cartesian_undir_pair_invariants_v2_eager,
    _csr_cartesian_mp_eager,
    _csr_mp_fwd_kernel,
    _undir_pair_block_v2_split_fwd_kernel,
    _undir_pair_cf_v2_fwd_kernel,
    _undir_pair_inv_v2_fwd_kernel,
    BidirectionalCSR,
    is_sm89,
)
from hip_orb.coulomb import fixed_charge_blocks
from hip_orb.equivariant_head import poly_envelope
from hip_orb.zbl import zbl_pair_blocks

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    from types import SimpleNamespace

    HAS_TRITON = False
    triton = SimpleNamespace(jit=lambda fn: fn, cdiv=lambda x, y: (x + y - 1) // y)
    tl = SimpleNamespace(constexpr=int)


@lru_cache(maxsize=16)
def _cuda_capability(device_index: int) -> tuple[int, int]:
    if not torch.cuda.is_available():
        return (0, 0)
    return torch.cuda.get_device_capability(device_index)


def get_gpu_arch(device: torch.device | int | str | None = None) -> str:
    """Resolve target GPU architecture tier (`'sm80'` A100, `'sm89'` L40S/Ada, `'sm90'` H100/Hopper).

    Honors `HIP_ORB_FORCE_ARCH` (`sm80`/`a100`, `sm89`/`l40s`, `sm90`/`h100`) and legacy
    `HIP_ORB_FORCE_SM89=1|0` so all three hardware tile schedules can be deterministically
    verified on any CUDA GPU. Note that workstation Ampere (`sm_86`/`sm_87`) shares Ada's
    100 KB/SM (`<= 99 KB`/CTA) shared-memory ceiling and therefore routes to `'sm89'`.
    """
    forced = os.environ.get("HIP_ORB_FORCE_ARCH", "").strip().lower()
    if forced:
        if forced in ("sm89", "sm_89", "89", "l40s", "ada", "sm86", "sm_86"):
            return "sm89"
        if forced in ("sm90", "sm_90", "90", "sm90a", "h100", "hopper"):
            return "sm90"
        if forced in ("sm80", "sm_80", "80", "a100", "ampere"):
            return "sm80"
        raise ValueError(f"Unsupported HIP_ORB_FORCE_ARCH={forced!r}; expected sm80, sm89, or sm90")

    sm89_env = os.environ.get("HIP_ORB_FORCE_SM89", "").strip()
    if sm89_env == "1":
        return "sm89"

    if not torch.cuda.is_available():
        return "sm80"
    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    else:
        dev = torch.device(device)
        if dev.type != "cuda":
            return "sm80"
        idx = torch.cuda.current_device() if dev.index is None else dev.index

    major, minor = _cuda_capability(idx)
    if sm89_env == "0" and (major, minor) == (8, 9):
        return "sm80"
    if major >= 9:
        return "sm90"
    if major == 8 and minor in (6, 7, 9):
        return "sm89"
    return "sm80"


def supports_native_fp8(device: torch.device | int | str | None = None) -> bool:
    """Return True if `device` supports native hardware `FP8` (`e4m3fn` / `tl.float8e4nv`) Tensor Cores.

    Hardware `FP8` Tensor Cores exist on Ada Lovelace (`sm_89`: L40S, RTX 4090) and Hopper/Blackwell (`sm_90+`: H100, B200).
    When `HIP_ORB_FORCE_ARCH=sm80` is set, returns `False` so the A100 graceful fallback can be deterministically tested.
    """
    if not (HAS_TRITON and torch.cuda.is_available()):
        return False
    if not (hasattr(torch, "float8_e4m3fn") and hasattr(tl, "float8e4nv")):
        return False
    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    else:
        dev = torch.device(device)
        if dev.type != "cuda":
            return False
        idx = torch.cuda.current_device() if dev.index is None else dev.index
    major, minor = _cuda_capability(idx)
    has_hw_fp8 = major >= 9 or (major == 8 and minor == 9)
    if not has_hw_fp8:
        return False
    return get_gpu_arch(device) in ("sm89", "sm90")


def _resolve_dtype(spec: str | torch.dtype) -> torch.dtype:
    if isinstance(spec, torch.dtype):
        if hasattr(torch, "float8_e4m3fn") and spec == torch.float8_e4m3fn:
            return torch.float16
        return spec
    key = str(spec).lower().strip()
    if key in (
        "fp16",
        "float16",
        "half",
        "fp16_rescaled",
        "fp16_accurate",
        "fp16_ozaki2",
        "fp8",
        "float8",
        "fp8_e4m3fn",
        "fp8_accurate",
        "fp8_ozaki2",
        "fp8_ozaki3",
    ):
        return torch.float16
    if key in ("bf16", "bfloat16", "bf16_rescaled"):
        return torch.bfloat16
    if key in ("fp32", "float32", "float"):
        return torch.float32
    raise ValueError(f"Unsupported precision dtype: {spec!r}")


def _resolve_linear_modes(
    backbone_dtype: str | torch.dtype,
    head_dtype: str | torch.dtype,
    precision_mode: str = "auto",
    *,
    device: torch.device | int | str | None = None,
) -> tuple[str, str, str]:
    """Map `(backbone_dtype, head_dtype, precision_mode)` to `(bb_lin_mode, msg_lin_mode, ro_lin_mode)`.

    Supported linear modes:
      - `"fp32"`: Strict FP32 GEMMs (`F.linear`)
      - `"bf16_rescaled"`: 1-GEMM power-of-2 row-rescaled BF16 Tensor-Core GEMM -> FP32 epilogue
      - `"fp16_rescaled"`: 1-GEMM power-of-2 row-rescaled FP16 Tensor-Core GEMM -> FP32 epilogue
      - `"fp16_ozaki2"`: 2-split Ozaki (`FP16x2 -> FP32` epilogue, ~22-bit mantissa on FP16 Tensor Cores)
      - `"fp8_ozaki2"`: 2-split Ozaki (`FP8_e4m3x2 -> FP32` epilogue, ~11-bit mantissa on Ada/Hopper FP8 Tensor Cores)
      - `"fp8_ozaki3"`: 3-split Ozaki (`FP8_e4m3x3 -> FP32` epilogue, ~16-bit mantissa on Ada/Hopper FP8 Tensor Cores)
    """

    def _single_mode(spec: str | torch.dtype) -> str:
        if isinstance(spec, str):
            s = spec.lower().strip()
            if s == "fp16_ozaki2":
                return "fp16_ozaki2"
            if s == "fp16_accurate":
                return "fp16_accurate"
            if s in ("fp8_ozaki3", "fp8", "float8", "fp8_e4m3fn"):
                return "fp8_ozaki3" if supports_native_fp8(device) else "fp16_ozaki2"
            if s == "fp8_ozaki2":
                return "fp8_ozaki2" if supports_native_fp8(device) else "fp16_rescaled"
            if s == "fp8_accurate":
                return "fp8_accurate" if supports_native_fp8(device) else "fp16_accurate"
        dt = _resolve_dtype(spec)
        if dt == torch.float32:
            return "fp32"
        if dt == torch.bfloat16:
            return "bf16_rescaled"
        return "fp16_rescaled"

    pm = str(precision_mode).lower().strip()
    if pm not in (
        "auto",
        "default",
        "rescaled",
        "fp16_accurate",
        "fp16_ozaki2",
        "fp8_accurate",
        "fp8_ozaki2",
        "fp8_ozaki3",
    ):
        raise ValueError(
            f"Unsupported precision_mode={precision_mode!r}; expected 'auto', 'rescaled', "
            "'fp16_accurate', 'fp16_ozaki2', 'fp8_accurate', 'fp8_ozaki2', or 'fp8_ozaki3'"
        )

    has_fp8 = supports_native_fp8(device)
    if pm == "fp8_ozaki3" and not has_fp8:
        pm = "fp16_ozaki2"
    elif pm == "fp8_accurate" and not has_fp8:
        pm = "fp16_accurate"
    elif pm == "fp8_ozaki2" and not has_fp8:
        pm = "rescaled"

    bb_m = _single_mode(backbone_dtype)
    hd_m = _single_mode(head_dtype)
    if bb_m in ("fp16_accurate", "fp8_accurate"):
        bb_m = "fp8_ozaki3" if (bb_m == "fp8_accurate" and has_fp8) else "fp16_rescaled"

    if pm == "fp8_ozaki3":
        bb_lin = "fp32" if bb_m == "fp32" else "fp8_ozaki3"
        msg_lin = "fp32" if hd_m == "fp32" else "fp8_ozaki3"
        ro_lin = "fp32" if hd_m == "fp32" else "fp8_ozaki3"
        return bb_lin, msg_lin, ro_lin

    if pm == "fp8_ozaki2":
        bb_lin = "fp32" if bb_m == "fp32" else "fp8_ozaki2"
        msg_lin = "fp32" if hd_m == "fp32" else "fp8_ozaki2"
        ro_lin = "fp32" if hd_m == "fp32" else "fp8_ozaki2"
        return bb_lin, msg_lin, ro_lin

    if pm == "fp8_accurate" or hd_m == "fp8_accurate":
        bb_lin = "fp32" if bb_m == "fp32" else "fp8_ozaki3"
        msg_lin = "fp32" if hd_m == "fp32" else "fp8_ozaki2"
        ro_lin = "fp32" if hd_m == "fp32" else "fp8_ozaki3"
        return bb_lin, msg_lin, ro_lin

    if pm == "fp16_ozaki2":
        bb_lin = "fp32" if bb_m == "fp32" else "fp16_ozaki2"
        msg_lin = "fp32" if hd_m == "fp32" else "fp16_ozaki2"
        ro_lin = "fp32" if hd_m == "fp32" else "fp16_ozaki2"
        return bb_lin, msg_lin, ro_lin

    if pm == "fp16_accurate" or hd_m == "fp16_accurate":
        # Upgrade <6 A Backbone (partial charges -> unscreened Coulomb) + <12 A PairReadout V2 to Ozaki-2,
        # while keeping the 3 heavy <7 A equivariant CartesianMessageBlocks (60 of 114 GEMMs) in 1-GEMM rescaled FP16!
        bb_lin = "fp32" if bb_m == "fp32" else ("fp16_ozaki2" if pm == "fp16_accurate" else bb_m)
        msg_lin = "fp32" if hd_m == "fp32" else ("bf16_rescaled" if hd_m == "bf16_rescaled" else "fp16_rescaled")
        ro_lin = "fp32" if hd_m == "fp32" else "fp16_ozaki2"
        return bb_lin, msg_lin, ro_lin

    # "auto" / "default" / "rescaled"
    msg_lin = hd_m
    ro_lin = hd_m
    return bb_m, msg_lin, ro_lin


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
# MULTI-ARCH (L40S sm_89 / A100 sm_80 / H100 sm_90) FUSED TENSOR-CORE GEMM KERNELS
# ==============================================================================


@triton.jit
def _row_rrms_kernel(
    X_ptr,
    RRMS_ptr,
    M_ROWS,
    K_COLS,
    INV_K,
    EPS,
    BLOCK_K: tl.constexpr,
):
    """Single-read row rsqrt(mean(x^2) + eps) reduction writing only an L1/L2-resident (M,) FP32 vector."""
    m = tl.program_id(0).to(tl.int64)
    if m >= M_ROWS:
        return
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    row_base = X_ptr + m * K_COLS
    for k0 in range(0, K_COLS, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
        x = tl.load(row_base + cols, mask=cols < K_COLS, other=0.0).to(tl.float32)
        acc += x * x
    tl.store(RRMS_ptr + m, tl.rsqrt(tl.sum(acc, axis=0) * INV_K + EPS))


@torch.library.custom_op("hip_orb::row_rrms", mutates_args=())
def row_rrms_op(x_2d: torch.Tensor, eps: float) -> torch.Tensor:
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    if m == 0 or k == 0:
        return x_2d.new_empty((m,), dtype=torch.float32)
    if HAS_TRITON and x_2d.is_cuda:
        xc = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        out = torch.empty((m,), device=xc.device, dtype=torch.float32)
        bk = min(1024, max(32, triton.next_power_of_2(k)))
        warps = 8 if bk >= 1024 else (4 if bk >= 256 else 2)
        _row_rrms_kernel[(m,)](
            xc, out, m, k, 1.0 / float(k), float(eps), BLOCK_K=bk, num_warps=warps
        )
        return out
    return torch.rsqrt(x_2d.float().square().mean(dim=-1) + float(eps))


@row_rrms_op.register_fake
def _(x_2d: torch.Tensor, eps: float) -> torch.Tensor:
    return x_2d.new_empty((x_2d.shape[0],), dtype=torch.float32)


def _select_gemm_tile_config(
    arch: str,
    m: int,
    n: int,
    k: int,
    *,
    is_ozaki2: bool,
    is_fp8: bool = False,
) -> tuple[int, int, int, int, int, int]:
    """Return `(BLOCK_M, BLOCK_N, BLOCK_K, num_stages, num_warps, GROUP_M)` tuned per GPU architecture.

    Shared-memory upper bounds:
      - `sm89` (L40S / Ada, 99 KB/CTA hardware limit, 96 MB L2): strictly <= 48 KB/CTA (2+ CTAs/SM, 0 spills)
      - `sm80` (A100 / Ampere, 163 KB/CTA limit, 40 MB L2): <= 96 KB/CTA (3-4 async stages)
      - `sm90` (H100 / Hopper, 227 KB/CTA limit, 50 MB L2): BM >= 64 & 4/8 warps for native Hopper `wgmma`
      - `is_fp8`: `BLOCK_K >= 32` (multiple of 32) required by Ada/Hopper `mma.m16n8k32` / `wgmma.m64n*k32` FP8 Tensor Cores.
    """
    if arch == "sm90":
        bm = 64 if m <= 512 else 128
        bn = 32 if n <= 32 else (64 if (n <= 64 or m <= 64 or is_fp8) else 128)
        if is_fp8:
            bk = 64 if (k >= 128 and m > 64) else 32
        else:
            bk = 16 if k < 32 else (64 if (k >= 128 and m > 64) else 32)
        warps = 8 if bm >= 128 else 4
        stages = 3
        return bm, bn, bk, stages, warps, 8

    bk = 32 if is_fp8 else (16 if k < 32 else 32)
    bn = 32 if n <= 32 else (64 if (n <= 64 or m <= 128) else 128)

    if arch == "sm89":
        if is_ozaki2 or is_fp8:
            bm = 16 if m <= 24 else (32 if m <= 128 else 64)
            warps = 8 if (bm >= 64 and bn >= 128) else 4
        else:
            bm = 16 if m <= 24 else (32 if m <= 128 else (64 if m <= 512 else 128))
            warps = 8 if (bm >= 128 and bn >= 128) else 4
        return bm, bn, bk, 2, warps, 8

    # Default `sm80` (A100 / Ampere)
    bm = 16 if m <= 24 else (32 if m <= 128 else (64 if m <= 512 else 128))
    warps = 8 if (bm >= 64 and bn >= 128 and (is_ozaki2 or is_fp8 or bm >= 128)) else 4
    stages = 3 if (is_ozaki2 or is_fp8) else (4 if bm >= 64 else 3)
    return bm, bn, bk, stages, warps, 8


@triton.jit
def _fused_ozaki2_linear_kernel(
    X_ptr,
    WH_ptr,
    WL_ptr,
    SW_ptr,
    BIAS_ptr,
    RRMS_ptr,
    RES_ptr,
    Y_ptr,
    M_ROWS,
    N_COLS,
    K_COLS,
    HAS_BIAS: tl.constexpr,
    HAS_RRMS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    ACT_KIND: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Single-pass fused in-register Ozaki-2 (FP16x2 -> FP32) Tensor-Core GEMM + epilogue.

    Reads `X (M, K)` ONCE (`0` `XH`/`XLH` HBM writes or VRAM buffers), splits `(xh, xl)` in registers,
    accumulates 3 FP16 Tensor-Core `tl.dot` calls in FP32, and fuses `* s_w + bias + SiLU/SSP + residual`
    before writing `Y (M, N)` ONCE.
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M_ROWS, BLOCK_M)
    num_pid_n = tl.cdiv(N_COLS, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    m_mask = offs_m < M_ROWS
    n_mask = offs_n < N_COLS

    if HAS_RRMS:
        rrms = tl.load(RRMS_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)

    acc_hi = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_lo = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    x_row_base = X_ptr + offs_m[:, None] * K_COLS
    for k0 in range(0, K_COLS, BLOCK_K):
        offs_k = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
        w_offs = offs_k[:, None] * N_COLS + offs_n[None, :]
        if EVEN_K:
            x = tl.load(x_row_base + offs_k[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
            wh = tl.load(WH_ptr + w_offs, mask=n_mask[None, :], other=0.0)
            wl = tl.load(WL_ptr + w_offs, mask=n_mask[None, :], other=0.0)
        else:
            k_mask = offs_k < K_COLS
            x = tl.load(x_row_base + offs_k[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
            wm = k_mask[:, None] & n_mask[None, :]
            wh = tl.load(WH_ptr + w_offs, mask=wm, other=0.0)
            wl = tl.load(WL_ptr + w_offs, mask=wm, other=0.0)

        if HAS_RRMS:
            x = x * rrms[:, None]
        xs = x * 2.0
        xh = xs.to(tl.float16)
        xl = ((xs - xh.to(tl.float32)) * 2048.0).to(tl.float16)

        acc_hi = tl.dot(xh, wh, acc_hi)
        acc_lo = tl.dot(xl, wh, acc_lo)
        acc_lo = tl.dot(xh, wl, acc_lo)

    sw = tl.load(SW_ptr + offs_n, mask=n_mask, other=1.0).to(tl.float32)
    acc = (acc_hi + acc_lo * (1.0 / 2048.0)) * (0.5 * sw[None, :])
    if HAS_BIAS:
        b = tl.load(BIAS_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        acc = acc + b[None, :]
    if ACT_KIND == 1:
        acc = acc * tl.sigmoid(acc)
    elif ACT_KIND == 2:
        acc = tl.where(acc > 20.0, acc, tl.log(1.0 + tl.exp(acc))) - 0.6931471805599453
    y_offs = offs_m[:, None] * N_COLS + offs_n[None, :]
    y_mask = m_mask[:, None] & n_mask[None, :]
    if HAS_RESIDUAL:
        acc = acc + tl.load(RES_ptr + y_offs, mask=y_mask, other=0.0).to(tl.float32)
    tl.store(Y_ptr + y_offs, acc, mask=y_mask)


@triton.jit
def _fused_rescaled_linear_kernel(
    X_ptr,
    W_ptr,
    SW_ptr,
    BIAS_ptr,
    RRMS_ptr,
    RES_ptr,
    Y_ptr,
    M_ROWS,
    N_COLS,
    K_COLS,
    HAS_BIAS: tl.constexpr,
    HAS_RRMS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    ACT_KIND: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Single-pass fused power-of-2 weight-rescaled FP16/BF16 Tensor-Core GEMM + FP32 epilogue.

    Eliminates separate `x.to(fp16)` cast kernels, intermediate `F.rms_norm` buffers, and post-GEMM
    `* s_w`, `+ bias`, `SiLU/SSP`, and `+ residual` HBM round-trips.
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M_ROWS, BLOCK_M)
    num_pid_n = tl.cdiv(N_COLS, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    m_mask = offs_m < M_ROWS
    n_mask = offs_n < N_COLS

    if HAS_RRMS:
        rrms = tl.load(RRMS_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    x_row_base = X_ptr + offs_m[:, None] * K_COLS
    for k0 in range(0, K_COLS, BLOCK_K):
        offs_k = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
        w_offs = offs_k[:, None] * N_COLS + offs_n[None, :]
        if EVEN_K:
            x = tl.load(x_row_base + offs_k[None, :], mask=m_mask[:, None], other=0.0)
            w = tl.load(W_ptr + w_offs, mask=n_mask[None, :], other=0.0)
        else:
            k_mask = offs_k < K_COLS
            x = tl.load(x_row_base + offs_k[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            w = tl.load(W_ptr + w_offs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)

        if HAS_RRMS:
            x_lp = (x.to(tl.float32) * rrms[:, None]).to(W_ptr.dtype.element_ty)
        else:
            x_lp = x.to(W_ptr.dtype.element_ty)
        acc = tl.dot(x_lp, w, acc)

    sw = tl.load(SW_ptr + offs_n, mask=n_mask, other=1.0).to(tl.float32)
    acc = acc * sw[None, :]
    if HAS_BIAS:
        b = tl.load(BIAS_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        acc = acc + b[None, :]
    if ACT_KIND == 1:
        acc = acc * tl.sigmoid(acc)
    elif ACT_KIND == 2:
        acc = tl.where(acc > 20.0, acc, tl.log(1.0 + tl.exp(acc))) - 0.6931471805599453
    y_offs = offs_m[:, None] * N_COLS + offs_n[None, :]
    y_mask = m_mask[:, None] & n_mask[None, :]
    if HAS_RESIDUAL:
        acc = acc + tl.load(RES_ptr + y_offs, mask=y_mask, other=0.0).to(tl.float32)
    tl.store(Y_ptr + y_offs, acc, mask=y_mask)


def _eager_post_epilogue(
    y: torch.Tensor,
    bias: torch.Tensor,
    res: torch.Tensor,
    has_bias: bool,
    has_res: bool,
    act_kind: int,
) -> torch.Tensor:
    if has_bias:
        y = y + bias.float()
    if act_kind == 1:
        y = F.silu(y)
    elif act_kind == 2:
        y = F.softplus(y) - 0.6931471805599453
    if has_res:
        y = y + res.float()
    return y


@torch.library.custom_op("hip_orb::fused_ozaki2_linear", mutates_args=())
def fused_ozaki2_linear_op(
    x_2d: torch.Tensor,
    w_hi_t: torch.Tensor,
    w_lo_t: torch.Tensor,
    s_w: torch.Tensor,
    bias: torch.Tensor,
    rrms: torch.Tensor,
    residual: torch.Tensor,
    has_bias: bool,
    has_rrms: bool,
    has_residual: bool,
    act_kind: int,
) -> torch.Tensor:
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(w_hi_t.shape[1])
    if m == 0:
        if has_residual:
            return residual.float().clone()
        return x_2d.new_empty((0, n), dtype=torch.float32)

    if HAS_TRITON and x_2d.is_cuda and k >= 16 and n >= 16:
        xc = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        rc = residual.contiguous() if (has_residual and not residual.is_contiguous()) else residual
        y = torch.empty((m, n), device=xc.device, dtype=torch.float32)
        arch = get_gpu_arch(xc.device)
        bm, bn, bk, stages, warps, group_m = _select_gemm_tile_config(arch, m, n, k, is_ozaki2=True)
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        _fused_ozaki2_linear_kernel[grid](
            xc,
            w_hi_t,
            w_lo_t,
            s_w,
            bias if has_bias else s_w,
            rrms if has_rrms else s_w,
            rc if has_residual else xc,
            y,
            m,
            n,
            k,
            HAS_BIAS=has_bias,
            HAS_RRMS=has_rrms,
            HAS_RESIDUAL=has_residual,
            ACT_KIND=int(act_kind),
            EVEN_K=(k % bk == 0),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=group_m,
            num_warps=warps,
            num_stages=stages,
        )
        return y

    xf = x_2d.float()
    if has_rrms:
        xf = xf * rrms.float().unsqueeze(-1)
    xs = xf * 2.0
    xh = xs.to(torch.float16)
    xl = ((xs - xh.float()) * 2048.0).to(torch.float16)
    if x_2d.is_cuda:
        y_hi = torch.mm(xh, w_hi_t, out_dtype=torch.float32)
        y_lo = torch.mm(xl, w_hi_t, out_dtype=torch.float32) + torch.mm(xh, w_lo_t, out_dtype=torch.float32)
    else:
        y_hi = torch.mm(xh.float(), w_hi_t.float())
        y_lo = torch.mm(xl.float(), w_hi_t.float()) + torch.mm(xh.float(), w_lo_t.float())
    y = (y_hi + (1.0 / 2048.0) * y_lo) * (0.5 * s_w.float().unsqueeze(0))
    return _eager_post_epilogue(y, bias, residual, has_bias, has_residual, int(act_kind))


@fused_ozaki2_linear_op.register_fake
def _(x_2d, w_hi_t, w_lo_t, s_w, bias, rrms, residual, has_bias, has_rrms, has_residual, act_kind):
    return x_2d.new_empty((x_2d.shape[0], w_hi_t.shape[1]), dtype=torch.float32)


@torch.library.custom_op("hip_orb::fused_rescaled_linear", mutates_args=())
def fused_rescaled_linear_op(
    x_2d: torch.Tensor,
    w_t: torch.Tensor,
    s_w: torch.Tensor,
    bias: torch.Tensor,
    rrms: torch.Tensor,
    residual: torch.Tensor,
    has_bias: bool,
    has_rrms: bool,
    has_residual: bool,
    act_kind: int,
) -> torch.Tensor:
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(w_t.shape[1])
    if m == 0:
        if has_residual:
            return residual.float().clone()
        return x_2d.new_empty((0, n), dtype=torch.float32)

    if HAS_TRITON and x_2d.is_cuda and k >= 16 and n >= 16:
        xc = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        rc = residual.contiguous() if (has_residual and not residual.is_contiguous()) else residual
        y = torch.empty((m, n), device=xc.device, dtype=torch.float32)
        arch = get_gpu_arch(xc.device)
        bm, bn, bk, stages, warps, group_m = _select_gemm_tile_config(arch, m, n, k, is_ozaki2=False)
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        _fused_rescaled_linear_kernel[grid](
            xc,
            w_t,
            s_w,
            bias if has_bias else s_w,
            rrms if has_rrms else s_w,
            rc if has_residual else xc,
            y,
            m,
            n,
            k,
            HAS_BIAS=has_bias,
            HAS_RRMS=has_rrms,
            HAS_RESIDUAL=has_residual,
            ACT_KIND=int(act_kind),
            EVEN_K=(k % bk == 0),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=group_m,
            num_warps=warps,
            num_stages=stages,
        )
        return y

    xf = x_2d.float()
    if has_rrms:
        xf = xf * rrms.float().unsqueeze(-1)
    x_lp = xf.to(w_t.dtype).contiguous()
    if x_lp.is_cuda:
        y = torch.mm(x_lp, w_t, out_dtype=torch.float32) * s_w.float().unsqueeze(0)
    else:
        y = torch.mm(x_lp.float(), w_t.float()) * s_w.float().unsqueeze(0)
    return _eager_post_epilogue(y, bias, residual, has_bias, has_residual, int(act_kind))


@fused_rescaled_linear_op.register_fake
def _(x_2d, w_t, s_w, bias, rrms, residual, has_bias, has_rrms, has_residual, act_kind):
    return x_2d.new_empty((x_2d.shape[0], w_t.shape[1]), dtype=torch.float32)


@torch.library.custom_op("hip_orb::bb_rescaled_linear_grad", mutates_args=())
def bb_rescaled_linear_grad_op(
    x_2d: torch.Tensor,
    w_t: torch.Tensor,
    s_w: torch.Tensor,
    bias: torch.Tensor,
    w_bwd_t: torch.Tensor,
    s_w_bwd: torch.Tensor,
    empty_f32: torch.Tensor,
    has_bias: bool,
) -> torch.Tensor:
    return fused_rescaled_linear_op(
        x_2d, w_t, s_w, bias, empty_f32, empty_f32, has_bias, False, False, 0
    )


@bb_rescaled_linear_grad_op.register_fake
def _(x_2d, w_t, s_w, bias, w_bwd_t, s_w_bwd, empty_f32, has_bias):
    return x_2d.new_empty((x_2d.shape[0], w_t.shape[1]), dtype=torch.float32)


def _bb_rescaled_setup_ctx(ctx, inputs, output):
    _, _, _, _, w_bwd_t, s_w_bwd, empty_f32, _ = inputs
    ctx.save_for_backward(w_bwd_t, s_w_bwd, empty_f32)


def _bb_rescaled_bwd(ctx, grad_out):
    w_bwd_t, s_w_bwd, empty_f32 = ctx.saved_tensors
    dx = fused_rescaled_linear_op(
        grad_out.contiguous(), w_bwd_t, s_w_bwd, empty_f32, empty_f32, empty_f32, False, False, False, 0
    )
    return dx, None, None, None, None, None, None, None


bb_rescaled_linear_grad_op.register_autograd(_bb_rescaled_bwd, setup_context=_bb_rescaled_setup_ctx)


@torch.library.custom_op("hip_orb::bb_ozaki2_linear_grad", mutates_args=())
def bb_ozaki2_linear_grad_op(
    x_2d: torch.Tensor,
    w_hi_t: torch.Tensor,
    w_lo_t: torch.Tensor,
    s_w: torch.Tensor,
    bias: torch.Tensor,
    w_bwd_hi_t: torch.Tensor,
    w_bwd_lo_t: torch.Tensor,
    s_w_bwd: torch.Tensor,
    empty_f32: torch.Tensor,
    has_bias: bool,
) -> torch.Tensor:
    return fused_ozaki2_linear_op(
        x_2d, w_hi_t, w_lo_t, s_w, bias, empty_f32, empty_f32, has_bias, False, False, 0
    )


@bb_ozaki2_linear_grad_op.register_fake
def _(x_2d, w_hi_t, w_lo_t, s_w, bias, w_bwd_hi_t, w_bwd_lo_t, s_w_bwd, empty_f32, has_bias):
    return x_2d.new_empty((x_2d.shape[0], w_hi_t.shape[1]), dtype=torch.float32)


def _bb_ozaki2_setup_ctx(ctx, inputs, output):
    _, _, _, _, _, w_bwd_hi_t, w_bwd_lo_t, s_w_bwd, empty_f32, _ = inputs
    ctx.save_for_backward(w_bwd_hi_t, w_bwd_lo_t, s_w_bwd, empty_f32)


def _bb_ozaki2_bwd(ctx, grad_out):
    w_bwd_hi_t, w_bwd_lo_t, s_w_bwd, empty_f32 = ctx.saved_tensors
    dx = fused_ozaki2_linear_op(
        grad_out.contiguous(),
        w_bwd_hi_t,
        w_bwd_lo_t,
        s_w_bwd,
        empty_f32,
        empty_f32,
        empty_f32,
        False,
        False,
        False,
        0,
    )
    return dx, None, None, None, None, None, None, None, None, None


bb_ozaki2_linear_grad_op.register_autograd(_bb_ozaki2_bwd, setup_context=_bb_ozaki2_setup_ctx)


@triton.jit
def _fused_fp8_ozaki_linear_kernel(
    X_ptr,
    W0_ptr,
    W1_ptr,
    W2_ptr,
    SW_ptr,
    RRMS_ptr,
    BIAS_ptr,
    RES_ptr,
    Y_ptr,
    M_ROWS,
    N_COLS,
    K_COLS,
    N_SPLITS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RRMS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    ACT_KIND: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Native Ada/Hopper `FP8` (`e4m3fn`) 2-split or 3-split Ozaki Tensor-Core GEMM + FP32 epilogue.

    Uses per-`(BLOCK_M, BLOCK_K)`-tile exact power-of-2 exponent alignment (`xs in [-128, 128]`, 0 mantissa loss),
    coalesced row-major `(N, K)` weight loads + `tl.trans`, and a single `(BLOCK_M, BLOCK_N)` FP32 accumulator
    (~140 regs/thread on H100 `wgmma`, zero spills, ~3e-5..8e-5 relative GEMM error).
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M_ROWS, BLOCK_M)
    num_pid_n = tl.cdiv(N_COLS, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    m_mask = offs_m < M_ROWS
    n_mask = offs_n < N_COLS

    if HAS_RRMS:
        rrms = tl.load(RRMS_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    x_row_base = X_ptr + offs_m[:, None] * K_COLS
    w_row_base = offs_n[:, None] * K_COLS
    for k0 in range(0, K_COLS, BLOCK_K):
        offs_k = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
        w_offs = w_row_base + offs_k[None, :]
        if EVEN_K:
            x = tl.load(x_row_base + offs_k[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
            w0 = tl.trans(tl.load(W0_ptr + w_offs, mask=n_mask[:, None], other=0.0))
            w1 = tl.trans(tl.load(W1_ptr + w_offs, mask=n_mask[:, None], other=0.0))
        else:
            k_mask = offs_k < K_COLS
            x = tl.load(x_row_base + offs_k[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
            wm = n_mask[:, None] & k_mask[None, :]
            w0 = tl.trans(tl.load(W0_ptr + w_offs, mask=wm, other=0.0))
            w1 = tl.trans(tl.load(W1_ptr + w_offs, mask=wm, other=0.0))

        if HAS_RRMS:
            x = x * rrms[:, None]
        rmax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-20)
        p2 = (rmax.to(tl.int32, bitcast=True) & 0x7F800000).to(tl.float32, bitcast=True)
        inv_sx = 64.0 / p2
        sx = p2 * (1.0 / 64.0)

        xs = x * inv_sx[:, None]
        x0 = xs.to(tl.float8e4nv)
        r1 = (xs - x0.to(tl.float32)) * 32.0
        x1 = r1.to(tl.float8e4nv)

        t0 = tl.dot(x0, w0)
        t1 = tl.dot(x0, w1) + tl.dot(x1, w0)
        if N_SPLITS == 3:
            if EVEN_K:
                w2 = tl.trans(tl.load(W2_ptr + w_offs, mask=n_mask[:, None], other=0.0))
            else:
                k_mask = offs_k < K_COLS
                w2 = tl.trans(tl.load(W2_ptr + w_offs, mask=n_mask[:, None] & k_mask[None, :], other=0.0))
            r2 = (r1 - x1.to(tl.float32)) * 32.0
            x2 = r2.to(tl.float8e4nv)
            t2 = tl.dot(x0, w2) + tl.dot(x1, w1) + tl.dot(x2, w0)
            acc += (t0 + t1 * (1.0 / 32.0) + t2 * (1.0 / 1024.0)) * sx[:, None]
        else:
            acc += (t0 + t1 * (1.0 / 32.0)) * sx[:, None]

    sw = tl.load(SW_ptr + offs_n, mask=n_mask, other=1.0).to(tl.float32) * (1.0 / 128.0)
    acc = acc * sw[None, :]
    if HAS_BIAS:
        b = tl.load(BIAS_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        acc = acc + b[None, :]
    if ACT_KIND == 1:
        acc = acc * tl.sigmoid(acc)
    elif ACT_KIND == 2:
        acc = tl.where(acc > 20.0, acc, tl.log(1.0 + tl.exp(acc))) - 0.6931471805599453
    y_offs = offs_m[:, None] * N_COLS + offs_n[None, :]
    y_mask = m_mask[:, None] & n_mask[None, :]
    if HAS_RESIDUAL:
        acc = acc + tl.load(RES_ptr + y_offs, mask=y_mask, other=0.0).to(tl.float32)
    tl.store(Y_ptr + y_offs, acc, mask=y_mask)


@torch.library.custom_op("hip_orb::fused_fp8_ozaki_linear", mutates_args=())
def fused_fp8_ozaki_linear_op(
    x_2d: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    s_w: torch.Tensor,
    rrms: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor,
    n_splits: int,
    has_bias: bool,
    has_rrms: bool,
    has_residual: bool,
    act_kind: int,
) -> torch.Tensor:
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(w0.shape[0])
    if m == 0:
        if has_residual:
            return residual.float().clone()
        return x_2d.new_empty((0, n), dtype=torch.float32)

    if HAS_TRITON and x_2d.is_cuda and supports_native_fp8(x_2d.device) and k >= 16 and n >= 16:
        xc = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        rc = residual.contiguous() if (has_residual and not residual.is_contiguous()) else residual
        y = torch.empty((m, n), device=xc.device, dtype=torch.float32)
        arch = get_gpu_arch(xc.device)
        bm, bn, bk, stages, warps, group_m = _select_gemm_tile_config(
            arch, m, n, k, is_ozaki2=True, is_fp8=True
        )
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        _fused_fp8_ozaki_linear_kernel[grid](
            xc,
            w0,
            w1,
            w2 if n_splits == 3 else w0,
            s_w,
            rrms if has_rrms else s_w,
            bias if has_bias else s_w,
            rc if has_residual else xc,
            y,
            m,
            n,
            k,
            N_SPLITS=int(n_splits),
            HAS_BIAS=has_bias,
            HAS_RRMS=has_rrms,
            HAS_RESIDUAL=has_residual,
            ACT_KIND=int(act_kind),
            EVEN_K=(k % bk == 0),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=group_m,
            num_warps=warps,
            num_stages=stages,
        )
        return y

    # Exact mathematical FP8-split simulation fallback (CPU / non-FP8 devices)
    fp8_dt = getattr(torch, "float8_e4m3fn", torch.float16)
    xf = x_2d.float()
    if has_rrms:
        xf = xf * rrms.float().unsqueeze(-1)
    rmax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-20)
    p2 = torch.exp2(torch.floor(torch.log2(rmax)))
    xs = xf * (64.0 / p2)
    sx = p2 * (1.0 / 64.0)
    x0 = xs.to(fp8_dt).float()
    r1 = (xs - x0) * 32.0
    x1 = r1.to(fp8_dt).float()
    w0f = w0.float().t()
    w1f = w1.float().t()
    acc = torch.mm(x0, w0f) + (1.0 / 32.0) * (torch.mm(x0, w1f) + torch.mm(x1, w0f))
    if int(n_splits) == 3:
        x2 = ((r1 - x1) * 32.0).to(fp8_dt).float()
        w2f = w2.float().t()
        acc = acc + (1.0 / 1024.0) * (torch.mm(x0, w2f) + torch.mm(x1, w1f) + torch.mm(x2, w0f))
    y = acc * (sx * (s_w.float().unsqueeze(0) * (1.0 / 128.0)))
    return _eager_post_epilogue(y, bias, residual, has_bias, has_residual, int(act_kind))


@fused_fp8_ozaki_linear_op.register_fake
def _(
    x_2d,
    w0,
    w1,
    w2,
    s_w,
    rrms,
    bias,
    residual,
    n_splits,
    has_bias,
    has_rrms,
    has_residual,
    act_kind,
):
    return x_2d.new_empty((x_2d.shape[0], w0.shape[0]), dtype=torch.float32)


@torch.library.custom_op("hip_orb::bb_fp8_ozaki_linear_grad", mutates_args=())
def bb_fp8_ozaki_linear_grad_op(
    x_2d: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    s_w: torch.Tensor,
    bias: torch.Tensor,
    w_bwd_0: torch.Tensor,
    w_bwd_1: torch.Tensor,
    w_bwd_2: torch.Tensor,
    s_w_bwd: torch.Tensor,
    empty_f32: torch.Tensor,
    n_splits: int,
    has_bias: bool,
) -> torch.Tensor:
    return fused_fp8_ozaki_linear_op(
        x_2d,
        w0,
        w1,
        w2,
        s_w,
        empty_f32,
        bias,
        empty_f32,
        int(n_splits),
        has_bias,
        False,
        False,
        0,
    )


@bb_fp8_ozaki_linear_grad_op.register_fake
def _(x_2d, w0, w1, w2, s_w, bias, w_bwd_0, w_bwd_1, w_bwd_2, s_w_bwd, empty_f32, n_splits, has_bias):
    return x_2d.new_empty((x_2d.shape[0], w0.shape[0]), dtype=torch.float32)


def _bb_fp8_ozaki_setup_ctx(ctx, inputs, output):
    _, _, _, _, _, _, w_bwd_0, w_bwd_1, w_bwd_2, s_w_bwd, empty_f32, n_splits, _ = inputs
    ctx.save_for_backward(w_bwd_0, w_bwd_1, w_bwd_2, s_w_bwd, empty_f32)
    ctx.n_splits = int(n_splits)


def _bb_fp8_ozaki_bwd(ctx, grad_out):
    w_bwd_0, w_bwd_1, w_bwd_2, s_w_bwd, empty_f32 = ctx.saved_tensors
    g_c = grad_out.contiguous()
    dx = fused_fp8_ozaki_linear_op(
        g_c,
        w_bwd_0,
        w_bwd_1,
        w_bwd_2,
        s_w_bwd,
        empty_f32,
        empty_f32,
        empty_f32,
        ctx.n_splits,
        False,
        False,
        False,
        0,
    )
    return dx, None, None, None, None, None, None, None, None, None, None, None, None


bb_fp8_ozaki_linear_grad_op.register_autograd(_bb_fp8_ozaki_bwd, setup_context=_bb_fp8_ozaki_setup_ctx)


def _pack_tc_linear(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    mode: str,
    *,
    device: torch.device | None = None,
    rms_weight: torch.Tensor | None = None,
    rms_eps: float | None = None,
    with_bwd: bool = False,
) -> dict[str, Any]:
    """Pre-pack a frozen linear layer (optionally folding preceding RMSNorm `gamma` & packing `W^T` for force bwd)."""
    dev = device if device is not None else weight.device
    wf = weight.detach().to(device=dev, dtype=torch.float32)
    if rms_weight is not None:
        wf = wf * rms_weight.detach().to(device=dev, dtype=torch.float32).unsqueeze(0)
    wf = wf.contiguous()
    bf = bias.detach().to(device=dev, dtype=torch.float32).contiguous() if bias is not None else None
    empty_f32 = torch.empty((0,), device=dev, dtype=torch.float32)
    n_out, k_in = int(wf.shape[0]), int(wf.shape[1])
    r_eps = float(rms_eps) if rms_eps is not None else None

    if mode == "fp32":
        return {
            "mode": "fp32",
            "w": wf,
            "b": bf,
            "empty": empty_f32,
            "rms_eps": r_eps,
            "n_out": n_out,
            "k_in": k_in,
        }

    if mode in ("fp8_ozaki3", "fp8_ozaki2"):
        if not (supports_native_fp8(dev) and k_in >= 16 and n_out >= 16):
            fallback_mode = "fp16_ozaki2" if mode == "fp8_ozaki3" else "fp16_rescaled"
            return _pack_tc_linear(
                weight,
                bias,
                fallback_mode,
                device=dev,
                rms_weight=rms_weight,
                rms_eps=rms_eps,
                with_bwd=with_bwd,
            )

    bwd_pack = _pack_tc_linear(wf.t().contiguous(), None, mode, device=dev, with_bwd=False) if with_bwd else None
    raw_max = wf.abs().amax(dim=-1)
    safe_max = raw_max.clamp_min(1e-30)

    if mode in ("fp8_ozaki3", "fp8_ozaki2"):
        n_splits = 3 if mode == "fp8_ozaki3" else 2
        s_w = torch.where(
            raw_max > 0.0,
            torch.exp2(torch.ceil(torch.log2(safe_max))),
            torch.ones_like(safe_max),
        ).contiguous()
        ws = (wf / s_w.unsqueeze(-1)) * 128.0
        w0 = ws.to(torch.float8_e4m3fn).contiguous()
        rw1 = (ws - w0.float()) * 32.0
        w1 = rw1.to(torch.float8_e4m3fn).contiguous()
        if n_splits == 3:
            rw2 = (rw1 - w1.float()) * 32.0
            w2 = rw2.to(torch.float8_e4m3fn).contiguous()
        else:
            w2 = w0
        return {
            "mode": mode,
            "n_splits": n_splits,
            "w0": w0,
            "w1": w1,
            "w2": w2,
            "s_w": s_w,
            "b": bf,
            "bwd": bwd_pack,
            "empty": empty_f32,
            "rms_eps": r_eps,
            "n_out": n_out,
            "k_in": k_in,
        }

    if mode in ("fp16_rescaled", "bf16_rescaled"):
        lp_dt = torch.float16 if mode == "fp16_rescaled" else torch.bfloat16
        # Shift FP16 static weight rows by exact power of 2 into (512, 1024] -> zero subnormals & exact mantissa!
        s_w = torch.where(
            raw_max > 0.0,
            torch.exp2(torch.ceil(torch.log2(safe_max / 1024.0))),
            torch.ones_like(safe_max),
        ).contiguous()
        w_lp_t = (wf / s_w.unsqueeze(-1)).to(lp_dt).t().contiguous()
        return {
            "mode": mode,
            "lp_dtype": lp_dt,
            "w_t": w_lp_t,
            "s_w": s_w,
            "b": bf,
            "bwd": bwd_pack,
            "empty": empty_f32,
            "rms_eps": r_eps,
            "n_out": n_out,
            "k_in": k_in,
        }

    if mode == "fp16_ozaki2":
        s_w = torch.where(
            raw_max > 0.0,
            torch.exp2(torch.ceil(torch.log2(safe_max))),
            torch.ones_like(safe_max),
        ).contiguous()
        ws = wf / s_w.unsqueeze(-1)
        wh = ws.to(torch.float16)
        wl = ((ws - wh.float()) * 2048.0).to(torch.float16)
        w_hi_t = wh.t().contiguous()
        w_lo_t = wl.t().contiguous()
        return {
            "mode": "fp16_ozaki2",
            "w_hi_t": w_hi_t,
            "w_lo_t": w_lo_t,
            "s_w": s_w,
            "b": bf,
            "bwd": bwd_pack,
            "empty": empty_f32,
            "rms_eps": r_eps,
            "n_out": n_out,
            "k_in": k_in,
        }

    raise ValueError(f"Unsupported linear packing mode: {mode!r}")


_ACT_NAME_TO_CODE = {"none": 0, "": 0, "silu": 1, "ssp": 2}


def _eval_tc_linear(
    x: torch.Tensor,
    pack: dict[str, Any],
    *,
    act: str = "none",
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate a packed linear layer with fused RMSNorm rrms, Tensor-Core GEMM, activation, and residual."""
    mode = pack["mode"]
    act_code = _ACT_NAME_TO_CODE[act]
    rms_eps = pack["rms_eps"]
    orig_shape = x.shape
    k_in = pack["k_in"]
    n_out = pack["n_out"]
    x2 = x.reshape(-1, k_in)

    if mode == "fp32":
        xf = x2 if x2.dtype == torch.float32 else x2.float()
        if rms_eps is not None:
            rrms = row_rrms_op(xf, rms_eps)
            xf = xf * rrms.unsqueeze(-1)
        y = F.linear(xf, pack["w"], pack["b"])
        if act_code == 1:
            y = F.silu(y)
        elif act_code == 2:
            y = F.softplus(y) - 0.6931471805599453
        if residual is not None:
            y = y + residual.reshape(-1, n_out).float()
        return y.reshape(*orig_shape[:-1], n_out)

    empty = pack["empty"]
    b = pack["b"]
    has_b = b is not None
    b_arg = b if has_b else empty

    # Differentiable first-order conservative-force path for FusedOrbBackbone (0 saved activations in GEMM!)
    if torch.is_grad_enabled() and x2.requires_grad and pack.get("bwd") is not None:
        bwd = pack["bwd"]
        xf = x2 if x2.dtype == torch.float32 else x2.float()
        if rms_eps is not None:
            xf = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + rms_eps)
        if mode in ("fp16_rescaled", "bf16_rescaled"):
            y = bb_rescaled_linear_grad_op(
                xf, pack["w_t"], pack["s_w"], b_arg, bwd["w_t"], bwd["s_w"], empty, has_b
            )
        elif mode in ("fp8_ozaki3", "fp8_ozaki2"):
            y = bb_fp8_ozaki_linear_grad_op(
                xf,
                pack["w0"],
                pack["w1"],
                pack["w2"],
                pack["s_w"],
                b_arg,
                bwd["w0"],
                bwd["w1"],
                bwd["w2"],
                bwd["s_w"],
                empty,
                pack["n_splits"],
                has_b,
            )
        else:
            y = bb_ozaki2_linear_grad_op(
                xf,
                pack["w_hi_t"],
                pack["w_lo_t"],
                pack["s_w"],
                b_arg,
                bwd["w_hi_t"],
                bwd["w_lo_t"],
                bwd["s_w"],
                empty,
                has_b,
            )
        if act_code == 1:
            y = F.silu(y)
        elif act_code == 2:
            y = F.softplus(y) - 0.6931471805599453
        if residual is not None:
            y = y + residual.reshape(-1, n_out).float()
        return y.reshape(*orig_shape[:-1], n_out)

    has_rrms = rms_eps is not None
    rrms_arg = row_rrms_op(x2, rms_eps) if has_rrms else empty
    has_res = residual is not None
    res_arg = residual.reshape(-1, n_out) if has_res else empty

    if mode in ("fp8_ozaki3", "fp8_ozaki2"):
        y = fused_fp8_ozaki_linear_op(
            x2,
            pack["w0"],
            pack["w1"],
            pack["w2"],
            pack["s_w"],
            rrms_arg,
            b_arg,
            res_arg,
            pack["n_splits"],
            has_b,
            has_rrms,
            has_res,
            act_code,
        )
        return y.reshape(*orig_shape[:-1], n_out)

    if mode in ("fp16_rescaled", "bf16_rescaled"):
        y = fused_rescaled_linear_op(
            x2,
            pack["w_t"],
            pack["s_w"],
            b_arg,
            rrms_arg,
            res_arg,
            has_b,
            has_rrms,
            has_res,
            act_code,
        )
    else:
        y = fused_ozaki2_linear_op(
            x2,
            pack["w_hi_t"],
            pack["w_lo_t"],
            pack["s_w"],
            b_arg,
            rrms_arg,
            res_arg,
            has_b,
            has_rrms,
            has_res,
            act_code,
        )

    return y.reshape(*orig_shape[:-1], n_out)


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


# ==============================================================================
# PART 1: FP16 / BF16-FUSED & LAYER-0-FACTORED ORBMOL-V2 BACKBONE
# ==============================================================================


def _norm_eps(eps: float | None, dtype: torch.dtype = torch.float32) -> float:
    return float(eps) if eps is not None else float(torch.finfo(torch.float32).eps)


def _extract_mlp_and_norm(seq_mod: nn.Module, lin_mode: str, device: torch.device, *, with_bwd: bool = False):
    """Extract packed linear layers, activation type, and FP32 final norm from Orb's mlp_and_layer_norm."""
    mlp = seq_mod.mlp
    norm = seq_mod.layer_norm
    linears: list[dict[str, Any]] = []
    raw_first: tuple[torch.Tensor, torch.Tensor | None] | None = None
    act_kind = "silu"
    for child in mlp.children():
        if isinstance(child, nn.Linear):
            if raw_first is None:
                raw_first = (
                    child.weight.detach().to(device=device, dtype=torch.float32),
                    child.bias.detach().to(device=device, dtype=torch.float32) if child.bias is not None else None,
                )
            linears.append(_pack_tc_linear(child.weight, child.bias, lin_mode, device=device, with_bwd=with_bwd))
        elif isinstance(child, nn.SiLU):
            act_kind = "silu"
        elif isinstance(child, nn.Softplus):
            act_kind = "ssp"

    is_rms = isinstance(norm, nn.RMSNorm)
    norm_w = norm.weight.detach().to(device=device, dtype=torch.float32).contiguous() if norm.weight is not None else None
    norm_b = (
        norm.bias.detach().to(device=device, dtype=torch.float32).contiguous()
        if (not is_rms and getattr(norm, "bias", None) is not None)
        else None
    )
    eps = _norm_eps(norm.eps)
    return linears, raw_first, act_kind, is_rms, norm_w, norm_b, eps


def _apply_act(x: torch.Tensor, act_kind: str) -> torch.Tensor:
    if act_kind == "silu":
        return F.silu(x)
    # Shifted softplus: softplus(x) - ln(2)
    return F.softplus(x) - 0.6931471805599453


def _eval_packed_mlp(
    x: torch.Tensor,
    linears: list[dict[str, Any]],
    act_kind: str,
    is_rms: bool,
    norm_w: torch.Tensor | None,
    norm_b: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    n_lin = len(linears)
    for idx, pack in enumerate(linears):
        x = _eval_tc_linear(x, pack, act=act_kind if (idx + 1 < n_lin) else "none")
    dim = (x.shape[-1],)
    if is_rms:
        return F.rms_norm(x, dim, norm_w, eps)
    return F.layer_norm(x, dim, norm_w, norm_b, eps)


class FusedOrbBackbone(nn.Module):
    """FP16/BF16-fused, Layer-0-factored, zero-sync inference engine for frozen OrbMol-v2."""

    def __init__(
        self,
        base_regressor: nn.Module,
        *,
        num_orb_layers: int = 3,
        backbone_dtype: str | torch.dtype = "fp16",
        lin_mode: str | None = None,
        edge_chunk: int = 262_144,
    ):
        super().__init__()
        self.dtype = _resolve_dtype(backbone_dtype)
        self.lin_mode = lin_mode if lin_mode is not None else _resolve_linear_modes(backbone_dtype, "fp32", "auto")[0]
        self.num_orb_layers = int(num_orb_layers)
        self.edge_chunk = int(edge_chunk)

        gns = base_regressor.model
        device = next(gns.parameters()).device
        self.latent_dim = int(gns.gnn_stacks[-1].latent_dim)
        self.n_stacks = len(gns.gnn_stacks)
        self.outer_product_with_cutoff = bool(gns.outer_product_with_cutoff)
        self.use_embedding = bool(gns.use_embedding)

        # 1. Edge featurization constants (Bessel + lmax=3 Spherical Harmonics)
        rbf = gns.rbf_transform
        if hasattr(rbf, "bessel_weights"):
            self.is_bessel = True
            self.r_max = float(rbf.r_max.item())
            self.register_buffer("bessel_weights", rbf.bessel_weights.detach().to(device=device, dtype=torch.float32))
            self.bessel_prefactor = float(rbf.prefactor.item())
        else:
            self.is_bessel = False
            self._fallback_rbf = rbf
            self.r_max = 6.0

        ang = gns.angular_transform
        self.is_sh_l3 = getattr(ang, "_lmax", None) == 3 and getattr(ang, "normalization", "") == "component"
        if not self.is_sh_l3:
            self._fallback_ang = ang

        sh_scales = torch.tensor(
            [1.0] + [math.sqrt(3.0)] * 3 + [math.sqrt(5.0)] * 5 + [math.sqrt(7.0)] * 7,
            device=device,
            dtype=torch.float32,
        )
        self.register_buffer("sh_scales", sh_scales)

        # 2. Node embedding & charge/spin conditioner (kept in FP32: tiny B and 118x256 tables)
        if self.use_embedding:
            self.register_buffer(
                "atom_emb_weight",
                gns.atom_emb.embeddings.weight.detach().to(device=device, dtype=torch.float32).contiguous(),
            )
        cond = gns.conditioner
        self.has_cond = cond is not None and bool(getattr(cond, "emits_node_embs", False))
        if self.has_cond:
            self.register_buffer("charge_sin_w", cond.charge_embedding.W.detach().to(device=device, dtype=torch.float32))
            self.register_buffer("spin_sin_w", cond.spin_embedding.W.detach().to(device=device, dtype=torch.float32))
            cond_ws = []
            cond_bs = []
            for st in gns.gnn_stacks:
                cond_ws.append(st._cond_node_proj.weight.detach().to(device=device, dtype=torch.float32))
                cond_bs.append(st._cond_node_proj.bias.detach().to(device=device, dtype=torch.float32))
            self.register_buffer("cond_all_w", torch.cat(cond_ws, dim=0).contiguous())
            self.register_buffer("cond_all_b", torch.cat(cond_bs, dim=0).contiguous())

        # 3. Encoder MLPs (with transposed backward packs for conservative forces F = -dE/dR)
        enc_n_lins, _, enc_n_act, enc_n_rms, enc_n_nw, enc_n_nb, enc_n_eps = _extract_mlp_and_norm(
            gns._encoder._node_fn, self.lin_mode, device, with_bwd=True
        )
        enc_e_lins, _, enc_e_act, enc_e_rms, enc_e_nw, enc_e_nb, enc_e_eps = _extract_mlp_and_norm(
            gns._encoder._edge_fn, self.lin_mode, device, with_bwd=True
        )
        self.enc_node = (enc_n_lins, enc_n_act, enc_n_rms, enc_n_nw, enc_n_nb, enc_n_eps)
        self.enc_edge = (enc_e_lins, enc_e_act, enc_e_rms, enc_e_nw, enc_e_nb, enc_e_eps)

        # 4. Pre-packed & Layer-0-factored GNS Interaction Stacks
        self.stacks: list[dict[str, Any]] = []
        d = self.latent_dim
        for st in gns.gnn_stacks:
            e_lins, e_first, e_act, e_rms, e_nw, e_nb, e_eps = _extract_mlp_and_norm(
                st._edge_mlp, self.lin_mode, device, with_bwd=True
            )
            n_lins, _, n_act, n_rms, n_nw, n_nb, n_eps = _extract_mlp_and_norm(
                st._node_mlp, self.lin_mode, device, with_bwd=True
            )
            assert e_first is not None
            w0_f, b0_f = e_first
            # w0_f has shape (hidden, 3*d) operating on [edges (d), nodes[senders] (d), nodes[receivers] (d)]
            can_factor = w0_f.shape[1] == 3 * d and e_act == "silu"
            w_e_pack = (
                _pack_tc_linear(w0_f[:, :d], b0_f, self.lin_mode, device=device, with_bwd=True)
                if can_factor
                else None
            )
            w_sr_pack = (
                _pack_tc_linear(
                    torch.cat((w0_f[:, d : 2 * d], w0_f[:, 2 * d : 3 * d]), dim=0),
                    None,
                    self.lin_mode,
                    device=device,
                    with_bwd=True,
                )
                if can_factor
                else None
            )

            # 2-column scalar attention gates (<0.1% of backbone FLOPs) run in exact FP32
            w_attn = torch.cat(
                (
                    st._receive_attn.weight.detach().to(device=device, dtype=torch.float32),
                    st._send_attn.weight.detach().to(device=device, dtype=torch.float32),
                ),
                dim=0,
            ).contiguous()
            b_attn = torch.cat(
                (
                    st._receive_attn.bias.detach().to(device=device, dtype=torch.float32),
                    st._send_attn.bias.detach().to(device=device, dtype=torch.float32),
                ),
                dim=0,
            ).contiguous()

            self.stacks.append(
                {
                    "can_factor": can_factor,
                    "w_e": w_e_pack,
                    "w_sr": w_sr_pack,
                    "e_lins": e_lins,
                    "e_act": e_act,
                    "e_rms": e_rms,
                    "e_nw": e_nw,
                    "e_nb": e_nb,
                    "e_eps": e_eps,
                    "n_lins": n_lins,
                    "n_act": n_act,
                    "n_rms": n_rms,
                    "n_nw": n_nw,
                    "n_nb": n_nb,
                    "n_eps": n_eps,
                    "w_attn": w_attn,
                    "b_attn": b_attn,
                    "distance_cutoff": bool(st._distance_cutoff),
                }
            )

        # 5. Charge & Energy Heads (kept in FP32 for exact molecular charge neutrality!)
        self.has_charges = "latent_charges" in base_regressor.heads
        if self.has_charges:
            q_head = base_regressor.heads["latent_charges"]
            self.q_enforce_total = bool(q_head.enforce_total_charge)
            self.q_scale = float(q_head.charge_scale)
            self.q_linears: list[tuple[torch.Tensor, torch.Tensor | None]] = []
            self.q_act = "silu"
            for child in q_head.mlp.children():
                if isinstance(child, nn.Linear):
                    self.q_linears.append(
                        (
                            child.weight.detach().to(device=device, dtype=torch.float32).contiguous(),
                            child.bias.detach().to(device=device, dtype=torch.float32).contiguous()
                            if child.bias is not None
                            else None,
                        )
                    )
                elif isinstance(child, nn.Softplus):
                    self.q_act = "ssp"

        e_name = getattr(base_regressor, "energy_name", "energy")
        e_head = base_regressor.heads[e_name]
        self.e_linears: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        self.e_act = "silu"
        for child in e_head.mlp.children():
            if isinstance(child, nn.Linear):
                self.e_linears.append(
                    (
                        child.weight.detach().to(device=device, dtype=torch.float32).contiguous(),
                        child.bias.detach().to(device=device, dtype=torch.float32).contiguous()
                        if child.bias is not None
                        else None,
                    )
                )
            elif isinstance(child, nn.Softplus):
                self.e_act = "ssp"
        self.e_std = float(torch.sqrt(e_head.normalizer.bn.running_var).item())
        self.e_mean = float(e_head.normalizer.bn.running_mean.item())
        self.e_is_charge_cond = hasattr(e_head, "_use_spins")
        self.e_atom_avg = bool(getattr(e_head, "atom_avg", True))
        self.e_node_agg = str(getattr(e_head, "node_aggregation", "mean"))
        if hasattr(e_head, "reference") and hasattr(e_head.reference, "linear"):
            self.register_buffer(
                "e_ref_table",
                e_head.reference.linear.weight.detach().reshape(-1).to(device=device, dtype=torch.float64).contiguous(),
            )
        else:
            self.register_buffer("e_ref_table", torch.zeros(118, device=device, dtype=torch.float64))

        coulomb = getattr(base_regressor, "coulomb_module", None)
        self.coulomb_constant = float(coulomb.coulomb_constant) if coulomb is not None else 14.3996
        self.coulomb_sigma = (
            coulomb.direct_coulomb_erf_damping_sigma if coulomb is not None else None
        )
        self.zbl_module = (
            getattr(base_regressor, "pair_repulsion_fn", None)
            if getattr(base_regressor, "pair_repulsion", False)
            else None
        )
        if self.zbl_module is not None:
            self.zbl_a_pref = float(self.zbl_module.a_prefactor.item())
            self.zbl_a_exp = float(self.zbl_module.a_exp.item())
            self.zbl_p_val = float(int(self.zbl_module.p.item()))
            self.zbl_node_agg = str(getattr(self.zbl_module, "node_aggregation", "sum"))
            self.register_buffer(
                "zbl_cov_radii", self.zbl_module.covalent_radii.detach().to(device=device, dtype=torch.float64)
            )
            self.register_buffer(
                "zbl_c_vec", self.zbl_module.c.detach().to(device=device, dtype=torch.float64).reshape(-1, 1)
            )
            self.register_buffer(
                "zbl_d_vec", self.zbl_module.d.detach().to(device=device, dtype=torch.float64).reshape(-1, 1)
            )
            self.register_buffer("zbl_eye64", torch.eye(3, device=device, dtype=torch.float64))

    def _featurize_edges(
        self,
        vectors: torch.Tensor,
        edge_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-tensor zero-TorchScript Bessel x lmax=3 SH edge featurization + poly4 cutoff."""
        e_count = vectors.shape[0]
        if e_count == 0:
            return (
                vectors.new_empty((0, 128 if self.outer_product_with_cutoff else 23), dtype=torch.float32),
                vectors.new_empty((0, 1), dtype=torch.float32),
            )
        v32 = vectors.float()
        r2 = (v32 * v32).sum(dim=-1)
        has_len = r2 > 1e-24
        safe_r2 = torch.where(has_len, r2, torch.ones_like(r2))
        lengths = torch.where(has_len, torch.sqrt(safe_r2), torch.zeros_like(r2))
        in_cut = has_len & (lengths < 6.0)
        if edge_valid is not None:
            in_cut = in_cut & edge_valid

        u = lengths * (1.0 / 6.0)
        u2 = u * u
        u4 = u2 * u2
        env = 1.0 - u4 * (15.0 - u * (24.0 - 10.0 * u))
        cutoff32 = torch.where(in_cut, env, torch.zeros_like(env)).unsqueeze(-1)

        safe_len = torch.where(lengths > 1e-12, lengths, torch.ones_like(lengths))
        inv_len = torch.where(lengths > 1e-12, 1.0 / safe_len, torch.zeros_like(lengths))

        if self.is_bessel:
            rbfs = (self.bessel_prefactor * inv_len[:, None]) * torch.sin(
                lengths[:, None] * self.bessel_weights[None, :]
            )
        else:
            rbfs = self._fallback_rbf(safe_len)

        if self.is_sh_l3:
            unit = v32 * inv_len[:, None]
            x, y, z = unit[:, 0], unit[:, 1], unit[:, 2]
            s3 = 1.7320508075688772
            s5 = 2.23606797749979
            s5_6 = 0.9128709291752769
            s3_8 = 0.6123724356957945

            sh0 = torch.ones_like(x)
            sh2_0 = s3 * x * z
            sh2_1 = s3 * x * y
            y2 = y * y
            x2z2 = x * x + z * z
            sh2_2 = y2 - 0.5 * x2z2
            sh2_3 = s3 * y * z
            sh2_4 = (0.5 * s3) * (z * z - x * x)

            t_4y2_x2z2 = 4.0 * y2 - x2z2
            sh3_0 = s5_6 * (sh2_0 * z + sh2_4 * x)
            sh3_1 = s5 * sh2_0 * y
            sh3_2 = s3_8 * t_4y2_x2z2 * x
            sh3_3 = 0.5 * y * (2.0 * y2 - 3.0 * x2z2)
            sh3_4 = s3_8 * z * t_4y2_x2z2
            sh3_5 = s5 * sh2_4 * y
            sh3_6 = s5_6 * (sh2_4 * z - sh2_0 * x)

            sh = torch.stack(
                (
                    sh0,
                    x,
                    y,
                    z,
                    sh2_0,
                    sh2_1,
                    sh2_2,
                    sh2_3,
                    sh2_4,
                    sh3_0,
                    sh3_1,
                    sh3_2,
                    sh3_3,
                    sh3_4,
                    sh3_5,
                    sh3_6,
                ),
                dim=-1,
            ) * self.sh_scales[None, :]
        else:
            sh = self._fallback_ang(v32)

        if self.outer_product_with_cutoff:
            feat32 = ((cutoff32 * rbfs)[:, :, None] * sh[:, None, :]).reshape(e_count, -1)
        else:
            feat32 = torch.cat((rbfs, sh), dim=-1)
        return feat32, cutoff32

    def _condition_systems(self, total_charge: torch.Tensor, spin_mult: torch.Tensor) -> torch.Tensor:
        """Compute (B, n_stacks, latent_dim) additive node conditioning on B system rows."""
        q_proj = total_charge.float()[:, None] * self.charge_sin_w[None, :] * (2.0 * math.pi)
        q_emb = torch.cat((torch.sin(q_proj), torch.cos(q_proj)), dim=-1)

        s_f = spin_mult.float()
        s_proj = s_f[:, None] * self.spin_sin_w[None, :] * (2.0 * math.pi)
        s_emb = torch.cat((torch.sin(s_proj), torch.cos(s_proj)), dim=-1)
        s_emb = torch.where((s_f == 0.0)[:, None], torch.zeros_like(s_emb), s_emb)

        combined = torch.cat((q_emb, s_emb), dim=-1)
        all_proj = F.linear(combined, self.cond_all_w, self.cond_all_b)
        return all_proj.reshape(-1, self.n_stacks, self.latent_dim)

    def _eval_edge_fn_chunked(self, edge_feats: torch.Tensor, allow_chunk: bool) -> torch.Tensor:
        e_count = edge_feats.shape[0]
        if (not allow_chunk) or e_count <= self.edge_chunk:
            return _eval_packed_mlp(edge_feats, *self.enc_edge)
        out = edge_feats.new_empty((e_count, self.latent_dim), dtype=torch.float32)
        for st in range(0, e_count, self.edge_chunk):
            ed = min(st + self.edge_chunk, e_count)
            out[st:ed] = _eval_packed_mlp(edge_feats[st:ed], *self.enc_edge)
        return out

    def forward_core(
        self,
        atomic_numbers: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
        vectors: torch.Tensor,
        node_owner: torch.Tensor,
        sizes_gpu: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        *,
        edge_valid: torch.Tensor | None = None,
        n_active_bb: torch.Tensor | None = None,
        atom_valid: torch.Tensor | None = None,
        allow_chunk: bool = True,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run complete OrbMol-v2 feature extraction returning (orb_node_layers, edges, charges, per_atom_energy).

        Respects outer `torch.no_grad()` (pure Hessian inference) vs `torch.enable_grad()` (conservative forces!).
        """
        n_atoms = int(atomic_numbers.shape[0])
        e_count = int(senders.shape[0])
        b_mols = int(sizes_gpu.shape[0])
        grad_on = torch.is_grad_enabled() and vectors.requires_grad
        empty_act = atomic_numbers.new_empty((0,), dtype=torch.int32)
        act_arg = n_active_bb if (n_active_bb is not None and n_active_bb.numel() > 0) else empty_act

        # 1. Node & Edge Encoding
        node_in = self.atom_emb_weight.index_select(0, atomic_numbers.long())
        nodes = _eval_packed_mlp(node_in, *self.enc_node)

        grad_ckpt = bool(grad_on and allow_chunk and e_count > self.edge_chunk)
        if grad_ckpt:
            from torch.utils.checkpoint import checkpoint as _ckpt

            def _enc_tile(v_tile: torch.Tensor):
                ei_t, co_t = self._featurize_edges(v_tile, edge_valid=None)
                ed_t = _eval_packed_mlp(ei_t, *self.enc_edge)
                return ed_t, co_t

            e_parts: list[torch.Tensor] = []
            c_parts: list[torch.Tensor] = []
            for st in range(0, e_count, self.edge_chunk):
                ed = min(st + self.edge_chunk, e_count)
                ed_c, co_c = _ckpt(_enc_tile, vectors[st:ed], use_reentrant=False)
                if edge_valid is not None:
                    ev_c = edge_valid[st:ed].unsqueeze(-1)
                    ed_c = torch.where(ev_c, ed_c, torch.zeros_like(ed_c))
                    co_c = torch.where(ev_c, co_c, torch.zeros_like(co_c))
                e_parts.append(ed_c)
                c_parts.append(co_c)
            edges = torch.cat(e_parts, dim=0)
            cutoff = torch.cat(c_parts, dim=0)
        else:
            feat_fn = (
                self._compiled_featurize_dyn
                if (allow_chunk and (not grad_on) and getattr(self, "_compiled_featurize_dyn", None) is not None)
                else self._featurize_edges
            )
            edge_in, cutoff = feat_fn(vectors, edge_valid=edge_valid)
            edges = self._eval_edge_fn_chunked(edge_in, allow_chunk=(allow_chunk and not grad_on))

        cond_sys = (
            self._condition_systems(total_charge, spin_multiplicity)
            if self.has_cond
            else None
        )

        # 2. 5 GNS Interaction Layers with Layer-0 Factoring & FP32 Scatter Accumulation
        captured: list[torch.Tensor] = []
        send_l = senders.long()
        recv_l = receivers.long()
        d = self.latent_dim

        for idx, st_cfg in enumerate(self.stacks):
            if cond_sys is not None:
                nodes = nodes + cond_sys[:, idx, :].index_select(0, node_owner)

            if e_count > 0:
                attns = torch.sigmoid(F.linear(edges, st_cfg["w_attn"], st_cfg["b_attn"]))
                if st_cfg["distance_cutoff"]:
                    attns = attns * cutoff
                elif edge_valid is not None:
                    attns = torch.where(edge_valid.unsqueeze(-1), attns, torch.zeros_like(attns))
                recv_attn = attns[:, 0:1]
                send_attn = attns[:, 1:2]

                if st_cfg["can_factor"]:
                    node_sr = _eval_tc_linear(nodes, st_cfg["w_sr"])
                    h_mid = node_sr.shape[1] // 2
                    proj_s = node_sr[:, :h_mid]
                    proj_r = node_sr[:, h_mid:]
                    _, p_l1, p_l2 = st_cfg["e_lins"]

                    if grad_ckpt:
                        from torch.utils.checkpoint import checkpoint as _ckpt

                        def _edge_upd_tile(
                            e_tile: torch.Tensor,
                            ps_all: torch.Tensor,
                            pr_all: torch.Tensor,
                            s_tile: torch.Tensor,
                            r_tile: torch.Tensor,
                            _sc=st_cfg,
                            _l1=p_l1,
                            _l2=p_l2,
                        ) -> torch.Tensor:
                            pe = _eval_tc_linear(e_tile, _sc["w_e"])
                            h1_t = F.silu(pe + ps_all.index_select(0, s_tile) + pr_all.index_select(0, r_tile))
                            h2_t = _eval_tc_linear(h1_t, _l1, act="silu")
                            re_t = _eval_tc_linear(h2_t, _l2)
                            return (
                                F.rms_norm(re_t, (d,), _sc["e_nw"], _sc["e_eps"])
                                if _sc["e_rms"]
                                else F.layer_norm(re_t, (d,), _sc["e_nw"], _sc["e_nb"], _sc["e_eps"])
                            )

                        upd_parts: list[torch.Tensor] = []
                        for c_st in range(0, e_count, self.edge_chunk):
                            c_ed = min(c_st + self.edge_chunk, e_count)
                            u_c = _ckpt(
                                _edge_upd_tile,
                                edges[c_st:c_ed],
                                proj_s,
                                proj_r,
                                send_l[c_st:c_ed],
                                recv_l[c_st:c_ed],
                                use_reentrant=False,
                            )
                            if edge_valid is not None:
                                u_c = torch.where(edge_valid[c_st:c_ed].unsqueeze(-1), u_c, torch.zeros_like(u_c))
                            upd_parts.append(u_c)
                        upd_edges = torch.cat(upd_parts, dim=0)
                    elif grad_on:
                        pre_e = _eval_tc_linear(edges, st_cfg["w_e"])
                        z_l0 = pre_e + proj_s.index_select(0, send_l) + proj_r.index_select(0, recv_l)
                        h1 = F.silu(z_l0)
                        if edge_valid is not None:
                            h1 = torch.where(edge_valid.unsqueeze(-1), h1, torch.zeros_like(h1))
                        h2 = _eval_tc_linear(h1, p_l1, act="silu")
                        raw_e = _eval_tc_linear(h2, p_l2)
                        upd_edges = (
                            F.rms_norm(raw_e, (d,), st_cfg["e_nw"], st_cfg["e_eps"])
                            if st_cfg["e_rms"]
                            else F.layer_norm(raw_e, (d,), st_cfg["e_nw"], st_cfg["e_nb"], st_cfg["e_eps"])
                        )
                    elif (not allow_chunk) or e_count <= self.edge_chunk:
                        pre_e = _eval_tc_linear(edges, st_cfg["w_e"])
                        h1 = factored_bb_l0_silu_op(pre_e, proj_s, proj_r, senders, receivers, act_arg)
                        h2 = _eval_tc_linear(h1, p_l1, act="silu")
                        raw_e = _eval_tc_linear(h2, p_l2)
                        upd_edges = (
                            F.rms_norm(raw_e, (d,), st_cfg["e_nw"], st_cfg["e_eps"])
                            if st_cfg["e_rms"]
                            else F.layer_norm(raw_e, (d,), st_cfg["e_nw"], st_cfg["e_nb"], st_cfg["e_eps"])
                        )
                    else:
                        upd_edges = edges.new_empty((e_count, d), dtype=torch.float32)
                        for c_st in range(0, e_count, self.edge_chunk):
                            c_ed = min(c_st + self.edge_chunk, e_count)
                            pre_e = _eval_tc_linear(edges[c_st:c_ed], st_cfg["w_e"])
                            h1 = factored_bb_l0_silu_op(
                                pre_e, proj_s, proj_r, senders[c_st:c_ed], receivers[c_st:c_ed], empty_act
                            )
                            h2 = _eval_tc_linear(h1, p_l1, act="silu")
                            raw_e = _eval_tc_linear(h2, p_l2)
                            upd_edges[c_st:c_ed] = (
                                F.rms_norm(raw_e, (d,), st_cfg["e_nw"], st_cfg["e_eps"])
                                if st_cfg["e_rms"]
                                else F.layer_norm(raw_e, (d,), st_cfg["e_nw"], st_cfg["e_nb"], st_cfg["e_eps"])
                            )
                else:
                    cat_e = torch.cat((edges, nodes.index_select(0, send_l), nodes.index_select(0, recv_l)), dim=-1)
                    upd_edges = _eval_packed_mlp(
                        cat_e,
                        st_cfg["e_lins"],
                        st_cfg["e_act"],
                        st_cfg["e_rms"],
                        st_cfg["e_nw"],
                        st_cfg["e_nb"],
                        st_cfg["e_eps"],
                    )

                # Accumulate incoming & outgoing edge messages & keep (N, 3*d) node_cat in FP32
                if grad_on:
                    recv_agg = torch.zeros((n_atoms, d), device=nodes.device, dtype=torch.float32).index_add(
                        0, recv_l, upd_edges * recv_attn
                    )
                    send_agg = torch.zeros((n_atoms, d), device=nodes.device, dtype=torch.float32).index_add(
                        0, send_l, upd_edges * send_attn
                    )
                else:
                    recv_agg = torch.zeros((n_atoms, d), device=nodes.device, dtype=torch.float32)
                    send_agg = torch.zeros((n_atoms, d), device=nodes.device, dtype=torch.float32)
                    recv_agg.index_add_(0, recv_l, upd_edges * recv_attn)
                    send_agg.index_add_(0, send_l, upd_edges * send_attn)
                node_cat = torch.cat((nodes, recv_agg, send_agg), dim=-1)
                edges = edges + upd_edges
            else:
                zeros_n = torch.zeros((n_atoms, 2 * d), device=nodes.device, dtype=torch.float32)
                node_cat = torch.cat((nodes, zeros_n), dim=-1)

            upd_nodes = _eval_packed_mlp(
                node_cat,
                st_cfg["n_lins"],
                st_cfg["n_act"],
                st_cfg["n_rms"],
                st_cfg["n_nw"],
                st_cfg["n_nb"],
                st_cfg["n_eps"],
            )
            nodes = nodes + upd_nodes
            if idx >= self.n_stacks - self.num_orb_layers:
                captured.append(nodes.float().detach())

        if edge_valid is not None and e_count > 0:
            edges_out = torch.where(
                edge_valid.unsqueeze(-1), edges.float().detach(), torch.zeros_like(edges, dtype=torch.float32)
            )
        else:
            edges_out = edges.float().detach()

        nodes_f32 = nodes.float()

        # 3. FP32 Charge & Per-Atom Energy Readouts (zero repeat_interleave syncs & 0-ULP Z=0 dummy masking!)
        sizes_f = sizes_gpu.float().clamp_min(1.0)
        if self.has_charges:
            q_x = nodes_f32
            for qi, (qw, qb) in enumerate(self.q_linears):
                q_x = F.linear(q_x, qw, qb)
                if qi + 1 < len(self.q_linears):
                    q_x = _apply_act(q_x, self.q_act)
            if atom_valid is not None:
                q_mask = atom_valid.unsqueeze(-1)
                q_x = torch.where(q_mask, q_x, torch.zeros_like(q_x))
            if self.q_enforce_total:
                if b_mols == 1:
                    mean_q_atom = q_x.sum(dim=0, keepdim=True) / sizes_f[:, None]
                    shift_q_atom = (total_charge.float() / sizes_f)[:, None]
                    q_x = q_x - mean_q_atom + shift_q_atom
                else:
                    sys_q = torch.zeros((b_mols, 1), device=nodes_f32.device, dtype=torch.float32).index_add(
                        0, node_owner, q_x
                    )
                    mean_q = sys_q / sizes_f[:, None]
                    shift_q = (total_charge.float() / sizes_f)[:, None]
                    q_x = q_x - mean_q.index_select(0, node_owner) + shift_q.index_select(0, node_owner)
                if atom_valid is not None:
                    q_x = torch.where(atom_valid.unsqueeze(-1), q_x, torch.zeros_like(q_x))
            q_lat = q_x * self.q_scale
            e_in = torch.cat((nodes_f32, q_lat), dim=-1)
            charges = q_lat.reshape(-1)
        else:
            e_in = nodes_f32
            charges = torch.zeros(n_atoms, device=nodes_f32.device, dtype=torch.float32)

        e_x = e_in
        for ei, (ew, eb) in enumerate(self.e_linears):
            e_x = F.linear(e_x, ew, eb)
            if ei + 1 < len(self.e_linears):
                e_x = _apply_act(e_x, self.e_act)
        per_atom_e = e_x.squeeze(-1) * self.e_std + self.e_mean
        if atom_valid is not None:
            per_atom_e = torch.where(atom_valid, per_atom_e, torch.zeros_like(per_atom_e))

        return captured, edges_out, charges, per_atom_e


# ==============================================================================
# PART 2: FUSED & CHUNKED PURE-CARTESIAN V2 HEAD INFERENCE
# ==============================================================================


@triton.jit
def _equiv_decompose_kernel(
    H_ptr,
    DECOMP_ptr,
    N_ATOMS,
    C_IN: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-read O(3) decomposition packing `(X [9N], P [3N], A3 [3N], TR [N])` into `(16N, C_IN)`."""
    i = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    if i >= N_ATOMS:
        return
    cs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    cmask = cs < C_IN
    n_tot = N_ATOMS.to(tl.int64)

    hb = i * 12 * C_IN + cs
    x0 = tl.load(H_ptr + hb + 0 * C_IN, mask=cmask, other=0.0).to(tl.float32)
    x1 = tl.load(H_ptr + hb + 1 * C_IN, mask=cmask, other=0.0).to(tl.float32)
    x2 = tl.load(H_ptr + hb + 2 * C_IN, mask=cmask, other=0.0).to(tl.float32)
    x3 = tl.load(H_ptr + hb + 3 * C_IN, mask=cmask, other=0.0).to(tl.float32)
    x4 = tl.load(H_ptr + hb + 4 * C_IN, mask=cmask, other=0.0).to(tl.float32)
    x5 = tl.load(H_ptr + hb + 5 * C_IN, mask=cmask, other=0.0).to(tl.float32)
    x6 = tl.load(H_ptr + hb + 6 * C_IN, mask=cmask, other=0.0).to(tl.float32)
    x7 = tl.load(H_ptr + hb + 7 * C_IN, mask=cmask, other=0.0).to(tl.float32)
    x8 = tl.load(H_ptr + hb + 8 * C_IN, mask=cmask, other=0.0).to(tl.float32)
    p0 = tl.load(H_ptr + hb + 9 * C_IN, mask=cmask, other=0.0).to(tl.float32)
    p1 = tl.load(H_ptr + hb + 10 * C_IN, mask=cmask, other=0.0).to(tl.float32)
    p2 = tl.load(H_ptr + hb + 11 * C_IN, mask=cmask, other=0.0).to(tl.float32)

    xb = (i * 9) * C_IN + cs
    tl.store(DECOMP_ptr + xb + 0 * C_IN, x0, mask=cmask)
    tl.store(DECOMP_ptr + xb + 1 * C_IN, x1, mask=cmask)
    tl.store(DECOMP_ptr + xb + 2 * C_IN, x2, mask=cmask)
    tl.store(DECOMP_ptr + xb + 3 * C_IN, x3, mask=cmask)
    tl.store(DECOMP_ptr + xb + 4 * C_IN, x4, mask=cmask)
    tl.store(DECOMP_ptr + xb + 5 * C_IN, x5, mask=cmask)
    tl.store(DECOMP_ptr + xb + 6 * C_IN, x6, mask=cmask)
    tl.store(DECOMP_ptr + xb + 7 * C_IN, x7, mask=cmask)
    tl.store(DECOMP_ptr + xb + 8 * C_IN, x8, mask=cmask)

    pb = (9 * n_tot + i * 3) * C_IN + cs
    tl.store(DECOMP_ptr + pb + 0 * C_IN, p0, mask=cmask)
    tl.store(DECOMP_ptr + pb + 1 * C_IN, p1, mask=cmask)
    tl.store(DECOMP_ptr + pb + 2 * C_IN, p2, mask=cmask)

    ab = (12 * n_tot + i * 3) * C_IN + cs
    tl.store(DECOMP_ptr + ab + 0 * C_IN, 0.5 * (x1 - x3), mask=cmask)
    tl.store(DECOMP_ptr + ab + 1 * C_IN, 0.5 * (x2 - x6), mask=cmask)
    tl.store(DECOMP_ptr + ab + 2 * C_IN, 0.5 * (x5 - x7), mask=cmask)

    tb = (15 * n_tot + i) * C_IN + cs
    tl.store(DECOMP_ptr + tb, (x0 + x4 + x8) * 0.3333333333333333, mask=cmask)


@triton.jit
def _fused_equiv_4way_gemm_kernel(
    DECOMP_ptr,
    WH_ALL_ptr,
    WL_ALL_ptr,
    SW_ALL_ptr,
    Y_ALL_ptr,
    N_ATOMS,
    N_OUT,
    K_IN,
    T0,
    T01,
    T012,
    TOTAL_M_TILES,
    IS_OZAKI2: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """4-way grouped Tensor-Core GEMM executing `(W2, Wp, W1_diff, W0_diff)` concurrently in 1 launch."""
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N_OUT, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(TOTAL_M_TILES - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    n_tot = N_ATOMS.to(tl.int64)
    if pid_m < T0:
        part = 0
        local_tile = pid_m
        row_start = tl.zeros((), dtype=tl.int64)
        m_lim = 9 * n_tot
    elif pid_m < T01:
        part = 1
        local_tile = pid_m - T0
        row_start = 9 * n_tot
        m_lim = 3 * n_tot
    elif pid_m < T012:
        part = 2
        local_tile = pid_m - T01
        row_start = 12 * n_tot
        m_lim = 3 * n_tot
    else:
        part = 3
        local_tile = pid_m - T012
        row_start = 15 * n_tot
        m_lim = n_tot

    offs_m = (local_tile * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    m_mask = offs_m < m_lim
    n_mask = offs_n < N_OUT

    part64 = part.to(tl.int64)
    w_part_stride = part64 * (K_IN * N_OUT)
    x_row_base = DECOMP_ptr + (row_start + offs_m)[:, None] * K_IN

    if IS_OZAKI2:
        acc_hi = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_lo = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        wh_base = WH_ALL_ptr + w_part_stride
        wl_base = WL_ALL_ptr + w_part_stride
        for k0 in range(0, K_IN, BLOCK_K):
            offs_k = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
            w_offs = offs_k[:, None] * N_OUT + offs_n[None, :]
            if EVEN_K:
                x = tl.load(x_row_base + offs_k[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
                wh = tl.load(wh_base + w_offs, mask=n_mask[None, :], other=0.0)
                wl = tl.load(wl_base + w_offs, mask=n_mask[None, :], other=0.0)
            else:
                k_mask = offs_k < K_IN
                x = tl.load(x_row_base + offs_k[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
                wm = k_mask[:, None] & n_mask[None, :]
                wh = tl.load(wh_base + w_offs, mask=wm, other=0.0)
                wl = tl.load(wl_base + w_offs, mask=wm, other=0.0)
            xs = x * 2.0
            xh = xs.to(tl.float16)
            xl = ((xs - xh.to(tl.float32)) * 2048.0).to(tl.float16)
            acc_hi = tl.dot(xh, wh, acc_hi)
            acc_lo = tl.dot(xl, wh, acc_lo)
            acc_lo = tl.dot(xh, wl, acc_lo)
        sw = tl.load(SW_ALL_ptr + part64 * N_OUT + offs_n, mask=n_mask, other=1.0).to(tl.float32)
        acc = (acc_hi + acc_lo * (1.0 / 2048.0)) * (0.5 * sw[None, :])
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        w_base = WH_ALL_ptr + w_part_stride
        for k0 in range(0, K_IN, BLOCK_K):
            offs_k = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
            w_offs = offs_k[:, None] * N_OUT + offs_n[None, :]
            if EVEN_K:
                x = tl.load(x_row_base + offs_k[None, :], mask=m_mask[:, None], other=0.0)
                w = tl.load(w_base + w_offs, mask=n_mask[None, :], other=0.0)
            else:
                k_mask = offs_k < K_IN
                x = tl.load(x_row_base + offs_k[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                w = tl.load(w_base + w_offs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
            x_lp = x.to(WH_ALL_ptr.dtype.element_ty)
            acc = tl.dot(x_lp, w, acc)
        sw = tl.load(SW_ALL_ptr + part64 * N_OUT + offs_n, mask=n_mask, other=1.0).to(tl.float32)
        acc = acc * sw[None, :]

    y_offs = (row_start + offs_m)[:, None] * N_OUT + offs_n[None, :]
    tl.store(Y_ALL_ptr + y_offs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _equiv_recombine_kernel(
    Y_ALL_ptr,
    RES_ptr,
    OUT_ptr,
    N_ATOMS,
    N_OUT: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-pass O(3) recombination `(base [9N], p_out [3N], da [3N], ds [N]) -> (N, 12, N_OUT)`."""
    i = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    if i >= N_ATOMS:
        return
    ns = c_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    nmask = ns < N_OUT
    n_tot = N_ATOMS.to(tl.int64)

    bb = (i * 9) * N_OUT + ns
    b0 = tl.load(Y_ALL_ptr + bb + 0 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
    b1 = tl.load(Y_ALL_ptr + bb + 1 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
    b2 = tl.load(Y_ALL_ptr + bb + 2 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
    b3 = tl.load(Y_ALL_ptr + bb + 3 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
    b4 = tl.load(Y_ALL_ptr + bb + 4 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
    b5 = tl.load(Y_ALL_ptr + bb + 5 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
    b6 = tl.load(Y_ALL_ptr + bb + 6 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
    b7 = tl.load(Y_ALL_ptr + bb + 7 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
    b8 = tl.load(Y_ALL_ptr + bb + 8 * N_OUT, mask=nmask, other=0.0).to(tl.float32)

    pb = (9 * n_tot + i * 3) * N_OUT + ns
    p0 = tl.load(Y_ALL_ptr + pb + 0 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
    p1 = tl.load(Y_ALL_ptr + pb + 1 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
    p2 = tl.load(Y_ALL_ptr + pb + 2 * N_OUT, mask=nmask, other=0.0).to(tl.float32)

    ab = (12 * n_tot + i * 3) * N_OUT + ns
    da0 = tl.load(Y_ALL_ptr + ab + 0 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
    da1 = tl.load(Y_ALL_ptr + ab + 1 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
    da2 = tl.load(Y_ALL_ptr + ab + 2 * N_OUT, mask=nmask, other=0.0).to(tl.float32)

    ds = tl.load(Y_ALL_ptr + (15 * n_tot + i) * N_OUT + ns, mask=nmask, other=0.0).to(tl.float32)

    c0 = b0 + ds
    c1 = b1 + da0
    c2 = b2 + da1
    c3 = b3 - da0
    c4 = b4 + ds
    c5 = b5 + da2
    c6 = b6 - da1
    c7 = b7 - da2
    c8 = b8 + ds
    c9 = p0
    c10 = p1
    c11 = p2

    ob = i * 12 * N_OUT + ns
    if HAS_RESIDUAL:
        c0 += tl.load(RES_ptr + ob + 0 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
        c1 += tl.load(RES_ptr + ob + 1 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
        c2 += tl.load(RES_ptr + ob + 2 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
        c3 += tl.load(RES_ptr + ob + 3 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
        c4 += tl.load(RES_ptr + ob + 4 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
        c5 += tl.load(RES_ptr + ob + 5 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
        c6 += tl.load(RES_ptr + ob + 6 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
        c7 += tl.load(RES_ptr + ob + 7 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
        c8 += tl.load(RES_ptr + ob + 8 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
        c9 += tl.load(RES_ptr + ob + 9 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
        c10 += tl.load(RES_ptr + ob + 10 * N_OUT, mask=nmask, other=0.0).to(tl.float32)
        c11 += tl.load(RES_ptr + ob + 11 * N_OUT, mask=nmask, other=0.0).to(tl.float32)

    tl.store(OUT_ptr + ob + 0 * N_OUT, c0, mask=nmask)
    tl.store(OUT_ptr + ob + 1 * N_OUT, c1, mask=nmask)
    tl.store(OUT_ptr + ob + 2 * N_OUT, c2, mask=nmask)
    tl.store(OUT_ptr + ob + 3 * N_OUT, c3, mask=nmask)
    tl.store(OUT_ptr + ob + 4 * N_OUT, c4, mask=nmask)
    tl.store(OUT_ptr + ob + 5 * N_OUT, c5, mask=nmask)
    tl.store(OUT_ptr + ob + 6 * N_OUT, c6, mask=nmask)
    tl.store(OUT_ptr + ob + 7 * N_OUT, c7, mask=nmask)
    tl.store(OUT_ptr + ob + 8 * N_OUT, c8, mask=nmask)
    tl.store(OUT_ptr + ob + 9 * N_OUT, c9, mask=nmask)
    tl.store(OUT_ptr + ob + 10 * N_OUT, c10, mask=nmask)
    tl.store(OUT_ptr + ob + 11 * N_OUT, c11, mask=nmask)


@torch.library.custom_op("hip_orb::fused_equiv_linear", mutates_args=())
def fused_equiv_linear_op(
    h: torch.Tensor,
    wh_all: torch.Tensor,
    wl_all: torch.Tensor,
    sw_all: torch.Tensor,
    residual: torch.Tensor,
    is_ozaki2: bool,
    has_residual: bool,
) -> torch.Tensor:
    n = int(h.shape[0])
    c_in = int(h.shape[2])
    n_out = int(wh_all.shape[2])
    if n == 0:
        if has_residual:
            return residual.float().clone()
        return h.new_empty((0, 12, n_out), dtype=torch.float32)

    if HAS_TRITON and h.is_cuda and c_in >= 16 and n_out >= 16:
        hc = h if h.is_contiguous() else h.contiguous()
        rc = residual.contiguous() if (has_residual and not residual.is_contiguous()) else residual
        decomp = torch.empty((16 * n, c_in), device=hc.device, dtype=torch.float32)
        bc_in = 256 if c_in >= 256 else (128 if c_in >= 128 else 64)
        _equiv_decompose_kernel[(n, triton.cdiv(c_in, bc_in))](
            hc, decomp, n, C_IN=c_in, BLOCK_C=bc_in, num_warps=4 if bc_in <= 128 else 8
        )

        arch = get_gpu_arch(hc.device)
        bm, bn, bk, stages, warps, group_m = _select_gemm_tile_config(
            arch, 2 * n, n_out, c_in, is_ozaki2=is_ozaki2
        )
        t0 = triton.cdiv(9 * n, bm)
        t1 = triton.cdiv(3 * n, bm)
        t2 = triton.cdiv(3 * n, bm)
        t3 = triton.cdiv(n, bm)
        t01 = t0 + t1
        t012 = t01 + t2
        t_tot = t012 + t3
        y_all = torch.empty((16 * n, n_out), device=hc.device, dtype=torch.float32)
        _fused_equiv_4way_gemm_kernel[(t_tot * triton.cdiv(n_out, bn),)](
            decomp,
            wh_all,
            wl_all if is_ozaki2 else wh_all,
            sw_all,
            y_all,
            n,
            n_out,
            c_in,
            t0,
            t01,
            t012,
            t_tot,
            IS_OZAKI2=is_ozaki2,
            EVEN_K=(c_in % bk == 0),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=group_m,
            num_warps=warps,
            num_stages=stages,
        )

        out = torch.empty((n, 12, n_out), device=hc.device, dtype=torch.float32)
        bc_out = 256 if n_out >= 256 else (128 if n_out >= 128 else 64)
        _equiv_recombine_kernel[(n, triton.cdiv(n_out, bc_out))](
            y_all,
            rc if has_residual else hc,
            out,
            n,
            N_OUT=n_out,
            HAS_RESIDUAL=has_residual,
            BLOCK_C=bc_out,
            num_warps=4 if bc_out <= 128 else 8,
        )
        return out

    # CPU / non-Triton fallback with exact mathematical parity
    hf = h.float()
    x = hf[:, :9, :].reshape(9 * n, c_in)
    p = hf[:, 9:12, :].reshape(3 * n, c_in)
    a3 = torch.stack(
        (
            0.5 * (hf[:, 1, :] - hf[:, 3, :]),
            0.5 * (hf[:, 2, :] - hf[:, 6, :]),
            0.5 * (hf[:, 5, :] - hf[:, 7, :]),
        ),
        dim=1,
    ).reshape(3 * n, c_in)
    tr = ((hf[:, 0, :] + hf[:, 4, :] + hf[:, 8, :]) * (1.0 / 3.0)).reshape(n, c_in)
    parts_in = (x, p, a3, tr)
    outs = []
    empty_f32 = h.new_empty((0,), dtype=torch.float32)
    for idx, inp in enumerate(parts_in):
        if is_ozaki2:
            outs.append(
                fused_ozaki2_linear_op(
                    inp, wh_all[idx], wl_all[idx], sw_all[idx],
                    empty_f32, empty_f32, empty_f32, False, False, False, 0,
                )
            )
        else:
            outs.append(
                fused_rescaled_linear_op(
                    inp, wh_all[idx], sw_all[idx],
                    empty_f32, empty_f32, empty_f32, False, False, False, 0,
                )
            )
    base = outs[0].reshape(n, 9, n_out)
    p_out = outs[1].reshape(n, 3, n_out)
    da = outs[2].reshape(n, 3, n_out)
    ds = outs[3].reshape(n, 1, n_out)
    out = torch.cat(
        (
            base[:, 0:1, :] + ds,
            base[:, 1:2, :] + da[:, 0:1, :],
            base[:, 2:3, :] + da[:, 1:2, :],
            base[:, 3:4, :] - da[:, 0:1, :],
            base[:, 4:5, :] + ds,
            base[:, 5:6, :] + da[:, 2:3, :],
            base[:, 6:7, :] - da[:, 1:2, :],
            base[:, 7:8, :] - da[:, 2:3, :],
            base[:, 8:9, :] + ds,
            p_out,
        ),
        dim=1,
    )
    if has_residual:
        out = out + residual.float()
    return out


@fused_equiv_linear_op.register_fake
def _(h, wh_all, wl_all, sw_all, residual, is_ozaki2, has_residual):
    return h.new_empty((h.shape[0], 12, wh_all.shape[2]), dtype=torch.float32)


@triton.jit
def _fused_equiv_4way_fp8_gemm_kernel(
    DECOMP_ptr,
    W0_ALL_ptr,
    W1_ALL_ptr,
    W2_ALL_ptr,
    SW_ALL_ptr,
    Y_ALL_ptr,
    N_ATOMS,
    N_OUT,
    K_IN,
    T0,
    T01,
    T012,
    TOTAL_M_TILES,
    N_SPLITS: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """4-way grouped native `FP8` (`e4m3fn`) Ozaki-2/3 Tensor-Core GEMM for `(W2, Wp, W1_diff, W0_diff)`."""
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N_OUT, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(TOTAL_M_TILES - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    n_tot = N_ATOMS.to(tl.int64)
    if pid_m < T0:
        part = 0
        local_tile = pid_m
        row_start = tl.zeros((), dtype=tl.int64)
        m_lim = 9 * n_tot
    elif pid_m < T01:
        part = 1
        local_tile = pid_m - T0
        row_start = 9 * n_tot
        m_lim = 3 * n_tot
    elif pid_m < T012:
        part = 2
        local_tile = pid_m - T01
        row_start = 12 * n_tot
        m_lim = 3 * n_tot
    else:
        part = 3
        local_tile = pid_m - T012
        row_start = 15 * n_tot
        m_lim = n_tot

    offs_m = (local_tile * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    m_mask = offs_m < m_lim
    n_mask = offs_n < N_OUT

    global_rows = row_start + offs_m
    part64 = part.to(tl.int64)
    w_part_stride = part64 * (N_OUT * K_IN)
    w0_base = W0_ALL_ptr + w_part_stride
    w1_base = W1_ALL_ptr + w_part_stride
    w2_base = W2_ALL_ptr + w_part_stride
    x_row_base = DECOMP_ptr + global_rows[:, None] * K_IN
    w_row_base = offs_n[:, None] * K_IN

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K_IN, BLOCK_K):
        offs_k = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
        w_offs = w_row_base + offs_k[None, :]
        if EVEN_K:
            x = tl.load(x_row_base + offs_k[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
            w0 = tl.trans(tl.load(w0_base + w_offs, mask=n_mask[:, None], other=0.0))
            w1 = tl.trans(tl.load(w1_base + w_offs, mask=n_mask[:, None], other=0.0))
        else:
            k_mask = offs_k < K_IN
            x = tl.load(x_row_base + offs_k[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
            wm = n_mask[:, None] & k_mask[None, :]
            w0 = tl.trans(tl.load(w0_base + w_offs, mask=wm, other=0.0))
            w1 = tl.trans(tl.load(w1_base + w_offs, mask=wm, other=0.0))

        rmax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-20)
        p2 = (rmax.to(tl.int32, bitcast=True) & 0x7F800000).to(tl.float32, bitcast=True)
        inv_sx = 64.0 / p2
        sx = p2 * (1.0 / 64.0)

        xs = x * inv_sx[:, None]
        x0 = xs.to(tl.float8e4nv)
        r1 = (xs - x0.to(tl.float32)) * 32.0
        x1 = r1.to(tl.float8e4nv)
        t0 = tl.dot(x0, w0)
        t1 = tl.dot(x0, w1) + tl.dot(x1, w0)
        if N_SPLITS == 3:
            if EVEN_K:
                w2 = tl.trans(tl.load(w2_base + w_offs, mask=n_mask[:, None], other=0.0))
            else:
                k_mask = offs_k < K_IN
                w2 = tl.trans(tl.load(w2_base + w_offs, mask=n_mask[:, None] & k_mask[None, :], other=0.0))
            r2 = (r1 - x1.to(tl.float32)) * 32.0
            x2 = r2.to(tl.float8e4nv)
            t2 = tl.dot(x0, w2) + tl.dot(x1, w1) + tl.dot(x2, w0)
            acc += (t0 + t1 * (1.0 / 32.0) + t2 * (1.0 / 1024.0)) * sx[:, None]
        else:
            acc += (t0 + t1 * (1.0 / 32.0)) * sx[:, None]

    sw = tl.load(SW_ALL_ptr + part64 * N_OUT + offs_n, mask=n_mask, other=1.0).to(tl.float32) * (1.0 / 128.0)
    acc = acc * sw[None, :]

    y_offs = global_rows[:, None] * N_OUT + offs_n[None, :]
    tl.store(Y_ALL_ptr + y_offs, acc, mask=m_mask[:, None] & n_mask[None, :])


@torch.library.custom_op("hip_orb::fused_equiv_fp8_linear", mutates_args=())
def fused_equiv_fp8_linear_op(
    h: torch.Tensor,
    w0_all: torch.Tensor,
    w1_all: torch.Tensor,
    w2_all: torch.Tensor,
    sw_all: torch.Tensor,
    residual: torch.Tensor,
    n_splits: int,
    has_residual: bool,
) -> torch.Tensor:
    n = int(h.shape[0])
    c_in = int(h.shape[2])
    n_out = int(w0_all.shape[1])
    if n == 0:
        if has_residual:
            return residual.float().clone()
        return h.new_empty((0, 12, n_out), dtype=torch.float32)

    if HAS_TRITON and h.is_cuda and supports_native_fp8(h.device) and c_in >= 16 and n_out >= 16:
        hc = h if h.is_contiguous() else h.contiguous()
        rc = residual.contiguous() if (has_residual and not residual.is_contiguous()) else residual
        decomp = torch.empty((16 * n, c_in), device=hc.device, dtype=torch.float32)
        bc_in = 256 if c_in >= 256 else (128 if c_in >= 128 else 64)
        _equiv_decompose_kernel[(n, triton.cdiv(c_in, bc_in))](
            hc, decomp, n, C_IN=c_in, BLOCK_C=bc_in, num_warps=4 if bc_in <= 128 else 8
        )

        arch = get_gpu_arch(hc.device)
        bm, bn, bk, stages, warps, group_m = _select_gemm_tile_config(
            arch, 2 * n, n_out, c_in, is_ozaki2=True, is_fp8=True
        )
        t0 = triton.cdiv(9 * n, bm)
        t1 = triton.cdiv(3 * n, bm)
        t2 = triton.cdiv(3 * n, bm)
        t3 = triton.cdiv(n, bm)
        t01 = t0 + t1
        t012 = t01 + t2
        t_tot = t012 + t3
        y_all = torch.empty((16 * n, n_out), device=hc.device, dtype=torch.float32)
        _fused_equiv_4way_fp8_gemm_kernel[(t_tot * triton.cdiv(n_out, bn),)](
            decomp,
            w0_all,
            w1_all,
            w2_all if n_splits == 3 else w0_all,
            sw_all,
            y_all,
            n,
            n_out,
            c_in,
            t0,
            t01,
            t012,
            t_tot,
            N_SPLITS=int(n_splits),
            EVEN_K=(c_in % bk == 0),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=group_m,
            num_warps=warps,
            num_stages=stages,
        )

        out = torch.empty((n, 12, n_out), device=hc.device, dtype=torch.float32)
        bc_out = 256 if n_out >= 256 else (128 if n_out >= 128 else 64)
        _equiv_recombine_kernel[(n, triton.cdiv(n_out, bc_out))](
            y_all,
            rc if has_residual else hc,
            out,
            n,
            N_OUT=n_out,
            HAS_RESIDUAL=has_residual,
            BLOCK_C=bc_out,
            num_warps=4 if bc_out <= 128 else 8,
        )
        return out

    hf = h.float()
    x = hf[:, :9, :].reshape(9 * n, c_in)
    p = hf[:, 9:12, :].reshape(3 * n, c_in)
    a3 = torch.stack(
        (
            0.5 * (hf[:, 1, :] - hf[:, 3, :]),
            0.5 * (hf[:, 2, :] - hf[:, 6, :]),
            0.5 * (hf[:, 5, :] - hf[:, 7, :]),
        ),
        dim=1,
    ).reshape(3 * n, c_in)
    tr = ((hf[:, 0, :] + hf[:, 4, :] + hf[:, 8, :]) * (1.0 / 3.0)).reshape(n, c_in)
    outs = []
    empty_f32 = h.new_empty((0,), dtype=torch.float32)
    for idx, inp in enumerate((x, p, a3, tr)):
        outs.append(
            fused_fp8_ozaki_linear_op(
                inp,
                w0_all[idx],
                w1_all[idx],
                w2_all[idx],
                sw_all[idx],
                empty_f32,
                empty_f32,
                empty_f32,
                int(n_splits),
                False,
                False,
                False,
                0,
            )
        )
    base = outs[0].reshape(n, 9, n_out)
    p_out = outs[1].reshape(n, 3, n_out)
    da = outs[2].reshape(n, 3, n_out)
    ds = outs[3].reshape(n, 1, n_out)
    out = torch.cat(
        (
            base[:, 0:1, :] + ds,
            base[:, 1:2, :] + da[:, 0:1, :],
            base[:, 2:3, :] + da[:, 1:2, :],
            base[:, 3:4, :] - da[:, 0:1, :],
            base[:, 4:5, :] + ds,
            base[:, 5:6, :] + da[:, 2:3, :],
            base[:, 6:7, :] - da[:, 1:2, :],
            base[:, 7:8, :] - da[:, 2:3, :],
            base[:, 8:9, :] + ds,
            p_out,
        ),
        dim=1,
    )
    if has_residual:
        out = out + residual.float()
    return out


@fused_equiv_fp8_linear_op.register_fake
def _(h, w0_all, w1_all, w2_all, sw_all, residual, n_splits, has_residual):
    return h.new_empty((h.shape[0], 12, w0_all.shape[1]), dtype=torch.float32)


def _pack_equiv_linears(
    lins: list[nn.Module],
    lin_mode: str,
    device: torch.device,
) -> dict[str, Any]:
    """Stack k CartesianEquivariantLinear modules sharing the same input into 1 grouped 4-way Tensor-Core pack."""
    w2 = torch.cat([m.w2.weight.detach() for m in lins], dim=0)
    wp = torch.cat([m.wp.weight.detach() for m in lins], dim=0)
    w1 = torch.cat([m.w1_diff.weight.detach() for m in lins], dim=0)
    w0 = torch.cat([m.w0_diff.weight.detach() for m in lins], dim=0)

    p_w2 = _pack_tc_linear(w2, None, lin_mode, device=device)
    p_wp = _pack_tc_linear(wp, None, lin_mode, device=device)
    p_w1 = _pack_tc_linear(w1, None, lin_mode, device=device)
    p_w0 = _pack_tc_linear(w0, None, lin_mode, device=device)
    empty_f32 = torch.empty((0,), device=device, dtype=torch.float32)
    actual_mode = p_w2["mode"]

    if actual_mode == "fp32":
        return {"mode": "fp32", "w2": p_w2, "wp": p_wp, "w1": p_w1, "w0": p_w0, "empty": empty_f32}

    sub_packs = (p_w2, p_wp, p_w1, p_w0)
    sw_all = torch.stack([sp["s_w"] for sp in sub_packs], dim=0).contiguous()
    if actual_mode in ("fp8_ozaki3", "fp8_ozaki2"):
        return {
            "mode": actual_mode,
            "n_splits": int(p_w2["n_splits"]),
            "w0_all": torch.stack([sp["w0"] for sp in sub_packs], dim=0).contiguous(),
            "w1_all": torch.stack([sp["w1"] for sp in sub_packs], dim=0).contiguous(),
            "w2_all": torch.stack([sp["w2"] for sp in sub_packs], dim=0).contiguous(),
            "sw_all": sw_all,
            "empty": empty_f32,
        }
    if actual_mode == "fp16_ozaki2":
        wh_all = torch.stack([sp["w_hi_t"] for sp in sub_packs], dim=0).contiguous()
        wl_all = torch.stack([sp["w_lo_t"] for sp in sub_packs], dim=0).contiguous()
        return {
            "mode": "fp16_ozaki2",
            "wh_all": wh_all,
            "wl_all": wl_all,
            "sw_all": sw_all,
            "empty": empty_f32,
        }

    w_all = torch.stack([sp["w_t"] for sp in sub_packs], dim=0).contiguous()
    return {
        "mode": actual_mode,
        "wh_all": w_all,
        "wl_all": empty_f32,
        "sw_all": sw_all,
        "empty": empty_f32,
    }


def _eval_packed_equiv_linear(
    h: torch.Tensor,
    equiv_pack: dict[str, Any],
    *,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate k merged CartesianEquivariantLinear projections on (N, 12, C_in) -> (N, 12, k * C_out) in FP32."""
    mode = equiv_pack["mode"]
    if mode in ("fp8_ozaki3", "fp8_ozaki2"):
        has_res = residual is not None
        res_arg = residual if has_res else equiv_pack["empty"]
        return fused_equiv_fp8_linear_op(
            h,
            equiv_pack["w0_all"],
            equiv_pack["w1_all"],
            equiv_pack["w2_all"],
            equiv_pack["sw_all"],
            res_arg,
            equiv_pack["n_splits"],
            has_res,
        )
    if mode != "fp32":
        has_res = residual is not None
        res_arg = residual if has_res else equiv_pack["empty"]
        return fused_equiv_linear_op(
            h,
            equiv_pack["wh_all"],
            equiv_pack["wl_all"],
            equiv_pack["sw_all"],
            res_arg,
            mode == "fp16_ozaki2",
            has_res,
        )

    hf = h if h.dtype == torch.float32 else h.float()
    x = hf[:, :9, :]
    p = hf[:, 9:12, :]
    a3 = torch.stack(
        (
            0.5 * (x[:, 1, :] - x[:, 3, :]),
            0.5 * (x[:, 2, :] - x[:, 6, :]),
            0.5 * (x[:, 5, :] - x[:, 7, :]),
        ),
        dim=1,
    )
    tr = ((x[:, 0, :] + x[:, 4, :] + x[:, 8, :]) * (1.0 / 3.0)).unsqueeze(1)
    base = _eval_tc_linear(x, equiv_pack["w2"])
    p_out = _eval_tc_linear(p, equiv_pack["wp"])
    da = _eval_tc_linear(a3, equiv_pack["w1"])
    ds = _eval_tc_linear(tr, equiv_pack["w0"])
    out = torch.cat(
        (
            base[:, 0:1, :] + ds,
            base[:, 1:2, :] + da[:, 0:1, :],
            base[:, 2:3, :] + da[:, 1:2, :],
            base[:, 3:4, :] - da[:, 0:1, :],
            base[:, 4:5, :] + ds,
            base[:, 5:6, :] + da[:, 2:3, :],
            base[:, 6:7, :] - da[:, 1:2, :],
            base[:, 7:8, :] - da[:, 2:3, :],
            base[:, 8:9, :] + ds,
            p_out,
        ),
        dim=1,
    )
    if residual is not None:
        out = out + residual.float()
    return out


def _fast_decompose_3x3_and_p(h: torch.Tensor):
    x = h[:, :9, :]
    p = h[:, 9:12, :]
    s = (x[:, 0:1, :] + x[:, 4:5, :] + x[:, 8:9, :]) * (1.0 / 3.0)
    xt = x.reshape(-1, 3, 3, x.shape[-1]).transpose(1, 2).reshape_as(x)
    a_mat = 0.5 * (x - xt)
    s_mat = 0.5 * (x + xt)
    s_trless = torch.cat(
        (
            s_mat[:, 0:1, :] - s,
            s_mat[:, 1:4, :],
            s_mat[:, 4:5, :] - s,
            s_mat[:, 5:8, :],
            s_mat[:, 8:9, :] - s,
        ),
        dim=1,
    )
    return s, a_mat, s_trless, p


def _fast_equiv_rms_norm(
    h: torch.Tensor,
    g0: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    gp: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused O(3)-equivariant RMSNorm returning normalized h (in `out_dtype`) AND its FP32 decomposed components."""
    hf = h.float()
    target_dt = out_dtype if out_dtype is not None else h.dtype
    s, a_mat, s_mat, p = _fast_decompose_3x3_and_p(hf)
    rms0 = s.square().mean(dim=-1, keepdim=True).add(eps).rsqrt()
    rms1 = a_mat.square().sum(dim=1, keepdim=True).mean(dim=-1, keepdim=True).add(eps).rsqrt()
    rms2 = s_mat.square().sum(dim=1, keepdim=True).mean(dim=-1, keepdim=True).add(eps).rsqrt()
    rmsp = p.square().sum(dim=1, keepdim=True).mean(dim=-1, keepdim=True).add(eps).rsqrt()

    s_n = s * (rms0 * g0)
    a_n = a_mat * (rms1 * g1)
    sm_n = s_mat * (rms2 * g2)
    p_n = p * (rmsp * gp)
    x_out = a_n + sm_n
    hn32 = torch.cat(
        (
            x_out[:, 0:1, :] + s_n,
            x_out[:, 1:4, :],
            x_out[:, 4:5, :] + s_n,
            x_out[:, 5:8, :],
            x_out[:, 8:9, :] + s_n,
            p_n,
        ),
        dim=1,
    )
    return hn32.to(target_dt), s_n, a_n, sm_n, p_n


class FusedCartesianHeadInference(nn.Module):
    """Fused, factored, chunk-capable & CUDA-Graph-ready inference wrapper for CartesianTensorHIPHead (V2)."""

    def __init__(
        self,
        head: nn.Module,
        *,
        head_dtype: str | torch.dtype = "bf16",
        msg_lin_mode: str | None = None,
        ro_lin_mode: str | None = None,
        max_num_neighbors: int = 120,
        readout_pair_chunk: int = 65_536,
        msg_edge_chunk: int = 262_144,
        cf_mol_budget: int = 4_000_000,
        dynamic_atom_budget: int = 1400,
    ):
        super().__init__()
        if int(getattr(head, "readout_version", 1)) != 2:
            raise ValueError("FusedCartesianHeadInference requires Pure-Cartesian Readout V2")
        if bool(getattr(head, "born_huang_basis", False)) or bool(getattr(head, "charge_response_v2", False)):
            raise ValueError("FusedCartesianHeadInference targets standard V2; use eager head for V3 Born-Huang")

        device = next(head.parameters()).device
        self.head = head
        self.dtype = _resolve_dtype(head_dtype)
        _, auto_msg, auto_ro = _resolve_linear_modes("fp32", head_dtype, "auto", device=device)
        self.msg_lin_mode = msg_lin_mode if msg_lin_mode is not None else auto_msg
        self.ro_lin_mode = ro_lin_mode if ro_lin_mode is not None else auto_ro
        self.max_num_neighbors = int(max_num_neighbors)
        self.channels = int(head.channels)
        self.num_layers = int(head.num_layers)
        self.msg_cutoff = float(head.msg_cutoff)
        self.readout_cutoff = float(head.readout_cutoff)
        self.decay_scale = float(head.decay_scale)
        self.charge_flux_cutoff = float(head.charge_flux_cutoff)
        self.use_charge_flux = bool(head.use_charge_flux)
        self.use_zbl = bool(head.use_zbl)
        self.readout_pair_chunk = int(readout_pair_chunk)
        self.msg_edge_chunk = int(msg_edge_chunk)
        self.cf_mol_budget = int(cf_mol_budget)
        self.dynamic_atom_budget = int(dynamic_atom_budget)
        c = self.channels

        # Pre-pack message passing blocks:
        #   - Merged (src_lin, dst_lin) -> 2*C
        #   - Factored edge_mlp: RMSNorm(D_cond + 2*C) + Linear(D_cond + 2*C, 3*C) + SiLU + Linear(3*C, 8*C)
        #   - Merged FFN (lin_u, lin_w, lin_skip) -> 3*C
        self.msg_cond_dim = int(head.msg_radial.out_dim + 64 * 4 + 5)
        self.gate_inv_dim = 1.0 / float(self.msg_cond_dim + 2 * c)

        ec_ws_f32 = []
        self.block_packs: list[dict[str, Any]] = []
        for blk in head.blocks:
            rn = blk.edge_mlp[0]
            l0 = blk.edge_mlp[1]
            l1 = blk.edge_mlp[3]
            gamma = rn.weight.detach().float()
            g_ec = gamma[: self.msg_cond_dim]
            g_src = gamma[self.msg_cond_dim : self.msg_cond_dim + c]
            g_dst = gamma[self.msg_cond_dim + c :]

            w0_f = l0.weight.detach().float()  # (3*C, D_cond + 2*C)
            w_ec_eff = (w0_f[:, : self.msg_cond_dim] * g_ec[None, :]).contiguous()
            ec_ws_f32.append(w_ec_eff)

            w_src_eff = w0_f[:, self.msg_cond_dim : self.msg_cond_dim + c] * g_src[None, :]
            w_dst_eff = w0_f[:, self.msg_cond_dim + c :] * g_dst[None, :]
            w_tr_both = torch.cat((w_src_eff, w_dst_eff), dim=0).contiguous()

            ffn = blk.ffn
            s_l0 = ffn.scalar_mlp[0]
            s_l1 = ffn.scalar_mlp[2]

            self.block_packs.append(
                {
                    "inv_sqrt_deg": float(blk.inv_sqrt_deg),
                    "norm_g0": blk.norm.g0.detach().to(device=device, dtype=torch.float32),
                    "norm_g1": blk.norm.g1.detach().to(device=device, dtype=torch.float32),
                    "norm_g2": blk.norm.g2.detach().to(device=device, dtype=torch.float32),
                    "norm_gp": blk.norm.gp.detach().to(device=device, dtype=torch.float32),
                    "norm_eps": float(blk.norm.eps),
                    "sd_w": _pack_equiv_linears([blk.src_lin, blk.dst_lin], self.msg_lin_mode, device),
                    "agg_w": _pack_equiv_linears([blk.agg_lin], self.msg_lin_mode, device),
                    "gate_eps": _norm_eps(rn.eps),
                    "ec_pack": _pack_tc_linear(w_ec_eff, None, self.msg_lin_mode, device=device),
                    "w_tr_both": _pack_tc_linear(w_tr_both, None, self.msg_lin_mode, device=device),
                    "gate_b0": l0.bias.detach().to(device=device, dtype=torch.float32).contiguous(),
                    "gate_w1": _pack_tc_linear(l1.weight, l1.bias, self.msg_lin_mode, device=device),
                    "ffn_g0": ffn.norm.g0.detach().to(device=device, dtype=torch.float32),
                    "ffn_g1": ffn.norm.g1.detach().to(device=device, dtype=torch.float32),
                    "ffn_g2": ffn.norm.g2.detach().to(device=device, dtype=torch.float32),
                    "ffn_gp": ffn.norm.gp.detach().to(device=device, dtype=torch.float32),
                    "ffn_eps": float(ffn.norm.eps),
                    "uws_w": _pack_equiv_linears([ffn.lin_u, ffn.lin_w, ffn.lin_skip], self.msg_lin_mode, device),
                    "quad_w": _pack_equiv_linears([ffn.lin_quad], self.msg_lin_mode, device),
                    "s_l0": _pack_tc_linear(s_l0.weight, s_l0.bias, self.msg_lin_mode, device=device),
                    "s_l1": _pack_tc_linear(s_l1.weight, s_l1.bias, self.msg_lin_mode, device=device),
                }
            )

        self.ec_all_pack = _pack_tc_linear(torch.cat(ec_ws_f32, dim=0), None, self.msg_lin_mode, device=device)

        # Pre-pack node_init_mlp and orb_edge_proj in `ro_lin_mode` (folding RMSNorm gamma into orb_edge_proj!)
        self.orb_edge_eps = _norm_eps(head.orb_edge_norm.eps)
        self.orb_edge_proj_pack = _pack_tc_linear(
            head.orb_edge_proj.weight,
            head.orb_edge_proj.bias,
            self.ro_lin_mode,
            device=device,
            rms_weight=head.orb_edge_norm.weight,
            rms_eps=self.orb_edge_eps,
        )
        self.node_init_0 = _pack_tc_linear(
            head.node_init_mlp[0].weight, head.node_init_mlp[0].bias, self.ro_lin_mode, device=device
        )
        self.node_init_1 = _pack_tc_linear(
            head.node_init_mlp[2].weight, head.node_init_mlp[2].bias, self.ro_lin_mode, device=device
        )

        # Pre-pack Readout V2 weights: fold all 5 RMSNorm gammas into static W_eff!
        # (Eliminates 5 full-tensor F.rms_norm HBM passes AND prevents small gamma ~ 3e-5 from pushing FP16 subnormal!)
        ro = head.pair_readout
        self.b_scale = float(ro.b_scale)
        self.q_scale = float(ro.q_scale)
        self.ro_norm = (
            ro.norm.g0.detach().to(device=device, dtype=torch.float32),
            ro.norm.g1.detach().to(device=device, dtype=torch.float32),
            ro.norm.g2.detach().to(device=device, dtype=torch.float32),
            ro.norm.gp.detach().to(device=device, dtype=torch.float32),
            float(ro.norm.eps),
        )
        self.ro_lin_w = _pack_equiv_linears([ro.read_lin], self.ro_lin_mode, device)

        # Note: `inv_even` and `inv_odd` arrive already unit-RMS normalized from `undir_pair_inv_v2_norm_infer_op`,
        # so we fold `ro.even_norm.weight` / `ro.odd_norm.weight` into `W_eff` with `rms_eps=None` (0 extra passes!).
        self.ro_even_eps = _norm_eps(ro.even_norm.eps)
        self.ro_odd_eps = _norm_eps(ro.odd_norm.eps)
        self.ro_inv_e = _pack_tc_linear(
            ro.inv_even_proj.weight,
            ro.inv_even_proj.bias,
            self.ro_lin_mode,
            device=device,
            rms_weight=ro.even_norm.weight,
        )
        self.ro_inv_o = _pack_tc_linear(
            ro.inv_odd_proj.weight,
            None,
            self.ro_lin_mode,
            device=device,
            rms_weight=ro.odd_norm.weight,
        )

        self.ro_ce_eps = _norm_eps(ro.cond_even_mlp[0].eps)
        self.ro_ce_0 = _pack_tc_linear(
            ro.cond_even_mlp[1].weight,
            ro.cond_even_mlp[1].bias,
            self.ro_lin_mode,
            device=device,
            rms_weight=ro.cond_even_mlp[0].weight,
            rms_eps=self.ro_ce_eps,
        )
        self.ro_ce_1 = _pack_tc_linear(
            ro.cond_even_mlp[3].weight, ro.cond_even_mlp[3].bias, self.ro_lin_mode, device=device
        )

        self.ro_co_eps = _norm_eps(ro.cond_odd_norm.eps)
        self.ro_co = _pack_tc_linear(
            ro.cond_odd_proj.weight,
            None,
            self.ro_lin_mode,
            device=device,
            rms_weight=ro.cond_odd_norm.weight,
            rms_eps=self.ro_co_eps,
        )

        self.ro_mid_eps = _norm_eps(ro.mid_mlp[0].eps)
        self.ro_mid_0 = _pack_tc_linear(
            ro.mid_mlp[1].weight,
            ro.mid_mlp[1].bias,
            self.ro_lin_mode,
            device=device,
            rms_weight=ro.mid_mlp[0].weight,
            rms_eps=self.ro_mid_eps,
        )
        self.ro_mid_1 = _pack_tc_linear(ro.mid_mlp[3].weight, ro.mid_mlp[3].bias, self.ro_lin_mode, device=device)

        # Direct 2-column bond-stretch terms (+/-80 eV/A^2) run in exact FP32 (0.15% of out_sym FLOPs)
        self.ro_sym_direct_w = ro.out_sym.weight[:2].detach().to(device=device, dtype=torch.float32).contiguous()
        self.ro_sym_direct_b = ro.out_sym.bias[:2].detach().to(device=device, dtype=torch.float32).contiguous()
        self.ro_sym_body = _pack_tc_linear(
            ro.out_sym.weight[2:], ro.out_sym.bias[2:], self.ro_lin_mode, device=device
        )
        self.ro_asym = _pack_tc_linear(ro.out_asym.weight, ro.out_asym.bias, self.ro_lin_mode, device=device)
        if self.use_charge_flux and ro.out_cf is not None:
            self.has_ro_cf = True
            self.ro_cf_direct_w = ro.out_cf.weight[:1].detach().to(device=device, dtype=torch.float32).contiguous()
            self.ro_cf_direct_b = ro.out_cf.bias[:1].detach().to(device=device, dtype=torch.float32).contiguous()
            self.ro_cf_body = _pack_tc_linear(
                ro.out_cf.weight[1:], ro.out_cf.bias[1:], self.ro_lin_mode, device=device
            )
        else:
            self.has_ro_cf = False
            self.ro_cf_direct_w = None
            self.ro_cf_direct_b = None
            self.ro_cf_body = None

    def _run_node_ffn(self, h: torch.Tensor, bp: dict[str, Any]) -> torch.Tensor:
        c = self.channels
        n = h.shape[0]
        hn, s_n, a_n, sm_n, p_n = _fast_equiv_rms_norm(
            h, bp["ffn_g0"], bp["ffn_g1"], bp["ffn_g2"], bp["ffn_gp"], bp["ffn_eps"], out_dtype=torch.float32
        )
        uws = _eval_packed_equiv_linear(hn, bp["uws_w"])
        u = uws[:, :, :c]
        w = uws[:, :, c : 2 * c]
        skip = uws[:, :, 2 * c :]

        xu = u[:, :9, :].permute(0, 2, 1).reshape(n, c, 3, 3)
        xw = w[:, :9, :].permute(0, 2, 1).reshape(n, c, 3, 3)
        pu = u[:, 9:12, :].permute(0, 2, 1)
        pw = w[:, 9:12, :].permute(0, 2, 1)

        m_prod = torch.matmul(xu, xw) + pu[:, :, :, None] * pw[:, :, None, :]
        q_prod = torch.matmul(xu, pw.unsqueeze(-1)).squeeze(-1)

        tr_m = m_prod.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        dot_p = (pu * pw).sum(dim=-1)
        norm_a = a_n.square().sum(dim=1)
        norm_s = sm_n.square().sum(dim=1)
        norm_p = p_n.square().sum(dim=1)

        s_in = torch.cat((s_n.squeeze(1), norm_a, norm_s, norm_p, tr_m, dot_p), dim=-1)
        s_mid = _eval_tc_linear(s_in, bp["s_l0"], act="silu")
        d_tr, g1, g2, gp, gq = _eval_tc_linear(s_mid, bp["s_l1"]).chunk(5, dim=-1)

        quad_h = torch.cat((m_prod.reshape(n, c, 9), q_prod), dim=-1).permute(0, 2, 1).contiguous()
        quad_lin = _eval_packed_equiv_linear(quad_h, bp["quad_w"])
        mixed = skip + quad_lin * gq.unsqueeze(1)
        s_m, a_m, sm_m, p_m = _fast_decompose_3x3_and_p(mixed)

        s_new = s_m + d_tr.unsqueeze(1)
        x_body = a_m * g1.unsqueeze(1) + sm_m * g2.unsqueeze(1)
        delta = torch.cat(
            (
                x_body[:, 0:1, :] + s_new,
                x_body[:, 1:4, :],
                x_body[:, 4:5, :] + s_new,
                x_body[:, 5:8, :],
                x_body[:, 8:9, :] + s_new,
                p_m * gp.unsqueeze(1),
            ),
            dim=1,
        )
        return h.float() + delta

    def _run_message_blocks(
        self,
        h: torch.Tensor,
        m_src: torch.Tensor,
        m_dst: torch.Tensor,
        m_u: torch.Tensor,
        m_cond: torch.Tensor,
        m_env: torch.Tensor,
        dst_ptr: torch.Tensor,
        dst_eid: torch.Tensor,
        dst_src: torch.Tensor,
        *,
        n_active_msg: torch.Tensor | None = None,
        allow_chunk: bool = True,
    ) -> torch.Tensor:
        c = self.channels
        e_msg = int(m_src.shape[0])
        h_work = h.float()
        ffn_fn = (
            self._compiled_node_ffn_dyn
            if (allow_chunk and getattr(self, "_compiled_node_ffn_dyn", None) is not None)
            else self._run_node_ffn
        )
        if e_msg == 0:
            for bp in self.block_packs:
                h_work = ffn_fn(h_work, bp)
            return h_work

        empty_act = m_src.new_empty((0,), dtype=torch.int32)
        act_arg = n_active_msg if (n_active_msg is not None and n_active_msg.numel() > 0) else empty_act

        mc_f32 = m_cond.float()
        s_ec = mc_f32.square().sum(dim=-1)
        use_unchunked_ec = (not allow_chunk) or e_msg <= self.msg_edge_chunk
        ec_projs = (
            _eval_tc_linear(mc_f32, self.ec_all_pack).split(3 * c, dim=-1)
            if use_unchunked_ec
            else None
        )

        for li, bp in enumerate(self.block_packs):
            hn, s_n, _, _, _ = _fast_equiv_rms_norm(
                h_work, bp["norm_g0"], bp["norm_g1"], bp["norm_g2"], bp["norm_gp"], bp["norm_eps"], out_dtype=torch.float32
            )
            sd = _eval_packed_equiv_linear(hn, bp["sd_w"])
            u_node = sd[:, :, :c]
            v_node = sd[:, :, c:]

            tr32 = s_n.squeeze(1)
            s_tr = tr32.square().sum(dim=-1)
            tr_proj = _eval_tc_linear(tr32, bp["w_tr_both"])
            p_src = tr_proj[:, : 3 * c]
            p_dst = tr_proj[:, 3 * c :]

            scale = (m_env.float() * bp["inv_sqrt_deg"])[:, None, None]

            if use_unchunked_ec:
                assert ec_projs is not None
                g_mid = factored_head_gate_l0_silu_op(
                    ec_projs[li], s_ec, p_src, p_dst, s_tr, bp["gate_b0"],
                    m_src, m_dst, act_arg, self.gate_inv_dim, bp["gate_eps"],
                )
                gates = _eval_tc_linear(g_mid, bp["gate_w1"]).reshape(e_msg, 8, c) * scale
            else:
                gate_store_dt = (
                    torch.float32
                    if (self.msg_lin_mode == "fp32" or (self.msg_lin_mode == "fp16_ozaki2" and e_msg <= 2_097_152) or e_msg <= 1_048_576)
                    else self.dtype
                )
                gates = h_work.new_empty((e_msg, 8, c), dtype=gate_store_dt)
                for st in range(0, e_msg, self.msg_edge_chunk):
                    ed = min(st + self.msg_edge_chunk, e_msg)
                    ec_sub = _eval_tc_linear(mc_f32[st:ed], bp["ec_pack"])
                    g_mid = factored_head_gate_l0_silu_op(
                        ec_sub, s_ec[st:ed], p_src, p_dst, s_tr, bp["gate_b0"],
                        m_src[st:ed], m_dst[st:ed], empty_act, self.gate_inv_dim, bp["gate_eps"],
                    )
                    g_sub = _eval_tc_linear(g_mid, bp["gate_w1"]).reshape(ed - st, 8, c) * scale[st:ed]
                    gates[st:ed] = g_sub.to(gate_store_dt)

            agg = csr_mp_infer_op(u_node, v_node, gates, m_u, m_src, m_dst, dst_ptr, dst_eid, dst_src)
            h_work = _eval_packed_equiv_linear(agg, bp["agg_w"], residual=h_work)
            h_work = ffn_fn(h_work, bp)

        return h_work

    def _eval_pair_mlps_fast(
        self,
        inv_even: torch.Tensor,
        inv_odd: torch.Tensor,
        cond_even: torch.Tensor,
        cond_odd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ce = _eval_tc_linear(cond_even, self.ro_ce_0, act="silu")
        c_bias, c_gate = _eval_tc_linear(ce, self.ro_ce_1).chunk(2, dim=-1)

        c_odd = _eval_tc_linear(cond_odd, self.ro_co)

        gate = 1.0 + c_gate
        h_plus = (_eval_tc_linear(inv_even, self.ro_inv_e) + c_bias) * gate
        h_minus = (_eval_tc_linear(inv_odd, self.ro_inv_o) + c_odd) * gate

        z_both = F.silu(torch.cat((h_plus + h_minus, h_plus - h_minus), dim=0))
        zm = _eval_tc_linear(z_both, self.ro_mid_0, act="silu")
        z_both = _eval_tc_linear(zm, self.ro_mid_1, residual=z_both)

        z_ij, z_ji = z_both.chunk(2, dim=0)
        z_plus = 0.5 * (z_ij + z_ji)

        direct = F.linear(z_plus, self.ro_sym_direct_w, self.ro_sym_direct_b)
        w_sym = _eval_tc_linear(z_plus, self.ro_sym_body)
        w_asym = _eval_tc_linear(z_both, self.ro_asym)
        return direct, w_sym, w_asym, z_ij, z_ji

    def _eval_cf_from_z(
        self,
        hp: torch.Tensor,
        z_cf_ij: torch.Tensor,
        z_cf_ji: torch.Tensor,
        cf_i: torch.Tensor,
        cf_j: torch.Tensor,
        cf_r: torch.Tensor,
        cf_u: torch.Tensor,
        cf_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_cf = int(cf_i.shape[0])
        z_cat = torch.cat((z_cf_ij.float(), z_cf_ji.float()), dim=0)
        d_both = F.linear(z_cat, self.ro_cf_direct_w, self.ro_cf_direct_b)
        d_ij, d_ji = d_both.split(p_cf, dim=0)
        w_both = _eval_tc_linear(z_cat, self.ro_cf_body)
        w_ij, w_ji = w_both.split(p_cf, dim=0)
        w_cf = torch.cat((w_ij, w_ji), dim=-1)
        q_ij, q_ji = undir_pair_cf_v2_infer_op(hp, w_cf, cf_i, cf_j, cf_u)
        u32 = cf_u.float()
        q_ij = q_ij * self.q_scale + d_ij * u32
        q_ji = q_ji * self.q_scale - d_ji * u32
        cf_env = poly_envelope(cf_r.float(), self.charge_flux_cutoff)
        if cf_valid is not None:
            cf_env = torch.where(cf_valid, cf_env, torch.zeros_like(cf_env))
        q_ij_env = q_ij * cf_env[:, None]
        q_ji_env = q_ji * cf_env[:, None]
        return (
            torch.cat((cf_i, cf_j), dim=0),
            torch.cat((cf_j, cf_i), dim=0),
            torch.cat((q_ij_env, q_ji_env), dim=0),
        )

    def _charge_flux_equal_batched(
        self,
        positions: torch.Tensor,
        charges: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        node_owner: torch.Tensor,
        local_atom: torch.Tensor,
        local_i: torch.Tensor,
        local_j: torch.Tensor,
        pair_mol: torch.Tensor,
        cf_src: torch.Tensor,
        cf_dst: torch.Tensor,
        cf_vec: torch.Tensor,
        constant: float,
        *,
        atom_valid: torch.Tensor | None = None,
        sizes_gpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized equal-size charge-flux polarization Hessian with automatic molecule sub-batching."""
        device = positions.device
        p_total = int(local_i.numel())
        n_total = b_mols * n_atoms
        if cf_src.numel() == 0 or n_atoms <= 1:
            return positions.new_zeros((p_total, 3, 3)), positions.new_zeros((n_total, 3, 3))

        pos = positions.float()
        q_all = charges.float()
        gv_all = cf_vec.float()
        k_const = float(constant)

        edge_mol = node_owner.index_select(0, cf_src)
        edge_la_s = local_atom.index_select(0, cf_src)
        edge_la_d = local_atom.index_select(0, cf_dst)

        d_idx = torch.arange(n_atoms, device=device, dtype=torch.long)
        off_mask_1 = (d_idx[:, None] != d_idx[None, :])[None, :, :]
        inv_n = 1.0 / float(n_atoms)
        av_b = atom_valid.reshape(b_mols, n_atoms) if atom_valid is not None else None
        inv_real_n_all = (
            (1.0 / sizes_gpu.float().clamp_min(1.0))[:, None, None, None]
            if sizes_gpu is not None
            else None
        )

        b_chunk = max(1, self.cf_mol_budget // max(n_atoms * n_atoms, 1))
        if b_chunk >= b_mols:
            diag_lin = (d_idx * n_atoms + d_idx)[None, :, None].expand(b_mols, n_atoms, 3)
            lin_e = (edge_mol * n_atoms + edge_la_s) * n_atoms + edge_la_d
            J = pos.new_zeros((b_mols * n_atoms * n_atoms, 3)).index_add(0, lin_e, gv_all).reshape(
                b_mols, n_atoms, n_atoms, 3
            )
            J = J.reshape(b_mols, n_atoms * n_atoms, 3).scatter(1, diag_lin, -J.sum(dim=2)).reshape(
                b_mols, n_atoms, n_atoms, 3
            )
            if av_b is not None and inv_real_n_all is not None:
                J = torch.where(
                    av_b[:, :, None, None],
                    J - J.sum(dim=1, keepdim=True) * inv_real_n_all,
                    torch.zeros_like(J),
                )
            else:
                J = J - J.sum(dim=1, keepdim=True) * inv_n

            pos_b = pos.reshape(b_mols, n_atoms, 3)
            q_b = q_all.reshape(b_mols, n_atoms)
            diff = pos_b[:, :, None, :] - pos_b[:, None, :, :]
            dist = diff.norm(dim=-1)
            pair_mask = off_mask_1 & av_b[:, :, None] & av_b[:, None, :] if av_b is not None else off_mask_1
            inv_r = torch.where(pair_mask, 1.0 / dist.clamp_min(1e-8), torch.zeros_like(dist))
            K_coul = k_const * inv_r
            inv_r3 = inv_r * inv_r * inv_r
            G_phi = k_const * q_b[:, None, :, None] * diff * inv_r3[:, :, :, None]
            G_phi = G_phi.reshape(b_mols, n_atoms * n_atoms, 3).scatter(
                1, diag_lin, -G_phi.sum(dim=2)
            ).reshape(b_mols, n_atoms, n_atoms, 3)

            J_mat = J.reshape(b_mols, n_atoms, 3 * n_atoms)
            G_mat = G_phi.reshape(b_mols, n_atoms, 3 * n_atoms)
            KJ = torch.bmm(K_coul, J_mat) + G_mat
            H_pol = torch.bmm(J_mat.transpose(1, 2), KJ) + torch.bmm(G_mat.transpose(1, 2), J_mat)
            H_flat = H_pol.reshape(b_mols, n_atoms, 3, n_atoms, 3).permute(0, 1, 3, 2, 4).contiguous().reshape(-1, 3, 3)

            lin_diag = (node_owner * n_atoms + local_atom) * n_atoms + local_atom
            diag_out = H_flat.index_select(0, lin_diag)
            lin_pair = (pair_mol.long() * n_atoms + local_i.long()) * n_atoms + local_j.long()
            off_out = H_flat.index_select(0, lin_pair)
            return off_out, diag_out

        # Sub-batched bmm path for B=128, N=200..350 (bounds VRAM to < 0.5 GiB with 4 bmm launches instead of 128!)
        p_single = n_atoms * (n_atoms - 1) // 2
        off_out = pos.new_zeros((p_total, 3, 3))
        diag_out = pos.new_zeros((n_total, 3, 3))
        li_single = local_i[:p_single].long()
        lj_single = local_j[:p_single].long()

        for m0 in range(0, b_mols, b_chunk):
            m1 = min(m0 + b_chunk, b_mols)
            bc = m1 - m0
            e_sub = torch.nonzero((edge_mol >= m0) & (edge_mol < m1), as_tuple=False).reshape(-1)
            if e_sub.numel() == 0:
                continue
            em = edge_mol.index_select(0, e_sub) - m0
            es = edge_la_s.index_select(0, e_sub)
            ed_a = edge_la_d.index_select(0, e_sub)
            egv = gv_all.index_select(0, e_sub)

            diag_lin = (d_idx * n_atoms + d_idx)[None, :, None].expand(bc, n_atoms, 3)
            lin_e = (em * n_atoms + es) * n_atoms + ed_a
            J = pos.new_zeros((bc * n_atoms * n_atoms, 3)).index_add(0, lin_e, egv).reshape(
                bc, n_atoms, n_atoms, 3
            )
            J = J.reshape(bc, n_atoms * n_atoms, 3).scatter(1, diag_lin, -J.sum(dim=2)).reshape(
                bc, n_atoms, n_atoms, 3
            )
            if av_b is not None and inv_real_n_all is not None:
                av_sub = av_b[m0:m1]
                J = torch.where(
                    av_sub[:, :, None, None],
                    J - J.sum(dim=1, keepdim=True) * inv_real_n_all[m0:m1],
                    torch.zeros_like(J),
                )
            else:
                J = J - J.sum(dim=1, keepdim=True) * inv_n

            pos_b = pos[m0 * n_atoms : m1 * n_atoms].reshape(bc, n_atoms, 3)
            q_b = q_all[m0 * n_atoms : m1 * n_atoms].reshape(bc, n_atoms)
            diff = pos_b[:, :, None, :] - pos_b[:, None, :, :]
            dist = diff.norm(dim=-1)
            pair_mask = (
                off_mask_1 & av_b[m0:m1, :, None] & av_b[m0:m1, None, :]
                if av_b is not None
                else off_mask_1
            )
            inv_r = torch.where(pair_mask, 1.0 / dist.clamp_min(1e-8), torch.zeros_like(dist))
            K_coul = k_const * inv_r
            inv_r3 = inv_r * inv_r * inv_r
            G_phi = k_const * q_b[:, None, :, None] * diff * inv_r3[:, :, :, None]
            G_phi = G_phi.reshape(bc, n_atoms * n_atoms, 3).scatter(
                1, diag_lin, -G_phi.sum(dim=2)
            ).reshape(bc, n_atoms, n_atoms, 3)

            J_mat = J.reshape(bc, n_atoms, 3 * n_atoms)
            G_mat = G_phi.reshape(bc, n_atoms, 3 * n_atoms)
            KJ = torch.bmm(K_coul, J_mat) + G_mat
            H_pol = torch.bmm(J_mat.transpose(1, 2), KJ) + torch.bmm(G_mat.transpose(1, 2), J_mat)
            H_flat = H_pol.reshape(bc, n_atoms, 3, n_atoms, 3).permute(0, 1, 3, 2, 4).contiguous().reshape(-1, 3, 3)

            bc_mols = torch.arange(bc, device=device, dtype=torch.long)
            lin_d = (bc_mols[:, None] * n_atoms + d_idx[None, :]) * n_atoms + d_idx[None, :]
            diag_out[m0 * n_atoms : m1 * n_atoms] = H_flat.index_select(0, lin_d.reshape(-1))
            if p_single > 0:
                lin_p = (bc_mols[:, None] * n_atoms + li_single[None, :]) * n_atoms + lj_single[None, :]
                off_out[m0 * p_single : m1 * p_single] = H_flat.index_select(0, lin_p.reshape(-1))

        return off_out, diag_out

    def _init_node_state(
        self,
        numbers: torch.Tensor,
        orb_node_layers: list[torch.Tensor],
        charges: torch.Tensor,
        per_atom_e: torch.Tensor,
        phi_c: torch.Tensor,
        efield: torch.Tensor,
        node_owner: torch.Tensor,
        sizes_gpu: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        head = self.head
        n_atoms = int(numbers.shape[0])
        device = numbers.device

        phi_scaled = phi_c * 0.1
        efield_scaled = efield * 0.1
        efield_norm = efield_scaled.norm(dim=-1, keepdim=True)
        nat_f = sizes_gpu.float().clamp_min(1.0)
        q_tot = total_charge.float() / nat_f
        s_tot = (spin_multiplicity.float() - 1.0) / nat_f

        z_emb = head.atom_emb(numbers)
        normed_orb = [
            norm(x * head.orb_node_gates[li].to(x.dtype))
            for li, (norm, x) in enumerate(zip(head.orb_node_norms, orb_node_layers, strict=True))
        ]
        scalar_in = torch.cat(
            (
                z_emb,
                *normed_orb,
                charges[:, None],
                per_atom_e.reshape(-1, 1) * 0.1,
                phi_scaled[:, None],
                efield_norm,
                q_tot.index_select(0, node_owner)[:, None],
                s_tot.index_select(0, node_owner)[:, None],
            ),
            dim=-1,
        )
        ni_mid = _eval_tc_linear(scalar_in, self.node_init_0, act="silu")
        h0_init, ep_scale, e2_scale = _eval_tc_linear(ni_mid, self.node_init_1).chunk(3, dim=-1)

        ee = efield_scaled[:, :, None] * efield_scaled[:, None, :]
        ee_tr = (efield_scaled.square().sum(dim=-1) * (1.0 / 3.0))[:, None, None]
        eye3 = torch.eye(3, device=device, dtype=torch.float32)[None]
        ee_trless = (ee - ee_tr * eye3).reshape(n_atoms, 9)

        x_init = ee_trless[:, :, None] * e2_scale[:, None, :]
        p_init = efield_scaled[:, :, None] * ep_scale[:, None, :]
        h = torch.cat(
            (
                x_init[:, 0:1, :] + h0_init[:, None, :],
                x_init[:, 1:4, :],
                x_init[:, 4:5, :] + h0_init[:, None, :],
                x_init[:, 5:8, :],
                x_init[:, 8:9, :] + h0_init[:, None, :],
                p_init,
            ),
            dim=1,
        )
        return h, z_emb, phi_scaled

    def _electrostatics_and_coulomb_from_geom(
        self,
        positions: torch.Tensor,
        charges: torch.Tensor,
        i_all: torch.Tensor,
        j_all: torch.Tensor,
        delta_ij: torch.Tensor,
        dist_ij: torch.Tensor,
        node_owner: torch.Tensor,
        sizes_gpu: torch.Tensor,
        constant: float,
        sigma: float | None,
        *,
        atom_valid: torch.Tensor | None = None,
        pair_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute centered (phi_c, efield) AND analytical fixed-charge Coulomb blocks in one distance pass."""
        n_atoms = int(positions.shape[0])
        b_mols = int(sizes_gpu.shape[0])
        device = positions.device
        phi = torch.zeros(n_atoms, device=device, dtype=torch.float32)
        efield = torch.zeros((n_atoms, 3), device=device, dtype=torch.float32)
        if i_all.numel() == 0:
            return (
                phi,
                efield,
                positions.new_zeros((0, 3, 3)),
                positions.new_zeros((n_atoms, 3, 3)),
            )

        # Note: delta_ij = pos[j] - pos[i], whereas pos[i] - pos[j] = -delta_ij
        r = dist_ij.clamp_min(1e-8)
        inv_r = torch.where(pair_valid, 1.0 / r, torch.zeros_like(r)) if pair_valid is not None else (1.0 / r)
        inv_r2 = inv_r * inv_r
        inv_r3 = inv_r2 * inv_r
        qi = charges.index_select(0, i_all)
        qj = charges.index_select(0, j_all)
        k = float(constant)

        phi.index_add_(0, i_all, k * qj * inv_r)
        phi.index_add_(0, j_all, k * qi * inv_r)
        phi_b = phi.reshape(b_mols, n_atoms // b_mols)
        if atom_valid is not None:
            av_b = atom_valid.reshape(b_mols, n_atoms // b_mols)
            phi_b = torch.where(av_b, phi_b, torch.zeros_like(phi_b))
            phi_mean = phi_b.sum(dim=1, keepdim=True) / sizes_gpu.float().clamp_min(1.0)[:, None]
            phi_c = torch.where(av_b, phi_b - phi_mean, torch.zeros_like(phi_b)).reshape(n_atoms)
        else:
            phi_c = (phi_b - phi_b.mean(dim=1, keepdim=True)).reshape(n_atoms)

        # E_i = sum k q_j (x_i - x_j) / r^3 = sum k q_j (-delta_ij) / r^3
        efield.index_add_(0, i_all, (-k * qj * inv_r3)[:, None] * delta_ij)
        efield.index_add_(0, j_all, (k * qi * inv_r3)[:, None] * delta_ij)

        # Fixed-charge damped/undamped Coulomb blocks reusing r & unit = -delta_ij * inv_r
        if sigma is None:
            first = -inv_r2
            second = 2.0 * inv_r3
        else:
            a = 1.0 / (float(sigma) * math.sqrt(2.0))
            ar = a * r
            erf_v = torch.erf(ar)
            deriv = (2.0 * a / math.sqrt(math.pi)) * torch.exp(-(ar * ar))
            first = deriv * inv_r - erf_v * inv_r2
            second = -2.0 * (a * a) * deriv - 2.0 * deriv * inv_r2 + 2.0 * erf_v * inv_r3

        unit = delta_ij * inv_r[:, None]  # u u^T is identical for +delta and -delta
        outer = unit[:, :, None] * unit[:, None, :]
        eye3 = torch.eye(3, device=device, dtype=torch.float32)[None]
        f_over_r = first * inv_r
        coul_ii = ((second - f_over_r)[:, None, None] * outer + f_over_r[:, None, None] * eye3) * (
            (k * qi * qj)[:, None, None]
        )
        coul_diag = torch.zeros((n_atoms, 3, 3), device=device, dtype=torch.float32)
        coul_diag.index_add_(0, i_all, coul_ii)
        coul_diag.index_add_(0, j_all, coul_ii)
        return phi_c, efield, -coul_ii, coul_diag

    @torch.no_grad()
    def forward_dynamic_equal(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        as_tensor: bool | str = True,
    ):
        """High-throughput dynamic-shape inference for equal-size batches (streamed so B=128, N=350 stays < 8 GiB VRAM)."""
        if (
            self.dynamic_atom_budget > 0
            and b_mols > 1
            and (b_mols * n_atoms) > self.dynamic_atom_budget
            and as_tensor != "pair-blocks"
        ):
            sub_b = max(1, self.dynamic_atom_budget // max(n_atoms, 1))
            if sub_b < b_mols:
                dim3 = 3 * n_atoms
                dense_out = positions.new_empty((b_mols, dim3, dim3))
                for m0 in range(0, b_mols, sub_b):
                    m1 = min(m0 + sub_b, b_mols)
                    a0, a1 = m0 * n_atoms, m1 * n_atoms
                    dense_out[m0:m1] = self._forward_dynamic_equal_tile(
                        backbone,
                        positions[a0:a1],
                        atomic_numbers[a0:a1],
                        total_charge[m0:m1],
                        spin_multiplicity[m0:m1],
                        m1 - m0,
                        n_atoms,
                        as_tensor=True,
                    )
                if as_tensor == "packed":
                    return dense_out.reshape(-1)
                if as_tensor:
                    return dense_out
                return list(dense_out.unbind(0))
        return self._forward_dynamic_equal_tile(
            backbone,
            positions,
            atomic_numbers,
            total_charge,
            spin_multiplicity,
            b_mols,
            n_atoms,
            as_tensor=as_tensor,
        )

    @torch.no_grad()
    def _forward_dynamic_equal_tile(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        as_tensor: bool | str = True,
    ):
        device = positions.device
        lay = equal_size_layout_cache(b_mols, n_atoms, str(device))
        i_all, j_all = lay["i"], lay["j"]
        node_owner = lay["node_owner"]
        sizes_gpu = lay["sizes_gpu"]
        n_total = b_mols * n_atoms
        p_all = int(i_all.numel())

        # 1. Single pairwise displacement & distance pass across all intramolecular pairs
        if p_all > 0:
            delta_ij = positions.index_select(0, j_all) - positions.index_select(0, i_all)
            dist_ij = delta_ij.norm(dim=-1)
        else:
            delta_ij = positions.new_empty((0, 3))
            dist_ij = positions.new_empty((0,))

        # 2. Filter < 12 A readout pairs and < 6 A backbone pairs from the SAME dist_ij
        read_idx = torch.nonzero(dist_ij < self.readout_cutoff, as_tuple=False).reshape(-1)
        n_read_u = int(read_idx.numel())
        ir = i_all.index_select(0, read_idx)
        jr = j_all.index_select(0, read_idx)
        dr = dist_ij.index_select(0, read_idx)
        delta_r = delta_ij.index_select(0, read_idx)
        ur = delta_r / dr.clamp_min(1e-8).unsqueeze(-1)

        bb_in_read = torch.nonzero(dr < 6.0, as_tuple=False).reshape(-1)
        p_bb = int(bb_in_read.numel())
        keep_raw_mask: torch.Tensor | None = None
        if p_bb > 0:
            bi = ir.index_select(0, bb_in_read)
            bj = jr.index_select(0, bb_in_read)
            bv = delta_r.index_select(0, bb_in_read)
            raw_s = torch.cat((bi, bj), dim=0)
            raw_r = torch.cat((bj, bi), dim=0)
            raw_v = torch.cat((bv, -bv), dim=0)

            # Enforce ForcefieldAtomsAdapter's exact per-sender `max_num_neighbors` (120) kNN cap when n_atoms > k+1
            need_knn = False
            if self.max_num_neighbors > 0 and n_atoms > self.max_num_neighbors + 1:
                deg = torch.zeros(n_total, device=device, dtype=torch.int32)
                deg.scatter_add_(0, raw_s, torch.ones_like(raw_s, dtype=torch.int32))
                need_knn = bool((deg > self.max_num_neighbors).any())

            if need_knn:
                bd = dr.index_select(0, bb_in_read)
                raw_d = torch.cat((bd, bd), dim=0)
                m_dir = int(raw_s.numel())
                d_bits = raw_d.float().clamp_min(0.0).view(torch.int32).to(torch.int64)
                key_sd = (raw_s.to(torch.int64) << 32) | d_bits
                order_sd = torch.argsort(key_sd, stable=True)
                s_sd = raw_s.index_select(0, order_sd)
                idx_sd = torch.arange(m_dir, device=device, dtype=torch.int64)
                is_first = torch.cat((idx_sd.new_ones(1, dtype=torch.bool), s_sd[1:] != s_sd[:-1]), dim=0)
                grp_start = torch.cummax(torch.where(is_first, idx_sd, idx_sd.new_zeros(1)), dim=0).values
                keep_sd = (idx_sd - grp_start) < self.max_num_neighbors
                kept_raw = order_sd.masked_select(keep_sd)
                keep_raw_mask = torch.zeros(m_dir, device=device, dtype=torch.bool)
                keep_raw_mask.index_fill_(0, kept_raw, True)

                sub_s = raw_s.index_select(0, kept_raw)
                sub_r = raw_r.index_select(0, kept_raw)
                sub_v = raw_v.index_select(0, kept_raw)
                sub_perm = torch.argsort(sub_s * n_total + sub_r, stable=True)
                bb_senders = sub_s.index_select(0, sub_perm)
                bb_receivers = sub_r.index_select(0, sub_perm)
                bb_vectors = sub_v.index_select(0, sub_perm)
                bb_to_raw = kept_raw.index_select(0, sub_perm)
            else:
                # Canonical (sender, receiver) sort + O(1) inverse scatter (zero searchsorted!)
                bb_to_raw = torch.argsort(raw_s * n_total + raw_r, stable=True)
                bb_senders = raw_s.index_select(0, bb_to_raw)
                bb_receivers = raw_r.index_select(0, bb_to_raw)
                bb_vectors = raw_v.index_select(0, bb_to_raw)
        else:
            bb_senders = i_all.new_empty((0,))
            bb_receivers = i_all.new_empty((0,))
            bb_vectors = positions.new_empty((0, 3))
            bb_to_raw = i_all.new_empty((0,))

        orb_layers, edges_final, charges, per_atom_e = backbone.forward_core(
            atomic_numbers, bb_senders, bb_receivers, bb_vectors,
            node_owner, sizes_gpu, total_charge, spin_multiplicity, allow_chunk=True,
        )
        e_sym_u = positions.new_zeros((n_read_u, 64))
        e_anti_u = positions.new_zeros((n_read_u, 64))
        pres_u = positions.new_zeros((n_read_u,))
        if p_bb > 0 and bb_senders.numel() > 0:
            gated_e = edges_final.float() * self.head.orb_edge_gate.float()
            bb_proj = _eval_tc_linear(gated_e, self.orb_edge_proj_pack)
            bb_raw = bb_proj.new_zeros((2 * p_bb, 64))
            bb_raw.index_copy_(0, bb_to_raw, bb_proj)
            e_ij_b = bb_raw[:p_bb]
            e_ji_b = bb_raw[p_bb:]
            e_sym_u.index_copy_(0, bb_in_read, 0.5 * (e_ij_b + e_ji_b))
            e_anti_u.index_copy_(0, bb_in_read, 0.5 * (e_ij_b - e_ji_b))
            if keep_raw_mask is not None:
                pres_b = torch.maximum(keep_raw_mask[:p_bb].float(), keep_raw_mask[p_bb:].float())
                pres_u.index_copy_(0, bb_in_read, pres_b)
            else:
                pres_u.index_fill_(0, bb_in_read, 1.0)

        # 3. Single-pass Electrostatics + Fixed-Charge Coulomb
        phi_c, efield, coul_off, coul_diag = self._electrostatics_and_coulomb_from_geom(
            positions, charges, i_all, j_all, delta_ij, dist_ij,
            node_owner, sizes_gpu, backbone.coulomb_constant, backbone.coulomb_sigma,
        )

        # 4. Initialize Node State & Run 3 Factored Message-Passing Blocks (< 7 A)
        numbers = atomic_numbers.long()
        h, z_emb, phi_scaled = self._init_node_state(
            numbers, orb_layers, charges, per_atom_e, phi_c, efield,
            node_owner, sizes_gpu, total_charge, spin_multiplicity,
        )

        msg_u = torch.nonzero(dr < self.msg_cutoff, as_tuple=False).reshape(-1)
        if msg_u.numel() > 0:
            mi, mj = ir.index_select(0, msg_u), jr.index_select(0, msg_u)
            mr, mu = dr.index_select(0, msg_u), ur.index_select(0, msg_u)
            m_src = torch.cat((mi, mj), dim=0)
            m_dst = torch.cat((mj, mi), dim=0)
            m_r = torch.cat((mr, mr), dim=0)
            m_u = torch.cat((mu, -mu), dim=0)
            m_env = poly_envelope(m_r, self.msg_cutoff)
            mr_rad = self.head.msg_radial(mr)
            e_sym_m = e_sym_u.index_select(0, msg_u)
            e_anti_m = e_anti_u.index_select(0, msg_u)
            pres_m = pres_u.index_select(0, msg_u)
            z_ms = z_emb.index_select(0, m_src)
            z_md = z_emb.index_select(0, m_dst)
            q_ms = charges.index_select(0, m_src)
            q_md = charges.index_select(0, m_dst)
            p_ms = phi_scaled.index_select(0, m_src)
            p_md = phi_scaled.index_select(0, m_dst)
            m_cond = torch.cat(
                (
                    torch.cat((mr_rad, mr_rad), dim=0),
                    z_ms,
                    z_md,
                    torch.cat((e_sym_m, e_sym_m), dim=0),
                    torch.cat((e_anti_m, -e_anti_m), dim=0),
                    q_ms[:, None],
                    q_md[:, None],
                    (q_ms * q_md)[:, None],
                    (p_ms - p_md)[:, None],
                    torch.cat((pres_m, pres_m), dim=0)[:, None],
                ),
                dim=-1,
            )
            dst_ptr, dst_eid, dst_src = build_dst_csr_inference(m_src, m_dst, n_total)
        else:
            m_src = i_all.new_empty((0,))
            m_dst = i_all.new_empty((0,))
            m_u = positions.new_empty((0, 3))
            m_cond = positions.new_empty((0, self.msg_cond_dim))
            m_env = positions.new_empty((0,))
            dst_ptr = torch.zeros(n_total + 1, device=device, dtype=torch.int32)
            dst_eid = dst_src = torch.empty(0, device=device, dtype=torch.int32)

        h_work = self._run_message_blocks(
            h, m_src, m_dst, m_u, m_cond, m_env, dst_ptr, dst_eid, dst_src, allow_chunk=True
        )

        # 5. Pair Readout V2 (Chunked over readout_pair_chunk when n_read_u > 65,536 so B=128 never OOMs!)
        hn_ro, _, _, _, _ = _fast_equiv_rms_norm(h_work, *self.ro_norm, out_dtype=torch.float32)
        hp = _eval_packed_equiv_linear(hn_ro, self.ro_lin_w)

        blocks = coul_off
        row_sum = positions.new_zeros((n_total, 3, 3))
        cf_srcs: list[torch.Tensor] = []
        cf_dsts: list[torch.Tensor] = []
        cf_vecs: list[torch.Tensor] = []
        empty_act = ir.new_empty((0,), dtype=torch.int32)
        eye3 = torch.eye(3, device=device, dtype=torch.float32)[None]

        if n_read_u > 0:
            for st in range(0, n_read_u, self.readout_pair_chunk):
                ed = min(st + self.readout_pair_chunk, n_read_u)
                ir_c = ir[st:ed]
                jr_c = jr[st:ed]
                dr_c = dr[st:ed]
                ur_c = ur[st:ed]
                z_ir = z_emb.index_select(0, ir_c)
                z_jr = z_emb.index_select(0, jr_c)
                q_ir = charges.index_select(0, ir_c)
                q_jr = charges.index_select(0, jr_c)
                p_ir = phi_scaled.index_select(0, ir_c)
                p_jr = phi_scaled.index_select(0, jr_c)

                cond_even = torch.cat(
                    (
                        self.head.read_radial(dr_c),
                        0.5 * (z_ir + z_jr),
                        e_sym_u[st:ed],
                        0.5 * (q_ir + q_jr)[:, None],
                        (q_ir * q_jr)[:, None],
                        pres_u[st:ed, None],
                    ),
                    dim=-1,
                )
                cond_odd = torch.cat(
                    (
                        0.5 * (z_ir - z_jr),
                        e_anti_u[st:ed],
                        0.5 * (q_ir - q_jr)[:, None],
                        (p_ir - p_jr)[:, None],
                    ),
                    dim=-1,
                )

                inv_e, inv_o = undir_pair_inv_v2_norm_infer_op(
                    hp, ir_c, jr_c, ur_c, empty_act, self.ro_even_eps, self.ro_odd_eps
                )
                pair_mlps_fn = getattr(self, "_compiled_pair_mlps_dyn", None) or self._eval_pair_mlps_fast
                direct, w_sym, w_asym, z_ij, z_ji = pair_mlps_fn(inv_e, inv_o, cond_even, cond_odd)
                b_mat = undir_pair_block_v2_infer_op(hp, w_sym, w_asym, ir_c, jr_c, ur_c) * self.b_scale

                u32 = ur_c.float()
                e2 = u32[:, :, None] * u32[:, None, :] - (1.0 / 3.0) * eye3
                b_mat = b_mat + direct[:, 0, None, None] * eye3 + direct[:, 1, None, None] * e2

                w_phys = (1.0 / (1.0 + (dr_c / self.decay_scale).pow(3))) * poly_envelope(
                    dr_c, self.readout_cutoff
                )
                act_blk = b_mat * w_phys[:, None, None]
                row_sum.index_add_(0, ir_c, act_blk)
                row_sum.index_add_(0, jr_c, act_blk.transpose(-1, -2))
                blocks.index_add_(0, read_idx[st:ed], act_blk)

                if self.use_charge_flux and self.has_ro_cf:
                    cf_sub = torch.nonzero(dr_c < self.charge_flux_cutoff, as_tuple=False).reshape(-1)
                    if cf_sub.numel() > 0:
                        cs, cd, cv = self._eval_cf_from_z(
                            hp,
                            z_ij.index_select(0, cf_sub),
                            z_ji.index_select(0, cf_sub),
                            ir_c.index_select(0, cf_sub),
                            jr_c.index_select(0, cf_sub),
                            dr_c.index_select(0, cf_sub),
                            ur_c.index_select(0, cf_sub),
                        )
                        cf_srcs.append(cs)
                        cf_dsts.append(cd)
                        cf_vecs.append(cv)

        diagonal = coul_diag - 0.5 * (row_sum + row_sum.transpose(-1, -2))

        # 6. Charge-Flux Polarization + Pre-Filtered (<6 A) ZBL
        if cf_srcs:
            pol_off, pol_diag = self._charge_flux_equal_batched(
                positions,
                charges,
                b_mols,
                n_atoms,
                node_owner,
                lay["local_atom"],
                lay["local_i"],
                lay["local_j"],
                lay["pair_mol"],
                torch.cat(cf_srcs, dim=0),
                torch.cat(cf_dsts, dim=0),
                torch.cat(cf_vecs, dim=0),
                backbone.coulomb_constant,
            )
            blocks = blocks + pol_off
            diagonal = diagonal + pol_diag

        if self.use_zbl and backbone.zbl_module is not None and p_bb > 0:
            # ZBL cutoff r_max = cov_r[Z_i] + cov_r[Z_j] <= 2 * 2.35 = 4.7 A < 6.0 A!
            # Evaluating ZBL only on the <6.0 A subset `bb_orig_idx` is 0-ULP bit-exact and 25x faster!
            bb_orig_idx = read_idx.index_select(0, bb_in_read)
            zbl_off_sub, zbl_diag = zbl_pair_blocks(
                positions,
                numbers,
                i_all.index_select(0, bb_orig_idx),
                j_all.index_select(0, bb_orig_idx),
                backbone.zbl_module,
                sizes=sizes_gpu,
                node_owner=node_owner,
            )
            blocks.index_add_(0, bb_orig_idx, zbl_off_sub)
            diagonal = diagonal + zbl_diag

        if as_tensor == "pair-blocks":
            return blocks, diagonal

        dense = fused_assemble_equal_dense(
            blocks, diagonal, lay["local_i"], lay["local_j"], lay["pair_mol"], b_mols, n_atoms
        )
        if as_tensor == "packed":
            return dense.reshape(-1)
        if as_tensor:
            return dense
        return list(dense.unbind(0))

    def _lookup_bb_fallback(self, edges_final, senders, receivers, ir, jr, n_total):
        gated_e = edges_final.float() * self.head.orb_edge_gate.float()
        bb_proj = _eval_tc_linear(gated_e, self.orb_edge_proj_pack)
        n_q = int(ir.numel())
        if senders.numel() == 0 or n_q == 0:
            z = bb_proj.new_zeros((n_q, 64))
            return z, z, bb_proj.new_zeros((n_q,))
        bb_keys, bb_order = (senders.long() * n_total + receivers.long()).sort()

        def _lk(a, b):
            q = a.long() * n_total + b.long()
            slot = torch.searchsorted(bb_keys, q).clamp_max(len(bb_keys) - 1)
            found = bb_keys.index_select(0, slot) == q
            f_idx = torch.nonzero(found, as_tuple=False).reshape(-1)
            val = bb_proj.new_zeros((n_q, 64))
            if f_idx.numel() > 0:
                val.index_copy_(0, f_idx, bb_proj.index_select(0, bb_order.index_select(0, slot.index_select(0, f_idx))))
            return val, found.float()

        e_ij, p_ij = _lk(ir, jr)
        e_ji, p_ji = _lk(jr, ir)
        return 0.5 * (e_ij + e_ji), 0.5 * (e_ij - e_ji), torch.maximum(p_ij, p_ji)

    # --------------------------------------------------------------------------
    # 100% STATIC-SHAPE ZERO-SYNC PIPELINE FOR END-TO-END CUDA GRAPH CAPTURE
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def forward_static_equal(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        cap_read_u: int,
        cap_msg_u: int,
        cap_bb_u: int,
        overflow_flag: torch.Tensor | None = None,
        *,
        lay: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        dense, ov_total = self.forward_static_equal_functional(
            backbone,
            positions,
            atomic_numbers,
            total_charge,
            spin_multiplicity,
            b_mols,
            n_atoms,
            cap_read_u,
            cap_msg_u,
            cap_bb_u,
            lay=lay,
        )
        if overflow_flag is not None:
            overflow_flag.copy_(ov_total)
        return dense

    @torch.no_grad()
    def forward_static_equal_functional(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        cap_read_u: int,
        cap_msg_u: int,
        cap_bb_u: int,
        *,
        lay: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """100% static-shape, purely functional zero-sync forward returning `(dense_hessians, overflow_count)`."""
        device = positions.device
        if lay is None:
            lay = equal_size_layout_cache(b_mols, n_atoms, str(device))
        i_all, j_all = lay["i"], lay["j"]
        node_owner = lay["node_owner"]
        sizes_gpu = lay["sizes_gpu"]
        n_total = b_mols * n_atoms
        p_all = int(i_all.numel())
        atom_valid = atomic_numbers > 0
        real_sizes_gpu = atom_valid.reshape(b_mols, n_atoms).sum(dim=1)

        ov_total = torch.zeros(1, device=device, dtype=torch.int32)
        if p_all == 0:
            return positions.new_zeros((b_mols, 3 * n_atoms, 3 * n_atoms)), ov_total

        pair_valid_atoms = atom_valid.index_select(0, i_all) & atom_valid.index_select(0, j_all)
        delta_ij = positions.index_select(0, j_all) - positions.index_select(0, i_all)
        dist_ij = delta_ij.norm(dim=-1)
        read_mask_all = pair_valid_atoms & (dist_ij < self.readout_cutoff)

        # 1. Static Readout (< 12 A) & Backbone (< 6 A) Compaction
        if cap_read_u >= p_all:
            read_idx = torch.arange(p_all, device=device, dtype=torch.long)
            read_valid = read_mask_all
            n_act_read = torch.full((1,), p_all, device=device, dtype=torch.int32)
        else:
            read_idx, read_valid, n_act_read, ov_r = compact_mask_static_functional(
                read_mask_all, cap_read_u
            )
            ov_total = ov_total + ov_r

        ir = i_all.index_select(0, read_idx)
        jr = j_all.index_select(0, read_idx)
        dr = dist_ij.index_select(0, read_idx)
        delta_r = delta_ij.index_select(0, read_idx)
        ur = torch.where(
            read_valid.unsqueeze(-1),
            delta_r / dr.clamp_min(1e-8).unsqueeze(-1),
            torch.zeros_like(delta_r),
        )

        bb_mask_in_read = read_valid & (dr < 6.0)
        if cap_bb_u >= cap_read_u:
            bb_in_read = torch.arange(cap_read_u, device=device, dtype=torch.long)
            bb_u_valid = bb_mask_in_read
        else:
            bb_in_read, bb_u_valid, _, ov_b = compact_mask_static_functional(bb_mask_in_read, cap_bb_u)
            ov_total = ov_total + ov_b

        bi = ir.index_select(0, bb_in_read)
        bj = jr.index_select(0, bb_in_read)
        bv = delta_r.index_select(0, bb_in_read)
        raw_s = torch.cat((bi, bj), dim=0)
        raw_r = torch.cat((bj, bi), dim=0)
        raw_v = torch.cat((bv, -bv), dim=0)
        bb_dir_valid = torch.cat((bb_u_valid, bb_u_valid), dim=0)

        # Purely functional static-shape per-sender `max_num_neighbors` (120) kNN truncation when n_atoms > k+1
        if self.max_num_neighbors > 0 and n_atoms > self.max_num_neighbors + 1:
            bd = dr.index_select(0, bb_in_read)
            raw_d = torch.cat((bd, bd), dim=0)
            m_dir = int(raw_s.numel())
            d_bits = raw_d.float().clamp_min(0.0).view(torch.int32).to(torch.int64)
            sentinel_sd = (int(n_total) << 32) | 0x7FFFFFFF
            key_sd = torch.where(
                bb_dir_valid,
                (raw_s.to(torch.int64) << 32) | d_bits,
                torch.full((m_dir,), sentinel_sd, device=device, dtype=torch.int64),
            )
            order_sd = torch.argsort(key_sd, stable=True)
            s_sd = raw_s.index_select(0, order_sd)
            val_sd = bb_dir_valid.index_select(0, order_sd)
            idx_sd = torch.arange(m_dir, device=device, dtype=torch.int64)
            is_first = torch.cat((idx_sd.new_ones(1, dtype=torch.bool), s_sd[1:] != s_sd[:-1]), dim=0)
            grp_start = torch.cummax(torch.where(is_first, idx_sd, idx_sd.new_zeros(1)), dim=0).values
            keep_sd = val_sd & ((idx_sd - grp_start) < self.max_num_neighbors)
            inv_order_sd = torch.argsort(order_sd)
            bb_dir_active = keep_sd.index_select(0, inv_order_sd)
        else:
            bb_dir_active = bb_dir_valid

        # Sort active directed backbone edges to the front in canonical (sender, receiver) order
        sentinel_key = int(n_total * n_total)
        raw_key = torch.where(bb_dir_active, raw_s * n_total + raw_r, torch.full_like(raw_s, sentinel_key))
        bb_perm = torch.argsort(raw_key, stable=True)
        bb_senders = raw_s.index_select(0, bb_perm)
        bb_receivers = raw_r.index_select(0, bb_perm)
        bb_vectors = raw_v.index_select(0, bb_perm)
        bb_sorted_valid = bb_dir_active.index_select(0, bb_perm)
        n_act_bb_dir = bb_sorted_valid.to(torch.int32).sum().unsqueeze(0)

        # 2. Frozen FP16/BF16/FP8-Fused Backbone
        orb_layers, edges_final, charges, per_atom_e = backbone.forward_core(
            atomic_numbers,
            bb_senders,
            bb_receivers,
            bb_vectors,
            node_owner,
            real_sizes_gpu,
            total_charge,
            spin_multiplicity,
            edge_valid=bb_sorted_valid,
            n_active_bb=n_act_bb_dir,
            atom_valid=atom_valid,
            allow_chunk=False,
        )

        gated_e = edges_final.float() * self.head.orb_edge_gate.float()
        bb_proj = _eval_tc_linear(gated_e, self.orb_edge_proj_pack)
        bb_proj = torch.where(bb_sorted_valid.unsqueeze(-1), bb_proj, torch.zeros_like(bb_proj))
        inv_bb_perm = torch.argsort(bb_perm)
        bb_raw = bb_proj.index_select(0, inv_bb_perm)
        p_bb_cap = int(bb_in_read.shape[0])
        e_ij_b = bb_raw[:p_bb_cap]
        e_ji_b = bb_raw[p_bb_cap:]
        act_ij = bb_dir_active[:p_bb_cap]
        act_ji = bb_dir_active[p_bb_cap:]
        pair_has_bb = act_ij | act_ji
        e_sym_b = torch.where(pair_has_bb.unsqueeze(-1), 0.5 * (e_ij_b + e_ji_b), torch.zeros_like(e_ij_b))
        e_anti_b = torch.where(pair_has_bb.unsqueeze(-1), 0.5 * (e_ij_b - e_ji_b), torch.zeros_like(e_ij_b))
        pres_b = torch.maximum(act_ij.float(), act_ji.float())

        if cap_bb_u >= cap_read_u:
            e_sym_u = e_sym_b
            e_anti_u = e_anti_b
            pres_u = pres_b
        else:
            e_sym_u = positions.new_zeros((cap_read_u, 64)).index_add(0, bb_in_read, e_sym_b)
            e_anti_u = positions.new_zeros((cap_read_u, 64)).index_add(0, bb_in_read, e_anti_b)
            pres_u = positions.new_zeros((cap_read_u,)).index_add(0, bb_in_read, pres_b)

        # 3. Electrostatics + Fixed-Charge Coulomb
        phi_c, efield, coul_off, coul_diag = self._electrostatics_and_coulomb_from_geom(
            positions,
            charges,
            i_all,
            j_all,
            delta_ij,
            dist_ij,
            node_owner,
            real_sizes_gpu,
            backbone.coulomb_constant,
            backbone.coulomb_sigma,
            atom_valid=atom_valid,
            pair_valid=pair_valid_atoms,
        )

        # 4. Node Init + Static < 7 A Message Passing
        numbers = atomic_numbers.long()
        h, z_emb, phi_scaled = self._init_node_state(
            numbers,
            orb_layers,
            charges,
            per_atom_e,
            phi_c,
            efield,
            node_owner,
            real_sizes_gpu,
            total_charge,
            spin_multiplicity,
        )

        msg_mask_in_read = read_valid & (dr < self.msg_cutoff)
        if cap_msg_u >= cap_read_u:
            msg_in_read = torch.arange(cap_read_u, device=device, dtype=torch.long)
            msg_u_valid = msg_mask_in_read
        else:
            msg_in_read, msg_u_valid, _, ov_m = compact_mask_static_functional(msg_mask_in_read, cap_msg_u)
            ov_total = ov_total + ov_m

        mi = ir.index_select(0, msg_in_read)
        mj = jr.index_select(0, msg_in_read)
        mr = dr.index_select(0, msg_in_read)
        mu = ur.index_select(0, msg_in_read)
        m_src = torch.cat((mi, mj), dim=0)
        m_dst = torch.cat((mj, mi), dim=0)
        m_dir_valid = torch.cat((msg_u_valid, msg_u_valid), dim=0)
        m_r = torch.cat((mr, mr), dim=0)
        m_u = torch.cat((mu, -mu), dim=0)
        m_env = torch.where(m_dir_valid, poly_envelope(m_r, self.msg_cutoff), torch.zeros_like(m_r))
        mr_rad = self.head.msg_radial(torch.where(msg_u_valid, mr, torch.ones_like(mr)))
        e_sym_m = e_sym_u.index_select(0, msg_in_read)
        e_anti_m = e_anti_u.index_select(0, msg_in_read)
        pres_m = pres_u.index_select(0, msg_in_read)
        z_ms = z_emb.index_select(0, m_src)
        z_md = z_emb.index_select(0, m_dst)
        q_ms = charges.index_select(0, m_src)
        q_md = charges.index_select(0, m_dst)
        p_ms = phi_scaled.index_select(0, m_src)
        p_md = phi_scaled.index_select(0, m_dst)
        m_cond = torch.cat(
            (
                torch.cat((mr_rad, mr_rad), dim=0),
                z_ms,
                z_md,
                torch.cat((e_sym_m, e_sym_m), dim=0),
                torch.cat((e_anti_m, -e_anti_m), dim=0),
                q_ms[:, None],
                q_md[:, None],
                (q_ms * q_md)[:, None],
                (p_ms - p_md)[:, None],
                torch.cat((pres_m, pres_m), dim=0)[:, None],
            ),
            dim=-1,
        )
        dst_ptr, dst_eid, dst_src = build_dst_csr_inference(
            m_src, m_dst, n_total, valid_mask=m_dir_valid
        )
        h_work = self._run_message_blocks(
            h, m_src, m_dst, m_u, m_cond, m_env, dst_ptr, dst_eid, dst_src, allow_chunk=False
        )

        # 5. Static Pair Readout V2 + Charge-Flux (< 6 A reuses bb_in_read!)
        hn_ro, _, _, _, _ = _fast_equiv_rms_norm(h_work, *self.ro_norm, out_dtype=torch.float32)
        hp = _eval_packed_equiv_linear(hn_ro, self.ro_lin_w)

        dr_safe = torch.where(read_valid, dr, torch.ones_like(dr))
        z_ir = z_emb.index_select(0, ir)
        z_jr = z_emb.index_select(0, jr)
        q_ir = charges.index_select(0, ir)
        q_jr = charges.index_select(0, jr)
        p_ir = phi_scaled.index_select(0, ir)
        p_jr = phi_scaled.index_select(0, jr)
        cond_even = torch.cat(
            (
                self.head.read_radial(dr_safe),
                0.5 * (z_ir + z_jr),
                e_sym_u,
                0.5 * (q_ir + q_jr)[:, None],
                (q_ir * q_jr)[:, None],
                pres_u[:, None],
            ),
            dim=-1,
        )
        cond_odd = torch.cat(
            (
                0.5 * (z_ir - z_jr),
                e_anti_u,
                0.5 * (q_ir - q_jr)[:, None],
                (p_ir - p_jr)[:, None],
            ),
            dim=-1,
        )

        act_read_arg = ir.new_empty((0,), dtype=torch.int32) if cap_read_u >= p_all else n_act_read
        inv_e, inv_o = undir_pair_inv_v2_norm_infer_op(
            hp, ir, jr, ur, act_read_arg, self.ro_even_eps, self.ro_odd_eps
        )
        direct, w_sym, w_asym, z_ij, z_ji = self._eval_pair_mlps_fast(inv_e, inv_o, cond_even, cond_odd)
        b_mat = undir_pair_block_v2_infer_op(hp, w_sym, w_asym, ir, jr, ur) * self.b_scale

        eye3 = torch.eye(3, device=device, dtype=torch.float32)[None]
        u32 = ur.float()
        e2 = u32[:, :, None] * u32[:, None, :] - (1.0 / 3.0) * eye3
        b_mat = b_mat + direct[:, 0, None, None] * eye3 + direct[:, 1, None, None] * e2

        w_phys = torch.where(
            read_valid,
            (1.0 / (1.0 + (dr_safe / self.decay_scale).pow(3))) * poly_envelope(dr_safe, self.readout_cutoff),
            torch.zeros_like(dr),
        )
        act_blk = b_mat * w_phys[:, None, None]

        row_sum = positions.new_zeros((n_total, 3, 3))
        row_sum.index_add_(0, ir, act_blk)
        row_sum.index_add_(0, jr, act_blk.transpose(-1, -2))
        diagonal = coul_diag - 0.5 * (row_sum + row_sum.transpose(-1, -2))
        blocks = coul_off.index_add(0, read_idx, act_blk)

        if self.use_charge_flux and self.has_ro_cf:
            # Note: charge_flux_cutoff == 6.0 A in V2, otherwise compact dr < charge_flux_cutoff
            if abs(self.charge_flux_cutoff - 6.0) < 1e-6:
                cf_idx_in_read = bb_in_read
                cf_val = bb_u_valid
            else:
                cf_idx_in_read, cf_val, _, ov_cf = compact_mask_static_functional(
                    read_valid & (dr < self.charge_flux_cutoff), cap_bb_u
                )
                ov_total = ov_total + ov_cf
            cf_i = ir.index_select(0, cf_idx_in_read)
            cf_j = jr.index_select(0, cf_idx_in_read)
            cf_r = torch.where(cf_val, dr.index_select(0, cf_idx_in_read), torch.ones_like(cf_val, dtype=torch.float32) * self.charge_flux_cutoff)
            cf_u = ur.index_select(0, cf_idx_in_read)
            cs, cd, cv = self._eval_cf_from_z(
                hp,
                z_ij.index_select(0, cf_idx_in_read),
                z_ji.index_select(0, cf_idx_in_read),
                cf_i,
                cf_j,
                cf_r,
                cf_u,
                cf_valid=cf_val,
            )
            pol_off, pol_diag = self._charge_flux_equal_batched(
                positions,
                charges,
                b_mols,
                n_atoms,
                node_owner,
                lay["local_atom"],
                lay["local_i"],
                lay["local_j"],
                lay["pair_mol"],
                cs,
                cd,
                cv,
                backbone.coulomb_constant,
                atom_valid=atom_valid,
                sizes_gpu=real_sizes_gpu,
            )
            blocks = blocks + pol_off
            diagonal = diagonal + pol_diag

        if self.use_zbl and backbone.zbl_module is not None:
            zbl_off_sub, zbl_diag = self._zbl_static_blocks(
                positions,
                numbers,
                bi,
                bj,
                bb_u_valid,
                backbone,
                real_sizes_gpu.clamp_min(1),
                node_owner,
            )
            bb_orig = read_idx.index_select(0, bb_in_read)
            blocks = blocks.index_add(0, bb_orig, zbl_off_sub)
            diagonal = diagonal + zbl_diag

        dense = fused_assemble_equal_dense(
            blocks, diagonal, lay["local_i"], lay["local_j"], lay["pair_mol"], b_mols, n_atoms
        )
        return dense, ov_total

    @torch.no_grad()
    def _head_only_from_bb_static_functional(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        orb_layers: list[torch.Tensor],
        edges_final: torch.Tensor,
        charges: torch.Tensor,
        per_atom_e: torch.Tensor,
        delta_ij: torch.Tensor,
        dist_ij: torch.Tensor,
        read_idx: torch.Tensor,
        read_valid: torch.Tensor,
        n_act_read: torch.Tensor,
        ir: torch.Tensor,
        jr: torch.Tensor,
        dr: torch.Tensor,
        ur: torch.Tensor,
        bb_in_read: torch.Tensor,
        bb_u_valid: torch.Tensor,
        bi: torch.Tensor,
        bj: torch.Tensor,
        bb_dir_active: torch.Tensor,
        bb_perm: torch.Tensor,
        bb_sorted_valid: torch.Tensor,
        ov_in: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        cap_read_u: int,
        cap_msg_u: int,
        cap_bb_u: int,
        lay: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure `@torch.no_grad()` Cartesian V2 Hessian head assembly reusing detached backbone outputs."""
        device = positions.device
        i_all, j_all = lay["i"], lay["j"]
        node_owner = lay["node_owner"]
        n_total = b_mols * n_atoms
        p_all = int(i_all.numel())
        ov_total = ov_in
        atom_valid = atomic_numbers > 0
        real_sizes_gpu = atom_valid.reshape(b_mols, n_atoms).sum(dim=1)
        pair_valid_atoms = atom_valid.index_select(0, i_all) & atom_valid.index_select(0, j_all)

        gated_e = edges_final.float() * self.head.orb_edge_gate.float()
        bb_proj = _eval_tc_linear(gated_e, self.orb_edge_proj_pack)
        bb_proj = torch.where(bb_sorted_valid.unsqueeze(-1), bb_proj, torch.zeros_like(bb_proj))
        inv_bb_perm = torch.argsort(bb_perm)
        bb_raw = bb_proj.index_select(0, inv_bb_perm)
        p_bb_cap = int(bb_in_read.shape[0])
        e_ij_b = bb_raw[:p_bb_cap]
        e_ji_b = bb_raw[p_bb_cap:]
        act_ij = bb_dir_active[:p_bb_cap]
        act_ji = bb_dir_active[p_bb_cap:]
        pair_has_bb = act_ij | act_ji
        e_sym_b = torch.where(pair_has_bb.unsqueeze(-1), 0.5 * (e_ij_b + e_ji_b), torch.zeros_like(e_ij_b))
        e_anti_b = torch.where(pair_has_bb.unsqueeze(-1), 0.5 * (e_ij_b - e_ji_b), torch.zeros_like(e_ij_b))
        pres_b = torch.maximum(act_ij.float(), act_ji.float())

        if cap_bb_u >= cap_read_u:
            e_sym_u = e_sym_b
            e_anti_u = e_anti_b
            pres_u = pres_b
        else:
            e_sym_u = positions.new_zeros((cap_read_u, 64)).index_add(0, bb_in_read, e_sym_b)
            e_anti_u = positions.new_zeros((cap_read_u, 64)).index_add(0, bb_in_read, e_anti_b)
            pres_u = positions.new_zeros((cap_read_u,)).index_add(0, bb_in_read, pres_b)

        phi_c, efield, coul_off, coul_diag = self._electrostatics_and_coulomb_from_geom(
            positions,
            charges,
            i_all,
            j_all,
            delta_ij,
            dist_ij,
            node_owner,
            real_sizes_gpu,
            backbone.coulomb_constant,
            backbone.coulomb_sigma,
            atom_valid=atom_valid,
            pair_valid=pair_valid_atoms,
        )

        numbers = atomic_numbers.long()
        h, z_emb, phi_scaled = self._init_node_state(
            numbers,
            orb_layers,
            charges,
            per_atom_e,
            phi_c,
            efield,
            node_owner,
            real_sizes_gpu,
            total_charge,
            spin_multiplicity,
        )

        msg_mask_in_read = read_valid & (dr < self.msg_cutoff)
        if cap_msg_u >= cap_read_u:
            msg_in_read = torch.arange(cap_read_u, device=device, dtype=torch.long)
            msg_u_valid = msg_mask_in_read
        else:
            msg_in_read, msg_u_valid, _, ov_m = compact_mask_static_functional(msg_mask_in_read, cap_msg_u)
            ov_total = ov_total + ov_m

        mi = ir.index_select(0, msg_in_read)
        mj = jr.index_select(0, msg_in_read)
        mr = dr.index_select(0, msg_in_read)
        mu = ur.index_select(0, msg_in_read)
        m_src = torch.cat((mi, mj), dim=0)
        m_dst = torch.cat((mj, mi), dim=0)
        m_dir_valid = torch.cat((msg_u_valid, msg_u_valid), dim=0)
        m_r = torch.cat((mr, mr), dim=0)
        m_u = torch.cat((mu, -mu), dim=0)
        m_env = torch.where(m_dir_valid, poly_envelope(m_r, self.msg_cutoff), torch.zeros_like(m_r))
        mr_rad = self.head.msg_radial(torch.where(msg_u_valid, mr, torch.ones_like(mr)))
        e_sym_m = e_sym_u.index_select(0, msg_in_read)
        e_anti_m = e_anti_u.index_select(0, msg_in_read)
        pres_m = pres_u.index_select(0, msg_in_read)
        z_ms = z_emb.index_select(0, m_src)
        z_md = z_emb.index_select(0, m_dst)
        q_ms = charges.index_select(0, m_src)
        q_md = charges.index_select(0, m_dst)
        p_ms = phi_scaled.index_select(0, m_src)
        p_md = phi_scaled.index_select(0, m_dst)
        m_cond = torch.cat(
            (
                torch.cat((mr_rad, mr_rad), dim=0),
                z_ms,
                z_md,
                torch.cat((e_sym_m, e_sym_m), dim=0),
                torch.cat((e_anti_m, -e_anti_m), dim=0),
                q_ms[:, None],
                q_md[:, None],
                (q_ms * q_md)[:, None],
                (p_ms - p_md)[:, None],
                torch.cat((pres_m, pres_m), dim=0)[:, None],
            ),
            dim=-1,
        )
        dst_ptr, dst_eid, dst_src = build_dst_csr_inference(
            m_src, m_dst, n_total, valid_mask=m_dir_valid
        )
        h_work = self._run_message_blocks(
            h, m_src, m_dst, m_u, m_cond, m_env, dst_ptr, dst_eid, dst_src, allow_chunk=False
        )

        hn_ro, _, _, _, _ = _fast_equiv_rms_norm(h_work, *self.ro_norm, out_dtype=torch.float32)
        hp = _eval_packed_equiv_linear(hn_ro, self.ro_lin_w)

        dr_safe = torch.where(read_valid, dr, torch.ones_like(dr))
        z_ir = z_emb.index_select(0, ir)
        z_jr = z_emb.index_select(0, jr)
        q_ir = charges.index_select(0, ir)
        q_jr = charges.index_select(0, jr)
        p_ir = phi_scaled.index_select(0, ir)
        p_jr = phi_scaled.index_select(0, jr)
        cond_even = torch.cat(
            (
                self.head.read_radial(dr_safe),
                0.5 * (z_ir + z_jr),
                e_sym_u,
                0.5 * (q_ir + q_jr)[:, None],
                (q_ir * q_jr)[:, None],
                pres_u[:, None],
            ),
            dim=-1,
        )
        cond_odd = torch.cat(
            (
                0.5 * (z_ir - z_jr),
                e_anti_u,
                0.5 * (q_ir - q_jr)[:, None],
                (p_ir - p_jr)[:, None],
            ),
            dim=-1,
        )

        act_read_arg = ir.new_empty((0,), dtype=torch.int32) if cap_read_u >= p_all else n_act_read
        inv_e, inv_o = undir_pair_inv_v2_norm_infer_op(
            hp, ir, jr, ur, act_read_arg, self.ro_even_eps, self.ro_odd_eps
        )
        direct, w_sym, w_asym, z_ij, z_ji = self._eval_pair_mlps_fast(inv_e, inv_o, cond_even, cond_odd)
        b_mat = undir_pair_block_v2_infer_op(hp, w_sym, w_asym, ir, jr, ur) * self.b_scale

        eye3 = torch.eye(3, device=device, dtype=torch.float32)[None]
        u32 = ur.float()
        e2 = u32[:, :, None] * u32[:, None, :] - (1.0 / 3.0) * eye3
        b_mat = b_mat + direct[:, 0, None, None] * eye3 + direct[:, 1, None, None] * e2

        w_phys = torch.where(
            read_valid,
            (1.0 / (1.0 + (dr_safe / self.decay_scale).pow(3))) * poly_envelope(dr_safe, self.readout_cutoff),
            torch.zeros_like(dr),
        )
        act_blk = b_mat * w_phys[:, None, None]

        row_sum = positions.new_zeros((n_total, 3, 3))
        row_sum.index_add_(0, ir, act_blk)
        row_sum.index_add_(0, jr, act_blk.transpose(-1, -2))
        diagonal = coul_diag - 0.5 * (row_sum + row_sum.transpose(-1, -2))
        blocks = coul_off.index_add(0, read_idx, act_blk)

        if self.use_charge_flux and self.has_ro_cf:
            if abs(self.charge_flux_cutoff - 6.0) < 1e-6:
                cf_idx_in_read = bb_in_read
                cf_val = bb_u_valid
            else:
                cf_idx_in_read, cf_val, _, ov_cf = compact_mask_static_functional(
                    read_valid & (dr < self.charge_flux_cutoff), cap_bb_u
                )
                ov_total = ov_total + ov_cf
            cf_i = ir.index_select(0, cf_idx_in_read)
            cf_j = jr.index_select(0, cf_idx_in_read)
            cf_r = torch.where(
                cf_val,
                dr.index_select(0, cf_idx_in_read),
                torch.ones_like(cf_val, dtype=torch.float32) * self.charge_flux_cutoff,
            )
            cf_u = ur.index_select(0, cf_idx_in_read)
            cs, cd, cv = self._eval_cf_from_z(
                hp,
                z_ij.index_select(0, cf_idx_in_read),
                z_ji.index_select(0, cf_idx_in_read),
                cf_i,
                cf_j,
                cf_r,
                cf_u,
                cf_valid=cf_val,
            )
            pol_off, pol_diag = self._charge_flux_equal_batched(
                positions,
                charges,
                b_mols,
                n_atoms,
                node_owner,
                lay["local_atom"],
                lay["local_i"],
                lay["local_j"],
                lay["pair_mol"],
                cs,
                cd,
                cv,
                backbone.coulomb_constant,
                atom_valid=atom_valid,
                sizes_gpu=real_sizes_gpu,
            )
            blocks = blocks + pol_off
            diagonal = diagonal + pol_diag

        if self.use_zbl and backbone.zbl_module is not None:
            zbl_off_sub, zbl_diag = self._zbl_static_blocks(
                positions,
                numbers,
                bi,
                bj,
                bb_u_valid,
                backbone,
                real_sizes_gpu.clamp_min(1),
                node_owner,
            )
            bb_orig = read_idx.index_select(0, bb_in_read)
            blocks = blocks.index_add(0, bb_orig, zbl_off_sub)
            diagonal = diagonal + zbl_diag

        dense = fused_assemble_equal_dense(
            blocks, diagonal, lay["local_i"], lay["local_j"], lay["pair_mol"], b_mols, n_atoms
        )
        return dense, ov_total

    def forward_ef_only_static_functional(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        cap_bb_u: int,
        *,
        lay: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Static-shape differentiable forward for standalone `(E, F)` (skips `<12 A` readout & `<7 A` message compaction!).

        Returns `(e_inter [B] (requires_grad), e_total_f64 [B], f_zbl [N_total, 3], overflow_count [1])`.
        """
        device = positions.device
        if lay is None:
            lay = equal_size_layout_cache(b_mols, n_atoms, str(device))
        i_all, j_all = lay["i"], lay["j"]
        node_owner = lay["node_owner"]
        n_total = b_mols * n_atoms
        p_all = int(i_all.numel())
        ov_total = torch.zeros(1, device=device, dtype=torch.int32)
        atom_valid = atomic_numbers > 0
        real_sizes_gpu = atom_valid.reshape(b_mols, n_atoms).sum(dim=1)

        if p_all == 0:
            orb_layers, edges_final, charges, per_atom_e = backbone.forward_core(
                atomic_numbers,
                i_all,
                j_all,
                positions.new_empty((0, 3)),
                node_owner,
                real_sizes_gpu,
                total_charge,
                spin_multiplicity,
                atom_valid=atom_valid,
                allow_chunk=False,
            )
            e_sr = (
                per_atom_e.sum().unsqueeze(0)
                if b_mols == 1
                else torch.zeros(b_mols, device=device, dtype=torch.float32).index_add(0, node_owner, per_atom_e)
            )
            with torch.no_grad():
                e_ref_atom = torch.where(
                    atom_valid,
                    backbone.e_ref_table.index_select(0, atomic_numbers.long()),
                    torch.zeros(n_total, device=device, dtype=torch.float64),
                )
                e_ref_sys = (
                    e_ref_atom.sum().unsqueeze(0)
                    if b_mols == 1
                    else torch.zeros(b_mols, device=device, dtype=torch.float64).index_add(0, node_owner, e_ref_atom)
                )
            return e_sr, e_sr.detach().double() + e_ref_sys, torch.zeros_like(positions), ov_total

        pair_valid_atoms = atom_valid.index_select(0, i_all) & atom_valid.index_select(0, j_all)
        delta_ij = positions.index_select(0, j_all) - positions.index_select(0, i_all)
        dist_ij = torch.sqrt((delta_ij * delta_ij).sum(dim=-1).clamp_min(1e-24))
        bb_mask_all = pair_valid_atoms & (dist_ij < 6.0)

        if cap_bb_u >= p_all:
            bb_idx = torch.arange(p_all, device=device, dtype=torch.long)
            bb_u_valid = bb_mask_all
        else:
            bb_idx, bb_u_valid, _, ov_b = compact_mask_static_functional(bb_mask_all, cap_bb_u)
            ov_total = ov_total + ov_b

        bi = i_all.index_select(0, bb_idx)
        bj = j_all.index_select(0, bb_idx)
        bv = delta_ij.index_select(0, bb_idx)
        raw_s = torch.cat((bi, bj), dim=0)
        raw_r = torch.cat((bj, bi), dim=0)
        raw_v = torch.cat((bv, -bv), dim=0)
        bb_dir_valid = torch.cat((bb_u_valid, bb_u_valid), dim=0)

        if self.max_num_neighbors > 0 and n_atoms > self.max_num_neighbors + 1:
            bd = dist_ij.index_select(0, bb_idx).detach()
            raw_d = torch.cat((bd, bd), dim=0)
            m_dir = int(raw_s.numel())
            d_bits = raw_d.float().clamp_min(0.0).view(torch.int32).to(torch.int64)
            sentinel_sd = (int(n_total) << 32) | 0x7FFFFFFF
            key_sd = torch.where(
                bb_dir_valid,
                (raw_s.to(torch.int64) << 32) | d_bits,
                torch.full((m_dir,), sentinel_sd, device=device, dtype=torch.int64),
            )
            order_sd = torch.argsort(key_sd, stable=True)
            s_sd = raw_s.index_select(0, order_sd)
            val_sd = bb_dir_valid.index_select(0, order_sd)
            idx_sd = torch.arange(m_dir, device=device, dtype=torch.int64)
            is_first = torch.cat((idx_sd.new_ones(1, dtype=torch.bool), s_sd[1:] != s_sd[:-1]), dim=0)
            grp_start = torch.cummax(torch.where(is_first, idx_sd, idx_sd.new_zeros(1)), dim=0).values
            keep_sd = val_sd & ((idx_sd - grp_start) < self.max_num_neighbors)
            inv_order_sd = torch.argsort(order_sd)
            bb_dir_active = keep_sd.index_select(0, inv_order_sd)
        else:
            bb_dir_active = bb_dir_valid

        sentinel_key = int(n_total * n_total)
        raw_key = torch.where(bb_dir_active, raw_s * n_total + raw_r, torch.full_like(raw_s, sentinel_key))
        bb_perm = torch.argsort(raw_key, stable=True)
        bb_senders = raw_s.index_select(0, bb_perm)
        bb_receivers = raw_r.index_select(0, bb_perm)
        bb_sorted_valid = bb_dir_active.index_select(0, bb_perm)
        bb_vectors = torch.where(
            bb_sorted_valid.unsqueeze(-1), raw_v.index_select(0, bb_perm), torch.zeros_like(raw_v)
        )
        n_act_bb_dir = bb_sorted_valid.to(torch.int32).sum().unsqueeze(0)

        _, _, charges, per_atom_e = backbone.forward_core(
            atomic_numbers,
            bb_senders,
            bb_receivers,
            bb_vectors,
            node_owner,
            real_sizes_gpu,
            total_charge,
            spin_multiplicity,
            edge_valid=bb_sorted_valid,
            n_active_bb=n_act_bb_dir,
            atom_valid=atom_valid,
            allow_chunk=False,
        )

        e_sr = (
            per_atom_e.sum().unsqueeze(0)
            if b_mols == 1
            else torch.zeros(b_mols, device=device, dtype=torch.float32).index_add(0, node_owner, per_atom_e)
        )
        if backbone.has_charges:
            q_pair = charges.index_select(0, i_all) * charges.index_select(0, j_all)
            safe_dist = torch.where(pair_valid_atoms, dist_ij, torch.ones_like(dist_ij))
            if backbone.coulomb_sigma is None:
                c_pair = q_pair / safe_dist
            else:
                inv_s = 1.0 / (float(backbone.coulomb_sigma) * math.sqrt(2.0))
                c_pair = q_pair * torch.erf(safe_dist * inv_s) / safe_dist
            c_pair = torch.where(pair_valid_atoms, c_pair, torch.zeros_like(c_pair))
            if b_mols == 1:
                e_coul = (float(backbone.coulomb_constant) * c_pair.sum()).unsqueeze(0)
            else:
                e_coul = float(backbone.coulomb_constant) * torch.zeros(
                    b_mols, device=device, dtype=torch.float32
                ).index_add(0, lay["pair_mol"], c_pair)
            e_inter = e_sr + e_coul
        else:
            e_inter = e_sr

        with torch.no_grad():
            p_bb_cap = int(bb_idx.shape[0])
            act_ij = bb_dir_active[:p_bb_cap]
            act_ji = bb_dir_active[p_bb_cap:]
            pair_has_bb = act_ij | act_ji
            if backbone.zbl_module is not None:
                w_pair = 0.5 * (act_ij.to(torch.float64) + act_ji.to(torch.float64))
                e_zbl_f64, f_zbl = self._zbl_static_energy_forces(
                    positions.detach(),
                    atomic_numbers,
                    bi,
                    bj,
                    w_pair,
                    pair_has_bb,
                    backbone,
                    b_mols,
                    real_sizes_gpu.clamp_min(1),
                    node_owner,
                )
            else:
                e_zbl_f64 = torch.zeros(b_mols, device=device, dtype=torch.float64)
                f_zbl = torch.zeros_like(positions)

            e_ref_atom = torch.where(
                atom_valid,
                backbone.e_ref_table.index_select(0, atomic_numbers.long()),
                torch.zeros(n_total, device=device, dtype=torch.float64),
            )
            e_ref_sys = (
                e_ref_atom.sum().unsqueeze(0)
                if b_mols == 1
                else torch.zeros(b_mols, device=device, dtype=torch.float64).index_add(0, node_owner, e_ref_atom)
            )
            e_total_f64 = e_inter.detach().double() + e_zbl_f64 + e_ref_sys

        return e_inter, e_total_f64, f_zbl, ov_total

    def forward_ef_for_efh_static_functional(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        cap_read_u: int,
        cap_bb_u: int,
        *,
        lay: dict[str, Any] | None = None,
    ):
        """Single-pass static differentiable backbone + `(E, F)` forward returning detached features for V2 Hessian head."""
        device = positions.device
        if lay is None:
            lay = equal_size_layout_cache(b_mols, n_atoms, str(device))
        i_all, j_all = lay["i"], lay["j"]
        node_owner = lay["node_owner"]
        n_total = b_mols * n_atoms
        p_all = int(i_all.numel())
        ov_total = torch.zeros(1, device=device, dtype=torch.int32)
        atom_valid = atomic_numbers > 0
        real_sizes_gpu = atom_valid.reshape(b_mols, n_atoms).sum(dim=1)
        pair_valid_atoms = (
            atom_valid.index_select(0, i_all) & atom_valid.index_select(0, j_all)
            if p_all > 0
            else atom_valid.new_empty((0,))
        )

        delta_ij = positions.index_select(0, j_all) - positions.index_select(0, i_all)
        dist_ij = torch.sqrt((delta_ij * delta_ij).sum(dim=-1).clamp_min(1e-24))

        with torch.no_grad():
            dist_det = dist_ij.detach()
            delta_det = delta_ij.detach()
            read_mask_all = pair_valid_atoms & (dist_det < self.readout_cutoff)
            if cap_read_u >= p_all:
                read_idx = torch.arange(p_all, device=device, dtype=torch.long)
                read_valid = read_mask_all
                n_act_read = torch.full((1,), p_all, device=device, dtype=torch.int32)
            else:
                read_idx, read_valid, n_act_read, ov_r = compact_mask_static_functional(
                    read_mask_all, cap_read_u
                )
                ov_total = ov_total + ov_r

            ir = i_all.index_select(0, read_idx)
            jr = j_all.index_select(0, read_idx)
            dr = dist_det.index_select(0, read_idx)
            delta_r_det = delta_det.index_select(0, read_idx)
            ur = torch.where(
                read_valid.unsqueeze(-1),
                delta_r_det / dr.clamp_min(1e-8).unsqueeze(-1),
                torch.zeros_like(delta_r_det),
            )

            bb_mask_in_read = read_valid & (dr < 6.0)
            if cap_bb_u >= cap_read_u:
                bb_in_read = torch.arange(cap_read_u, device=device, dtype=torch.long)
                bb_u_valid = bb_mask_in_read
            else:
                bb_in_read, bb_u_valid, _, ov_b = compact_mask_static_functional(bb_mask_in_read, cap_bb_u)
                ov_total = ov_total + ov_b

            bi = ir.index_select(0, bb_in_read)
            bj = jr.index_select(0, bb_in_read)
            raw_s = torch.cat((bi, bj), dim=0)
            raw_r = torch.cat((bj, bi), dim=0)
            bb_dir_valid = torch.cat((bb_u_valid, bb_u_valid), dim=0)

            if self.max_num_neighbors > 0 and n_atoms > self.max_num_neighbors + 1:
                bd = dr.index_select(0, bb_in_read)
                raw_d = torch.cat((bd, bd), dim=0)
                m_dir = int(raw_s.numel())
                d_bits = raw_d.float().clamp_min(0.0).view(torch.int32).to(torch.int64)
                sentinel_sd = (int(n_total) << 32) | 0x7FFFFFFF
                key_sd = torch.where(
                    bb_dir_valid,
                    (raw_s.to(torch.int64) << 32) | d_bits,
                    torch.full((m_dir,), sentinel_sd, device=device, dtype=torch.int64),
                )
                order_sd = torch.argsort(key_sd, stable=True)
                s_sd = raw_s.index_select(0, order_sd)
                val_sd = bb_dir_valid.index_select(0, order_sd)
                idx_sd = torch.arange(m_dir, device=device, dtype=torch.int64)
                is_first = torch.cat((idx_sd.new_ones(1, dtype=torch.bool), s_sd[1:] != s_sd[:-1]), dim=0)
                grp_start = torch.cummax(torch.where(is_first, idx_sd, idx_sd.new_zeros(1)), dim=0).values
                keep_sd = val_sd & ((idx_sd - grp_start) < self.max_num_neighbors)
                inv_order_sd = torch.argsort(order_sd)
                bb_dir_active = keep_sd.index_select(0, inv_order_sd)
            else:
                bb_dir_active = bb_dir_valid

            sentinel_key = int(n_total * n_total)
            raw_key = torch.where(bb_dir_active, raw_s * n_total + raw_r, torch.full_like(raw_s, sentinel_key))
            bb_perm = torch.argsort(raw_key, stable=True)
            bb_senders = raw_s.index_select(0, bb_perm)
            bb_receivers = raw_r.index_select(0, bb_perm)
            bb_sorted_valid = bb_dir_active.index_select(0, bb_perm)
            n_act_bb_dir = bb_sorted_valid.to(torch.int32).sum().unsqueeze(0)

        # Differentiable edge vectors from `positions` -> `bb_vectors`
        raw_bb_vec = positions.index_select(0, bb_receivers) - positions.index_select(0, bb_senders)
        bb_vectors = torch.where(bb_sorted_valid.unsqueeze(-1), raw_bb_vec, torch.zeros_like(raw_bb_vec))
        orb_layers, edges_final, charges, per_atom_e = backbone.forward_core(
            atomic_numbers,
            bb_senders,
            bb_receivers,
            bb_vectors,
            node_owner,
            real_sizes_gpu,
            total_charge,
            spin_multiplicity,
            edge_valid=bb_sorted_valid,
            n_active_bb=n_act_bb_dir,
            atom_valid=atom_valid,
            allow_chunk=False,
        )

        e_sr = (
            per_atom_e.sum().unsqueeze(0)
            if b_mols == 1
            else torch.zeros(b_mols, device=device, dtype=torch.float32).index_add(0, node_owner, per_atom_e)
        )
        if backbone.has_charges and p_all > 0:
            q_pair = charges.index_select(0, i_all) * charges.index_select(0, j_all)
            safe_dist = torch.where(pair_valid_atoms, dist_ij, torch.ones_like(dist_ij))
            if backbone.coulomb_sigma is None:
                c_pair = q_pair / safe_dist
            else:
                inv_s = 1.0 / (float(backbone.coulomb_sigma) * math.sqrt(2.0))
                c_pair = q_pair * torch.erf(safe_dist * inv_s) / safe_dist
            c_pair = torch.where(pair_valid_atoms, c_pair, torch.zeros_like(c_pair))
            if b_mols == 1:
                e_coul = (float(backbone.coulomb_constant) * c_pair.sum()).unsqueeze(0)
            else:
                e_coul = float(backbone.coulomb_constant) * torch.zeros(
                    b_mols, device=device, dtype=torch.float32
                ).index_add(0, lay["pair_mol"], c_pair)
            e_inter = e_sr + e_coul
        else:
            e_inter = e_sr

        with torch.no_grad():
            p_bb_cap = int(bb_in_read.shape[0])
            act_ij = bb_dir_active[:p_bb_cap]
            act_ji = bb_dir_active[p_bb_cap:]
            pair_has_bb = act_ij | act_ji
            if backbone.zbl_module is not None and p_bb_cap > 0:
                w_pair = 0.5 * (act_ij.to(torch.float64) + act_ji.to(torch.float64))
                e_zbl_f64, f_zbl = self._zbl_static_energy_forces(
                    positions.detach(),
                    atomic_numbers,
                    bi,
                    bj,
                    w_pair,
                    pair_has_bb,
                    backbone,
                    b_mols,
                    real_sizes_gpu.clamp_min(1),
                    node_owner,
                )
            else:
                e_zbl_f64 = torch.zeros(b_mols, device=device, dtype=torch.float64)
                f_zbl = torch.zeros_like(positions)

            e_ref_atom = torch.where(
                atom_valid,
                backbone.e_ref_table.index_select(0, atomic_numbers.long()),
                torch.zeros(n_total, device=device, dtype=torch.float64),
            )
            e_ref_sys = (
                e_ref_atom.sum().unsqueeze(0)
                if b_mols == 1
                else torch.zeros(b_mols, device=device, dtype=torch.float64).index_add(0, node_owner, e_ref_atom)
            )
            e_total_f64 = e_inter.detach().double() + e_zbl_f64 + e_ref_sys

        return (
            e_inter,
            e_total_f64,
            f_zbl,
            [t.detach() for t in orb_layers],
            edges_final.detach(),
            charges.detach(),
            per_atom_e.detach(),
            delta_det,
            dist_det,
            read_idx,
            read_valid,
            n_act_read,
            ir,
            jr,
            dr,
            ur,
            bb_in_read,
            bb_u_valid,
            bi,
            bj,
            bb_dir_active,
            bb_perm,
            bb_sorted_valid,
            ov_total,
        )

    def _ef_subbatch_dynamic_equal(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        return_features: bool = False,
    ):
        """Differentiable dynamic-shape `(E, F)` (and optional detached features) on an equal-size batch."""
        device = positions.device
        lay = equal_size_layout_cache(b_mols, n_atoms, str(device))
        i_all, j_all = lay["i"], lay["j"]
        node_owner = lay["node_owner"]
        sizes_gpu = lay["sizes_gpu"]
        n_total = b_mols * n_atoms
        p_all = int(i_all.numel())

        pos_req = positions.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            if p_all > 0:
                delta_ij = pos_req.index_select(0, j_all) - pos_req.index_select(0, i_all)
                dist_ij = torch.sqrt((delta_ij * delta_ij).sum(dim=-1).clamp_min(1e-24))
            else:
                delta_ij = pos_req.new_empty((0, 3))
                dist_ij = pos_req.new_empty((0,))

            with torch.no_grad():
                dist_det = dist_ij.detach()
                bb_u_idx = torch.nonzero(dist_det < 6.0, as_tuple=False).reshape(-1)
                p_bb = int(bb_u_idx.numel())
                keep_raw_mask: torch.Tensor | None = None
                if p_bb > 0:
                    bi = i_all.index_select(0, bb_u_idx)
                    bj = j_all.index_select(0, bb_u_idx)
                    raw_s = torch.cat((bi, bj), dim=0)
                    raw_r = torch.cat((bj, bi), dim=0)

                    need_knn = False
                    if self.max_num_neighbors > 0 and n_atoms > self.max_num_neighbors + 1:
                        deg = torch.zeros(n_total, device=device, dtype=torch.int32)
                        deg.scatter_add_(0, raw_s, torch.ones_like(raw_s, dtype=torch.int32))
                        need_knn = bool((deg > self.max_num_neighbors).any())

                    if need_knn:
                        bd = dist_det.index_select(0, bb_u_idx)
                        raw_d = torch.cat((bd, bd), dim=0)
                        m_dir = int(raw_s.numel())
                        d_bits = raw_d.float().clamp_min(0.0).view(torch.int32).to(torch.int64)
                        key_sd = (raw_s.to(torch.int64) << 32) | d_bits
                        order_sd = torch.argsort(key_sd, stable=True)
                        s_sd = raw_s.index_select(0, order_sd)
                        idx_sd = torch.arange(m_dir, device=device, dtype=torch.int64)
                        is_first = torch.cat((idx_sd.new_ones(1, dtype=torch.bool), s_sd[1:] != s_sd[:-1]), dim=0)
                        grp_start = torch.cummax(torch.where(is_first, idx_sd, idx_sd.new_zeros(1)), dim=0).values
                        keep_sd = (idx_sd - grp_start) < self.max_num_neighbors
                        kept_raw = order_sd.masked_select(keep_sd)
                        keep_raw_mask = torch.zeros(m_dir, device=device, dtype=torch.bool)
                        keep_raw_mask.index_fill_(0, kept_raw, True)

                        sub_s = raw_s.index_select(0, kept_raw)
                        sub_r = raw_r.index_select(0, kept_raw)
                        sub_perm = torch.argsort(sub_s * n_total + sub_r, stable=True)
                        bb_senders = sub_s.index_select(0, sub_perm)
                        bb_receivers = sub_r.index_select(0, sub_perm)
                        bb_to_raw = kept_raw.index_select(0, sub_perm)
                    else:
                        bb_to_raw = torch.argsort(raw_s * n_total + raw_r, stable=True)
                        bb_senders = raw_s.index_select(0, bb_to_raw)
                        bb_receivers = raw_r.index_select(0, bb_to_raw)
                else:
                    bi = i_all.new_empty((0,))
                    bj = i_all.new_empty((0,))
                    bb_senders = i_all.new_empty((0,))
                    bb_receivers = i_all.new_empty((0,))
                    bb_to_raw = i_all.new_empty((0,))

            bb_vectors = (
                pos_req.index_select(0, bb_receivers) - pos_req.index_select(0, bb_senders)
                if bb_senders.numel() > 0
                else pos_req.new_empty((0, 3))
            )
            orb_layers, edges_final, charges, per_atom_e = backbone.forward_core(
                atomic_numbers,
                bb_senders,
                bb_receivers,
                bb_vectors,
                node_owner,
                sizes_gpu,
                total_charge,
                spin_multiplicity,
                allow_chunk=False,
            )

            e_sr = (
                per_atom_e.sum().unsqueeze(0)
                if b_mols == 1
                else torch.zeros(b_mols, device=device, dtype=torch.float32).index_add(0, node_owner, per_atom_e)
            )
            if backbone.has_charges and p_all > 0:
                q_pair = charges.index_select(0, i_all) * charges.index_select(0, j_all)
                if backbone.coulomb_sigma is None:
                    c_pair = q_pair / dist_ij
                else:
                    inv_s = 1.0 / (float(backbone.coulomb_sigma) * math.sqrt(2.0))
                    c_pair = q_pair * torch.erf(dist_ij * inv_s) / dist_ij
                if b_mols == 1:
                    e_coul = (float(backbone.coulomb_constant) * c_pair.sum()).unsqueeze(0)
                else:
                    e_coul = float(backbone.coulomb_constant) * torch.zeros(
                        b_mols, device=device, dtype=torch.float32
                    ).index_add(0, lay["pair_mol"], c_pair)
                e_inter = e_sr + e_coul
            else:
                e_inter = e_sr

            if e_inter.requires_grad:
                g_pos = torch.autograd.grad(e_inter.sum(), pos_req, create_graph=False)[0]
                f_inter = -g_pos.detach()
            else:
                f_inter = torch.zeros_like(positions)

        with torch.no_grad():
            if backbone.zbl_module is not None and p_bb > 0:
                if keep_raw_mask is not None:
                    w_pair = 0.5 * (
                        keep_raw_mask[:p_bb].to(torch.float64) + keep_raw_mask[p_bb:].to(torch.float64)
                    )
                else:
                    w_pair = torch.ones(p_bb, device=device, dtype=torch.float64)
                pair_valid = torch.ones(p_bb, device=device, dtype=torch.bool)
                e_zbl_f64, f_zbl = self._zbl_static_energy_forces(
                    positions.detach(),
                    atomic_numbers,
                    bi,
                    bj,
                    w_pair,
                    pair_valid,
                    backbone,
                    b_mols,
                    sizes_gpu,
                    node_owner,
                )
            else:
                e_zbl_f64 = torch.zeros(b_mols, device=device, dtype=torch.float64)
                f_zbl = torch.zeros_like(positions)

            e_ref_atom = backbone.e_ref_table.index_select(0, atomic_numbers.long())
            e_ref_sys = (
                e_ref_atom.sum().unsqueeze(0)
                if b_mols == 1
                else torch.zeros(b_mols, device=device, dtype=torch.float64).index_add(0, node_owner, e_ref_atom)
            )
            e_total_f64 = e_inter.detach().double() + e_zbl_f64 + e_ref_sys
            forces_b = (f_inter + f_zbl).reshape(b_mols, n_atoms, 3)

        if not return_features:
            return e_total_f64, forces_b

        return (
            e_total_f64,
            forces_b,
            [t.detach() for t in orb_layers],
            edges_final.detach(),
            charges.detach(),
            per_atom_e.detach(),
            bb_u_idx,
            bb_to_raw,
            keep_raw_mask,
        )

    def forward_ef_dynamic_equal(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        atom_budget: int = 2800,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """High-throughput dynamic-shape `(E, F)` across arbitrary `B` (streamed so `B=128, N=350` stays < 8 GiB VRAM)."""
        eff_budget = (
            min(int(atom_budget), int(self.dynamic_atom_budget))
            if self.dynamic_atom_budget > 0
            else int(atom_budget)
        )
        if b_mols * n_atoms <= eff_budget or b_mols == 1 or eff_budget <= 0:
            return self._ef_subbatch_dynamic_equal(
                backbone, positions, atomic_numbers, total_charge, spin_multiplicity, b_mols, n_atoms
            )
        sub_b = max(1, eff_budget // max(1, n_atoms))
        e_out = torch.empty((b_mols,), device=positions.device, dtype=torch.float64)
        f_out = positions.new_empty((b_mols, n_atoms, 3))
        for m0 in range(0, b_mols, sub_b):
            m1 = min(m0 + sub_b, b_mols)
            a0, a1 = m0 * n_atoms, m1 * n_atoms
            e_c, f_c = self._ef_subbatch_dynamic_equal(
                backbone,
                positions[a0:a1],
                atomic_numbers[a0:a1],
                total_charge[m0:m1],
                spin_multiplicity[m0:m1],
                m1 - m0,
                n_atoms,
            )
            e_out[m0:m1] = e_c
            f_out[m0:m1] = f_c
        return e_out, f_out

    def forward_efh_dynamic_equal(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        as_tensor: bool | str = True,
        rigid_table: torch.Tensor | None = None,
        rigid_gate: nn.Module | None = None,
        rigid_steps: int = 6,
        atom_budget: int = 2800,
    ):
        """Single-backbone-pass dynamic `(E, F, H)` (streamed across molecule tiles so B=128, N=350 stays < 8 GiB VRAM)."""
        tile_budget = (
            min(int(atom_budget), int(self.dynamic_atom_budget))
            if self.dynamic_atom_budget > 0
            else int(atom_budget)
        )
        if (
            tile_budget > 0
            and b_mols > 1
            and (b_mols * n_atoms) > tile_budget
            and as_tensor != "pair-blocks"
        ):
            sub_b = max(1, tile_budget // max(n_atoms, 1))
            if sub_b < b_mols:
                dim3 = 3 * n_atoms
                energies_out = torch.empty((b_mols,), device=positions.device, dtype=torch.float64)
                forces_out = positions.new_empty((b_mols, n_atoms, 3))
                dense_out = positions.new_empty((b_mols, dim3, dim3))
                for m0 in range(0, b_mols, sub_b):
                    m1 = min(m0 + sub_b, b_mols)
                    a0, a1 = m0 * n_atoms, m1 * n_atoms
                    e_t, f_t, h_t = self._forward_efh_dynamic_equal_tile(
                        backbone,
                        positions[a0:a1],
                        atomic_numbers[a0:a1],
                        total_charge[m0:m1],
                        spin_multiplicity[m0:m1],
                        m1 - m0,
                        n_atoms,
                        as_tensor=True,
                        rigid_table=rigid_table,
                        rigid_gate=rigid_gate,
                        rigid_steps=rigid_steps,
                        atom_budget=atom_budget,
                    )
                    energies_out[m0:m1] = e_t
                    forces_out[m0:m1] = f_t
                    dense_out[m0:m1] = h_t
                if as_tensor == "packed":
                    return energies_out, forces_out, dense_out.reshape(-1)
                if as_tensor:
                    return energies_out, forces_out, dense_out
                return energies_out, list(forces_out.unbind(0)), list(dense_out.unbind(0))

        return self._forward_efh_dynamic_equal_tile(
            backbone,
            positions,
            atomic_numbers,
            total_charge,
            spin_multiplicity,
            b_mols,
            n_atoms,
            as_tensor=as_tensor,
            rigid_table=rigid_table,
            rigid_gate=rigid_gate,
            rigid_steps=rigid_steps,
            atom_budget=atom_budget,
        )

    def _forward_efh_dynamic_equal_tile(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        as_tensor: bool | str = True,
        rigid_table: torch.Tensor | None = None,
        rigid_gate: nn.Module | None = None,
        rigid_steps: int = 6,
        atom_budget: int = 8192,
    ):
        device = positions.device
        sub_b = b_mols if (b_mols * n_atoms <= atom_budget or b_mols == 1) else max(1, atom_budget // max(1, n_atoms))

        e_all: list[torch.Tensor] = []
        f_all: list[torch.Tensor] = []
        orb_chunks: list[list[torch.Tensor]] = [[] for _ in range(backbone.num_orb_layers)]
        charges_chunks: list[torch.Tensor] = []
        pae_chunks: list[torch.Tensor] = []
        bb_proj_raw_chunks: list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor | None]] = []

        for m0 in range(0, b_mols, sub_b):
            m1 = min(m0 + sub_b, b_mols)
            cur_b = m1 - m0
            a0, a1 = m0 * n_atoms, m1 * n_atoms
            e_c, f_c, orb_c, edges_c, q_c, pae_c, bb_u_idx_c, bb_to_raw_c, keep_mask_c = (
                self._ef_subbatch_dynamic_equal(
                    backbone,
                    positions[a0:a1],
                    atomic_numbers[a0:a1],
                    total_charge[m0:m1],
                    spin_multiplicity[m0:m1],
                    cur_b,
                    n_atoms,
                    return_features=True,
                )
            )
            e_all.append(e_c)
            f_all.append(f_c)
            for li, t_l in enumerate(orb_c):
                orb_chunks[li].append(t_l)
            charges_chunks.append(q_c)
            pae_chunks.append(pae_c)
            p_bb_c = int(bb_u_idx_c.numel())
            if p_bb_c > 0 and edges_c.numel() > 0:
                with torch.no_grad():
                    gated_e = edges_c.float() * self.head.orb_edge_gate.float()
                    bb_proj_c = _eval_tc_linear(gated_e, self.orb_edge_proj_pack)
                    bb_raw_c = bb_proj_c.new_zeros((2 * p_bb_c, 64))
                    bb_raw_c.index_copy_(0, bb_to_raw_c, bb_proj_c)
            else:
                bb_raw_c = positions.new_zeros((0, 64))
            bb_proj_raw_chunks.append((m0, cur_b, bb_u_idx_c, bb_raw_c, keep_mask_c))

        with torch.no_grad():
            energies = torch.cat(e_all, dim=0)
            forces_b = torch.cat(f_all, dim=0)
            orb_layers = [torch.cat(ch, dim=0) for ch in orb_chunks]
            charges = torch.cat(charges_chunks, dim=0)
            per_atom_e = torch.cat(pae_chunks, dim=0)

            lay = equal_size_layout_cache(b_mols, n_atoms, str(device))
            i_all, j_all = lay["i"], lay["j"]
            node_owner = lay["node_owner"]
            sizes_gpu = lay["sizes_gpu"]
            n_total = b_mols * n_atoms
            p_all = int(i_all.numel())
            p_per_mol = n_atoms * (n_atoms - 1) // 2

            if p_all > 0:
                delta_ij = positions.index_select(0, j_all) - positions.index_select(0, i_all)
                dist_ij = delta_ij.norm(dim=-1)
            else:
                delta_ij = positions.new_empty((0, 3))
                dist_ij = positions.new_empty((0,))

            read_idx = torch.nonzero(dist_ij < self.readout_cutoff, as_tuple=False).reshape(-1)
            n_read_u = int(read_idx.numel())
            ir = i_all.index_select(0, read_idx)
            jr = j_all.index_select(0, read_idx)
            dr = dist_ij.index_select(0, read_idx)
            delta_r = delta_ij.index_select(0, read_idx)
            ur = delta_r / dr.clamp_min(1e-8).unsqueeze(-1)
            bb_in_read = torch.nonzero(dr < 6.0, as_tuple=False).reshape(-1)
            p_bb = int(bb_in_read.numel())

            e_sym_u = positions.new_zeros((n_read_u, 64))
            e_anti_u = positions.new_zeros((n_read_u, 64))
            pres_u = positions.new_zeros((n_read_u,))
            if p_bb > 0:
                # Scatter each sub-batch's <6 A projected edge features onto global pair slots, then gather at read_idx[bb_in_read]
                e_sym_list: list[torch.Tensor] = []
                e_anti_list: list[torch.Tensor] = []
                pres_list: list[torch.Tensor] = []
                for _, _, bb_u_idx_c, bb_raw_c, keep_mask_c in bb_proj_raw_chunks:
                    pc = int(bb_u_idx_c.numel())
                    if pc == 0:
                        continue
                    e_ij_b = bb_raw_c[:pc]
                    e_ji_b = bb_raw_c[pc:]
                    e_sym_list.append(0.5 * (e_ij_b + e_ji_b))
                    e_anti_list.append(0.5 * (e_ij_b - e_ji_b))
                    if keep_mask_c is not None:
                        pres_list.append(torch.maximum(keep_mask_c[:pc].float(), keep_mask_c[pc:].float()))
                    else:
                        pres_list.append(positions.new_ones((pc,)))
                if e_sym_list:
                    e_sym_u.index_copy_(0, bb_in_read, torch.cat(e_sym_list, dim=0))
                    e_anti_u.index_copy_(0, bb_in_read, torch.cat(e_anti_list, dim=0))
                    pres_u.index_copy_(0, bb_in_read, torch.cat(pres_list, dim=0))

            phi_c, efield, coul_off, coul_diag = self._electrostatics_and_coulomb_from_geom(
                positions, charges, i_all, j_all, delta_ij, dist_ij,
                node_owner, sizes_gpu, backbone.coulomb_constant, backbone.coulomb_sigma,
            )

            numbers = atomic_numbers.long()
            h, z_emb, phi_scaled = self._init_node_state(
                numbers, orb_layers, charges, per_atom_e, phi_c, efield,
                node_owner, sizes_gpu, total_charge, spin_multiplicity,
            )

            msg_u = torch.nonzero(dr < self.msg_cutoff, as_tuple=False).reshape(-1)
            if msg_u.numel() > 0:
                mi, mj = ir.index_select(0, msg_u), jr.index_select(0, msg_u)
                mr, mu = dr.index_select(0, msg_u), ur.index_select(0, msg_u)
                m_src = torch.cat((mi, mj), dim=0)
                m_dst = torch.cat((mj, mi), dim=0)
                m_r = torch.cat((mr, mr), dim=0)
                m_u = torch.cat((mu, -mu), dim=0)
                m_env = poly_envelope(m_r, self.msg_cutoff)
                mr_rad = self.head.msg_radial(mr)
                e_sym_m = e_sym_u.index_select(0, msg_u)
                e_anti_m = e_anti_u.index_select(0, msg_u)
                pres_m = pres_u.index_select(0, msg_u)
                z_ms = z_emb.index_select(0, m_src)
                z_md = z_emb.index_select(0, m_dst)
                q_ms = charges.index_select(0, m_src)
                q_md = charges.index_select(0, m_dst)
                p_ms = phi_scaled.index_select(0, m_src)
                p_md = phi_scaled.index_select(0, m_dst)
                m_cond = torch.cat(
                    (
                        torch.cat((mr_rad, mr_rad), dim=0),
                        z_ms,
                        z_md,
                        torch.cat((e_sym_m, e_sym_m), dim=0),
                        torch.cat((e_anti_m, -e_anti_m), dim=0),
                        q_ms[:, None],
                        q_md[:, None],
                        (q_ms * q_md)[:, None],
                        (p_ms - p_md)[:, None],
                        torch.cat((pres_m, pres_m), dim=0)[:, None],
                    ),
                    dim=-1,
                )
                dst_ptr, dst_eid, dst_src = build_dst_csr_inference(m_src, m_dst, n_total)
            else:
                m_src = i_all.new_empty((0,))
                m_dst = i_all.new_empty((0,))
                m_u = positions.new_empty((0, 3))
                m_cond = positions.new_empty((0, self.msg_cond_dim))
                m_env = positions.new_empty((0,))
                dst_ptr = torch.zeros(n_total + 1, device=device, dtype=torch.int32)
                dst_eid = dst_src = torch.empty(0, device=device, dtype=torch.int32)

            h_work = self._run_message_blocks(
                h, m_src, m_dst, m_u, m_cond, m_env, dst_ptr, dst_eid, dst_src, allow_chunk=True
            )

            hn_ro, _, _, _, _ = _fast_equiv_rms_norm(h_work, *self.ro_norm, out_dtype=torch.float32)
            hp = _eval_packed_equiv_linear(hn_ro, self.ro_lin_w)

            blocks = coul_off
            row_sum = positions.new_zeros((n_total, 3, 3))
            cf_srcs: list[torch.Tensor] = []
            cf_dsts: list[torch.Tensor] = []
            cf_vecs: list[torch.Tensor] = []
            empty_act = ir.new_empty((0,), dtype=torch.int32)
            eye3 = torch.eye(3, device=device, dtype=torch.float32)[None]

            if n_read_u > 0:
                for st in range(0, n_read_u, self.readout_pair_chunk):
                    ed = min(st + self.readout_pair_chunk, n_read_u)
                    ir_c = ir[st:ed]
                    jr_c = jr[st:ed]
                    dr_c = dr[st:ed]
                    ur_c = ur[st:ed]
                    z_ir = z_emb.index_select(0, ir_c)
                    z_jr = z_emb.index_select(0, jr_c)
                    q_ir = charges.index_select(0, ir_c)
                    q_jr = charges.index_select(0, jr_c)
                    p_ir = phi_scaled.index_select(0, ir_c)
                    p_jr = phi_scaled.index_select(0, jr_c)

                    cond_even = torch.cat(
                        (
                            self.head.read_radial(dr_c),
                            0.5 * (z_ir + z_jr),
                            e_sym_u[st:ed],
                            0.5 * (q_ir + q_jr)[:, None],
                            (q_ir * q_jr)[:, None],
                            pres_u[st:ed, None],
                        ),
                        dim=-1,
                    )
                    cond_odd = torch.cat(
                        (
                            0.5 * (z_ir - z_jr),
                            e_anti_u[st:ed],
                            0.5 * (q_ir - q_jr)[:, None],
                            (p_ir - p_jr)[:, None],
                        ),
                        dim=-1,
                    )

                    inv_e, inv_o = undir_pair_inv_v2_norm_infer_op(
                        hp, ir_c, jr_c, ur_c, empty_act, self.ro_even_eps, self.ro_odd_eps
                    )
                    pair_mlps_fn = getattr(self, "_compiled_pair_mlps_dyn", None) or self._eval_pair_mlps_fast
                    direct, w_sym, w_asym, z_ij, z_ji = pair_mlps_fn(inv_e, inv_o, cond_even, cond_odd)
                    b_mat = undir_pair_block_v2_infer_op(hp, w_sym, w_asym, ir_c, jr_c, ur_c) * self.b_scale

                    u32 = ur_c.float()
                    e2 = u32[:, :, None] * u32[:, None, :] - (1.0 / 3.0) * eye3
                    b_mat = b_mat + direct[:, 0, None, None] * eye3 + direct[:, 1, None, None] * e2

                    w_phys = (1.0 / (1.0 + (dr_c / self.decay_scale).pow(3))) * poly_envelope(
                        dr_c, self.readout_cutoff
                    )
                    act_blk = b_mat * w_phys[:, None, None]
                    row_sum.index_add_(0, ir_c, act_blk)
                    row_sum.index_add_(0, jr_c, act_blk.transpose(-1, -2))
                    blocks.index_add_(0, read_idx[st:ed], act_blk)

                    if self.use_charge_flux and self.has_ro_cf:
                        cf_sub = torch.nonzero(dr_c < self.charge_flux_cutoff, as_tuple=False).reshape(-1)
                        if cf_sub.numel() > 0:
                            cs, cd, cv = self._eval_cf_from_z(
                                hp,
                                z_ij.index_select(0, cf_sub),
                                z_ji.index_select(0, cf_sub),
                                ir_c.index_select(0, cf_sub),
                                jr_c.index_select(0, cf_sub),
                                dr_c.index_select(0, cf_sub),
                                ur_c.index_select(0, cf_sub),
                            )
                            cf_srcs.append(cs)
                            cf_dsts.append(cd)
                            cf_vecs.append(cv)

            diagonal = coul_diag - 0.5 * (row_sum + row_sum.transpose(-1, -2))
            if cf_srcs:
                pol_off, pol_diag = self._charge_flux_equal_batched(
                    positions,
                    charges,
                    b_mols,
                    n_atoms,
                    node_owner,
                    lay["local_atom"],
                    lay["local_i"],
                    lay["local_j"],
                    lay["pair_mol"],
                    torch.cat(cf_srcs, dim=0),
                    torch.cat(cf_dsts, dim=0),
                    torch.cat(cf_vecs, dim=0),
                    backbone.coulomb_constant,
                )
                blocks = blocks + pol_off
                diagonal = diagonal + pol_diag

            if self.use_zbl and backbone.zbl_module is not None and p_bb > 0:
                bb_orig_idx = read_idx.index_select(0, bb_in_read)
                zbl_off_sub, zbl_diag = zbl_pair_blocks(
                    positions,
                    numbers,
                    i_all.index_select(0, bb_orig_idx),
                    j_all.index_select(0, bb_orig_idx),
                    backbone.zbl_module,
                    sizes=sizes_gpu,
                    node_owner=node_owner,
                )
                blocks.index_add_(0, bb_orig_idx, zbl_off_sub)
                diagonal = diagonal + zbl_diag

            if as_tensor == "pair-blocks" and rigid_table is None:
                return energies, forces_b, (blocks, diagonal)

            dense = fused_assemble_equal_dense(
                blocks, diagonal, lay["local_i"], lay["local_j"], lay["pair_mol"], b_mols, n_atoms
            )
            if rigid_table is not None:
                dense = fast_rigid_project_equal(
                    dense,
                    positions.reshape(b_mols, n_atoms, 3),
                    forces_b,
                    numbers.reshape(b_mols, n_atoms),
                    rigid_table,
                    gate=rigid_gate,
                    steps=rigid_steps,
                )

            if as_tensor == "packed":
                return energies, forces_b, dense.reshape(-1)
            if as_tensor:
                return energies, forces_b, dense
            return energies, list(forces_b.unbind(0)), list(dense.unbind(0))

    @staticmethod
    def _zbl_static_energy_forces(
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        ia: torch.Tensor,
        ja: torch.Tensor,
        w_pair: torch.Tensor,
        pair_valid: torch.Tensor,
        backbone: FusedOrbBackbone,
        b_mols: int,
        sizes_gpu: torch.Tensor,
        node_owner: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """100% static-shape analytical FP64 ZBL pair energy `[B]` and conservative forces `[N_total, 3]`."""
        device = positions.device
        n_atoms_tot = int(positions.shape[0])
        m = int(ia.numel())
        if m == 0:
            return (
                torch.zeros(b_mols, device=device, dtype=torch.float64),
                torch.zeros_like(positions),
            )

        a_pref = backbone.zbl_a_pref
        a_exp = backbone.zbl_a_exp
        p_val = backbone.zbl_p_val
        cov_radii = backbone.zbl_cov_radii
        c_vec = backbone.zbl_c_vec
        d_vec = backbone.zbl_d_vec

        pos64 = positions.double()
        da = pos64.index_select(0, ia) - pos64.index_select(0, ja)
        r_raw = torch.linalg.norm(da, dim=-1)

        z_idx = atomic_numbers.long() + 1
        zu_i = z_idx.index_select(0, ia)
        zv_i = z_idx.index_select(0, ja)
        rm = cov_radii.index_select(0, zu_i) + cov_radii.index_select(0, zv_i)
        active = pair_valid & (r_raw > 0.0) & (r_raw < rm) & (w_pair > 0.0)

        ra = torch.where(active, r_raw, torch.ones_like(r_raw))
        rm_safe = torch.where(active, rm, torch.full_like(rm, 2.0))
        zu = zu_i.double()
        zv = zv_i.double()

        a_screen = (a_pref * 0.529) / (torch.pow(zu, a_exp) + torch.pow(zv, a_exp))
        inv_a = 1.0 / a_screen
        exp_term = torch.exp(-d_vec * (ra * inv_a).unsqueeze(0))
        c_exp = c_vec * exp_term
        phi = c_exp.sum(dim=0)
        dphi = (-d_vec * c_exp).sum(dim=0) * inv_a

        k_zz = 14.3996 * zu * zv
        inv_r = 1.0 / ra
        inv_r2 = inv_r * inv_r
        v_raw = k_zz * inv_r * phi
        dv_raw = k_zz * (-inv_r2 * phi + inv_r * dphi)

        A = 0.5 * (p_val + 1.0) * (p_val + 2.0)
        B = p_val * (p_val + 2.0)
        C = 0.5 * p_val * (p_val + 1.0)
        inv_rm = 1.0 / rm_safe
        t = ra * inv_rm
        tp_m1 = torch.pow(t, p_val - 1.0)
        tp = tp_m1 * t
        tp_1 = tp * t
        tp_2 = tp_1 * t

        env = 1.0 - A * tp + B * tp_1 - C * tp_2
        denv = (-A * p_val * tp_m1 + B * (p_val + 1.0) * tp - C * (p_val + 2.0) * tp_1) * inv_rm

        pair_owner = node_owner.index_select(0, ia)
        scale = w_pair
        if backbone.zbl_node_agg == "mean":
            sizes_d = sizes_gpu.to(dtype=torch.float64)
            scale = scale / sizes_d.index_select(0, pair_owner)

        v_pair = torch.where(active, (v_raw * env) * scale, torch.zeros_like(v_raw))
        dv_pair = torch.where(active, (dv_raw * env + v_raw * denv) * scale, torch.zeros_like(dv_raw))

        if b_mols == 1:
            e_zbl = v_pair.sum().unsqueeze(0)
        else:
            e_zbl = torch.zeros(b_mols, device=device, dtype=torch.float64).index_add(0, pair_owner, v_pair)

        unit = da * inv_r[:, None]
        f_vec = (-dv_pair)[:, None] * unit  # Force on ia from ja: -dV/dx_ia = -V'(r) * (x_ia - x_ja)/r
        f_zbl64 = torch.zeros((n_atoms_tot, 3), device=device, dtype=torch.float64)
        f_zbl64.index_add_(0, ia, f_vec)
        f_zbl64.index_add_(0, ja, -f_vec)
        return e_zbl, f_zbl64.to(positions.dtype)

    @staticmethod
    def _zbl_static_blocks(
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        ia: torch.Tensor,
        ja: torch.Tensor,
        pair_valid: torch.Tensor,
        backbone: FusedOrbBackbone,
        sizes_gpu: torch.Tensor,
        node_owner: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """100% static-shape (zero `nonzero`, fullgraph-compile safe) analytical FP64 ZBL pair blocks."""
        orig_dtype = positions.dtype
        device = positions.device
        n_atoms = int(positions.shape[0])
        m = int(ia.numel())
        if m == 0:
            return positions.new_zeros((0, 3, 3)), positions.new_zeros((n_atoms, 3, 3))

        a_pref = backbone.zbl_a_pref
        a_exp = backbone.zbl_a_exp
        p_val = backbone.zbl_p_val
        cov_radii = backbone.zbl_cov_radii
        c_vec = backbone.zbl_c_vec
        d_vec = backbone.zbl_d_vec
        eye = backbone.zbl_eye64

        pos64 = positions.double()
        da = pos64.index_select(0, ia) - pos64.index_select(0, ja)
        r_raw = torch.linalg.norm(da, dim=-1)

        z_idx = atomic_numbers.long() + 1
        zu_i = z_idx.index_select(0, ia)
        zv_i = z_idx.index_select(0, ja)
        rm = cov_radii.index_select(0, zu_i) + cov_radii.index_select(0, zv_i)
        active = pair_valid & (r_raw > 0.0) & (r_raw < rm)

        ra = torch.where(active, r_raw, torch.ones_like(r_raw))
        rm_safe = torch.where(active, rm, torch.full_like(rm, 2.0))
        zu = zu_i.double()
        zv = zv_i.double()

        a_screen = (a_pref * 0.529) / (torch.pow(zu, a_exp) + torch.pow(zv, a_exp))
        inv_a = 1.0 / a_screen
        exp_term = torch.exp(-d_vec * (ra * inv_a).unsqueeze(0))
        c_exp = c_vec * exp_term
        phi = c_exp.sum(dim=0)
        dphi = (-d_vec * c_exp).sum(dim=0) * inv_a
        d2phi = ((d_vec * d_vec) * c_exp).sum(dim=0) * (inv_a * inv_a)

        k_zz = 14.3996 * zu * zv
        inv_r = 1.0 / ra
        inv_r2 = inv_r * inv_r
        inv_r3 = inv_r2 * inv_r
        v_raw = k_zz * inv_r * phi
        dv_raw = k_zz * (-inv_r2 * phi + inv_r * dphi)
        d2v_raw = k_zz * (2.0 * inv_r3 * phi - 2.0 * inv_r2 * dphi + inv_r * d2phi)

        A = 0.5 * (p_val + 1.0) * (p_val + 2.0)
        B = p_val * (p_val + 2.0)
        C = 0.5 * p_val * (p_val + 1.0)
        inv_rm = 1.0 / rm_safe
        t = ra * inv_rm
        tp_m2 = torch.pow(t, p_val - 2.0)
        tp_m1 = tp_m2 * t
        tp = tp_m1 * t
        tp_1 = tp * t
        tp_2 = tp_1 * t

        env = 1.0 - A * tp + B * tp_1 - C * tp_2
        denv = (-A * p_val * tp_m1 + B * (p_val + 1.0) * tp - C * (p_val + 2.0) * tp_1) * inv_rm
        d2env = (
            -A * p_val * (p_val - 1.0) * tp_m2
            + B * (p_val + 1.0) * p_val * tp_m1
            - C * (p_val + 2.0) * (p_val + 1.0) * tp
        ) * (inv_rm * inv_rm)

        dv = dv_raw * env + v_raw * denv
        d2v = d2v_raw * env + 2.0 * dv_raw * denv + v_raw * d2env
        if backbone.zbl_node_agg == "mean":
            sizes_d = sizes_gpu.to(dtype=torch.float64)
            scale = 1.0 / sizes_d.index_select(0, node_owner.index_select(0, ia))
            dv = dv * scale
            d2v = d2v * scale

        unit = da * inv_r[:, None]
        outer = unit[:, :, None] * unit[:, None, :]
        b_ii = (d2v - dv * inv_r)[:, None, None] * outer + (dv * inv_r)[:, None, None] * eye[None]
        b_ii = torch.where(active[:, None, None], b_ii, torch.zeros_like(b_ii))

        diag_blocks = torch.zeros((n_atoms, 3, 3), device=device, dtype=torch.float64)
        diag_blocks.index_add_(0, ia, b_ii)
        diag_blocks.index_add_(0, ja, b_ii)
        return (-b_ii).to(orig_dtype), diag_blocks.to(orig_dtype)


# ==============================================================================
# PART 3: PURE-TENSOR RIGID PROJECTION, END-TO-END CUDA GRAPH ENGINE & PREDICTOR
# ==============================================================================


def _fast_basis_pure_tensor(
    x: torch.Tensor,
    f: torch.Tensor,
    z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-tensor FP64 rigid-motion basis `(Q [B, 3N, 6], Y [B, 3N, 6])` with zero cuSOLVER/SVD calls.

    Exploits exact block-diagonality `[tr, rot(x)]^T [tr, rot(x)] = blkdiag(N_valid * I_3, I_rot_3x3)`
    after centroid centering, diagonalizing `I_rot_3x3` via 8 unrolled cyclic Jacobi sweeps (< 1e-15 vs SVD,
    rank-deficient safe for colinear molecules like CO2/N2 and single atoms).
    """
    b_sz, _, _ = x.shape
    mask = (z > 0).unsqueeze(-1).to(x.dtype)
    n_val = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    eye = torch.eye(3, device=x.device, dtype=x.dtype)

    xc = (x - (x * mask).sum(dim=1, keepdim=True) / n_val) * mask
    fc = (f - (f * mask).sum(dim=1, keepdim=True) / n_val) * mask
    rx = torch.linalg.cross(eye[None, None], xc[:, :, None, :]).mT.flatten(1, 2)
    br = (-torch.linalg.cross(eye[None, None], fc[:, :, None, :]).mT).flatten(1, 2)

    tr = (mask[..., None] * eye).flatten(1, 2)
    d_tr = n_val.squeeze(-1).sqrt().expand(b_sz, 3)
    has_atoms = (mask.sum(dim=1).squeeze(-1) > 0.5)[:, None]
    q_tr = torch.where(has_atoms[:, None, :], tr / d_tr[:, None, :], torch.zeros_like(tr))
    y_tr = torch.zeros_like(q_tr)

    g = rx.mT @ rx
    v = eye.unsqueeze(0).expand(b_sz, 3, 3).clone()
    pairs = ((0, 1, 2), (0, 2, 1), (1, 2, 0))
    for _ in range(8):
        for p, q_idx, r_idx in pairs:
            g_pp = g[:, p, p]
            g_qq = g[:, q_idx, q_idx]
            g_pq = g[:, p, q_idx]
            active = g_pq.abs() > 1e-30
            tau = (g_qq - g_pp) / torch.where(active, 2.0 * g_pq, torch.ones_like(g_pq))
            t = torch.where(
                tau >= 0.0,
                1.0 / (tau + torch.sqrt(1.0 + tau * tau)),
                -1.0 / (-tau + torch.sqrt(1.0 + tau * tau)),
            )
            t = torch.where(active, t, torch.zeros_like(t))
            c = torch.rsqrt(1.0 + t * t)
            s = t * c

            n_pp = c * c * g_pp - 2.0 * s * c * g_pq + s * s * g_qq
            n_qq = s * s * g_pp + 2.0 * s * c * g_pq + c * c * g_qq
            g_pr = g[:, p, r_idx]
            g_qr = g[:, q_idx, r_idx]
            n_pr = c * g_pr - s * g_qr
            n_qr = s * g_pr + c * g_qr
            z_off = torch.zeros_like(g_pq)

            rows = [None, None, None]
            row_p = [None, None, None]
            row_p[p], row_p[q_idx], row_p[r_idx] = n_pp, z_off, n_pr
            row_q = [None, None, None]
            row_q[p], row_q[q_idx], row_q[r_idx] = z_off, n_qq, n_qr
            row_r = [None, None, None]
            row_r[p], row_r[q_idx], row_r[r_idx] = n_pr, n_qr, g[:, r_idx, r_idx]
            rows[p] = torch.stack(row_p, dim=-1)
            rows[q_idx] = torch.stack(row_q, dim=-1)
            rows[r_idx] = torch.stack(row_r, dim=-1)
            g = torch.stack(rows, dim=-2)

            vp, vq, vr = v[:, :, p], v[:, :, q_idx], v[:, :, r_idx]
            cols = [None, None, None]
            cols[p] = c[:, None] * vp - s[:, None] * vq
            cols[q_idx] = s[:, None] * vp + c[:, None] * vq
            cols[r_idx] = vr
            v = torch.stack(cols, dim=-1)

    evals = torch.diagonal(g, dim1=-2, dim2=-1).clamp_min(0.0)
    d_rot = torch.sqrt(evals)
    d_max = torch.maximum(d_tr.amax(dim=-1, keepdim=True), d_rot.amax(dim=-1, keepdim=True))
    keep_tr = (d_tr > d_max * 1e-7) & has_atoms
    keep_rot = d_rot > d_max * 1e-7

    q_tr = q_tr * keep_tr[:, None, :]
    inv_d_rot = torch.where(keep_rot, 1.0 / d_rot.clamp_min(1e-10), torch.zeros_like(d_rot))
    q_rot = (rx @ v) * inv_d_rot[:, None, :]
    y_rot = (br @ v) * inv_d_rot[:, None, :]

    q_all = torch.cat((q_tr, q_rot), dim=-1)
    y_all = torch.cat((y_tr, y_rot), dim=-1)
    t_mat = q_all.mT @ y_all
    return q_all, y_all - q_all @ ((t_mat - t_mat.mT) * 0.5)


def _spd_inv_6x6(m: torch.Tensor) -> torch.Tensor:
    """Pure-tensor unrolled `6x6` Cholesky inverse (zero cuSOLVER/MAGMA calls, 100% TorchInductor-fusible)."""
    eps = torch.finfo(m.dtype).tiny
    l_mat: list[list[Any]] = [[None] * 6 for _ in range(6)]
    for i in range(6):
        for j in range(i + 1):
            s = m[..., i, j]
            for k in range(j):
                s = s - l_mat[i][k] * l_mat[j][k]
            if i == j:
                l_mat[i][i] = torch.sqrt(s.clamp_min(eps))
            else:
                l_mat[i][j] = s / l_mat[j][j]

    z_mat: list[list[Any]] = [[None] * 6 for _ in range(6)]
    z0 = torch.zeros_like(m[..., 0, 0])
    o1 = torch.ones_like(z0)
    for i in range(6):
        for j in range(i + 1):
            s = o1 if i == j else z0
            for k in range(j, i):
                s = s - l_mat[i][k] * z_mat[k][j]
            z_mat[i][j] = s / l_mat[i][i]

    rows: list[list[Any]] = []
    for i in range(6):
        row: list[Any] = []
        for j in range(6):
            if j < i:
                row.append(rows[j][i])
            else:
                s = z_mat[j][i] * z_mat[j][j]
                for k in range(j + 1, 6):
                    s = s + z_mat[k][i] * z_mat[k][j]
                row.append(s)
        rows.append(row)
    return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)


def _fast_rigid_weights(
    x: torch.Tensor,
    z: torch.Tensor,
    table_f64: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = (z == 1).long()
    diff = x[:, :, None] - x[:, None]
    d = torch.sqrt((diff * diff).sum(dim=-1))
    v = (4.0 * d + 0.5).clamp(1.0, 31.0)
    i = v.long().clamp_max(30)
    a = v - i.to(x.dtype)
    a = a.square() * (3.0 - 2.0 * a)
    ix = 32 * (g[:, :, None] + g[:, None])
    t = table_f64.log()
    flat_shape = ix.shape
    t_ix = t.index_select(0, ix.reshape(-1)).reshape(flat_shape)
    t_lo = t.index_select(0, (ix + i).reshape(-1)).reshape(flat_shape)
    t_hi = t.index_select(0, (ix + i + 1).reshape(-1)).reshape(flat_shape)
    w = torch.where(d == 0.0, t_ix, torch.lerp(t_lo, t_hi, a)).exp() / table_f64[0]
    return w, d


def fast_rigid_project_equal(
    hessian: torch.Tensor,
    positions_b: torch.Tensor,
    forces_b: torch.Tensor,
    z_b: torch.Tensor,
    table_f64: torch.Tensor,
    *,
    gate: nn.Module | None = None,
    steps: int = 6,
) -> torch.Tensor:
    """Zero-cuSOLVER, TorchInductor & CUDAGraph-safe force-consistent `RigidProjection` on `[B, 3N, 3N]`."""
    single = hessian.ndim == 2
    if single:
        hessian = hessian.unsqueeze(0)
        positions_b = positions_b.unsqueeze(0)
        forces_b = forces_b.unsqueeze(0)
        z_b = z_b.unsqueeze(0)

    dtype = torch.float64 if hessian.dtype == torch.float64 else torch.float32
    b_sz, n_at = positions_b.shape[:2]
    x64 = positions_b.double()
    f64 = forces_b.double()
    t64 = table_f64.double()
    q64, y64 = _fast_basis_pure_tensor(x64, f64, z_b)
    w64, d64 = _fast_rigid_weights(x64, z_b, t64)
    atom_valid = z_b > 0
    pair_valid = atom_valid[:, :, None] & atom_valid[:, None, :]
    w64 = torch.where(pair_valid, w64, torch.zeros_like(w64))
    if gate is not None:
        w = gate(hessian.float(), z_b, forces_b.float(), d64.float(), w64.float()).to(dtype)
        w = torch.where(pair_valid, w, torch.zeros_like(w))
    else:
        w = w64.to(dtype)

    q = q64.to(dtype)
    y = y64.to(dtype)
    h = hessian.to(dtype)
    s = (h + h.mT) * 0.5

    # Preconditioner inverse in FP64 via unrolled 6x6 Cholesky (zero cuSOLVER!) -> cast to solve dtype
    atom64 = q64.reshape(b_sz, n_at, 3, 6)
    gram64 = (w64 @ (atom64.mT @ atom64).flatten(2)).reshape(b_sz, n_at, 6, 6)
    ridge64 = gram64.diagonal(dim1=-2, dim2=-1).amax(-1, keepdim=True) * torch.finfo(dtype).eps
    inactive64 = (q64.square().sum(1) < 0.5).to(torch.float64)
    dummy_atom64 = (~atom_valid).to(torch.float64).unsqueeze(-1)
    inv = _spd_inv_6x6(gram64 + torch.diag_embed(inactive64[:, None, :] + dummy_atom64 + ridge64)).to(dtype)

    def _pre(r_in: torch.Tensor) -> torch.Tensor:
        return (r_in.reshape(b_sz, n_at, 3, 6) @ inv).reshape_as(r_in)

    def _apply(p_in: torch.Tensor) -> torch.Tensor:
        c = p_in @ q.mT
        return ((c + c.mT).reshape(b_sz, n_at, 3, n_at, 3) * w[:, :, None, :, None]).reshape_as(s)

    def _dot(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return (left * right).sum((1, 2), keepdim=True)

    r = y - s @ q
    p = _pre(r)
    rr = _dot(r, p)
    sol = torch.zeros_like(p)
    for _ in range(steps):
        v = _apply(p) @ q
        den = _dot(p, v)
        alpha = torch.where(den > 1e-18, rr / den.clamp_min(1e-18), torch.zeros_like(den))
        sol = sol + alpha * p
        r = r - alpha * v
        g_vec = _pre(r)
        nxt = _dot(r, g_vec)
        p = g_vec + (nxt / rr.clamp_min(1e-18)) * p
        rr = nxt

    mat = s + _apply(sol)
    e = y - mat @ q
    m = e @ q.mT
    out = mat + m + m.mT - q @ (q.mT @ e) @ q.mT
    res = 0.5 * (out + out.mT)
    return res[0] if single else res


@dataclass
class _CapturedGraphEntry:
    b_mols: int
    n_atoms: int
    cap_read_u: int
    cap_msg_u: int
    cap_bb_u: int
    can_overflow: bool
    graph: Any  # torch.cuda.CUDAGraph | None
    compiled_fn: Any
    static_pos: torch.Tensor
    static_z: torch.Tensor
    static_q: torch.Tensor
    static_s: torch.Tensor
    static_overflow_gpu: torch.Tensor
    pinned_overflow_cpu: torch.Tensor
    static_out: torch.Tensor


@dataclass
class _CapturedEFGraphEntry:
    b_mols: int
    n_atoms: int
    cap_bb_u: int
    can_overflow: bool
    graph: Any
    compiled_fn: Any
    static_pos: torch.Tensor
    static_z: torch.Tensor
    static_q: torch.Tensor
    static_s: torch.Tensor
    static_overflow_gpu: torch.Tensor
    pinned_overflow_cpu: torch.Tensor
    static_e: torch.Tensor
    static_f: torch.Tensor


@dataclass
class _CapturedEFHGraphEntry:
    b_mols: int
    n_atoms: int
    cap_read_u: int
    cap_msg_u: int
    cap_bb_u: int
    do_proj: bool
    can_overflow: bool
    graph: Any
    static_pos: torch.Tensor
    static_z: torch.Tensor
    static_q: torch.Tensor
    static_s: torch.Tensor
    static_overflow_gpu: torch.Tensor
    pinned_overflow_cpu: torch.Tensor
    static_e: torch.Tensor
    static_f: torch.Tensor
    static_h: torch.Tensor


RAGGED_ATOM_BUCKETS: tuple[int, ...] = (16, 32, 48, 64, 96, 128, 192, 256, 384, 512)


def _pick_atom_bucket(max_n: int, buckets: tuple[int, ...] = RAGGED_ATOM_BUCKETS) -> int:
    for b in buckets:
        if b >= max_n:
            return b
    return max_n


class FastHIPOrbPredictor:
    """High-speed inference orchestrator combining FusedOrbBackbone, FusedCartesianHeadInference,
    single-pass `(E, F)` & `(E, F, H + RigidProjection)`, bucketed ragged `CUDAGraph`s, and streamed sub-batching.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        backbone_dtype: str | torch.dtype = "fp16",
        head_dtype: str | torch.dtype = "bf16",
        precision_mode: str = "auto",
        use_compile: bool = True,
        use_cuda_graphs: bool = True,
        use_ragged_bucket_graphs: bool = True,
        ragged_atom_buckets: tuple[int, ...] = RAGGED_ATOM_BUCKETS,
        cuda_graph_max_batch: int = 8,
        cuda_graph_max_total_atoms: int = 2800,
        dynamic_atom_budget: int = 1400,
        readout_pair_chunk: int = 65_536,
        backbone_edge_chunk: int = 262_144,
        msg_edge_chunk: int = 262_144,
        rigid_table: Any = None,
        rigid_gate_state: dict | None = None,
        project_rigid: bool = False,
        rigid_steps: int = 6,
    ):
        self.model = model
        self.device = next(model.head.parameters()).device
        self.precision_mode = str(precision_mode).lower().strip()
        self.bb_lin_mode, self.msg_lin_mode, self.ro_lin_mode = _resolve_linear_modes(
            backbone_dtype, head_dtype, precision_mode, device=self.device
        )
        if self.device.type == "cuda" and any(
            m in ("fp16_ozaki2", "fp8_ozaki3", "fp8_ozaki2")
            for m in (self.bb_lin_mode, self.msg_lin_mode, self.ro_lin_mode)
        ):
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
        self.use_compile = bool(use_compile and self.device.type == "cuda")
        self.use_cuda_graphs = bool(use_cuda_graphs and self.device.type == "cuda")
        self.use_ragged_bucket_graphs = bool(use_ragged_bucket_graphs)
        self.ragged_atom_buckets = tuple(int(x) for x in ragged_atom_buckets)
        self.cuda_graph_max_batch = int(cuda_graph_max_batch)
        self.cuda_graph_max_total_atoms = int(cuda_graph_max_total_atoms)
        self.dynamic_atom_budget = int(dynamic_atom_budget)
        adapter = getattr(model, "adapter", None)
        max_nn = int(getattr(adapter, "max_num_neighbors", 120) or 120) if adapter is not None else 120

        if rigid_table is None:
            rigid_table = getattr(model, "rigid_table", None)
        if rigid_gate_state is None:
            rigid_gate_state = getattr(model, "rigid_gate_state", None)
        self.rigid_table: torch.Tensor | None = None
        self.rigid_gate: nn.Module | None = None
        if rigid_table is not None:
            tbl = torch.as_tensor(rigid_table, dtype=torch.float64, device=self.device).detach().clone()
            if tbl.shape != (96,) or not bool(torch.isfinite(tbl).all()) or bool((tbl <= 0).any()):
                raise ValueError("Expected 96 positive finite block variances for rigid_table")
            self.rigid_table = tbl
            if rigid_gate_state is not None:
                from hip_orb.rigid_projection import _Gate

                g_mod = _Gate().to(self.device).eval().requires_grad_(False)
                g_mod.load_state_dict(rigid_gate_state)
                self.rigid_gate = g_mod
        self.project_rigid = bool(project_rigid)
        self.rigid_steps = int(rigid_steps)
        if self.project_rigid and self.rigid_table is None:
            raise ValueError("project_rigid=True requires rigid_table (96 positive variances, e.g. ckpt['table'])")

        self.backbone = FusedOrbBackbone(
            model.base,
            num_orb_layers=model.head.num_orb_layers,
            backbone_dtype=backbone_dtype,
            lin_mode=self.bb_lin_mode,
            edge_chunk=backbone_edge_chunk,
        ).to(self.device).eval()

        self.head_infer = FusedCartesianHeadInference(
            model.head,
            head_dtype=head_dtype,
            msg_lin_mode=self.msg_lin_mode,
            ro_lin_mode=self.ro_lin_mode,
            max_num_neighbors=max_nn,
            readout_pair_chunk=readout_pair_chunk,
            msg_edge_chunk=msg_edge_chunk,
            dynamic_atom_budget=dynamic_atom_budget,
        ).to(self.device).eval()

        self._graph_cache: dict[tuple[int, int], _CapturedGraphEntry] = {}
        self._ef_graph_cache: dict[tuple[int, int], _CapturedEFGraphEntry] = {}
        self._efh_graph_cache: dict[tuple[int, int, bool], _CapturedEFHGraphEntry] = {}
        self._compiled_static_cache: dict[tuple[int, int], tuple[tuple[int, int, int], bool, Any, torch.Tensor]] = {}
        self._pinned_host_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        if self.use_compile:
            if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
                dc = torch._dynamo.config
                dc.cache_size_limit = max(getattr(dc, "cache_size_limit", 8), 256)
                if hasattr(dc, "recompile_limit"):
                    dc.recompile_limit = max(getattr(dc, "recompile_limit", 8), 256)
                if hasattr(dc, "accumulated_cache_size_limit"):
                    dc.accumulated_cache_size_limit = max(getattr(dc, "accumulated_cache_size_limit", 64), 512)
            self.head_infer._compiled_node_ffn_dyn = torch.compile(self.head_infer._run_node_ffn, dynamic=True)
            self.head_infer._compiled_pair_mlps_dyn = torch.compile(self.head_infer._eval_pair_mlps_fast, dynamic=True)
            self.backbone._compiled_featurize_dyn = torch.compile(self.backbone._featurize_edges, dynamic=True)

    def _run_unwrapped_static(
        self,
        pos: torch.Tensor,
        z: torch.Tensor,
        q: torch.Tensor,
        s: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        cap_read: int,
        cap_msg: int,
        cap_bb: int,
        overflow_gpu: torch.Tensor,
        lay: dict[str, Any],
    ) -> torch.Tensor:
        return self.head_infer.forward_static_equal(
            self.backbone, pos, z, q, s, b_mols, n_atoms, cap_read, cap_msg, cap_bb, overflow_gpu, lay=lay
        )

    def _build_static_callable(
        self,
        b_mols: int,
        n_atoms: int,
        caps: tuple[int, int, int],
    ):
        cap_read, cap_msg, cap_bb = caps
        lay = equal_size_layout_cache(b_mols, n_atoms, str(self.device))

        def _specialized_static(
            p_in: torch.Tensor,
            z_in: torch.Tensor,
            q_in: torch.Tensor,
            s_in: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return self.head_infer.forward_static_equal_functional(
                self.backbone,
                p_in,
                z_in,
                q_in,
                s_in,
                b_mols,
                n_atoms,
                cap_read,
                cap_msg,
                cap_bb,
                lay=lay,
            )

        if self.use_compile:
            return torch.compile(_specialized_static, fullgraph=True, dynamic=False)
        return _specialized_static

    def _build_ef_static_callable(
        self,
        b_mols: int,
        n_atoms: int,
        cap_bb: int,
    ):
        lay = equal_size_layout_cache(b_mols, n_atoms, str(self.device))

        def _specialized_ef(
            p_in: torch.Tensor,
            z_in: torch.Tensor,
            q_in: torch.Tensor,
            s_in: torch.Tensor,
        ):
            return self.head_infer.forward_ef_only_static_functional(
                self.backbone,
                p_in,
                z_in,
                q_in,
                s_in,
                b_mols,
                n_atoms,
                cap_bb,
                lay=lay,
            )

        if self.use_compile:
            return torch.compile(_specialized_ef, fullgraph=True, dynamic=False)
        return _specialized_ef

    def _build_efh_static_callables(
        self,
        b_mols: int,
        n_atoms: int,
        caps: tuple[int, int, int],
        do_proj: bool,
    ):
        cap_read, cap_msg, cap_bb = caps
        lay = equal_size_layout_cache(b_mols, n_atoms, str(self.device))
        rigid_tbl = self.rigid_table
        rigid_gate = self.rigid_gate
        rigid_steps = self.rigid_steps

        def _ef_stage(
            p_in: torch.Tensor,
            z_in: torch.Tensor,
            q_in: torch.Tensor,
            s_in: torch.Tensor,
        ):
            return self.head_infer.forward_ef_for_efh_static_functional(
                self.backbone,
                p_in,
                z_in,
                q_in,
                s_in,
                b_mols,
                n_atoms,
                cap_read,
                cap_bb,
                lay=lay,
            )

        def _head_stage(
            p_det: torch.Tensor,
            z_in: torch.Tensor,
            q_in: torch.Tensor,
            s_in: torch.Tensor,
            forces_b: torch.Tensor,
            orb_layers: list[torch.Tensor],
            edges_final: torch.Tensor,
            charges: torch.Tensor,
            per_atom_e: torch.Tensor,
            delta_det: torch.Tensor,
            dist_det: torch.Tensor,
            read_idx: torch.Tensor,
            read_valid: torch.Tensor,
            n_act_read: torch.Tensor,
            ir: torch.Tensor,
            jr: torch.Tensor,
            dr: torch.Tensor,
            ur: torch.Tensor,
            bb_in_read: torch.Tensor,
            bb_u_valid: torch.Tensor,
            bi: torch.Tensor,
            bj: torch.Tensor,
            bb_dir_active: torch.Tensor,
            bb_perm: torch.Tensor,
            bb_sorted_valid: torch.Tensor,
            ov_in: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
            if p_all == 0:
                dense = p_det.new_zeros((b_mols, 3 * n_atoms, 3 * n_atoms))
                ov_out = ov_in
            else:
                dense, ov_out = self.head_infer._head_only_from_bb_static_functional(
                    self.backbone,
                    p_det,
                    z_in,
                    q_in,
                    s_in,
                    orb_layers,
                    edges_final,
                    charges,
                    per_atom_e,
                    delta_det,
                    dist_det,
                    read_idx,
                    read_valid,
                    n_act_read,
                    ir,
                    jr,
                    dr,
                    ur,
                    bb_in_read,
                    bb_u_valid,
                    bi,
                    bj,
                    bb_dir_active,
                    bb_perm,
                    bb_sorted_valid,
                    ov_in,
                    b_mols,
                    n_atoms,
                    cap_read,
                    cap_msg,
                    cap_bb,
                    lay,
                )
            if do_proj and rigid_tbl is not None:
                dense = fast_rigid_project_equal(
                    dense,
                    p_det.reshape(b_mols, n_atoms, 3),
                    forces_b,
                    z_in.reshape(b_mols, n_atoms),
                    rigid_tbl,
                    gate=rigid_gate,
                    steps=rigid_steps,
                )
            return dense, ov_out

        if self.use_compile:
            return (
                torch.compile(_ef_stage, fullgraph=True, dynamic=False),
                torch.compile(_head_stage, fullgraph=True, dynamic=False),
            )
        return _ef_stage, _head_stage

    def clear_cuda_graphs(self) -> None:
        self._graph_cache.clear()
        self._ef_graph_cache.clear()
        self._efh_graph_cache.clear()
        self._compiled_static_cache.clear()
        self._pinned_host_cache.clear()

    @staticmethod
    def _round_cap(observed: int, max_possible: int, margin: float = 1.45, floor_val: int = 256) -> int:
        if max_possible <= 2500:
            return max_possible
        est = max(floor_val, int(math.ceil(observed * margin)))
        aligned = ((est + 255) // 256) * 256
        return min(max_possible, aligned)

    def _estimate_initial_caps(
        self,
        positions_gpu: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        z_gpu: torch.Tensor | None = None,
    ) -> tuple[int, int, int]:
        p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
        if p_all <= 2500:
            return p_all, p_all, p_all
        lay = equal_size_layout_cache(b_mols, n_atoms, str(self.device))
        delta = positions_gpu.index_select(0, lay["j"]) - positions_gpu.index_select(0, lay["i"])
        dist = delta.norm(dim=-1)
        if z_gpu is not None:
            av = z_gpu > 0
            pv = av.index_select(0, lay["i"]) & av.index_select(0, lay["j"])
            obs_read = int((pv & (dist < self.head_infer.readout_cutoff)).sum().item())
            obs_msg = int((pv & (dist < self.head_infer.msg_cutoff)).sum().item())
            obs_bb = int((pv & (dist < 6.0)).sum().item())
        else:
            obs_read = int((dist < self.head_infer.readout_cutoff).sum().item())
            obs_msg = int((dist < self.head_infer.msg_cutoff).sum().item())
            obs_bb = int((dist < 6.0).sum().item())
        cap_read = self._round_cap(obs_read, p_all, margin=1.40, floor_val=512)
        cap_msg = min(cap_read, self._round_cap(obs_msg, p_all, margin=1.45, floor_val=512))
        cap_bb = min(cap_read, self._round_cap(obs_bb, p_all, margin=1.45, floor_val=512))
        return cap_read, cap_msg, cap_bb

    def _capture_graph(
        self,
        pos_gpu: torch.Tensor,
        z_gpu: torch.Tensor,
        q_gpu: torch.Tensor,
        s_gpu: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        caps: tuple[int, int, int],
    ) -> _CapturedGraphEntry:
        cap_read, cap_msg, cap_bb = caps
        p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
        can_overflow = (cap_read < p_all) or (cap_msg < p_all) or (cap_bb < p_all)

        static_pos = pos_gpu.clone()
        static_z = z_gpu.clone()
        static_q = q_gpu.clone()
        static_s = s_gpu.clone()
        static_overflow_gpu = torch.zeros(1, device=self.device, dtype=torch.int32)
        pinned_overflow_cpu = torch.zeros(1, dtype=torch.int32, pin_memory=True)

        static_fn = self._build_static_callable(b_mols, n_atoms, caps)

        def _step():
            out, ov_out = static_fn(static_pos, static_z, static_q, static_s)
            if can_overflow:
                static_overflow_gpu.copy_(ov_out)
                pinned_overflow_cpu.copy_(static_overflow_gpu, non_blocking=True)
            return out

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(2):
                _ = _step()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g, stream=s):
            static_out = _step()
        torch.cuda.synchronize(self.device)

        entry = _CapturedGraphEntry(
            b_mols=b_mols,
            n_atoms=n_atoms,
            cap_read_u=cap_read,
            cap_msg_u=cap_msg,
            cap_bb_u=cap_bb,
            can_overflow=can_overflow,
            graph=g,
            compiled_fn=static_fn,
            static_pos=static_pos,
            static_z=static_z,
            static_q=static_q,
            static_s=static_s,
            static_overflow_gpu=static_overflow_gpu,
            pinned_overflow_cpu=pinned_overflow_cpu,
            static_out=static_out,
        )
        self._graph_cache[(b_mols, n_atoms)] = entry
        return entry

    def _capture_ef_graph(
        self,
        pos_gpu: torch.Tensor,
        z_gpu: torch.Tensor,
        q_gpu: torch.Tensor,
        s_gpu: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        cap_bb: int,
    ) -> _CapturedEFGraphEntry:
        p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
        can_overflow = cap_bb < p_all

        static_pos = pos_gpu.detach().clone().requires_grad_(True)
        static_z = z_gpu.detach().clone()
        static_q = q_gpu.detach().clone()
        static_s = s_gpu.detach().clone()
        static_overflow_gpu = torch.zeros(1, device=self.device, dtype=torch.int32)
        pinned_overflow_cpu = torch.zeros(1, dtype=torch.int32, pin_memory=True)

        ef_fn = self._build_ef_static_callable(b_mols, n_atoms, cap_bb)

        def _step():
            with torch.enable_grad():
                e_inter, e_tot, f_zbl, ov_out = ef_fn(static_pos, static_z, static_q, static_s)
                if p_all > 0:
                    g_pos = torch.autograd.grad(e_inter.sum(), static_pos, create_graph=False)[0]
                    forces_b = (-g_pos.detach() + f_zbl).reshape(b_mols, n_atoms, 3)
                else:
                    forces_b = torch.zeros((b_mols, n_atoms, 3), device=self.device, dtype=torch.float32)
            if can_overflow:
                static_overflow_gpu.copy_(ov_out)
                pinned_overflow_cpu.copy_(static_overflow_gpu, non_blocking=True)
            return e_tot, forces_b

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                _ = _step()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            static_e, static_f = _step()
        torch.cuda.synchronize(self.device)

        entry = _CapturedEFGraphEntry(
            b_mols=b_mols,
            n_atoms=n_atoms,
            cap_bb_u=cap_bb,
            can_overflow=can_overflow,
            graph=g,
            compiled_fn=ef_fn,
            static_pos=static_pos,
            static_z=static_z,
            static_q=static_q,
            static_s=static_s,
            static_overflow_gpu=static_overflow_gpu,
            pinned_overflow_cpu=pinned_overflow_cpu,
            static_e=static_e,
            static_f=static_f,
        )
        self._ef_graph_cache[(b_mols, n_atoms)] = entry
        return entry

    def _capture_efh_graph(
        self,
        pos_gpu: torch.Tensor,
        z_gpu: torch.Tensor,
        q_gpu: torch.Tensor,
        s_gpu: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        caps: tuple[int, int, int],
        do_proj: bool,
    ) -> _CapturedEFHGraphEntry:
        cap_read, cap_msg, cap_bb = caps
        p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
        can_overflow = (cap_read < p_all) or (cap_msg < p_all) or (cap_bb < p_all)

        static_pos = pos_gpu.detach().clone().requires_grad_(True)
        static_pos_det = static_pos.detach()
        static_z = z_gpu.detach().clone()
        static_q = q_gpu.detach().clone()
        static_s = s_gpu.detach().clone()
        static_overflow_gpu = torch.zeros(1, device=self.device, dtype=torch.int32)
        pinned_overflow_cpu = torch.zeros(1, dtype=torch.int32, pin_memory=True)

        ef_stage, head_stage = self._build_efh_static_callables(b_mols, n_atoms, caps, do_proj)

        def _step():
            with torch.enable_grad():
                res = ef_stage(static_pos, static_z, static_q, static_s)
                e_inter, e_tot, f_zbl = res[0], res[1], res[2]
                if p_all > 0:
                    g_pos = torch.autograd.grad(e_inter.sum(), static_pos, create_graph=False)[0]
                    forces_b = (-g_pos.detach() + f_zbl).reshape(b_mols, n_atoms, 3)
                else:
                    forces_b = torch.zeros((b_mols, n_atoms, 3), device=self.device, dtype=torch.float32)
            with torch.no_grad():
                dense, ov_out = head_stage(
                    static_pos_det, static_z, static_q, static_s, forces_b, *res[3:]
                )
                if can_overflow:
                    static_overflow_gpu.copy_(ov_out)
                    pinned_overflow_cpu.copy_(static_overflow_gpu, non_blocking=True)
            return e_tot, forces_b, dense

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                _ = _step()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            static_e, static_f, static_h = _step()
        torch.cuda.synchronize(self.device)

        entry = _CapturedEFHGraphEntry(
            b_mols=b_mols,
            n_atoms=n_atoms,
            cap_read_u=cap_read,
            cap_msg_u=cap_msg,
            cap_bb_u=cap_bb,
            do_proj=do_proj,
            can_overflow=can_overflow,
            graph=g,
            static_pos=static_pos,
            static_z=static_z,
            static_q=static_q,
            static_s=static_s,
            static_overflow_gpu=static_overflow_gpu,
            pinned_overflow_cpu=pinned_overflow_cpu,
            static_e=static_e,
            static_f=static_f,
            static_h=static_h,
        )
        self._efh_graph_cache[(b_mols, n_atoms, do_proj)] = entry
        return entry

    def _transfer_equal_host_batch(
        self,
        pos_np: np.ndarray,
        z_np: np.ndarray,
        q_np: np.ndarray,
        s_np: np.ndarray,
        b_mols: int,
        n_atoms: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.device.type != "cuda":
            return (
                torch.from_numpy(pos_np).to(self.device),
                torch.from_numpy(z_np).to(self.device),
                torch.from_numpy(q_np).to(self.device),
                torch.from_numpy(s_np).to(self.device),
            )
        key = (b_mols, n_atoms)
        bufs = self._pinned_host_cache.get(key)
        if bufs is None:
            bufs = (
                torch.empty((b_mols * n_atoms, 3), dtype=torch.float32, pin_memory=True),
                torch.empty((b_mols * n_atoms,), dtype=torch.int64, pin_memory=True),
                torch.empty((b_mols,), dtype=torch.float32, pin_memory=True),
                torch.empty((b_mols,), dtype=torch.float32, pin_memory=True),
            )
            self._pinned_host_cache[key] = bufs
        p_pin, z_pin, q_pin, s_pin = bufs
        p_pin.numpy()[:] = pos_np
        z_pin.numpy()[:] = z_np
        q_pin.numpy()[:] = q_np
        s_pin.numpy()[:] = s_np
        return (
            p_pin.to(self.device, non_blocking=True),
            z_pin.to(self.device, non_blocking=True),
            q_pin.to(self.device, non_blocking=True),
            s_pin.to(self.device, non_blocking=True),
        )

    def _try_stage_equal_ase(
        self,
        atoms_list: list,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int] | None:
        b_mols = len(atoms_list)
        a0 = atoms_list[0]
        n0 = len(a0)
        all_same_obj = b_mols > 1 and all(a is a0 for a in atoms_list)
        if all_same_obj and not bool(np.any(a0.pbc)) and n0 <= 512:
            p0 = np.ascontiguousarray(a0.positions, dtype=np.float32)
            z0 = np.ascontiguousarray(a0.numbers, dtype=np.int64)
            pos_np = np.tile(p0, (b_mols, 1))
            z_np = np.tile(z0, b_mols)
            q_val = float(a0.info.get("charge", 0.0))
            s_val = float(a0.info.get("spin", 1.0))
            q_np = np.full(b_mols, q_val, dtype=np.float32)
            s_np = np.full(b_mols, s_val, dtype=np.float32)
            pos_g, z_g, q_g, s_g = self._transfer_equal_host_batch(pos_np, z_np, q_np, s_np, b_mols, n0)
            return pos_g, z_g, q_g, s_g, b_mols, n0

        for a in atoms_list:
            if len(a) != n0 or bool(np.any(a.pbc)):
                return None
        if n0 > 512:
            return None

        if b_mols == 1:
            pos_np = np.ascontiguousarray(a0.positions, dtype=np.float32)
            z_np = np.ascontiguousarray(a0.numbers, dtype=np.int64)
            q_np = np.array([float(a0.info.get("charge", 0.0))], dtype=np.float32)
            s_np = np.array([float(a0.info.get("spin", 1.0))], dtype=np.float32)
        else:
            pos_np = np.empty((b_mols * n0, 3), dtype=np.float32)
            z_np = np.empty((b_mols * n0,), dtype=np.int64)
            q_np = np.empty((b_mols,), dtype=np.float32)
            s_np = np.empty((b_mols,), dtype=np.float32)
            for idx, a in enumerate(atoms_list):
                st = idx * n0
                ed = st + n0
                pos_np[st:ed] = a.positions
                z_np[st:ed] = a.numbers
                q_np[idx] = float(a.info.get("charge", 0.0))
                s_np[idx] = float(a.info.get("spin", 1.0))
        pos_g, z_g, q_g, s_g = self._transfer_equal_host_batch(pos_np, z_np, q_np, s_np, b_mols, n0)
        return pos_g, z_g, q_g, s_g, b_mols, n0

    def _try_stage_ragged_bucketed_ase(
        self,
        atoms_list: list,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, list[int]] | None:
        """Stage a ragged non-PBC `list[ase.Atoms]` into a bucketed `(B, N_bucket)` static batch with `Z=0` padding.

        Eliminates per-step graph construction and Python/ASE overhead on ragged reaction-discovery trajectories
        (e.g. `20..75` atom TS/IRC batches) by replaying a pre-captured `(B, N_bucket)` CUDA Graph with 0-ULP dummy masking.
        """
        if not self.use_ragged_bucket_graphs:
            return None
        b_mols = len(atoms_list)
        if b_mols < 1:
            return None
        sizes: list[int] = []
        for a in atoms_list:
            if bool(np.any(a.pbc)):
                return None
            n_a = len(a)
            if n_a <= 0 or n_a > 512:
                return None
            sizes.append(n_a)

        max_n = max(sizes)
        min_n = min(sizes)
        n_pad = _pick_atom_bucket(max_n, self.ragged_atom_buckets)
        # Note: if batch is already equal-size, `_try_stage_equal_ase` handles it unless caller explicitly disabled equal fast-path
        if min_n == max_n and n_pad == max_n:
            return None

        fits_static_graph = (
            b_mols <= self.cuda_graph_max_batch
            and (b_mols * n_pad) <= self.cuda_graph_max_total_atoms
        )
        if not fits_static_graph:
            return None

        pos_np = np.zeros((b_mols * n_pad, 3), dtype=np.float32)
        z_np = np.zeros((b_mols * n_pad,), dtype=np.int64)
        q_np = np.empty((b_mols,), dtype=np.float32)
        s_np = np.empty((b_mols,), dtype=np.float32)
        dummy_x = 1000.0 + 20.0 * np.arange(n_pad, dtype=np.float32)
        for idx, (a, n_m) in enumerate(zip(atoms_list, sizes)):
            st = idx * n_pad
            ed = st + n_m
            pos_np[st:ed] = a.positions
            if n_m < n_pad:
                pos_np[ed : st + n_pad, 0] = dummy_x[n_m:]
            z_np[st:ed] = a.numbers
            q_np[idx] = float(a.info.get("charge", 0.0))
            s_np[idx] = float(a.info.get("spin", 1.0))

        pos_g, z_g, q_g, s_g = self._transfer_equal_host_batch(pos_np, z_np, q_np, s_np, b_mols, n_pad)
        return pos_g, z_g, q_g, s_g, b_mols, n_pad, sizes

    def predict_energy_forces_equal_tensors(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        as_tensor: bool = True,
        fp64_energy: bool = True,
        clone_output: bool = False,
    ):
        can_static_small = (
            positions.is_cuda
            and b_mols <= self.cuda_graph_max_batch
            and (b_mols * n_atoms) <= self.cuda_graph_max_total_atoms
        )
        if self.use_cuda_graphs and can_static_small:
            key = (b_mols, n_atoms)
            entry = self._ef_graph_cache.get(key)
            if entry is None:
                _, _, cap_bb = self._estimate_initial_caps(positions.detach(), b_mols, n_atoms, atomic_numbers)
                entry = self._capture_ef_graph(
                    positions, atomic_numbers, total_charge, spin_multiplicity, b_mols, n_atoms, cap_bb
                )
            else:
                with torch.no_grad():
                    entry.static_pos.copy_(positions.detach())
                    entry.static_z.copy_(atomic_numbers)
                    entry.static_q.copy_(total_charge)
                    entry.static_s.copy_(spin_multiplicity)

            entry.graph.replay()
            if entry.can_overflow:
                torch.cuda.current_stream(self.device).synchronize()
                if int(entry.pinned_overflow_cpu[0].item()) != 0:
                    p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
                    _, _, est_bb = self._estimate_initial_caps(positions.detach(), b_mols, n_atoms, atomic_numbers)
                    new_bb = min(p_all, max(est_bb, entry.cap_bb_u + 512, int(entry.cap_bb_u * 1.6)))
                    entry = self._capture_ef_graph(
                        positions, atomic_numbers, total_charge, spin_multiplicity, b_mols, n_atoms, new_bb
                    )
                    entry.graph.replay()

            e_out = entry.static_e.clone() if clone_output else entry.static_e
            f_out = entry.static_f.clone() if clone_output else entry.static_f
        else:
            e_out, f_out = self.head_infer.forward_ef_dynamic_equal(
                self.backbone,
                positions,
                atomic_numbers,
                total_charge,
                spin_multiplicity,
                b_mols,
                n_atoms,
            )

        if not fp64_energy:
            e_out = e_out.float()
        if as_tensor:
            return e_out, f_out
        return e_out, list(f_out.unbind(0))

    def predict_energy_forces_hessian_equal_tensors(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        as_tensor: bool | str = True,
        project_rigid: bool | None = None,
        fp64_energy: bool = True,
        clone_output: bool = False,
    ):
        do_proj = self.project_rigid if project_rigid is None else bool(project_rigid)
        if do_proj and self.rigid_table is None:
            raise ValueError("project_rigid=True requires rigid_table (96 positive variances, e.g. ckpt['table'])")

        can_static_small = (
            positions.is_cuda
            and b_mols <= self.cuda_graph_max_batch
            and (b_mols * n_atoms) <= self.cuda_graph_max_total_atoms
            and as_tensor != "pair-blocks"
        )
        if self.use_cuda_graphs and can_static_small:
            key = (b_mols, n_atoms, do_proj)
            entry = self._efh_graph_cache.get(key)
            if entry is None:
                caps = self._estimate_initial_caps(positions.detach(), b_mols, n_atoms, atomic_numbers)
                entry = self._capture_efh_graph(
                    positions, atomic_numbers, total_charge, spin_multiplicity, b_mols, n_atoms, caps, do_proj
                )
            else:
                with torch.no_grad():
                    entry.static_pos.copy_(positions.detach())
                    entry.static_z.copy_(atomic_numbers)
                    entry.static_q.copy_(total_charge)
                    entry.static_s.copy_(spin_multiplicity)

            entry.graph.replay()
            if entry.can_overflow:
                torch.cuda.current_stream(self.device).synchronize()
                if int(entry.pinned_overflow_cpu[0].item()) != 0:
                    p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
                    est_caps = self._estimate_initial_caps(positions.detach(), b_mols, n_atoms, atomic_numbers)
                    new_caps = (
                        min(p_all, max(est_caps[0], entry.cap_read_u + 512, int(entry.cap_read_u * 1.6))),
                        min(p_all, max(est_caps[1], entry.cap_msg_u + 512, int(entry.cap_msg_u * 1.6))),
                        min(p_all, max(est_caps[2], entry.cap_bb_u + 512, int(entry.cap_bb_u * 1.6))),
                    )
                    entry = self._capture_efh_graph(
                        positions, atomic_numbers, total_charge, spin_multiplicity, b_mols, n_atoms, new_caps, do_proj
                    )
                    entry.graph.replay()

            e_out = entry.static_e.clone() if clone_output else entry.static_e
            f_out = entry.static_f.clone() if clone_output else entry.static_f
            dense = entry.static_h.clone() if clone_output else entry.static_h
            if not fp64_energy:
                e_out = e_out.float()
            if as_tensor == "packed":
                return e_out, f_out, dense.reshape(-1)
            if as_tensor:
                return e_out, f_out, dense
            return e_out, list(f_out.unbind(0)), list(dense.unbind(0))

        e_out, f_out, h_out = self.head_infer.forward_efh_dynamic_equal(
            self.backbone,
            positions,
            atomic_numbers,
            total_charge,
            spin_multiplicity,
            b_mols,
            n_atoms,
            as_tensor=as_tensor,
            rigid_table=self.rigid_table if do_proj else None,
            rigid_gate=self.rigid_gate if do_proj else None,
            rigid_steps=self.rigid_steps,
        )
        if not fp64_energy:
            e_out = e_out.float()
        return e_out, f_out, h_out

    @torch.no_grad()
    def predict_equal_tensors(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        as_tensor: bool | str = True,
        clone_output: bool = False,
        project_rigid: bool | None = None,
    ):
        do_proj = self.project_rigid if project_rigid is None else bool(project_rigid)
        if do_proj:
            _, _, h_proj = self.predict_energy_forces_hessian_equal_tensors(
                positions,
                atomic_numbers,
                total_charge,
                spin_multiplicity,
                b_mols,
                n_atoms,
                as_tensor=as_tensor,
                project_rigid=True,
                clone_output=clone_output,
            )
            return h_proj

        can_static_small = (
            positions.is_cuda
            and b_mols <= self.cuda_graph_max_batch
            and (b_mols * n_atoms) <= self.cuda_graph_max_total_atoms
            and as_tensor != "pair-blocks"
        )
        if self.use_cuda_graphs and can_static_small:
            key = (b_mols, n_atoms)
            entry = self._graph_cache.get(key)
            if entry is None:
                caps = self._estimate_initial_caps(positions, b_mols, n_atoms, atomic_numbers)
                entry = self._capture_graph(
                    positions, atomic_numbers, total_charge, spin_multiplicity, b_mols, n_atoms, caps
                )
            else:
                entry.static_pos.copy_(positions)
                entry.static_z.copy_(atomic_numbers)
                entry.static_q.copy_(total_charge)
                entry.static_s.copy_(spin_multiplicity)

            entry.graph.replay()
            if entry.can_overflow:
                torch.cuda.current_stream(self.device).synchronize()
                if int(entry.pinned_overflow_cpu[0].item()) != 0:
                    p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
                    est_caps = self._estimate_initial_caps(positions, b_mols, n_atoms, atomic_numbers)
                    new_caps = (
                        min(p_all, max(est_caps[0], entry.cap_read_u + 512, int(entry.cap_read_u * 1.6))),
                        min(p_all, max(est_caps[1], entry.cap_msg_u + 512, int(entry.cap_msg_u * 1.6))),
                        min(p_all, max(est_caps[2], entry.cap_bb_u + 512, int(entry.cap_bb_u * 1.6))),
                    )
                    entry = self._capture_graph(
                        positions, atomic_numbers, total_charge, spin_multiplicity, b_mols, n_atoms, new_caps
                    )
                    entry.graph.replay()

            dense = entry.static_out.clone() if clone_output else entry.static_out
            if as_tensor == "packed":
                return dense.reshape(-1)
            if as_tensor:
                return dense
            return list(dense.unbind(0))

        if (not self.use_cuda_graphs) and can_static_small and bool((atomic_numbers == 0).any()):
            caps = self._estimate_initial_caps(positions, b_mols, n_atoms, atomic_numbers)
            c_fn = self._build_static_callable(b_mols, n_atoms, caps)
            dense, _ = c_fn(positions, atomic_numbers, total_charge, spin_multiplicity)
            if as_tensor == "packed":
                return dense.reshape(-1)
            if as_tensor:
                return dense
            return list(dense.unbind(0))

        if self.use_compile and (not self.use_cuda_graphs) and can_static_small:
            key = (b_mols, n_atoms)
            cached = self._compiled_static_cache.get(key)
            if cached is None:
                caps = self._estimate_initial_caps(positions, b_mols, n_atoms, atomic_numbers)
                p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
                can_ov = (caps[0] < p_all) or (caps[1] < p_all) or (caps[2] < p_all)
                ov_gpu = torch.zeros(1, device=self.device, dtype=torch.int32)
                c_fn = self._build_static_callable(b_mols, n_atoms, caps)
                cached = (caps, can_ov, c_fn, ov_gpu)
                self._compiled_static_cache[key] = cached
            caps, can_ov, c_fn, ov_gpu = cached
            dense, ov_out = c_fn(positions, atomic_numbers, total_charge, spin_multiplicity)
            if can_ov and int(ov_out[0].item()) != 0:
                p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
                est_caps = self._estimate_initial_caps(positions, b_mols, n_atoms, atomic_numbers)
                new_caps = (
                    min(p_all, max(est_caps[0], caps[0] + 512, int(caps[0] * 1.6))),
                    min(p_all, max(est_caps[1], caps[1] + 512, int(caps[1] * 1.6))),
                    min(p_all, max(est_caps[2], caps[2] + 512, int(caps[2] * 1.6))),
                )
                can_ov2 = (new_caps[0] < p_all) or (new_caps[1] < p_all) or (new_caps[2] < p_all)
                c_fn = self._build_static_callable(b_mols, n_atoms, new_caps)
                self._compiled_static_cache[key] = (new_caps, can_ov2, c_fn, ov_gpu)
                dense, _ = c_fn(positions, atomic_numbers, total_charge, spin_multiplicity)
            if as_tensor == "packed":
                return dense.reshape(-1)
            if as_tensor:
                return dense
            return list(dense.unbind(0))

        return self.head_infer.forward_dynamic_equal(
            self.backbone,
            positions,
            atomic_numbers,
            total_charge,
            spin_multiplicity,
            b_mols,
            n_atoms,
            as_tensor=as_tensor,
        )

    def _prepare_padded_gpu_inputs(
        self,
        positions_b: torch.Tensor,
        numbers_b: torch.Tensor,
        total_charge: torch.Tensor | float | int | None = None,
        spin_multiplicity: torch.Tensor | float | int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, bool]:
        """Stage GPU-resident `(B, W, 3)` positions + `(B, W)` atomic numbers (`Z = 0` dummy padding) with zero ASE/NumPy."""
        pos_in = torch.as_tensor(positions_b, device=self.device, dtype=torch.float32)
        z_in = torch.as_tensor(numbers_b, device=self.device, dtype=torch.long)
        if pos_in.ndim != 3 or pos_in.shape[2] != 3:
            raise ValueError(f"Expected positions_b of shape (B, W, 3), got {tuple(pos_in.shape)}")
        if z_in.ndim != 2 or z_in.shape != pos_in.shape[:2]:
            raise ValueError(f"Expected numbers_b of shape {tuple(pos_in.shape[:2])}, got {tuple(z_in.shape)}")
        b_mols, w_in = int(z_in.shape[0]), int(z_in.shape[1])
        if b_mols == 0 or w_in == 0:
            raise ValueError("Padded batch must have B >= 1 and W >= 1")

        if total_charge is None:
            q_g = torch.zeros(b_mols, device=self.device, dtype=torch.float32)
        else:
            q_t = torch.as_tensor(total_charge, device=self.device, dtype=torch.float32)
            q_g = q_t.expand(b_mols).contiguous() if q_t.numel() == 1 else q_t.reshape(b_mols).contiguous()

        if spin_multiplicity is None:
            s_g = torch.ones(b_mols, device=self.device, dtype=torch.float32)
        else:
            s_t = torch.as_tensor(spin_multiplicity, device=self.device, dtype=torch.float32)
            s_g = s_t.expand(b_mols).contiguous() if s_t.numel() == 1 else s_t.reshape(b_mols).contiguous()

        has_padding = bool((z_in <= 0).any())
        if not has_padding:
            return (
                pos_in.reshape(b_mols * w_in, 3).contiguous(),
                z_in.reshape(b_mols * w_in).contiguous(),
                q_g,
                s_g,
                b_mols,
                w_in,
                w_in,
                False,
            )

        real_counts = (z_in > 0).sum(dim=1)
        if bool((real_counts <= 0).any()):
            raise ValueError("Every molecule in a padded batch must contain at least one real atom (Z > 0)")

        if self.use_ragged_bucket_graphs and self.ragged_atom_buckets and w_in <= max(self.ragged_atom_buckets):
            n_pad = _pick_atom_bucket(w_in, self.ragged_atom_buckets)
        else:
            n_pad = w_in

        z_pad = z_in.clamp_min(0)
        pos_pad = pos_in
        if n_pad > w_in:
            pad_cols = n_pad - w_in
            z_pad = F.pad(z_pad, (0, pad_cols), value=0)
            pos_pad = F.pad(pos_pad, (0, 0, 0, pad_cols), value=0.0)

        # Place Z=0 dummy slots at isolated coordinates (>= 20 A apart and >= 1000 A from real atoms)
        # so zero-padded HIPO coordinates (0, 0, 0) never collide with real atoms near the origin.
        dummy_coords = torch.zeros((1, n_pad, 3), device=self.device, dtype=torch.float32)
        dummy_coords[0, :, 0] = 1000.0 + 20.0 * torch.arange(n_pad, device=self.device, dtype=torch.float32)
        pos_pad = torch.where((z_pad > 0).unsqueeze(-1), pos_pad, dummy_coords.expand(b_mols, n_pad, 3))
        return (
            pos_pad.reshape(b_mols * n_pad, 3).contiguous(),
            z_pad.reshape(b_mols * n_pad).contiguous(),
            q_g,
            s_g,
            b_mols,
            w_in,
            n_pad,
            True,
        )

    def _padded_subbatch_size(self, b_mols: int, n_pad: int) -> int:
        max_b_atoms = max(1, int(self.cuda_graph_max_total_atoms) // max(int(n_pad), 1))
        return max(1, min(int(b_mols), int(self.cuda_graph_max_batch), max_b_atoms))

    def predict_energy_forces_padded_tensors(
        self,
        positions_b: torch.Tensor,
        numbers_b: torch.Tensor,
        total_charge: torch.Tensor | float | int | None = None,
        spin_multiplicity: torch.Tensor | float | int | None = None,
        *,
        fp64_energy: bool = True,
        clone_output: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-copy GPU padded `(B, W, 3)` + `(B, W)` (`Z = 0` dummy padding) energy `[B]` & forces `[B, W, 3]`."""
        pos_g, z_g, q_g, s_g, b_mols, w_in, n_pad, has_pad = self._prepare_padded_gpu_inputs(
            positions_b, numbers_b, total_charge, spin_multiplicity
        )
        if not has_pad:
            return self.predict_energy_forces_equal_tensors(
                pos_g,
                z_g,
                q_g,
                s_g,
                b_mols,
                w_in,
                as_tensor=True,
                fp64_energy=fp64_energy,
                clone_output=clone_output,
            )

        sub_b = self._padded_subbatch_size(b_mols, n_pad)
        e_dtype = torch.float64 if fp64_energy else torch.float32
        e_out = torch.empty((b_mols,), device=self.device, dtype=e_dtype)
        f_out = torch.zeros((b_mols, w_in, 3), device=self.device, dtype=torch.float32)

        for m0 in range(0, b_mols, sub_b):
            m1 = min(m0 + sub_b, b_mols)
            cur_b = m1 - m0
            a0, a1 = m0 * n_pad, m1 * n_pad
            pos_t = pos_g[a0:a1]
            z_t = z_g[a0:a1]
            q_t = q_g[m0:m1]
            s_t = s_g[m0:m1]

            can_graph = (
                self.use_cuda_graphs
                and pos_t.is_cuda
                and cur_b <= self.cuda_graph_max_batch
                and (cur_b * n_pad) <= self.cuda_graph_max_total_atoms
            )
            if can_graph:
                e_t, f_t = self.predict_energy_forces_equal_tensors(
                    pos_t,
                    z_t,
                    q_t,
                    s_t,
                    cur_b,
                    n_pad,
                    as_tensor=True,
                    fp64_energy=fp64_energy,
                    clone_output=False,
                )
            else:
                _, _, cap_bb = self._estimate_initial_caps(pos_t, cur_b, n_pad, z_t)
                ef_fn = self._build_ef_static_callable(cur_b, n_pad, cap_bb)
                pos_req = pos_t.detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    e_int, e_tot, f_zbl, ov_out = ef_fn(pos_req, z_t, q_t, s_t)
                    if int(ov_out[0].item()) != 0:
                        cap_bb = cur_b * (n_pad * (n_pad - 1) // 2)
                        ef_fn = self._build_ef_static_callable(cur_b, n_pad, cap_bb)
                        e_int, e_tot, f_zbl, _ = ef_fn(pos_req, z_t, q_t, s_t)
                    if (n_pad > 1) and e_int.requires_grad:
                        g_pos = torch.autograd.grad(e_int.sum(), pos_req, create_graph=False)[0]
                        f_t = (-g_pos.detach() + f_zbl).reshape(cur_b, n_pad, 3)
                    else:
                        f_t = torch.zeros((cur_b, n_pad, 3), device=self.device, dtype=torch.float32)
                e_t = e_tot if fp64_energy else e_tot.float()

            e_out[m0:m1] = e_t
            valid_w = (z_t.reshape(cur_b, n_pad)[:, :w_in] > 0).unsqueeze(-1)
            f_out[m0:m1] = torch.where(valid_w, f_t[:, :w_in], f_out[m0:m1])

        return e_out, f_out

    def predict_energy_forces_hessian_padded_tensors(
        self,
        positions_b: torch.Tensor,
        numbers_b: torch.Tensor,
        total_charge: torch.Tensor | float | int | None = None,
        spin_multiplicity: torch.Tensor | float | int | None = None,
        *,
        project_rigid: bool | None = None,
        fp64_energy: bool = True,
        clone_output: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-copy single-backbone-pass padded `(E [B], F [B, W, 3], H [B, 3W, 3W])` (`Z = 0` dummy padding)."""
        do_proj = self.project_rigid if project_rigid is None else bool(project_rigid)
        if do_proj and self.rigid_table is None:
            raise ValueError("project_rigid=True requires rigid_table (96 positive variances, e.g. ckpt['table'])")

        pos_g, z_g, q_g, s_g, b_mols, w_in, n_pad, has_pad = self._prepare_padded_gpu_inputs(
            positions_b, numbers_b, total_charge, spin_multiplicity
        )
        if not has_pad:
            return self.predict_energy_forces_hessian_equal_tensors(
                pos_g,
                z_g,
                q_g,
                s_g,
                b_mols,
                w_in,
                as_tensor=True,
                project_rigid=do_proj,
                fp64_energy=fp64_energy,
                clone_output=clone_output,
            )

        sub_b = self._padded_subbatch_size(b_mols, n_pad)
        d_w = 3 * w_in
        e_dtype = torch.float64 if fp64_energy else torch.float32
        e_out = torch.empty((b_mols,), device=self.device, dtype=e_dtype)
        f_out = torch.zeros((b_mols, w_in, 3), device=self.device, dtype=torch.float32)
        h_out: torch.Tensor | None = None

        for m0 in range(0, b_mols, sub_b):
            m1 = min(m0 + sub_b, b_mols)
            cur_b = m1 - m0
            a0, a1 = m0 * n_pad, m1 * n_pad
            pos_t = pos_g[a0:a1]
            z_t = z_g[a0:a1]
            q_t = q_g[m0:m1]
            s_t = s_g[m0:m1]

            can_graph = (
                self.use_cuda_graphs
                and pos_t.is_cuda
                and cur_b <= self.cuda_graph_max_batch
                and (cur_b * n_pad) <= self.cuda_graph_max_total_atoms
            )
            if can_graph:
                e_t, f_t, h_t = self.predict_energy_forces_hessian_equal_tensors(
                    pos_t,
                    z_t,
                    q_t,
                    s_t,
                    cur_b,
                    n_pad,
                    as_tensor=True,
                    project_rigid=do_proj,
                    fp64_energy=fp64_energy,
                    clone_output=False,
                )
            else:
                caps = self._estimate_initial_caps(pos_t, cur_b, n_pad, z_t)
                ef_stage, head_stage = self._build_efh_static_callables(cur_b, n_pad, caps, do_proj)
                pos_req = pos_t.detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    res = ef_stage(pos_req, z_t, q_t, s_t)
                    e_int, e_tot, f_zbl, ov_ef = res[0], res[1], res[2], res[-1]
                    if int(ov_ef[0].item()) != 0:
                        p_full = cur_b * (n_pad * (n_pad - 1) // 2)
                        caps = (p_full, p_full, p_full)
                        ef_stage, head_stage = self._build_efh_static_callables(cur_b, n_pad, caps, do_proj)
                        res = ef_stage(pos_req, z_t, q_t, s_t)
                        e_int, e_tot, f_zbl = res[0], res[1], res[2]
                    if (n_pad > 1) and e_int.requires_grad:
                        g_pos = torch.autograd.grad(e_int.sum(), pos_req, create_graph=False)[0]
                        f_t = (-g_pos.detach() + f_zbl).reshape(cur_b, n_pad, 3)
                    else:
                        f_t = torch.zeros((cur_b, n_pad, 3), device=self.device, dtype=torch.float32)
                with torch.no_grad():
                    h_t, ov_h = head_stage(pos_req.detach(), z_t, q_t, s_t, f_t, *res[3:])
                    if int(ov_h[0].item()) != 0:
                        p_full = cur_b * (n_pad * (n_pad - 1) // 2)
                        _, head_stage = self._build_efh_static_callables(
                            cur_b, n_pad, (p_full, p_full, p_full), do_proj
                        )
                        h_t, _ = head_stage(pos_req.detach(), z_t, q_t, s_t, f_t, *res[3:])
                e_t = e_tot if fp64_energy else e_tot.float()

            if h_out is None:
                h_out = torch.zeros((b_mols, d_w, d_w), device=self.device, dtype=h_t.dtype)
            e_out[m0:m1] = e_t
            atom_m = z_t.reshape(cur_b, n_pad)[:, :w_in] > 0
            f_out[m0:m1] = torch.where(atom_m.unsqueeze(-1), f_t[:, :w_in], f_out[m0:m1])
            dof_m = atom_m.repeat_interleave(3, dim=1)
            dof_2d = dof_m[:, :, None] & dof_m[:, None, :]
            h_out[m0:m1] = torch.where(dof_2d, h_t[:, :d_w, :d_w], h_out[m0:m1])

        assert h_out is not None
        return e_out, f_out, h_out

    @torch.no_grad()
    def predict_padded_tensors(
        self,
        positions_b: torch.Tensor,
        numbers_b: torch.Tensor,
        total_charge: torch.Tensor | float | int | None = None,
        spin_multiplicity: torch.Tensor | float | int | None = None,
        *,
        project_rigid: bool | None = None,
        clone_output: bool = False,
    ) -> torch.Tensor:
        """Zero-copy GPU padded `(B, W, 3)` + `(B, W)` (`Z = 0` dummy padding) dense Hessians `[B, 3W, 3W]`."""
        do_proj = self.project_rigid if project_rigid is None else bool(project_rigid)
        if do_proj:
            with torch.enable_grad():
                _, _, h_proj = self.predict_energy_forces_hessian_padded_tensors(
                    positions_b,
                    numbers_b,
                    total_charge,
                    spin_multiplicity,
                    project_rigid=True,
                    clone_output=clone_output,
                )
            return h_proj

        pos_g, z_g, q_g, s_g, b_mols, w_in, n_pad, has_pad = self._prepare_padded_gpu_inputs(
            positions_b, numbers_b, total_charge, spin_multiplicity
        )
        if not has_pad:
            return self.predict_equal_tensors(
                pos_g,
                z_g,
                q_g,
                s_g,
                b_mols,
                w_in,
                as_tensor=True,
                clone_output=clone_output,
                project_rigid=False,
            )

        sub_b = self._padded_subbatch_size(b_mols, n_pad)
        d_w = 3 * w_in
        h_out: torch.Tensor | None = None

        for m0 in range(0, b_mols, sub_b):
            m1 = min(m0 + sub_b, b_mols)
            cur_b = m1 - m0
            a0, a1 = m0 * n_pad, m1 * n_pad
            pos_t = pos_g[a0:a1]
            z_t = z_g[a0:a1]
            q_t = q_g[m0:m1]
            s_t = s_g[m0:m1]

            can_graph = (
                self.use_cuda_graphs
                and pos_t.is_cuda
                and cur_b <= self.cuda_graph_max_batch
                and (cur_b * n_pad) <= self.cuda_graph_max_total_atoms
            )
            if can_graph:
                h_t = self.predict_equal_tensors(
                    pos_t, z_t, q_t, s_t, cur_b, n_pad, as_tensor=True, clone_output=False
                )
            else:
                caps = self._estimate_initial_caps(pos_t, cur_b, n_pad, z_t)
                c_fn = self._build_static_callable(cur_b, n_pad, caps)
                h_t, ov_h = c_fn(pos_t, z_t, q_t, s_t)
                if int(ov_h[0].item()) != 0:
                    p_full = cur_b * (n_pad * (n_pad - 1) // 2)
                    c_fn = self._build_static_callable(cur_b, n_pad, (p_full, p_full, p_full))
                    h_t, _ = c_fn(pos_t, z_t, q_t, s_t)

            if h_out is None:
                h_out = torch.zeros((b_mols, d_w, d_w), device=self.device, dtype=h_t.dtype)
            atom_m = z_t.reshape(cur_b, n_pad)[:, :w_in] > 0
            dof_m = atom_m.repeat_interleave(3, dim=1)
            dof_2d = dof_m[:, :, None] & dof_m[:, None, :]
            h_out[m0:m1] = torch.where(dof_2d, h_t[:, :d_w, :d_w], h_out[m0:m1])

        assert h_out is not None
        return h_out

    def predict_energy_forces(
        self,
        atoms_list: list,
        *,
        as_tensor: bool = True,
        fp64_energy: bool = True,
        clone_output: bool = False,
    ):
        """Fast end-to-end absolute energy `[B]` (eV) and conservative forces `F = -dE/dR` (eV/A)."""
        if len(atoms_list) == 0:
            raise ValueError("atoms_list must not be empty")
        staged = self._try_stage_equal_ase(atoms_list)
        if staged is not None:
            pos_g, z_g, q_g, s_g, b_mols, n0 = staged
            return self.predict_energy_forces_equal_tensors(
                pos_g,
                z_g,
                q_g,
                s_g,
                b_mols,
                n0,
                as_tensor=as_tensor,
                fp64_energy=fp64_energy,
                clone_output=clone_output,
            )

        staged_rag = self._try_stage_ragged_bucketed_ase(atoms_list)
        if staged_rag is not None:
            pos_g, z_g, q_g, s_g, b_mols, n_pad, sizes = staged_rag
            if self.use_cuda_graphs and pos_g.is_cuda:
                e_pad, f_pad = self.predict_energy_forces_equal_tensors(
                    pos_g,
                    z_g,
                    q_g,
                    s_g,
                    b_mols,
                    n_pad,
                    as_tensor=True,
                    fp64_energy=fp64_energy,
                    clone_output=clone_output,
                )
            else:
                cap_bb = b_mols * (n_pad * (n_pad - 1) // 2)
                pos_req = pos_g.detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    e_int, e_tot, f_zbl, _ = self.head_infer.forward_ef_only_static_functional(
                        self.backbone, pos_req, z_g, q_g, s_g, b_mols, n_pad, cap_bb
                    )
                    if cap_bb > 0 and e_int.requires_grad:
                        g_pos = torch.autograd.grad(e_int.sum(), pos_req, create_graph=False)[0]
                        f_pad = (-g_pos.detach() + f_zbl).reshape(b_mols, n_pad, 3)
                    else:
                        f_pad = torch.zeros((b_mols, n_pad, 3), device=self.device, dtype=torch.float32)
                e_pad = e_tot if fp64_energy else e_tot.float()
            f_list = [
                f_pad[m, :n_m].clone() if clone_output else f_pad[m, :n_m]
                for m, n_m in enumerate(sizes)
            ]
            return e_pad, f_list

        # Ragged fallback through differentiable FusedOrbBackbone
        e_out, f_list, _ = self._ragged_efh_from_ase(
            atoms_list, compute_hessian=False, project_rigid=False, fp64_energy=fp64_energy
        )
        return e_out, f_list

    def predict_energy_forces_hessian(
        self,
        atoms_list: list,
        *,
        as_tensor: bool | str = False,
        project_rigid: bool | None = None,
        fp64_energy: bool = True,
        clone_output: bool = False,
    ):
        """Single-backbone-pass `(energies, forces, hessians)` from `list[ase.Atoms]` with optional `RigidProjection`."""
        if len(atoms_list) == 0:
            raise ValueError("atoms_list must not be empty")
        do_proj = self.project_rigid if project_rigid is None else bool(project_rigid)
        if do_proj and self.rigid_table is None:
            raise ValueError("project_rigid=True requires rigid_table (96 positive variances, e.g. ckpt['table'])")

        staged = self._try_stage_equal_ase(atoms_list)
        if staged is not None:
            pos_g, z_g, q_g, s_g, b_mols, n0 = staged
            return self.predict_energy_forces_hessian_equal_tensors(
                pos_g,
                z_g,
                q_g,
                s_g,
                b_mols,
                n0,
                as_tensor=as_tensor,
                project_rigid=do_proj,
                fp64_energy=fp64_energy,
                clone_output=clone_output,
            )

        staged_rag = self._try_stage_ragged_bucketed_ase(atoms_list)
        if staged_rag is not None and as_tensor != "pair-blocks":
            pos_g, z_g, q_g, s_g, b_mols, n_pad, sizes = staged_rag
            if self.use_cuda_graphs and pos_g.is_cuda:
                e_pad, f_pad, h_pad = self.predict_energy_forces_hessian_equal_tensors(
                    pos_g,
                    z_g,
                    q_g,
                    s_g,
                    b_mols,
                    n_pad,
                    as_tensor=True,
                    project_rigid=do_proj,
                    fp64_energy=fp64_energy,
                    clone_output=clone_output,
                )
            else:
                cap_p = b_mols * (n_pad * (n_pad - 1) // 2)
                ef_stage, head_stage = self._build_efh_static_callables(
                    b_mols, n_pad, (cap_p, cap_p, cap_p), do_proj
                )
                pos_req = pos_g.detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    res = ef_stage(pos_req, z_g, q_g, s_g)
                    e_int, e_tot, f_zbl = res[0], res[1], res[2]
                    if cap_p > 0 and e_int.requires_grad:
                        g_pos = torch.autograd.grad(e_int.sum(), pos_req, create_graph=False)[0]
                        f_pad = (-g_pos.detach() + f_zbl).reshape(b_mols, n_pad, 3)
                    else:
                        f_pad = torch.zeros((b_mols, n_pad, 3), device=self.device, dtype=torch.float32)
                with torch.no_grad():
                    h_pad, _ = head_stage(
                        pos_req.detach(), z_g, q_g, s_g, f_pad, *res[3:]
                    )
                e_pad = e_tot if fp64_energy else e_tot.float()

            f_list = [
                f_pad[m, :n_m].clone() if clone_output else f_pad[m, :n_m]
                for m, n_m in enumerate(sizes)
            ]
            h_list = [
                h_pad[m, : 3 * n_m, : 3 * n_m].clone()
                if clone_output
                else h_pad[m, : 3 * n_m, : 3 * n_m]
                for m, n_m in enumerate(sizes)
            ]
            if as_tensor == "packed":
                return e_pad, f_list, torch.cat([hm.reshape(-1) for hm in h_list], dim=0)
            return e_pad, f_list, h_list

        e_out, f_list, h_list = self._ragged_efh_from_ase(
            atoms_list, compute_hessian=True, project_rigid=do_proj, fp64_energy=fp64_energy
        )
        return e_out, f_list, h_list

    def _ragged_efh_from_ase(
        self,
        atoms_list: list,
        *,
        compute_hessian: bool,
        project_rigid: bool,
        fp64_energy: bool,
    ):
        from dataclasses import dataclass as _dc
        from hip_orb.graphs import canonical_message_graph, refresh_message_vectors

        graph = refresh_message_vectors(
            canonical_message_graph(self.model.adapter.from_ase_atoms_list(atoms_list, device=self.device))
        )
        n_node = graph.n_node
        b_mols = int(n_node.numel())
        sizes = [int(v) for v in n_node.tolist()]
        sizes_gpu = n_node.to(device=self.device, dtype=torch.long)
        ind = layout(tuple(sizes), str(self.device))
        ind["sizes_gpu"] = sizes_gpu
        node_owner = ind["node_owner"]
        i_all, j_all = ind["i"], ind["j"]
        pair_mol = node_owner.index_select(0, i_all) if i_all.numel() > 0 else i_all

        pos_req = graph.node_features["positions"].detach().clone().requires_grad_(True)
        z = graph.node_features["atomic_numbers"].detach().long()
        q_tot = graph.system_features.get("total_charge")
        if q_tot is None:
            q_tot = torch.zeros(b_mols, device=self.device, dtype=torch.float32)
        s_mult = graph.system_features.get("spin_multiplicity")
        if s_mult is None:
            s_mult = torch.ones(b_mols, device=self.device, dtype=torch.float32)

        with torch.enable_grad():
            vecs = (
                pos_req.index_select(0, graph.receivers) - pos_req.index_select(0, graph.senders)
                if graph.senders.numel() > 0
                else pos_req.new_empty((0, 3))
            )
            orb_layers, edges_final, charges, per_atom_e = self.backbone.forward_core(
                z,
                graph.senders,
                graph.receivers,
                vecs,
                node_owner,
                sizes_gpu,
                q_tot,
                s_mult,
                allow_chunk=False,
            )
            e_sr = (
                per_atom_e.sum().unsqueeze(0)
                if b_mols == 1
                else torch.zeros(b_mols, device=self.device, dtype=torch.float32).index_add(0, node_owner, per_atom_e)
            )
            if self.backbone.has_charges and i_all.numel() > 0:
                delta_ij = pos_req.index_select(0, j_all) - pos_req.index_select(0, i_all)
                dist_ij = torch.sqrt((delta_ij * delta_ij).sum(dim=-1).clamp_min(1e-24))
                q_pair = charges.index_select(0, i_all) * charges.index_select(0, j_all)
                if self.backbone.coulomb_sigma is None:
                    c_pair = q_pair / dist_ij
                else:
                    inv_s = 1.0 / (float(self.backbone.coulomb_sigma) * math.sqrt(2.0))
                    c_pair = q_pair * torch.erf(dist_ij * inv_s) / dist_ij
                e_coul = (
                    (float(self.backbone.coulomb_constant) * c_pair.sum()).unsqueeze(0)
                    if b_mols == 1
                    else float(self.backbone.coulomb_constant)
                    * torch.zeros(b_mols, device=self.device, dtype=torch.float32).index_add(0, pair_mol, c_pair)
                )
                e_inter = e_sr + e_coul
            else:
                e_inter = e_sr

            if e_inter.requires_grad:
                g_pos = torch.autograd.grad(e_inter.sum(), pos_req, create_graph=False)[0]
                f_inter = -g_pos.detach()
            else:
                f_inter = torch.zeros_like(pos_req)

        with torch.no_grad():
            pos_det = pos_req.detach()
            if self.backbone.zbl_module is not None and graph.senders.numel() > 0:
                w_dir = torch.full((int(graph.senders.numel()),), 0.5, device=self.device, dtype=torch.float64)
                val_dir = torch.ones((int(graph.senders.numel()),), device=self.device, dtype=torch.bool)
                e_zbl_f64, f_zbl = self.head_infer._zbl_static_energy_forces(
                    pos_det,
                    z,
                    graph.senders,
                    graph.receivers,
                    w_dir,
                    val_dir,
                    self.backbone,
                    b_mols,
                    sizes_gpu,
                    node_owner,
                )
            else:
                e_zbl_f64 = torch.zeros(b_mols, device=self.device, dtype=torch.float64)
                f_zbl = torch.zeros_like(pos_det)

            e_ref_atom = self.backbone.e_ref_table.index_select(0, z)
            e_ref_sys = (
                e_ref_atom.sum().unsqueeze(0)
                if b_mols == 1
                else torch.zeros(b_mols, device=self.device, dtype=torch.float64).index_add(0, node_owner, e_ref_atom)
            )
            e_out = e_inter.detach().double() + e_zbl_f64 + e_ref_sys
            if not fp64_energy:
                e_out = e_out.float()
            f_flat = f_inter + f_zbl
            f_list = list(f_flat.split(sizes, dim=0))

            if not compute_hessian:
                return e_out, f_list, None

            @_dc
            class _FastEqFeatures:
                orb_node_layers: list[torch.Tensor]
                edges: torch.Tensor
                senders: torch.Tensor
                receivers: torch.Tensor
                positions: torch.Tensor
                atomic_numbers: torch.Tensor
                charges: torch.Tensor
                per_atom_energy: torch.Tensor
                sizes: torch.Tensor
                constant: float
                sigma: float | None
                total_charge: torch.Tensor | None
                spin_multiplicity: torch.Tensor | None
                zbl_module: object | None
                packed_layout: dict | None = None

            feats = _FastEqFeatures(
                orb_node_layers=[t.detach() for t in orb_layers],
                edges=edges_final.detach(),
                senders=graph.senders,
                receivers=graph.receivers,
                positions=pos_det,
                atomic_numbers=z,
                charges=charges.detach(),
                per_atom_energy=per_atom_e.detach(),
                sizes=sizes_gpu,
                constant=self.backbone.coulomb_constant,
                sigma=self.backbone.coulomb_sigma,
                total_charge=q_tot,
                spin_multiplicity=s_mult,
                zbl_module=self.backbone.zbl_module,
                packed_layout=ind,
            )
            h_list = self.model.head(feats, as_tensor=False)
            if project_rigid and self.rigid_table is not None:
                pos_splits = list(pos_det.split(sizes, dim=0))
                z_splits = list(z.split(sizes, dim=0))
                h_list = [
                    fast_rigid_project_equal(
                        hm,
                        pm,
                        fm,
                        zm,
                        self.rigid_table,
                        gate=self.rigid_gate,
                        steps=self.rigid_steps,
                    )
                    for hm, pm, fm, zm in zip(h_list, pos_splits, f_list, z_splits)
                ]
            return e_out, f_list, h_list

    @torch.no_grad()
    def predict_from_ase(
        self,
        atoms_list: list,
        *,
        as_tensor: bool | str = False,
        clone_output: bool = False,
        project_rigid: bool | None = None,
    ):
        """Fast end-to-end inference from `list[ase.Atoms]` (zero unused (N, 118) CPU one-hot allocation)."""
        b_mols = len(atoms_list)
        if b_mols == 0:
            raise ValueError("atoms_list must not be empty")

        do_proj = self.project_rigid if project_rigid is None else bool(project_rigid)
        if do_proj:
            _, _, h_proj = self.predict_energy_forces_hessian(
                atoms_list,
                as_tensor=as_tensor,
                project_rigid=True,
                clone_output=clone_output,
            )
            return h_proj

        staged = self._try_stage_equal_ase(atoms_list)
        if staged is not None:
            pos_g, z_g, q_g, s_g, b_mols, n0 = staged
            return self.predict_equal_tensors(
                pos_g, z_g, q_g, s_g, b_mols, n0, as_tensor=as_tensor, clone_output=clone_output
            )

        staged_rag = self._try_stage_ragged_bucketed_ase(atoms_list)
        if staged_rag is not None and as_tensor != "pair-blocks":
            pos_g, z_g, q_g, s_g, b_mols, n_pad, sizes = staged_rag
            if self.use_cuda_graphs and pos_g.is_cuda:
                h_pad = self.predict_equal_tensors(
                    pos_g, z_g, q_g, s_g, b_mols, n_pad, as_tensor=True, clone_output=clone_output
                )
            else:
                caps = self._estimate_initial_caps(pos_g, b_mols, n_pad, z_g)
                h_pad, _ = self.head_infer.forward_static_equal_functional(
                    self.backbone, pos_g, z_g, q_g, s_g, b_mols, n_pad, *caps
                )
            h_list = [
                h_pad[m, : 3 * n_m, : 3 * n_m].clone()
                if clone_output
                else h_pad[m, : 3 * n_m, : 3 * n_m]
                for m, n_m in enumerate(sizes)
            ]
            if as_tensor == "packed":
                return torch.cat([hm.reshape(-1) for hm in h_list], dim=0)
            return h_list

        from hip_orb.graphs import canonical_message_graph, refresh_message_vectors

        graph = refresh_message_vectors(
            canonical_message_graph(self.model.adapter.from_ase_atoms_list(atoms_list, device=self.device))
        )
        return self.forward_atom_graphs(graph, as_tensor=as_tensor)

    @torch.no_grad()
    def forward_atom_graphs(self, graph, *, as_tensor: bool | str = False):
        """Fast inference from an existing `AtomGraphs` object (supports equal-size & ragged molecular batches)."""
        n_node = graph.n_node
        b_mols = int(n_node.numel())
        pos = graph.node_features["positions"].detach()
        z = graph.node_features["atomic_numbers"].detach().long()
        n_total = int(pos.shape[0])
        q_tot = graph.system_features.get("total_charge")
        if q_tot is None:
            q_tot = torch.zeros(b_mols, device=pos.device, dtype=torch.float32)
        s_mult = graph.system_features.get("spin_multiplicity")
        if s_mult is None:
            s_mult = torch.ones(b_mols, device=pos.device, dtype=torch.float32)

        if b_mols >= 1 and n_total % b_mols == 0:
            n0 = n_total // b_mols
            if n0 <= 512 and (b_mols == 1 or bool((n_node == n0).all())):
                return self.predict_equal_tensors(
                    pos, z, q_tot, s_mult, b_mols, n0, as_tensor=as_tensor, clone_output=True
                )

        sizes = [int(v) for v in n_node.tolist()]
        cell = graph.system_features.get("cell")
        has_pbc = cell is not None and bool((cell.abs() > 0).any())
        if (
            self.use_ragged_bucket_graphs
            and (not has_pbc)
            and b_mols >= 2
            and as_tensor != "pair-blocks"
            and min(sizes) > 0
            and max(sizes) <= 512
        ):
            n_pad = _pick_atom_bucket(max(sizes), self.ragged_atom_buckets)
            if b_mols <= self.cuda_graph_max_batch and (b_mols * n_pad) <= self.cuda_graph_max_total_atoms:
                pos_pad = pos.new_zeros((b_mols * n_pad, 3))
                dummy_x = 1000.0 + 20.0 * torch.arange(n_pad, device=pos.device, dtype=pos.dtype)
                pos_pad[:, 0] = dummy_x.repeat(b_mols)
                z_pad = z.new_zeros((b_mols * n_pad,))
                cur = 0
                for m, n_m in enumerate(sizes):
                    st = m * n_pad
                    pos_pad[st : st + n_m] = pos[cur : cur + n_m]
                    z_pad[st : st + n_m] = z[cur : cur + n_m]
                    cur += n_m
                if self.use_cuda_graphs and pos.is_cuda:
                    h_pad = self.predict_equal_tensors(
                        pos_pad, z_pad, q_tot, s_mult, b_mols, n_pad, as_tensor=True, clone_output=True
                    )
                else:
                    caps = self._estimate_initial_caps(pos_pad, b_mols, n_pad, z_pad)
                    h_pad, _ = self.head_infer.forward_static_equal_functional(
                        self.backbone, pos_pad, z_pad, q_tot, s_mult, b_mols, n_pad, *caps
                    )
                h_list = [h_pad[m, : 3 * n_m, : 3 * n_m].contiguous() for m, n_m in enumerate(sizes)]
                if as_tensor == "packed":
                    return torch.cat([hm.reshape(-1) for hm in h_list], dim=0)
                return h_list

        from dataclasses import dataclass as _dc

        @_dc
        class _FastEqFeatures:
            orb_node_layers: list[torch.Tensor]
            edges: torch.Tensor
            senders: torch.Tensor
            receivers: torch.Tensor
            positions: torch.Tensor
            atomic_numbers: torch.Tensor
            charges: torch.Tensor
            per_atom_energy: torch.Tensor
            sizes: torch.Tensor
            constant: float
            sigma: float | None
            total_charge: torch.Tensor | None
            spin_multiplicity: torch.Tensor | None
            zbl_module: object | None
            packed_layout: dict | None = None

        sizes = [int(v) for v in n_node.tolist()]
        ind = layout(tuple(sizes), str(pos.device))
        sizes_gpu = n_node.to(device=pos.device, dtype=torch.long)
        ind["sizes_gpu"] = sizes_gpu
        orb_layers, edges_final, charges, per_atom_e = self.backbone.forward_core(
            z,
            graph.senders,
            graph.receivers,
            graph.edge_features["vectors"],
            ind["node_owner"],
            sizes_gpu,
            q_tot,
            s_mult,
            allow_chunk=True,
        )
        feats = _FastEqFeatures(
            orb_node_layers=orb_layers,
            edges=edges_final,
            senders=graph.senders,
            receivers=graph.receivers,
            positions=pos,
            atomic_numbers=z,
            charges=charges,
            per_atom_energy=per_atom_e,
            sizes=sizes_gpu,
            constant=self.backbone.coulomb_constant,
            sigma=self.backbone.coulomb_sigma,
            total_charge=q_tot,
            spin_multiplicity=s_mult,
            zbl_module=self.backbone.zbl_module,
            packed_layout=ind,
        )
        return self.model.head(feats, as_tensor=as_tensor)
