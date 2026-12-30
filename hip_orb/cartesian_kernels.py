"""Fused CSR zero-atomic Triton kernels for Pure-Cartesian O(3) Rank-2 Matrix Message Passing & Readout.

Tensor state layout: ``(N, 12, C)`` contiguous along ``C``:
  - components ``0..8``: parity-even 3x3 global Cartesian matrix X (row-major: 00,01,02, 10,11,12, 20,21,22)
  - components ``9..11``: parity-odd 3D global Cartesian polar vector p (px, py, pz)

All kernels accumulate in FP32 registers and accept either FP32 or BF16 inputs, with CSR
destination/source pointer loops eliminating all HBM ``(E, 12, C)`` gathers and all atomic adds.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # macOS / CPU-only environments fall back to eager PyTorch kernels
    from types import SimpleNamespace

    triton = SimpleNamespace(jit=lambda fn: fn, cdiv=lambda x, y: (x + y - 1) // y)
    tl = SimpleNamespace(constexpr=int)


@lru_cache(maxsize=16)
def _device_capability(device_index: int) -> tuple[int, int]:
    if not torch.cuda.is_available():
        return (0, 0)
    return torch.cuda.get_device_capability(device_index)


def is_sm89(device: torch.device | int | str | None = None) -> bool:
    """Return True iff the target CUDA device is NVIDIA Ada Lovelace (sm_89, e.g. L40S)."""
    override = os.environ.get("HIP_ORB_FORCE_SM89", "").strip()
    if override == "1":
        return True
    if override == "0":
        return False
    if not torch.cuda.is_available():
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
    return _device_capability(idx) == (8, 9)


class _UniqueIndexSelectFn(torch.autograd.Function):
    """Gather rows at strictly unique 1D indices with zero-atomic index_copy_ backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, idx: torch.Tensor):
        ctx.save_for_backward(idx)
        ctx.n0 = x.shape[0]
        return x.index_select(0, idx)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (idx,) = ctx.saved_tensors
        dx = grad_out.new_zeros((ctx.n0, *grad_out.shape[1:]))
        if idx.numel() > 0:
            dx.index_copy_(0, idx, grad_out)
        return dx, None


def unique_index_select(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Select rows at strictly unique 1D indices (e.g. torch.nonzero) without backward atomicAdd."""
    if idx.numel() == 0:
        return x.new_empty((0, *x.shape[1:]))
    if torch.is_grad_enabled() and x.requires_grad:
        return _UniqueIndexSelectFn.apply(x, idx)
    return x.index_select(0, idx)


@dataclass
class BidirectionalCSR:
    """Destination-sorted and source-sorted CSR schedules for an arbitrary directed graph."""

    num_nodes: int
    num_edges: int
    # Original edge order e in 0..E-1:
    # dst-sorted permutation: k in dst_ptr[i]..dst_ptr[i+1] has dst=i, orig_edge=dst_edge_id[k], src=dst_src[k]
    dst_ptr: torch.Tensor
    dst_edge_id: torch.Tensor
    dst_src: torch.Tensor
    # src-sorted permutation: k in src_ptr[j]..src_ptr[j+1] has src=j, orig_edge=src_edge_id[k], dst=src_dst[k]
    src_ptr: torch.Tensor
    src_edge_id: torch.Tensor
    src_dst: torch.Tensor


def build_bidirectional_csr(src: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> BidirectionalCSR:
    """Build destination- and source-grouped CSR index arrays on GPU in ~0.05 ms."""
    device = src.device
    e = int(src.numel())
    if e == 0:
        z_ptr = torch.zeros(num_nodes + 1, device=device, dtype=torch.int32)
        z_empty = torch.empty(0, device=device, dtype=torch.int32)
        return BidirectionalCSR(num_nodes, 0, z_ptr, z_empty, z_empty, z_ptr, z_empty, z_empty)

    src32 = src.to(torch.int32)
    dst32 = dst.to(torch.int32)

    dst_order = torch.argsort(dst32, stable=True)
    dst_sorted = dst32[dst_order]
    dst_counts = torch.bincount(dst_sorted, minlength=num_nodes).to(torch.int32)
    dst_ptr = torch.zeros(num_nodes + 1, device=device, dtype=torch.int32)
    torch.cumsum(dst_counts, dim=0, out=dst_ptr[1:])
    dst_edge_id = dst_order.to(torch.int32).contiguous()
    dst_src = src32[dst_order].contiguous()

    src_order = torch.argsort(src32, stable=True)
    src_sorted = src32[src_order]
    src_counts = torch.bincount(src_sorted, minlength=num_nodes).to(torch.int32)
    src_ptr = torch.zeros(num_nodes + 1, device=device, dtype=torch.int32)
    torch.cumsum(src_counts, dim=0, out=src_ptr[1:])
    src_edge_id = src_order.to(torch.int32).contiguous()
    src_dst = dst32[src_order].contiguous()

    return BidirectionalCSR(
        num_nodes=num_nodes,
        num_edges=e,
        dst_ptr=dst_ptr,
        dst_edge_id=dst_edge_id,
        dst_src=dst_src,
        src_ptr=src_ptr,
        src_edge_id=src_edge_id,
        src_dst=src_dst,
    )


# ==============================================================================
# KERNEL 1: CSR CARTESIAN 3x3 + POLAR MESSAGE PASSING (FWD + BWD_DST_GATE + BWD_SRC)
# ==============================================================================


@triton.jit
def _csr_mp_fwd_kernel(
    U_ptr,
    V_ptr,
    G_ptr,
    EU_ptr,
    DST_PTR,
    DST_EID,
    DST_SRC,
    OUT_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    C_FAST: tl.constexpr = False,
    NC_BLOCKS: tl.constexpr = 1,
):
    if C_FAST:
        pid = tl.program_id(0).to(tl.int64)
        i = pid // NC_BLOCKS
        c_blk = pid % NC_BLOCKS
    else:
        i = tl.program_id(0).to(tl.int64)
        c_blk = tl.program_id(1).to(tl.int64)
    cs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = cs < C

    v_base = i * 12 * C + cs
    y00 = tl.load(V_ptr + v_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
    y01 = tl.load(V_ptr + v_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
    y02 = tl.load(V_ptr + v_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
    y10 = tl.load(V_ptr + v_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
    y11 = tl.load(V_ptr + v_base + 4 * C, mask=mask, other=0.0).to(tl.float32)
    y12 = tl.load(V_ptr + v_base + 5 * C, mask=mask, other=0.0).to(tl.float32)
    y20 = tl.load(V_ptr + v_base + 6 * C, mask=mask, other=0.0).to(tl.float32)
    y21 = tl.load(V_ptr + v_base + 7 * C, mask=mask, other=0.0).to(tl.float32)
    y22 = tl.load(V_ptr + v_base + 8 * C, mask=mask, other=0.0).to(tl.float32)

    acc00 = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc01 = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc02 = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc10 = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc11 = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc12 = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc20 = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc21 = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc22 = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc_px = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc_py = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc_pz = tl.zeros([BLOCK_C], dtype=tl.float32)

    start = tl.load(DST_PTR + i)
    stop = tl.load(DST_PTR + i + 1)
    third = 0.3333333333333333

    for k in range(start, stop):
        e = tl.load(DST_EID + k).to(tl.int64)
        j = tl.load(DST_SRC + k).to(tl.int64)

        ux = tl.load(EU_ptr + e * 3 + 0).to(tl.float32)
        uy = tl.load(EU_ptr + e * 3 + 1).to(tl.float32)
        uz = tl.load(EU_ptr + e * 3 + 2).to(tl.float32)

        u_base = j * 12 * C + cs
        x00 = tl.load(U_ptr + u_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        x01 = tl.load(U_ptr + u_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        x02 = tl.load(U_ptr + u_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        x10 = tl.load(U_ptr + u_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
        x11 = tl.load(U_ptr + u_base + 4 * C, mask=mask, other=0.0).to(tl.float32)
        x12 = tl.load(U_ptr + u_base + 5 * C, mask=mask, other=0.0).to(tl.float32)
        x20 = tl.load(U_ptr + u_base + 6 * C, mask=mask, other=0.0).to(tl.float32)
        x21 = tl.load(U_ptr + u_base + 7 * C, mask=mask, other=0.0).to(tl.float32)
        x22 = tl.load(U_ptr + u_base + 8 * C, mask=mask, other=0.0).to(tl.float32)
        px = tl.load(U_ptr + u_base + 9 * C, mask=mask, other=0.0).to(tl.float32)
        py = tl.load(U_ptr + u_base + 10 * C, mask=mask, other=0.0).to(tl.float32)
        pz = tl.load(U_ptr + u_base + 11 * C, mask=mask, other=0.0).to(tl.float32)

        g_base = e * 8 * C + cs
        g0 = tl.load(G_ptr + g_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        g1 = tl.load(G_ptr + g_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(G_ptr + g_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        g3 = tl.load(G_ptr + g_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
        g4 = tl.load(G_ptr + g_base + 4 * C, mask=mask, other=0.0).to(tl.float32)
        g5 = tl.load(G_ptr + g_base + 5 * C, mask=mask, other=0.0).to(tl.float32)
        g6 = tl.load(G_ptr + g_base + 6 * C, mask=mask, other=0.0).to(tl.float32)
        g7 = tl.load(G_ptr + g_base + 7 * C, mask=mask, other=0.0).to(tl.float32)

        # M = X @ Y
        m00 = x00 * y00 + x01 * y10 + x02 * y20
        m01 = x00 * y01 + x01 * y11 + x02 * y21
        m02 = x00 * y02 + x01 * y12 + x02 * y22
        m10 = x10 * y00 + x11 * y10 + x12 * y20
        m11 = x10 * y01 + x11 * y11 + x12 * y21
        m12 = x10 * y02 + x11 * y12 + x12 * y22
        m20 = x20 * y00 + x21 * y10 + x22 * y20
        m21 = x20 * y01 + x21 * y11 + x22 * y21
        m22 = x20 * y02 + x21 * y12 + x22 * y22

        e00 = ux * ux - third
        e11 = uy * uy - third
        e22 = uz * uz - third
        e01 = ux * uy
        e02 = ux * uz
        e12 = uy * uz

        acc00 += g0 * m00 + g1 * x00 + g2 * px * ux + g3 * e00 + g4
        acc01 += g0 * m01 + g1 * x01 + g2 * px * uy + g3 * e01
        acc02 += g0 * m02 + g1 * x02 + g2 * px * uz + g3 * e02
        acc10 += g0 * m10 + g1 * x10 + g2 * py * ux + g3 * e01
        acc11 += g0 * m11 + g1 * x11 + g2 * py * uy + g3 * e11 + g4
        acc12 += g0 * m12 + g1 * x12 + g2 * py * uz + g3 * e12
        acc20 += g0 * m20 + g1 * x20 + g2 * pz * ux + g3 * e02
        acc21 += g0 * m21 + g1 * x21 + g2 * pz * uy + g3 * e12
        acc22 += g0 * m22 + g1 * x22 + g2 * pz * uz + g3 * e22 + g4

        xu_x = x00 * ux + x01 * uy + x02 * uz
        xu_y = x10 * ux + x11 * uy + x12 * uz
        xu_z = x20 * ux + x21 * uy + x22 * uz

        acc_px += g5 * xu_x + g6 * px + g7 * ux
        acc_py += g5 * xu_y + g6 * py + g7 * uy
        acc_pz += g5 * xu_z + g6 * pz + g7 * uz

    tl.store(OUT_ptr + v_base + 0 * C, acc00, mask=mask)
    tl.store(OUT_ptr + v_base + 1 * C, acc01, mask=mask)
    tl.store(OUT_ptr + v_base + 2 * C, acc02, mask=mask)
    tl.store(OUT_ptr + v_base + 3 * C, acc10, mask=mask)
    tl.store(OUT_ptr + v_base + 4 * C, acc11, mask=mask)
    tl.store(OUT_ptr + v_base + 5 * C, acc12, mask=mask)
    tl.store(OUT_ptr + v_base + 6 * C, acc20, mask=mask)
    tl.store(OUT_ptr + v_base + 7 * C, acc21, mask=mask)
    tl.store(OUT_ptr + v_base + 8 * C, acc22, mask=mask)
    tl.store(OUT_ptr + v_base + 9 * C, acc_px, mask=mask)
    tl.store(OUT_ptr + v_base + 10 * C, acc_py, mask=mask)
    tl.store(OUT_ptr + v_base + 11 * C, acc_pz, mask=mask)


@triton.jit
def _csr_mp_bwd_dst_gate_kernel(
    DOUT_ptr,
    U_ptr,
    V_ptr,
    G_ptr,
    EU_ptr,
    DST_PTR,
    DST_EID,
    DST_SRC,
    DV_ptr,
    DG_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    C_FAST: tl.constexpr = False,
    NC_BLOCKS: tl.constexpr = 1,
):
    if C_FAST:
        pid = tl.program_id(0).to(tl.int64)
        i = pid // NC_BLOCKS
        c_blk = pid % NC_BLOCKS
    else:
        i = tl.program_id(0).to(tl.int64)
        c_blk = tl.program_id(1).to(tl.int64)
    cs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = cs < C

    v_base = i * 12 * C + cs
    d00 = tl.load(DOUT_ptr + v_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
    d01 = tl.load(DOUT_ptr + v_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
    d02 = tl.load(DOUT_ptr + v_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
    d10 = tl.load(DOUT_ptr + v_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
    d11 = tl.load(DOUT_ptr + v_base + 4 * C, mask=mask, other=0.0).to(tl.float32)
    d12 = tl.load(DOUT_ptr + v_base + 5 * C, mask=mask, other=0.0).to(tl.float32)
    d20 = tl.load(DOUT_ptr + v_base + 6 * C, mask=mask, other=0.0).to(tl.float32)
    d21 = tl.load(DOUT_ptr + v_base + 7 * C, mask=mask, other=0.0).to(tl.float32)
    d22 = tl.load(DOUT_ptr + v_base + 8 * C, mask=mask, other=0.0).to(tl.float32)
    dpx = tl.load(DOUT_ptr + v_base + 9 * C, mask=mask, other=0.0).to(tl.float32)
    dpy = tl.load(DOUT_ptr + v_base + 10 * C, mask=mask, other=0.0).to(tl.float32)
    dpz = tl.load(DOUT_ptr + v_base + 11 * C, mask=mask, other=0.0).to(tl.float32)

    y00 = tl.load(V_ptr + v_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
    y01 = tl.load(V_ptr + v_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
    y02 = tl.load(V_ptr + v_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
    y10 = tl.load(V_ptr + v_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
    y11 = tl.load(V_ptr + v_base + 4 * C, mask=mask, other=0.0).to(tl.float32)
    y12 = tl.load(V_ptr + v_base + 5 * C, mask=mask, other=0.0).to(tl.float32)
    y20 = tl.load(V_ptr + v_base + 6 * C, mask=mask, other=0.0).to(tl.float32)
    y21 = tl.load(V_ptr + v_base + 7 * C, mask=mask, other=0.0).to(tl.float32)
    y22 = tl.load(V_ptr + v_base + 8 * C, mask=mask, other=0.0).to(tl.float32)

    dy00 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dy01 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dy02 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dy10 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dy11 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dy12 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dy20 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dy21 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dy22 = tl.zeros([BLOCK_C], dtype=tl.float32)

    start = tl.load(DST_PTR + i)
    stop = tl.load(DST_PTR + i + 1)
    third = 0.3333333333333333

    for k in range(start, stop):
        e = tl.load(DST_EID + k).to(tl.int64)
        j = tl.load(DST_SRC + k).to(tl.int64)

        ux = tl.load(EU_ptr + e * 3 + 0).to(tl.float32)
        uy = tl.load(EU_ptr + e * 3 + 1).to(tl.float32)
        uz = tl.load(EU_ptr + e * 3 + 2).to(tl.float32)

        u_base = j * 12 * C + cs
        x00 = tl.load(U_ptr + u_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        x01 = tl.load(U_ptr + u_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        x02 = tl.load(U_ptr + u_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        x10 = tl.load(U_ptr + u_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
        x11 = tl.load(U_ptr + u_base + 4 * C, mask=mask, other=0.0).to(tl.float32)
        x12 = tl.load(U_ptr + u_base + 5 * C, mask=mask, other=0.0).to(tl.float32)
        x20 = tl.load(U_ptr + u_base + 6 * C, mask=mask, other=0.0).to(tl.float32)
        x21 = tl.load(U_ptr + u_base + 7 * C, mask=mask, other=0.0).to(tl.float32)
        x22 = tl.load(U_ptr + u_base + 8 * C, mask=mask, other=0.0).to(tl.float32)
        px = tl.load(U_ptr + u_base + 9 * C, mask=mask, other=0.0).to(tl.float32)
        py = tl.load(U_ptr + u_base + 10 * C, mask=mask, other=0.0).to(tl.float32)
        pz = tl.load(U_ptr + u_base + 11 * C, mask=mask, other=0.0).to(tl.float32)

        g_base = e * 8 * C + cs
        g0 = tl.load(G_ptr + g_base + 0 * C, mask=mask, other=0.0).to(tl.float32)

        # X^T @ D_X
        xtd00 = x00 * d00 + x10 * d10 + x20 * d20
        xtd01 = x00 * d01 + x10 * d11 + x20 * d21
        xtd02 = x00 * d02 + x10 * d12 + x20 * d22
        xtd10 = x01 * d00 + x11 * d10 + x21 * d20
        xtd11 = x01 * d01 + x11 * d11 + x21 * d21
        xtd12 = x01 * d02 + x11 * d12 + x21 * d22
        xtd20 = x02 * d00 + x12 * d10 + x22 * d20
        xtd21 = x02 * d01 + x12 * d11 + x22 * d21
        xtd22 = x02 * d02 + x12 * d12 + x22 * d22

        dy00 += g0 * xtd00
        dy01 += g0 * xtd01
        dy02 += g0 * xtd02
        dy10 += g0 * xtd10
        dy11 += g0 * xtd11
        dy12 += g0 * xtd12
        dy20 += g0 * xtd20
        dy21 += g0 * xtd21
        dy22 += g0 * xtd22

        dg0 = (
            xtd00 * y00 + xtd01 * y01 + xtd02 * y02
            + xtd10 * y10 + xtd11 * y11 + xtd12 * y12
            + xtd20 * y20 + xtd21 * y21 + xtd22 * y22
        )
        dg1 = (
            d00 * x00 + d01 * x01 + d02 * x02
            + d10 * x10 + d11 * x11 + d12 * x12
            + d20 * x20 + d21 * x21 + d22 * x22
        )
        du_x = d00 * ux + d01 * uy + d02 * uz
        du_y = d10 * ux + d11 * uy + d12 * uz
        du_z = d20 * ux + d21 * uy + d22 * uz
        dg2 = px * du_x + py * du_y + pz * du_z

        tr_d = d00 + d11 + d22
        dg3 = (
            d00 * (ux * ux - third) + d11 * (uy * uy - third) + d22 * (uz * uz - third)
            + (d01 + d10) * (ux * uy) + (d02 + d20) * (ux * uz) + (d12 + d21) * (uy * uz)
        )
        dg4 = tr_d
        xu_x = x00 * ux + x01 * uy + x02 * uz
        xu_y = x10 * ux + x11 * uy + x12 * uz
        xu_z = x20 * ux + x21 * uy + x22 * uz
        dg5 = dpx * xu_x + dpy * xu_y + dpz * xu_z
        dg6 = dpx * px + dpy * py + dpz * pz
        dg7 = dpx * ux + dpy * uy + dpz * uz

        tl.store(DG_ptr + g_base + 0 * C, dg0, mask=mask)
        tl.store(DG_ptr + g_base + 1 * C, dg1, mask=mask)
        tl.store(DG_ptr + g_base + 2 * C, dg2, mask=mask)
        tl.store(DG_ptr + g_base + 3 * C, dg3, mask=mask)
        tl.store(DG_ptr + g_base + 4 * C, dg4, mask=mask)
        tl.store(DG_ptr + g_base + 5 * C, dg5, mask=mask)
        tl.store(DG_ptr + g_base + 6 * C, dg6, mask=mask)
        tl.store(DG_ptr + g_base + 7 * C, dg7, mask=mask)

    z0 = tl.zeros([BLOCK_C], dtype=tl.float32)
    tl.store(DV_ptr + v_base + 0 * C, dy00, mask=mask)
    tl.store(DV_ptr + v_base + 1 * C, dy01, mask=mask)
    tl.store(DV_ptr + v_base + 2 * C, dy02, mask=mask)
    tl.store(DV_ptr + v_base + 3 * C, dy10, mask=mask)
    tl.store(DV_ptr + v_base + 4 * C, dy11, mask=mask)
    tl.store(DV_ptr + v_base + 5 * C, dy12, mask=mask)
    tl.store(DV_ptr + v_base + 6 * C, dy20, mask=mask)
    tl.store(DV_ptr + v_base + 7 * C, dy21, mask=mask)
    tl.store(DV_ptr + v_base + 8 * C, dy22, mask=mask)
    tl.store(DV_ptr + v_base + 9 * C, z0, mask=mask)
    tl.store(DV_ptr + v_base + 10 * C, z0, mask=mask)
    tl.store(DV_ptr + v_base + 11 * C, z0, mask=mask)


@triton.jit
def _csr_mp_bwd_src_kernel(
    DOUT_ptr,
    V_ptr,
    G_ptr,
    EU_ptr,
    SRC_PTR,
    SRC_EID,
    SRC_DST,
    DU_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    C_FAST: tl.constexpr = False,
    NC_BLOCKS: tl.constexpr = 1,
):
    if C_FAST:
        pid = tl.program_id(0).to(tl.int64)
        j = pid // NC_BLOCKS
        c_blk = pid % NC_BLOCKS
    else:
        j = tl.program_id(0).to(tl.int64)
        c_blk = tl.program_id(1).to(tl.int64)
    cs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = cs < C

    dx00 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx01 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx02 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx10 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx11 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx12 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx20 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx21 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx22 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpx_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpy_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpz_acc = tl.zeros([BLOCK_C], dtype=tl.float32)

    start = tl.load(SRC_PTR + j)
    stop = tl.load(SRC_PTR + j + 1)

    for k in range(start, stop):
        e = tl.load(SRC_EID + k).to(tl.int64)
        i = tl.load(SRC_DST + k).to(tl.int64)

        ux = tl.load(EU_ptr + e * 3 + 0).to(tl.float32)
        uy = tl.load(EU_ptr + e * 3 + 1).to(tl.float32)
        uz = tl.load(EU_ptr + e * 3 + 2).to(tl.float32)

        v_base = i * 12 * C + cs
        d00 = tl.load(DOUT_ptr + v_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        d01 = tl.load(DOUT_ptr + v_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        d02 = tl.load(DOUT_ptr + v_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        d10 = tl.load(DOUT_ptr + v_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
        d11 = tl.load(DOUT_ptr + v_base + 4 * C, mask=mask, other=0.0).to(tl.float32)
        d12 = tl.load(DOUT_ptr + v_base + 5 * C, mask=mask, other=0.0).to(tl.float32)
        d20 = tl.load(DOUT_ptr + v_base + 6 * C, mask=mask, other=0.0).to(tl.float32)
        d21 = tl.load(DOUT_ptr + v_base + 7 * C, mask=mask, other=0.0).to(tl.float32)
        d22 = tl.load(DOUT_ptr + v_base + 8 * C, mask=mask, other=0.0).to(tl.float32)
        dpx = tl.load(DOUT_ptr + v_base + 9 * C, mask=mask, other=0.0).to(tl.float32)
        dpy = tl.load(DOUT_ptr + v_base + 10 * C, mask=mask, other=0.0).to(tl.float32)
        dpz = tl.load(DOUT_ptr + v_base + 11 * C, mask=mask, other=0.0).to(tl.float32)

        y00 = tl.load(V_ptr + v_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        y01 = tl.load(V_ptr + v_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        y02 = tl.load(V_ptr + v_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        y10 = tl.load(V_ptr + v_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
        y11 = tl.load(V_ptr + v_base + 4 * C, mask=mask, other=0.0).to(tl.float32)
        y12 = tl.load(V_ptr + v_base + 5 * C, mask=mask, other=0.0).to(tl.float32)
        y20 = tl.load(V_ptr + v_base + 6 * C, mask=mask, other=0.0).to(tl.float32)
        y21 = tl.load(V_ptr + v_base + 7 * C, mask=mask, other=0.0).to(tl.float32)
        y22 = tl.load(V_ptr + v_base + 8 * C, mask=mask, other=0.0).to(tl.float32)

        g_base = e * 8 * C + cs
        g0 = tl.load(G_ptr + g_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        g1 = tl.load(G_ptr + g_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(G_ptr + g_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        g5 = tl.load(G_ptr + g_base + 5 * C, mask=mask, other=0.0).to(tl.float32)
        g6 = tl.load(G_ptr + g_base + 6 * C, mask=mask, other=0.0).to(tl.float32)

        # D_X @ Y^T
        dx00 += g0 * (d00 * y00 + d01 * y01 + d02 * y02) + g1 * d00 + g5 * dpx * ux
        dx01 += g0 * (d00 * y10 + d01 * y11 + d02 * y12) + g1 * d01 + g5 * dpx * uy
        dx02 += g0 * (d00 * y20 + d01 * y21 + d02 * y22) + g1 * d02 + g5 * dpx * uz
        dx10 += g0 * (d10 * y00 + d11 * y01 + d12 * y02) + g1 * d10 + g5 * dpy * ux
        dx11 += g0 * (d10 * y10 + d11 * y11 + d12 * y12) + g1 * d11 + g5 * dpy * uy
        dx12 += g0 * (d10 * y20 + d11 * y21 + d12 * y22) + g1 * d12 + g5 * dpy * uz
        dx20 += g0 * (d20 * y00 + d21 * y01 + d22 * y02) + g1 * d20 + g5 * dpz * ux
        dx21 += g0 * (d20 * y10 + d21 * y11 + d22 * y12) + g1 * d21 + g5 * dpz * uy
        dx22 += g0 * (d20 * y20 + d21 * y21 + d22 * y22) + g1 * d22 + g5 * dpz * uz

        dpx_acc += g2 * (d00 * ux + d01 * uy + d02 * uz) + g6 * dpx
        dpy_acc += g2 * (d10 * ux + d11 * uy + d12 * uz) + g6 * dpy
        dpz_acc += g2 * (d20 * ux + d21 * uy + d22 * uz) + g6 * dpz

    u_base = j * 12 * C + cs
    tl.store(DU_ptr + u_base + 0 * C, dx00, mask=mask)
    tl.store(DU_ptr + u_base + 1 * C, dx01, mask=mask)
    tl.store(DU_ptr + u_base + 2 * C, dx02, mask=mask)
    tl.store(DU_ptr + u_base + 3 * C, dx10, mask=mask)
    tl.store(DU_ptr + u_base + 4 * C, dx11, mask=mask)
    tl.store(DU_ptr + u_base + 5 * C, dx12, mask=mask)
    tl.store(DU_ptr + u_base + 6 * C, dx20, mask=mask)
    tl.store(DU_ptr + u_base + 7 * C, dx21, mask=mask)
    tl.store(DU_ptr + u_base + 8 * C, dx22, mask=mask)
    tl.store(DU_ptr + u_base + 9 * C, dpx_acc, mask=mask)
    tl.store(DU_ptr + u_base + 10 * C, dpy_acc, mask=mask)
    tl.store(DU_ptr + u_base + 11 * C, dpz_acc, mask=mask)


class _CSRCartesianMPFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, U: torch.Tensor, V: torch.Tensor, G: torch.Tensor, edge_u: torch.Tensor, csr: BidirectionalCSR):
        U_c = U.contiguous()
        V_c = V.contiguous()
        G_c = G.contiguous()
        eu_c = edge_u.contiguous()
        n, _, c = U_c.shape
        out = torch.zeros_like(U_c)
        if csr.num_edges > 0 and n > 0:
            if is_sm89(U_c.device):
                block_c = 128 if c >= 128 else 64
                warps = 4 if block_c == 128 else 2
                nc_blocks = triton.cdiv(c, block_c)
                _csr_mp_fwd_kernel[(n * nc_blocks,)](
                    U_c,
                    V_c,
                    G_c,
                    eu_c,
                    csr.dst_ptr,
                    csr.dst_edge_id,
                    csr.dst_src,
                    out,
                    C=c,
                    BLOCK_C=block_c,
                    C_FAST=True,
                    NC_BLOCKS=nc_blocks,
                    num_warps=warps,
                    num_stages=2,
                )
            else:
                block_c = 64
                grid = (n, triton.cdiv(c, block_c))
                _csr_mp_fwd_kernel[grid](
                    U_c, V_c, G_c, eu_c, csr.dst_ptr, csr.dst_edge_id, csr.dst_src, out, C=c, BLOCK_C=block_c, num_warps=2
                )
        ctx.save_for_backward(U_c, V_c, G_c, eu_c)
        ctx.csr = csr
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        U_c, V_c, G_c, eu_c = ctx.saved_tensors
        csr: BidirectionalCSR = ctx.csr
        dout_c = dout.contiguous()
        n, _, c = U_c.shape
        dU = torch.zeros_like(U_c)
        dV = torch.zeros_like(V_c)
        dG = torch.zeros_like(G_c)
        if csr.num_edges > 0 and n > 0:
            if is_sm89(U_c.device):
                block_c = 128 if c >= 128 else 64
                warps = 4 if block_c == 128 else 2
                nc_blocks = triton.cdiv(c, block_c)
                grid_1d = (n * nc_blocks,)
                _csr_mp_bwd_dst_gate_kernel[grid_1d](
                    dout_c,
                    U_c,
                    V_c,
                    G_c,
                    eu_c,
                    csr.dst_ptr,
                    csr.dst_edge_id,
                    csr.dst_src,
                    dV,
                    dG,
                    C=c,
                    BLOCK_C=block_c,
                    C_FAST=True,
                    NC_BLOCKS=nc_blocks,
                    num_warps=warps,
                    num_stages=2,
                )
                _csr_mp_bwd_src_kernel[grid_1d](
                    dout_c,
                    V_c,
                    G_c,
                    eu_c,
                    csr.src_ptr,
                    csr.src_edge_id,
                    csr.src_dst,
                    dU,
                    C=c,
                    BLOCK_C=block_c,
                    C_FAST=True,
                    NC_BLOCKS=nc_blocks,
                    num_warps=warps,
                    num_stages=2,
                )
            else:
                block_c = 64
                grid = (n, triton.cdiv(c, block_c))
                _csr_mp_bwd_dst_gate_kernel[grid](
                    dout_c, U_c, V_c, G_c, eu_c, csr.dst_ptr, csr.dst_edge_id, csr.dst_src, dV, dG, C=c, BLOCK_C=block_c, num_warps=2
                )
                _csr_mp_bwd_src_kernel[grid](
                    dout_c, V_c, G_c, eu_c, csr.src_ptr, csr.src_edge_id, csr.src_dst, dU, C=c, BLOCK_C=block_c, num_warps=2
                )
        return dU, dV, dG, None, None


def csr_cartesian_mp(
    U: torch.Tensor, V: torch.Tensor, G: torch.Tensor, edge_u: torch.Tensor, csr: BidirectionalCSR
) -> torch.Tensor:
    if U.is_cuda and U.dtype in (torch.float32, torch.bfloat16, torch.float16):
        return _CSRCartesianMPFn.apply(U, V, G, edge_u, csr)
    return _csr_cartesian_mp_eager(U, V, G, edge_u, csr)


def _csr_cartesian_mp_eager(
    U: torch.Tensor, V: torch.Tensor, G: torch.Tensor, edge_u: torch.Tensor, csr: BidirectionalCSR
) -> torch.Tensor:
    """Reference PyTorch implementation (also used for CPU tests & FP64 gradcheck)."""
    n, _, c = U.shape
    if csr.num_edges == 0:
        return torch.zeros_like(U)
    # Reconstruct original src, dst from csr
    src = torch.empty(csr.num_edges, device=U.device, dtype=torch.long)
    dst = torch.empty(csr.num_edges, device=U.device, dtype=torch.long)
    counts = (csr.dst_ptr[1:] - csr.dst_ptr[:-1]).long()
    dst_sorted = torch.arange(n, device=U.device, dtype=torch.long).repeat_interleave(counts)
    eids = csr.dst_edge_id.long()
    src[eids] = csr.dst_src.long()
    dst[eids] = dst_sorted

    X = U[src, :9, :].permute(0, 2, 1).reshape(-1, c, 3, 3)
    p = U[src, 9:12, :].permute(0, 2, 1)  # (E, C, 3)
    Y = V[dst, :9, :].permute(0, 2, 1).reshape(-1, c, 3, 3)
    u = edge_u.to(U.dtype)
    eye = torch.eye(3, device=U.device, dtype=U.dtype)
    e2 = u[:, :, None] * u[:, None, :] - (1.0 / 3.0) * eye[None]  # (E, 3, 3)

    M = torch.matmul(X, Y)
    pu = p[:, :, :, None] * u[:, None, None, :]
    dX = (
        G[:, 0, :, None, None] * M
        + G[:, 1, :, None, None] * X
        + G[:, 2, :, None, None] * pu
        + G[:, 3, :, None, None] * e2[:, None]
        + G[:, 4, :, None, None] * eye[None, None]
    )
    xu = torch.matmul(X, u[:, None, :, None]).squeeze(-1)  # (E, C, 3)
    dp = G[:, 5, :, None] * xu + G[:, 6, :, None] * p + G[:, 7, :, None] * u[:, None, :]

    msg = torch.cat((dX.reshape(-1, c, 9), dp), dim=-1).permute(0, 2, 1)  # (E, 12, C)
    out = torch.zeros_like(U)
    out.index_add_(0, dst, msg)
    return out


# ==============================================================================
# KERNEL 2: FUSED PAIR O(3) INVARIANT EXTRACTION (FWD + ZERO-ATOMIC CSR BWD)
# ==============================================================================


@triton.jit
def _pair_inv_fwd_kernel(
    H_ptr,
    SRC_ptr,
    DST_ptr,
    EU_ptr,
    INV_ptr,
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

    a = tl.load(SRC_ptr + e).to(tl.int64)
    b = tl.load(DST_ptr + e).to(tl.int64)
    ux = tl.load(EU_ptr + e * 3 + 0).to(tl.float32)
    uy = tl.load(EU_ptr + e * 3 + 1).to(tl.float32)
    uz = tl.load(EU_ptr + e * 3 + 2).to(tl.float32)

    ha = a * 12 * C + cs
    xa00 = tl.load(H_ptr + ha + 0 * C, mask=mask, other=0.0).to(tl.float32)
    xa01 = tl.load(H_ptr + ha + 1 * C, mask=mask, other=0.0).to(tl.float32)
    xa02 = tl.load(H_ptr + ha + 2 * C, mask=mask, other=0.0).to(tl.float32)
    xa10 = tl.load(H_ptr + ha + 3 * C, mask=mask, other=0.0).to(tl.float32)
    xa11 = tl.load(H_ptr + ha + 4 * C, mask=mask, other=0.0).to(tl.float32)
    xa12 = tl.load(H_ptr + ha + 5 * C, mask=mask, other=0.0).to(tl.float32)
    xa20 = tl.load(H_ptr + ha + 6 * C, mask=mask, other=0.0).to(tl.float32)
    xa21 = tl.load(H_ptr + ha + 7 * C, mask=mask, other=0.0).to(tl.float32)
    xa22 = tl.load(H_ptr + ha + 8 * C, mask=mask, other=0.0).to(tl.float32)
    pax = tl.load(H_ptr + ha + 9 * C, mask=mask, other=0.0).to(tl.float32)
    pay = tl.load(H_ptr + ha + 10 * C, mask=mask, other=0.0).to(tl.float32)
    paz = tl.load(H_ptr + ha + 11 * C, mask=mask, other=0.0).to(tl.float32)

    hb = b * 12 * C + cs
    xb00 = tl.load(H_ptr + hb + 0 * C, mask=mask, other=0.0).to(tl.float32)
    xb01 = tl.load(H_ptr + hb + 1 * C, mask=mask, other=0.0).to(tl.float32)
    xb02 = tl.load(H_ptr + hb + 2 * C, mask=mask, other=0.0).to(tl.float32)
    xb10 = tl.load(H_ptr + hb + 3 * C, mask=mask, other=0.0).to(tl.float32)
    xb11 = tl.load(H_ptr + hb + 4 * C, mask=mask, other=0.0).to(tl.float32)
    xb12 = tl.load(H_ptr + hb + 5 * C, mask=mask, other=0.0).to(tl.float32)
    xb20 = tl.load(H_ptr + hb + 6 * C, mask=mask, other=0.0).to(tl.float32)
    xb21 = tl.load(H_ptr + hb + 7 * C, mask=mask, other=0.0).to(tl.float32)
    xb22 = tl.load(H_ptr + hb + 8 * C, mask=mask, other=0.0).to(tl.float32)
    pbx = tl.load(H_ptr + hb + 9 * C, mask=mask, other=0.0).to(tl.float32)
    pby = tl.load(H_ptr + hb + 10 * C, mask=mask, other=0.0).to(tl.float32)
    pbz = tl.load(H_ptr + hb + 11 * C, mask=mask, other=0.0).to(tl.float32)

    third = 0.3333333333333333
    inv0 = (xa00 + xa11 + xa22) * third
    inv1 = (xb00 + xb11 + xb22) * third
    inv2 = (
        xa00 * xb00 + xa01 * xb01 + xa02 * xb02
        + xa10 * xb10 + xa11 * xb11 + xa12 * xb12
        + xa20 * xb20 + xa21 * xb21 + xa22 * xb22
    )
    qax = xa00 * ux + xa01 * uy + xa02 * uz
    qay = xa10 * ux + xa11 * uy + xa12 * uz
    qaz = xa20 * ux + xa21 * uy + xa22 * uz
    qbx = xb00 * ux + xb01 * uy + xb02 * uz
    qby = xb10 * ux + xb11 * uy + xb12 * uz
    qbz = xb20 * ux + xb21 * uy + xb22 * uz

    inv3 = qax * qbx + qay * qby + qaz * qbz
    inv4 = ux * qax + uy * qay + uz * qaz
    inv5 = ux * qbx + uy * qby + uz * qbz
    inv6 = pax * pbx + pay * pby + paz * pbz
    inv7 = (pax - pbx) * ux + (pay - pby) * uy + (paz - pbz) * uz

    ib = e * 8 * C + cs
    tl.store(INV_ptr + ib + 0 * C, inv0, mask=mask)
    tl.store(INV_ptr + ib + 1 * C, inv1, mask=mask)
    tl.store(INV_ptr + ib + 2 * C, inv2, mask=mask)
    tl.store(INV_ptr + ib + 3 * C, inv3, mask=mask)
    tl.store(INV_ptr + ib + 4 * C, inv4, mask=mask)
    tl.store(INV_ptr + ib + 5 * C, inv5, mask=mask)
    tl.store(INV_ptr + ib + 6 * C, inv6, mask=mask)
    tl.store(INV_ptr + ib + 7 * C, inv7, mask=mask)


@triton.jit
def _pair_inv_bwd_kernel(
    GINV_ptr,
    H_ptr,
    EU_ptr,
    SRC_PTR,
    SRC_EID,
    SRC_DST,
    DST_PTR,
    DST_EID,
    DST_SRC,
    DH_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    C_FAST: tl.constexpr = False,
    NC_BLOCKS: tl.constexpr = 1,
):
    if C_FAST:
        pid = tl.program_id(0).to(tl.int64)
        node = pid // NC_BLOCKS
        c_blk = pid % NC_BLOCKS
    else:
        node = tl.program_id(0).to(tl.int64)
        c_blk = tl.program_id(1).to(tl.int64)
    cs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = cs < C
    third = 0.3333333333333333

    dx00 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx01 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx02 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx10 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx11 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx12 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx20 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx21 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx22 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpx = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpy = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpz = tl.zeros([BLOCK_C], dtype=tl.float32)

    # 1. Outgoing pairs e: node (a) -> b
    s_start = tl.load(SRC_PTR + node)
    s_stop = tl.load(SRC_PTR + node + 1)
    for k in range(s_start, s_stop):
        e = tl.load(SRC_EID + k).to(tl.int64)
        b = tl.load(SRC_DST + k).to(tl.int64)
        ux = tl.load(EU_ptr + e * 3 + 0).to(tl.float32)
        uy = tl.load(EU_ptr + e * 3 + 1).to(tl.float32)
        uz = tl.load(EU_ptr + e * 3 + 2).to(tl.float32)

        hb = b * 12 * C + cs
        xb00 = tl.load(H_ptr + hb + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xb01 = tl.load(H_ptr + hb + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xb02 = tl.load(H_ptr + hb + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xb10 = tl.load(H_ptr + hb + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xb11 = tl.load(H_ptr + hb + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xb12 = tl.load(H_ptr + hb + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xb20 = tl.load(H_ptr + hb + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xb21 = tl.load(H_ptr + hb + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xb22 = tl.load(H_ptr + hb + 8 * C, mask=mask, other=0.0).to(tl.float32)
        pbx = tl.load(H_ptr + hb + 9 * C, mask=mask, other=0.0).to(tl.float32)
        pby = tl.load(H_ptr + hb + 10 * C, mask=mask, other=0.0).to(tl.float32)
        pbz = tl.load(H_ptr + hb + 11 * C, mask=mask, other=0.0).to(tl.float32)

        gb = e * 8 * C + cs
        g0 = tl.load(GINV_ptr + gb + 0 * C, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(GINV_ptr + gb + 2 * C, mask=mask, other=0.0).to(tl.float32)
        g3 = tl.load(GINV_ptr + gb + 3 * C, mask=mask, other=0.0).to(tl.float32)
        g4 = tl.load(GINV_ptr + gb + 4 * C, mask=mask, other=0.0).to(tl.float32)
        g6 = tl.load(GINV_ptr + gb + 6 * C, mask=mask, other=0.0).to(tl.float32)
        g7 = tl.load(GINV_ptr + gb + 7 * C, mask=mask, other=0.0).to(tl.float32)

        qbx = xb00 * ux + xb01 * uy + xb02 * uz
        qby = xb10 * ux + xb11 * uy + xb12 * uz
        qbz = xb20 * ux + xb21 * uy + xb22 * uz
        vx = g3 * qbx + g4 * ux
        vy = g3 * qby + g4 * uy
        vz = g3 * qbz + g4 * uz

        dx00 += g0 * third + g2 * xb00 + vx * ux
        dx01 += g2 * xb01 + vx * uy
        dx02 += g2 * xb02 + vx * uz
        dx10 += g2 * xb10 + vy * ux
        dx11 += g0 * third + g2 * xb11 + vy * uy
        dx12 += g2 * xb12 + vy * uz
        dx20 += g2 * xb20 + vz * ux
        dx21 += g2 * xb21 + vz * uy
        dx22 += g0 * third + g2 * xb22 + vz * uz
        dpx += g6 * pbx + g7 * ux
        dpy += g6 * pby + g7 * uy
        dpz += g6 * pbz + g7 * uz

    # 2. Incoming pairs e: a -> node (b)
    d_start = tl.load(DST_PTR + node)
    d_stop = tl.load(DST_PTR + node + 1)
    for k in range(d_start, d_stop):
        e = tl.load(DST_EID + k).to(tl.int64)
        a = tl.load(DST_SRC + k).to(tl.int64)
        ux = tl.load(EU_ptr + e * 3 + 0).to(tl.float32)
        uy = tl.load(EU_ptr + e * 3 + 1).to(tl.float32)
        uz = tl.load(EU_ptr + e * 3 + 2).to(tl.float32)

        ha = a * 12 * C + cs
        xa00 = tl.load(H_ptr + ha + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xa01 = tl.load(H_ptr + ha + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xa02 = tl.load(H_ptr + ha + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xa10 = tl.load(H_ptr + ha + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xa11 = tl.load(H_ptr + ha + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xa12 = tl.load(H_ptr + ha + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xa20 = tl.load(H_ptr + ha + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xa21 = tl.load(H_ptr + ha + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xa22 = tl.load(H_ptr + ha + 8 * C, mask=mask, other=0.0).to(tl.float32)
        pax = tl.load(H_ptr + ha + 9 * C, mask=mask, other=0.0).to(tl.float32)
        pay = tl.load(H_ptr + ha + 10 * C, mask=mask, other=0.0).to(tl.float32)
        paz = tl.load(H_ptr + ha + 11 * C, mask=mask, other=0.0).to(tl.float32)

        gb = e * 8 * C + cs
        g1 = tl.load(GINV_ptr + gb + 1 * C, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(GINV_ptr + gb + 2 * C, mask=mask, other=0.0).to(tl.float32)
        g3 = tl.load(GINV_ptr + gb + 3 * C, mask=mask, other=0.0).to(tl.float32)
        g5 = tl.load(GINV_ptr + gb + 5 * C, mask=mask, other=0.0).to(tl.float32)
        g6 = tl.load(GINV_ptr + gb + 6 * C, mask=mask, other=0.0).to(tl.float32)
        g7 = tl.load(GINV_ptr + gb + 7 * C, mask=mask, other=0.0).to(tl.float32)

        qax = xa00 * ux + xa01 * uy + xa02 * uz
        qay = xa10 * ux + xa11 * uy + xa12 * uz
        qaz = xa20 * ux + xa21 * uy + xa22 * uz
        vx = g3 * qax + g5 * ux
        vy = g3 * qay + g5 * uy
        vz = g3 * qaz + g5 * uz

        dx00 += g1 * third + g2 * xa00 + vx * ux
        dx01 += g2 * xa01 + vx * uy
        dx02 += g2 * xa02 + vx * uz
        dx10 += g2 * xa10 + vy * ux
        dx11 += g1 * third + g2 * xa11 + vy * uy
        dx12 += g2 * xa12 + vy * uz
        dx20 += g2 * xa20 + vz * ux
        dx21 += g2 * xa21 + vz * uy
        dx22 += g1 * third + g2 * xa22 + vz * uz
        dpx += g6 * pax - g7 * ux
        dpy += g6 * pay - g7 * uy
        dpz += g6 * paz - g7 * uz

    hb_out = node * 12 * C + cs
    tl.store(DH_ptr + hb_out + 0 * C, dx00, mask=mask)
    tl.store(DH_ptr + hb_out + 1 * C, dx01, mask=mask)
    tl.store(DH_ptr + hb_out + 2 * C, dx02, mask=mask)
    tl.store(DH_ptr + hb_out + 3 * C, dx10, mask=mask)
    tl.store(DH_ptr + hb_out + 4 * C, dx11, mask=mask)
    tl.store(DH_ptr + hb_out + 5 * C, dx12, mask=mask)
    tl.store(DH_ptr + hb_out + 6 * C, dx20, mask=mask)
    tl.store(DH_ptr + hb_out + 7 * C, dx21, mask=mask)
    tl.store(DH_ptr + hb_out + 8 * C, dx22, mask=mask)
    tl.store(DH_ptr + hb_out + 9 * C, dpx, mask=mask)
    tl.store(DH_ptr + hb_out + 10 * C, dpy, mask=mask)
    tl.store(DH_ptr + hb_out + 11 * C, dpz, mask=mask)


class _CartesianPairInvariantsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, H: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, edge_u: torch.Tensor, csr: BidirectionalCSR):
        H_c = H.contiguous()
        src32 = src.to(torch.int32).contiguous()
        dst32 = dst.to(torch.int32).contiguous()
        eu_c = edge_u.contiguous()
        c = H_c.shape[2]
        e = int(src32.numel())
        inv = H_c.new_empty((e, 8, c))
        if e > 0:
            if is_sm89(H_c.device):
                block_c = 256 if c >= 256 else (128 if c >= 128 else 64)
                warps = 8 if block_c == 256 else (4 if block_c == 128 else 2)
                nc_blocks = triton.cdiv(c, block_c)
                _pair_inv_fwd_kernel[(e * nc_blocks,)](
                    H_c,
                    src32,
                    dst32,
                    eu_c,
                    inv,
                    C=c,
                    BLOCK_C=block_c,
                    C_FAST=True,
                    NC_BLOCKS=nc_blocks,
                    num_warps=warps,
                    num_stages=2,
                )
            else:
                block_c = 64
                _pair_inv_fwd_kernel[(e, triton.cdiv(c, block_c))](
                    H_c, src32, dst32, eu_c, inv, C=c, BLOCK_C=block_c, num_warps=2
                )
        ctx.save_for_backward(H_c, eu_c)
        ctx.csr = csr
        return inv.reshape(e, 8 * c)

    @staticmethod
    def backward(ctx, grad_inv_flat: torch.Tensor):
        H_c, eu_c = ctx.saved_tensors
        csr: BidirectionalCSR = ctx.csr
        n, _, c = H_c.shape
        e = csr.num_edges
        ginv = grad_inv_flat.reshape(e, 8, c).contiguous()
        dH = torch.zeros_like(H_c)
        if e > 0 and n > 0:
            if is_sm89(H_c.device):
                block_c = 128 if c >= 128 else 64
                warps = 4 if block_c == 128 else 2
                nc_blocks = triton.cdiv(c, block_c)
                _pair_inv_bwd_kernel[(n * nc_blocks,)](
                    ginv,
                    H_c,
                    eu_c,
                    csr.src_ptr,
                    csr.src_edge_id,
                    csr.src_dst,
                    csr.dst_ptr,
                    csr.dst_edge_id,
                    csr.dst_src,
                    dH,
                    C=c,
                    BLOCK_C=block_c,
                    C_FAST=True,
                    NC_BLOCKS=nc_blocks,
                    num_warps=warps,
                    num_stages=2,
                )
            else:
                block_c = 64
                _pair_inv_bwd_kernel[(n, triton.cdiv(c, block_c))](
                    ginv,
                    H_c,
                    eu_c,
                    csr.src_ptr,
                    csr.src_edge_id,
                    csr.src_dst,
                    csr.dst_ptr,
                    csr.dst_edge_id,
                    csr.dst_src,
                    dH,
                    C=c,
                    BLOCK_C=block_c,
                    num_warps=2,
                )
        return dH, None, None, None, None


def cartesian_pair_invariants(
    H: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, edge_u: torch.Tensor, csr: BidirectionalCSR
) -> torch.Tensor:
    if H.is_cuda and H.dtype in (torch.float32, torch.bfloat16):
        return _CartesianPairInvariantsFn.apply(H, src, dst, edge_u, csr)
    return _cartesian_pair_invariants_eager(H, src, dst, edge_u)


def _cartesian_pair_invariants_eager(
    H: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, edge_u: torch.Tensor
) -> torch.Tensor:
    c = H.shape[2]
    e = int(src.numel())
    if e == 0:
        return H.new_empty((0, 8 * c))
    Xa = H[src, :9, :].permute(0, 2, 1).reshape(e, c, 3, 3)
    Xb = H[dst, :9, :].permute(0, 2, 1).reshape(e, c, 3, 3)
    pa = H[src, 9:12, :].permute(0, 2, 1)
    pb = H[dst, 9:12, :].permute(0, 2, 1)
    u = edge_u.to(H.dtype)

    inv0 = Xa.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    inv1 = Xb.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    inv2 = (Xa * Xb).sum(dim=(-2, -1))
    qa = torch.matmul(Xa, u[:, None, :, None]).squeeze(-1)
    qb = torch.matmul(Xb, u[:, None, :, None]).squeeze(-1)
    inv3 = (qa * qb).sum(dim=-1)
    inv4 = (qa * u[:, None, :]).sum(dim=-1)
    inv5 = (qb * u[:, None, :]).sum(dim=-1)
    inv6 = (pa * pb).sum(dim=-1)
    inv7 = ((pa - pb) * u[:, None, :]).sum(dim=-1)
    return torch.stack((inv0, inv1, inv2, inv3, inv4, inv5, inv6, inv7), dim=1).reshape(e, 8 * c)


# ==============================================================================
# KERNEL 3: FUSED PAIR 3x3 BLOCK + 3D POLAR CHARGE-FLUX CONTRACTION (FWD + BWD)
# ==============================================================================


@triton.jit
def _pair_contract_fwd_kernel(
    H_ptr,
    W_ptr,
    SRC_ptr,
    DST_ptr,
    EU_ptr,
    B_ptr,
    Q_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    a = tl.load(SRC_ptr + e).to(tl.int64)
    b = tl.load(DST_ptr + e).to(tl.int64)
    ux = tl.load(EU_ptr + e * 3 + 0).to(tl.float32)
    uy = tl.load(EU_ptr + e * 3 + 1).to(tl.float32)
    uz = tl.load(EU_ptr + e * 3 + 2).to(tl.float32)

    b00 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b01 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b02 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b10 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b11 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b12 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b20 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b21 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b22 = tl.zeros([BLOCK_C], dtype=tl.float32)
    qx = tl.zeros([BLOCK_C], dtype=tl.float32)
    qy = tl.zeros([BLOCK_C], dtype=tl.float32)
    qz = tl.zeros([BLOCK_C], dtype=tl.float32)

    for c_start in range(0, C, BLOCK_C):
        cs = c_start + tl.arange(0, BLOCK_C).to(tl.int64)
        mask = cs < C

        ha = a * 12 * C + cs
        xa00 = tl.load(H_ptr + ha + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xa01 = tl.load(H_ptr + ha + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xa02 = tl.load(H_ptr + ha + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xa10 = tl.load(H_ptr + ha + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xa11 = tl.load(H_ptr + ha + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xa12 = tl.load(H_ptr + ha + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xa20 = tl.load(H_ptr + ha + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xa21 = tl.load(H_ptr + ha + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xa22 = tl.load(H_ptr + ha + 8 * C, mask=mask, other=0.0).to(tl.float32)
        pax = tl.load(H_ptr + ha + 9 * C, mask=mask, other=0.0).to(tl.float32)
        pay = tl.load(H_ptr + ha + 10 * C, mask=mask, other=0.0).to(tl.float32)
        paz = tl.load(H_ptr + ha + 11 * C, mask=mask, other=0.0).to(tl.float32)

        hb = b * 12 * C + cs
        xb00 = tl.load(H_ptr + hb + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xb01 = tl.load(H_ptr + hb + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xb02 = tl.load(H_ptr + hb + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xb10 = tl.load(H_ptr + hb + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xb11 = tl.load(H_ptr + hb + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xb12 = tl.load(H_ptr + hb + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xb20 = tl.load(H_ptr + hb + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xb21 = tl.load(H_ptr + hb + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xb22 = tl.load(H_ptr + hb + 8 * C, mask=mask, other=0.0).to(tl.float32)
        pbx = tl.load(H_ptr + hb + 9 * C, mask=mask, other=0.0).to(tl.float32)
        pby = tl.load(H_ptr + hb + 10 * C, mask=mask, other=0.0).to(tl.float32)
        pbz = tl.load(H_ptr + hb + 11 * C, mask=mask, other=0.0).to(tl.float32)

        wb = e * 8 * C + cs
        w0 = tl.load(W_ptr + wb + 0 * C, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + wb + 1 * C, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + wb + 2 * C, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + wb + 3 * C, mask=mask, other=0.0).to(tl.float32)
        w4 = tl.load(W_ptr + wb + 4 * C, mask=mask, other=0.0).to(tl.float32)
        w5 = tl.load(W_ptr + wb + 5 * C, mask=mask, other=0.0).to(tl.float32)
        w6 = tl.load(W_ptr + wb + 6 * C, mask=mask, other=0.0).to(tl.float32)
        w7 = tl.load(W_ptr + wb + 7 * C, mask=mask, other=0.0).to(tl.float32)

        # w2*(Xa @ Xb) + w3*(Xb @ Xa^T)
        b00 += w0 * xa00 + w1 * xb00 + w2 * (xa00 * xb00 + xa01 * xb10 + xa02 * xb20) + w3 * (xb00 * xa00 + xb01 * xa01 + xb02 * xa02) + w4 * pax * ux + w5 * ux * pbx
        b01 += w0 * xa01 + w1 * xb01 + w2 * (xa00 * xb01 + xa01 * xb11 + xa02 * xb21) + w3 * (xb00 * xa10 + xb01 * xa11 + xb02 * xa12) + w4 * pax * uy + w5 * ux * pby
        b02 += w0 * xa02 + w1 * xb02 + w2 * (xa00 * xb02 + xa01 * xb12 + xa02 * xb22) + w3 * (xb00 * xa20 + xb01 * xa21 + xb02 * xa22) + w4 * pax * uz + w5 * ux * pbz

        b10 += w0 * xa10 + w1 * xb10 + w2 * (xa10 * xb00 + xa11 * xb10 + xa12 * xb20) + w3 * (xb10 * xa00 + xb11 * xa01 + xb12 * xa02) + w4 * pay * ux + w5 * uy * pbx
        b11 += w0 * xa11 + w1 * xb11 + w2 * (xa10 * xb01 + xa11 * xb11 + xa12 * xb21) + w3 * (xb10 * xa10 + xb11 * xa11 + xb12 * xa12) + w4 * pay * uy + w5 * uy * pby
        b12 += w0 * xa12 + w1 * xb12 + w2 * (xa10 * xb02 + xa11 * xb12 + xa12 * xb22) + w3 * (xb10 * xa20 + xb11 * xa21 + xb12 * xa22) + w4 * pay * uz + w5 * uy * pbz

        b20 += w0 * xa20 + w1 * xb20 + w2 * (xa20 * xb00 + xa21 * xb10 + xa22 * xb20) + w3 * (xb20 * xa00 + xb21 * xa01 + xb22 * xa02) + w4 * paz * ux + w5 * uz * pbx
        b21 += w0 * xa21 + w1 * xb21 + w2 * (xa20 * xb01 + xa21 * xb11 + xa22 * xb21) + w3 * (xb20 * xa10 + xb21 * xa11 + xb22 * xa12) + w4 * paz * uy + w5 * uz * pby
        b22 += w0 * xa22 + w1 * xb22 + w2 * (xa20 * xb02 + xa21 * xb12 + xa22 * xb22) + w3 * (xb20 * xa20 + xb21 * xa21 + xb22 * xa22) + w4 * paz * uz + w5 * uz * pbz

        qx += w6 * (xa00 * ux + xa01 * uy + xa02 * uz) + w7 * pax
        qy += w6 * (xa10 * ux + xa11 * uy + xa12 * uz) + w7 * pay
        qz += w6 * (xa20 * ux + xa21 * uy + xa22 * uz) + w7 * paz

    bb = e * 9
    tl.store(B_ptr + bb + 0, tl.sum(b00, axis=0))
    tl.store(B_ptr + bb + 1, tl.sum(b01, axis=0))
    tl.store(B_ptr + bb + 2, tl.sum(b02, axis=0))
    tl.store(B_ptr + bb + 3, tl.sum(b10, axis=0))
    tl.store(B_ptr + bb + 4, tl.sum(b11, axis=0))
    tl.store(B_ptr + bb + 5, tl.sum(b12, axis=0))
    tl.store(B_ptr + bb + 6, tl.sum(b20, axis=0))
    tl.store(B_ptr + bb + 7, tl.sum(b21, axis=0))
    tl.store(B_ptr + bb + 8, tl.sum(b22, axis=0))

    qb = e * 3
    tl.store(Q_ptr + qb + 0, tl.sum(qx, axis=0))
    tl.store(Q_ptr + qb + 1, tl.sum(qy, axis=0))
    tl.store(Q_ptr + qb + 2, tl.sum(qz, axis=0))


@triton.jit
def _pair_contract_bwd_w_kernel(
    DB_ptr,
    DQ_ptr,
    H_ptr,
    SRC_ptr,
    DST_ptr,
    EU_ptr,
    DW_ptr,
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

    a = tl.load(SRC_ptr + e).to(tl.int64)
    b = tl.load(DST_ptr + e).to(tl.int64)
    ux = tl.load(EU_ptr + e * 3 + 0).to(tl.float32)
    uy = tl.load(EU_ptr + e * 3 + 1).to(tl.float32)
    uz = tl.load(EU_ptr + e * 3 + 2).to(tl.float32)

    bb = e * 9
    db00 = tl.load(DB_ptr + bb + 0).to(tl.float32)
    db01 = tl.load(DB_ptr + bb + 1).to(tl.float32)
    db02 = tl.load(DB_ptr + bb + 2).to(tl.float32)
    db10 = tl.load(DB_ptr + bb + 3).to(tl.float32)
    db11 = tl.load(DB_ptr + bb + 4).to(tl.float32)
    db12 = tl.load(DB_ptr + bb + 5).to(tl.float32)
    db20 = tl.load(DB_ptr + bb + 6).to(tl.float32)
    db21 = tl.load(DB_ptr + bb + 7).to(tl.float32)
    db22 = tl.load(DB_ptr + bb + 8).to(tl.float32)

    qb = e * 3
    dqx = tl.load(DQ_ptr + qb + 0).to(tl.float32)
    dqy = tl.load(DQ_ptr + qb + 1).to(tl.float32)
    dqz = tl.load(DQ_ptr + qb + 2).to(tl.float32)

    ha = a * 12 * C + cs
    xa00 = tl.load(H_ptr + ha + 0 * C, mask=mask, other=0.0).to(tl.float32)
    xa01 = tl.load(H_ptr + ha + 1 * C, mask=mask, other=0.0).to(tl.float32)
    xa02 = tl.load(H_ptr + ha + 2 * C, mask=mask, other=0.0).to(tl.float32)
    xa10 = tl.load(H_ptr + ha + 3 * C, mask=mask, other=0.0).to(tl.float32)
    xa11 = tl.load(H_ptr + ha + 4 * C, mask=mask, other=0.0).to(tl.float32)
    xa12 = tl.load(H_ptr + ha + 5 * C, mask=mask, other=0.0).to(tl.float32)
    xa20 = tl.load(H_ptr + ha + 6 * C, mask=mask, other=0.0).to(tl.float32)
    xa21 = tl.load(H_ptr + ha + 7 * C, mask=mask, other=0.0).to(tl.float32)
    xa22 = tl.load(H_ptr + ha + 8 * C, mask=mask, other=0.0).to(tl.float32)
    pax = tl.load(H_ptr + ha + 9 * C, mask=mask, other=0.0).to(tl.float32)
    pay = tl.load(H_ptr + ha + 10 * C, mask=mask, other=0.0).to(tl.float32)
    paz = tl.load(H_ptr + ha + 11 * C, mask=mask, other=0.0).to(tl.float32)

    hb = b * 12 * C + cs
    xb00 = tl.load(H_ptr + hb + 0 * C, mask=mask, other=0.0).to(tl.float32)
    xb01 = tl.load(H_ptr + hb + 1 * C, mask=mask, other=0.0).to(tl.float32)
    xb02 = tl.load(H_ptr + hb + 2 * C, mask=mask, other=0.0).to(tl.float32)
    xb10 = tl.load(H_ptr + hb + 3 * C, mask=mask, other=0.0).to(tl.float32)
    xb11 = tl.load(H_ptr + hb + 4 * C, mask=mask, other=0.0).to(tl.float32)
    xb12 = tl.load(H_ptr + hb + 5 * C, mask=mask, other=0.0).to(tl.float32)
    xb20 = tl.load(H_ptr + hb + 6 * C, mask=mask, other=0.0).to(tl.float32)
    xb21 = tl.load(H_ptr + hb + 7 * C, mask=mask, other=0.0).to(tl.float32)
    xb22 = tl.load(H_ptr + hb + 8 * C, mask=mask, other=0.0).to(tl.float32)
    pbx = tl.load(H_ptr + hb + 9 * C, mask=mask, other=0.0).to(tl.float32)
    pby = tl.load(H_ptr + hb + 10 * C, mask=mask, other=0.0).to(tl.float32)
    pbz = tl.load(H_ptr + hb + 11 * C, mask=mask, other=0.0).to(tl.float32)

    dw0 = (
        db00 * xa00 + db01 * xa01 + db02 * xa02
        + db10 * xa10 + db11 * xa11 + db12 * xa12
        + db20 * xa20 + db21 * xa21 + db22 * xa22
    )
    dw1 = (
        db00 * xb00 + db01 * xb01 + db02 * xb02
        + db10 * xb10 + db11 * xb11 + db12 * xb12
        + db20 * xb20 + db21 * xb21 + db22 * xb22
    )
    dw2 = (
        db00 * (xa00 * xb00 + xa01 * xb10 + xa02 * xb20)
        + db01 * (xa00 * xb01 + xa01 * xb11 + xa02 * xb21)
        + db02 * (xa00 * xb02 + xa01 * xb12 + xa02 * xb22)
        + db10 * (xa10 * xb00 + xa11 * xb10 + xa12 * xb20)
        + db11 * (xa10 * xb01 + xa11 * xb11 + xa12 * xb21)
        + db12 * (xa10 * xb02 + xa11 * xb12 + xa12 * xb22)
        + db20 * (xa20 * xb00 + xa21 * xb10 + xa22 * xb20)
        + db21 * (xa20 * xb01 + xa21 * xb11 + xa22 * xb21)
        + db22 * (xa20 * xb02 + xa21 * xb12 + xa22 * xb22)
    )
    dw3 = (
        db00 * (xb00 * xa00 + xb01 * xa01 + xb02 * xa02)
        + db01 * (xb00 * xa10 + xb01 * xa11 + xb02 * xa12)
        + db02 * (xb00 * xa20 + xb01 * xa21 + xb02 * xa22)
        + db10 * (xb10 * xa00 + xb11 * xa01 + xb12 * xa02)
        + db11 * (xb10 * xa10 + xb11 * xa11 + xb12 * xa12)
        + db12 * (xb10 * xa20 + xb11 * xa21 + xb12 * xa22)
        + db20 * (xb20 * xa00 + xb21 * xa01 + xb22 * xa02)
        + db21 * (xb20 * xa10 + xb21 * xa11 + xb22 * xa12)
        + db22 * (xb20 * xa20 + xb21 * xa21 + xb22 * xa22)
    )
    dbu_x = db00 * ux + db01 * uy + db02 * uz
    dbu_y = db10 * ux + db11 * uy + db12 * uz
    dbu_z = db20 * ux + db21 * uy + db22 * uz
    dw4 = pax * dbu_x + pay * dbu_y + paz * dbu_z

    dbtu_x = db00 * ux + db10 * uy + db20 * uz
    dbtu_y = db01 * ux + db11 * uy + db21 * uz
    dbtu_z = db02 * ux + db12 * uy + db22 * uz
    dw5 = pbx * dbtu_x + pby * dbtu_y + pbz * dbtu_z

    dw6 = dqx * (xa00 * ux + xa01 * uy + xa02 * uz) + dqy * (xa10 * ux + xa11 * uy + xa12 * uz) + dqz * (xa20 * ux + xa21 * uy + xa22 * uz)
    dw7 = dqx * pax + dqy * pay + dqz * paz

    wb = e * 8 * C + cs
    tl.store(DW_ptr + wb + 0 * C, dw0, mask=mask)
    tl.store(DW_ptr + wb + 1 * C, dw1, mask=mask)
    tl.store(DW_ptr + wb + 2 * C, dw2, mask=mask)
    tl.store(DW_ptr + wb + 3 * C, dw3, mask=mask)
    tl.store(DW_ptr + wb + 4 * C, dw4, mask=mask)
    tl.store(DW_ptr + wb + 5 * C, dw5, mask=mask)
    tl.store(DW_ptr + wb + 6 * C, dw6, mask=mask)
    tl.store(DW_ptr + wb + 7 * C, dw7, mask=mask)


@triton.jit
def _pair_contract_bwd_h_kernel(
    DB_ptr,
    DQ_ptr,
    H_ptr,
    W_ptr,
    EU_ptr,
    SRC_PTR,
    SRC_EID,
    SRC_DST,
    DST_PTR,
    DST_EID,
    DST_SRC,
    DH_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    C_FAST: tl.constexpr = False,
    NC_BLOCKS: tl.constexpr = 1,
):
    if C_FAST:
        pid = tl.program_id(0).to(tl.int64)
        node = pid // NC_BLOCKS
        c_blk = pid % NC_BLOCKS
    else:
        node = tl.program_id(0).to(tl.int64)
        c_blk = tl.program_id(1).to(tl.int64)
    cs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = cs < C

    dx00 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx01 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx02 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx10 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx11 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx12 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx20 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx21 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx22 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpx = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpy = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpz = tl.zeros([BLOCK_C], dtype=tl.float32)

    # 1. Outgoing pairs e: node (a) -> b
    s_start = tl.load(SRC_PTR + node)
    s_stop = tl.load(SRC_PTR + node + 1)
    for k in range(s_start, s_stop):
        e = tl.load(SRC_EID + k).to(tl.int64)
        b = tl.load(SRC_DST + k).to(tl.int64)
        ux = tl.load(EU_ptr + e * 3 + 0).to(tl.float32)
        uy = tl.load(EU_ptr + e * 3 + 1).to(tl.float32)
        uz = tl.load(EU_ptr + e * 3 + 2).to(tl.float32)

        bb = e * 9
        db00 = tl.load(DB_ptr + bb + 0).to(tl.float32)
        db01 = tl.load(DB_ptr + bb + 1).to(tl.float32)
        db02 = tl.load(DB_ptr + bb + 2).to(tl.float32)
        db10 = tl.load(DB_ptr + bb + 3).to(tl.float32)
        db11 = tl.load(DB_ptr + bb + 4).to(tl.float32)
        db12 = tl.load(DB_ptr + bb + 5).to(tl.float32)
        db20 = tl.load(DB_ptr + bb + 6).to(tl.float32)
        db21 = tl.load(DB_ptr + bb + 7).to(tl.float32)
        db22 = tl.load(DB_ptr + bb + 8).to(tl.float32)

        qb = e * 3
        dqx = tl.load(DQ_ptr + qb + 0).to(tl.float32)
        dqy = tl.load(DQ_ptr + qb + 1).to(tl.float32)
        dqz = tl.load(DQ_ptr + qb + 2).to(tl.float32)

        hb = b * 12 * C + cs
        xb00 = tl.load(H_ptr + hb + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xb01 = tl.load(H_ptr + hb + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xb02 = tl.load(H_ptr + hb + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xb10 = tl.load(H_ptr + hb + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xb11 = tl.load(H_ptr + hb + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xb12 = tl.load(H_ptr + hb + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xb20 = tl.load(H_ptr + hb + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xb21 = tl.load(H_ptr + hb + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xb22 = tl.load(H_ptr + hb + 8 * C, mask=mask, other=0.0).to(tl.float32)

        wb = e * 8 * C + cs
        w0 = tl.load(W_ptr + wb + 0 * C, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + wb + 2 * C, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + wb + 3 * C, mask=mask, other=0.0).to(tl.float32)
        w4 = tl.load(W_ptr + wb + 4 * C, mask=mask, other=0.0).to(tl.float32)
        w6 = tl.load(W_ptr + wb + 6 * C, mask=mask, other=0.0).to(tl.float32)
        w7 = tl.load(W_ptr + wb + 7 * C, mask=mask, other=0.0).to(tl.float32)

        # w0*DB + w2*(DB @ Xb^T) + w3*(DB^T @ Xb) + w6*(DQ (x) u)
        dx00 += w0 * db00 + w2 * (db00 * xb00 + db01 * xb01 + db02 * xb02) + w3 * (db00 * xb00 + db10 * xb10 + db20 * xb20) + w6 * dqx * ux
        dx01 += w0 * db01 + w2 * (db00 * xb10 + db01 * xb11 + db02 * xb12) + w3 * (db00 * xb01 + db10 * xb11 + db20 * xb21) + w6 * dqx * uy
        dx02 += w0 * db02 + w2 * (db00 * xb20 + db01 * xb21 + db02 * xb22) + w3 * (db00 * xb02 + db10 * xb12 + db20 * xb22) + w6 * dqx * uz

        dx10 += w0 * db10 + w2 * (db10 * xb00 + db11 * xb01 + db12 * xb02) + w3 * (db01 * xb00 + db11 * xb10 + db21 * xb20) + w6 * dqy * ux
        dx11 += w0 * db11 + w2 * (db10 * xb10 + db11 * xb11 + db12 * xb12) + w3 * (db01 * xb01 + db11 * xb11 + db21 * xb21) + w6 * dqy * uy
        dx12 += w0 * db12 + w2 * (db10 * xb20 + db11 * xb21 + db12 * xb22) + w3 * (db01 * xb02 + db11 * xb12 + db21 * xb22) + w6 * dqy * uz

        dx20 += w0 * db20 + w2 * (db20 * xb00 + db21 * xb01 + db22 * xb02) + w3 * (db02 * xb00 + db12 * xb10 + db22 * xb20) + w6 * dqz * ux
        dx21 += w0 * db21 + w2 * (db20 * xb10 + db21 * xb11 + db22 * xb12) + w3 * (db02 * xb01 + db12 * xb11 + db22 * xb21) + w6 * dqz * uy
        dx22 += w0 * db22 + w2 * (db20 * xb20 + db21 * xb21 + db22 * xb22) + w3 * (db02 * xb02 + db12 * xb12 + db22 * xb22) + w6 * dqz * uz

        dpx += w4 * (db00 * ux + db01 * uy + db02 * uz) + w7 * dqx
        dpy += w4 * (db10 * ux + db11 * uy + db12 * uz) + w7 * dqy
        dpz += w4 * (db20 * ux + db21 * uy + db22 * uz) + w7 * dqz

    # 2. Incoming pairs e: a -> node (b)
    d_start = tl.load(DST_PTR + node)
    d_stop = tl.load(DST_PTR + node + 1)
    for k in range(d_start, d_stop):
        e = tl.load(DST_EID + k).to(tl.int64)
        a = tl.load(DST_SRC + k).to(tl.int64)
        ux = tl.load(EU_ptr + e * 3 + 0).to(tl.float32)
        uy = tl.load(EU_ptr + e * 3 + 1).to(tl.float32)
        uz = tl.load(EU_ptr + e * 3 + 2).to(tl.float32)

        bb = e * 9
        db00 = tl.load(DB_ptr + bb + 0).to(tl.float32)
        db01 = tl.load(DB_ptr + bb + 1).to(tl.float32)
        db02 = tl.load(DB_ptr + bb + 2).to(tl.float32)
        db10 = tl.load(DB_ptr + bb + 3).to(tl.float32)
        db11 = tl.load(DB_ptr + bb + 4).to(tl.float32)
        db12 = tl.load(DB_ptr + bb + 5).to(tl.float32)
        db20 = tl.load(DB_ptr + bb + 6).to(tl.float32)
        db21 = tl.load(DB_ptr + bb + 7).to(tl.float32)
        db22 = tl.load(DB_ptr + bb + 8).to(tl.float32)

        ha = a * 12 * C + cs
        xa00 = tl.load(H_ptr + ha + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xa01 = tl.load(H_ptr + ha + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xa02 = tl.load(H_ptr + ha + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xa10 = tl.load(H_ptr + ha + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xa11 = tl.load(H_ptr + ha + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xa12 = tl.load(H_ptr + ha + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xa20 = tl.load(H_ptr + ha + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xa21 = tl.load(H_ptr + ha + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xa22 = tl.load(H_ptr + ha + 8 * C, mask=mask, other=0.0).to(tl.float32)

        wb = e * 8 * C + cs
        w1 = tl.load(W_ptr + wb + 1 * C, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + wb + 2 * C, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + wb + 3 * C, mask=mask, other=0.0).to(tl.float32)
        w5 = tl.load(W_ptr + wb + 5 * C, mask=mask, other=0.0).to(tl.float32)

        # w1*DB + w2*(Xa^T @ DB) + w3*(DB @ Xa)
        dx00 += w1 * db00 + w2 * (xa00 * db00 + xa10 * db10 + xa20 * db20) + w3 * (db00 * xa00 + db01 * xa10 + db02 * xa20)
        dx01 += w1 * db01 + w2 * (xa00 * db01 + xa10 * db11 + xa20 * db21) + w3 * (db00 * xa01 + db01 * xa11 + db02 * xa21)
        dx02 += w1 * db02 + w2 * (xa00 * db02 + xa10 * db12 + xa20 * db22) + w3 * (db00 * xa02 + db01 * xa12 + db02 * xa22)

        dx10 += w1 * db10 + w2 * (xa01 * db00 + xa11 * db10 + xa21 * db20) + w3 * (db10 * xa00 + db11 * xa10 + db12 * xa20)
        dx11 += w1 * db11 + w2 * (xa01 * db01 + xa11 * db11 + xa21 * db21) + w3 * (db10 * xa01 + db11 * xa11 + db12 * xa21)
        dx12 += w1 * db12 + w2 * (xa01 * db02 + xa11 * db12 + xa21 * db22) + w3 * (db10 * xa02 + db11 * xa12 + db12 * xa22)

        dx20 += w1 * db20 + w2 * (xa02 * db00 + xa12 * db10 + xa22 * db20) + w3 * (db20 * xa00 + db21 * xa10 + db22 * xa20)
        dx21 += w1 * db21 + w2 * (xa02 * db01 + xa12 * db11 + xa22 * db21) + w3 * (db20 * xa01 + db21 * xa11 + db22 * xa21)
        dx22 += w1 * db22 + w2 * (xa02 * db02 + xa12 * db12 + xa22 * db22) + w3 * (db20 * xa02 + db21 * xa12 + db22 * xa22)

        dpx += w5 * (ux * db00 + uy * db10 + uz * db20)
        dpy += w5 * (ux * db01 + uy * db11 + uz * db21)
        dpz += w5 * (ux * db02 + uy * db12 + uz * db22)

    hb_out = node * 12 * C + cs
    tl.store(DH_ptr + hb_out + 0 * C, dx00, mask=mask)
    tl.store(DH_ptr + hb_out + 1 * C, dx01, mask=mask)
    tl.store(DH_ptr + hb_out + 2 * C, dx02, mask=mask)
    tl.store(DH_ptr + hb_out + 3 * C, dx10, mask=mask)
    tl.store(DH_ptr + hb_out + 4 * C, dx11, mask=mask)
    tl.store(DH_ptr + hb_out + 5 * C, dx12, mask=mask)
    tl.store(DH_ptr + hb_out + 6 * C, dx20, mask=mask)
    tl.store(DH_ptr + hb_out + 7 * C, dx21, mask=mask)
    tl.store(DH_ptr + hb_out + 8 * C, dx22, mask=mask)
    tl.store(DH_ptr + hb_out + 9 * C, dpx, mask=mask)
    tl.store(DH_ptr + hb_out + 10 * C, dpy, mask=mask)
    tl.store(DH_ptr + hb_out + 11 * C, dpz, mask=mask)


class _CartesianPairContractFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        H: torch.Tensor,
        W: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_u: torch.Tensor,
        csr: BidirectionalCSR,
    ):
        H_c = H.contiguous()
        c = H_c.shape[2]
        e = int(src.numel())
        W_c = W.reshape(e, 8, c).contiguous()
        src32 = src.to(torch.int32).contiguous()
        dst32 = dst.to(torch.int32).contiguous()
        eu_c = edge_u.contiguous()

        B_out = torch.empty((e, 9), device=H_c.device, dtype=torch.float32)
        Q_out = torch.empty((e, 3), device=H_c.device, dtype=torch.float32)
        if e > 0:
            strict_fp32 = H_c.dtype == torch.float32 and not torch.backends.cuda.matmul.allow_tf32
            if is_sm89(H_c.device) and not strict_fp32:
                block_c = 256 if c >= 256 else (128 if c >= 128 else 64)
                warps = 8 if block_c == 256 else (4 if block_c == 128 else 2)
                _pair_contract_fwd_kernel[(e,)](
                    H_c, W_c, src32, dst32, eu_c, B_out, Q_out, C=c, BLOCK_C=block_c, num_warps=warps, num_stages=2
                )
            else:
                block_c = 64
                _pair_contract_fwd_kernel[(e,)](
                    H_c, W_c, src32, dst32, eu_c, B_out, Q_out, C=c, BLOCK_C=block_c, num_warps=2
                )
        ctx.save_for_backward(H_c, W_c, src32, dst32, eu_c)
        ctx.csr = csr
        return B_out.reshape(e, 3, 3), Q_out

    @staticmethod
    def backward(ctx, dB: torch.Tensor, dQ: torch.Tensor):
        H_c, W_c, src32, dst32, eu_c = ctx.saved_tensors
        csr: BidirectionalCSR = ctx.csr
        n, _, c = H_c.shape
        e = csr.num_edges
        dB_c = dB.to(torch.float32).reshape(e, 9).contiguous()
        dQ_c = dQ.to(torch.float32).reshape(e, 3).contiguous()

        dH = torch.zeros_like(H_c)
        dW = torch.zeros_like(W_c)
        if e > 0:
            if is_sm89(H_c.device):
                bw_c = 256 if c >= 256 else (128 if c >= 128 else 64)
                bw_warps = 8 if bw_c == 256 else (4 if bw_c == 128 else 2)
                bw_nc = triton.cdiv(c, bw_c)
                _pair_contract_bwd_w_kernel[(e * bw_nc,)](
                    dB_c,
                    dQ_c,
                    H_c,
                    src32,
                    dst32,
                    eu_c,
                    dW,
                    C=c,
                    BLOCK_C=bw_c,
                    C_FAST=True,
                    NC_BLOCKS=bw_nc,
                    num_warps=bw_warps,
                    num_stages=2,
                )
                if n > 0:
                    bh_c = 128 if c >= 128 else 64
                    bh_warps = 4 if bh_c == 128 else 2
                    bh_nc = triton.cdiv(c, bh_c)
                    _pair_contract_bwd_h_kernel[(n * bh_nc,)](
                        dB_c,
                        dQ_c,
                        H_c,
                        W_c,
                        eu_c,
                        csr.src_ptr,
                        csr.src_edge_id,
                        csr.src_dst,
                        csr.dst_ptr,
                        csr.dst_edge_id,
                        csr.dst_src,
                        dH,
                        C=c,
                        BLOCK_C=bh_c,
                        C_FAST=True,
                        NC_BLOCKS=bh_nc,
                        num_warps=bh_warps,
                        num_stages=2,
                    )
            else:
                block_c = 64
                _pair_contract_bwd_w_kernel[(e, triton.cdiv(c, block_c))](
                    dB_c, dQ_c, H_c, src32, dst32, eu_c, dW, C=c, BLOCK_C=block_c, num_warps=2
                )
                if n > 0:
                    _pair_contract_bwd_h_kernel[(n, triton.cdiv(c, block_c))](
                        dB_c,
                        dQ_c,
                        H_c,
                        W_c,
                        eu_c,
                        csr.src_ptr,
                        csr.src_edge_id,
                        csr.src_dst,
                        csr.dst_ptr,
                        csr.dst_edge_id,
                        csr.dst_src,
                        dH,
                        C=c,
                        BLOCK_C=block_c,
                        num_warps=2,
                    )
        return dH, dW.reshape(e, 8 * c), None, None, None, None


def cartesian_pair_contract(
    H: torch.Tensor,
    W: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    edge_u: torch.Tensor,
    csr: BidirectionalCSR,
) -> tuple[torch.Tensor, torch.Tensor]:
    if H.is_cuda and H.dtype in (torch.float32, torch.bfloat16):
        return _CartesianPairContractFn.apply(H, W, src, dst, edge_u, csr)
    return _cartesian_pair_contract_eager(H, W, src, dst, edge_u)


def _cartesian_pair_contract_eager(
    H: torch.Tensor, W: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, edge_u: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    c = H.shape[2]
    e = int(src.numel())
    if e == 0:
        return H.new_empty((0, 3, 3), dtype=torch.float32), H.new_empty((0, 3), dtype=torch.float32)
    Hf = H.float()
    Wf = W.float().reshape(e, 8, c)
    u = edge_u.float()

    Xa = Hf[src, :9, :].permute(0, 2, 1).reshape(e, c, 3, 3)
    Xb = Hf[dst, :9, :].permute(0, 2, 1).reshape(e, c, 3, 3)
    pa = Hf[src, 9:12, :].permute(0, 2, 1)
    pb = Hf[dst, 9:12, :].permute(0, 2, 1)

    B = (
        (Wf[:, 0, :, None, None] * Xa).sum(dim=1)
        + (Wf[:, 1, :, None, None] * Xb).sum(dim=1)
        + (Wf[:, 2, :, None, None] * torch.matmul(Xa, Xb)).sum(dim=1)
        + (Wf[:, 3, :, None, None] * torch.matmul(Xb, Xa.transpose(-1, -2))).sum(dim=1)
        + (Wf[:, 4, :, None, None] * (pa[:, :, :, None] * u[:, None, None, :])).sum(dim=1)
        + (Wf[:, 5, :, None, None] * (u[:, None, :, None] * pb[:, :, None, :])).sum(dim=1)
    )
    xu = torch.matmul(Xa, u[:, None, :, None]).squeeze(-1)
    Q = (Wf[:, 6, :, None] * xu + Wf[:, 7, :, None] * pa).sum(dim=1)
    return B, Q


# ==============================================================================
# KERNEL 4: UNDIRECTED PARITY-SPLIT O(3) PAIR INVARIANTS V2 (9 EVEN + 5 ODD)
# Evaluates once per UNDIRECTED pair (P instead of 2P -> 2.0x fewer reads/rows!)
# ==============================================================================


@triton.jit
def _undir_pair_inv_v2_fwd_kernel(
    H_ptr,
    I_ptr,
    J_ptr,
    EU_ptr,
    EVEN_ptr,
    ODD_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    C_FAST: tl.constexpr = False,
    NC_BLOCKS: tl.constexpr = 1,
):
    if C_FAST:
        pid = tl.program_id(0).to(tl.int64)
        p = pid // NC_BLOCKS
        c_blk = pid % NC_BLOCKS
    else:
        p = tl.program_id(0).to(tl.int64)
        c_blk = tl.program_id(1).to(tl.int64)
    cs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = cs < C

    i = tl.load(I_ptr + p).to(tl.int64)
    j = tl.load(J_ptr + p).to(tl.int64)
    ux = tl.load(EU_ptr + p * 3 + 0).to(tl.float32)
    uy = tl.load(EU_ptr + p * 3 + 1).to(tl.float32)
    uz = tl.load(EU_ptr + p * 3 + 2).to(tl.float32)

    hi = i * 12 * C + cs
    xi00 = tl.load(H_ptr + hi + 0 * C, mask=mask, other=0.0).to(tl.float32)
    xi01 = tl.load(H_ptr + hi + 1 * C, mask=mask, other=0.0).to(tl.float32)
    xi02 = tl.load(H_ptr + hi + 2 * C, mask=mask, other=0.0).to(tl.float32)
    xi10 = tl.load(H_ptr + hi + 3 * C, mask=mask, other=0.0).to(tl.float32)
    xi11 = tl.load(H_ptr + hi + 4 * C, mask=mask, other=0.0).to(tl.float32)
    xi12 = tl.load(H_ptr + hi + 5 * C, mask=mask, other=0.0).to(tl.float32)
    xi20 = tl.load(H_ptr + hi + 6 * C, mask=mask, other=0.0).to(tl.float32)
    xi21 = tl.load(H_ptr + hi + 7 * C, mask=mask, other=0.0).to(tl.float32)
    xi22 = tl.load(H_ptr + hi + 8 * C, mask=mask, other=0.0).to(tl.float32)
    pix = tl.load(H_ptr + hi + 9 * C, mask=mask, other=0.0).to(tl.float32)
    piy = tl.load(H_ptr + hi + 10 * C, mask=mask, other=0.0).to(tl.float32)
    piz = tl.load(H_ptr + hi + 11 * C, mask=mask, other=0.0).to(tl.float32)

    hj = j * 12 * C + cs
    xj00 = tl.load(H_ptr + hj + 0 * C, mask=mask, other=0.0).to(tl.float32)
    xj01 = tl.load(H_ptr + hj + 1 * C, mask=mask, other=0.0).to(tl.float32)
    xj02 = tl.load(H_ptr + hj + 2 * C, mask=mask, other=0.0).to(tl.float32)
    xj10 = tl.load(H_ptr + hj + 3 * C, mask=mask, other=0.0).to(tl.float32)
    xj11 = tl.load(H_ptr + hj + 4 * C, mask=mask, other=0.0).to(tl.float32)
    xj12 = tl.load(H_ptr + hj + 5 * C, mask=mask, other=0.0).to(tl.float32)
    xj20 = tl.load(H_ptr + hj + 6 * C, mask=mask, other=0.0).to(tl.float32)
    xj21 = tl.load(H_ptr + hj + 7 * C, mask=mask, other=0.0).to(tl.float32)
    xj22 = tl.load(H_ptr + hj + 8 * C, mask=mask, other=0.0).to(tl.float32)
    pjx = tl.load(H_ptr + hj + 9 * C, mask=mask, other=0.0).to(tl.float32)
    pjy = tl.load(H_ptr + hj + 10 * C, mask=mask, other=0.0).to(tl.float32)
    pjz = tl.load(H_ptr + hj + 11 * C, mask=mask, other=0.0).to(tl.float32)

    third = 0.3333333333333333
    tr_i = (xi00 + xi11 + xi22) * third
    tr_j = (xj00 + xj11 + xj22) * third

    qix = xi00 * ux + xi01 * uy + xi02 * uz
    qiy = xi10 * ux + xi11 * uy + xi12 * uz
    qiz = xi20 * ux + xi21 * uy + xi22 * uz
    tix = xi00 * ux + xi10 * uy + xi20 * uz
    tiy = xi01 * ux + xi11 * uy + xi21 * uz
    tiz = xi02 * ux + xi12 * uy + xi22 * uz

    qjx = xj00 * ux + xj01 * uy + xj02 * uz
    qjy = xj10 * ux + xj11 * uy + xj12 * uz
    qjz = xj20 * ux + xj21 * uy + xj22 * uz
    tjx = xj00 * ux + xj10 * uy + xj20 * uz
    tjy = xj01 * ux + xj11 * uy + xj21 * uz
    tjz = xj02 * ux + xj12 * uy + xj22 * uz

    uqi = ux * qix + uy * qiy + uz * qiz
    uqj = ux * qjx + uy * qjy + uz * qjz
    upi = pix * ux + piy * uy + piz * uz
    upj = pjx * ux + pjy * uy + pjz * uz

    pi_qj = pix * qjx + piy * qjy + piz * qjz
    pj_qi = pjx * qix + pjy * qiy + pjz * qiz

    e0 = tr_i + tr_j
    e1 = uqi + uqj
    e2 = upi - upj
    e3 = (
        xi00 * xj00 + xi01 * xj01 + xi02 * xj02
        + xi10 * xj10 + xi11 * xj11 + xi12 * xj12
        + xi20 * xj20 + xi21 * xj21 + xi22 * xj22
    )
    e4 = (
        xi00 * xj00 + xi01 * xj10 + xi02 * xj20
        + xi10 * xj01 + xi11 * xj11 + xi12 * xj21
        + xi20 * xj02 + xi21 * xj12 + xi22 * xj22
    )
    e5 = qix * qjx + qiy * qjy + qiz * qjz
    e6 = tix * tjx + tiy * tjy + tiz * tjz
    e7 = pix * pjx + piy * pjy + piz * pjz
    e8 = pi_qj - pj_qi

    o0 = tr_i - tr_j
    o1 = uqi - uqj
    o2 = upi + upj
    o3 = (qix * tjx + qiy * tjy + qiz * tjz) - (qjx * tix + qjy * tiy + qjz * tiz)
    o4 = pi_qj + pj_qi

    eb = p * 9 * C + cs
    tl.store(EVEN_ptr + eb + 0 * C, e0, mask=mask)
    tl.store(EVEN_ptr + eb + 1 * C, e1, mask=mask)
    tl.store(EVEN_ptr + eb + 2 * C, e2, mask=mask)
    tl.store(EVEN_ptr + eb + 3 * C, e3, mask=mask)
    tl.store(EVEN_ptr + eb + 4 * C, e4, mask=mask)
    tl.store(EVEN_ptr + eb + 5 * C, e5, mask=mask)
    tl.store(EVEN_ptr + eb + 6 * C, e6, mask=mask)
    tl.store(EVEN_ptr + eb + 7 * C, e7, mask=mask)
    tl.store(EVEN_ptr + eb + 8 * C, e8, mask=mask)

    ob = p * 5 * C + cs
    tl.store(ODD_ptr + ob + 0 * C, o0, mask=mask)
    tl.store(ODD_ptr + ob + 1 * C, o1, mask=mask)
    tl.store(ODD_ptr + ob + 2 * C, o2, mask=mask)
    tl.store(ODD_ptr + ob + 3 * C, o3, mask=mask)
    tl.store(ODD_ptr + ob + 4 * C, o4, mask=mask)


@triton.jit
def _undir_pair_inv_v2_bwd_kernel(
    GE_ptr,
    GO_ptr,
    H_ptr,
    EU_ptr,
    SRC_PTR,
    SRC_EID,
    SRC_DST,
    DST_PTR,
    DST_EID,
    DST_SRC,
    DH_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    C_FAST: tl.constexpr = False,
    NC_BLOCKS: tl.constexpr = 1,
):
    if C_FAST:
        pid = tl.program_id(0).to(tl.int64)
        node = pid // NC_BLOCKS
        c_blk = pid % NC_BLOCKS
    else:
        node = tl.program_id(0).to(tl.int64)
        c_blk = tl.program_id(1).to(tl.int64)
    cs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = cs < C
    third = 0.3333333333333333

    dx00 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx01 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx02 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx10 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx11 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx12 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx20 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx21 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx22 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpx = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpy = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpz = tl.zeros([BLOCK_C], dtype=tl.float32)

    # 1. Pairs p where i == node (outgoing in undirected pair list)
    s_start = tl.load(SRC_PTR + node)
    s_stop = tl.load(SRC_PTR + node + 1)
    for k in range(s_start, s_stop):
        p = tl.load(SRC_EID + k).to(tl.int64)
        j = tl.load(SRC_DST + k).to(tl.int64)
        ux = tl.load(EU_ptr + p * 3 + 0).to(tl.float32)
        uy = tl.load(EU_ptr + p * 3 + 1).to(tl.float32)
        uz = tl.load(EU_ptr + p * 3 + 2).to(tl.float32)

        hj = j * 12 * C + cs
        xj00 = tl.load(H_ptr + hj + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xj01 = tl.load(H_ptr + hj + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xj02 = tl.load(H_ptr + hj + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xj10 = tl.load(H_ptr + hj + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xj11 = tl.load(H_ptr + hj + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xj12 = tl.load(H_ptr + hj + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xj20 = tl.load(H_ptr + hj + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xj21 = tl.load(H_ptr + hj + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xj22 = tl.load(H_ptr + hj + 8 * C, mask=mask, other=0.0).to(tl.float32)
        pjx = tl.load(H_ptr + hj + 9 * C, mask=mask, other=0.0).to(tl.float32)
        pjy = tl.load(H_ptr + hj + 10 * C, mask=mask, other=0.0).to(tl.float32)
        pjz = tl.load(H_ptr + hj + 11 * C, mask=mask, other=0.0).to(tl.float32)

        eb = p * 9 * C + cs
        ge0 = tl.load(GE_ptr + eb + 0 * C, mask=mask, other=0.0).to(tl.float32)
        ge1 = tl.load(GE_ptr + eb + 1 * C, mask=mask, other=0.0).to(tl.float32)
        ge2 = tl.load(GE_ptr + eb + 2 * C, mask=mask, other=0.0).to(tl.float32)
        ge3 = tl.load(GE_ptr + eb + 3 * C, mask=mask, other=0.0).to(tl.float32)
        ge4 = tl.load(GE_ptr + eb + 4 * C, mask=mask, other=0.0).to(tl.float32)
        ge5 = tl.load(GE_ptr + eb + 5 * C, mask=mask, other=0.0).to(tl.float32)
        ge6 = tl.load(GE_ptr + eb + 6 * C, mask=mask, other=0.0).to(tl.float32)
        ge7 = tl.load(GE_ptr + eb + 7 * C, mask=mask, other=0.0).to(tl.float32)
        ge8 = tl.load(GE_ptr + eb + 8 * C, mask=mask, other=0.0).to(tl.float32)

        ob = p * 5 * C + cs
        go0 = tl.load(GO_ptr + ob + 0 * C, mask=mask, other=0.0).to(tl.float32)
        go1 = tl.load(GO_ptr + ob + 1 * C, mask=mask, other=0.0).to(tl.float32)
        go2 = tl.load(GO_ptr + ob + 2 * C, mask=mask, other=0.0).to(tl.float32)
        go3 = tl.load(GO_ptr + ob + 3 * C, mask=mask, other=0.0).to(tl.float32)
        go4 = tl.load(GO_ptr + ob + 4 * C, mask=mask, other=0.0).to(tl.float32)

        qjx = xj00 * ux + xj01 * uy + xj02 * uz
        qjy = xj10 * ux + xj11 * uy + xj12 * uz
        qjz = xj20 * ux + xj21 * uy + xj22 * uz
        tjx = xj00 * ux + xj10 * uy + xj20 * uz
        tjy = xj01 * ux + xj11 * uy + xj21 * uz
        tjz = xj02 * ux + xj12 * uy + xj22 * uz

        tr_g = (ge0 + go0) * third
        uq_g = ge1 + go1
        c_pjq = go4 - ge8
        vx = uq_g * ux + ge5 * qjx + go3 * tjx + c_pjq * pjx
        vy = uq_g * uy + ge5 * qjy + go3 * tjy + c_pjq * pjy
        vz = uq_g * uz + ge5 * qjz + go3 * tjz + c_pjq * pjz

        rx = ge6 * tjx - go3 * qjx
        ry = ge6 * tjy - go3 * qjy
        rz = ge6 * tjz - go3 * qjz

        dx00 += tr_g + ge3 * xj00 + ge4 * xj00 + vx * ux + ux * rx
        dx01 += ge3 * xj01 + ge4 * xj10 + vx * uy + ux * ry
        dx02 += ge3 * xj02 + ge4 * xj20 + vx * uz + ux * rz
        dx10 += ge3 * xj10 + ge4 * xj01 + vy * ux + uy * rx
        dx11 += tr_g + ge3 * xj11 + ge4 * xj11 + vy * uy + uy * ry
        dx12 += ge3 * xj12 + ge4 * xj21 + vy * uz + uy * rz
        dx20 += ge3 * xj20 + ge4 * xj02 + vz * ux + uz * rx
        dx21 += ge3 * xj21 + ge4 * xj12 + vz * uy + uz * ry
        dx22 += tr_g + ge3 * xj22 + ge4 * xj22 + vz * uz + uz * rz

        up_g = ge2 + go2
        c_piq = ge8 + go4
        dpx += up_g * ux + ge7 * pjx + c_piq * qjx
        dpy += up_g * uy + ge7 * pjy + c_piq * qjy
        dpz += up_g * uz + ge7 * pjz + c_piq * qjz

    # 2. Pairs p where j == node (incoming in undirected pair list)
    d_start = tl.load(DST_PTR + node)
    d_stop = tl.load(DST_PTR + node + 1)
    for k in range(d_start, d_stop):
        p = tl.load(DST_EID + k).to(tl.int64)
        i = tl.load(DST_SRC + k).to(tl.int64)
        ux = tl.load(EU_ptr + p * 3 + 0).to(tl.float32)
        uy = tl.load(EU_ptr + p * 3 + 1).to(tl.float32)
        uz = tl.load(EU_ptr + p * 3 + 2).to(tl.float32)

        hi = i * 12 * C + cs
        xi00 = tl.load(H_ptr + hi + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xi01 = tl.load(H_ptr + hi + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xi02 = tl.load(H_ptr + hi + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xi10 = tl.load(H_ptr + hi + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xi11 = tl.load(H_ptr + hi + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xi12 = tl.load(H_ptr + hi + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xi20 = tl.load(H_ptr + hi + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xi21 = tl.load(H_ptr + hi + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xi22 = tl.load(H_ptr + hi + 8 * C, mask=mask, other=0.0).to(tl.float32)
        pix = tl.load(H_ptr + hi + 9 * C, mask=mask, other=0.0).to(tl.float32)
        piy = tl.load(H_ptr + hi + 10 * C, mask=mask, other=0.0).to(tl.float32)
        piz = tl.load(H_ptr + hi + 11 * C, mask=mask, other=0.0).to(tl.float32)

        eb = p * 9 * C + cs
        ge0 = tl.load(GE_ptr + eb + 0 * C, mask=mask, other=0.0).to(tl.float32)
        ge1 = tl.load(GE_ptr + eb + 1 * C, mask=mask, other=0.0).to(tl.float32)
        ge2 = tl.load(GE_ptr + eb + 2 * C, mask=mask, other=0.0).to(tl.float32)
        ge3 = tl.load(GE_ptr + eb + 3 * C, mask=mask, other=0.0).to(tl.float32)
        ge4 = tl.load(GE_ptr + eb + 4 * C, mask=mask, other=0.0).to(tl.float32)
        ge5 = tl.load(GE_ptr + eb + 5 * C, mask=mask, other=0.0).to(tl.float32)
        ge6 = tl.load(GE_ptr + eb + 6 * C, mask=mask, other=0.0).to(tl.float32)
        ge7 = tl.load(GE_ptr + eb + 7 * C, mask=mask, other=0.0).to(tl.float32)
        ge8 = tl.load(GE_ptr + eb + 8 * C, mask=mask, other=0.0).to(tl.float32)

        ob = p * 5 * C + cs
        go0 = tl.load(GO_ptr + ob + 0 * C, mask=mask, other=0.0).to(tl.float32)
        go1 = tl.load(GO_ptr + ob + 1 * C, mask=mask, other=0.0).to(tl.float32)
        go2 = tl.load(GO_ptr + ob + 2 * C, mask=mask, other=0.0).to(tl.float32)
        go3 = tl.load(GO_ptr + ob + 3 * C, mask=mask, other=0.0).to(tl.float32)
        go4 = tl.load(GO_ptr + ob + 4 * C, mask=mask, other=0.0).to(tl.float32)

        qix = xi00 * ux + xi01 * uy + xi02 * uz
        qiy = xi10 * ux + xi11 * uy + xi12 * uz
        qiz = xi20 * ux + xi21 * uy + xi22 * uz
        tix = xi00 * ux + xi10 * uy + xi20 * uz
        tiy = xi01 * ux + xi11 * uy + xi21 * uz
        tiz = xi02 * ux + xi12 * uy + xi22 * uz

        tr_g = (ge0 - go0) * third
        uq_g = ge1 - go1
        c_piq = ge8 + go4
        vx = uq_g * ux + ge5 * qix - go3 * tix + c_piq * pix
        vy = uq_g * uy + ge5 * qiy - go3 * tiy + c_piq * piy
        vz = uq_g * uz + ge5 * qiz - go3 * tiz + c_piq * piz

        rx = ge6 * tix + go3 * qix
        ry = ge6 * tiy + go3 * qiy
        rz = ge6 * tiz + go3 * qiz

        dx00 += tr_g + ge3 * xi00 + ge4 * xi00 + vx * ux + ux * rx
        dx01 += ge3 * xi01 + ge4 * xi10 + vx * uy + ux * ry
        dx02 += ge3 * xi02 + ge4 * xi20 + vx * uz + ux * rz
        dx10 += ge3 * xi10 + ge4 * xi01 + vy * ux + uy * rx
        dx11 += tr_g + ge3 * xi11 + ge4 * xi11 + vy * uy + uy * ry
        dx12 += ge3 * xi12 + ge4 * xi21 + vy * uz + uy * rz
        dx20 += ge3 * xi20 + ge4 * xi02 + vz * ux + uz * rx
        dx21 += ge3 * xi21 + ge4 * xi12 + vz * uy + uz * ry
        dx22 += tr_g + ge3 * xi22 + ge4 * xi22 + vz * uz + uz * rz

        up_g = go2 - ge2
        c_pjq = go4 - ge8
        dpx += up_g * ux + ge7 * pix + c_pjq * qix
        dpy += up_g * uy + ge7 * piy + c_pjq * qiy
        dpz += up_g * uz + ge7 * piz + c_pjq * qiz

    hb_out = node * 12 * C + cs
    tl.store(DH_ptr + hb_out + 0 * C, dx00, mask=mask)
    tl.store(DH_ptr + hb_out + 1 * C, dx01, mask=mask)
    tl.store(DH_ptr + hb_out + 2 * C, dx02, mask=mask)
    tl.store(DH_ptr + hb_out + 3 * C, dx10, mask=mask)
    tl.store(DH_ptr + hb_out + 4 * C, dx11, mask=mask)
    tl.store(DH_ptr + hb_out + 5 * C, dx12, mask=mask)
    tl.store(DH_ptr + hb_out + 6 * C, dx20, mask=mask)
    tl.store(DH_ptr + hb_out + 7 * C, dx21, mask=mask)
    tl.store(DH_ptr + hb_out + 8 * C, dx22, mask=mask)
    tl.store(DH_ptr + hb_out + 9 * C, dpx, mask=mask)
    tl.store(DH_ptr + hb_out + 10 * C, dpy, mask=mask)
    tl.store(DH_ptr + hb_out + 11 * C, dpz, mask=mask)


class _CartesianUndirPairInvariantsV2Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, H: torch.Tensor, pair_i: torch.Tensor, pair_j: torch.Tensor, pair_u: torch.Tensor, csr: BidirectionalCSR
    ):
        H_c = H.contiguous()
        i32 = pair_i.to(torch.int32).contiguous()
        j32 = pair_j.to(torch.int32).contiguous()
        eu_c = pair_u.contiguous()
        c = H_c.shape[2]
        p = int(i32.numel())
        inv_even = H_c.new_empty((p, 9, c))
        inv_odd = H_c.new_empty((p, 5, c))
        if p > 0:
            if is_sm89(H_c.device):
                block_c = 256 if c >= 256 else (128 if c >= 128 else 64)
                warps = 8 if block_c == 256 else (4 if block_c == 128 else 2)
                nc_blocks = triton.cdiv(c, block_c)
                _undir_pair_inv_v2_fwd_kernel[(p * nc_blocks,)](
                    H_c,
                    i32,
                    j32,
                    eu_c,
                    inv_even,
                    inv_odd,
                    C=c,
                    BLOCK_C=block_c,
                    C_FAST=True,
                    NC_BLOCKS=nc_blocks,
                    num_warps=warps,
                    num_stages=2,
                )
            else:
                block_c = 64
                _undir_pair_inv_v2_fwd_kernel[(p, triton.cdiv(c, block_c))](
                    H_c, i32, j32, eu_c, inv_even, inv_odd, C=c, BLOCK_C=block_c, num_warps=2
                )
        ctx.save_for_backward(H_c, eu_c)
        ctx.csr = csr
        return inv_even.reshape(p, 9 * c), inv_odd.reshape(p, 5 * c)

    @staticmethod
    def backward(ctx, grad_even_flat: torch.Tensor, grad_odd_flat: torch.Tensor):
        H_c, eu_c = ctx.saved_tensors
        csr: BidirectionalCSR = ctx.csr
        n, _, c = H_c.shape
        p = csr.num_edges
        ge = grad_even_flat.reshape(p, 9, c).contiguous()
        go = grad_odd_flat.reshape(p, 5, c).contiguous()
        dH = torch.zeros_like(H_c)
        if p > 0 and n > 0:
            if is_sm89(H_c.device):
                block_c = 128 if c >= 128 else 64
                warps = 4 if block_c == 128 else 2
                nc_blocks = triton.cdiv(c, block_c)
                _undir_pair_inv_v2_bwd_kernel[(n * nc_blocks,)](
                    ge,
                    go,
                    H_c,
                    eu_c,
                    csr.src_ptr,
                    csr.src_edge_id,
                    csr.src_dst,
                    csr.dst_ptr,
                    csr.dst_edge_id,
                    csr.dst_src,
                    dH,
                    C=c,
                    BLOCK_C=block_c,
                    C_FAST=True,
                    NC_BLOCKS=nc_blocks,
                    num_warps=warps,
                    num_stages=2,
                )
            else:
                block_c = 64
                _undir_pair_inv_v2_bwd_kernel[(n, triton.cdiv(c, block_c))](
                    ge,
                    go,
                    H_c,
                    eu_c,
                    csr.src_ptr,
                    csr.src_edge_id,
                    csr.src_dst,
                    csr.dst_ptr,
                    csr.dst_edge_id,
                    csr.dst_src,
                    dH,
                    C=c,
                    BLOCK_C=block_c,
                    num_warps=2,
                )
        return dH, None, None, None, None


def cartesian_undir_pair_invariants_v2(
    H: torch.Tensor, pair_i: torch.Tensor, pair_j: torch.Tensor, pair_u: torch.Tensor, csr: BidirectionalCSR
) -> tuple[torch.Tensor, torch.Tensor]:
    if H.is_cuda and H.dtype in (torch.float32, torch.bfloat16, torch.float16):
        return _CartesianUndirPairInvariantsV2Fn.apply(H, pair_i, pair_j, pair_u, csr)
    return _cartesian_undir_pair_invariants_v2_eager(H, pair_i, pair_j, pair_u)


def _cartesian_undir_pair_invariants_v2_eager(
    H: torch.Tensor, pair_i: torch.Tensor, pair_j: torch.Tensor, pair_u: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    c = H.shape[2]
    p = int(pair_i.numel())
    if p == 0:
        return H.new_empty((0, 9 * c)), H.new_empty((0, 5 * c))
    Xi = H[pair_i, :9, :].permute(0, 2, 1).reshape(p, c, 3, 3)
    Xj = H[pair_j, :9, :].permute(0, 2, 1).reshape(p, c, 3, 3)
    pi = H[pair_i, 9:12, :].permute(0, 2, 1)
    pj = H[pair_j, 9:12, :].permute(0, 2, 1)
    u = pair_u.to(H.dtype)

    tr_i = Xi.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    tr_j = Xj.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    qi = torch.matmul(Xi, u[:, None, :, None]).squeeze(-1)
    ti = torch.matmul(Xi.transpose(-1, -2), u[:, None, :, None]).squeeze(-1)
    qj = torch.matmul(Xj, u[:, None, :, None]).squeeze(-1)
    tj = torch.matmul(Xj.transpose(-1, -2), u[:, None, :, None]).squeeze(-1)

    uqi = (qi * u[:, None, :]).sum(dim=-1)
    uqj = (qj * u[:, None, :]).sum(dim=-1)
    upi = (pi * u[:, None, :]).sum(dim=-1)
    upj = (pj * u[:, None, :]).sum(dim=-1)
    pi_qj = (pi * qj).sum(dim=-1)
    pj_qi = (pj * qi).sum(dim=-1)

    e0 = tr_i + tr_j
    e1 = uqi + uqj
    e2 = upi - upj
    e3 = (Xi * Xj).sum(dim=(-2, -1))
    e4 = (Xi * Xj.transpose(-1, -2)).sum(dim=(-2, -1))
    e5 = (qi * qj).sum(dim=-1)
    e6 = (ti * tj).sum(dim=-1)
    e7 = (pi * pj).sum(dim=-1)
    e8 = pi_qj - pj_qi

    o0 = tr_i - tr_j
    o1 = uqi - uqj
    o2 = upi + upj
    o3 = (qi * tj).sum(dim=-1) - (qj * ti).sum(dim=-1)
    o4 = pi_qj + pj_qi

    inv_even = torch.stack((e0, e1, e2, e3, e4, e5, e6, e7, e8), dim=1).reshape(p, 9 * c)
    inv_odd = torch.stack((o0, o1, o2, o3, o4), dim=1).reshape(p, 5 * c)
    return inv_even, inv_odd


# ==============================================================================
# KERNEL 5: UNDIRECTED COMPLETE 12-FAMILY O(3) RANK-2 PAIR BLOCK CONTRACTION V2
# Spans all m=0 (trace, quadrupole, dihedral twist), m=+-1 (all 8 bond-shear
# projections), and m=+-2 (matrix-matrix + dihedral vector-vector outer products)
# in ONE undirected pass (P instead of 2P) with exact S-parity!
# ==============================================================================


@triton.jit
def _undir_pair_block_v2_fwd_kernel(
    H_ptr,
    W_ptr,
    I_ptr,
    J_ptr,
    EU_ptr,
    B_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    p = tl.program_id(0).to(tl.int64)
    i = tl.load(I_ptr + p).to(tl.int64)
    j = tl.load(J_ptr + p).to(tl.int64)
    ux = tl.load(EU_ptr + p * 3 + 0).to(tl.float32)
    uy = tl.load(EU_ptr + p * 3 + 1).to(tl.float32)
    uz = tl.load(EU_ptr + p * 3 + 2).to(tl.float32)

    b00 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b01 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b02 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b10 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b11 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b12 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b20 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b21 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b22 = tl.zeros([BLOCK_C], dtype=tl.float32)

    for c_start in range(0, C, BLOCK_C):
        cs = c_start + tl.arange(0, BLOCK_C).to(tl.int64)
        mask = cs < C

        hi = i * 12 * C + cs
        xi00 = tl.load(H_ptr + hi + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xi01 = tl.load(H_ptr + hi + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xi02 = tl.load(H_ptr + hi + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xi10 = tl.load(H_ptr + hi + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xi11 = tl.load(H_ptr + hi + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xi12 = tl.load(H_ptr + hi + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xi20 = tl.load(H_ptr + hi + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xi21 = tl.load(H_ptr + hi + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xi22 = tl.load(H_ptr + hi + 8 * C, mask=mask, other=0.0).to(tl.float32)
        pix = tl.load(H_ptr + hi + 9 * C, mask=mask, other=0.0).to(tl.float32)
        piy = tl.load(H_ptr + hi + 10 * C, mask=mask, other=0.0).to(tl.float32)
        piz = tl.load(H_ptr + hi + 11 * C, mask=mask, other=0.0).to(tl.float32)

        hj = j * 12 * C + cs
        xj00 = tl.load(H_ptr + hj + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xj01 = tl.load(H_ptr + hj + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xj02 = tl.load(H_ptr + hj + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xj10 = tl.load(H_ptr + hj + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xj11 = tl.load(H_ptr + hj + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xj12 = tl.load(H_ptr + hj + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xj20 = tl.load(H_ptr + hj + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xj21 = tl.load(H_ptr + hj + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xj22 = tl.load(H_ptr + hj + 8 * C, mask=mask, other=0.0).to(tl.float32)
        pjx = tl.load(H_ptr + hj + 9 * C, mask=mask, other=0.0).to(tl.float32)
        pjy = tl.load(H_ptr + hj + 10 * C, mask=mask, other=0.0).to(tl.float32)
        pjz = tl.load(H_ptr + hj + 11 * C, mask=mask, other=0.0).to(tl.float32)

        wb_base = p * 19 * C + cs
        ws0 = 0.5 * tl.load(W_ptr + wb_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        ws1 = 0.5 * tl.load(W_ptr + wb_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        ws2 = tl.load(W_ptr + wb_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        ws3 = tl.load(W_ptr + wb_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
        ws4 = tl.load(W_ptr + wb_base + 4 * C, mask=mask, other=0.0).to(tl.float32)

        wa0 = tl.load(W_ptr + wb_base + 5 * C, mask=mask, other=0.0).to(tl.float32)
        wa1 = tl.load(W_ptr + wb_base + 6 * C, mask=mask, other=0.0).to(tl.float32)
        wa2 = tl.load(W_ptr + wb_base + 7 * C, mask=mask, other=0.0).to(tl.float32)
        wa3 = tl.load(W_ptr + wb_base + 8 * C, mask=mask, other=0.0).to(tl.float32)
        wa4 = tl.load(W_ptr + wb_base + 9 * C, mask=mask, other=0.0).to(tl.float32)
        wa5 = tl.load(W_ptr + wb_base + 10 * C, mask=mask, other=0.0).to(tl.float32)
        wa6 = tl.load(W_ptr + wb_base + 11 * C, mask=mask, other=0.0).to(tl.float32)

        wb0 = tl.load(W_ptr + wb_base + 12 * C, mask=mask, other=0.0).to(tl.float32)
        wb1 = tl.load(W_ptr + wb_base + 13 * C, mask=mask, other=0.0).to(tl.float32)
        wb2 = tl.load(W_ptr + wb_base + 14 * C, mask=mask, other=0.0).to(tl.float32)
        wb3 = tl.load(W_ptr + wb_base + 15 * C, mask=mask, other=0.0).to(tl.float32)
        wb4 = tl.load(W_ptr + wb_base + 16 * C, mask=mask, other=0.0).to(tl.float32)
        wb5 = tl.load(W_ptr + wb_base + 17 * C, mask=mask, other=0.0).to(tl.float32)
        wb6 = tl.load(W_ptr + wb_base + 18 * C, mask=mask, other=0.0).to(tl.float32)

        # M_ij = X_i @ X_j and M_ji = X_j @ X_i
        mij00 = xi00 * xj00 + xi01 * xj10 + xi02 * xj20
        mij01 = xi00 * xj01 + xi01 * xj11 + xi02 * xj21
        mij02 = xi00 * xj02 + xi01 * xj12 + xi02 * xj22
        mij10 = xi10 * xj00 + xi11 * xj10 + xi12 * xj20
        mij11 = xi10 * xj01 + xi11 * xj11 + xi12 * xj21
        mij12 = xi10 * xj02 + xi11 * xj12 + xi12 * xj22
        mij20 = xi20 * xj00 + xi21 * xj10 + xi22 * xj20
        mij21 = xi20 * xj01 + xi21 * xj11 + xi22 * xj21
        mij22 = xi20 * xj02 + xi21 * xj12 + xi22 * xj22

        mji00 = xj00 * xi00 + xj01 * xi10 + xj02 * xi20
        mji01 = xj00 * xi01 + xj01 * xi11 + xj02 * xi21
        mji02 = xj00 * xi02 + xj01 * xi12 + xj02 * xi22
        mji10 = xj10 * xi00 + xj11 * xi10 + xj12 * xi20
        mji11 = xj10 * xi01 + xj11 * xi11 + xj12 * xi21
        mji12 = xj10 * xi02 + xj11 * xi12 + xj12 * xi22
        mji20 = xj20 * xi00 + xj21 * xi10 + xj22 * xi20
        mji21 = xj20 * xi01 + xj21 * xi11 + xj22 * xi21
        mji22 = xj20 * xi02 + xj21 * xi12 + xj22 * xi22

        qix = xi00 * ux + xi01 * uy + xi02 * uz
        qiy = xi10 * ux + xi11 * uy + xi12 * uz
        qiz = xi20 * ux + xi21 * uy + xi22 * uz
        qjx = xj00 * ux + xj01 * uy + xj02 * uz
        qjy = xj10 * ux + xj11 * uy + xj12 * uz
        qjz = xj20 * ux + xj21 * uy + xj22 * uz

        lux = wa2 * qix + wb3 * qjx + wa4 * pix - wb5 * pjx
        luy = wa2 * qiy + wb3 * qjy + wa4 * piy - wb5 * pjy
        luz = wa2 * qiz + wb3 * qjz + wa4 * piz - wb5 * pjz

        rux = wa3 * qix + wb2 * qjx + wa5 * pix - wb4 * pjx
        ruy = wa3 * qiy + wb2 * qjy + wa5 * piy - wb4 * pjy
        ruz = wa3 * qiz + wb2 * qjz + wa5 * piz - wb4 * pjz

        lqjx = ws2 * qix + wa6 * pix
        lqjy = ws2 * qiy + wa6 * piy
        lqjz = ws2 * qiz + wa6 * piz

        lpjx = ws3 * pix - wb6 * qix
        lpjy = ws3 * piy - wb6 * qiy
        lpjz = ws3 * piz - wb6 * qiz

        b00 += (wa0 + wa1) * xi00 + (wb0 + wb1) * xj00 + ws0 * (mij00 + mji00) + ws1 * (mji00 + mij00) + lux * ux + ux * rux + lqjx * qjx + lpjx * pjx + ws4 * pjx * pix
        b01 += wa0 * xi01 + wa1 * xi10 + wb1 * xj01 + wb0 * xj10 + ws0 * (mij01 + mji10) + ws1 * (mji01 + mij10) + lux * uy + ux * ruy + lqjx * qjy + lpjx * pjy + ws4 * pjx * piy
        b02 += wa0 * xi02 + wa1 * xi20 + wb1 * xj02 + wb0 * xj20 + ws0 * (mij02 + mji20) + ws1 * (mji02 + mij20) + lux * uz + ux * ruz + lqjx * qjz + lpjx * pjz + ws4 * pjx * piz

        b10 += wa0 * xi10 + wa1 * xi01 + wb1 * xj10 + wb0 * xj01 + ws0 * (mij10 + mji01) + ws1 * (mji10 + mij01) + luy * ux + uy * rux + lqjy * qjx + lpjy * pjx + ws4 * pjy * pix
        b11 += (wa0 + wa1) * xi11 + (wb0 + wb1) * xj11 + ws0 * (mij11 + mji11) + ws1 * (mji11 + mij11) + luy * uy + uy * ruy + lqjy * qjy + lpjy * pjy + ws4 * pjy * piy
        b12 += wa0 * xi12 + wa1 * xi21 + wb1 * xj12 + wb0 * xj21 + ws0 * (mij12 + mji21) + ws1 * (mji12 + mij21) + luy * uz + uy * ruz + lqjy * qjz + lpjy * pjz + ws4 * pjy * piz

        b20 += wa0 * xi20 + wa1 * xi02 + wb1 * xj20 + wb0 * xj02 + ws0 * (mij20 + mji02) + ws1 * (mji20 + mij02) + luz * ux + uz * rux + lqjz * qjx + lpjz * pjx + ws4 * pjz * pix
        b21 += wa0 * xi21 + wa1 * xi12 + wb1 * xj21 + wb0 * xj12 + ws0 * (mij21 + mji12) + ws1 * (mji21 + mij12) + luz * uy + uz * ruy + lqjz * qjy + lpjz * pjy + ws4 * pjz * piy
        b22 += (wa0 + wa1) * xi22 + (wb0 + wb1) * xj22 + ws0 * (mij22 + mji22) + ws1 * (mji22 + mij22) + luz * uz + uz * ruz + lqjz * qjz + lpjz * pjz + ws4 * pjz * piz

    bb = p * 9
    tl.store(B_ptr + bb + 0, tl.sum(b00, axis=0))
    tl.store(B_ptr + bb + 1, tl.sum(b01, axis=0))
    tl.store(B_ptr + bb + 2, tl.sum(b02, axis=0))
    tl.store(B_ptr + bb + 3, tl.sum(b10, axis=0))
    tl.store(B_ptr + bb + 4, tl.sum(b11, axis=0))
    tl.store(B_ptr + bb + 5, tl.sum(b12, axis=0))
    tl.store(B_ptr + bb + 6, tl.sum(b20, axis=0))
    tl.store(B_ptr + bb + 7, tl.sum(b21, axis=0))
    tl.store(B_ptr + bb + 8, tl.sum(b22, axis=0))


@triton.jit
def _undir_pair_block_v2_bwd_w_kernel(
    DB_ptr,
    H_ptr,
    I_ptr,
    J_ptr,
    EU_ptr,
    DW_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    C_FAST: tl.constexpr = False,
    NC_BLOCKS: tl.constexpr = 1,
):
    if C_FAST:
        pid = tl.program_id(0).to(tl.int64)
        p = pid // NC_BLOCKS
        c_blk = pid % NC_BLOCKS
    else:
        p = tl.program_id(0).to(tl.int64)
        c_blk = tl.program_id(1).to(tl.int64)
    cs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = cs < C

    i = tl.load(I_ptr + p).to(tl.int64)
    j = tl.load(J_ptr + p).to(tl.int64)
    ux = tl.load(EU_ptr + p * 3 + 0).to(tl.float32)
    uy = tl.load(EU_ptr + p * 3 + 1).to(tl.float32)
    uz = tl.load(EU_ptr + p * 3 + 2).to(tl.float32)

    bb = p * 9
    db00 = tl.load(DB_ptr + bb + 0).to(tl.float32)
    db01 = tl.load(DB_ptr + bb + 1).to(tl.float32)
    db02 = tl.load(DB_ptr + bb + 2).to(tl.float32)
    db10 = tl.load(DB_ptr + bb + 3).to(tl.float32)
    db11 = tl.load(DB_ptr + bb + 4).to(tl.float32)
    db12 = tl.load(DB_ptr + bb + 5).to(tl.float32)
    db20 = tl.load(DB_ptr + bb + 6).to(tl.float32)
    db21 = tl.load(DB_ptr + bb + 7).to(tl.float32)
    db22 = tl.load(DB_ptr + bb + 8).to(tl.float32)

    hi = i * 12 * C + cs
    xi00 = tl.load(H_ptr + hi + 0 * C, mask=mask, other=0.0).to(tl.float32)
    xi01 = tl.load(H_ptr + hi + 1 * C, mask=mask, other=0.0).to(tl.float32)
    xi02 = tl.load(H_ptr + hi + 2 * C, mask=mask, other=0.0).to(tl.float32)
    xi10 = tl.load(H_ptr + hi + 3 * C, mask=mask, other=0.0).to(tl.float32)
    xi11 = tl.load(H_ptr + hi + 4 * C, mask=mask, other=0.0).to(tl.float32)
    xi12 = tl.load(H_ptr + hi + 5 * C, mask=mask, other=0.0).to(tl.float32)
    xi20 = tl.load(H_ptr + hi + 6 * C, mask=mask, other=0.0).to(tl.float32)
    xi21 = tl.load(H_ptr + hi + 7 * C, mask=mask, other=0.0).to(tl.float32)
    xi22 = tl.load(H_ptr + hi + 8 * C, mask=mask, other=0.0).to(tl.float32)
    pix = tl.load(H_ptr + hi + 9 * C, mask=mask, other=0.0).to(tl.float32)
    piy = tl.load(H_ptr + hi + 10 * C, mask=mask, other=0.0).to(tl.float32)
    piz = tl.load(H_ptr + hi + 11 * C, mask=mask, other=0.0).to(tl.float32)

    hj = j * 12 * C + cs
    xj00 = tl.load(H_ptr + hj + 0 * C, mask=mask, other=0.0).to(tl.float32)
    xj01 = tl.load(H_ptr + hj + 1 * C, mask=mask, other=0.0).to(tl.float32)
    xj02 = tl.load(H_ptr + hj + 2 * C, mask=mask, other=0.0).to(tl.float32)
    xj10 = tl.load(H_ptr + hj + 3 * C, mask=mask, other=0.0).to(tl.float32)
    xj11 = tl.load(H_ptr + hj + 4 * C, mask=mask, other=0.0).to(tl.float32)
    xj12 = tl.load(H_ptr + hj + 5 * C, mask=mask, other=0.0).to(tl.float32)
    xj20 = tl.load(H_ptr + hj + 6 * C, mask=mask, other=0.0).to(tl.float32)
    xj21 = tl.load(H_ptr + hj + 7 * C, mask=mask, other=0.0).to(tl.float32)
    xj22 = tl.load(H_ptr + hj + 8 * C, mask=mask, other=0.0).to(tl.float32)
    pjx = tl.load(H_ptr + hj + 9 * C, mask=mask, other=0.0).to(tl.float32)
    pjy = tl.load(H_ptr + hj + 10 * C, mask=mask, other=0.0).to(tl.float32)
    pjz = tl.load(H_ptr + hj + 11 * C, mask=mask, other=0.0).to(tl.float32)

    mij00 = xi00 * xj00 + xi01 * xj10 + xi02 * xj20
    mij01 = xi00 * xj01 + xi01 * xj11 + xi02 * xj21
    mij02 = xi00 * xj02 + xi01 * xj12 + xi02 * xj22
    mij10 = xi10 * xj00 + xi11 * xj10 + xi12 * xj20
    mij11 = xi10 * xj01 + xi11 * xj11 + xi12 * xj21
    mij12 = xi10 * xj02 + xi11 * xj12 + xi12 * xj22
    mij20 = xi20 * xj00 + xi21 * xj10 + xi22 * xj20
    mij21 = xi20 * xj01 + xi21 * xj11 + xi22 * xj21
    mij22 = xi20 * xj02 + xi21 * xj12 + xi22 * xj22

    mji00 = xj00 * xi00 + xj01 * xi10 + xj02 * xi20
    mji01 = xj00 * xi01 + xj01 * xi11 + xj02 * xi21
    mji02 = xj00 * xi02 + xj01 * xi12 + xj02 * xi22
    mji10 = xj10 * xi00 + xj11 * xi10 + xj12 * xi20
    mji11 = xj10 * xi01 + xj11 * xi11 + xj12 * xi21
    mji12 = xj10 * xi02 + xj11 * xi12 + xj12 * xi22
    mji20 = xj20 * xi00 + xj21 * xi10 + xj22 * xi20
    mji21 = xj20 * xi01 + xj21 * xi11 + xj22 * xi21
    mji22 = xj20 * xi02 + xj21 * xi12 + xj22 * xi22

    qix = xi00 * ux + xi01 * uy + xi02 * uz
    qiy = xi10 * ux + xi11 * uy + xi12 * uz
    qiz = xi20 * ux + xi21 * uy + xi22 * uz
    qjx = xj00 * ux + xj01 * uy + xj02 * uz
    qjy = xj10 * ux + xj11 * uy + xj12 * uz
    qjz = xj20 * ux + xj21 * uy + xj22 * uz

    dbu_x = db00 * ux + db01 * uy + db02 * uz
    dbu_y = db10 * ux + db11 * uy + db12 * uz
    dbu_z = db20 * ux + db21 * uy + db22 * uz

    dbtu_x = db00 * ux + db10 * uy + db20 * uz
    dbtu_y = db01 * ux + db11 * uy + db21 * uz
    dbtu_z = db02 * ux + db12 * uy + db22 * uz

    dbqj_x = db00 * qjx + db01 * qjy + db02 * qjz
    dbqj_y = db10 * qjx + db11 * qjy + db12 * qjz
    dbqj_z = db20 * qjx + db21 * qjy + db22 * qjz

    dbpj_x = db00 * pjx + db01 * pjy + db02 * pjz
    dbpj_y = db10 * pjx + db11 * pjy + db12 * pjz
    dbpj_z = db20 * pjx + db21 * pjy + db22 * pjz

    dbtpj_x = db00 * pjx + db10 * pjy + db20 * pjz
    dbtpj_y = db01 * pjx + db11 * pjy + db21 * pjz
    dbtpj_z = db02 * pjx + db12 * pjy + db22 * pjz

    dws0 = 0.5 * (
        db00 * (mij00 + mji00) + db01 * (mij01 + mji10) + db02 * (mij02 + mji20)
        + db10 * (mij10 + mji01) + db11 * (mij11 + mji11) + db12 * (mij12 + mji21)
        + db20 * (mij20 + mji02) + db21 * (mij21 + mji12) + db22 * (mij22 + mji22)
    )
    dws1 = 0.5 * (
        db00 * (mji00 + mij00) + db01 * (mji01 + mij10) + db02 * (mji02 + mij20)
        + db10 * (mji10 + mij01) + db11 * (mji11 + mij11) + db12 * (mji12 + mij21)
        + db20 * (mji20 + mij02) + db21 * (mji21 + mij12) + db22 * (mji22 + mij22)
    )
    dws2 = qix * dbqj_x + qiy * dbqj_y + qiz * dbqj_z
    dws3 = pix * dbpj_x + piy * dbpj_y + piz * dbpj_z
    dws4 = pix * dbtpj_x + piy * dbtpj_y + piz * dbtpj_z

    dwa0 = db00 * xi00 + db01 * xi01 + db02 * xi02 + db10 * xi10 + db11 * xi11 + db12 * xi12 + db20 * xi20 + db21 * xi21 + db22 * xi22
    dwa1 = db00 * xi00 + db01 * xi10 + db02 * xi20 + db10 * xi01 + db11 * xi11 + db12 * xi21 + db20 * xi02 + db21 * xi12 + db22 * xi22
    dwa2 = qix * dbu_x + qiy * dbu_y + qiz * dbu_z
    dwa3 = qix * dbtu_x + qiy * dbtu_y + qiz * dbtu_z
    dwa4 = pix * dbu_x + piy * dbu_y + piz * dbu_z
    dwa5 = pix * dbtu_x + piy * dbtu_y + piz * dbtu_z
    dwa6 = pix * dbqj_x + piy * dbqj_y + piz * dbqj_z

    dwb0 = db00 * xj00 + db01 * xj10 + db02 * xj20 + db10 * xj01 + db11 * xj11 + db12 * xj21 + db20 * xj02 + db21 * xj12 + db22 * xj22
    dwb1 = db00 * xj00 + db01 * xj01 + db02 * xj02 + db10 * xj10 + db11 * xj11 + db12 * xj12 + db20 * xj20 + db21 * xj21 + db22 * xj22
    dwb2 = qjx * dbtu_x + qjy * dbtu_y + qjz * dbtu_z
    dwb3 = qjx * dbu_x + qjy * dbu_y + qjz * dbu_z
    dwb4 = -(pjx * dbtu_x + pjy * dbtu_y + pjz * dbtu_z)
    dwb5 = -(pjx * dbu_x + pjy * dbu_y + pjz * dbu_z)
    dwb6 = -(qix * dbpj_x + qiy * dbpj_y + qiz * dbpj_z)

    wb_base = p * 19 * C + cs
    tl.store(DW_ptr + wb_base + 0 * C, dws0, mask=mask)
    tl.store(DW_ptr + wb_base + 1 * C, dws1, mask=mask)
    tl.store(DW_ptr + wb_base + 2 * C, dws2, mask=mask)
    tl.store(DW_ptr + wb_base + 3 * C, dws3, mask=mask)
    tl.store(DW_ptr + wb_base + 4 * C, dws4, mask=mask)
    tl.store(DW_ptr + wb_base + 5 * C, dwa0, mask=mask)
    tl.store(DW_ptr + wb_base + 6 * C, dwa1, mask=mask)
    tl.store(DW_ptr + wb_base + 7 * C, dwa2, mask=mask)
    tl.store(DW_ptr + wb_base + 8 * C, dwa3, mask=mask)
    tl.store(DW_ptr + wb_base + 9 * C, dwa4, mask=mask)
    tl.store(DW_ptr + wb_base + 10 * C, dwa5, mask=mask)
    tl.store(DW_ptr + wb_base + 11 * C, dwa6, mask=mask)
    tl.store(DW_ptr + wb_base + 12 * C, dwb0, mask=mask)
    tl.store(DW_ptr + wb_base + 13 * C, dwb1, mask=mask)
    tl.store(DW_ptr + wb_base + 14 * C, dwb2, mask=mask)
    tl.store(DW_ptr + wb_base + 15 * C, dwb3, mask=mask)
    tl.store(DW_ptr + wb_base + 16 * C, dwb4, mask=mask)
    tl.store(DW_ptr + wb_base + 17 * C, dwb5, mask=mask)
    tl.store(DW_ptr + wb_base + 18 * C, dwb6, mask=mask)


@triton.jit
def _undir_pair_block_v2_bwd_h_kernel(
    DB_ptr,
    H_ptr,
    W_ptr,
    EU_ptr,
    SRC_PTR,
    SRC_EID,
    SRC_DST,
    DST_PTR,
    DST_EID,
    DST_SRC,
    DH_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    C_FAST: tl.constexpr = False,
    NC_BLOCKS: tl.constexpr = 1,
):
    if C_FAST:
        pid = tl.program_id(0).to(tl.int64)
        node = pid // NC_BLOCKS
        c_blk = pid % NC_BLOCKS
    else:
        node = tl.program_id(0).to(tl.int64)
        c_blk = tl.program_id(1).to(tl.int64)
    cs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = cs < C

    dx00 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx01 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx02 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx10 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx11 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx12 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx20 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx21 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx22 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpx = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpy = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpz = tl.zeros([BLOCK_C], dtype=tl.float32)

    # 1. Pairs p where i == node
    s_start = tl.load(SRC_PTR + node)
    s_stop = tl.load(SRC_PTR + node + 1)
    for k in range(s_start, s_stop):
        p = tl.load(SRC_EID + k).to(tl.int64)
        j = tl.load(SRC_DST + k).to(tl.int64)
        ux = tl.load(EU_ptr + p * 3 + 0).to(tl.float32)
        uy = tl.load(EU_ptr + p * 3 + 1).to(tl.float32)
        uz = tl.load(EU_ptr + p * 3 + 2).to(tl.float32)

        bb = p * 9
        db00 = tl.load(DB_ptr + bb + 0).to(tl.float32)
        db01 = tl.load(DB_ptr + bb + 1).to(tl.float32)
        db02 = tl.load(DB_ptr + bb + 2).to(tl.float32)
        db10 = tl.load(DB_ptr + bb + 3).to(tl.float32)
        db11 = tl.load(DB_ptr + bb + 4).to(tl.float32)
        db12 = tl.load(DB_ptr + bb + 5).to(tl.float32)
        db20 = tl.load(DB_ptr + bb + 6).to(tl.float32)
        db21 = tl.load(DB_ptr + bb + 7).to(tl.float32)
        db22 = tl.load(DB_ptr + bb + 8).to(tl.float32)

        hj = j * 12 * C + cs
        xj00 = tl.load(H_ptr + hj + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xj01 = tl.load(H_ptr + hj + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xj02 = tl.load(H_ptr + hj + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xj10 = tl.load(H_ptr + hj + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xj11 = tl.load(H_ptr + hj + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xj12 = tl.load(H_ptr + hj + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xj20 = tl.load(H_ptr + hj + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xj21 = tl.load(H_ptr + hj + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xj22 = tl.load(H_ptr + hj + 8 * C, mask=mask, other=0.0).to(tl.float32)
        pjx = tl.load(H_ptr + hj + 9 * C, mask=mask, other=0.0).to(tl.float32)
        pjy = tl.load(H_ptr + hj + 10 * C, mask=mask, other=0.0).to(tl.float32)
        pjz = tl.load(H_ptr + hj + 11 * C, mask=mask, other=0.0).to(tl.float32)

        wb_base = p * 19 * C + cs
        ws0 = 0.5 * tl.load(W_ptr + wb_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        ws1 = 0.5 * tl.load(W_ptr + wb_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        ws2 = tl.load(W_ptr + wb_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        ws3 = tl.load(W_ptr + wb_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
        ws4 = tl.load(W_ptr + wb_base + 4 * C, mask=mask, other=0.0).to(tl.float32)
        wa0 = tl.load(W_ptr + wb_base + 5 * C, mask=mask, other=0.0).to(tl.float32)
        wa1 = tl.load(W_ptr + wb_base + 6 * C, mask=mask, other=0.0).to(tl.float32)
        wa2 = tl.load(W_ptr + wb_base + 7 * C, mask=mask, other=0.0).to(tl.float32)
        wa3 = tl.load(W_ptr + wb_base + 8 * C, mask=mask, other=0.0).to(tl.float32)
        wa4 = tl.load(W_ptr + wb_base + 9 * C, mask=mask, other=0.0).to(tl.float32)
        wa5 = tl.load(W_ptr + wb_base + 10 * C, mask=mask, other=0.0).to(tl.float32)
        wa6 = tl.load(W_ptr + wb_base + 11 * C, mask=mask, other=0.0).to(tl.float32)
        wb6 = tl.load(W_ptr + wb_base + 18 * C, mask=mask, other=0.0).to(tl.float32)

        qjx = xj00 * ux + xj01 * uy + xj02 * uz
        qjy = xj10 * ux + xj11 * uy + xj12 * uz
        qjz = xj20 * ux + xj21 * uy + xj22 * uz

        dbu_x = db00 * ux + db01 * uy + db02 * uz
        dbu_y = db10 * ux + db11 * uy + db12 * uz
        dbu_z = db20 * ux + db21 * uy + db22 * uz
        dbtu_x = db00 * ux + db10 * uy + db20 * uz
        dbtu_y = db01 * ux + db11 * uy + db21 * uz
        dbtu_z = db02 * ux + db12 * uy + db22 * uz

        dbqj_x = db00 * qjx + db01 * qjy + db02 * qjz
        dbqj_y = db10 * qjx + db11 * qjy + db12 * qjz
        dbqj_z = db20 * qjx + db21 * qjy + db22 * qjz

        dbpj_x = db00 * pjx + db01 * pjy + db02 * pjz
        dbpj_y = db10 * pjx + db11 * pjy + db12 * pjz
        dbpj_z = db20 * pjx + db21 * pjy + db22 * pjz

        dbtpj_x = db00 * pjx + db10 * pjy + db20 * pjz
        dbtpj_y = db01 * pjx + db11 * pjy + db21 * pjz
        dbtpj_z = db02 * pjx + db12 * pjy + db22 * pjz

        # G_ij = ws0*DB + ws1*DB^T; G_ji = G_ij^T
        g00 = (ws0 + ws1) * db00
        g01 = ws0 * db01 + ws1 * db10
        g02 = ws0 * db02 + ws1 * db20
        g10 = ws0 * db10 + ws1 * db01
        g11 = (ws0 + ws1) * db11
        g12 = ws0 * db12 + ws1 * db21
        g20 = ws0 * db20 + ws1 * db02
        g21 = ws0 * db21 + ws1 * db12
        g22 = (ws0 + ws1) * db22

        gx_x = wa2 * dbu_x + wa3 * dbtu_x + ws2 * dbqj_x - wb6 * dbpj_x
        gx_y = wa2 * dbu_y + wa3 * dbtu_y + ws2 * dbqj_y - wb6 * dbpj_y
        gx_z = wa2 * dbu_z + wa3 * dbtu_z + ws2 * dbqj_z - wb6 * dbpj_z

        # dX_i += wa0*DB + wa1*DB^T + G_ij @ X_j^T + X_j^T @ G_ij^T + gx (x) u
        dx00 += (wa0 + wa1) * db00 + (g00 * xj00 + g01 * xj01 + g02 * xj02) + (xj00 * g00 + xj10 * g01 + xj20 * g02) + gx_x * ux
        dx01 += wa0 * db01 + wa1 * db10 + (g00 * xj10 + g01 * xj11 + g02 * xj12) + (xj00 * g10 + xj10 * g11 + xj20 * g12) + gx_x * uy
        dx02 += wa0 * db02 + wa1 * db20 + (g00 * xj20 + g01 * xj21 + g02 * xj22) + (xj00 * g20 + xj10 * g21 + xj20 * g22) + gx_x * uz

        dx10 += wa0 * db10 + wa1 * db01 + (g10 * xj00 + g11 * xj01 + g12 * xj02) + (xj01 * g00 + xj11 * g01 + xj21 * g02) + gx_y * ux
        dx11 += (wa0 + wa1) * db11 + (g10 * xj10 + g11 * xj11 + g12 * xj12) + (xj01 * g10 + xj11 * g11 + xj21 * g12) + gx_y * uy
        dx12 += wa0 * db12 + wa1 * db21 + (g10 * xj20 + g11 * xj21 + g12 * xj22) + (xj01 * g20 + xj11 * g21 + xj21 * g22) + gx_y * uz

        dx20 += wa0 * db20 + wa1 * db02 + (g20 * xj00 + g21 * xj01 + g22 * xj02) + (xj02 * g00 + xj12 * g01 + xj22 * g02) + gx_z * ux
        dx21 += wa0 * db21 + wa1 * db12 + (g20 * xj10 + g21 * xj11 + g22 * xj12) + (xj02 * g10 + xj12 * g11 + xj22 * g12) + gx_z * uy
        dx22 += (wa0 + wa1) * db22 + (g20 * xj20 + g21 * xj21 + g22 * xj22) + (xj02 * g20 + xj12 * g21 + xj22 * g22) + gx_z * uz

        dpx += wa4 * dbu_x + wa5 * dbtu_x + ws3 * dbpj_x + ws4 * dbtpj_x + wa6 * dbqj_x
        dpy += wa4 * dbu_y + wa5 * dbtu_y + ws3 * dbpj_y + ws4 * dbtpj_y + wa6 * dbqj_y
        dpz += wa4 * dbu_z + wa5 * dbtu_z + ws3 * dbpj_z + ws4 * dbtpj_z + wa6 * dbqj_z

    # 2. Pairs p where j == node
    d_start = tl.load(DST_PTR + node)
    d_stop = tl.load(DST_PTR + node + 1)
    for k in range(d_start, d_stop):
        p = tl.load(DST_EID + k).to(tl.int64)
        i = tl.load(DST_SRC + k).to(tl.int64)
        ux = tl.load(EU_ptr + p * 3 + 0).to(tl.float32)
        uy = tl.load(EU_ptr + p * 3 + 1).to(tl.float32)
        uz = tl.load(EU_ptr + p * 3 + 2).to(tl.float32)

        bb = p * 9
        db00 = tl.load(DB_ptr + bb + 0).to(tl.float32)
        db01 = tl.load(DB_ptr + bb + 1).to(tl.float32)
        db02 = tl.load(DB_ptr + bb + 2).to(tl.float32)
        db10 = tl.load(DB_ptr + bb + 3).to(tl.float32)
        db11 = tl.load(DB_ptr + bb + 4).to(tl.float32)
        db12 = tl.load(DB_ptr + bb + 5).to(tl.float32)
        db20 = tl.load(DB_ptr + bb + 6).to(tl.float32)
        db21 = tl.load(DB_ptr + bb + 7).to(tl.float32)
        db22 = tl.load(DB_ptr + bb + 8).to(tl.float32)

        hi = i * 12 * C + cs
        xi00 = tl.load(H_ptr + hi + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xi01 = tl.load(H_ptr + hi + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xi02 = tl.load(H_ptr + hi + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xi10 = tl.load(H_ptr + hi + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xi11 = tl.load(H_ptr + hi + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xi12 = tl.load(H_ptr + hi + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xi20 = tl.load(H_ptr + hi + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xi21 = tl.load(H_ptr + hi + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xi22 = tl.load(H_ptr + hi + 8 * C, mask=mask, other=0.0).to(tl.float32)
        pix = tl.load(H_ptr + hi + 9 * C, mask=mask, other=0.0).to(tl.float32)
        piy = tl.load(H_ptr + hi + 10 * C, mask=mask, other=0.0).to(tl.float32)
        piz = tl.load(H_ptr + hi + 11 * C, mask=mask, other=0.0).to(tl.float32)

        wb_base = p * 19 * C + cs
        ws0 = 0.5 * tl.load(W_ptr + wb_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        ws1 = 0.5 * tl.load(W_ptr + wb_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        ws2 = tl.load(W_ptr + wb_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        ws3 = tl.load(W_ptr + wb_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
        ws4 = tl.load(W_ptr + wb_base + 4 * C, mask=mask, other=0.0).to(tl.float32)
        wa6 = tl.load(W_ptr + wb_base + 11 * C, mask=mask, other=0.0).to(tl.float32)
        wb0 = tl.load(W_ptr + wb_base + 12 * C, mask=mask, other=0.0).to(tl.float32)
        wb1 = tl.load(W_ptr + wb_base + 13 * C, mask=mask, other=0.0).to(tl.float32)
        wb2 = tl.load(W_ptr + wb_base + 14 * C, mask=mask, other=0.0).to(tl.float32)
        wb3 = tl.load(W_ptr + wb_base + 15 * C, mask=mask, other=0.0).to(tl.float32)
        wb4 = tl.load(W_ptr + wb_base + 16 * C, mask=mask, other=0.0).to(tl.float32)
        wb5 = tl.load(W_ptr + wb_base + 17 * C, mask=mask, other=0.0).to(tl.float32)
        wb6 = tl.load(W_ptr + wb_base + 18 * C, mask=mask, other=0.0).to(tl.float32)

        qix = xi00 * ux + xi01 * uy + xi02 * uz
        qiy = xi10 * ux + xi11 * uy + xi12 * uz
        qiz = xi20 * ux + xi21 * uy + xi22 * uz

        dbu_x = db00 * ux + db01 * uy + db02 * uz
        dbu_y = db10 * ux + db11 * uy + db12 * uz
        dbu_z = db20 * ux + db21 * uy + db22 * uz
        dbtu_x = db00 * ux + db10 * uy + db20 * uz
        dbtu_y = db01 * ux + db11 * uy + db21 * uz
        dbtu_z = db02 * ux + db12 * uy + db22 * uz

        dbtqi_x = db00 * qix + db10 * qiy + db20 * qiz
        dbtqi_y = db01 * qix + db11 * qiy + db21 * qiz
        dbtqi_z = db02 * qix + db12 * qiy + db22 * qiz

        dbtpi_x = db00 * pix + db10 * piy + db20 * piz
        dbtpi_y = db01 * pix + db11 * piy + db21 * piz
        dbtpi_z = db02 * pix + db12 * piy + db22 * piz

        dbpi_x = db00 * pix + db01 * piy + db02 * piz
        dbpi_y = db10 * pix + db11 * piy + db12 * piz
        dbpi_z = db20 * pix + db21 * piy + db22 * piz

        g00 = (ws0 + ws1) * db00
        g01 = ws0 * db01 + ws1 * db10
        g02 = ws0 * db02 + ws1 * db20
        g10 = ws0 * db10 + ws1 * db01
        g11 = (ws0 + ws1) * db11
        g12 = ws0 * db12 + ws1 * db21
        g20 = ws0 * db20 + ws1 * db02
        g21 = ws0 * db21 + ws1 * db12
        g22 = (ws0 + ws1) * db22

        gy_x = wb3 * dbu_x + wb2 * dbtu_x + ws2 * dbtqi_x + wa6 * dbtpi_x
        gy_y = wb3 * dbu_y + wb2 * dbtu_y + ws2 * dbtqi_y + wa6 * dbtpi_y
        gy_z = wb3 * dbu_z + wb2 * dbtu_z + ws2 * dbtqi_z + wa6 * dbtpi_z

        # dX_j += wb1*DB + wb0*DB^T + X_i^T @ G_ij + G_ij^T @ X_i^T + gy (x) u
        dx00 += (wb0 + wb1) * db00 + (xi00 * g00 + xi10 * g10 + xi20 * g20) + (g00 * xi00 + g10 * xi01 + g20 * xi02) + gy_x * ux
        dx01 += wb1 * db01 + wb0 * db10 + (xi00 * g01 + xi10 * g11 + xi20 * g21) + (g00 * xi10 + g10 * xi11 + g20 * xi12) + gy_x * uy
        dx02 += wb1 * db02 + wb0 * db20 + (xi00 * g02 + xi10 * g12 + xi20 * g22) + (g00 * xi20 + g10 * xi21 + g20 * xi22) + gy_x * uz

        dx10 += wb1 * db10 + wb0 * db01 + (xi01 * g00 + xi11 * g10 + xi21 * g20) + (g01 * xi00 + g11 * xi01 + g21 * xi02) + gy_y * ux
        dx11 += (wb0 + wb1) * db11 + (xi01 * g01 + xi11 * g11 + xi21 * g21) + (g01 * xi10 + g11 * xi11 + g21 * xi12) + gy_y * uy
        dx12 += wb1 * db12 + wb0 * db21 + (xi01 * g02 + xi11 * g12 + xi21 * g22) + (g01 * xi20 + g11 * xi21 + g21 * xi22) + gy_y * uz

        dx20 += wb1 * db20 + wb0 * db02 + (xi02 * g00 + xi12 * g10 + xi22 * g20) + (g02 * xi00 + g12 * xi01 + g22 * xi02) + gy_z * ux
        dx21 += wb1 * db21 + wb0 * db12 + (xi02 * g01 + xi12 * g11 + xi22 * g21) + (g02 * xi10 + g12 * xi11 + g22 * xi12) + gy_z * uy
        dx22 += (wb0 + wb1) * db22 + (xi02 * g02 + xi12 * g12 + xi22 * g22) + (g02 * xi20 + g12 * xi21 + g22 * xi22) + gy_z * uz

        dpx += -wb5 * dbu_x - wb4 * dbtu_x + ws3 * dbtpi_x + ws4 * dbpi_x - wb6 * dbtqi_x
        dpy += -wb5 * dbu_y - wb4 * dbtu_y + ws3 * dbtpi_y + ws4 * dbpi_y - wb6 * dbtqi_y
        dpz += -wb5 * dbu_z - wb4 * dbtu_z + ws3 * dbtpi_z + ws4 * dbpi_z - wb6 * dbtqi_z

    hb_out = node * 12 * C + cs
    tl.store(DH_ptr + hb_out + 0 * C, dx00, mask=mask)
    tl.store(DH_ptr + hb_out + 1 * C, dx01, mask=mask)
    tl.store(DH_ptr + hb_out + 2 * C, dx02, mask=mask)
    tl.store(DH_ptr + hb_out + 3 * C, dx10, mask=mask)
    tl.store(DH_ptr + hb_out + 4 * C, dx11, mask=mask)
    tl.store(DH_ptr + hb_out + 5 * C, dx12, mask=mask)
    tl.store(DH_ptr + hb_out + 6 * C, dx20, mask=mask)
    tl.store(DH_ptr + hb_out + 7 * C, dx21, mask=mask)
    tl.store(DH_ptr + hb_out + 8 * C, dx22, mask=mask)
    tl.store(DH_ptr + hb_out + 9 * C, dpx, mask=mask)
    tl.store(DH_ptr + hb_out + 10 * C, dpy, mask=mask)
    tl.store(DH_ptr + hb_out + 11 * C, dpz, mask=mask)


class _CartesianUndirPairBlockV2Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        H: torch.Tensor,
        W: torch.Tensor,
        pair_i: torch.Tensor,
        pair_j: torch.Tensor,
        pair_u: torch.Tensor,
        csr: BidirectionalCSR,
    ):
        H_c = H.contiguous()
        c = H_c.shape[2]
        p = int(pair_i.numel())
        W_c = W.reshape(p, 19, c).contiguous()
        i32 = pair_i.to(torch.int32).contiguous()
        j32 = pair_j.to(torch.int32).contiguous()
        eu_c = pair_u.contiguous()

        B_out = torch.empty((p, 9), device=H_c.device, dtype=torch.float32)
        if p > 0:
            strict_fp32 = H_c.dtype == torch.float32 and not torch.backends.cuda.matmul.allow_tf32
            if is_sm89(H_c.device) and not strict_fp32:
                block_c = 256 if c >= 256 else (128 if c >= 128 else 64)
                warps = 8 if block_c == 256 else (4 if block_c == 128 else 2)
                _undir_pair_block_v2_fwd_kernel[(p,)](
                    H_c, W_c, i32, j32, eu_c, B_out, C=c, BLOCK_C=block_c, num_warps=warps, num_stages=2
                )
            else:
                block_c = 128 if c >= 128 else 64
                warps = 4 if block_c == 128 else 2
                _undir_pair_block_v2_fwd_kernel[(p,)](
                    H_c, W_c, i32, j32, eu_c, B_out, C=c, BLOCK_C=block_c, num_warps=warps
                )
        ctx.save_for_backward(H_c, W_c, i32, j32, eu_c)
        ctx.csr = csr
        return B_out.reshape(p, 3, 3)

    @staticmethod
    def backward(ctx, dB: torch.Tensor):
        H_c, W_c, i32, j32, eu_c = ctx.saved_tensors
        csr: BidirectionalCSR = ctx.csr
        n, _, c = H_c.shape
        p = csr.num_edges
        dB_c = dB.to(torch.float32).reshape(p, 9).contiguous()
        dH = torch.zeros_like(H_c)
        dW = torch.zeros_like(W_c)
        if p > 0:
            if is_sm89(H_c.device):
                bw_c = 256 if c >= 256 else (128 if c >= 128 else 64)
                bw_warps = 8 if bw_c == 256 else (4 if bw_c == 128 else 2)
                bw_nc = triton.cdiv(c, bw_c)
                _undir_pair_block_v2_bwd_w_kernel[(p * bw_nc,)](
                    dB_c,
                    H_c,
                    i32,
                    j32,
                    eu_c,
                    dW,
                    C=c,
                    BLOCK_C=bw_c,
                    C_FAST=True,
                    NC_BLOCKS=bw_nc,
                    num_warps=bw_warps,
                    num_stages=2,
                )
                if n > 0:
                    bh_c = 128 if c >= 128 else 64
                    bh_warps = 4 if bh_c == 128 else 2
                    bh_nc = triton.cdiv(c, bh_c)
                    _undir_pair_block_v2_bwd_h_kernel[(n * bh_nc,)](
                        dB_c,
                        H_c,
                        W_c,
                        eu_c,
                        csr.src_ptr,
                        csr.src_edge_id,
                        csr.src_dst,
                        csr.dst_ptr,
                        csr.dst_edge_id,
                        csr.dst_src,
                        dH,
                        C=c,
                        BLOCK_C=bh_c,
                        C_FAST=True,
                        NC_BLOCKS=bh_nc,
                        num_warps=bh_warps,
                        num_stages=2,
                    )
            else:
                block_c = 64
                _undir_pair_block_v2_bwd_w_kernel[(p, triton.cdiv(c, block_c))](
                    dB_c, H_c, i32, j32, eu_c, dW, C=c, BLOCK_C=block_c, num_warps=2
                )
                if n > 0:
                    _undir_pair_block_v2_bwd_h_kernel[(n, triton.cdiv(c, block_c))](
                        dB_c,
                        H_c,
                        W_c,
                        eu_c,
                        csr.src_ptr,
                        csr.src_edge_id,
                        csr.src_dst,
                        csr.dst_ptr,
                        csr.dst_edge_id,
                        csr.dst_src,
                        dH,
                        C=c,
                        BLOCK_C=block_c,
                        num_warps=2,
                    )
        return dH, dW.reshape(p, 19 * c), None, None, None, None


def cartesian_undir_pair_block_v2(
    H: torch.Tensor,
    W: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    pair_u: torch.Tensor,
    csr: BidirectionalCSR,
) -> torch.Tensor:
    if H.is_cuda and H.dtype in (torch.float32, torch.bfloat16):
        return _CartesianUndirPairBlockV2Fn.apply(H, W, pair_i, pair_j, pair_u, csr)
    return _cartesian_undir_pair_block_v2_eager(H, W, pair_i, pair_j, pair_u)


def _cartesian_undir_pair_block_v2_eager(
    H: torch.Tensor, W: torch.Tensor, pair_i: torch.Tensor, pair_j: torch.Tensor, pair_u: torch.Tensor
) -> torch.Tensor:
    c = H.shape[2]
    p = int(pair_i.numel())
    if p == 0:
        return H.new_empty((0, 3, 3), dtype=torch.float32)
    Hf = H.float()
    Wf = W.float().reshape(p, 19, c)
    u = pair_u.float()

    Xi = Hf[pair_i, :9, :].permute(0, 2, 1).reshape(p, c, 3, 3)
    Xj = Hf[pair_j, :9, :].permute(0, 2, 1).reshape(p, c, 3, 3)
    pi = Hf[pair_i, 9:12, :].permute(0, 2, 1)
    pj = Hf[pair_j, 9:12, :].permute(0, 2, 1)

    Mij = torch.matmul(Xi, Xj)
    Mji = torch.matmul(Xj, Xi)
    qi = torch.matmul(Xi, u[:, None, :, None]).squeeze(-1)
    qj = torch.matmul(Xj, u[:, None, :, None]).squeeze(-1)

    ws0, ws1, ws2, ws3, ws4 = Wf[:, 0], Wf[:, 1], Wf[:, 2], Wf[:, 3], Wf[:, 4]
    wa0, wa1, wa2, wa3, wa4, wa5, wa6 = Wf[:, 5], Wf[:, 6], Wf[:, 7], Wf[:, 8], Wf[:, 9], Wf[:, 10], Wf[:, 11]
    wb0, wb1, wb2, wb3, wb4, wb5, wb6 = Wf[:, 12], Wf[:, 13], Wf[:, 14], Wf[:, 15], Wf[:, 16], Wf[:, 17], Wf[:, 18]

    lu = wa2[:, :, None] * qi + wb3[:, :, None] * qj + wa4[:, :, None] * pi - wb5[:, :, None] * pj
    ru = wa3[:, :, None] * qi + wb2[:, :, None] * qj + wa5[:, :, None] * pi - wb4[:, :, None] * pj
    lqj = ws2[:, :, None] * qi + wa6[:, :, None] * pi
    lpj = ws3[:, :, None] * pi - wb6[:, :, None] * qi

    B = (
        wa0[:, :, None, None] * Xi
        + wa1[:, :, None, None] * Xi.transpose(-1, -2)
        + wb1[:, :, None, None] * Xj
        + wb0[:, :, None, None] * Xj.transpose(-1, -2)
        + (0.5 * ws0)[:, :, None, None] * (Mij + Mji.transpose(-1, -2))
        + (0.5 * ws1)[:, :, None, None] * (Mji + Mij.transpose(-1, -2))
        + lu[:, :, :, None] * u[:, None, None, :]
        + u[:, None, :, None] * ru[:, :, None, :]
        + lqj[:, :, :, None] * qj[:, :, None, :]
        + lpj[:, :, :, None] * pj[:, :, None, :]
        + ws4[:, :, None, None] * (pj[:, :, :, None] * pi[:, :, None, :])
    ).sum(dim=1)
    return B


# ==============================================================================
# KERNEL 6: UNDIRECTED < 6 A SHORT-RANGE BILATERAL CHARGE-FLUX CONTRACTION V2
# Evaluates ONLY on short-range pairs r < charge_flux_cutoff (~15% of readout
# pairs on large molecules/proteins -> up to 8x faster than full-graph CF!)
# ==============================================================================


@triton.jit
def _undir_pair_cf_v2_fwd_kernel(
    H_ptr,
    W_ptr,
    I_ptr,
    J_ptr,
    EU_ptr,
    QIJ_ptr,
    QJI_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    p = tl.program_id(0).to(tl.int64)
    i = tl.load(I_ptr + p).to(tl.int64)
    j = tl.load(J_ptr + p).to(tl.int64)
    ux = tl.load(EU_ptr + p * 3 + 0).to(tl.float32)
    uy = tl.load(EU_ptr + p * 3 + 1).to(tl.float32)
    uz = tl.load(EU_ptr + p * 3 + 2).to(tl.float32)

    qij_x = tl.zeros([BLOCK_C], dtype=tl.float32)
    qij_y = tl.zeros([BLOCK_C], dtype=tl.float32)
    qij_z = tl.zeros([BLOCK_C], dtype=tl.float32)
    qji_x = tl.zeros([BLOCK_C], dtype=tl.float32)
    qji_y = tl.zeros([BLOCK_C], dtype=tl.float32)
    qji_z = tl.zeros([BLOCK_C], dtype=tl.float32)

    for c_start in range(0, C, BLOCK_C):
        cs = c_start + tl.arange(0, BLOCK_C).to(tl.int64)
        mask = cs < C

        hi = i * 12 * C + cs
        xi00 = tl.load(H_ptr + hi + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xi01 = tl.load(H_ptr + hi + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xi02 = tl.load(H_ptr + hi + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xi10 = tl.load(H_ptr + hi + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xi11 = tl.load(H_ptr + hi + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xi12 = tl.load(H_ptr + hi + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xi20 = tl.load(H_ptr + hi + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xi21 = tl.load(H_ptr + hi + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xi22 = tl.load(H_ptr + hi + 8 * C, mask=mask, other=0.0).to(tl.float32)
        pix = tl.load(H_ptr + hi + 9 * C, mask=mask, other=0.0).to(tl.float32)
        piy = tl.load(H_ptr + hi + 10 * C, mask=mask, other=0.0).to(tl.float32)
        piz = tl.load(H_ptr + hi + 11 * C, mask=mask, other=0.0).to(tl.float32)

        hj = j * 12 * C + cs
        xj00 = tl.load(H_ptr + hj + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xj01 = tl.load(H_ptr + hj + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xj02 = tl.load(H_ptr + hj + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xj10 = tl.load(H_ptr + hj + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xj11 = tl.load(H_ptr + hj + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xj12 = tl.load(H_ptr + hj + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xj20 = tl.load(H_ptr + hj + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xj21 = tl.load(H_ptr + hj + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xj22 = tl.load(H_ptr + hj + 8 * C, mask=mask, other=0.0).to(tl.float32)
        pjx = tl.load(H_ptr + hj + 9 * C, mask=mask, other=0.0).to(tl.float32)
        pjy = tl.load(H_ptr + hj + 10 * C, mask=mask, other=0.0).to(tl.float32)
        pjz = tl.load(H_ptr + hj + 11 * C, mask=mask, other=0.0).to(tl.float32)

        wb = p * 8 * C + cs
        qa0 = tl.load(W_ptr + wb + 0 * C, mask=mask, other=0.0).to(tl.float32)
        qa1 = tl.load(W_ptr + wb + 1 * C, mask=mask, other=0.0).to(tl.float32)
        qa2 = tl.load(W_ptr + wb + 2 * C, mask=mask, other=0.0).to(tl.float32)
        qa3 = tl.load(W_ptr + wb + 3 * C, mask=mask, other=0.0).to(tl.float32)
        qb0 = tl.load(W_ptr + wb + 4 * C, mask=mask, other=0.0).to(tl.float32)
        qb1 = tl.load(W_ptr + wb + 5 * C, mask=mask, other=0.0).to(tl.float32)
        qb2 = tl.load(W_ptr + wb + 6 * C, mask=mask, other=0.0).to(tl.float32)
        qb3 = tl.load(W_ptr + wb + 7 * C, mask=mask, other=0.0).to(tl.float32)

        qix = xi00 * ux + xi01 * uy + xi02 * uz
        qiy = xi10 * ux + xi11 * uy + xi12 * uz
        qiz = xi20 * ux + xi21 * uy + xi22 * uz
        qjx = xj00 * ux + xj01 * uy + xj02 * uz
        qjy = xj10 * ux + xj11 * uy + xj12 * uz
        qjz = xj20 * ux + xj21 * uy + xj22 * uz

        qij_x += qa0 * qix + qa1 * qjx + qa2 * pix + qa3 * pjx
        qij_y += qa0 * qiy + qa1 * qjy + qa2 * piy + qa3 * pjy
        qij_z += qa0 * qiz + qa1 * qjz + qa2 * piz + qa3 * pjz

        qji_x += -qb0 * qjx - qb1 * qix + qb2 * pjx + qb3 * pix
        qji_y += -qb0 * qjy - qb1 * qiy + qb2 * pjy + qb3 * piy
        qji_z += -qb0 * qjz - qb1 * qiz + qb2 * pjz + qb3 * piz

    qb_out = p * 3
    tl.store(QIJ_ptr + qb_out + 0, tl.sum(qij_x, axis=0))
    tl.store(QIJ_ptr + qb_out + 1, tl.sum(qij_y, axis=0))
    tl.store(QIJ_ptr + qb_out + 2, tl.sum(qij_z, axis=0))
    tl.store(QJI_ptr + qb_out + 0, tl.sum(qji_x, axis=0))
    tl.store(QJI_ptr + qb_out + 1, tl.sum(qji_y, axis=0))
    tl.store(QJI_ptr + qb_out + 2, tl.sum(qji_z, axis=0))


@triton.jit
def _undir_pair_cf_v2_bwd_w_kernel(
    DQIJ_ptr,
    DQJI_ptr,
    H_ptr,
    I_ptr,
    J_ptr,
    EU_ptr,
    DW_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    C_FAST: tl.constexpr = False,
    NC_BLOCKS: tl.constexpr = 1,
):
    if C_FAST:
        pid = tl.program_id(0).to(tl.int64)
        p = pid // NC_BLOCKS
        c_blk = pid % NC_BLOCKS
    else:
        p = tl.program_id(0).to(tl.int64)
        c_blk = tl.program_id(1).to(tl.int64)
    cs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = cs < C

    i = tl.load(I_ptr + p).to(tl.int64)
    j = tl.load(J_ptr + p).to(tl.int64)
    ux = tl.load(EU_ptr + p * 3 + 0).to(tl.float32)
    uy = tl.load(EU_ptr + p * 3 + 1).to(tl.float32)
    uz = tl.load(EU_ptr + p * 3 + 2).to(tl.float32)

    qb_out = p * 3
    da_x = tl.load(DQIJ_ptr + qb_out + 0).to(tl.float32)
    da_y = tl.load(DQIJ_ptr + qb_out + 1).to(tl.float32)
    da_z = tl.load(DQIJ_ptr + qb_out + 2).to(tl.float32)
    db_x = tl.load(DQJI_ptr + qb_out + 0).to(tl.float32)
    db_y = tl.load(DQJI_ptr + qb_out + 1).to(tl.float32)
    db_z = tl.load(DQJI_ptr + qb_out + 2).to(tl.float32)

    hi = i * 12 * C + cs
    xi00 = tl.load(H_ptr + hi + 0 * C, mask=mask, other=0.0).to(tl.float32)
    xi01 = tl.load(H_ptr + hi + 1 * C, mask=mask, other=0.0).to(tl.float32)
    xi02 = tl.load(H_ptr + hi + 2 * C, mask=mask, other=0.0).to(tl.float32)
    xi10 = tl.load(H_ptr + hi + 3 * C, mask=mask, other=0.0).to(tl.float32)
    xi11 = tl.load(H_ptr + hi + 4 * C, mask=mask, other=0.0).to(tl.float32)
    xi12 = tl.load(H_ptr + hi + 5 * C, mask=mask, other=0.0).to(tl.float32)
    xi20 = tl.load(H_ptr + hi + 6 * C, mask=mask, other=0.0).to(tl.float32)
    xi21 = tl.load(H_ptr + hi + 7 * C, mask=mask, other=0.0).to(tl.float32)
    xi22 = tl.load(H_ptr + hi + 8 * C, mask=mask, other=0.0).to(tl.float32)
    pix = tl.load(H_ptr + hi + 9 * C, mask=mask, other=0.0).to(tl.float32)
    piy = tl.load(H_ptr + hi + 10 * C, mask=mask, other=0.0).to(tl.float32)
    piz = tl.load(H_ptr + hi + 11 * C, mask=mask, other=0.0).to(tl.float32)

    hj = j * 12 * C + cs
    xj00 = tl.load(H_ptr + hj + 0 * C, mask=mask, other=0.0).to(tl.float32)
    xj01 = tl.load(H_ptr + hj + 1 * C, mask=mask, other=0.0).to(tl.float32)
    xj02 = tl.load(H_ptr + hj + 2 * C, mask=mask, other=0.0).to(tl.float32)
    xj10 = tl.load(H_ptr + hj + 3 * C, mask=mask, other=0.0).to(tl.float32)
    xj11 = tl.load(H_ptr + hj + 4 * C, mask=mask, other=0.0).to(tl.float32)
    xj12 = tl.load(H_ptr + hj + 5 * C, mask=mask, other=0.0).to(tl.float32)
    xj20 = tl.load(H_ptr + hj + 6 * C, mask=mask, other=0.0).to(tl.float32)
    xj21 = tl.load(H_ptr + hj + 7 * C, mask=mask, other=0.0).to(tl.float32)
    xj22 = tl.load(H_ptr + hj + 8 * C, mask=mask, other=0.0).to(tl.float32)
    pjx = tl.load(H_ptr + hj + 9 * C, mask=mask, other=0.0).to(tl.float32)
    pjy = tl.load(H_ptr + hj + 10 * C, mask=mask, other=0.0).to(tl.float32)
    pjz = tl.load(H_ptr + hj + 11 * C, mask=mask, other=0.0).to(tl.float32)

    qix = xi00 * ux + xi01 * uy + xi02 * uz
    qiy = xi10 * ux + xi11 * uy + xi12 * uz
    qiz = xi20 * ux + xi21 * uy + xi22 * uz
    qjx = xj00 * ux + xj01 * uy + xj02 * uz
    qjy = xj10 * ux + xj11 * uy + xj12 * uz
    qjz = xj20 * ux + xj21 * uy + xj22 * uz

    wb = p * 8 * C + cs
    tl.store(DW_ptr + wb + 0 * C, da_x * qix + da_y * qiy + da_z * qiz, mask=mask)
    tl.store(DW_ptr + wb + 1 * C, da_x * qjx + da_y * qjy + da_z * qjz, mask=mask)
    tl.store(DW_ptr + wb + 2 * C, da_x * pix + da_y * piy + da_z * piz, mask=mask)
    tl.store(DW_ptr + wb + 3 * C, da_x * pjx + da_y * pjy + da_z * pjz, mask=mask)
    tl.store(DW_ptr + wb + 4 * C, -(db_x * qjx + db_y * qjy + db_z * qjz), mask=mask)
    tl.store(DW_ptr + wb + 5 * C, -(db_x * qix + db_y * qiy + db_z * qiz), mask=mask)
    tl.store(DW_ptr + wb + 6 * C, db_x * pjx + db_y * pjy + db_z * pjz, mask=mask)
    tl.store(DW_ptr + wb + 7 * C, db_x * pix + db_y * piy + db_z * piz, mask=mask)


@triton.jit
def _undir_pair_cf_v2_bwd_h_kernel(
    DQIJ_ptr,
    DQJI_ptr,
    W_ptr,
    EU_ptr,
    SRC_PTR,
    SRC_EID,
    DST_PTR,
    DST_EID,
    DH_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    C_FAST: tl.constexpr = False,
    NC_BLOCKS: tl.constexpr = 1,
):
    if C_FAST:
        pid = tl.program_id(0).to(tl.int64)
        node = pid // NC_BLOCKS
        c_blk = pid % NC_BLOCKS
    else:
        node = tl.program_id(0).to(tl.int64)
        c_blk = tl.program_id(1).to(tl.int64)
    cs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = cs < C

    dx00 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx01 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx02 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx10 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx11 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx12 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx20 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx21 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx22 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpx = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpy = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpz = tl.zeros([BLOCK_C], dtype=tl.float32)

    s_start = tl.load(SRC_PTR + node)
    s_stop = tl.load(SRC_PTR + node + 1)
    for k in range(s_start, s_stop):
        p = tl.load(SRC_EID + k).to(tl.int64)
        ux = tl.load(EU_ptr + p * 3 + 0).to(tl.float32)
        uy = tl.load(EU_ptr + p * 3 + 1).to(tl.float32)
        uz = tl.load(EU_ptr + p * 3 + 2).to(tl.float32)
        qb_out = p * 3
        da_x = tl.load(DQIJ_ptr + qb_out + 0).to(tl.float32)
        da_y = tl.load(DQIJ_ptr + qb_out + 1).to(tl.float32)
        da_z = tl.load(DQIJ_ptr + qb_out + 2).to(tl.float32)
        db_x = tl.load(DQJI_ptr + qb_out + 0).to(tl.float32)
        db_y = tl.load(DQJI_ptr + qb_out + 1).to(tl.float32)
        db_z = tl.load(DQJI_ptr + qb_out + 2).to(tl.float32)

        wb = p * 8 * C + cs
        qa0 = tl.load(W_ptr + wb + 0 * C, mask=mask, other=0.0).to(tl.float32)
        qa2 = tl.load(W_ptr + wb + 2 * C, mask=mask, other=0.0).to(tl.float32)
        qb1 = tl.load(W_ptr + wb + 5 * C, mask=mask, other=0.0).to(tl.float32)
        qb3 = tl.load(W_ptr + wb + 7 * C, mask=mask, other=0.0).to(tl.float32)

        gx = qa0 * da_x - qb1 * db_x
        gy = qa0 * da_y - qb1 * db_y
        gz = qa0 * da_z - qb1 * db_z
        dx00 += gx * ux
        dx01 += gx * uy
        dx02 += gx * uz
        dx10 += gy * ux
        dx11 += gy * uy
        dx12 += gy * uz
        dx20 += gz * ux
        dx21 += gz * uy
        dx22 += gz * uz
        dpx += qa2 * da_x + qb3 * db_x
        dpy += qa2 * da_y + qb3 * db_y
        dpz += qa2 * da_z + qb3 * db_z

    d_start = tl.load(DST_PTR + node)
    d_stop = tl.load(DST_PTR + node + 1)
    for k in range(d_start, d_stop):
        p = tl.load(DST_EID + k).to(tl.int64)
        ux = tl.load(EU_ptr + p * 3 + 0).to(tl.float32)
        uy = tl.load(EU_ptr + p * 3 + 1).to(tl.float32)
        uz = tl.load(EU_ptr + p * 3 + 2).to(tl.float32)
        qb_out = p * 3
        da_x = tl.load(DQIJ_ptr + qb_out + 0).to(tl.float32)
        da_y = tl.load(DQIJ_ptr + qb_out + 1).to(tl.float32)
        da_z = tl.load(DQIJ_ptr + qb_out + 2).to(tl.float32)
        db_x = tl.load(DQJI_ptr + qb_out + 0).to(tl.float32)
        db_y = tl.load(DQJI_ptr + qb_out + 1).to(tl.float32)
        db_z = tl.load(DQJI_ptr + qb_out + 2).to(tl.float32)

        wb = p * 8 * C + cs
        qa1 = tl.load(W_ptr + wb + 1 * C, mask=mask, other=0.0).to(tl.float32)
        qa3 = tl.load(W_ptr + wb + 3 * C, mask=mask, other=0.0).to(tl.float32)
        qb0 = tl.load(W_ptr + wb + 4 * C, mask=mask, other=0.0).to(tl.float32)
        qb2 = tl.load(W_ptr + wb + 6 * C, mask=mask, other=0.0).to(tl.float32)

        gx = qa1 * da_x - qb0 * db_x
        gy = qa1 * da_y - qb0 * db_y
        gz = qa1 * da_z - qb0 * db_z
        dx00 += gx * ux
        dx01 += gx * uy
        dx02 += gx * uz
        dx10 += gy * ux
        dx11 += gy * uy
        dx12 += gy * uz
        dx20 += gz * ux
        dx21 += gz * uy
        dx22 += gz * uz
        dpx += qa3 * da_x + qb2 * db_x
        dpy += qa3 * da_y + qb2 * db_y
        dpz += qa3 * da_z + qb2 * db_z

    hb_out = node * 12 * C + cs
    tl.store(DH_ptr + hb_out + 0 * C, dx00, mask=mask)
    tl.store(DH_ptr + hb_out + 1 * C, dx01, mask=mask)
    tl.store(DH_ptr + hb_out + 2 * C, dx02, mask=mask)
    tl.store(DH_ptr + hb_out + 3 * C, dx10, mask=mask)
    tl.store(DH_ptr + hb_out + 4 * C, dx11, mask=mask)
    tl.store(DH_ptr + hb_out + 5 * C, dx12, mask=mask)
    tl.store(DH_ptr + hb_out + 6 * C, dx20, mask=mask)
    tl.store(DH_ptr + hb_out + 7 * C, dx21, mask=mask)
    tl.store(DH_ptr + hb_out + 8 * C, dx22, mask=mask)
    tl.store(DH_ptr + hb_out + 9 * C, dpx, mask=mask)
    tl.store(DH_ptr + hb_out + 10 * C, dpy, mask=mask)
    tl.store(DH_ptr + hb_out + 11 * C, dpz, mask=mask)


class _CartesianUndirPairCFV2Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        H: torch.Tensor,
        W_cf: torch.Tensor,
        cf_i: torch.Tensor,
        cf_j: torch.Tensor,
        cf_u: torch.Tensor,
        csr: BidirectionalCSR,
    ):
        H_c = H.contiguous()
        c = H_c.shape[2]
        p = int(cf_i.numel())
        W_c = W_cf.reshape(p, 8, c).contiguous()
        i32 = cf_i.to(torch.int32).contiguous()
        j32 = cf_j.to(torch.int32).contiguous()
        eu_c = cf_u.contiguous()

        qij = torch.empty((p, 3), device=H_c.device, dtype=torch.float32)
        qji = torch.empty((p, 3), device=H_c.device, dtype=torch.float32)
        if p > 0:
            strict_fp32 = H_c.dtype == torch.float32 and not torch.backends.cuda.matmul.allow_tf32
            if is_sm89(H_c.device) and not strict_fp32:
                block_c = 256 if c >= 256 else (128 if c >= 128 else 64)
                warps = 8 if block_c == 256 else (4 if block_c == 128 else 2)
                _undir_pair_cf_v2_fwd_kernel[(p,)](
                    H_c, W_c, i32, j32, eu_c, qij, qji, C=c, BLOCK_C=block_c, num_warps=warps, num_stages=2
                )
            else:
                block_c = 128 if c >= 128 else 64
                warps = 4 if block_c == 128 else 2
                _undir_pair_cf_v2_fwd_kernel[(p,)](
                    H_c, W_c, i32, j32, eu_c, qij, qji, C=c, BLOCK_C=block_c, num_warps=warps
                )
        ctx.save_for_backward(H_c, W_c, i32, j32, eu_c)
        ctx.csr = csr
        return qij, qji

    @staticmethod
    def backward(ctx, dqij: torch.Tensor, dqji: torch.Tensor):
        H_c, W_c, i32, j32, eu_c = ctx.saved_tensors
        csr: BidirectionalCSR = ctx.csr
        n, _, c = H_c.shape
        p = csr.num_edges
        da = dqij.to(torch.float32).reshape(p, 3).contiguous()
        db = dqji.to(torch.float32).reshape(p, 3).contiguous()
        dH = torch.zeros_like(H_c)
        dW = torch.zeros_like(W_c)
        if p > 0:
            if is_sm89(H_c.device):
                bw_c = 256 if c >= 256 else (128 if c >= 128 else 64)
                bw_warps = 8 if bw_c == 256 else (4 if bw_c == 128 else 2)
                bw_nc = triton.cdiv(c, bw_c)
                _undir_pair_cf_v2_bwd_w_kernel[(p * bw_nc,)](
                    da,
                    db,
                    H_c,
                    i32,
                    j32,
                    eu_c,
                    dW,
                    C=c,
                    BLOCK_C=bw_c,
                    C_FAST=True,
                    NC_BLOCKS=bw_nc,
                    num_warps=bw_warps,
                    num_stages=2,
                )
                if n > 0:
                    bh_c = 128 if c >= 128 else 64
                    bh_warps = 4 if bh_c == 128 else 2
                    bh_nc = triton.cdiv(c, bh_c)
                    _undir_pair_cf_v2_bwd_h_kernel[(n * bh_nc,)](
                        da,
                        db,
                        W_c,
                        eu_c,
                        csr.src_ptr,
                        csr.src_edge_id,
                        csr.dst_ptr,
                        csr.dst_edge_id,
                        dH,
                        C=c,
                        BLOCK_C=bh_c,
                        C_FAST=True,
                        NC_BLOCKS=bh_nc,
                        num_warps=bh_warps,
                        num_stages=2,
                    )
            else:
                block_c = 64
                _undir_pair_cf_v2_bwd_w_kernel[(p, triton.cdiv(c, block_c))](
                    da, db, H_c, i32, j32, eu_c, dW, C=c, BLOCK_C=block_c, num_warps=2
                )
                if n > 0:
                    _undir_pair_cf_v2_bwd_h_kernel[(n, triton.cdiv(c, block_c))](
                        da, db, W_c, eu_c, csr.src_ptr, csr.src_edge_id, csr.dst_ptr, csr.dst_edge_id, dH, C=c, BLOCK_C=block_c, num_warps=2
                    )
        return dH, dW.reshape(p, 8 * c), None, None, None, None


def cartesian_undir_pair_cf_v2(
    H: torch.Tensor,
    W_cf: torch.Tensor,
    cf_i: torch.Tensor,
    cf_j: torch.Tensor,
    cf_u: torch.Tensor,
    csr: BidirectionalCSR,
) -> tuple[torch.Tensor, torch.Tensor]:
    if H.is_cuda and H.dtype in (torch.float32, torch.bfloat16, torch.float16):
        return _CartesianUndirPairCFV2Fn.apply(H, W_cf, cf_i, cf_j, cf_u, csr)
    return _cartesian_undir_pair_cf_v2_eager(H, W_cf, cf_i, cf_j, cf_u)


def _cartesian_undir_pair_cf_v2_eager(
    H: torch.Tensor, W_cf: torch.Tensor, cf_i: torch.Tensor, cf_j: torch.Tensor, cf_u: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    c = H.shape[2]
    p = int(cf_i.numel())
    if p == 0:
        z = H.new_empty((0, 3), dtype=torch.float32)
        return z, z
    Hf = H.float()
    Wf = W_cf.float().reshape(p, 8, c)
    u = cf_u.float()

    Xi = Hf[cf_i, :9, :].permute(0, 2, 1).reshape(p, c, 3, 3)
    Xj = Hf[cf_j, :9, :].permute(0, 2, 1).reshape(p, c, 3, 3)
    pi = Hf[cf_i, 9:12, :].permute(0, 2, 1)
    pj = Hf[cf_j, 9:12, :].permute(0, 2, 1)
    qi = torch.matmul(Xi, u[:, None, :, None]).squeeze(-1)
    qj = torch.matmul(Xj, u[:, None, :, None]).squeeze(-1)

    qij = (Wf[:, 0, :, None] * qi + Wf[:, 1, :, None] * qj + Wf[:, 2, :, None] * pi + Wf[:, 3, :, None] * pj).sum(dim=1)
    qji = (-Wf[:, 4, :, None] * qj - Wf[:, 5, :, None] * qi + Wf[:, 6, :, None] * pj + Wf[:, 7, :, None] * pi).sum(dim=1)
    return qij, qji


# ==============================================================================
# KERNEL 7: ZERO-ATOMIC CSR EDGE CONDITIONING + ENDPOINT TRACE CONCATENATION
# Eliminates 2x (E, C) gathers + torch.cat in forward and 2x BF16 atomicAdd
# indexing_backward_kernel storms per message layer in backward!
# ==============================================================================


@triton.jit
def _csr_cat_edge_traces_fwd_kernel(
    EC_ptr,
    TR_ptr,
    SRC_ptr,
    DST_ptr,
    OUT_ptr,
    D_COND: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    a = tl.load(SRC_ptr + e).to(tl.int64)
    b = tl.load(DST_ptr + e).to(tl.int64)
    d_tot = D_COND + 2 * C
    out_base = e * d_tot
    ec_base = e * D_COND
    ta_base = a * C
    tb_base = b * C

    for col0 in range(0, D_COND, BLOCK):
        cols = col0 + tl.arange(0, BLOCK).to(tl.int64)
        m = cols < D_COND
        val = tl.load(EC_ptr + ec_base + cols, mask=m, other=0.0)
        tl.store(OUT_ptr + out_base + cols, val, mask=m)

    for c0 in range(0, C, BLOCK):
        cs = c0 + tl.arange(0, BLOCK).to(tl.int64)
        m = cs < C
        va = tl.load(TR_ptr + ta_base + cs, mask=m, other=0.0)
        vb = tl.load(TR_ptr + tb_base + cs, mask=m, other=0.0)
        tl.store(OUT_ptr + out_base + D_COND + cs, va, mask=m)
        tl.store(OUT_ptr + out_base + D_COND + C + cs, vb, mask=m)


@triton.jit
def _csr_cat_edge_traces_bwd_kernel(
    GOUT_ptr,
    GOUT_STRIDE0,
    SRC_PTR,
    SRC_EID,
    DST_PTR,
    DST_EID,
    DTR_ptr,
    D_COND: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NC_BLOCKS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    node = pid // NC_BLOCKS
    c_blk = pid % NC_BLOCKS
    cs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = cs < C
    stride0 = GOUT_STRIDE0.to(tl.int64)

    acc = tl.zeros([BLOCK_C], dtype=tl.float32)

    s_start = tl.load(SRC_PTR + node)
    s_stop = tl.load(SRC_PTR + node + 1)
    for k in range(s_start, s_stop):
        e = tl.load(SRC_EID + k).to(tl.int64)
        acc += tl.load(GOUT_ptr + e * stride0 + D_COND + cs, mask=mask, other=0.0).to(tl.float32)

    d_start = tl.load(DST_PTR + node)
    d_stop = tl.load(DST_PTR + node + 1)
    for k in range(d_start, d_stop):
        e = tl.load(DST_EID + k).to(tl.int64)
        acc += tl.load(GOUT_ptr + e * stride0 + D_COND + C + cs, mask=mask, other=0.0).to(tl.float32)

    tl.store(DTR_ptr + node * C + cs, acc, mask=mask)


class _CSRCatEdgeTracesFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        edge_cond: torch.Tensor,
        tr_node: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        csr: BidirectionalCSR,
    ):
        ec_c = edge_cond.contiguous()
        tr_c = tr_node.contiguous()
        src32 = src.to(torch.int32).contiguous()
        dst32 = dst.to(torch.int32).contiguous()
        e, d_cond = ec_c.shape
        n, c = tr_c.shape
        out_dtype = torch.promote_types(ec_c.dtype, tr_c.dtype)
        out = torch.empty((e, d_cond + 2 * c), device=ec_c.device, dtype=out_dtype)
        if e > 0:
            block = 128
            _csr_cat_edge_traces_fwd_kernel[(e,)](
                ec_c, tr_c, src32, dst32, out, D_COND=d_cond, C=c, BLOCK=block, num_warps=4
            )
        ctx.csr = csr
        ctx.n = n
        ctx.d_cond = d_cond
        ctx.c = c
        ctx.ec_dtype = ec_c.dtype
        ctx.tr_dtype = tr_c.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        csr: BidirectionalCSR = ctx.csr
        d_cond = ctx.d_cond
        c = ctx.c
        n = ctx.n
        g_c = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()

        d_ec = None
        if ctx.needs_input_grad[0]:
            d_ec = g_c[:, :d_cond].to(ctx.ec_dtype)

        d_tr = None
        if ctx.needs_input_grad[1]:
            d_tr = torch.zeros((n, c), device=g_c.device, dtype=ctx.tr_dtype)
            if csr.num_edges > 0 and n > 0:
                block_c = 128 if c >= 128 else 64
                warps = 4 if block_c == 128 else 2
                nc_blocks = triton.cdiv(c, block_c)
                _csr_cat_edge_traces_bwd_kernel[(n * nc_blocks,)](
                    g_c,
                    g_c.stride(0),
                    csr.src_ptr,
                    csr.src_edge_id,
                    csr.dst_ptr,
                    csr.dst_edge_id,
                    d_tr,
                    D_COND=d_cond,
                    C=c,
                    BLOCK_C=block_c,
                    NC_BLOCKS=nc_blocks,
                    num_warps=warps,
                    num_stages=2,
                )
        return d_ec, d_tr, None, None, None


def csr_cat_edge_traces(
    edge_cond: torch.Tensor,
    tr_node: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    csr: BidirectionalCSR,
) -> torch.Tensor:
    if (
        edge_cond.is_cuda
        and edge_cond.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and tr_node.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _CSRCatEdgeTracesFn.apply(edge_cond, tr_node, src, dst, csr)
    return torch.cat((edge_cond, tr_node[src], tr_node[dst]), dim=-1)


# ==============================================================================
# KERNEL 8: ZERO-ATOMIC CSR PAIR NODE-FEATURE GATHER (e.g. z_emb[src], z_emb[dst])
# ==============================================================================


@triton.jit
def _csr_pair_feat_bwd_kernel(
    GSRC_ptr,
    GSRC_STRIDE0,
    GDST_ptr,
    GDST_STRIDE0,
    SRC_PTR,
    SRC_EID,
    DST_PTR,
    DST_EID,
    DX_ptr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NC_BLOCKS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    node = pid // NC_BLOCKS
    d_blk = pid % NC_BLOCKS
    ds = d_blk * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask = ds < D
    s_stride = GSRC_STRIDE0.to(tl.int64)
    d_stride = GDST_STRIDE0.to(tl.int64)

    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    s_start = tl.load(SRC_PTR + node)
    s_stop = tl.load(SRC_PTR + node + 1)
    for k in range(s_start, s_stop):
        e = tl.load(SRC_EID + k).to(tl.int64)
        acc += tl.load(GSRC_ptr + e * s_stride + ds, mask=mask, other=0.0).to(tl.float32)

    d_start = tl.load(DST_PTR + node)
    d_stop = tl.load(DST_PTR + node + 1)
    for k in range(d_start, d_stop):
        e = tl.load(DST_EID + k).to(tl.int64)
        acc += tl.load(GDST_ptr + e * d_stride + ds, mask=mask, other=0.0).to(tl.float32)

    tl.store(DX_ptr + node * D + ds, acc, mask=mask)


class _CSRPairFeatureGatherFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, csr: BidirectionalCSR):
        ctx.csr = csr
        ctx.n = x.shape[0]
        ctx.d = x.shape[1]
        ctx.x_dtype = x.dtype
        return x.index_select(0, src), x.index_select(0, dst)

    @staticmethod
    def backward(ctx, grad_src: torch.Tensor, grad_dst: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        csr: BidirectionalCSR = ctx.csr
        n = ctx.n
        d = ctx.d
        gs = grad_src if grad_src.stride(-1) == 1 else grad_src.contiguous()
        gd = grad_dst if grad_dst.stride(-1) == 1 else grad_dst.contiguous()
        dx = torch.zeros((n, d), device=gs.device, dtype=ctx.x_dtype)
        if csr.num_edges > 0 and n > 0:
            block_d = 128 if d >= 128 else 64
            warps = 4 if block_d == 128 else 2
            nc_blocks = triton.cdiv(d, block_d)
            _csr_pair_feat_bwd_kernel[(n * nc_blocks,)](
                gs,
                gs.stride(0),
                gd,
                gd.stride(0),
                csr.src_ptr,
                csr.src_edge_id,
                csr.dst_ptr,
                csr.dst_edge_id,
                dx,
                D=d,
                BLOCK_D=block_d,
                NC_BLOCKS=nc_blocks,
                num_warps=warps,
                num_stages=2,
            )
        return dx, None, None, None


def csr_pair_feature_gather(
    x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, csr: BidirectionalCSR
) -> tuple[torch.Tensor, torch.Tensor]:
    e = int(src.numel())
    if e == 0:
        empty = x.new_empty((0, x.shape[1]))
        return empty, empty
    if (
        torch.is_grad_enabled()
        and x.requires_grad
        and x.is_cuda
        and x.dtype in (torch.float32, torch.bfloat16)
        and csr.num_edges == e
    ):
        return _CSRPairFeatureGatherFn.apply(x, src, dst, csr)
    return x.index_select(0, src), x.index_select(0, dst)


# ==============================================================================
# KERNEL 9: ZERO-COPY PARITY-SPLIT PAIR BLOCK CONTRACTION V2
# Accepts (w_sym: (P, 5*C) strided, w_asym: (2*P, 7*C)) directly without
# allocating or copying a (P, 19*C) concatenated weight tensor!
# ==============================================================================


@triton.jit
def _undir_pair_block_v2_split_fwd_kernel(
    H_ptr,
    WSYM_ptr,
    WSYM_STRIDE0,
    WASYM_ptr,
    P_COUNT,
    I_ptr,
    J_ptr,
    EU_ptr,
    B_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    p = tl.program_id(0).to(tl.int64)
    p_tot = P_COUNT.to(tl.int64)
    ws_stride = WSYM_STRIDE0.to(tl.int64)
    i = tl.load(I_ptr + p).to(tl.int64)
    j = tl.load(J_ptr + p).to(tl.int64)
    ux = tl.load(EU_ptr + p * 3 + 0).to(tl.float32)
    uy = tl.load(EU_ptr + p * 3 + 1).to(tl.float32)
    uz = tl.load(EU_ptr + p * 3 + 2).to(tl.float32)

    b00 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b01 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b02 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b10 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b11 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b12 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b20 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b21 = tl.zeros([BLOCK_C], dtype=tl.float32)
    b22 = tl.zeros([BLOCK_C], dtype=tl.float32)

    for c_start in range(0, C, BLOCK_C):
        cs = c_start + tl.arange(0, BLOCK_C).to(tl.int64)
        mask = cs < C

        hi = i * 12 * C + cs
        xi00 = tl.load(H_ptr + hi + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xi01 = tl.load(H_ptr + hi + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xi02 = tl.load(H_ptr + hi + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xi10 = tl.load(H_ptr + hi + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xi11 = tl.load(H_ptr + hi + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xi12 = tl.load(H_ptr + hi + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xi20 = tl.load(H_ptr + hi + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xi21 = tl.load(H_ptr + hi + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xi22 = tl.load(H_ptr + hi + 8 * C, mask=mask, other=0.0).to(tl.float32)
        pix = tl.load(H_ptr + hi + 9 * C, mask=mask, other=0.0).to(tl.float32)
        piy = tl.load(H_ptr + hi + 10 * C, mask=mask, other=0.0).to(tl.float32)
        piz = tl.load(H_ptr + hi + 11 * C, mask=mask, other=0.0).to(tl.float32)

        hj = j * 12 * C + cs
        xj00 = tl.load(H_ptr + hj + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xj01 = tl.load(H_ptr + hj + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xj02 = tl.load(H_ptr + hj + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xj10 = tl.load(H_ptr + hj + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xj11 = tl.load(H_ptr + hj + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xj12 = tl.load(H_ptr + hj + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xj20 = tl.load(H_ptr + hj + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xj21 = tl.load(H_ptr + hj + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xj22 = tl.load(H_ptr + hj + 8 * C, mask=mask, other=0.0).to(tl.float32)
        pjx = tl.load(H_ptr + hj + 9 * C, mask=mask, other=0.0).to(tl.float32)
        pjy = tl.load(H_ptr + hj + 10 * C, mask=mask, other=0.0).to(tl.float32)
        pjz = tl.load(H_ptr + hj + 11 * C, mask=mask, other=0.0).to(tl.float32)

        ws_base = p * ws_stride + cs
        ws0 = 0.5 * tl.load(WSYM_ptr + ws_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        ws1 = 0.5 * tl.load(WSYM_ptr + ws_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        ws2 = tl.load(WSYM_ptr + ws_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        ws3 = tl.load(WSYM_ptr + ws_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
        ws4 = tl.load(WSYM_ptr + ws_base + 4 * C, mask=mask, other=0.0).to(tl.float32)

        wa_base = p * 7 * C + cs
        wa0 = tl.load(WASYM_ptr + wa_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        wa1 = tl.load(WASYM_ptr + wa_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        wa2 = tl.load(WASYM_ptr + wa_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        wa3 = tl.load(WASYM_ptr + wa_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
        wa4 = tl.load(WASYM_ptr + wa_base + 4 * C, mask=mask, other=0.0).to(tl.float32)
        wa5 = tl.load(WASYM_ptr + wa_base + 5 * C, mask=mask, other=0.0).to(tl.float32)
        wa6 = tl.load(WASYM_ptr + wa_base + 6 * C, mask=mask, other=0.0).to(tl.float32)

        wb_base = (p_tot + p) * 7 * C + cs
        wb0 = tl.load(WASYM_ptr + wb_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        wb1 = tl.load(WASYM_ptr + wb_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        wb2 = tl.load(WASYM_ptr + wb_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        wb3 = tl.load(WASYM_ptr + wb_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
        wb4 = tl.load(WASYM_ptr + wb_base + 4 * C, mask=mask, other=0.0).to(tl.float32)
        wb5 = tl.load(WASYM_ptr + wb_base + 5 * C, mask=mask, other=0.0).to(tl.float32)
        wb6 = tl.load(WASYM_ptr + wb_base + 6 * C, mask=mask, other=0.0).to(tl.float32)

        mij00 = xi00 * xj00 + xi01 * xj10 + xi02 * xj20
        mij01 = xi00 * xj01 + xi01 * xj11 + xi02 * xj21
        mij02 = xi00 * xj02 + xi01 * xj12 + xi02 * xj22
        mij10 = xi10 * xj00 + xi11 * xj10 + xi12 * xj20
        mij11 = xi10 * xj01 + xi11 * xj11 + xi12 * xj21
        mij12 = xi10 * xj02 + xi11 * xj12 + xi12 * xj22
        mij20 = xi20 * xj00 + xi21 * xj10 + xi22 * xj20
        mij21 = xi20 * xj01 + xi21 * xj11 + xi22 * xj21
        mij22 = xi20 * xj02 + xi21 * xj12 + xi22 * xj22

        mji00 = xj00 * xi00 + xj01 * xi10 + xj02 * xi20
        mji01 = xj00 * xi01 + xj01 * xi11 + xj02 * xi21
        mji02 = xj00 * xi02 + xj01 * xi12 + xj02 * xi22
        mji10 = xj10 * xi00 + xj11 * xi10 + xj12 * xi20
        mji11 = xj10 * xi01 + xj11 * xi11 + xj12 * xi21
        mji12 = xj10 * xi02 + xj11 * xi12 + xj12 * xi22
        mji20 = xj20 * xi00 + xj21 * xi10 + xj22 * xi20
        mji21 = xj20 * xi01 + xj21 * xi11 + xj22 * xi21
        mji22 = xj20 * xi02 + xj21 * xi12 + xj22 * xi22

        qix = xi00 * ux + xi01 * uy + xi02 * uz
        qiy = xi10 * ux + xi11 * uy + xi12 * uz
        qiz = xi20 * ux + xi21 * uy + xi22 * uz
        qjx = xj00 * ux + xj01 * uy + xj02 * uz
        qjy = xj10 * ux + xj11 * uy + xj12 * uz
        qjz = xj20 * ux + xj21 * uy + xj22 * uz

        lux = wa2 * qix + wb3 * qjx + wa4 * pix - wb5 * pjx
        luy = wa2 * qiy + wb3 * qjy + wa4 * piy - wb5 * pjy
        luz = wa2 * qiz + wb3 * qjz + wa4 * piz - wb5 * pjz

        rux = wa3 * qix + wb2 * qjx + wa5 * pix - wb4 * pjx
        ruy = wa3 * qiy + wb2 * qjy + wa5 * piy - wb4 * pjy
        ruz = wa3 * qiz + wb2 * qjz + wa5 * piz - wb4 * pjz

        lqjx = ws2 * qix + wa6 * pix
        lqjy = ws2 * qiy + wa6 * piy
        lqjz = ws2 * qiz + wa6 * piz

        lpjx = ws3 * pix - wb6 * qix
        lpjy = ws3 * piy - wb6 * qiy
        lpjz = ws3 * piz - wb6 * qiz

        b00 += (wa0 + wa1) * xi00 + (wb0 + wb1) * xj00 + ws0 * (mij00 + mji00) + ws1 * (mji00 + mij00) + lux * ux + ux * rux + lqjx * qjx + lpjx * pjx + ws4 * pjx * pix
        b01 += wa0 * xi01 + wa1 * xi10 + wb1 * xj01 + wb0 * xj10 + ws0 * (mij01 + mji10) + ws1 * (mji01 + mij10) + lux * uy + ux * ruy + lqjx * qjy + lpjx * pjy + ws4 * pjx * piy
        b02 += wa0 * xi02 + wa1 * xi20 + wb1 * xj02 + wb0 * xj20 + ws0 * (mij02 + mji20) + ws1 * (mji02 + mij20) + lux * uz + ux * ruz + lqjx * qjz + lpjx * pjz + ws4 * pjx * piz

        b10 += wa0 * xi10 + wa1 * xi01 + wb1 * xj10 + wb0 * xj01 + ws0 * (mij10 + mji01) + ws1 * (mji10 + mij01) + luy * ux + uy * rux + lqjy * qjx + lpjy * pjx + ws4 * pjy * pix
        b11 += (wa0 + wa1) * xi11 + (wb0 + wb1) * xj11 + ws0 * (mij11 + mji11) + ws1 * (mji11 + mij11) + luy * uy + uy * ruy + lqjy * qjy + lpjy * pjy + ws4 * pjy * piy
        b12 += wa0 * xi12 + wa1 * xi21 + wb1 * xj12 + wb0 * xj21 + ws0 * (mij12 + mji21) + ws1 * (mji12 + mij21) + luy * uz + uy * ruz + lqjy * qjz + lpjy * pjz + ws4 * pjy * piz

        b20 += wa0 * xi20 + wa1 * xi02 + wb1 * xj20 + wb0 * xj02 + ws0 * (mij20 + mji02) + ws1 * (mji20 + mij02) + luz * ux + uz * rux + lqjz * qjx + lpjz * pjx + ws4 * pjz * pix
        b21 += wa0 * xi21 + wa1 * xi12 + wb1 * xj21 + wb0 * xj12 + ws0 * (mij21 + mji12) + ws1 * (mji21 + mij12) + luz * uy + uz * ruy + lqjz * qjy + lpjz * pjy + ws4 * pjz * piy
        b22 += (wa0 + wa1) * xi22 + (wb0 + wb1) * xj22 + ws0 * (mij22 + mji22) + ws1 * (mji22 + mij22) + luz * uz + uz * ruz + lqjz * qjz + lpjz * pjz + ws4 * pjz * piz

    bb = p * 9
    tl.store(B_ptr + bb + 0, tl.sum(b00, axis=0))
    tl.store(B_ptr + bb + 1, tl.sum(b01, axis=0))
    tl.store(B_ptr + bb + 2, tl.sum(b02, axis=0))
    tl.store(B_ptr + bb + 3, tl.sum(b10, axis=0))
    tl.store(B_ptr + bb + 4, tl.sum(b11, axis=0))
    tl.store(B_ptr + bb + 5, tl.sum(b12, axis=0))
    tl.store(B_ptr + bb + 6, tl.sum(b20, axis=0))
    tl.store(B_ptr + bb + 7, tl.sum(b21, axis=0))
    tl.store(B_ptr + bb + 8, tl.sum(b22, axis=0))


@triton.jit
def _undir_pair_block_v2_split_bwd_w_kernel(
    DB_ptr,
    H_ptr,
    I_ptr,
    J_ptr,
    EU_ptr,
    DWSYM_ptr,
    DWASYM_ptr,
    P_COUNT,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    C_FAST: tl.constexpr = False,
    NC_BLOCKS: tl.constexpr = 1,
):
    if C_FAST:
        pid = tl.program_id(0).to(tl.int64)
        p = pid // NC_BLOCKS
        c_blk = pid % NC_BLOCKS
    else:
        p = tl.program_id(0).to(tl.int64)
        c_blk = tl.program_id(1).to(tl.int64)
    cs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = cs < C
    p_tot = P_COUNT.to(tl.int64)

    i = tl.load(I_ptr + p).to(tl.int64)
    j = tl.load(J_ptr + p).to(tl.int64)
    ux = tl.load(EU_ptr + p * 3 + 0).to(tl.float32)
    uy = tl.load(EU_ptr + p * 3 + 1).to(tl.float32)
    uz = tl.load(EU_ptr + p * 3 + 2).to(tl.float32)

    bb = p * 9
    db00 = tl.load(DB_ptr + bb + 0).to(tl.float32)
    db01 = tl.load(DB_ptr + bb + 1).to(tl.float32)
    db02 = tl.load(DB_ptr + bb + 2).to(tl.float32)
    db10 = tl.load(DB_ptr + bb + 3).to(tl.float32)
    db11 = tl.load(DB_ptr + bb + 4).to(tl.float32)
    db12 = tl.load(DB_ptr + bb + 5).to(tl.float32)
    db20 = tl.load(DB_ptr + bb + 6).to(tl.float32)
    db21 = tl.load(DB_ptr + bb + 7).to(tl.float32)
    db22 = tl.load(DB_ptr + bb + 8).to(tl.float32)

    hi = i * 12 * C + cs
    xi00 = tl.load(H_ptr + hi + 0 * C, mask=mask, other=0.0).to(tl.float32)
    xi01 = tl.load(H_ptr + hi + 1 * C, mask=mask, other=0.0).to(tl.float32)
    xi02 = tl.load(H_ptr + hi + 2 * C, mask=mask, other=0.0).to(tl.float32)
    xi10 = tl.load(H_ptr + hi + 3 * C, mask=mask, other=0.0).to(tl.float32)
    xi11 = tl.load(H_ptr + hi + 4 * C, mask=mask, other=0.0).to(tl.float32)
    xi12 = tl.load(H_ptr + hi + 5 * C, mask=mask, other=0.0).to(tl.float32)
    xi20 = tl.load(H_ptr + hi + 6 * C, mask=mask, other=0.0).to(tl.float32)
    xi21 = tl.load(H_ptr + hi + 7 * C, mask=mask, other=0.0).to(tl.float32)
    xi22 = tl.load(H_ptr + hi + 8 * C, mask=mask, other=0.0).to(tl.float32)
    pix = tl.load(H_ptr + hi + 9 * C, mask=mask, other=0.0).to(tl.float32)
    piy = tl.load(H_ptr + hi + 10 * C, mask=mask, other=0.0).to(tl.float32)
    piz = tl.load(H_ptr + hi + 11 * C, mask=mask, other=0.0).to(tl.float32)

    hj = j * 12 * C + cs
    xj00 = tl.load(H_ptr + hj + 0 * C, mask=mask, other=0.0).to(tl.float32)
    xj01 = tl.load(H_ptr + hj + 1 * C, mask=mask, other=0.0).to(tl.float32)
    xj02 = tl.load(H_ptr + hj + 2 * C, mask=mask, other=0.0).to(tl.float32)
    xj10 = tl.load(H_ptr + hj + 3 * C, mask=mask, other=0.0).to(tl.float32)
    xj11 = tl.load(H_ptr + hj + 4 * C, mask=mask, other=0.0).to(tl.float32)
    xj12 = tl.load(H_ptr + hj + 5 * C, mask=mask, other=0.0).to(tl.float32)
    xj20 = tl.load(H_ptr + hj + 6 * C, mask=mask, other=0.0).to(tl.float32)
    xj21 = tl.load(H_ptr + hj + 7 * C, mask=mask, other=0.0).to(tl.float32)
    xj22 = tl.load(H_ptr + hj + 8 * C, mask=mask, other=0.0).to(tl.float32)
    pjx = tl.load(H_ptr + hj + 9 * C, mask=mask, other=0.0).to(tl.float32)
    pjy = tl.load(H_ptr + hj + 10 * C, mask=mask, other=0.0).to(tl.float32)
    pjz = tl.load(H_ptr + hj + 11 * C, mask=mask, other=0.0).to(tl.float32)

    mij00 = xi00 * xj00 + xi01 * xj10 + xi02 * xj20
    mij01 = xi00 * xj01 + xi01 * xj11 + xi02 * xj21
    mij02 = xi00 * xj02 + xi01 * xj12 + xi02 * xj22
    mij10 = xi10 * xj00 + xi11 * xj10 + xi12 * xj20
    mij11 = xi10 * xj01 + xi11 * xj11 + xi12 * xj21
    mij12 = xi10 * xj02 + xi11 * xj12 + xi12 * xj22
    mij20 = xi20 * xj00 + xi21 * xj10 + xi22 * xj20
    mij21 = xi20 * xj01 + xi21 * xj11 + xi22 * xj21
    mij22 = xi20 * xj02 + xi21 * xj12 + xi22 * xj22

    mji00 = xj00 * xi00 + xj01 * xi10 + xj02 * xi20
    mji01 = xj00 * xi01 + xj01 * xi11 + xj02 * xi21
    mji02 = xj00 * xi02 + xj01 * xi12 + xj02 * xi22
    mji10 = xj10 * xi00 + xj11 * xi10 + xj12 * xi20
    mji11 = xj10 * xi01 + xj11 * xi11 + xj12 * xi21
    mji12 = xj10 * xi02 + xj11 * xi12 + xj12 * xi22
    mji20 = xj20 * xi00 + xj21 * xi10 + xj22 * xi20
    mji21 = xj20 * xi01 + xj21 * xi11 + xj22 * xi21
    mji22 = xj20 * xi02 + xj21 * xi12 + xj22 * xi22

    qix = xi00 * ux + xi01 * uy + xi02 * uz
    qiy = xi10 * ux + xi11 * uy + xi12 * uz
    qiz = xi20 * ux + xi21 * uy + xi22 * uz
    qjx = xj00 * ux + xj01 * uy + xj02 * uz
    qjy = xj10 * ux + xj11 * uy + xj12 * uz
    qjz = xj20 * ux + xj21 * uy + xj22 * uz

    dbu_x = db00 * ux + db01 * uy + db02 * uz
    dbu_y = db10 * ux + db11 * uy + db12 * uz
    dbu_z = db20 * ux + db21 * uy + db22 * uz

    dbtu_x = db00 * ux + db10 * uy + db20 * uz
    dbtu_y = db01 * ux + db11 * uy + db21 * uz
    dbtu_z = db02 * ux + db12 * uy + db22 * uz

    dbqj_x = db00 * qjx + db01 * qjy + db02 * qjz
    dbqj_y = db10 * qjx + db11 * qjy + db12 * qjz
    dbqj_z = db20 * qjx + db21 * qjy + db22 * qjz

    dbpj_x = db00 * pjx + db01 * pjy + db02 * pjz
    dbpj_y = db10 * pjx + db11 * pjy + db12 * pjz
    dbpj_z = db20 * pjx + db21 * pjy + db22 * pjz

    dbtpj_x = db00 * pjx + db10 * pjy + db20 * pjz
    dbtpj_y = db01 * pjx + db11 * pjy + db21 * pjz
    dbtpj_z = db02 * pjx + db12 * pjy + db22 * pjz

    dws0 = 0.5 * (
        db00 * (mij00 + mji00) + db01 * (mij01 + mji10) + db02 * (mij02 + mji20)
        + db10 * (mij10 + mji01) + db11 * (mij11 + mji11) + db12 * (mij12 + mji21)
        + db20 * (mij20 + mji02) + db21 * (mij21 + mji12) + db22 * (mij22 + mji22)
    )
    dws1 = 0.5 * (
        db00 * (mji00 + mij00) + db01 * (mji01 + mij10) + db02 * (mji02 + mij20)
        + db10 * (mji10 + mij01) + db11 * (mji11 + mij11) + db12 * (mji12 + mij21)
        + db20 * (mji20 + mij02) + db21 * (mji21 + mij12) + db22 * (mji22 + mij22)
    )
    dws2 = qix * dbqj_x + qiy * dbqj_y + qiz * dbqj_z
    dws3 = pix * dbpj_x + piy * dbpj_y + piz * dbpj_z
    dws4 = pix * dbtpj_x + piy * dbtpj_y + piz * dbtpj_z

    dwa0 = db00 * xi00 + db01 * xi01 + db02 * xi02 + db10 * xi10 + db11 * xi11 + db12 * xi12 + db20 * xi20 + db21 * xi21 + db22 * xi22
    dwa1 = db00 * xi00 + db01 * xi10 + db02 * xi20 + db10 * xi01 + db11 * xi11 + db12 * xi21 + db20 * xi02 + db21 * xi12 + db22 * xi22
    dwa2 = qix * dbu_x + qiy * dbu_y + qiz * dbu_z
    dwa3 = qix * dbtu_x + qiy * dbtu_y + qiz * dbtu_z
    dwa4 = pix * dbu_x + piy * dbu_y + piz * dbu_z
    dwa5 = pix * dbtu_x + piy * dbtu_y + piz * dbtu_z
    dwa6 = pix * dbqj_x + piy * dbqj_y + piz * dbqj_z

    dwb0 = db00 * xj00 + db01 * xj10 + db02 * xj20 + db10 * xj01 + db11 * xj11 + db12 * xj21 + db20 * xj02 + db21 * xj12 + db22 * xj22
    dwb1 = db00 * xj00 + db01 * xj01 + db02 * xj02 + db10 * xj10 + db11 * xj11 + db12 * xj12 + db20 * xj20 + db21 * xj21 + db22 * xj22
    dwb2 = qjx * dbtu_x + qjy * dbtu_y + qjz * dbtu_z
    dwb3 = qjx * dbu_x + qjy * dbu_y + qjz * dbu_z
    dwb4 = -(pjx * dbtu_x + pjy * dbtu_y + pjz * dbtu_z)
    dwb5 = -(pjx * dbu_x + pjy * dbu_y + pjz * dbu_z)
    dwb6 = -(qix * dbpj_x + qiy * dbpj_y + qiz * dbpj_z)

    ws_out = p * 5 * C + cs
    tl.store(DWSYM_ptr + ws_out + 0 * C, dws0, mask=mask)
    tl.store(DWSYM_ptr + ws_out + 1 * C, dws1, mask=mask)
    tl.store(DWSYM_ptr + ws_out + 2 * C, dws2, mask=mask)
    tl.store(DWSYM_ptr + ws_out + 3 * C, dws3, mask=mask)
    tl.store(DWSYM_ptr + ws_out + 4 * C, dws4, mask=mask)

    wa_out = p * 7 * C + cs
    tl.store(DWASYM_ptr + wa_out + 0 * C, dwa0, mask=mask)
    tl.store(DWASYM_ptr + wa_out + 1 * C, dwa1, mask=mask)
    tl.store(DWASYM_ptr + wa_out + 2 * C, dwa2, mask=mask)
    tl.store(DWASYM_ptr + wa_out + 3 * C, dwa3, mask=mask)
    tl.store(DWASYM_ptr + wa_out + 4 * C, dwa4, mask=mask)
    tl.store(DWASYM_ptr + wa_out + 5 * C, dwa5, mask=mask)
    tl.store(DWASYM_ptr + wa_out + 6 * C, dwa6, mask=mask)

    wb_out = (p_tot + p) * 7 * C + cs
    tl.store(DWASYM_ptr + wb_out + 0 * C, dwb0, mask=mask)
    tl.store(DWASYM_ptr + wb_out + 1 * C, dwb1, mask=mask)
    tl.store(DWASYM_ptr + wb_out + 2 * C, dwb2, mask=mask)
    tl.store(DWASYM_ptr + wb_out + 3 * C, dwb3, mask=mask)
    tl.store(DWASYM_ptr + wb_out + 4 * C, dwb4, mask=mask)
    tl.store(DWASYM_ptr + wb_out + 5 * C, dwb5, mask=mask)
    tl.store(DWASYM_ptr + wb_out + 6 * C, dwb6, mask=mask)


@triton.jit
def _undir_pair_block_v2_split_bwd_h_kernel(
    DB_ptr,
    H_ptr,
    WSYM_ptr,
    WSYM_STRIDE0,
    WASYM_ptr,
    P_COUNT,
    EU_ptr,
    SRC_PTR,
    SRC_EID,
    SRC_DST,
    DST_PTR,
    DST_EID,
    DST_SRC,
    DH_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    C_FAST: tl.constexpr = False,
    NC_BLOCKS: tl.constexpr = 1,
):
    if C_FAST:
        pid = tl.program_id(0).to(tl.int64)
        node = pid // NC_BLOCKS
        c_blk = pid % NC_BLOCKS
    else:
        node = tl.program_id(0).to(tl.int64)
        c_blk = tl.program_id(1).to(tl.int64)
    cs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = cs < C
    p_tot = P_COUNT.to(tl.int64)
    ws_stride = WSYM_STRIDE0.to(tl.int64)

    dx00 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx01 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx02 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx10 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx11 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx12 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx20 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx21 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dx22 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpx = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpy = tl.zeros([BLOCK_C], dtype=tl.float32)
    dpz = tl.zeros([BLOCK_C], dtype=tl.float32)

    s_start = tl.load(SRC_PTR + node)
    s_stop = tl.load(SRC_PTR + node + 1)
    for k in range(s_start, s_stop):
        p = tl.load(SRC_EID + k).to(tl.int64)
        j = tl.load(SRC_DST + k).to(tl.int64)
        ux = tl.load(EU_ptr + p * 3 + 0).to(tl.float32)
        uy = tl.load(EU_ptr + p * 3 + 1).to(tl.float32)
        uz = tl.load(EU_ptr + p * 3 + 2).to(tl.float32)

        bb = p * 9
        db00 = tl.load(DB_ptr + bb + 0).to(tl.float32)
        db01 = tl.load(DB_ptr + bb + 1).to(tl.float32)
        db02 = tl.load(DB_ptr + bb + 2).to(tl.float32)
        db10 = tl.load(DB_ptr + bb + 3).to(tl.float32)
        db11 = tl.load(DB_ptr + bb + 4).to(tl.float32)
        db12 = tl.load(DB_ptr + bb + 5).to(tl.float32)
        db20 = tl.load(DB_ptr + bb + 6).to(tl.float32)
        db21 = tl.load(DB_ptr + bb + 7).to(tl.float32)
        db22 = tl.load(DB_ptr + bb + 8).to(tl.float32)

        hj = j * 12 * C + cs
        xj00 = tl.load(H_ptr + hj + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xj01 = tl.load(H_ptr + hj + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xj02 = tl.load(H_ptr + hj + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xj10 = tl.load(H_ptr + hj + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xj11 = tl.load(H_ptr + hj + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xj12 = tl.load(H_ptr + hj + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xj20 = tl.load(H_ptr + hj + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xj21 = tl.load(H_ptr + hj + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xj22 = tl.load(H_ptr + hj + 8 * C, mask=mask, other=0.0).to(tl.float32)
        pjx = tl.load(H_ptr + hj + 9 * C, mask=mask, other=0.0).to(tl.float32)
        pjy = tl.load(H_ptr + hj + 10 * C, mask=mask, other=0.0).to(tl.float32)
        pjz = tl.load(H_ptr + hj + 11 * C, mask=mask, other=0.0).to(tl.float32)

        ws_base = p * ws_stride + cs
        ws0 = 0.5 * tl.load(WSYM_ptr + ws_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        ws1 = 0.5 * tl.load(WSYM_ptr + ws_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        ws2 = tl.load(WSYM_ptr + ws_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        ws3 = tl.load(WSYM_ptr + ws_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
        ws4 = tl.load(WSYM_ptr + ws_base + 4 * C, mask=mask, other=0.0).to(tl.float32)

        wa_base = p * 7 * C + cs
        wa0 = tl.load(WASYM_ptr + wa_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        wa1 = tl.load(WASYM_ptr + wa_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        wa2 = tl.load(WASYM_ptr + wa_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        wa3 = tl.load(WASYM_ptr + wa_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
        wa4 = tl.load(WASYM_ptr + wa_base + 4 * C, mask=mask, other=0.0).to(tl.float32)
        wa5 = tl.load(WASYM_ptr + wa_base + 5 * C, mask=mask, other=0.0).to(tl.float32)
        wa6 = tl.load(WASYM_ptr + wa_base + 6 * C, mask=mask, other=0.0).to(tl.float32)
        wb6 = tl.load(WASYM_ptr + (p_tot + p) * 7 * C + cs + 6 * C, mask=mask, other=0.0).to(tl.float32)

        qjx = xj00 * ux + xj01 * uy + xj02 * uz
        qjy = xj10 * ux + xj11 * uy + xj12 * uz
        qjz = xj20 * ux + xj21 * uy + xj22 * uz

        dbu_x = db00 * ux + db01 * uy + db02 * uz
        dbu_y = db10 * ux + db11 * uy + db12 * uz
        dbu_z = db20 * ux + db21 * uy + db22 * uz
        dbtu_x = db00 * ux + db10 * uy + db20 * uz
        dbtu_y = db01 * ux + db11 * uy + db21 * uz
        dbtu_z = db02 * ux + db12 * uy + db22 * uz

        dbqj_x = db00 * qjx + db01 * qjy + db02 * qjz
        dbqj_y = db10 * qjx + db11 * qjy + db12 * qjz
        dbqj_z = db20 * qjx + db21 * qjy + db22 * qjz

        dbpj_x = db00 * pjx + db01 * pjy + db02 * pjz
        dbpj_y = db10 * pjx + db11 * pjy + db12 * pjz
        dbpj_z = db20 * pjx + db21 * pjy + db22 * pjz

        dbtpj_x = db00 * pjx + db10 * pjy + db20 * pjz
        dbtpj_y = db01 * pjx + db11 * pjy + db21 * pjz
        dbtpj_z = db02 * pjx + db12 * pjy + db22 * pjz

        g00 = (ws0 + ws1) * db00
        g01 = ws0 * db01 + ws1 * db10
        g02 = ws0 * db02 + ws1 * db20
        g10 = ws0 * db10 + ws1 * db01
        g11 = (ws0 + ws1) * db11
        g12 = ws0 * db12 + ws1 * db21
        g20 = ws0 * db20 + ws1 * db02
        g21 = ws0 * db21 + ws1 * db12
        g22 = (ws0 + ws1) * db22

        gx_x = wa2 * dbu_x + wa3 * dbtu_x + ws2 * dbqj_x - wb6 * dbpj_x
        gx_y = wa2 * dbu_y + wa3 * dbtu_y + ws2 * dbqj_y - wb6 * dbpj_y
        gx_z = wa2 * dbu_z + wa3 * dbtu_z + ws2 * dbqj_z - wb6 * dbpj_z

        dx00 += (wa0 + wa1) * db00 + (g00 * xj00 + g01 * xj01 + g02 * xj02) + (xj00 * g00 + xj10 * g01 + xj20 * g02) + gx_x * ux
        dx01 += wa0 * db01 + wa1 * db10 + (g00 * xj10 + g01 * xj11 + g02 * xj12) + (xj00 * g10 + xj10 * g11 + xj20 * g12) + gx_x * uy
        dx02 += wa0 * db02 + wa1 * db20 + (g00 * xj20 + g01 * xj21 + g02 * xj22) + (xj00 * g20 + xj10 * g21 + xj20 * g22) + gx_x * uz

        dx10 += wa0 * db10 + wa1 * db01 + (g10 * xj00 + g11 * xj01 + g12 * xj02) + (xj01 * g00 + xj11 * g01 + xj21 * g02) + gx_y * ux
        dx11 += (wa0 + wa1) * db11 + (g10 * xj10 + g11 * xj11 + g12 * xj12) + (xj01 * g10 + xj11 * g11 + xj21 * g12) + gx_y * uy
        dx12 += wa0 * db12 + wa1 * db21 + (g10 * xj20 + g11 * xj21 + g12 * xj22) + (xj01 * g20 + xj11 * g21 + xj21 * g22) + gx_y * uz

        dx20 += wa0 * db20 + wa1 * db02 + (g20 * xj00 + g21 * xj01 + g22 * xj02) + (xj02 * g00 + xj12 * g01 + xj22 * g02) + gx_z * ux
        dx21 += wa0 * db21 + wa1 * db12 + (g20 * xj10 + g21 * xj11 + g22 * xj12) + (xj02 * g10 + xj12 * g11 + xj22 * g12) + gx_z * uy
        dx22 += (wa0 + wa1) * db22 + (g20 * xj20 + g21 * xj21 + g22 * xj22) + (xj02 * g20 + xj12 * g21 + xj22 * g22) + gx_z * uz

        dpx += wa4 * dbu_x + wa5 * dbtu_x + ws3 * dbpj_x + ws4 * dbtpj_x + wa6 * dbqj_x
        dpy += wa4 * dbu_y + wa5 * dbtu_y + ws3 * dbpj_y + ws4 * dbtpj_y + wa6 * dbqj_y
        dpz += wa4 * dbu_z + wa5 * dbtu_z + ws3 * dbpj_z + ws4 * dbtpj_z + wa6 * dbqj_z

    d_start = tl.load(DST_PTR + node)
    d_stop = tl.load(DST_PTR + node + 1)
    for k in range(d_start, d_stop):
        p = tl.load(DST_EID + k).to(tl.int64)
        i = tl.load(DST_SRC + k).to(tl.int64)
        ux = tl.load(EU_ptr + p * 3 + 0).to(tl.float32)
        uy = tl.load(EU_ptr + p * 3 + 1).to(tl.float32)
        uz = tl.load(EU_ptr + p * 3 + 2).to(tl.float32)

        bb = p * 9
        db00 = tl.load(DB_ptr + bb + 0).to(tl.float32)
        db01 = tl.load(DB_ptr + bb + 1).to(tl.float32)
        db02 = tl.load(DB_ptr + bb + 2).to(tl.float32)
        db10 = tl.load(DB_ptr + bb + 3).to(tl.float32)
        db11 = tl.load(DB_ptr + bb + 4).to(tl.float32)
        db12 = tl.load(DB_ptr + bb + 5).to(tl.float32)
        db20 = tl.load(DB_ptr + bb + 6).to(tl.float32)
        db21 = tl.load(DB_ptr + bb + 7).to(tl.float32)
        db22 = tl.load(DB_ptr + bb + 8).to(tl.float32)

        hi = i * 12 * C + cs
        xi00 = tl.load(H_ptr + hi + 0 * C, mask=mask, other=0.0).to(tl.float32)
        xi01 = tl.load(H_ptr + hi + 1 * C, mask=mask, other=0.0).to(tl.float32)
        xi02 = tl.load(H_ptr + hi + 2 * C, mask=mask, other=0.0).to(tl.float32)
        xi10 = tl.load(H_ptr + hi + 3 * C, mask=mask, other=0.0).to(tl.float32)
        xi11 = tl.load(H_ptr + hi + 4 * C, mask=mask, other=0.0).to(tl.float32)
        xi12 = tl.load(H_ptr + hi + 5 * C, mask=mask, other=0.0).to(tl.float32)
        xi20 = tl.load(H_ptr + hi + 6 * C, mask=mask, other=0.0).to(tl.float32)
        xi21 = tl.load(H_ptr + hi + 7 * C, mask=mask, other=0.0).to(tl.float32)
        xi22 = tl.load(H_ptr + hi + 8 * C, mask=mask, other=0.0).to(tl.float32)
        pix = tl.load(H_ptr + hi + 9 * C, mask=mask, other=0.0).to(tl.float32)
        piy = tl.load(H_ptr + hi + 10 * C, mask=mask, other=0.0).to(tl.float32)
        piz = tl.load(H_ptr + hi + 11 * C, mask=mask, other=0.0).to(tl.float32)

        ws_base = p * ws_stride + cs
        ws0 = 0.5 * tl.load(WSYM_ptr + ws_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        ws1 = 0.5 * tl.load(WSYM_ptr + ws_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        ws2 = tl.load(WSYM_ptr + ws_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        ws3 = tl.load(WSYM_ptr + ws_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
        ws4 = tl.load(WSYM_ptr + ws_base + 4 * C, mask=mask, other=0.0).to(tl.float32)

        wa6 = tl.load(WASYM_ptr + p * 7 * C + cs + 6 * C, mask=mask, other=0.0).to(tl.float32)
        wb_base = (p_tot + p) * 7 * C + cs
        wb0 = tl.load(WASYM_ptr + wb_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        wb1 = tl.load(WASYM_ptr + wb_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        wb2 = tl.load(WASYM_ptr + wb_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        wb3 = tl.load(WASYM_ptr + wb_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
        wb4 = tl.load(WASYM_ptr + wb_base + 4 * C, mask=mask, other=0.0).to(tl.float32)
        wb5 = tl.load(WASYM_ptr + wb_base + 5 * C, mask=mask, other=0.0).to(tl.float32)
        wb6 = tl.load(WASYM_ptr + wb_base + 6 * C, mask=mask, other=0.0).to(tl.float32)

        qix = xi00 * ux + xi01 * uy + xi02 * uz
        qiy = xi10 * ux + xi11 * uy + xi12 * uz
        qiz = xi20 * ux + xi21 * uy + xi22 * uz

        dbu_x = db00 * ux + db01 * uy + db02 * uz
        dbu_y = db10 * ux + db11 * uy + db12 * uz
        dbu_z = db20 * ux + db21 * uy + db22 * uz
        dbtu_x = db00 * ux + db10 * uy + db20 * uz
        dbtu_y = db01 * ux + db11 * uy + db21 * uz
        dbtu_z = db02 * ux + db12 * uy + db22 * uz

        dbtqi_x = db00 * qix + db10 * qiy + db20 * qiz
        dbtqi_y = db01 * qix + db11 * qiy + db21 * qiz
        dbtqi_z = db02 * qix + db12 * qiy + db22 * qiz

        dbtpi_x = db00 * pix + db10 * piy + db20 * piz
        dbtpi_y = db01 * pix + db11 * piy + db21 * piz
        dbtpi_z = db02 * pix + db12 * piy + db22 * piz

        dbpi_x = db00 * pix + db01 * piy + db02 * piz
        dbpi_y = db10 * pix + db11 * piy + db12 * piz
        dbpi_z = db20 * pix + db21 * piy + db22 * piz

        g00 = (ws0 + ws1) * db00
        g01 = ws0 * db01 + ws1 * db10
        g02 = ws0 * db02 + ws1 * db20
        g10 = ws0 * db10 + ws1 * db01
        g11 = (ws0 + ws1) * db11
        g12 = ws0 * db12 + ws1 * db21
        g20 = ws0 * db20 + ws1 * db02
        g21 = ws0 * db21 + ws1 * db12
        g22 = (ws0 + ws1) * db22

        gy_x = wb3 * dbu_x + wb2 * dbtu_x + ws2 * dbtqi_x + wa6 * dbtpi_x
        gy_y = wb3 * dbu_y + wb2 * dbtu_y + ws2 * dbtqi_y + wa6 * dbtpi_y
        gy_z = wb3 * dbu_z + wb2 * dbtu_z + ws2 * dbtqi_z + wa6 * dbtpi_z

        dx00 += (wb0 + wb1) * db00 + (xi00 * g00 + xi10 * g10 + xi20 * g20) + (g00 * xi00 + g10 * xi01 + g20 * xi02) + gy_x * ux
        dx01 += wb1 * db01 + wb0 * db10 + (xi00 * g01 + xi10 * g11 + xi20 * g21) + (g00 * xi10 + g10 * xi11 + g20 * xi12) + gy_x * uy
        dx02 += wb1 * db02 + wb0 * db20 + (xi00 * g02 + xi10 * g12 + xi20 * g22) + (g00 * xi20 + g10 * xi21 + g20 * xi22) + gy_x * uz

        dx10 += wb1 * db10 + wb0 * db01 + (xi01 * g00 + xi11 * g10 + xi21 * g20) + (g01 * xi00 + g11 * xi01 + g21 * xi02) + gy_y * ux
        dx11 += (wb0 + wb1) * db11 + (xi01 * g01 + xi11 * g11 + xi21 * g21) + (g01 * xi10 + g11 * xi11 + g21 * xi12) + gy_y * uy
        dx12 += wb1 * db12 + wb0 * db21 + (xi01 * g02 + xi11 * g12 + xi21 * g22) + (g01 * xi20 + g11 * xi21 + g21 * xi22) + gy_y * uz

        dx20 += wb1 * db20 + wb0 * db02 + (xi02 * g00 + xi12 * g10 + xi22 * g20) + (g02 * xi00 + g12 * xi01 + g22 * xi02) + gy_z * ux
        dx21 += wb1 * db21 + wb0 * db12 + (xi02 * g01 + xi12 * g11 + xi22 * g21) + (g02 * xi10 + g12 * xi11 + g22 * xi12) + gy_z * uy
        dx22 += (wb0 + wb1) * db22 + (xi02 * g02 + xi12 * g12 + xi22 * g22) + (g02 * xi20 + g12 * xi21 + g22 * xi22) + gy_z * uz

        dpx += -wb5 * dbu_x - wb4 * dbtu_x + ws3 * dbtpi_x + ws4 * dbpi_x - wb6 * dbtqi_x
        dpy += -wb5 * dbu_y - wb4 * dbtu_y + ws3 * dbtpi_y + ws4 * dbpi_y - wb6 * dbtqi_y
        dpz += -wb5 * dbu_z - wb4 * dbtu_z + ws3 * dbtpi_z + ws4 * dbpi_z - wb6 * dbtqi_z

    hb_out = node * 12 * C + cs
    tl.store(DH_ptr + hb_out + 0 * C, dx00, mask=mask)
    tl.store(DH_ptr + hb_out + 1 * C, dx01, mask=mask)
    tl.store(DH_ptr + hb_out + 2 * C, dx02, mask=mask)
    tl.store(DH_ptr + hb_out + 3 * C, dx10, mask=mask)
    tl.store(DH_ptr + hb_out + 4 * C, dx11, mask=mask)
    tl.store(DH_ptr + hb_out + 5 * C, dx12, mask=mask)
    tl.store(DH_ptr + hb_out + 6 * C, dx20, mask=mask)
    tl.store(DH_ptr + hb_out + 7 * C, dx21, mask=mask)
    tl.store(DH_ptr + hb_out + 8 * C, dx22, mask=mask)
    tl.store(DH_ptr + hb_out + 9 * C, dpx, mask=mask)
    tl.store(DH_ptr + hb_out + 10 * C, dpy, mask=mask)
    tl.store(DH_ptr + hb_out + 11 * C, dpz, mask=mask)


class _CartesianUndirPairBlockV2SplitFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        H: torch.Tensor,
        w_sym: torch.Tensor,
        w_asym: torch.Tensor,
        pair_i: torch.Tensor,
        pair_j: torch.Tensor,
        pair_u: torch.Tensor,
        csr: BidirectionalCSR,
    ):
        H_c = H.contiguous()
        c = H_c.shape[2]
        p = int(pair_i.numel())
        ws = w_sym if w_sym.stride(-1) == 1 else w_sym.contiguous()
        wa = w_asym if (w_asym.stride(-1) == 1 and w_asym.stride(0) == 7 * c) else w_asym.contiguous()
        i32 = pair_i.to(torch.int32).contiguous()
        j32 = pair_j.to(torch.int32).contiguous()
        eu_c = pair_u.contiguous()

        B_out = torch.empty((p, 9), device=H_c.device, dtype=torch.float32)
        if p > 0:
            strict_fp32 = H_c.dtype == torch.float32 and not torch.backends.cuda.matmul.allow_tf32
            if is_sm89(H_c.device) and not strict_fp32:
                block_c = 256 if c >= 256 else (128 if c >= 128 else 64)
                warps = 8 if block_c == 256 else (4 if block_c == 128 else 2)
                _undir_pair_block_v2_split_fwd_kernel[(p,)](
                    H_c,
                    ws,
                    ws.stride(0),
                    wa,
                    p,
                    i32,
                    j32,
                    eu_c,
                    B_out,
                    C=c,
                    BLOCK_C=block_c,
                    num_warps=warps,
                    num_stages=2,
                )
            else:
                block_c = 128 if c >= 128 else 64
                warps = 4 if block_c == 128 else 2
                _undir_pair_block_v2_split_fwd_kernel[(p,)](
                    H_c,
                    ws,
                    ws.stride(0),
                    wa,
                    p,
                    i32,
                    j32,
                    eu_c,
                    B_out,
                    C=c,
                    BLOCK_C=block_c,
                    num_warps=warps,
                )
        ctx.save_for_backward(H_c, ws, wa, i32, j32, eu_c)
        ctx.csr = csr
        ctx.p = p
        return B_out.reshape(p, 3, 3)

    @staticmethod
    def backward(ctx, dB: torch.Tensor):
        H_c, ws, wa, i32, j32, eu_c = ctx.saved_tensors
        csr: BidirectionalCSR = ctx.csr
        n, _, c = H_c.shape
        p = ctx.p
        dB_c = dB.to(torch.float32).reshape(p, 9).contiguous()
        dH = torch.zeros_like(H_c)
        d_wsym = torch.zeros((p, 5 * c), device=H_c.device, dtype=ws.dtype)
        d_wasym = torch.zeros((2 * p, 7 * c), device=H_c.device, dtype=wa.dtype)
        if p > 0:
            if is_sm89(H_c.device):
                bw_c = 256 if c >= 256 else (128 if c >= 128 else 64)
                bw_warps = 8 if bw_c == 256 else (4 if bw_c == 128 else 2)
                bw_nc = triton.cdiv(c, bw_c)
                _undir_pair_block_v2_split_bwd_w_kernel[(p * bw_nc,)](
                    dB_c,
                    H_c,
                    i32,
                    j32,
                    eu_c,
                    d_wsym,
                    d_wasym,
                    p,
                    C=c,
                    BLOCK_C=bw_c,
                    C_FAST=True,
                    NC_BLOCKS=bw_nc,
                    num_warps=bw_warps,
                    num_stages=2,
                )
                if n > 0:
                    bh_c = 128 if c >= 128 else 64
                    bh_warps = 4 if bh_c == 128 else 2
                    bh_nc = triton.cdiv(c, bh_c)
                    _undir_pair_block_v2_split_bwd_h_kernel[(n * bh_nc,)](
                        dB_c,
                        H_c,
                        ws,
                        ws.stride(0),
                        wa,
                        p,
                        eu_c,
                        csr.src_ptr,
                        csr.src_edge_id,
                        csr.src_dst,
                        csr.dst_ptr,
                        csr.dst_edge_id,
                        csr.dst_src,
                        dH,
                        C=c,
                        BLOCK_C=bh_c,
                        C_FAST=True,
                        NC_BLOCKS=bh_nc,
                        num_warps=bh_warps,
                        num_stages=2,
                    )
            else:
                block_c = 64
                _undir_pair_block_v2_split_bwd_w_kernel[(p, triton.cdiv(c, block_c))](
                    dB_c, H_c, i32, j32, eu_c, d_wsym, d_wasym, p, C=c, BLOCK_C=block_c, num_warps=2
                )
                if n > 0:
                    _undir_pair_block_v2_split_bwd_h_kernel[(n, triton.cdiv(c, block_c))](
                        dB_c,
                        H_c,
                        ws,
                        ws.stride(0),
                        wa,
                        p,
                        eu_c,
                        csr.src_ptr,
                        csr.src_edge_id,
                        csr.src_dst,
                        csr.dst_ptr,
                        csr.dst_edge_id,
                        csr.dst_src,
                        dH,
                        C=c,
                        BLOCK_C=block_c,
                        num_warps=2,
                    )
        return dH, d_wsym, d_wasym, None, None, None, None


def cartesian_undir_pair_block_v2_split(
    H: torch.Tensor,
    w_sym: torch.Tensor,
    w_asym: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    pair_u: torch.Tensor,
    csr: BidirectionalCSR,
) -> torch.Tensor:
    p = int(pair_i.numel())
    if p == 0:
        return H.new_empty((0, 3, 3), dtype=torch.float32)
    if H.is_cuda and H.dtype in (torch.float32, torch.bfloat16, torch.float16):
        return _CartesianUndirPairBlockV2SplitFn.apply(H, w_sym, w_asym, pair_i, pair_j, pair_u, csr)
    w_a, w_b = w_asym.chunk(2, dim=0)
    return _cartesian_undir_pair_block_v2_eager(
        H, torch.cat((w_sym, w_a, w_b), dim=-1), pair_i, pair_j, pair_u
    )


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
