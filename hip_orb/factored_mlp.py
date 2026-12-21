"""Factored first-layer locally-scaled FP16 MLPs for node-repeated edge/pair features.

When a 3-layer MLP takes [edge_feats, node_a[idx_a], node_b[idx_b]] (or [node_a, node_b, pair_feats])
with E >> N (e.g., 145k edges vs 1.7k atoms), projecting node_a and node_b once per atom cuts layer-1
FLOPs, HBM traffic, and saved activation memory by ~3x while remaining mathematically identical and
preserving the exact parameter/optimizer layout.
"""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from hip_orb.scaled_mlp import (
    BOUNDED,
    _activation,
    _activation_one_pass,
    _product,
    _quantize,
    _quantize_one_pass,
    _radius,
    _row_radius,
    _scale_of,
)


@triton.jit
def _activation_bounded_add_nodes(
    PRE,
    MAXIMUM,
    PROJ_A,
    PROJ_B,
    IDX_A,
    IDX_B,
    BIAS,
    SAVED,
    Q,
    BOUND,
    SQ,
    M,
    N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    RM: tl.constexpr,
    CN: tl.constexpr,
):
    row = tl.program_id(0) * RM + tl.arange(0, RM)
    col = tl.program_id(1) * CN + tl.arange(0, CN)
    row_mask = row < M
    col_mask = col < N
    ids = row[:, None] * N + col[None, :]
    mask = row_mask[:, None] & col_mask[None, :]
    scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(tl.load(MAXIMUM), 1e-30) / 1024.0)))
    inv_out = 1.0 / tl.exp2(tl.ceil(tl.log2(tl.maximum(tl.load(BOUND), 1e-30) / 1024.0)))
    ia = tl.load(IDX_A + row, row_mask, 0)
    ib = tl.load(IDX_B + row, row_mask, 0)
    z = tl.load(PRE + ids, mask, 0) * scale
    z += tl.load(PROJ_A + ia[:, None] * N + col[None, :], mask, 0)
    z += tl.load(PROJ_B + ib[:, None] * N + col[None, :], mask, 0)
    if HAS_BIAS:
        z += tl.load(BIAS + col, col_mask, 0)[None, :]
    q = tl.where(mask, z * tl.sigmoid(z) * inv_out, 0.0).to(tl.float16)
    tl.store(SAVED + ids, tl.minimum(tl.maximum(z, -80.0), 80.0), mask)
    tl.store(Q + ids, q, mask)
    qf = q.to(tl.float32)
    tl.store(SQ + row * tl.cdiv(N, CN) + tl.program_id(1), tl.sum(qf * qf, 1), row_mask)


@triton.jit
def _segmented_reduce_fp16_scaled(
    Q,
    SCALE_MAX,
    PTR,
    PERM,
    OUT,
    N_NODES,
    H: tl.constexpr,
    HAS_PERM: tl.constexpr,
    CH: tl.constexpr,
):
    node = tl.program_id(0)
    col = tl.program_id(1) * CH + tl.arange(0, CH)
    col_mask = col < H
    start = tl.load(PTR + node)
    end = tl.load(PTR + node + 1)
    acc = tl.zeros((CH,), dtype=tl.float32)
    for k in range(start, end):
        row = tl.load(PERM + k) if HAS_PERM else k
        val = tl.load(Q + row * H + col, col_mask, 0).to(tl.float32)
        acc += val
    scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(tl.load(SCALE_MAX), 1.0e-30) / 1024.0)))
    tl.store(OUT + node * H + col, acc * scale, col_mask)


def _reduce_by_index(q, scale_max, idx, n_nodes):
    """Zero-atomic, zero-sync segmented reduction of FP16 q (M, H) into FP32 (N, H)."""
    m, h = q.shape
    out = q.new_empty((n_nodes, h), dtype=torch.float32)
    if m == 0:
        out.zero_()
        return out
    order = torch.argsort(idx)
    counts = torch.zeros(n_nodes, device=q.device, dtype=torch.int64)
    counts.scatter_add_(0, idx, torch.ones_like(idx))
    ptr = torch.zeros(n_nodes + 1, device=q.device, dtype=torch.int64)
    torch.cumsum(counts, dim=0, out=ptr[1:])
    ch = 128
    _segmented_reduce_fp16_scaled[(n_nodes, triton.cdiv(h, ch))](
        q, scale_max, ptr, order, out, n_nodes, h, True, ch
    )
    return out


def _activation_one_pass_factored(ae, whe, proj_a, proj_b, idx_a, idx_b, b, maximum, radius):
    pre = torch.mm(ae, whe.T, out_dtype=torch.float32)
    m, n = pre.shape
    bound = (
        _scale_of(maximum) * radius * whe.float().norm(dim=1).amax()
        + proj_a.abs().amax()
        + proj_b.abs().amax()
    )
    if b is not None:
        bound = bound + b.abs().amax()
    bound = (bound * 1.001).float()
    saved = torch.empty_like(pre, dtype=torch.float16)
    q = torch.empty_like(saved)
    squares = pre.new_empty((m, triton.cdiv(n, 128)))
    _activation_bounded_add_nodes[(triton.cdiv(m, 32), triton.cdiv(n, 128))](
        pre,
        maximum,
        proj_a,
        proj_b,
        idx_a,
        idx_b,
        b,
        saved,
        q,
        bound,
        squares,
        m,
        n,
        b is not None,
        32,
        128,
    )
    return q, saved, bound, _radius(squares)


class _FactoredMLP(torch.autograd.Function):
    """3-layer SiLU MLP on [x_edge, x_node_a[idx_a], x_node_b[idx_b]] with factored layer 1."""

    @staticmethod
    def forward(
        ctx,
        x_edge,
        x_node_a,
        x_node_b,
        idx_a,
        idx_b,
        w_e,
        w_a,
        w_b,
        b1,
        w2,
        b2,
        w3,
        b3,
        fused_reductions,
        fused_activations,
    ):
        ctx.fused_reductions = fused_reductions
        de = x_edge.shape[-1]
        pad = (-de) % 16
        xe = F.pad(x_edge, (0, pad)) if pad else x_edge
        ae, sa, _ = _quantize(xe.contiguous(), fused_parts=fused_activations)
        whe = F.pad(w_e.half(), (0, pad)) if pad else w_e.half()
        wh2 = w2.half()
        wh3 = w3.half()
        proj_a = F.linear(x_node_a, w_a)
        proj_b = F.linear(x_node_b, w_b)
        ctx.bounded = bool(BOUNDED and fused_activations)
        if ctx.bounded:
            h1, p1, s1, r1 = _activation_one_pass_factored(
                ae, whe, proj_a, proj_b, idx_a, idx_b, b1, sa, _row_radius(ae)
            )
            h2, p2, s2, _ = _activation_one_pass(h1, wh2, b2, s1, r1, need_radius=False)
        else:
            pre = _product(ae, whe.T, sa) + proj_a[idx_a] + proj_b[idx_b]
            if b1 is not None:
                pre.add_(b1)
            p1 = pre.clamp(-80.0, 80.0).half()
            h1, s1, _ = _quantize(F.silu(pre), fused_parts=fused_activations)
            h2, p2, s2 = _activation(h1, wh2, b2, s1, fused=fused_activations)
        y = _product(h2, wh3.T, s2, bias=b3)
        ctx.de = de
        ctx.save_for_backward(
            x_edge,
            x_node_a,
            x_node_b,
            idx_a,
            idx_b,
            w_e,
            w_a,
            w_b,
            b1,
            w2,
            b2,
            w3,
            b3,
            ae,
            whe,
            wh2,
            wh3,
            h1,
            p1,
            h2,
            p2,
            sa,
            s1,
            s2,
        )
        return y

    @staticmethod
    def backward(ctx, g):
        (
            x_edge,
            x_node_a,
            x_node_b,
            idx_a,
            idx_b,
            w_e,
            w_a,
            w_b,
            b1,
            w2,
            b2,
            w3,
            b3,
            ae,
            whe,
            wh2,
            wh3,
            h1,
            p1,
            h2,
            p2,
            sa,
            sh1,
            sh2,
        ) = ctx.saved_tensors
        needs = ctx.needs_input_grad[:13]
        if torch.is_grad_enabled():
            with torch.enable_grad():
                pre = F.linear(x_edge, w_e, b1) + F.linear(x_node_a, w_a)[idx_a] + F.linear(x_node_b, w_b)[idx_b]
                y = F.linear(F.silu(F.linear(F.silu(pre), w2, b2)), w3, b3)
                params = (x_edge, x_node_a, x_node_b, idx_a, idx_b, w_e, w_a, w_b, b1, w2, b2, w3, b3)
                values = iter(
                    torch.autograd.grad(
                        y,
                        [p for p, need in zip(params, needs, strict=True) if need],
                        g,
                        create_graph=True,
                    )
                )
            return tuple(next(values) if need else None for need in needs) + (None, None)

        q3, s3, db3 = _quantize(
            g.reshape(-1, len(w3)).contiguous(),
            need_bias=needs[12],
            fused_parts=ctx.fused_reductions,
        )
        dw3 = _product(q3.T, h2, s3, sh2) if needs[11] else None
        r3 = _row_radius(q3) if ctx.bounded else None
        raw2 = torch.mm(q3, wh3, out_dtype=torch.float32)
        del q3
        if ctx.bounded:
            q2, s2, db2, r2 = _quantize_one_pass(raw2, p2, s3, r3, wh3, needs[10])
        else:
            q2, s2, db2 = _quantize(raw2, p2, s3, needs[10])
        del raw2
        dw2 = _product(q2.T, h1, s2, sh1) if needs[9] else None
        raw1 = torch.mm(q2, wh2, out_dtype=torch.float32)
        del q2
        if ctx.bounded:
            q1, s1, db1, _ = _quantize_one_pass(raw1, p1, s2, r2, wh2, needs[8], need_radius=False)
        else:
            q1, s1, db1 = _quantize(raw1, p1, s2, needs[8])
        del raw1

        dw_e = _product(q1.T, ae, s1, sa)[:, : ctx.de].contiguous() if needs[5] else None
        dx_e = _product(q1, whe, s1)[:, : ctx.de].contiguous() if needs[0] else None

        dx_a = dx_b = dw_a = dw_b = None
        if needs[1] or needs[6]:
            ga = _reduce_by_index(q1, s1, idx_a, len(x_node_a))
            if needs[1]:
                dx_a = torch.mm(ga, w_a)
            if needs[6]:
                dw_a = torch.mm(ga.T, x_node_a)
        if needs[2] or needs[7]:
            gb = _reduce_by_index(q1, s1, idx_b, len(x_node_b))
            if needs[2]:
                dx_b = torch.mm(gb, w_b)
            if needs[7]:
                dw_b = torch.mm(gb.T, x_node_b)

        return (
            dx_e,
            dx_a,
            dx_b,
            None,
            None,
            dw_e,
            dw_a,
            dw_b,
            db1,
            dw2,
            db2,
            dw3,
            db3,
            None,
            None,
        )


def factored_scaled_mlp(
    x_edge,
    x_node_a,
    x_node_b,
    idx_a,
    idx_b,
    w_e,
    w_a,
    w_b,
    b1,
    w2,
    b2,
    w3,
    b3,
    *,
    fused_reductions=True,
    fused_activations=True,
):
    if (
        x_edge.is_cuda
        and x_edge.dtype == w_e.dtype == torch.float32
        and len(x_edge) >= 16384
    ):
        return _FactoredMLP.apply(
            x_edge,
            x_node_a,
            x_node_b,
            idx_a,
            idx_b,
            w_e,
            w_a,
            w_b,
            b1,
            w2,
            b2,
            w3,
            b3,
            fused_reductions,
            fused_activations,
        )
    pre = F.linear(x_edge, w_e, b1) + F.linear(x_node_a, w_a)[idx_a] + F.linear(x_node_b, w_b)[idx_b]
    return F.linear(F.silu(F.linear(F.silu(pre), w2, b2)), w3, b3)
