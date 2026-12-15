"""Compact MLP activations and locally scaled FP16 matrix products."""

from contextlib import contextmanager
from types import MethodType

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from hip_orb.compact_silu import _save
from hip_orb.scaled_silu import _restore, _restore_fused, _scale_cast


@triton.jit
def _gradient(
    PRE,
    G,
    MAXIMUM,
    DZ,
    PART,
    MAX,
    M,
    N: tl.constexpr,
    WRITE_BIAS: tl.constexpr,
    RM: tl.constexpr,
    CN: tl.constexpr,
):
    row = tl.program_id(0) * RM + tl.arange(0, RM)
    col = tl.program_id(1) * CN + tl.arange(0, CN)
    ids = row[:, None] * N + col[None, :]
    mask = (row[:, None] < M) & (col[None, :] < N)
    scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(tl.load(MAXIMUM), 1.0e-30) / 1024.0)))
    z = tl.load(PRE + ids, mask, 0).to(tl.float32)
    g = tl.load(G + ids, mask, 0) * scale
    sig = tl.sigmoid(z)
    v = g * sig * (1.0 + z * (1.0 - sig))
    tl.store(DZ + ids, v, mask)
    tl.store(
        MAX + tl.program_id(0) * tl.cdiv(N, CN) + tl.program_id(1), tl.max(tl.max(tl.abs(v), 0), 0)
    )
    if WRITE_BIAS:
        tl.store(PART + tl.program_id(0) * N + col, tl.sum(v, 0), col < N)


def _quantize(g, pre=None, previous=None, need_bias=False, *, fused_parts=False):
    m, n = g.shape
    if pre is None and fused_parts:
        from hip_orb.gradient_quantization import quantize_gradient
        return quantize_gradient(g, need_bias=need_bias)
    if pre is None:
        maximum = g.abs().amax()
        bias = g.sum(0) if need_bias else None
    else:
        maxima = g.new_empty((triton.cdiv(m, 32), triton.cdiv(n, 128)))
        partial = g.new_empty((triton.cdiv(m, 32), n)) if need_bias else None
        _gradient[(triton.cdiv(m, 32), triton.cdiv(n, 128))](
            pre, g, previous, g, partial, maxima, m, n, need_bias, 32, 128
        )
        maximum = maxima.amax()
        bias = partial.sum(0) if need_bias else None
    q = torch.empty_like(g, dtype=torch.float16)
    _scale_cast[(triton.cdiv(g.numel(), 1024),)](g, maximum, q, g.numel(), 1024)
    return q, maximum, bias


def _product(a, b, maximum, activation_maximum=None, bias=None):
    out = torch.mm(a, b, out_dtype=torch.float32)
    if out.numel():
        has_s2 = activation_maximum is not None
        has_bias = bias is not None
        _restore_fused[(triton.cdiv(out.numel(), 1024),)](
            out,
            maximum,
            activation_maximum if has_s2 else maximum,
            bias if has_bias else out,
            out,
            out.numel(),
            out.shape[1],
            has_s2,
            has_bias,
            1024,
        )
    return out


@triton.jit
def _scaled_activation(PRE, MAXIMUM, BIAS, SAVED, MAX, SIZE, N: tl.constexpr,
                       HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr):
    ids = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(tl.load(MAXIMUM), 1e-30) / 1024.0)))
    z = tl.load(PRE + ids, ids < SIZE, 0) * scale
    if HAS_BIAS:
        z += tl.load(BIAS + ids % N, ids < SIZE, 0)
    value = z * tl.sigmoid(z)
    tl.store(PRE + ids, value, ids < SIZE)
    tl.store(SAVED + ids, tl.minimum(tl.maximum(z, -80.0), 80.0), ids < SIZE)
    tl.store(MAX + tl.program_id(0), tl.max(tl.where(ids < SIZE, tl.abs(value), 0.0), 0))


# Single-pass variant ("bounded scales"). The exact maximum of an activation or gradient needs its own pass over
# the tensor before the FP16 cast. A rigorous bound from the largest row norm of the FP16 operand and the largest
# row or column norm of the FP16 weight (Cauchy-Schwarz) is known before the product, so one kernel can apply the
# activation (or its derivative) and write the FP16 operand of the next product. FP16 keeps about 7 decades below the
# scale; the bound is typically one decade above the true maximum.
BOUNDED = False


@triton.jit
def _row_squares(Q, SQ, M, N: tl.constexpr, RM: tl.constexpr, CN: tl.constexpr):
    row = tl.program_id(0) * RM + tl.arange(0, RM)
    col = tl.program_id(1) * CN + tl.arange(0, CN)
    ids = row[:, None] * N + col[None, :]
    mask = (row[:, None] < M) & (col[None, :] < N)
    q = tl.load(Q + ids, mask, 0).to(tl.float32)
    tl.store(SQ + row * tl.cdiv(N, CN) + tl.program_id(1), tl.sum(q * q, 1), row < M)


@triton.jit
def _activation_bounded(PRE, MAXIMUM, BIAS, SAVED, Q, BOUND, SQ, M, N: tl.constexpr,
                        HAS_BIAS: tl.constexpr, NEED_SQ: tl.constexpr, RM: tl.constexpr, CN: tl.constexpr):
    row = tl.program_id(0) * RM + tl.arange(0, RM)
    col = tl.program_id(1) * CN + tl.arange(0, CN)
    ids = row[:, None] * N + col[None, :]
    mask = (row[:, None] < M) & (col[None, :] < N)
    scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(tl.load(MAXIMUM), 1e-30) / 1024.0)))
    inv_out = 1.0 / tl.exp2(tl.ceil(tl.log2(tl.maximum(tl.load(BOUND), 1e-30) / 1024.0)))
    z = tl.load(PRE + ids, mask, 0) * scale
    if HAS_BIAS:
        z += tl.load(BIAS + col, col < N, 0)[None, :]
    q = tl.where(mask, z * tl.sigmoid(z) * inv_out, 0.0).to(tl.float16)
    tl.store(SAVED + ids, tl.minimum(tl.maximum(z, -80.0), 80.0), mask)
    tl.store(Q + ids, q, mask)
    if NEED_SQ:
        qf = q.to(tl.float32)
        tl.store(SQ + row * tl.cdiv(N, CN) + tl.program_id(1), tl.sum(qf * qf, 1), row < M)


@triton.jit
def _gradient_bounded(PRE, G, MAXIMUM, Q, BOUND, PART, SQ, M, N: tl.constexpr,
                      WRITE_BIAS: tl.constexpr, NEED_SQ: tl.constexpr, RM: tl.constexpr, CN: tl.constexpr):
    row = tl.program_id(0) * RM + tl.arange(0, RM)
    col = tl.program_id(1) * CN + tl.arange(0, CN)
    ids = row[:, None] * N + col[None, :]
    mask = (row[:, None] < M) & (col[None, :] < N)
    scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(tl.load(MAXIMUM), 1.0e-30) / 1024.0)))
    inv_out = 1.0 / tl.exp2(tl.ceil(tl.log2(tl.maximum(tl.load(BOUND), 1.0e-30) / 1024.0)))
    z = tl.load(PRE + ids, mask, 0).to(tl.float32)
    g = tl.load(G + ids, mask, 0) * scale
    sig = tl.sigmoid(z)
    v = g * sig * (1.0 + z * (1.0 - sig))
    q = (v * inv_out).to(tl.float16)
    tl.store(Q + ids, q, mask)
    if NEED_SQ:
        qf = q.to(tl.float32)
        tl.store(SQ + row * tl.cdiv(N, CN) + tl.program_id(1), tl.sum(qf * qf, 1), row < M)
    if WRITE_BIAS:
        tl.store(PART + tl.program_id(0) * N + col, tl.sum(v, 0), col < N)


def _scale_of(maximum):
    return torch.exp2(torch.ceil(torch.log2(maximum.clamp_min(1e-30) / 1024.0)))


def _radius(squares):
    return squares.sum(1).amax().sqrt()


def _row_radius(q):
    m, n = q.shape
    squares = torch.empty((m, triton.cdiv(n, 128)), device=q.device, dtype=torch.float32)
    _row_squares[(triton.cdiv(m, 32), triton.cdiv(n, 128))](q, squares, m, n, 32, 128)
    return _radius(squares)


def _activation_one_pass(a, w, b, maximum, radius, *, need_radius=True):
    """FP16 SiLU(a @ w.T + b) for the next product, its bound and optional largest row norm, in one pass."""
    pre = torch.mm(a, w.T, out_dtype=torch.float32)
    m, n = pre.shape
    bound = _scale_of(maximum) * radius * w.float().norm(dim=1).amax()
    if b is not None:
        bound = bound + b.abs().amax()
    bound = (bound * 1.001).float()
    saved = torch.empty_like(pre, dtype=torch.float16)
    q = torch.empty_like(saved)
    squares = pre.new_empty((m, triton.cdiv(n, 128))) if need_radius else pre
    _activation_bounded[(triton.cdiv(m, 32), triton.cdiv(n, 128))](
        pre, maximum, b, saved, q, bound, squares, m, n, b is not None, need_radius, 32, 128)
    return q, saved, bound, (_radius(squares) if need_radius else None)


def _quantize_one_pass(g, pre, previous, radius, weight, need_bias, *, need_radius=True):
    """FP16 SiLU derivative times g (= q_next @ weight, unscaled), its bound, bias gradient and optional row norm."""
    m, n = g.shape
    bound = (1.1011 * _scale_of(previous) * radius * weight.float().norm(dim=0).amax()).float()
    q = torch.empty_like(g, dtype=torch.float16)
    partial = g.new_empty((triton.cdiv(m, 32), n)) if need_bias else g
    squares = g.new_empty((m, triton.cdiv(n, 128))) if need_radius else g
    _gradient_bounded[(triton.cdiv(m, 32), triton.cdiv(n, 128))](
        pre, g, previous, q, bound, partial, squares, m, n, need_bias, need_radius, 32, 128)
    return q, bound, (partial.sum(0) if need_bias else None), (_radius(squares) if need_radius else None)


def _activation(a, w, b, maximum, *, fused=True):
    if fused:
        pre = torch.mm(a, w.T, out_dtype=torch.float32)
        saved = torch.empty_like(pre, dtype=torch.float16)
        maxima = pre.new_empty((triton.cdiv(pre.numel(), 1024),))
        _scaled_activation[(len(maxima),)](pre, maximum, b, saved, maxima, pre.numel(), pre.shape[1],
                                          b is not None, 1024, enable_fp_fusion=False)
        activation_maximum = maxima.amax()
        q = torch.empty_like(pre, dtype=torch.float16)
        _scale_cast[(len(maxima),)](pre, activation_maximum, q, pre.numel(), 1024)
        return q, saved, activation_maximum
    pre = _product(a, w.T, maximum)
    h = torch.empty_like(pre)
    saved = torch.empty_like(pre, dtype=torch.float16)
    _save[(triton.cdiv(pre.numel(), 1024),)](
        pre, b, h, saved, pre.numel(), pre.shape[1], b is not None, 1024
    )
    quantized, maximum, _ = _quantize(h)
    return quantized, saved, maximum


class _MLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, b1, w2, b2, w3, b3, fused_reductions, fused_activations):
        ctx.fused_reductions = fused_reductions
        width = x.shape[-1]
        pad = (-width) % 16
        if (
            getattr(x, "_hip_zero_padded", False)
            and x.ndim == 2
            and x.stride() == (width + pad, 1)
            and x.storage_offset() == 0
        ):
            a = x.as_strided((len(x), width + pad), (width + pad, 1))
        else:
            a = x.reshape(-1, width)
            if pad:
                a = F.pad(a, (0, pad))
        a, sa, _ = _quantize(a.contiguous(), fused_parts=fused_activations)
        wh1 = F.pad(w1.half(), (0, pad)) if pad else w1.half()
        wh2 = w2.half()
        wh3 = w3.half()
        ctx.bounded = bool(BOUNDED and fused_activations)
        if ctx.bounded:
            h1, p1, s1, r1 = _activation_one_pass(a, wh1, b1, sa, _row_radius(a), need_radius=True)
            h2, p2, s2, _ = _activation_one_pass(h1, wh2, b2, s1, r1, need_radius=False)
        else:
            h1, p1, s1 = _activation(a, wh1, b1, sa, fused=fused_activations)
            h2, p2, s2 = _activation(h1, wh2, b2, s1, fused=fused_activations)
        y = _product(h2, wh3.T, s2, bias=b3)
        ctx.save_for_backward(x, w1, b1, w2, b2, w3, b3, a, wh1, wh2, wh3, h1, p1, h2, p2, sa, s1, s2)
        return y.reshape(*x.shape[:-1], len(w3))

    @staticmethod
    def backward(ctx, g):
        x, w1, b1, w2, b2, w3, b3, a, wh1, wh2, wh3, h1, p1, h2, p2, sa, sh1, sh2 = ctx.saved_tensors
        needs = ctx.needs_input_grad[:7]
        if torch.is_grad_enabled():
            with torch.enable_grad():
                y = F.linear(F.silu(F.linear(F.silu(F.linear(x, w1, b1)), w2, b2)), w3, b3)
                params = (x, w1, b1, w2, b2, w3, b3)
                values = iter(
                    torch.autograd.grad(
                        y,
                        [p for p, need in zip(params, needs, strict=True) if need],
                        g,
                        create_graph=True,
                    )
                )
            return tuple(next(values) if need else None for need in needs) + (None, None)
        q3, s3, db3 = _quantize(g.reshape(-1, len(w3)).contiguous(), need_bias=needs[6],
                                  fused_parts=ctx.fused_reductions)
        dw3 = _product(q3.T, h2, s3, sh2) if needs[5] else None
        r3 = _row_radius(q3) if ctx.bounded else None
        raw2 = torch.mm(q3, wh3, out_dtype=torch.float32)
        del q3
        if ctx.bounded:
            q2, s2, db2, r2 = _quantize_one_pass(raw2, p2, s3, r3, wh3, needs[4])
        else:
            q2, s2, db2 = _quantize(raw2, p2, s3, needs[4])
        del raw2
        dw2 = _product(q2.T, h1, s2, sh1) if needs[3] else None
        raw1 = torch.mm(q2, wh2, out_dtype=torch.float32)
        del q2
        if ctx.bounded:
            q1, s1, db1, _ = _quantize_one_pass(raw1, p1, s2, r2, wh2, needs[2], need_radius=False)
        else:
            q1, s1, db1 = _quantize(raw1, p1, s2, needs[2])
        del raw1
        dw1 = _product(q1.T, a, s1, sa)[:, : x.shape[-1]].contiguous() if needs[1] else None
        dx = _product(q1, wh1, s1)[:, : x.shape[-1]].reshape(x.shape) if needs[0] else None
        return dx, dw1, db1, dw2, db2, dw3, db3, None, None


def scaled_mlp(x, w1, b1, w2, b2, w3, b3, *, fused_reductions=True, fused_activations=True):
    if x.is_cuda and x.dtype == w1.dtype == torch.float32 and x.numel():
        return _MLP.apply(x, w1, b1, w2, b2, w3, b3, fused_reductions, fused_activations)
    return F.linear(F.silu(F.linear(F.silu(F.linear(x, w1, b1)), w2, b2)), w3, b3)


@contextmanager
def scaled_mlp_layers(model, *, fused_reductions=True, fused_activations=True):
    changed = []
    try:
        for name, module in model.named_modules():
            if "readout_conditioner" in name.split("."):
                continue
            if not name.startswith("head.") or not isinstance(module, torch.nn.Sequential):
                continue
            layers = list(module.children())
            if len(layers) == 6 and isinstance(layers[-1], torch.nn.Identity):
                layers = layers[:-1]
            if len(layers) != 5 or not all(
                isinstance(layers[i], torch.nn.Linear) for i in (0, 2, 4)
            ):
                continue
            if (
                not all(isinstance(layers[i], torch.nn.SiLU) for i in (1, 3))
                or layers[-1].out_features < 128
            ):
                continue
            changed.append((module, module.forward))
            a, b, c = layers[0], layers[2], layers[4]

            def forward(self, x, a=a, b=b, c=c, original=module.forward):
                if x.numel() // x.shape[-1] < 16384:
                    return original(x)
                return scaled_mlp(x, a.weight, a.bias, b.weight, b.bias, c.weight, c.bias,
                                  fused_reductions=fused_reductions, fused_activations=fused_activations)

            module.forward = MethodType(forward, module)
        yield
    finally:
        for m, f in reversed(changed):
            m.forward = f
