"""Multi-architecture (`sm80` A100 / `sm89` L40S / `sm90` H100) Tensor-Core GEMM kernels.

Includes 1-GEMM row-rescaled FP16/BF16, 2-split Ozaki FP16 (`FP16x2 -> FP32`),
3-split Ozaki native FP8 (`e4m3fnx3 -> FP32`), and fused 4-way O(3)-equivariant linear kernels.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    from types import SimpleNamespace

    HAS_TRITON = False
    triton = SimpleNamespace(jit=lambda fn: fn, cdiv=lambda x, y: (x + y - 1) // y)
    tl = SimpleNamespace(constexpr=int)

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


