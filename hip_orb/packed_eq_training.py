"""Streaming packed training & physics-aligned composite loss for EquivariantHIPOrb."""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import math
import os
import time
from pathlib import Path

for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")

if int(os.environ.get("WORLD_SIZE", "1")) > 1:
    _lr_env = os.environ.get("LOCAL_RANK", "0")
    for _cvar in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "WARP_CACHE_PATH"):
        _cval = os.environ.get(_cvar, "").strip()
        if _cval and not _cval.endswith(f"_r{_lr_env}"):
            _new_cval = f"{_cval}_r{_lr_env}"
            os.makedirs(_new_cval, exist_ok=True)
            os.environ[_cvar] = _new_cval

import numpy as np
import torch
import torch.distributed as dist
from ase import Atoms
from ase.data import atomic_masses

from hip_orb.balanced_sampler import BalancedBatchSampler
from hip_orb.data import OrbMolDataset, make_loader, unpack_hessian
from hip_orb.equivariant_head import EquivariantHIPOrb, calibrate_orb_scalar_gates
from hip_orb.graphs import canonical_message_graph, refresh_message_vectors
from hip_orb.metrics import batched_hessian_metrics, rotate_hessians
from hip_orb.packed_training import (
    PreppedPackedCollator,
    atomic_mass_table,
    collate_packed_compact,
    compact_indices,
    packed_graph,
    prepare_packed,
)
from hip_orb.preparation import prepare_batch

_ASE_MASSES_FP64 = np.asarray(atomic_masses, dtype=np.float64)


class EMAHead:
    """FP32 exponential moving average of EquivariantHIPHead parameters (fused multi-tensor)."""

    def __init__(self, head: torch.nn.Module, decay: float = 0.9995):
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().float().clone()
            for name, param in head.named_parameters()
            if param.requires_grad
        }
        self._cache_head_id: int | None = None
        self._shadow_list: list[torch.Tensor] = []
        self._param_list: list[torch.Tensor] = []

    def _ensure_lists(self, head: torch.nn.Module) -> None:
        if self._cache_head_id == id(head) and self._shadow_list:
            return
        s_list, p_list = [], []
        for name, param in head.named_parameters():
            if param.requires_grad and name in self.shadow:
                s_list.append(self.shadow[name])
                p_list.append(param.detach())
        self._shadow_list = s_list
        self._param_list = p_list
        self._cache_head_id = id(head)

    @torch.no_grad()
    def update(self, head: torch.nn.Module) -> None:
        self.num_updates += 1
        eff_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        one_minus = 1.0 - eff_decay
        self._ensure_lists(head)
        if self._shadow_list and self._param_list[0].dtype == torch.float32:
            torch._foreach_mul_(self._shadow_list, eff_decay)
            torch._foreach_add_(self._shadow_list, self._param_list, alpha=one_minus)
        else:
            for name, param in head.named_parameters():
                if param.requires_grad and name in self.shadow:
                    self.shadow[name].mul_(eff_decay).add_(param.detach().float(), alpha=one_minus)

    @contextlib.contextmanager
    def average_parameters(self, head: torch.nn.Module):
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in head.named_parameters():
                if name in self.shadow:
                    backup[name] = param.detach().clone()
                    param.copy_(self.shadow[name].to(dtype=param.dtype, device=param.device))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in head.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict, device: torch.device) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.num_updates = int(state.get("num_updates", 0))
        for k, v in state["shadow"].items():
            if k in self.shadow:
                self.shadow[k] = v.to(device=device, dtype=torch.float32)
        self._cache_head_id = None
        self._shadow_list = []
        self._param_list = []


def _vib_basis_np(z: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact copy of paper_metrics.vib_basis in FP64."""
    m = _ASE_MASSES_FP64[np.asarray(z, dtype=np.int64)]
    sm = np.sqrt(m)
    n = len(z)
    c = pos - (m[:, None] * pos).sum(0) / m.sum()
    tr = np.zeros((6, n, 3), dtype=np.float64)
    for a in range(3):
        tr[a, :, a] = sm
        e = np.zeros(3, dtype=np.float64)
        e[a] = 1.0
        tr[3 + a] = np.cross(e, c) * sm[:, None]
    tr = tr.reshape(6, 3 * n).T
    u, s, _ = np.linalg.svd(tr, full_matrices=True)
    k = int((s > 1e-8 * s[0]).sum())
    return u[:, k:], np.repeat(sm, 3)


class _CachedDFTStructure:
    """Pre-decomposed DFT reference structure for fast periodic scoreboard validation."""

    def __init__(
        self,
        omol_index: int,
        z: np.ndarray,
        pos: np.ndarray,
        charge: int,
        spin: int,
        h_dft: np.ndarray,
    ):
        self.omol_index = int(omol_index)
        self.z = np.asarray(z, dtype=np.int64)
        self.pos = np.asarray(pos, dtype=np.float64)
        self.charge = int(charge)
        self.spin = int(spin)
        self.natoms = len(self.z)
        self.atoms = Atoms(
            numbers=self.z,
            positions=self.pos,
            info={"charge": self.charge, "spin": self.spin},
        )
        self.basis, self.sm3 = _vib_basis_np(self.z, self.pos)
        self.h_raw = np.asarray(h_dft, dtype=np.float64)
        hs = 0.5 * (self.h_raw + self.h_raw.T)
        self.red_ref = self.basis.T @ (hs / np.outer(self.sm3, self.sm3)) @ self.basis
        self.w_ref, self.v_ref = np.linalg.eigh(self.red_ref)
        # Lowest DFT vibrational Cartesian displacement vector (unit norm) for soft-HVP probe
        if len(self.w_ref) > 0:
            v_soft = (self.basis @ self.v_ref[:, 0]) / self.sm3
            self.v_soft = v_soft / max(float(np.linalg.norm(v_soft)), 1e-12)
            self.hv_soft_ref = self.h_raw @ self.v_soft
        else:
            self.v_soft = None
            self.hv_soft_ref = None


def load_cached_dft_npz(npz_path: Path) -> list[_CachedDFTStructure]:
    d = np.load(npz_path, allow_pickle=True)
    items: list[_CachedDFTStructure] = []
    spin_key = "mult" if "mult" in d else "spin_multiplicity"
    hess_key = "hessian" if "hessian" in d else "hessian_flat"
    for idx_i, omol_id in enumerate(d["omol_index"]):
        a, b = int(d["atom_ptr"][idx_i]), int(d["atom_ptr"][idx_i + 1])
        c, e = int(d["hessian_ptr"][idx_i]), int(d["hessian_ptr"][idx_i + 1])
        n = b - a
        z = d["atomic_numbers"][a:b]
        pos = d["coords"][a:b]
        h = d[hess_key][c:e].reshape(3 * n, 3 * n)
        q = int(d["charge"][idx_i])
        s = int(d[spin_key][idx_i])
        items.append(_CachedDFTStructure(int(omol_id), z, pos, q, s, h))
    return items


def compare_pred_to_cached_dft(h_pred: np.ndarray, ref: _CachedDFTStructure) -> dict[str, float]:
    hp = np.asarray(h_pred, dtype=np.float64)
    asym = float(np.abs(hp - hp.T).max()) if hp.size else 0.0
    cart_mae = float(np.abs(hp - ref.h_raw).mean())
    d = len(ref.w_ref)
    if d == 0:
        return {"cart_mae": cart_mae, "pred_max_asymmetry": asym}
    hps = 0.5 * (hp + hp.T)
    red_p = ref.basis.T @ (hps / np.outer(ref.sm3, ref.sm3)) @ ref.basis
    wp, vp = np.linalg.eigh(red_p)
    dr = red_p - ref.red_ref
    ref_frob = float(np.linalg.norm(ref.red_ref, "fro"))
    rel_frob = float(np.linalg.norm(dr, "fro") / max(ref_frob, 1e-12)) if ref_frob > 0.0 else 0.0
    de = wp - ref.w_ref
    k = min(3, d)
    low3 = float(np.square(ref.v_ref[:, :k].T @ vp[:, :k]).sum() / k)
    cos1 = float(abs(vp[:, 0] @ ref.v_ref[:, 0]))
    soft_rel = 0.0
    if ref.v_soft is not None and ref.hv_soft_ref is not None:
        diff_hv = hp @ ref.v_soft - ref.hv_soft_ref
        soft_rel = float(np.linalg.norm(diff_hv) / max(float(np.linalg.norm(ref.hv_soft_ref)), 1e-12))
    return {
        "relative_frobenius": rel_frob,
        "hessian_mae": float(np.abs(dr).mean()),
        "eigenvalue_mae": float(np.abs(de).mean()),
        "first_mode_abs_cosine": cos1,
        "low3_subspace_overlap": low3,
        "soft_hvp_rel_dft": soft_rel,
        "cart_mae": cart_mae,
        "pred_max_asymmetry": asym,
    }


def summarize_dft_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = (
        "relative_frobenius",
        "hessian_mae",
        "eigenvalue_mae",
        "first_mode_abs_cosine",
        "low3_subspace_overlap",
        "soft_hvp_rel_dft",
        "cart_mae",
        "pred_max_asymmetry",
    )
    summary: dict[str, float] = {"count": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows if k in r]
        if vals:
            summary[f"median_{k}"] = float(np.median(vals))
            summary[f"mean_{k}"] = float(np.mean(vals))
    return summary


@contextlib.contextmanager
def _temporary_eager_head(head: torch.nn.Module):
    """Temporarily disable in-place nn.Module.compile hooks during strict float32-highest validation."""
    mods = getattr(head, "_compiled_mods", None)
    if not mods:
        yield
        return
    saved = [(m, m._compiled_call_impl) for m in mods]
    try:
        for m, _ in saved:
            m._compiled_call_impl = None
        yield
    finally:
        for m, impl in saved:
            m._compiled_call_impl = impl


@torch.no_grad()
def evaluate_dft_cohort(
    model: EquivariantHIPOrb,
    structures: list[_CachedDFTStructure],
    device: torch.device,
    *,
    batch_max_atoms: int = 512,
    measure_single_latency: bool = False,
) -> dict[str, float]:
    """Evaluate EquivariantHIPOrb under strict float32-highest precision on cached DFT structures."""
    if not structures:
        return {}
    prev_prec = torch.get_float32_matmul_precision()
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    prev_bf16 = model.head.use_bf16_gemms
    was_training = model.training

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.head.use_bf16_gemms = False
    model.eval()

    rows: list[dict[str, float]] = []
    latencies_ms: list[float] = []
    eager_stack = contextlib.ExitStack()
    eager_stack.enter_context(_temporary_eager_head(model.head))
    try:
        if measure_single_latency:
            # Warmup 2 passes
            for s in structures[:2]:
                g = refresh_message_vectors(
                    canonical_message_graph(model.adapter.from_ase_atoms_list([s.atoms], device=device))
                )
                _ = model(g)
            for s in structures:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                g = refresh_message_vectors(
                    canonical_message_graph(model.adapter.from_ase_atoms_list([s.atoms], device=device))
                )
                pred_h = model(g)[0]
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                rows.append(compare_pred_to_cached_dft(pred_h.double().cpu().numpy(), s))
        else:
            # Pack multiple DFT molecules into batches up to batch_max_atoms
            cur_batch: list[_CachedDFTStructure] = []
            cur_atoms = 0
            batches: list[list[_CachedDFTStructure]] = []
            for s in structures:
                if cur_batch and (cur_atoms + s.natoms > batch_max_atoms or len(cur_batch) >= 24):
                    batches.append(cur_batch)
                    cur_batch = []
                    cur_atoms = 0
                cur_batch.append(s)
                cur_atoms += s.natoms
            if cur_batch:
                batches.append(cur_batch)

            for b_list in batches:
                g = refresh_message_vectors(
                    canonical_message_graph(
                        model.adapter.from_ase_atoms_list([s.atoms for s in b_list], device=device)
                    )
                )
                sizes = torch.tensor([s.natoms for s in b_list], dtype=torch.long)
                preds = model.head(model.features(g, sizes=sizes))
                for p_mat, s in zip(preds, b_list, strict=True):
                    rows.append(compare_pred_to_cached_dft(p_mat.double().cpu().numpy(), s))
    finally:
        eager_stack.close()
        model.head.use_bf16_gemms = prev_bf16
        torch.set_float32_matmul_precision(prev_prec)
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        if was_training:
            model.train()

    summary = summarize_dft_rows(rows)
    if latencies_ms:
        summary["median_latency_ms"] = float(np.median(latencies_ms))
    return summary


@torch.no_grad()
def evaluate_teacher_loader(
    model: EquivariantHIPOrb,
    loader,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate against OMol25 OrbMol-v2 teacher Hessians + Haar SO(3) equivariance RMSE."""
    prev_prec = torch.get_float32_matmul_precision()
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    prev_bf16 = model.head.use_bf16_gemms
    was_training = model.training

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.head.use_bf16_gemms = False
    model.eval()

    all_rows: list[dict[str, float]] = []
    eager_stack_t = contextlib.ExitStack()
    eager_stack_t.enter_context(_temporary_eager_head(model.head))
    try:
        for batch in loader:
            molecules = [
                Atoms(numbers=z.numpy(), positions=x.numpy())
                for z, x in zip(batch["atomic_numbers"], batch["coords"], strict=True)
            ]
            for i, atoms in enumerate(molecules):
                atoms.info.update(charge=int(batch["charge"][i]), spin=int(batch["spin"][i]))
            n_atoms_each = len(molecules[0])
            sizes = torch.full((len(molecules),), n_atoms_each, dtype=torch.long)

            graph = refresh_message_vectors(
                canonical_message_graph(model.adapter.from_ase_atoms_list(molecules, device=device))
            )
            predicted = model.head(model.features(graph, sizes=sizes))
            predictions = torch.stack(predicted)
            target = unpack_hessian(batch["hessian_upper"].to(device), n_atoms_each)

            rotated = prepare_batch(batch, seed=0)
            graph_rot = refresh_message_vectors(
                canonical_message_graph(
                    model.adapter.from_ase_atoms_list(rotated["molecules"], device=device)
                )
            )
            rot_preds = torch.stack(model.head(model.features(graph_rot, sizes=sizes)))
            rotation = rotated["rotation"].contiguous().to(device)
            rot_errs = (
                (rot_preds - rotate_hessians(predictions, rotation))
                .square()
                .mean((-2, -1))
                .sqrt()
                .cpu()
                .tolist()
            )

            positions = batch["coords"].to(device=device, dtype=target.dtype)
            masses = torch.as_tensor(
                np.stack([a.get_masses() for a in molecules]), device=device, dtype=target.dtype
            )
            rows = batched_hessian_metrics(predictions, target, positions, masses)
            for row, r_err in zip(rows, rot_errs, strict=True):
                row["rotation_rmse"] = float(r_err)
                all_rows.append(row)
    finally:
        eager_stack_t.close()
        model.head.use_bf16_gemms = prev_bf16
        torch.set_float32_matmul_precision(prev_prec)
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        if was_training:
            model.train()

    if not all_rows:
        return {}
    keys = (
        "vibrational_relative_frobenius",
        "vibrational_mae",
        "eigenvalue_mae",
        "first_mode_abs_cosine",
        "low_subspace_overlap",
        "mae",
        "rmse",
        "rotation_rmse",
    )
    out: dict[str, float] = {"count": len(all_rows)}
    for k in keys:
        vals = [r[k] for r in all_rows if k in r]
        if vals:
            out[f"median_{k}"] = float(np.median(vals))
            out[f"mean_{k}"] = float(np.mean(vals))
    return out


@torch.no_grad()
def build_coherent_test_modes(
    positions: torch.Tensor,
    masses: torch.Tensor,
    node_owner: torch.Tensor,
    n_mols: int,
    step_seed: int,
) -> torch.Tensor:
    """Build K=12 unit mass-weighted test vectors Q in (N_total, 3, 12) across all packed molecules.

    Modes 0..2: Exact rigid-body rotational generators m_a^{1/2} (e_alpha x dx_a) -> rotational torque!
    Modes 3..8: 6 translation-free global affine breathing/quadrupole/shear modes.
    Modes 9..11: 3 translation- & rotation-free random low-frequency transverse spatial shear waves.
    """
    device = positions.device
    dtype = positions.dtype
    m = masses.to(dtype=dtype).clamp_min(1.0)
    sm = m.sqrt()  # (N,)

    # Center of mass per molecule
    m_tot = torch.zeros(n_mols, device=device, dtype=dtype).index_add_(0, node_owner, m).clamp_min(1e-8)
    mx = torch.zeros((n_mols, 3), device=device, dtype=dtype).index_add_(
        0, node_owner, m[:, None] * positions
    )
    com = mx / m_tot[:, None]
    dx = positions - com[node_owner]  # (N, 3)
    x, y, z = dx[:, 0], dx[:, 1], dx[:, 2]
    O = torch.zeros_like(x)

    # Modes 0..2: e_alpha x dx * sm -> orthonormalize via (B, 3, 3) inertia Gram matrix eigh!
    r0 = torch.stack((O, -z, y), dim=-1) * sm[:, None]
    r1 = torch.stack((z, O, -x), dim=-1) * sm[:, None]
    r2 = torch.stack((-y, x, O), dim=-1) * sm[:, None]
    rot_modes = torch.stack((r0, r1, r2), dim=-1)  # (N, 3, 3)

    rot_gram_atom = torch.bmm(rot_modes.transpose(1, 2), rot_modes)  # (N, 3, 3)
    rot_gram = torch.zeros((n_mols, 3, 3), device=device, dtype=torch.float64).index_add_(
        0, node_owner, rot_gram_atom.double()
    )
    evals, evecs = torch.linalg.eigh(0.5 * (rot_gram + rot_gram.transpose(-1, -2)))
    ev_max = evals[:, -1:].clamp_min(1e-12)
    keep_rot = (evals > 1e-8 * ev_max).to(torch.float64)
    rot_proj_mat = (evecs * (keep_rot * evals.clamp_min(1e-12).rsqrt())[:, None, :]).to(dtype)  # (B, 3, 3)
    rot_unit = torch.bmm(rot_modes, rot_proj_mat[node_owner])  # (N, 3, 3) strictly orthonormal per molecule!

    # Modes 3..8: 6 affine strain/shear modes
    a0 = dx
    a1 = torch.stack((x, -y, O), dim=-1)
    a2 = torch.stack((-x, -y, 2.0 * z), dim=-1)
    a3 = torch.stack((y, x, O), dim=-1)
    a4 = torch.stack((z, O, x), dim=-1)
    a5 = torch.stack((O, z, y), dim=-1)
    aff = torch.stack((a0, a1, a2, a3, a4, a5), dim=-1) * sm[:, None, None]  # (N, 3, 6)

    # Modes 9..11: 3 smooth transverse spatial shear waves
    gen = torch.Generator(device="cpu").manual_seed(int(step_seed) & 0x7FFFFFFFFFFFFFFF)
    k_raw = torch.randn((n_mols, 3, 3), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    k_hat = k_raw / k_raw.norm(dim=1, keepdim=True).clamp_min(1e-8)  # (B, 3, 3): (mol, xyz, mode)
    p_raw = torch.randn((n_mols, 3, 3), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    p_orth = p_raw - (p_raw * k_hat).sum(dim=1, keepdim=True) * k_hat
    p_hat = p_orth / p_orth.norm(dim=1, keepdim=True).clamp_min(1e-8)

    counts = torch.zeros(n_mols, device=device, dtype=dtype).index_add_(
        0, node_owner, torch.ones_like(m)
    ).clamp_min(1.0)
    rg_sq = (
        torch.zeros(n_mols, device=device, dtype=dtype).index_add_(
            0, node_owner, dx.square().sum(dim=-1)
        )
        / counts
    )
    rg = (rg_sq + 1.0).sqrt()  # (B,)
    phase = (math.pi * 0.5 / rg[node_owner, None]) * (dx[:, :, None] * k_hat[node_owner]).sum(dim=1)  # (N, 3)
    waves = (sm[:, None, None] * torch.sin(phase)[:, None, :]) * p_hat[node_owner]  # (N, 3, 3)

    vib = torch.cat((aff, waves), dim=-1)  # (N, 3, 9)

    # Two-pass modified Gram-Schmidt projection against all 6 orthonormal rigid modes (3 trans + 3 rot_unit)
    # eliminates FP32 cancellation magnification when a raw wave has small initial norm!
    for _ in range(2):
        trans_proj = (
            torch.zeros((n_mols, 3, 9), device=device, dtype=dtype).index_add_(
                0, node_owner, sm[:, None, None] * vib
            )
            / m_tot[:, None, None]
        )
        vib = vib - sm[:, None, None] * trans_proj[node_owner]

        # Project out orthonormal rot_unit (N, 3, 3) from all 9 vib modes simultaneously!
        rot_ov_atom = torch.bmm(rot_unit.transpose(1, 2), vib)  # (N, 3, 9)
        rot_ov = torch.zeros((n_mols, 3, 9), device=device, dtype=dtype).index_add_(
            0, node_owner, rot_ov_atom
        )  # (B, 3, 9)
        vib = vib - torch.bmm(rot_unit, rot_ov[node_owner])

        vib_sq = torch.zeros((n_mols, 9), device=device, dtype=dtype).index_add_(
            0, node_owner, vib.square().sum(dim=1)
        )
        vib_valid = (vib_sq > 1e-6).to(dtype)
        vib = vib * (vib_valid / vib_sq.clamp_min(1e-12).sqrt())[node_owner, None, :]

    return torch.cat((rot_unit, vib), dim=-1)  # (N, 3, 12)


def equivariant_packed_loss(
    pred_blocks: torch.Tensor,
    pred_diag: torch.Tensor,
    upper: torch.Tensor,
    rotation: torch.Tensor,
    positions: torch.Tensor,
    masses: torch.Tensor,
    indices: dict[str, torch.Tensor],
    n_mols: int,
    *,
    loss_mode: str = "composite",
    charb_eps: float = 1e-3,
    hvp_eps: float = 5e-4,
    lambda_rot: float = 0.5,
    lambda_hvp: float = 0.5,
    step_seed: int = 7,
    sync_metrics: bool = True,
    clean_teacher_eckart: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Compute physics-aligned block + multi-block coherent HVP/torque loss without dense matrices."""
    use_fused = (
        os.environ.get("HIP_ORB_FUSED_LOSS", "1") != "0"
        and not clean_teacher_eckart
        and loss_mode in ("composite", "mass_charbonnier")
        and pred_blocks.is_cuda
        and pred_blocks.dtype == torch.float32
        and pred_diag.dtype == torch.float32
        and upper.dtype == torch.float32
        and rotation.shape == (3, 3)
        and rotation.dtype == torch.float32
        and not (torch.is_grad_enabled() and rotation.requires_grad)
        and "sizes_gpu" in indices
    )
    if use_fused:
        from hip_orb.cartesian_kernels import fused_equivariant_composite_loss

        need_hvp = loss_mode != "mass_charbonnier" and (lambda_rot > 0.0 or lambda_hvp > 0.0)
        if need_hvp:
            q_modes = build_coherent_test_modes(
                positions, masses, indices["node_owner"], n_mols, step_seed=step_seed
            )
            inv_sm = masses.to(dtype=torch.float32).clamp_min(1.0).rsqrt()
            u_tilde = inv_sm[:, None, None] * q_modes.to(torch.float32)
        else:
            u_tilde = None
        tot_t, blk_t, rot_t, hvp_t, raw_rmse_t = fused_equivariant_composite_loss(
            pred_blocks,
            pred_diag,
            upper,
            rotation,
            masses,
            indices,
            n_mols,
            u_tilde=u_tilde,
            charb_eps=charb_eps,
            hvp_eps=hvp_eps,
            lambda_rot=lambda_rot,
            lambda_hvp=lambda_hvp,
        )
        if sync_metrics:
            return tot_t, {
                "loss": float(tot_t.detach()),
                "block_loss": float(blk_t.detach()),
                "rot_loss": float(rot_t.detach()) if need_hvp else 0.0,
                "hvp_loss": float(hvp_t.detach()) if need_hvp else 0.0,
                "raw_block_rmse": float(raw_rmse_t.detach()),
            }
        return tot_t, {
            "loss": tot_t.detach(),
            "block_loss": blk_t.detach(),
            "rot_loss": rot_t.detach(),
            "hvp_loss": hvp_t.detach(),
            "raw_block_rmse": raw_rmse_t.detach(),
        }

    target_blocks = rotate_hessians(upper[indices["pair_upper"]], rotation)
    target_diag = rotate_hessians(upper[indices["diag_upper"]], rotation)
    if clean_teacher_eckart:
        from hip_orb.v3_physics import project_packed_blocks_eckart

        with torch.no_grad():
            target_blocks, target_diag = project_packed_blocks_eckart(
                target_blocks,
                target_diag,
                positions,
                masses,
                indices["i"],
                indices["j"],
                indices["node_owner"],
                n_mols,
            )

    err_blocks = pred_blocks - target_blocks  # (P, 3, 3)
    err_diag = pred_diag - target_diag  # (N, 3, 3)

    # Always compute detached standard block_rmse for direct historical comparison
    with torch.no_grad():
        raw_pair_rmse = torch.linalg.vector_norm(err_blocks, dim=(1, 2)) / 3.0
        raw_diag_rmse = torch.linalg.vector_norm(err_diag, dim=(1, 2)) / 3.0
        raw_block_rmse_t = (raw_pair_rmse * indices["pair_weight"]).sum() + (
            raw_diag_rmse * indices["diag_weight"]
        ).sum()

    def _pack_terms(tot_t, blk_t, rot_t, hvp_t):
        if sync_metrics:
            return {
                "loss": float(tot_t.detach()),
                "block_loss": float(blk_t.detach()),
                "rot_loss": float(rot_t.detach()) if isinstance(rot_t, torch.Tensor) else float(rot_t),
                "hvp_loss": float(hvp_t.detach()) if isinstance(hvp_t, torch.Tensor) else float(hvp_t),
                "raw_block_rmse": float(raw_block_rmse_t),
            }
        z = tot_t.detach().new_zeros(())
        return {
            "loss": tot_t.detach(),
            "block_loss": blk_t.detach(),
            "rot_loss": rot_t.detach() if isinstance(rot_t, torch.Tensor) else z,
            "hvp_loss": hvp_t.detach() if isinstance(hvp_t, torch.Tensor) else z,
            "raw_block_rmse": raw_block_rmse_t.detach(),
        }

    if loss_mode == "block_rmse":
        pair_rmse = torch.linalg.vector_norm(err_blocks, dim=(1, 2)) / 3.0
        diag_rmse = torch.linalg.vector_norm(err_diag, dim=(1, 2)) / 3.0
        total = (pair_rmse * indices["pair_weight"]).sum() + (diag_rmse * indices["diag_weight"]).sum()
        return total, _pack_terms(total, total, 0.0, 0.0)

    if loss_mode == "mse":
        pair_mse = err_blocks.square().mean(dim=(1, 2))
        diag_mse = err_diag.square().mean(dim=(1, 2))
        total = (pair_mse * indices["pair_weight"]).sum() + (diag_mse * indices["diag_weight"]).sum()
        return total, _pack_terms(total, total, 0.0, 0.0)

    if loss_mode == "global_frob":
        i_idx = indices["i"]
        node_owner = indices["node_owner"]
        pair_owner = node_owner[i_idx]
        mol_err_sq = torch.zeros(n_mols, device=err_diag.device, dtype=torch.float64)
        mol_err_sq.index_add_(0, node_owner, err_diag.double().square().sum(dim=(1, 2)))
        if i_idx.numel() > 0:
            mol_err_sq.index_add_(0, pair_owner, 2.0 * err_blocks.double().square().sum(dim=(1, 2)))
        if "sizes_gpu" in indices:
            n_at = indices["sizes_gpu"].to(device=err_diag.device, dtype=torch.float64).clamp_min(1.0)
        else:
            n_at = (
                torch.zeros(n_mols, device=err_diag.device, dtype=torch.float64)
                .index_add_(0, node_owner, torch.ones_like(node_owner, dtype=torch.float64))
                .clamp_min(1.0)
            )
        mol_rmse = ((mol_err_sq / (9.0 * n_at.square())) + 1e-16).sqrt()
        total = mol_rmse.mean().to(dtype=err_diag.dtype)
        return total, _pack_terms(total, total, 0.0, 0.0)

    if loss_mode == "rel_frob":
        i_idx = indices["i"]
        node_owner = indices["node_owner"]
        pair_owner = node_owner[i_idx]
        mol_err_sq = torch.zeros(n_mols, device=err_diag.device, dtype=torch.float64)
        mol_tgt_sq = torch.zeros(n_mols, device=err_diag.device, dtype=torch.float64)
        mol_err_sq.index_add_(0, node_owner, err_diag.double().square().sum(dim=(1, 2)))
        mol_tgt_sq.index_add_(0, node_owner, target_diag.double().square().sum(dim=(1, 2)))
        if i_idx.numel() > 0:
            mol_err_sq.index_add_(0, pair_owner, 2.0 * err_blocks.double().square().sum(dim=(1, 2)))
            mol_tgt_sq.index_add_(0, pair_owner, 2.0 * target_blocks.double().square().sum(dim=(1, 2)))
        mol_rel = (mol_err_sq + 1e-16).sqrt() / mol_tgt_sq.sqrt().clamp_min(1e-6)
        total = mol_rel.mean().to(dtype=err_diag.dtype)
        return total, _pack_terms(total, total, 0.0, 0.0)

    # Hybrid Mass-Weighted Charbonnier + 0.5*MAE Pair/Diag Loss
    i_idx = indices["i"]
    j_idx = indices["j"]
    node_owner = indices["node_owner"]
    pair_owner = node_owner[i_idx]

    inv_sqrt_m = masses.to(dtype=err_diag.dtype).clamp_min(1.0).rsqrt()
    # Blended mass factor: 0.5 + 0.5 * 12 / sqrt(m_a m_b) -> 1.0 for C-C, 2.23 for C-H, 6.45 for H-H
    w_mass_pair = 0.5 + 6.0 * (inv_sqrt_m[i_idx] * inv_sqrt_m[j_idx])
    w_mass_diag = 0.5 + 6.0 * (inv_sqrt_m * inv_sqrt_m)

    base_pw = indices["pair_weight"] * w_mass_pair
    base_dw = indices["diag_weight"] * w_mass_diag
    # Normalize per molecule so each molecule contributes 1 / B total weight
    mol_w_sum = torch.zeros(n_mols, device=err_diag.device, dtype=err_diag.dtype)
    if i_idx.numel() > 0:
        mol_w_sum.index_add_(0, pair_owner, base_pw)
    mol_w_sum.index_add_(0, node_owner, base_dw)
    mol_norm = (1.0 / float(n_mols)) / mol_w_sum.clamp_min(1e-12)
    pw = base_pw * mol_norm[pair_owner]
    dw = base_dw * mol_norm[node_owner]

    eps2 = charb_eps * charb_eps
    if i_idx.numel() > 0:
        pair_charb = torch.sqrt(err_blocks.square().mean(dim=(1, 2)) + eps2) - charb_eps
        pair_l1 = err_blocks.abs().mean(dim=(1, 2))
        pair_term = ((pair_charb + 0.5 * pair_l1) * pw).sum()
    else:
        pair_term = err_diag.new_zeros(())
    diag_charb = torch.sqrt(err_diag.square().mean(dim=(1, 2)) + eps2) - charb_eps
    diag_l1 = err_diag.abs().mean(dim=(1, 2))
    diag_term = ((diag_charb + 0.5 * diag_l1) * dw).sum()
    block_loss = pair_term + diag_term

    if loss_mode == "mass_charbonnier" or (lambda_rot <= 0.0 and lambda_hvp <= 0.0):
        return block_loss, _pack_terms(block_loss, block_loss, 0.0, 0.0)

    # Sparse Multi-Block Coherent HVP & Rotational-Torque Action Loss
    Q_modes = build_coherent_test_modes(positions, masses, node_owner, n_mols, step_seed=step_seed)  # (N, 3, 12)
    U_tilde = inv_sqrt_m[:, None, None] * Q_modes  # (N, 3, 12)

    y = torch.bmm(err_diag, U_tilde)  # (N, 3, 12)
    if i_idx.numel() > 0:
        y.index_add_(0, i_idx, torch.bmm(err_blocks, U_tilde[j_idx]))
        y.index_add_(0, j_idx, torch.bmm(err_blocks.transpose(1, 2), U_tilde[i_idx]))
    r_mw = inv_sqrt_m[:, None, None] * y  # (N, 3, 12) in eV / (amu * A^2)

    mode_sq = torch.zeros((n_mols, 12), device=err_diag.device, dtype=err_diag.dtype).index_add_(
        0, node_owner, r_mw.square().sum(dim=1)
    )
    mode_charb = torch.sqrt(mode_sq + hvp_eps * hvp_eps) - hvp_eps  # (B, 12)
    rot_loss = mode_charb[:, :3].mean()
    hvp_loss = mode_charb[:, 3:].mean()

    total = block_loss + float(lambda_rot) * rot_loss + float(lambda_hvp) * hvp_loss
    return total, _pack_terms(total, block_loss, rot_loss, hvp_loss)


def cosine_warmup_lr(step: int, peak_lr: float, max_steps: int, warmup_steps: int, min_lr_ratio: float = 0.05) -> float:
    if step <= warmup_steps:
        return peak_lr * (step / max(1, warmup_steps))
    if step >= max_steps:
        return peak_lr * min_lr_ratio
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


class _StridedRankBatchSampler:
    """Shard a batch sampler across DDP ranks with exact equal iteration count per epoch."""

    def __init__(self, base_sampler, rank: int, world_size: int, skip_steps: int = 0):
        self.base_sampler = base_sampler
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.skip_steps = int(skip_steps)

    def __len__(self) -> int:
        total_steps = len(self.base_sampler) // self.world_size
        return max(0, total_steps - self.skip_steps)

    def __iter__(self):
        usable = (len(self.base_sampler) // self.world_size) * self.world_size
        start_idx = self.skip_steps * self.world_size + self.rank
        for idx, batch in enumerate(self.base_sampler):
            if idx >= usable:
                break
            if idx >= start_idx and (idx % self.world_size) == self.rank:
                yield batch


def _load_subset_uids(manifest_path: Path | None, subset_key: str | None) -> np.ndarray | None:
    if manifest_path is None:
        return None
    if not manifest_path.exists():
        raise FileNotFoundError(f"Subset manifest not found: {manifest_path}")
    if manifest_path.suffix == ".npy":
        return np.sort(np.load(manifest_path, allow_pickle=False).astype(np.int64))
    with np.load(manifest_path, allow_pickle=False) as d:
        key = subset_key if subset_key else (next(iter(d.keys())) if len(d.keys()) == 1 else "")
        if not key or key not in d:
            raise KeyError(f"Subset key {subset_key!r} not in {manifest_path} (available: {list(d.keys())})")
        return np.sort(d[key].astype(np.int64))


def packed_eq_step(
    model: EquivariantHIPOrb,
    optimizer: torch.optim.Optimizer,
    ema: EMAHead | None,
    batch: dict,
    device: torch.device,
    *,
    step_seed: int,
    loss_mode: str = "composite",
    lambda_rot: float = 0.5,
    lambda_hvp: float = 0.5,
    grad_clip: float = 5.0,
    head_runner: torch.nn.Module | None = None,
    base_ema: EMAHead | None = None,
    hessian_loss_weight: float = 1.0,
    energy_loss_weight: float = 0.0,
    forces_loss_weight: float = 0.0,
    rotational_grad_weight: float = 0.0,
    base_loss_mode: str = "orbmol_native",
    clean_teacher_eckart: bool = False,
) -> tuple[dict[str, torch.Tensor], int, int]:
    if "rotated_coords" not in batch:
        batch = prepare_packed(batch, seed=step_seed)
    sizes_tuple = tuple(int(x) for x in batch["sizes"].tolist())
    n_mols = len(sizes_tuple)
    n_atoms = sum(sizes_tuple)

    graph = packed_graph(batch, model.adapter, device)
    pre_ix = batch.get("compact_indices")
    if pre_ix is not None:
        indices = {
            k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in pre_ix.items()
        }
    else:
        indices = compact_indices(sizes_tuple, str(device))

    train_base = bool(getattr(model, "_train_base", False))
    need_ef = train_base and (energy_loss_weight > 0 or forces_loss_weight > 0 or rotational_grad_weight > 0)
    base_out = model.base(graph) if need_ef else None

    feature = model.features(graph, sizes=batch["sizes"], base_out=base_out)
    feature.packed_layout = indices

    runner_mod = model.head if head_runner is None else head_runner
    pred_blocks, pred_diag = runner_mod(feature, as_tensor="pair-blocks")
    upper = batch["hessian_upper"].to(device, non_blocking=True)
    rotation = batch["rotation"].to(device, non_blocking=True)
    masses = atomic_mass_table(str(device))[graph.node_features["atomic_numbers"].long()]

    h_loss, terms = equivariant_packed_loss(
        pred_blocks,
        pred_diag,
        upper,
        rotation,
        feature.positions,
        masses,
        indices,
        n_mols,
        loss_mode=loss_mode,
        lambda_rot=lambda_rot,
        lambda_hvp=lambda_hvp,
        step_seed=step_seed,
        sync_metrics=False,
        clean_teacher_eckart=clean_teacher_eckart,
    )

    if train_base:
        loss = float(hessian_loss_weight) * h_loss
        terms["h_loss"] = h_loss.detach()
        if energy_loss_weight > 0 and base_out is not None:
            energy_head = model.base.heads[model.base.energy_name]
            interaction_pred = base_out[model.base.energy_name].reshape(-1)
            target_energy = batch["energy"].to(device=device, dtype=torch.float64, non_blocking=True).reshape(-1)
            reference = energy_head.reference(graph.atomic_numbers, graph.n_node).reshape(-1).double()
            interaction_target = (target_energy - reference).to(interaction_pred.dtype)
            if base_loss_mode == "orbmol_native":
                from orb_models.common.models.graph_regressor import mean_error

                norm_target = energy_head._normalize(interaction_target, graph, online=False)
                norm_pred = energy_head._normalize(interaction_pred, graph, online=False)
                e_loss = mean_error(norm_pred, norm_target, energy_head.loss_type)
            else:
                energy_err_per_atom = (interaction_pred - interaction_target) / graph.n_node.to(interaction_pred.dtype)
                e_loss = torch.nn.functional.huber_loss(
                    energy_err_per_atom, torch.zeros_like(energy_err_per_atom), delta=0.01
                )
            loss = loss + float(energy_loss_weight) * e_loss
            terms["e_loss"] = e_loss.detach()
        if forces_loss_weight > 0 and base_out is not None:
            pred_forces = base_out[model.base.grad_forces_name]
            forces = batch["forces"].to(device=device, dtype=torch.float64, non_blocking=True)
            target_forces = (forces @ rotation.double().T).to(pred_forces.dtype)
            if base_loss_mode == "orbmol_native":
                from orb_models.forcefield.models.loss import forces_loss_function

                norm = model.base.grad_forces_normalizer
                was_online = norm.online
                norm.online = False
                try:
                    f_loss = forces_loss_function(
                        raw_pred=pred_forces,
                        raw_target=target_forces,
                        raw_gold_target=target_forces,
                        name=model.base.forces_name,
                        normalizer=norm,
                        n_node=graph.n_node,
                        fix_atoms=graph.fix_atoms,
                        loss_type=model.base.forces_loss_type,
                        training=False,
                    ).loss
                finally:
                    norm.online = was_online
            else:
                f_loss = torch.nn.functional.huber_loss(pred_forces, target_forces, delta=0.01)
            loss = loss + float(forces_loss_weight) * f_loss
            terms["f_loss"] = f_loss.detach()
        if rotational_grad_weight > 0 and base_out is not None and model.base.grad_rotation_name in base_out:
            r_grad_loss = torch.linalg.norm(base_out[model.base.grad_rotation_name], dim=(1, 2)).mean()
            loss = loss + float(rotational_grad_weight) * r_grad_loss
            terms["rot_grad_loss"] = r_grad_loss.detach()
        terms["loss"] = loss.detach()
        grad_params = [p for p in model.parameters() if p.requires_grad]
    else:
        loss = h_loss
        grad_params = list(model.head.parameters())

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if train_base and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        req_base = [p for p in model.base.parameters() if p.requires_grad]
        if req_base:
            grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in req_base]
            flat = torch._utils._flatten_dense_tensors(grads)
            dist.all_reduce(flat, op=dist.ReduceOp.AVG)
            for p, synced in zip(req_base, torch._utils._unflatten_dense_tensors(flat, grads), strict=True):
                if p.grad is None:
                    p.grad = synced
                else:
                    p.grad.copy_(synced)
    grad_norm_t = torch.nn.utils.clip_grad_norm_(grad_params, grad_clip)
    for p in grad_params:
        if p.grad is not None:
            p.grad.nan_to_num_(0.0, 0.0, 0.0)

    optimizer.step()
    if ema is not None:
        ema.update(model.head)
    if base_ema is not None and train_base:
        base_ema.update(model.base)
    terms["grad_norm"] = grad_norm_t.detach()
    return terms, n_mols, n_atoms


def _sample_calibration_molecules(dataset: OrbMolDataset, n_samples: int = 64, seed: int = 42) -> list[Atoms]:
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(len(dataset), size=min(n_samples, len(dataset)), replace=False))
    mols = []
    for idx in chosen:
        s = dataset[int(idx)]
        a = Atoms(numbers=s["atomic_numbers"], positions=s["coords"])
        a.info.update(charge=int(s["charge"]), spin=int(s["spin"]))
        mols.append(a)
    dataset.close()
    return mols


def save_eq_checkpoint(
    path: Path,
    model: EquivariantHIPOrb,
    optimizer: torch.optim.Optimizer,
    ema: EMAHead | None,
    *,
    step: int,
    epoch: int,
    best_dft_rel_frob: float,
    best_teacher_rel_frob: float,
    base_ema: EMAHead | None = None,
    extra: dict | None = None,
) -> None:
    tmp = path.with_suffix(".tmp")
    payload = {
        "step": int(step),
        "epoch": int(epoch),
        "head_config": dict(model.head.config),
        "head": model.head.state_dict(),
        "optimizer": optimizer.state_dict(),
        "ema": ema.state_dict() if ema is not None else None,
        "best_dft_rel_frob": float(best_dft_rel_frob),
        "best_teacher_rel_frob": float(best_teacher_rel_frob),
    }
    if getattr(model, "_train_base", False):
        payload["train_base"] = True
        payload["base"] = model.base.state_dict()
        payload["base_ema"] = base_ema.state_dict() if base_ema is not None else None
    if extra:
        payload.update(extra)
    torch.save(payload, tmp)
    tmp.replace(path)


def _env_path(*names: str) -> Path | None:
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return Path(val)
    return None


def main() -> None:
    def_train_idx = _env_path("HIP_TRAIN_INDEX")
    def_val_idx = _env_path("HIP_VALIDATION_INDEX")
    def_weights = _env_path("HIP_ORB_WEIGHTS_PATH", "HIP_STEP_CHECKPOINT")
    def_out = _env_path("HIP_TRAIN_OUTPUT")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-index", type=Path, default=def_train_idx, required=(def_train_idx is None))
    parser.add_argument("--validation-index", type=Path, default=def_val_idx, required=(def_val_idx is None))
    parser.add_argument("--weights-path", type=Path, default=def_weights, required=(def_weights is None))
    parser.add_argument("--output", type=Path, default=def_out, required=(def_out is None))
    parser.add_argument("--dft-val-npz", type=Path, default=_env_path("HIP_DFT_VAL_NPZ"))
    parser.add_argument("--dft-dev-ids", type=Path, default=_env_path("HIP_DFT_DEV_IDS"))
    parser.add_argument("--dft-large-npz", type=Path, default=_env_path("HIP_DFT_LARGE_NPZ"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--init-weights", type=Path, default=None)

    # Model architecture hyperparameters
    parser.add_argument("--arch", choices=("so2", "cartesian"), default="so2")
    parser.add_argument("--channels", type=int, default=192)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--msg-cutoff", type=float, default=7.0)
    parser.add_argument("--readout-cutoff", type=float, default=12.0)
    parser.add_argument("--decay-scale", type=float, default=3.5)
    parser.add_argument("--charge-flux-cutoff", type=float, default=6.0)
    parser.add_argument("--no-charge-flux", action="store_true")
    parser.add_argument("--no-zbl", action="store_true")
    parser.add_argument("--num-orb-layers", type=int, default=3)
    parser.add_argument("--readout-hidden", type=int, default=384)
    parser.add_argument("--readout-version", type=int, choices=(1, 2), default=1)
    parser.add_argument("--born-huang-basis", action="store_true", help="Enforce exact structural Born-Huang rotational & translational zero modes")
    parser.add_argument("--charge-response-v2", action="store_true", help="Use strictly O(N) local bond charge-transfer + 2nd-order phi nabla^2 q")
    parser.add_argument("--num-angular-channels", type=int, default=8, help="Number of 3-body star-Eckart angular spring channels per atom")
    parser.add_argument("--clean-teacher-eckart", action="store_true", help="Pre-project OrbMol-v2 teacher targets onto symmetric mass-weighted Eckart vibrational subspace")
    parser.add_argument("--use-bf16-gemms", action="store_true")
    parser.add_argument("--no-scalar-gates", action="store_true")
    parser.add_argument("--gate-calibration-samples", type=int, default=64)
    parser.add_argument("--gate-slope", type=float, default=4.0)

    # Optimization & loss hyperparameters
    parser.add_argument(
        "--loss-mode",
        choices=("composite", "mass_charbonnier", "block_rmse", "mse", "global_frob", "rel_frob"),
        default="composite",
    )
    parser.add_argument("--lambda-rot", type=float, default=0.5)
    parser.add_argument("--lambda-hvp", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.04)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--max-steps", type=int, default=300000)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--ema-decay", type=float, default=0.9995)
    parser.add_argument("--session-duration-seconds", type=float, default=None)
    parser.add_argument(
        "--save-every-seconds",
        type=float,
        default=1800.0,
        help="In-process periodic checkpointing interval (keeps Python, worker caches, and torch.compile alive)",
    )
    parser.add_argument("--compile-backbone", action="store_true", help="torch.compile frozen OrbMol-v2 GNS backbone")
    parser.add_argument("--compile-head", action="store_true", help="torch.compile pure-PyTorch head submodules")

    # DataLoader & batching settings (None -> hardware-aware defaults: 1536/56/4.5M on L40S sm_89, 1152/40/4.0M elsewhere)
    parser.add_argument("--batch-max-atoms", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-hessian-elements", type=int, default=None)
    parser.add_argument("--batch-window-shards", type=int, default=16)
    parser.add_argument("--min-atoms", type=int, default=2)
    parser.add_argument("--max-atoms", type=int, default=350)
    parser.add_argument("--subset-manifest", type=Path, default=None, help="Optional .npz/.npy of allowed global UIDs")
    parser.add_argument("--subset-key", type=str, default=None, help="Key inside --subset-manifest .npz")
    parser.add_argument("--uid-table", type=Path, default=_env_path("HIP_ORB_UID_TABLE"), help="Precomputed 10.8M int64 orb_uid_table.npy")
    parser.add_argument("--train-base", action="store_true", help="Unfreeze OrbMol-v2 backbone for H-only or joint E+F+H training")
    parser.add_argument("--base-lr", type=float, default=None, help="Backbone peak LR when --train-base is enabled (default 0.1 * --lr)")
    parser.add_argument("--hessian-loss-weight", type=float, default=1.0)
    parser.add_argument("--energy-loss-weight", type=float, default=0.0)
    parser.add_argument("--forces-loss-weight", type=float, default=0.0)
    parser.add_argument("--rotational-grad-weight", type=float, default=0.0)
    parser.add_argument("--base-loss-mode", choices=("orbmol_native", "huber"), default="orbmol_native")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--loader-cache-mib", type=int, default=512)
    parser.add_argument("--loader-open-files", type=int, default=12)
    parser.add_argument("--prefetch-factor", type=int, default=2)

    # Logging & validation intervals
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--val-every", type=int, default=10000)
    parser.add_argument("--early-val-steps", type=str, default="1000,2500,5000")
    parser.add_argument("--milestone-every", type=int, default=25000)
    parser.add_argument("--teacher-val-samples", type=int, default=512)
    parser.add_argument(
        "--selection-metric",
        choices=("relative_frobenius", "hessian_mae"),
        default="relative_frobenius",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp:
        import torch.distributed as dist

        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            timeout=datetime.timedelta(minutes=30),
            device_id=torch.device(f"cuda:{local_rank}"),
        )
        device = torch.device(f"cuda:{local_rank}")
    else:
        dist = None
        device = torch.device(args.device)

    from hip_orb.cartesian_kernels import is_sm89

    on_sm89 = device.type == "cuda" and is_sm89(device)
    if args.batch_max_atoms is None:
        args.batch_max_atoms = 1536 if on_sm89 else 1152
    if args.batch_size is None:
        args.batch_size = 56 if on_sm89 else 40
    if args.max_hessian_elements is None:
        args.max_hessian_elements = 4_500_000 if on_sm89 else 4_000_000

    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(2)

    # Enable A100 TF32 Tensor Cores during training; strict validations override temporarily to highest
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if rank == 0:
        print(
            f"[HIP-Orb] Initializing arch={args.arch} model on {device} (world_size={world_size})...",
            flush=True,
        )
    if args.arch == "cartesian":
        from hip_orb.cartesian_tensor_head import CartesianTensorHIPOrb as ModelCls
    else:
        ModelCls = EquivariantHIPOrb
    extra_arch_kwargs = (
        {
            "readout_version": args.readout_version,
            "born_huang_basis": args.born_huang_basis,
            "charge_response_v2": args.charge_response_v2,
            "num_angular_channels": args.num_angular_channels,
        }
        if args.arch == "cartesian"
        else {}
    )
    model = ModelCls.pretrained(
        device=str(device),
        precision="float32-high",
        weights_path=args.weights_path,
        channels=args.channels,
        num_layers=args.num_layers,
        msg_cutoff=args.msg_cutoff,
        readout_cutoff=args.readout_cutoff,
        decay_scale=args.decay_scale,
        charge_flux_cutoff=args.charge_flux_cutoff,
        use_charge_flux=not args.no_charge_flux,
        use_zbl=not args.no_zbl,
        num_orb_layers=args.num_orb_layers,
        readout_hidden=args.readout_hidden,
        use_bf16_gemms=args.use_bf16_gemms,
        **extra_arch_kwargs,
    )
    # Re-assert training TF32 settings after Orb constructor
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if args.clean_teacher_eckart:
        model.head.config["clean_teacher_eckart"] = True
    if args.train_base:
        model.set_train_base(True)
    need_ef = bool(
        args.train_base
        and (args.energy_loss_weight > 0 or args.forces_loss_weight > 0 or args.rotational_grad_weight > 0)
    )
    n_head_params = sum(p.numel() for p in model.head.parameters() if p.requires_grad)
    n_base_params = sum(p.numel() for p in model.base.parameters() if p.requires_grad)
    n_params = n_head_params + n_base_params
    if rank == 0:
        print(
            f"[EquivariantHIPOrb] Trainable params: head={n_head_params:,} ({n_head_params/1e6:.2f}M), "
            f"base={n_base_params:,} ({n_base_params/1e6:.2f}M, train_base={args.train_base}, need_ef={need_ef})",
            flush=True,
        )

    # Build datasets
    train_ds = OrbMolDataset(
        args.train_index,
        training_only=not need_ef,
        cache_mode="arrays",
        cache_bytes=args.loader_cache_mib << 20,
        max_open=args.loader_open_files,
    )
    allowed_uids = _load_subset_uids(args.subset_manifest, args.subset_key)
    uid_table = (
        np.load(args.uid_table, mmap_mode="r")
        if (allowed_uids is not None and args.uid_table is not None and args.uid_table.exists())
        else None
    )
    train_ds.filter_subset(
        min_atoms=args.min_atoms,
        max_atoms=args.max_atoms,
        allowed_uids=allowed_uids,
        uid_table=uid_table,
    )

    def _build_sampler():
        plan_path = args.output / "batch_plan.npz"
        try:
            return BalancedBatchSampler(
                train_ds,
                max_atoms=args.batch_max_atoms,
                batch_size=args.batch_size,
                max_hessian_elements=args.max_hessian_elements,
                window_shards=args.batch_window_shards,
                seed=args.seed,
                order="locality",
                cache_path=plan_path,
            )
        except ValueError:
            if rank == 0 and plan_path.exists():
                plan_path.unlink(missing_ok=True)
            return BalancedBatchSampler(
                train_ds,
                max_atoms=args.batch_max_atoms,
                batch_size=args.batch_size,
                max_hessian_elements=args.max_hessian_elements,
                window_shards=args.batch_window_shards,
                seed=args.seed,
                order="locality",
                cache_path=plan_path if rank == 0 else None,
            )

    if rank == 0:
        sampler = _build_sampler()
        print(f"[BatchPlan] {len(sampler):,} packed batches per epoch", flush=True)
    if is_ddp:
        dist.barrier()
    if rank != 0:
        sampler = _build_sampler()

    teacher_val_loader = []
    dft_dev895: list[_CachedDFTStructure] = []
    dft_holdout: list[_CachedDFTStructure] = []
    dft_large36: list[_CachedDFTStructure] = []

    if rank == 0:
        # Keep teacher validation across the FULL [2, 350] atom domain even when training on a size-truncated subset!
        val_ds = OrbMolDataset(args.validation_index, training_only=False, cache_mode="arrays")
        val_ds.filter_subset(min_atoms=2, max_atoms=350)
        print(
            f"[Dataset] Train: {len(train_ds):,} samples ({len(train_ds.paths):,} shards) | "
            f"Val: {len(val_ds):,} samples",
            flush=True,
        )
        t_tv = time.perf_counter()
        teacher_val_loader = list(
            make_loader(
                val_ds,
                batch_size=16,
                max_hessian_elements=4_000_000,
                max_samples=args.teacher_val_samples,
                uniform_samples=True,
                workers=0,
                seed=args.seed,
                pin_memory=False,
            )
        )
        val_ds.close()
        print(
            f"[TeacherVal] Cached {len(teacher_val_loader)} validation batches in {time.perf_counter()-t_tv:.1f}s",
            flush=True,
        )
        if args.dft_val_npz is not None and args.dft_val_npz.exists():
            t_dft = time.perf_counter()
            all_dft_val = load_cached_dft_npz(args.dft_val_npz)
            if args.dft_dev_ids is not None and args.dft_dev_ids.exists():
                dev_set = set(json.loads(args.dft_dev_ids.read_text()))
                dft_dev895 = [s for s in all_dft_val if s.omol_index in dev_set]
                dft_holdout = [s for s in all_dft_val if s.omol_index not in dev_set]
            else:
                dft_dev895 = all_dft_val
            print(
                f"[DFT Val] Pre-decomposed {len(all_dft_val)} structures "
                f"(dev={len(dft_dev895)}, holdout={len(dft_holdout)}) in {time.perf_counter()-t_dft:.1f}s",
                flush=True,
            )
        if args.dft_large_npz is not None and args.dft_large_npz.exists():
            t_lg = time.perf_counter()
            dft_large36 = load_cached_dft_npz(args.dft_large_npz)
            print(
                f"[DFT Large36] Pre-decomposed {len(dft_large36)} structures in {time.perf_counter()-t_lg:.1f}s",
                flush=True,
            )

    fused_ok = device.type == "cuda"
    base_lr = float(args.base_lr) if args.base_lr is not None else float(args.lr) * 0.1
    if args.train_base:
        head_params = [p for p in model.head.parameters() if p.requires_grad]
        base_params = [p for p in model.base.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [
                {"params": head_params, "lr": args.lr, "lr_scale": 1.0},
                {"params": base_params, "lr": base_lr, "lr_scale": base_lr / max(args.lr, 1e-12)},
            ],
            lr=args.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.0,
            fused=fused_ok,
        )
    else:
        optimizer = torch.optim.AdamW(
            [{"params": list(model.head.parameters()), "lr": args.lr, "lr_scale": 1.0}],
            lr=args.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.0,
            fused=fused_ok,
        )
    ema = EMAHead(model.head, decay=args.ema_decay) if args.ema_decay > 0 else None
    base_ema = EMAHead(model.base, decay=args.ema_decay) if (args.train_base and args.ema_decay > 0) else None

    start_step = 0
    start_epoch = 0
    best_dft_rel_frob = float("inf")
    best_teacher_rel_frob = float("inf")

    resume_path = args.resume
    if resume_path is None and (args.output / "checkpoint_latest.pt").exists():
        resume_path = args.output / "checkpoint_latest.pt"

    def _write_stage1_status(cur_step: int, cur_epoch: int) -> None:
        if rank != 0:
            return
        st_tmp = args.output / "stage1_status.json.tmp"
        st_payload = {
            "step": int(cur_step),
            "max_steps": int(args.max_steps),
            "epoch": int(cur_epoch),
            "training_complete": bool(cur_step >= args.max_steps),
            "best_dft_rel_frob": float(best_dft_rel_frob),
            "best_teacher_rel_frob": float(best_teacher_rel_frob),
        }
        st_tmp.write_text(json.dumps(st_payload, indent=2) + "\n")
        st_tmp.replace(args.output / "stage1_status.json")

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.head.load_state_dict(ckpt["head"], strict=True)
        if args.train_base and "base" in ckpt:
            model.base.load_state_dict(ckpt["base"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        if ema is not None and ckpt.get("ema") is not None:
            ema.load_state_dict(ckpt["ema"], device=device)
        if base_ema is not None and ckpt.get("base_ema") is not None:
            base_ema.load_state_dict(ckpt["base_ema"], device=device)
        start_step = int(ckpt.get("step", 0))
        start_epoch = int(ckpt.get("epoch", 0))
        best_dft_rel_frob = float(ckpt.get("best_dft_rel_frob", float("inf")))
        best_teacher_rel_frob = float(ckpt.get("best_teacher_rel_frob", float("inf")))
        print(
            f"[Resume] Loaded {resume_path} at step={start_step}, epoch={start_epoch}, "
            f"best_dft_rel_frob={best_dft_rel_frob:.6f}",
            flush=True,
        )
        if start_step >= args.max_steps:
            _write_stage1_status(start_step, start_epoch)
            if rank == 0:
                print(
                    f"[Done] Already reached step={start_step} >= max_steps={args.max_steps}; exiting cleanly.",
                    flush=True,
                )
            if is_ddp:
                dist.destroy_process_group()
            return
    elif args.init_weights is not None and args.init_weights.exists():
        ckpt = torch.load(args.init_weights, map_location=device, weights_only=False)
        state = ckpt.get("head", ckpt) if isinstance(ckpt, dict) else ckpt
        model.head.load_state_dict(state, strict=True)
        if isinstance(ckpt, dict) and ckpt.get("ema") is not None and "shadow" in ckpt["ema"]:
            with torch.no_grad():
                for name, param in model.head.named_parameters():
                    if name in ckpt["ema"]["shadow"]:
                        param.copy_(ckpt["ema"]["shadow"][name].to(device=device, dtype=param.dtype))
            print(f"[Init] Loaded EMA head weights from {args.init_weights} (step={ckpt.get('step')})", flush=True)
        else:
            print(f"[Init] Loaded raw head weights from {args.init_weights}", flush=True)
        if args.train_base and isinstance(ckpt, dict) and "base" in ckpt:
            model.base.load_state_dict(ckpt["base"], strict=True)
        if ema is not None:
            ema = EMAHead(model.head, decay=args.ema_decay)
        if base_ema is not None:
            base_ema = EMAHead(model.base, decay=args.ema_decay)

    # Calibrate Peter-Weyl SO(3) scalar purity gates once if not yet calibrated
    if not args.no_scalar_gates and not bool(model.head.gates_calibrated.item()):
        if rank == 0:
            t_cal = time.perf_counter()
            cal_mols = _sample_calibration_molecules(
                train_ds, n_samples=args.gate_calibration_samples, seed=args.seed
            )
            gate_stats = calibrate_orb_scalar_gates(
                model, cal_mols, n_rotations=16, slope=args.gate_slope, seed=args.seed
            )
            print(
                f"[ScalarGates] Calibrated in {time.perf_counter()-t_cal:.1f}s: {json.dumps(gate_stats)}",
                flush=True,
            )
        if is_ddp:
            dist.broadcast(model.head.orb_node_gates, src=0)
            dist.broadcast(model.head.orb_edge_gate, src=0)
            dist.broadcast(model.head.gates_calibrated, src=0)

    if is_ddp and (args.compile_backbone or args.compile_head):
        torch._dynamo.config.optimize_ddp = False
    if args.compile_backbone and not args.train_base and hasattr(model, "enable_compiled_backbone"):
        if rank == 0:
            print("[Compile] Enabling torch.compile(dynamic=True, fullgraph=True) on frozen OrbMol-v2 backbone...", flush=True)
        model.enable_compiled_backbone()
    if args.compile_head and hasattr(model.head, "enable_compiled_submodules"):
        if rank == 0:
            print("[Compile] Enabling in-place torch.compile(dynamic=True) on head FFN/linear/norm/MLP blocks...", flush=True)
        model.head.enable_compiled_submodules()

    if is_ddp:
        head_runner: torch.nn.Module = torch.nn.parallel.DistributedDataParallel(
            model.head, device_ids=[local_rank], find_unused_parameters=False
        )
    else:
        head_runner = model.head

    if rank == 0:
        config_record = {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        }
        config_record["world_size"] = world_size
        config_record["trainable_params"] = n_params
        config_record["head_config"] = model.head.config
        (args.output / "config.json").write_text(json.dumps(config_record, indent=2))

    early_val_set = {
        int(x.strip()) for x in args.early_val_steps.split(",") if x.strip()
    }
    metrics_log_path = args.output / "metrics.jsonl"
    session_start = time.perf_counter()
    step = start_step
    epoch = start_epoch

    def run_validation_and_checkpoint(cur_step: int, cur_epoch: int, tag: str = "periodic") -> None:
        nonlocal best_dft_rel_frob, best_teacher_rel_frob
        t_v0 = time.perf_counter()
        ctx_h = ema.average_parameters(model.head) if ema is not None else contextlib.nullcontext()
        ctx_b = base_ema.average_parameters(model.base) if base_ema is not None else contextlib.nullcontext()
        with ctx_h, ctx_b:
            teacher_res = evaluate_teacher_loader(model, teacher_val_loader, device)
            if args.train_base and teacher_val_loader:
                # Measure backbone Energy MAE (meV/atom) & Force MAE (meV/A) drift vs OrbMol-v2 teacher labels
                e_errs, f_errs = [], []
                was_tr = model.training
                model.eval()
                try:
                    for tb in teacher_val_loader:
                        if "energy" not in tb or "forces" not in tb:
                            break
                        mols_t = []
                        z_b = tb["atomic_numbers"].numpy()
                        c_b = tb["coords"].numpy()
                        q_b = tb["charge"].numpy()
                        s_b = tb["spin"].numpy()
                        for zi, ci, qi, si in zip(z_b, c_b, q_b, s_b, strict=True):
                            mols_t.append(Atoms(numbers=zi, positions=ci, info={"charge": int(qi), "spin": int(si)}))
                        g_t = refresh_message_vectors(
                            canonical_message_graph(model.adapter.from_ase_atoms_list(mols_t, device=device))
                        )
                        with torch.enable_grad():
                            ef_t = model.base(g_t)
                        e_pred = ef_t[model.base.energy_name].detach().double().cpu().reshape(-1)
                        e_ref = model.base.heads[model.base.energy_name].reference(g_t.atomic_numbers, g_t.n_node).detach().double().cpu().reshape(-1)
                        e_tot = e_pred + e_ref
                        e_tgt = tb["energy"].double().reshape(-1)
                        n_at = float(z_b.shape[1])
                        e_errs.extend(((e_tot - e_tgt).abs() * 1000.0 / n_at).tolist())
                        f_pred = ef_t[model.base.grad_forces_name].detach().double().cpu().reshape(-1, 3)
                        f_tgt = tb["forces"].double().reshape(-1, 3)
                        f_errs.append(float((f_pred - f_tgt).abs().mean().item() * 1000.0))
                finally:
                    if was_tr:
                        model.train()
                if e_errs:
                    teacher_res["energy_drift_mae_mev_per_atom"] = float(np.mean(e_errs))
                    teacher_res["forces_drift_mae_mev_per_ang"] = float(np.mean(f_errs))
            dft_dev_res = evaluate_dft_cohort(model, dft_dev895, device) if dft_dev895 else {}
            dft_hold_res = evaluate_dft_cohort(model, dft_holdout, device) if dft_holdout else {}
            dft_lg_res = (
                evaluate_dft_cohort(model, dft_large36, device, measure_single_latency=True)
                if dft_large36
                else {}
            )
        val_elapsed = time.perf_counter() - t_v0

        record = {
            "event": "validation",
            "tag": tag,
            "step": cur_step,
            "epoch": cur_epoch,
            "val_seconds": round(val_elapsed, 2),
            "primary_metric": args.selection_metric,
            "teacher": teacher_res,
            "dft_dev895": dft_dev_res,
            "dft_holdout": dft_hold_res,
            "dft_large36": dft_lg_res,
        }
        with metrics_log_path.open("a") as f:
            f.write(json.dumps(record) + "\n")

        if args.selection_metric == "relative_frobenius":
            t_sel = teacher_res.get("median_vibrational_relative_frobenius", float("inf"))
            d_sel = dft_dev_res.get("median_relative_frobenius", float("inf"))
        else:
            t_sel = teacher_res.get("median_vibrational_mae", float("inf"))
            d_sel = dft_dev_res.get("median_hessian_mae", float("inf"))

        print(
            f"\n=== [VAL step={cur_step:,} ({val_elapsed:.1f}s)] ===\n"
            f"  Teacher ({teacher_res.get('count',0)}): "
            f"RelFrob={teacher_res.get('median_vibrational_relative_frobenius',0):.5f} "
            f"(mean={teacher_res.get('mean_vibrational_relative_frobenius',0):.5f}), "
            f"Eig_med={teacher_res.get('median_eigenvalue_mae',0):.5f}, "
            f"Cos_med={teacher_res.get('median_first_mode_abs_cosine',0):.5f}, "
            f"RotRMSE={teacher_res.get('median_rotation_rmse',0):.6f} "
            f"[H_MAE={teacher_res.get('median_vibrational_mae',0):.5f}]",
            flush=True,
        )
        if dft_dev_res:
            print(
                f"  DFT dev895 ({dft_dev_res.get('count',0)}): "
                f"RelFrob={dft_dev_res.get('median_relative_frobenius',0):.5f}, "
                f"Eig={dft_dev_res.get('median_eigenvalue_mae',0):.5f}, "
                f"Cos={dft_dev_res.get('median_first_mode_abs_cosine',0):.5f}, "
                f"Low3={dft_dev_res.get('median_low3_subspace_overlap',0):.5f}, "
                f"SoftDFT={dft_dev_res.get('median_soft_hvp_rel_dft',0):.5f} "
                f"[H_MAE={dft_dev_res.get('median_hessian_mae',0):.5f}]",
                flush=True,
            )
        if dft_hold_res:
            print(
                f"  DFT holdout ({dft_hold_res.get('count',0)}): "
                f"RelFrob={dft_hold_res.get('median_relative_frobenius',0):.5f}, "
                f"Eig={dft_hold_res.get('median_eigenvalue_mae',0):.5f}, "
                f"Cos={dft_hold_res.get('median_first_mode_abs_cosine',0):.5f}, "
                f"Low3={dft_hold_res.get('median_low3_subspace_overlap',0):.5f} "
                f"[H_MAE={dft_hold_res.get('median_hessian_mae',0):.5f}]",
                flush=True,
            )
        if dft_lg_res:
            print(
                f"  DFT large36 ({dft_lg_res.get('count',0)}): "
                f"RelFrob={dft_lg_res.get('median_relative_frobenius',0):.5f}, "
                f"Eig={dft_lg_res.get('median_eigenvalue_mae',0):.5f}, "
                f"Cos={dft_lg_res.get('median_first_mode_abs_cosine',0):.5f}, "
                f"Low3={dft_lg_res.get('median_low3_subspace_overlap',0):.5f}, "
                f"SoftDFT={dft_lg_res.get('median_soft_hvp_rel_dft',0):.5f}, "
                f"ms={dft_lg_res.get('median_latency_ms',0):.1f} "
                f"[H_MAE={dft_lg_res.get('median_hessian_mae',0):.5f}]\n",
                flush=True,
            )

        if math.isfinite(t_sel) and t_sel > 0 and t_sel < best_teacher_rel_frob:
            best_teacher_rel_frob = t_sel
            save_eq_checkpoint(
                args.output / "checkpoint_best_teacher.pt",
                model,
                optimizer,
                ema,
                step=cur_step,
                epoch=cur_epoch,
                best_dft_rel_frob=best_dft_rel_frob,
                best_teacher_rel_frob=best_teacher_rel_frob,
                base_ema=base_ema,
                extra={"validation": record},
            )
        if math.isfinite(d_sel) and d_sel > 0 and d_sel < best_dft_rel_frob:
            best_dft_rel_frob = d_sel
            save_eq_checkpoint(
                args.output / "checkpoint_best_dft.pt",
                model,
                optimizer,
                ema,
                step=cur_step,
                epoch=cur_epoch,
                best_dft_rel_frob=best_dft_rel_frob,
                best_teacher_rel_frob=best_teacher_rel_frob,
                base_ema=base_ema,
                extra={"validation": record},
            )
        save_eq_checkpoint(
            args.output / "checkpoint_latest.pt",
            model,
            optimizer,
            ema,
            step=cur_step,
            epoch=cur_epoch,
            best_dft_rel_frob=best_dft_rel_frob,
            best_teacher_rel_frob=best_teacher_rel_frob,
            base_ema=base_ema,
            extra={"validation": record},
        )
        _write_stage1_status(cur_step, cur_epoch)
        if args.milestone_every > 0 and cur_step > 0 and cur_step % args.milestone_every == 0:
            save_eq_checkpoint(
                args.output / f"checkpoint_step_{cur_step}.pt",
                model,
                optimizer,
                ema,
                step=cur_step,
                epoch=cur_epoch,
                best_dft_rel_frob=best_dft_rel_frob,
                best_teacher_rel_frob=best_teacher_rel_frob,
                base_ema=base_ema,
                extra={"validation": record},
            )

    # Training loop across epochs
    win_terms_gpu: dict[str, torch.Tensor] = {}
    win_count = 0
    win_mols = 0
    win_atoms = 0
    t_win = time.perf_counter()
    last_ckpt_wall = time.perf_counter()
    collator = PreppedPackedCollator(seed=args.seed)

    while step < args.max_steps:
        sampler.set_epoch(epoch)
        steps_in_epoch = max(1, len(sampler) // world_size)
        skip_steps = (step % steps_in_epoch) if (step == start_step and step > 0) else 0
        if is_ddp:
            epoch_sampler = _StridedRankBatchSampler(sampler, rank, world_size, skip_steps=skip_steps)
        elif skip_steps > 0:
            from hip_orb.data import SkipBatches

            epoch_sampler = SkipBatches(sampler, skip_steps)
        else:
            epoch_sampler = sampler

        train_loader = torch.utils.data.DataLoader(
            train_ds,
            batch_sampler=epoch_sampler,
            collate_fn=collator,
            num_workers=args.workers,
            prefetch_factor=args.prefetch_factor if args.workers > 0 else None,
            pin_memory=device.type == "cuda",
            persistent_workers=(args.workers > 0),
        )

        model.train()
        session_stop = False
        for batch in train_loader:
            if step >= args.max_steps:
                break
            step += 1
            lr_now = cosine_warmup_lr(
                step, args.lr, args.max_steps, args.warmup_steps, min_lr_ratio=args.min_lr_ratio
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now * float(pg.get("lr_scale", 1.0))

            terms, n_mols, n_atoms = packed_eq_step(
                model,
                optimizer,
                ema,
                batch,
                device,
                step_seed=args.seed * 10_000_000 + step * world_size + rank,
                loss_mode=args.loss_mode,
                lambda_rot=args.lambda_rot,
                lambda_hvp=args.lambda_hvp,
                grad_clip=args.grad_clip,
                head_runner=head_runner,
                base_ema=base_ema,
                hessian_loss_weight=args.hessian_loss_weight,
                energy_loss_weight=args.energy_loss_weight,
                forces_loss_weight=args.forces_loss_weight,
                rotational_grad_weight=args.rotational_grad_weight,
                base_loss_mode=args.base_loss_mode,
                clean_teacher_eckart=args.clean_teacher_eckart,
            )

            for k, v in terms.items():
                v_clean = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
                win_terms_gpu[k] = win_terms_gpu[k] + v_clean if k in win_terms_gpu else v_clean.clone()
            win_count += 1
            win_mols += n_mols
            win_atoms += n_atoms

            if args.log_every > 0 and step % args.log_every == 0:
                if rank == 0:
                    t_keys = list(win_terms_gpu.keys())
                    t_vals = torch.stack([win_terms_gpu[k] for k in t_keys]).double().cpu().tolist()
                    dt = max(time.perf_counter() - t_win, 1e-6)
                    ms_per_step = 1000.0 * dt / max(1, win_count)
                    mols_per_s = (win_mols * world_size) / dt
                    avg = {k: val / max(1, win_count) for k, val in zip(t_keys, t_vals, strict=True)}
                    if not math.isfinite(avg.get("loss", 0.0)) or avg.get("loss", 0.0) <= 0.0:
                        raise FloatingPointError(f"Non-finite average training loss at step {step}: {avg}")
                    log_row = {
                        "event": "train",
                        "step": step,
                        "epoch": epoch,
                        "world_size": world_size,
                        "lr": round(lr_now, 8),
                        "ms_per_step": round(ms_per_step, 2),
                        "mols_per_s": round(mols_per_s, 2),
                        "avg_atoms": round((win_atoms * world_size) / max(1, win_count), 1),
                        **{k: round(v, 6) for k, v in avg.items()},
                    }
                    with metrics_log_path.open("a") as f:
                        f.write(json.dumps(log_row) + "\n")
                    print(
                        f"[step {step:7d}/{args.max_steps}] lr={lr_now:.2e} | "
                        f"loss={avg.get('loss',0):.5f} (blk={avg.get('block_loss',0):.5f}, "
                        f"rot={avg.get('rot_loss',0):.5f}, hvp={avg.get('hvp_loss',0):.5f}, "
                        f"raw_rmse={avg.get('raw_block_rmse',0):.5f}) | "
                        f"gnorm={avg.get('grad_norm',0):.2f} | "
                        f"{ms_per_step:.1f} ms/step ({mols_per_s:.1f} mol/s, {(win_atoms*world_size)/max(1,win_count):.0f} at/step)",
                        flush=True,
                    )
                win_terms_gpu.clear()
                win_count = 0
                win_mols = 0
                win_atoms = 0
                t_win = time.perf_counter()

            if (args.val_every > 0 and step % args.val_every == 0) or (step in early_val_set):
                if rank == 0:
                    run_validation_and_checkpoint(step, epoch, tag="periodic")
                if is_ddp:
                    dist.barrier()
                last_ckpt_wall = time.perf_counter()
                t_win = time.perf_counter()

            if (
                args.save_every_seconds is not None
                and args.save_every_seconds > 0
                and step % 100 == 0
                and (time.perf_counter() - last_ckpt_wall) >= args.save_every_seconds
            ):
                if rank == 0:
                    t_s0 = time.perf_counter()
                    save_eq_checkpoint(
                        args.output / "checkpoint_latest.pt",
                        model,
                        optimizer,
                        ema,
                        step=step,
                        epoch=epoch,
                        best_dft_rel_frob=best_dft_rel_frob,
                        best_teacher_rel_frob=best_teacher_rel_frob,
                        base_ema=base_ema,
                    )
                    _write_stage1_status(step, epoch)
                    print(
                        f"[Checkpoint] Saved in-process checkpoint_latest.pt at step={step:,} in {time.perf_counter()-t_s0:.2f}s",
                        flush=True,
                    )
                if is_ddp:
                    dist.barrier()
                last_ckpt_wall = time.perf_counter()

            if args.session_duration_seconds is not None and step % 50 == 0:
                should_stop = (time.perf_counter() - session_start) >= args.session_duration_seconds
                if is_ddp:
                    stop_t = torch.tensor([1 if (rank == 0 and should_stop) else 0], device=device)
                    dist.broadcast(stop_t, src=0)
                    should_stop = bool(stop_t.item())
                if should_stop:
                    if rank == 0:
                        print(
                            f"[Session] Reached session duration {args.session_duration_seconds:.0f}s at step {step}; "
                            "saving checkpoint and exiting cleanly.",
                            flush=True,
                        )
                        save_eq_checkpoint(
                            args.output / "checkpoint_latest.pt",
                            model,
                            optimizer,
                            ema,
                            step=step,
                            epoch=epoch,
                            best_dft_rel_frob=best_dft_rel_frob,
                            best_teacher_rel_frob=best_teacher_rel_frob,
                            base_ema=base_ema,
                        )
                        _write_stage1_status(step, epoch)
                    if is_ddp:
                        dist.barrier()
                    session_stop = True
                    break

        if session_stop or step >= args.max_steps:
            break
        epoch += 1

    if step >= args.max_steps and (args.val_every <= 0 or step % args.val_every != 0):
        if rank == 0:
            run_validation_and_checkpoint(step, epoch, tag="final")
        if is_ddp:
            dist.barrier()
    _write_stage1_status(step, epoch)
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
