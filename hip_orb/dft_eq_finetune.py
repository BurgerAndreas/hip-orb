"""Replay-anchored ωB97M-D4/def2-TZVPD DFT spectral fine-tuning + RigidProjection for EquivariantHIPOrb."""

from __future__ import annotations

import argparse
import contextlib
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

import h5py
import numpy as np
import torch
from ase import Atoms
from scipy.spatial.distance import cdist
from torch.nn import functional as F

from hip_orb.balanced_sampler import BalancedBatchSampler
from hip_orb.data import OrbMolDataset, unpack_hessian
from hip_orb.equivariant_head import EquivariantHIPOrb
from hip_orb.graphs import canonical_message_graph, refresh_message_vectors
from hip_orb.packed_eq_training import (
    EMAHead,
    _CachedDFTStructure,
    _load_subset_uids,
    _vib_basis_np,
    compare_pred_to_cached_dft,
    equivariant_packed_loss,
    load_cached_dft_npz,
    summarize_dft_rows,
)
from hip_orb.packed_training import (
    atomic_mass_table,
    collate_packed_compact,
    compact_indices,
    packed_graph,
    prepare_packed,
)
from hip_orb.rigid_projection import RigidProjection


def _haar_rotations_np(count: int, rng: np.random.Generator) -> np.ndarray:
    """Draw `count` independent Haar-uniform SO(3) rotation matrices in FP64."""
    mats = np.empty((count, 3, 3), dtype=np.float64)
    for i in range(count):
        q, r = np.linalg.qr(rng.standard_normal((3, 3)))
        q *= np.where(np.diag(r) < 0.0, -1.0, 1.0)[None, :]
        if np.linalg.det(q) < 0.0:
            q[:, 0] *= -1.0
        mats[i] = q
    return mats


def _assemble_single_dense(pair_blocks: torch.Tensor, diag_blocks: torch.Tensor, n: int) -> torch.Tensor:
    i, j = torch.triu_indices(n, n, offset=1, device=diag_blocks.device)
    d = torch.arange(n, device=diag_blocks.device)
    mat = diag_blocks.new_zeros((n, n, 3, 3))
    if i.numel() > 0:
        mat[i, j] = pair_blocks
        mat[j, i] = pair_blocks.transpose(-1, -2)
    mat[d, d] = diag_blocks
    return mat.permute(0, 2, 1, 3).reshape(3 * n, 3 * n)


def _rotate_dense_back(h_rot: torch.Tensor, r_mat: torch.Tensor, n: int) -> torch.Tensor:
    """Transform rotated Hessian H_rot = (I x R) H (I x R^T) back to reference frame: R^T H_rot_ij R."""
    rt = r_mat.transpose(-1, -2)
    blk = h_rot.reshape(n, 3, n, 3).permute(0, 2, 1, 3)  # (n, n, 3, 3)
    blk_ref = torch.matmul(rt, torch.matmul(blk, r_mat))
    return blk_ref.permute(0, 2, 1, 3).reshape(3 * n, 3 * n)


def _variance_bins(z: np.ndarray, dist_mat: np.ndarray) -> np.ndarray:
    t = (z == 1).astype(np.int64)
    return 32 * (t[:, None] + t[None, :]) + np.minimum(np.ceil(dist_mat * 4.0).astype(np.int64), 31)


class _DFTTrainSample:
    """Pre-decomposed ωB97M-D4/def2-TZVPD training sample with cached Orb forces."""

    def __init__(
        self,
        omol_index: int,
        z: np.ndarray,
        pos: np.ndarray,
        charge: int,
        spin: int,
        h_dft: np.ndarray,
        f_orb: np.ndarray,
        e_orb_inter: float = 0.0,
    ):
        self.omol_index = int(omol_index)
        self.z = np.asarray(z, dtype=np.int64)
        self.pos = np.asarray(pos, dtype=np.float64)
        self.charge = int(charge)
        self.spin = int(spin)
        self.natoms = len(self.z)
        self.f_orb = np.asarray(f_orb, dtype=np.float64)  # (N, 3)
        self.e_orb_inter = float(e_orb_inter)

        basis, sm3 = _vib_basis_np(self.z, self.pos)
        hs = 0.5 * (h_dft.astype(np.float64) + h_dft.astype(np.float64).T)
        red = basis.T @ (hs / np.outer(sm3, sm3)) @ basis
        w, v = np.linalg.eigh(red)
        self.w = w.astype(np.float64)  # (d,)
        self.V = v.astype(np.float64)  # (d, d)
        self.U_modes = ((basis @ v) / sm3[:, None]).astype(np.float64)  # (3N, d)
        k_soft = min(4, len(w))
        u_soft = self.U_modes[:, :k_soft].copy()
        norms = np.linalg.norm(u_soft, axis=0, keepdims=True)
        self.soft_dirs = (u_soft / np.maximum(norms, 1e-12)).astype(np.float64)  # (3N, k_soft)
        self.soft_resp = (hs @ self.soft_dirs).astype(np.float64)  # (3N, k_soft)
        self.h_dft_sym = hs


def load_dft_train_samples(
    h5_path: Path,
    model: EquivariantHIPOrb,
    device: torch.device,
    *,
    forbidden_ids: set[int],
) -> list[_DFTTrainSample]:
    t0 = time.perf_counter()
    with h5py.File(h5_path, "r") as f:
        raw = {k: f[k][:] for k in f.keys()}

    overlap = forbidden_ids.intersection(int(x) for x in raw["omol_index"])
    if overlap:
        raise ValueError(f"DFT train/val overlap detected ({len(overlap)} IDs)!")

    n_total = len(raw["natoms"])
    # Compute conservative OrbMol-v2 forces & interaction energies in batches of 16 molecules once at startup
    forces_list: list[np.ndarray] = []
    e_inter_list: list[float] = []
    batch_atoms: list[Atoms] = []
    batch_ns: list[int] = []

    def _flush_forces():
        if not batch_atoms:
            return
        g = refresh_message_vectors(
            canonical_message_graph(model.adapter.from_ase_atoms_list(batch_atoms, device=device))
        )
        with torch.enable_grad():
            ef = model.base(g)
        f_all = ef[model.base.grad_forces_name].detach().double().cpu().numpy()
        e_all = ef[model.base.energy_name].detach().double().cpu().reshape(-1).numpy()
        off = 0
        for mol_k, nb in enumerate(batch_ns):
            forces_list.append(f_all[off : off + nb].copy())
            e_inter_list.append(float(e_all[mol_k]))
            off += nb
        batch_atoms.clear()
        batch_ns.clear()

    for i in range(n_total):
        a, b = int(raw["atom_ptr"][i]), int(raw["atom_ptr"][i + 1])
        z = raw["atomic_numbers"][a:b].astype(np.int64)
        pos = raw["coords"][a:b].astype(np.float64)
        q = int(raw["charge"][i])
        s = int(raw["spin_multiplicity"][i])
        at = Atoms(numbers=z, positions=pos, info={"charge": q, "spin": s})
        if batch_atoms and (sum(batch_ns) + len(z) > 640 or len(batch_atoms) >= 16):
            _flush_forces()
        batch_atoms.append(at)
        batch_ns.append(len(z))
    _flush_forces()

    samples: list[_DFTTrainSample] = []
    for i in range(n_total):
        n = int(raw["natoms"][i])
        a, b = int(raw["atom_ptr"][i]), int(raw["atom_ptr"][i + 1])
        c, e = int(raw["hessian_ptr"][i]), int(raw["hessian_ptr"][i + 1])
        z = raw["atomic_numbers"][a:b].astype(np.int64)
        pos = raw["coords"][a:b].astype(np.float64)
        q = int(raw["charge"][i])
        s = int(raw["spin_multiplicity"][i])
        h_up = raw["hessian_upper"][c:e]
        h_full = unpack_hessian(torch.from_numpy(h_up), n).double().numpy()
        samples.append(
            _DFTTrainSample(
                int(raw["omol_index"][i]),
                z,
                pos,
                q,
                s,
                h_full,
                forces_list[i],
                e_inter_list[i],
            )
        )
    print(
        f"[DFT Train] Loaded & decomposed {len(samples)} structures + Orb forces in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return samples


@torch.no_grad()
def fit_rigid_projection_table(
    model: EquivariantHIPOrb,
    train_samples: list[_DFTTrainSample],
    device: torch.device,
) -> np.ndarray:
    """Fit 96-entry distance/element block-variance table strictly on the 3,451 DFT training set."""
    prev_prec = torch.get_float32_matmul_precision()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_bf16 = model.head.use_bf16_gemms
    was_training = model.training

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    model.head.use_bf16_gemms = False
    model.eval()

    bin_data: dict[int, list[float]] = {j: [] for j in range(96)}
    try:
        cur_s: list[_DFTTrainSample] = []
        cur_at = 0
        batches: list[list[_DFTTrainSample]] = []
        for s in train_samples:
            if cur_s and (cur_at + s.natoms > 512 or len(cur_s) >= 20):
                batches.append(cur_s)
                cur_s = []
                cur_at = 0
            cur_s.append(s)
            cur_at += s.natoms
        if cur_s:
            batches.append(cur_s)

        for b_list in batches:
            atoms_list = [
                Atoms(numbers=s.z, positions=s.pos, info={"charge": s.charge, "spin": s.spin})
                for s in b_list
            ]
            g = refresh_message_vectors(
                canonical_message_graph(model.adapter.from_ase_atoms_list(atoms_list, device=device))
            )
            sizes = torch.tensor([s.natoms for s in b_list], dtype=torch.long)
            preds = model.head(model.features(g, sizes=sizes))
            for p_mat, s in zip(preds, b_list, strict=True):
                n = s.natoms
                p_np = p_mat.double().cpu().numpy()
                p_sym = 0.5 * (p_np + p_np.T)
                err_blk = np.mean(
                    (
                        p_sym.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
                        - s.h_dft_sym.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
                    )
                    ** 2,
                    axis=(2, 3),
                )
                labels = _variance_bins(s.z, cdist(s.pos, s.pos))
                for j in np.unique(labels):
                    bin_data[int(j)].append(float(np.mean(err_blk[labels == j])))
    finally:
        model.head.use_bf16_gemms = prev_bf16
        torch.set_float32_matmul_precision(prev_prec)
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        if was_training:
            model.train()

    table = np.zeros(96, dtype=np.float64)
    for group in range(3):
        ids = [j for j in range(32 * group, 32 * group + 32) if len(bin_data[j]) >= 20]
        if not ids:
            ids = [j for j in range(32 * group, 32 * group + 32) if len(bin_data[j]) >= 1]
        meds = [max(float(np.median(bin_data[j])), 1e-10) for j in ids]
        table[group * 32 : group * 32 + 32] = np.exp(
            np.interp(np.arange(32 * group, 32 * group + 32), ids, np.log(meds))
        )
    return table


def evaluate_dft_with_and_without_projection(
    model: EquivariantHIPOrb,
    projector: RigidProjection | None,
    structures: list[_CachedDFTStructure],
    device: torch.device,
    *,
    compute_orb_autograd_hvp: bool = False,
    measure_latency: bool = False,
) -> dict[str, dict[str, float]]:
    """Evaluate both raw 1-pass EquivariantHIPOrb and +RigidProjection under strict float32-highest."""
    if not structures:
        return {}
    prev_prec = torch.get_float32_matmul_precision()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    prev_bf16 = model.head.use_bf16_gemms
    was_training = model.training

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.head.use_bf16_gemms = False
    model.eval()

    raw_rows: list[dict[str, float]] = []
    proj_rows: list[dict[str, float]] = []
    raw_ms: list[float] = []
    proj_ms: list[float] = []

    try:
        for s in structures:
            if measure_latency and device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            g = refresh_message_vectors(
                canonical_message_graph(model.adapter.from_ase_atoms_list([s.atoms], device=device))
            )
            with torch.no_grad():
                h_raw_t = model(g)[0]
            if measure_latency and device.type == "cuda":
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            raw_ms.append((t1 - t0) * 1000.0)

            h_raw_np = h_raw_t.detach().double().cpu().numpy()
            row_r = compare_pred_to_cached_dft(h_raw_np, s)

            h_proj_np = None
            if projector is not None:
                if measure_latency and device.type == "cuda":
                    torch.cuda.synchronize(device)
                tp0 = time.perf_counter()
                with torch.enable_grad():
                    ef = model.base(g)
                f_orb = ef[model.base.grad_forces_name].detach()
                with torch.no_grad():
                    pos_t = g.node_features["positions"].detach()
                    z_t = g.node_features["atomic_numbers"].detach().long()
                    h_proj_t = projector(h_raw_t.double(), pos_t.double(), f_orb.double(), z_t)
                if measure_latency and device.type == "cuda":
                    torch.cuda.synchronize(device)
                proj_ms.append((t1 - t0 + time.perf_counter() - tp0) * 1000.0)
                h_proj_np = h_proj_t.detach().double().cpu().numpy()
                row_p = compare_pred_to_cached_dft(h_proj_np, s)
            else:
                row_p = None

            if compute_orb_autograd_hvp and s.v_soft is not None:
                # Exact OrbMol-v2 autograd HVP along lowest DFT soft mode (matching batch18/large.py)
                model.base.training = True
                try:
                    g_ag = refresh_message_vectors(
                        canonical_message_graph(
                            model.adapter.from_ase_atoms_list([s.atoms], device=device)
                        )
                    )
                    pos_ag = g_ag.node_features["positions"].requires_grad_(True)
                    f_ag = model.base(g_ag)[model.base.grad_forces_name]
                    v_t = torch.as_tensor(s.v_soft, device=device, dtype=f_ag.dtype).view_as(f_ag)
                    hv_orb = (
                        -torch.autograd.grad(f_ag, pos_ag, v_t, retain_graph=False)[0]
                        .detach()
                        .double()
                        .cpu()
                        .numpy()
                        .ravel()
                    )
                finally:
                    model.base.eval()
                orb_norm = max(float(np.linalg.norm(hv_orb)), 1e-12)
                row_r["soft_hvp_rel_orb"] = float(np.linalg.norm(h_raw_np @ s.v_soft - hv_orb) / orb_norm)
                if row_p is not None and h_proj_np is not None:
                    row_p["soft_hvp_rel_orb"] = float(
                        np.linalg.norm(h_proj_np @ s.v_soft - hv_orb) / orb_norm
                    )

            raw_rows.append(row_r)
            if row_p is not None:
                proj_rows.append(row_p)
    finally:
        model.head.use_bf16_gemms = prev_bf16
        torch.set_float32_matmul_precision(prev_prec)
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn
        if was_training:
            model.train()

    def _finish(r_list: list[dict[str, float]], ms_list: list[float]) -> dict[str, float]:
        sm = summarize_dft_rows(r_list)
        if r_list and "soft_hvp_rel_orb" in r_list[0]:
            vals = [x["soft_hvp_rel_orb"] for x in r_list if "soft_hvp_rel_orb" in x]
            sm["median_soft_hvp_rel_orb"] = float(np.median(vals))
            sm["mean_soft_hvp_rel_orb"] = float(np.mean(vals))
        if ms_list:
            sm["median_latency_ms"] = float(np.median(ms_list))
        return sm

    out = {"raw": _finish(raw_rows, raw_ms)}
    if proj_rows:
        out["projected"] = _finish(proj_rows, proj_ms)
    return out


def _dense_stage1_composite_single(
    h_eval: torch.Tensor,
    h_target: torch.Tensor,
    pos_t: torch.Tensor,
    z_t: torch.Tensor,
    *,
    step_seed: int,
    charb_eps: float = 1e-3,
    hvp_eps: float = 5e-4,
    lambda_rot: float = 0.5,
    lambda_hvp: float = 0.5,
) -> torch.Tensor:
    """Exact Stage-1 composite loss (mass-Charbonnier + 0.5 L1 + 12-mode HVP/torque) on one dense (3N, 3N) Hessian."""
    from hip_orb.packed_eq_training import build_coherent_test_modes

    n = int(pos_t.shape[0])
    masses = atomic_mass_table(str(h_eval.device))[z_t.long()].to(dtype=h_eval.dtype)
    inv_sqrt_m = masses.clamp_min(1.0).rsqrt()
    err_blk = (h_eval - h_target).reshape(n, 3, n, 3).permute(0, 2, 1, 3)  # (n, n, 3, 3)

    d_idx = torch.arange(n, device=h_eval.device)
    err_diag = err_blk[d_idx, d_idx]  # (n, 3, 3)
    i_idx, j_idx = torch.triu_indices(n, n, offset=1, device=h_eval.device)
    err_pairs = err_blk[i_idx, j_idx]  # (P, 3, 3)

    w_mass_diag = 0.5 + 6.0 * (inv_sqrt_m * inv_sqrt_m)
    base_dw = w_mass_diag / float(n * n)
    if i_idx.numel() > 0:
        w_mass_pair = 0.5 + 6.0 * (inv_sqrt_m[i_idx] * inv_sqrt_m[j_idx])
        base_pw = 2.0 * w_mass_pair / float(n * n)
        w_sum = (base_dw.sum() + base_pw.sum()).clamp_min(1e-12)
        pw = base_pw / w_sum
    else:
        w_sum = base_dw.sum().clamp_min(1e-12)
        pw = base_dw.new_zeros((0,))
    dw = base_dw / w_sum

    eps2 = charb_eps * charb_eps
    diag_charb = torch.sqrt(err_diag.square().mean(dim=(1, 2)) + eps2) - charb_eps
    diag_l1 = err_diag.abs().mean(dim=(1, 2))
    block_loss = ((diag_charb + 0.5 * diag_l1) * dw).sum()
    if i_idx.numel() > 0:
        pair_charb = torch.sqrt(err_pairs.square().mean(dim=(1, 2)) + eps2) - charb_eps
        pair_l1 = err_pairs.abs().mean(dim=(1, 2))
        block_loss = block_loss + ((pair_charb + 0.5 * pair_l1) * pw).sum()

    node_owner = torch.zeros(n, device=h_eval.device, dtype=torch.long)
    q_modes = build_coherent_test_modes(
        pos_t.float(), masses.float(), node_owner, 1, step_seed=step_seed
    ).to(dtype=h_eval.dtype)  # (n, 3, 12)
    u_tilde = (inv_sqrt_m[:, None, None] * q_modes).reshape(3 * n, 12)
    y = ((h_eval - h_target) @ u_tilde).reshape(n, 3, 12)
    r_mw = inv_sqrt_m[:, None, None] * y
    mode_sq = r_mw.square().sum(dim=(0, 1))  # (12,)
    mode_charb = torch.sqrt(mode_sq + hvp_eps * hvp_eps) - hvp_eps
    return block_loss + float(lambda_rot) * mode_charb[:3].mean() + float(lambda_hvp) * mode_charb[3:].mean()


def dft_spectral_batch_loss(
    model: EquivariantHIPOrb,
    batch_samples: list[_DFTTrainSample],
    rng: np.random.Generator,
    device: torch.device,
    *,
    projector: RigidProjection | None = None,
    train_through_projection: bool = False,
    eig_weight: float = 1.0,
    dft_loss_mode: str = "spectral",
    step_seed: int = 7,
    energy_loss_weight: float = 0.0,
    forces_loss_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact differentiable Eckart MAE + eigvalsh MAE + low-8 subspace + soft-4 HVP + force-torque loss."""
    m_cnt = len(batch_samples)
    rots_np = _haar_rotations_np(m_cnt, rng)
    sizes = [s.natoms for s in batch_samples]
    sizes_t = torch.tensor(sizes, dtype=torch.long)

    rot_coords_list = [
        (s.pos @ r.T).astype(np.float32) for s, r in zip(batch_samples, rots_np, strict=True)
    ]
    packed_batch = {
        "sizes": sizes_t,
        "rotated_coords": torch.from_numpy(np.concatenate(rot_coords_list, axis=0)),
        "atomic_numbers": torch.from_numpy(
            np.concatenate([s.z for s in batch_samples], axis=0)
        ),
        "charge": torch.tensor([s.charge for s in batch_samples], dtype=torch.int64),
        "spin": torch.tensor([s.spin for s in batch_samples], dtype=torch.int64),
    }

    graph = packed_graph(packed_batch, model.adapter, device)
    train_base = bool(getattr(model, "_train_base", False))
    need_ef = train_base and (energy_loss_weight > 0 or forces_loss_weight > 0)
    base_out = model.base(graph) if need_ef else None
    ix = compact_indices(tuple(sizes), str(device))
    feat = model.features(graph, sizes=sizes_t, base_out=base_out)
    feat.packed_layout = ix
    pair_blocks, diag_blocks = model.head._batched_forward(feat, as_tensor="pair-blocks")

    # Assemble per-molecule dense Hessians in reference orientation + raw torque penalty
    pred_mats64: list[torch.Tensor] = []
    torque_terms: list[torch.Tensor] = []
    soft_terms: list[torch.Tensor] = []
    eckart_terms: list[torch.Tensor] = []
    relfrob_terms: list[torch.Tensor] = []
    low8_terms: list[torch.Tensor] = []
    rayleigh_terms: list[torch.Tensor] = []
    block_rmse_terms: list[torch.Tensor] = []
    composite_terms: list[torch.Tensor] = []
    reduced_mats: list[torch.Tensor] = []
    target_ws: list[torch.Tensor] = []

    atom_off = 0
    pair_off = 0
    eye3 = torch.eye(3, device=device, dtype=torch.float64)
    for mol_i, (s, r_np) in enumerate(zip(batch_samples, rots_np, strict=True)):
        n = s.natoms
        n_pairs = n * (n - 1) // 2
        h_rot = _assemble_single_dense(
            pair_blocks[pair_off : pair_off + n_pairs],
            diag_blocks[atom_off : atom_off + n],
            n,
        ).double()
        r_t = torch.as_tensor(r_np, device=device, dtype=torch.float64)
        h_ref = _rotate_dense_back(h_rot, r_t, n)

        pos_t = torch.as_tensor(s.pos, device=device, dtype=torch.float64)
        f_t = torch.as_tensor(s.f_orb, device=device, dtype=torch.float64)
        z_t = torch.as_tensor(s.z, device=device, dtype=torch.long)

        # Direct rotational-torque force consistency on raw prediction:
        # When born_huang_basis=True, H (e_a x dx) === 0 structurally without non-equilibrium force coupling.
        dx = pos_t - pos_t.mean(dim=0, keepdim=True)
        rot_x = torch.linalg.cross(eye3[:, None, :], dx[None, :, :], dim=-1).reshape(3, 3 * n).T  # (3N, 3)
        if bool(model.head.config.get("born_huang_basis", False)):
            torque_res = (h_ref @ rot_x) / math.sqrt(max(3 * n, 1))
        else:
            rot_f = torch.linalg.cross(eye3[:, None, :], f_t[None, :, :], dim=-1).reshape(3, 3 * n).T  # (3N, 3)
            torque_res = (h_ref @ rot_x + rot_f) / math.sqrt(max(3 * n, 1))
        torque_terms.append(torque_res.abs().mean())

        if (
            train_through_projection
            and projector is not None
            and not bool(model.head.config.get("born_huang_basis", False))
        ):
            h_eval = projector(h_ref, pos_t, f_t, z_t)
        else:
            h_eval = h_ref
        pred_mats64.append(h_eval)

        if dft_loss_mode in ("block_rmse", "composite"):
            h_dft_t = torch.as_tensor(s.h_dft_sym, device=device, dtype=torch.float64)
            if dft_loss_mode == "block_rmse":
                err_b = (h_eval - h_dft_t).reshape(n, 3, n, 3).permute(0, 2, 1, 3)
                b_scale = err_b.detach().abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
                b_norm = (b_scale.squeeze(-1).squeeze(-1) / 3.0) * torch.linalg.vector_norm(
                    err_b / b_scale, dim=(-2, -1)
                )
                block_rmse_terms.append(b_norm.mean())
            else:
                composite_terms.append(
                    _dense_stage1_composite_single(
                        h_eval, h_dft_t, pos_t, z_t, step_seed=step_seed * 100 + mol_i
                    )
                )

        # Soft-4 Cartesian HVP error
        dirs_t = torch.as_tensor(s.soft_dirs, device=device, dtype=torch.float64)
        resp_t = torch.as_tensor(s.soft_resp, device=device, dtype=torch.float64)
        soft_diff = h_eval @ dirs_t - resp_t
        soft_rel = soft_diff.norm(dim=0) / resp_t.norm(dim=0).clamp_min(1e-2)
        soft_terms.append(soft_rel.mean())

        # Project into exact DFT normal-mode coordinates
        u_t = torch.as_tensor(s.U_modes, device=device, dtype=torch.float64)
        w_t = torch.as_tensor(s.w, device=device, dtype=torch.float64)
        v_t = torch.as_tensor(s.V, device=device, dtype=torch.float64)

        red = u_t.T @ h_eval @ u_t
        red = 0.5 * (red + red.T)
        err_mode = red - torch.diag(w_t)
        k8 = min(8, len(w_t))

        eckart_terms.append((v_t @ err_mode @ v_t.T).abs().mean())
        relfrob_terms.append(err_mode.square().sum().sqrt() / w_t.square().sum().sqrt().clamp_min(1e-12))
        low8_terms.append(err_mode[:, :k8].norm(dim=0).mean())
        rayleigh_terms.append(err_mode.diag().abs().mean())
        reduced_mats.append(red)
        target_ws.append(w_t)

        atom_off += n
        pair_off += n_pairs

    # Batched eigvalsh across variable (3N-k) via large diagonal padding (1e5)
    max_d = max(len(w) for w in target_ws)
    padded_red = torch.stack(
        [F.pad(r, (0, max_d - len(r), 0, max_d - len(r))) for r in reduced_mats], dim=0
    )
    lengths = torch.tensor([len(w) for w in target_ws], device=device)
    mask = torch.arange(max_d, device=device)[None, :] < lengths[:, None]
    padded_w = torch.stack(
        [F.pad(w, (0, max_d - len(w)), value=1e5) for w in target_ws], dim=0
    )
    eig_pred = torch.linalg.eigvalsh(
        padded_red + torch.diag_embed((~mask).to(torch.float64) * 1e5)
    )
    eig_maes = ((eig_pred - padded_w).abs() * mask).sum(dim=1) / lengths.clamp_min(1).to(torch.float64)

    eck_t = torch.stack(eckart_terms)
    relf_t = torch.stack(relfrob_terms)
    low8_t = torch.stack(low8_terms)
    ray_t = torch.stack(rayleigh_terms)
    torq_t = torch.stack(torque_terms)
    soft_t = torch.stack(soft_terms)

    if dft_loss_mode == "block_rmse":
        loss = torch.stack(block_rmse_terms).mean().float()
    elif dft_loss_mode == "composite":
        loss = torch.stack(composite_terms).mean().float()
    elif dft_loss_mode == "spectral":
        # Smooth log1p robust normalization with primary relative-Frobenius + Eckart spectral supervision
        loss = (
            0.75 * torch.log1p(relf_t / 0.015).mean()
            + 0.75 * torch.log1p(eck_t / 0.004).mean()
            + float(eig_weight) * torch.log1p(eig_maes / 0.030).mean()
            + 0.55 * torch.log1p(low8_t / 0.050).mean()
            + 0.20 * torch.log1p(ray_t / 0.035).mean()
            + 0.35 * torch.log1p(soft_t / 0.300).mean()
            + 0.35 * torch.log1p(torq_t / 0.040).mean()
        ).float()
    else:
        raise ValueError(f"Unknown dft_loss_mode: {dft_loss_mode}")

    metrics = {
        "dft_loss": float(loss.detach()),
        "eckart_rel_frob": float(relf_t.detach().mean()),
        "eckart_mae": float(eck_t.detach().mean()),
        "eig_mae": float(eig_maes.detach().mean()),
        "low8_err": float(low8_t.detach().mean()),
        "soft4_rel": float(soft_t.detach().mean()),
        "torque_mae": float(torq_t.detach().mean()),
    }
    if need_ef and base_out is not None:
        if energy_loss_weight > 0:
            from orb_models.common.models.graph_regressor import mean_error

            energy_head = model.base.heads[model.base.energy_name]
            inter_pred = base_out[model.base.energy_name].reshape(-1)
            inter_tgt = torch.tensor(
                [s.e_orb_inter for s in batch_samples], device=device, dtype=inter_pred.dtype
            )
            e_loss = mean_error(
                energy_head._normalize(inter_pred, graph, online=False),
                energy_head._normalize(inter_tgt, graph, online=False),
                energy_head.loss_type,
            )
            loss = loss + float(energy_loss_weight) * e_loss
            metrics["e_anchor_loss"] = float(e_loss.detach())
        if forces_loss_weight > 0:
            from orb_models.forcefield.models.loss import forces_loss_function

            pred_f = base_out[model.base.grad_forces_name]
            rot_f_list = [(s.f_orb @ r.T).astype(np.float32) for s, r in zip(batch_samples, rots_np, strict=True)]
            tgt_f = torch.from_numpy(np.concatenate(rot_f_list, axis=0)).to(device=device, dtype=pred_f.dtype)
            norm = model.base.grad_forces_normalizer
            was_online = norm.online
            norm.online = False
            try:
                f_loss = forces_loss_function(
                    raw_pred=pred_f,
                    raw_target=tgt_f,
                    raw_gold_target=tgt_f,
                    name=model.base.forces_name,
                    normalizer=norm,
                    n_node=graph.n_node,
                    fix_atoms=graph.fix_atoms,
                    loss_type=model.base.forces_loss_type,
                    training=False,
                ).loss
            finally:
                norm.online = was_online
            loss = loss + float(forces_loss_weight) * f_loss
            metrics["f_anchor_loss"] = float(f_loss.detach())
    return loss, metrics


def _env_path(*names: str) -> Path | None:
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return Path(val)
    return None


def main() -> None:
    def_weights = _env_path("HIP_ORB_WEIGHTS_PATH", "HIP_STEP_CHECKPOINT")
    def_dft_train = _env_path("HIP_DFT_TRAIN_H5")
    def_dft_val = _env_path("HIP_DFT_VAL_NPZ")
    def_dft_ids = _env_path("HIP_DFT_DEV_IDS")
    def_out = _env_path("HIP_DFT_FT_OUTPUT")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--weights-path", type=Path, default=def_weights, required=(def_weights is None))
    parser.add_argument("--dft-train-h5", type=Path, default=def_dft_train, required=(def_dft_train is None))
    parser.add_argument("--dft-val-npz", type=Path, default=def_dft_val, required=(def_dft_val is None))
    parser.add_argument("--dft-dev-ids", type=Path, default=def_dft_ids, required=(def_dft_ids is None))
    parser.add_argument("--dft-large-npz", type=Path, default=_env_path("HIP_DFT_LARGE_NPZ"))
    parser.add_argument("--train-index", type=Path, default=_env_path("HIP_TRAIN_INDEX"))
    parser.add_argument("--output", type=Path, default=def_out, required=(def_out is None))

    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--replay-weight", type=float, default=0.25)
    parser.add_argument("--replay-every", type=int, default=2)
    parser.add_argument("--dft-batch-max-atoms", type=int, default=380)
    parser.add_argument("--dft-batch-max-mols", type=int, default=12)
    parser.add_argument("--train-through-projection", action="store_true")
    parser.add_argument("--refresh-projector", action="store_true", help="Refresh RigidProjection table at each validation")
    parser.add_argument("--eig-weight", type=float, default=1.0)
    parser.add_argument(
        "--dft-loss-mode",
        choices=("spectral", "block_rmse", "composite"),
        default="spectral",
        help="Stage-2 DFT objective: default spectral log1p, HIP-UMA-style block_rmse, or Stage-1 composite",
    )
    parser.add_argument(
        "--replay-loss-mode",
        choices=("auto", "composite", "block_rmse"),
        default="auto",
        help="OMol25 teacher replay objective ('auto' uses block_rmse when dft_loss_mode=block_rmse else composite)",
    )
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument(
        "--selection-metric",
        choices=("relative_frobenius", "hessian_mae"),
        default="relative_frobenius",
    )
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--dft-subset-manifest", type=Path, default=None, help="Optional .npz/.npy filtering dft_train_3451 omol_index")
    parser.add_argument("--dft-subset-key", type=str, default=None, help="Key inside --dft-subset-manifest")
    parser.add_argument("--replay-subset-manifest", type=Path, default=None, help="Optional .npz/.npy filtering OMol25 replay global UIDs")
    parser.add_argument("--replay-subset-key", type=str, default=None, help="Key inside --replay-subset-manifest")
    parser.add_argument("--uid-table", type=Path, default=_env_path("HIP_ORB_UID_TABLE"), help="Precomputed 10.8M int64 orb_uid_table.npy")
    parser.add_argument("--replay-max-atoms", type=int, default=200, help="Max atom count for OMol25 replay structures")
    parser.add_argument("--clean-teacher-eckart", action="store_true", help="Pre-project OMol25 replay teacher targets onto symmetric Eckart subspace")
    parser.add_argument("--save-rigid-table", action="store_true", help="Also embed RigidProjection table into born_huang_basis checkpoints")
    parser.add_argument("--train-base", action="store_true", help="Unfreeze OrbMol-v2 backbone during Stage-2 DFT fine-tuning")
    parser.add_argument("--base-lr", type=float, default=3e-6, help="Backbone peak LR when --train-base is enabled")
    parser.add_argument("--energy-loss-weight", type=float, default=5.0)
    parser.add_argument("--forces-loss-weight", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=474)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    status_file = args.output / "stage2_status.json"
    if status_file.exists() and (args.output / "dft_ft_best.pt").exists():
        try:
            st = json.loads(status_file.read_text())
            if st.get("dft_ft_complete"):
                print(f"[DFT-FT] Already complete at steps={st.get('steps')}; exiting cleanly.", flush=True)
                return
        except Exception:
            pass
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # Load architecture config & EMA weights from distillation checkpoint
    ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
    hc = ckpt["head_config"]
    if hc.get("head_type") == "cartesian_tensor_o3":
        from hip_orb.cartesian_tensor_head import CartesianTensorHIPOrb as ModelCls

        extra_hc = {
            "readout_version": int(hc.get("readout_version", 1)),
            "born_huang_basis": bool(hc.get("born_huang_basis", False)),
            "charge_response_v2": bool(hc.get("charge_response_v2", False)),
            "num_angular_channels": int(hc.get("num_angular_channels", 8)),
        }
    else:
        ModelCls = EquivariantHIPOrb
        extra_hc = {}
    model = ModelCls.pretrained(
        device=str(device),
        precision="float32-highest",
        weights_path=args.weights_path,
        channels=int(hc["channels"]),
        num_layers=int(hc["num_layers"]),
        msg_cutoff=float(hc["msg_cutoff"]),
        readout_cutoff=float(hc["cutoff"]),
        decay_scale=float(hc["decay_scale"]),
        charge_flux_cutoff=float(hc["charge_flux_cutoff"]),
        use_charge_flux=bool(hc["use_charge_flux"]),
        use_zbl=bool(hc["use_zbl"]),
        num_orb_layers=int(hc["num_orb_layers"]),
        readout_hidden=int(hc["readout_hidden"]),
        use_bf16_gemms=False,
        **extra_hc,
    )
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model.head.load_state_dict(ckpt["head"], strict=True)
    if ckpt.get("ema") is not None and "shadow" in ckpt["ema"]:
        with torch.no_grad():
            for name, param in model.head.named_parameters():
                if name in ckpt["ema"]["shadow"]:
                    param.copy_(ckpt["ema"]["shadow"][name].to(device=device, dtype=param.dtype))
        print(f"[Init] Loaded EMA distillation weights from {args.init_checkpoint} (step={ckpt.get('step')})", flush=True)
    else:
        print(f"[Init] Loaded raw head weights from {args.init_checkpoint}", flush=True)
    if "base" in ckpt:
        model.base.load_state_dict(ckpt["base"], strict=True)
        if ckpt.get("base_ema") is not None and "shadow" in ckpt["base_ema"]:
            with torch.no_grad():
                for name, param in model.base.named_parameters():
                    if name in ckpt["base_ema"]["shadow"]:
                        param.copy_(ckpt["base_ema"]["shadow"][name].to(device=device, dtype=param.dtype))
        print(f"[Init] Loaded base backbone weights from {args.init_checkpoint}", flush=True)
    if hc.get("clean_teacher_eckart", False) or args.clean_teacher_eckart:
        model.head.config["clean_teacher_eckart"] = True
    clean_replay_eckart = bool(
        args.clean_teacher_eckart
        or hc.get("clean_teacher_eckart", False)
        or hc.get("born_huang_basis", False)
    )
    if args.train_base:
        model.set_train_base(True)

    # Load validation cohorts
    all_val = load_cached_dft_npz(args.dft_val_npz)
    dev_ids = set(json.loads(args.dft_dev_ids.read_text()))
    all_val_ids = {s.omol_index for s in all_val}
    dev895 = [s for s in all_val if s.omol_index in dev_ids]
    holdout = [s for s in all_val if s.omol_index not in dev_ids]
    large36 = load_cached_dft_npz(args.dft_large_npz) if (args.dft_large_npz and args.dft_large_npz.exists()) else []
    if large36:
        all_val_ids.update(s.omol_index for s in large36)

    # Load 3,451 DFT training set & verify zero overlap with ALL validation & large36 sets!
    dft_train = load_dft_train_samples(args.dft_train_h5, model, device, forbidden_ids=all_val_ids | dev_ids)
    allowed_dft_ids = _load_subset_uids(args.dft_subset_manifest, args.dft_subset_key)
    if allowed_dft_ids is not None:
        dft_set = {int(x) for x in allowed_dft_ids}
        dft_train = [s for s in dft_train if s.omol_index in dft_set]
        if not dft_train:
            raise ValueError(f"DFT subset {args.dft_subset_key!r} matched 0 training samples!")
        print(f"[DFT Subset] Filtered DFT training set to {len(dft_train)} structures ({args.dft_subset_key})", flush=True)

    # Fit initial 96-bin RigidProjection variance table on DFT train residuals
    table_init = fit_rigid_projection_table(model, dft_train, device)
    np.save(args.output / "table_init.npy", table_init)
    projector = RigidProjection(table_init, steps=6).to(device)

    # Evaluate zero-shot distillation baseline before any DFT fine-tuning!
    log_path = args.output / "dft_ft_metrics.jsonl"
    print("\n=== [STEP 0: ZERO-SHOT DISTILLATION BASELINE] ===", flush=True)
    base_dev = evaluate_dft_with_and_without_projection(model, projector, dev895, device)
    base_hold = evaluate_dft_with_and_without_projection(model, projector, holdout, device)
    base_lg = evaluate_dft_with_and_without_projection(
        model, projector, large36, device, compute_orb_autograd_hvp=True, measure_latency=True
    ) if large36 else {}
    print(f"  dev895 raw:  {json.dumps(base_dev.get('raw', {}))}", flush=True)
    print(f"  dev895 proj: {json.dumps(base_dev.get('projected', {}))}", flush=True)
    if base_lg:
        print(f"  large36 raw:  {json.dumps(base_lg.get('raw', {}))}", flush=True)
        print(f"  large36 proj: {json.dumps(base_lg.get('projected', {}))}", flush=True)
    with log_path.open("a") as f:
        f.write(json.dumps({"step": 0, "dev895": base_dev, "holdout": base_hold, "large36": base_lg}) + "\n")

    # Optional OMol25 teacher replay loader
    replay_iter = None
    replay_loader = None
    need_ef_replay = bool(args.train_base and (args.energy_loss_weight > 0 or args.forces_loss_weight > 0))
    if args.train_index is not None and args.train_index.exists() and args.replay_weight > 0:
        t_ds = OrbMolDataset(
            args.train_index,
            training_only=not need_ef_replay,
            cache_mode="arrays",
            cache_bytes=256 << 20,
            max_open=8,
        )
        rep_uids = _load_subset_uids(args.replay_subset_manifest, args.replay_subset_key)
        uid_table = (
            np.load(args.uid_table, mmap_mode="r")
            if (rep_uids is not None and args.uid_table is not None and args.uid_table.exists())
            else None
        )
        t_ds.filter_subset(
            min_atoms=2,
            max_atoms=args.replay_max_atoms,
            allowed_uids=rep_uids,
            uid_table=uid_table,
        )
        print(f"[Replay] Active OMol25 replay pool: {len(t_ds):,} structures across {len(t_ds.paths):,} shards", flush=True)
        replay_plan = args.output / "replay_plan.npz"
        try:
            r_sampler = BalancedBatchSampler(
                t_ds,
                max_atoms=768,
                batch_size=28,
                max_hessian_elements=1_200_000,
                window_shards=16,
                seed=args.seed,
                cache_path=replay_plan,
            )
        except ValueError:
            replay_plan.unlink(missing_ok=True)
            r_sampler = BalancedBatchSampler(
                t_ds,
                max_atoms=768,
                batch_size=28,
                max_hessian_elements=1_200_000,
                window_shards=16,
                seed=args.seed,
                cache_path=replay_plan,
            )
        replay_loader = torch.utils.data.DataLoader(
            t_ds,
            batch_sampler=r_sampler,
            collate_fn=collate_packed_compact,
            num_workers=2,
            prefetch_factor=2,
            pin_memory=True,
        )
        replay_iter = iter(replay_loader)

    def _dft_batch_stream():
        while True:
            rows: list[_DFTTrainSample] = []
            tot_at = 0
            for idx in rng.permutation(len(dft_train)):
                s = dft_train[int(idx)]
                if rows and (tot_at + s.natoms > args.dft_batch_max_atoms or len(rows) >= args.dft_batch_max_mols):
                    yield rows
                    rows = []
                    tot_at = 0
                rows.append(s)
                tot_at += s.natoms
            if rows:
                yield rows

    if args.train_base:
        head_params = [p for p in model.head.parameters() if p.requires_grad]
        base_params = [p for p in model.base.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(
            [
                {"params": head_params, "lr": args.lr},
                {"params": base_params, "lr": args.base_lr},
            ],
            betas=(0.9, 0.95),
            weight_decay=0.0,
            fused=True,
        )
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[args.lr, args.base_lr], total_steps=args.steps, pct_start=0.08, cycle_momentum=False
        )
        grad_params = head_params + base_params
    else:
        grad_params = list(model.head.parameters())
        opt = torch.optim.AdamW(grad_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.08, cycle_momentum=False
        )
    ema = EMAHead(model.head, decay=args.ema_decay)
    base_ema = EMAHead(model.base, decay=args.ema_decay) if args.train_base else None

    best_score = float("inf")
    dft_stream = _dft_batch_stream()
    t_start = time.perf_counter()

    for step in range(1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        ss = next(dft_stream)
        loss_dft, m_dft = dft_spectral_batch_loss(
            model,
            ss,
            rng,
            device,
            projector=projector,
            train_through_projection=args.train_through_projection,
            eig_weight=args.eig_weight,
            dft_loss_mode=args.dft_loss_mode,
            step_seed=args.seed * 100000 + step,
            energy_loss_weight=args.energy_loss_weight if args.train_base else 0.0,
            forces_loss_weight=args.forces_loss_weight if args.train_base else 0.0,
        )
        total_loss = loss_dft

        if replay_iter is not None and args.replay_every > 0 and (step % args.replay_every == 0):
            try:
                r_batch = next(replay_iter)
            except StopIteration:
                replay_iter = iter(replay_loader)
                r_batch = next(replay_iter)
            r_batch = prepare_packed(r_batch, seed=args.seed * 100000 + step)
            r_sizes = tuple(int(x) for x in r_batch["sizes"].tolist())
            r_graph = packed_graph(r_batch, model.adapter, device)
            r_base_out = model.base(r_graph) if need_ef_replay else None
            r_ix = compact_indices(r_sizes, str(device))
            r_feat = model.features(r_graph, sizes=r_batch["sizes"], base_out=r_base_out)
            r_feat.packed_layout = r_ix
            pb, pd = model.head._batched_forward(r_feat, as_tensor="pair-blocks")
            masses = atomic_mass_table(str(device))[r_graph.node_features["atomic_numbers"].long()]
            eff_replay_mode = (
                ("block_rmse" if args.dft_loss_mode == "block_rmse" else "composite")
                if args.replay_loss_mode == "auto"
                else args.replay_loss_mode
            )
            r_loss, r_terms = equivariant_packed_loss(
                pb,
                pd,
                r_batch["hessian_upper"].to(device, non_blocking=True),
                r_batch["rotation"].to(device, non_blocking=True),
                r_feat.positions,
                masses,
                r_ix,
                len(r_sizes),
                loss_mode=eff_replay_mode,
                step_seed=step,
                clean_teacher_eckart=clean_replay_eckart,
            )
            if need_ef_replay and r_base_out is not None:
                from orb_models.common.models.graph_regressor import mean_error
                from orb_models.forcefield.models.loss import forces_loss_function

                rot_t = r_batch["rotation"].to(device, non_blocking=True)
                if args.energy_loss_weight > 0:
                    eh = model.base.heads[model.base.energy_name]
                    ip = r_base_out[model.base.energy_name].reshape(-1)
                    te = r_batch["energy"].to(device=device, dtype=torch.float64, non_blocking=True).reshape(-1)
                    ref_e = eh.reference(r_graph.atomic_numbers, r_graph.n_node).reshape(-1).double()
                    it = (te - ref_e).to(ip.dtype)
                    r_loss = r_loss + float(args.energy_loss_weight) * mean_error(
                        eh._normalize(ip, r_graph, online=False),
                        eh._normalize(it, r_graph, online=False),
                        eh.loss_type,
                    )
                if args.forces_loss_weight > 0:
                    pf = r_base_out[model.base.grad_forces_name]
                    tf = (r_batch["forces"].to(device=device, dtype=torch.float64, non_blocking=True) @ rot_t.double().T).to(pf.dtype)
                    norm_f = model.base.grad_forces_normalizer
                    was_on = norm_f.online
                    norm_f.online = False
                    try:
                        fl = forces_loss_function(
                            raw_pred=pf,
                            raw_target=tf,
                            raw_gold_target=tf,
                            name=model.base.forces_name,
                            normalizer=norm_f,
                            n_node=r_graph.n_node,
                            fix_atoms=r_graph.fix_atoms,
                            loss_type=model.base.forces_loss_type,
                            training=False,
                        ).loss
                    finally:
                        norm_f.online = was_on
                    r_loss = r_loss + float(args.forces_loss_weight) * fl
            total_loss = total_loss + float(args.replay_weight) * r_loss
            m_dft["replay_loss"] = r_terms["loss"]

        total_loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(grad_params, args.grad_clip))
        if math.isfinite(gnorm):
            opt.step()
            ema.update(model.head)
            if base_ema is not None:
                base_ema.update(model.base)
        else:
            opt.zero_grad(set_to_none=True)
        sched.step()

        if step in (1, 25, 100) or step % 100 == 0:
            print(
                f"[DFT-FT {step:4d}/{args.steps}] ({time.perf_counter()-t_start:.0f}s) "
                f"relF={m_dft['eckart_rel_frob']:.5f} eig={m_dft['eig_mae']:.5f} "
                f"low8={m_dft['low8_err']:.5f} torq={m_dft['torque_mae']:.5f} "
                f"rep={m_dft.get('replay_loss', 0.0):.5f} gnorm={gnorm:.2f}",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.steps:
            table_cur_holder = None
            ctx_b = base_ema.average_parameters(model.base) if base_ema is not None else contextlib.nullcontext()
            with ema.average_parameters(model.head), ctx_b:
                table_cur = fit_rigid_projection_table(model, dft_train, device)
                table_cur_holder = table_cur
                proj_cur = RigidProjection(table_cur, steps=6).to(device)
                v_dev = evaluate_dft_with_and_without_projection(
                    model, proj_cur, dev895, device, compute_orb_autograd_hvp=(step == args.steps)
                )
                v_hold = evaluate_dft_with_and_without_projection(model, proj_cur, holdout, device)
                v_lg = (
                    evaluate_dft_with_and_without_projection(
                        model, proj_cur, large36, device, compute_orb_autograd_hvp=True, measure_latency=True
                    )
                    if large36
                    else {}
                )

                rec = {"step": step, "dev895": v_dev, "holdout": v_hold, "large36": v_lg}
                with log_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")

                r895 = v_dev["raw"]
                p895 = v_dev["projected"]
                print(
                    f"\n=== [DFT-FT VAL step={step}] ===\n"
                    f"  dev895 RAW : RelFrob={r895['median_relative_frobenius']:.5f}, "
                    f"Eig={r895['median_eigenvalue_mae']:.5f}, Cos={r895['median_first_mode_abs_cosine']:.5f}, "
                    f"Low3={r895['median_low3_subspace_overlap']:.5f} [H_MAE={r895['median_hessian_mae']:.5f}]\n"
                    f"  dev895 PROJ: RelFrob={p895['median_relative_frobenius']:.5f}, "
                    f"Eig={p895['median_eigenvalue_mae']:.5f}, Cos={p895['median_first_mode_abs_cosine']:.5f}, "
                    f"Low3={p895['median_low3_subspace_overlap']:.5f} [H_MAE={p895['median_hessian_mae']:.5f}]",
                    flush=True,
                )
                if v_hold:
                    ph = v_hold["projected"]
                    print(
                        f"  hold183 PROJ: RelFrob={ph['median_relative_frobenius']:.5f}, "
                        f"Eig={ph['median_eigenvalue_mae']:.5f}, Cos={ph['median_first_mode_abs_cosine']:.5f}, "
                        f"Low3={ph['median_low3_subspace_overlap']:.5f} [H_MAE={ph['median_hessian_mae']:.5f}]",
                        flush=True,
                    )
                if v_lg:
                    rl = v_lg["raw"]
                    pl = v_lg["projected"]
                    print(
                        f"  large36 RAW : RelFrob={rl['median_relative_frobenius']:.5f}, Eig={rl['median_eigenvalue_mae']:.5f}, "
                        f"Cos={rl['median_first_mode_abs_cosine']:.5f}, Low3={rl['median_low3_subspace_overlap']:.5f}, "
                        f"SoftOrb={rl.get('median_soft_hvp_rel_orb',0):.4f}, ms={rl.get('median_latency_ms',0):.1f} "
                        f"[H_MAE={rl['median_hessian_mae']:.5f}]\n"
                        f"  large36 PROJ: RelFrob={pl['median_relative_frobenius']:.5f}, Eig={pl['median_eigenvalue_mae']:.5f}, "
                        f"Cos={pl['median_first_mode_abs_cosine']:.5f}, Low3={pl['median_low3_subspace_overlap']:.5f}, "
                        f"SoftOrb={pl.get('median_soft_hvp_rel_orb',0):.4f}, ms={pl.get('median_latency_ms',0):.1f} "
                        f"[H_MAE={pl['median_hessian_mae']:.5f}]\n",
                        flush=True,
                    )
                is_bh = bool(model.head.config.get("born_huang_basis", False))
                sel_cohort = r895 if (is_bh and not args.train_through_projection) else p895
                if args.selection_metric == "relative_frobenius":
                    score = sel_cohort["median_relative_frobenius"] + 0.10 * sel_cohort["median_eigenvalue_mae"]
                else:
                    score = sel_cohort["median_hessian_mae"] + 0.08 * sel_cohort["median_eigenvalue_mae"]
                payload = {
                    "step": step,
                    "head_config": dict(model.head.config),
                    "head": model.head.state_dict(),
                    "table": None if (is_bh and not args.save_rigid_table) else table_cur,
                    "validation": rec,
                }
                if args.train_base:
                    payload["train_base"] = True
                    payload["base"] = model.base.state_dict()
                torch.save(payload, args.output / f"dft_ft_step_{step}.pt")
                if not is_bh or args.save_rigid_table:
                    np.save(args.output / f"table_step_{step}.npy", table_cur)
                if score < best_score:
                    best_score = score
                    torch.save(payload, args.output / "dft_ft_best.pt")
                    if not is_bh or args.save_rigid_table:
                        np.save(args.output / "table_best.npy", table_cur)
            if args.refresh_projector and table_cur_holder is not None:
                projector = RigidProjection(table_cur_holder, steps=6).to(device)

    st_tmp = status_file.with_suffix(".tmp")
    st_tmp.write_text(
        json.dumps(
            {
                "dft_ft_complete": True,
                "steps": int(args.steps),
                "best_score": float(best_score),
                "init_checkpoint": str(args.init_checkpoint),
            },
            indent=2,
        )
        + "\n"
    )
    st_tmp.replace(status_file)


if __name__ == "__main__":
    main()
