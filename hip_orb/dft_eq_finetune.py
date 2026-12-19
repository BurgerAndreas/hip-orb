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
    ):
        self.omol_index = int(omol_index)
        self.z = np.asarray(z, dtype=np.int64)
        self.pos = np.asarray(pos, dtype=np.float64)
        self.charge = int(charge)
        self.spin = int(spin)
        self.natoms = len(self.z)
        self.f_orb = np.asarray(f_orb, dtype=np.float64)  # (N, 3)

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
    # Compute conservative OrbMol-v2 forces in batches of 16 molecules once at startup
    forces_list: list[np.ndarray] = []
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
        off = 0
        for nb in batch_ns:
            forces_list.append(f_all[off : off + nb].copy())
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
            _DFTTrainSample(int(raw["omol_index"][i]), z, pos, q, s, h_full, forces_list[i])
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


def dft_spectral_batch_loss(
    model: EquivariantHIPOrb,
    batch_samples: list[_DFTTrainSample],
    rng: np.random.Generator,
    device: torch.device,
    *,
    projector: RigidProjection | None = None,
    train_through_projection: bool = False,
    eig_weight: float = 1.0,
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
    ix = compact_indices(tuple(sizes), str(device))
    feat = model.features(graph, sizes=sizes_t)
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
    reduced_mats: list[torch.Tensor] = []
    target_ws: list[torch.Tensor] = []

    atom_off = 0
    pair_off = 0
    eye3 = torch.eye(3, device=device, dtype=torch.float64)
    for s, r_np in zip(batch_samples, rots_np, strict=True):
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

        # Direct rotational-torque force consistency on raw prediction: H (e_a x dx) + e_a x F_orb = 0
        dx = pos_t - pos_t.mean(dim=0, keepdim=True)
        rot_x = torch.linalg.cross(eye3[:, None, :], dx[None, :, :], dim=-1).reshape(3, 3 * n).T  # (3N, 3)
        rot_f = torch.linalg.cross(eye3[:, None, :], f_t[None, :, :], dim=-1).reshape(3, 3 * n).T  # (3N, 3)
        torque_res = (h_ref @ rot_x + rot_f) / math.sqrt(max(3 * n, 1))
        torque_terms.append(torque_res.abs().mean())

        if train_through_projection and projector is not None:
            h_eval = projector(h_ref, pos_t, f_t, z_t)
        else:
            h_eval = h_ref
        pred_mats64.append(h_eval)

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

    metrics = {
        "dft_loss": float(loss.detach()),
        "eckart_rel_frob": float(relf_t.detach().mean()),
        "eckart_mae": float(eck_t.detach().mean()),
        "eig_mae": float(eig_maes.detach().mean()),
        "low8_err": float(low8_t.detach().mean()),
        "soft4_rel": float(soft_t.detach().mean()),
        "torque_mae": float(torq_t.detach().mean()),
    }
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
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument(
        "--selection-metric",
        choices=("relative_frobenius", "hessian_mae"),
        default="relative_frobenius",
    )
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--grad-clip", type=float, default=2.0)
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

        extra_hc = {"readout_version": int(hc.get("readout_version", 1))}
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
    if args.train_index is not None and args.train_index.exists() and args.replay_weight > 0:
        t_ds = OrbMolDataset(args.train_index, training_only=True, cache_mode="arrays", cache_bytes=256 << 20, max_open=8)
        sel = np.flatnonzero((t_ds.natoms >= 2) & (t_ds.natoms <= 200))
        counts = np.diff(t_ds.ptr)[sel]
        t_ds.paths = [t_ds.paths[i] for i in sel]
        t_ds.sources = [t_ds.sources[i] for i in sel]
        t_ds.natoms = t_ds.natoms[sel]
        t_ds.ptr = np.r_[0, np.cumsum(counts)]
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

    opt = torch.optim.AdamW(model.head.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.08, cycle_momentum=False
    )
    ema = EMAHead(model.head, decay=args.ema_decay)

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
            r_ix = compact_indices(r_sizes, str(device))
            r_feat = model.features(r_graph, sizes=r_batch["sizes"])
            r_feat.packed_layout = r_ix
            pb, pd = model.head._batched_forward(r_feat, as_tensor="pair-blocks")
            masses = atomic_mass_table(str(device))[r_graph.node_features["atomic_numbers"].long()]
            r_loss, r_terms = equivariant_packed_loss(
                pb,
                pd,
                r_batch["hessian_upper"].to(device, non_blocking=True),
                r_batch["rotation"].to(device, non_blocking=True),
                r_feat.positions,
                masses,
                r_ix,
                len(r_sizes),
                loss_mode="composite",
                step_seed=step,
            )
            total_loss = total_loss + float(args.replay_weight) * r_loss
            m_dft["replay_loss"] = r_terms["loss"]

        total_loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.head.parameters(), args.grad_clip))
        if math.isfinite(gnorm):
            opt.step()
            ema.update(model.head)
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
            with ema.average_parameters(model.head):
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
                if args.selection_metric == "relative_frobenius":
                    score = p895["median_relative_frobenius"] + 0.10 * p895["median_eigenvalue_mae"]
                else:
                    score = p895["median_hessian_mae"] + 0.08 * p895["median_eigenvalue_mae"]
                payload = {
                    "step": step,
                    "head_config": dict(model.head.config),
                    "head": model.head.state_dict(),
                    "table": table_cur,
                    "validation": rec,
                }
                torch.save(payload, args.output / f"dft_ft_step_{step}.pt")
                np.save(args.output / f"table_step_{step}.npy", table_cur)
                if score < best_score:
                    best_score = score
                    torch.save(payload, args.output / "dft_ft_best.pt")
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
