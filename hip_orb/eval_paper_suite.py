"""Unified paper evaluation suite for HIP-Orb (CartesianTensorHIPOrb, EquivariantHIPOrb, legacy HIPOrb, and OrbMol-v2 autograd):
  1. Full-Hessian + Grimme-QRRHO Thermochemistry (`dev895`, `holdout183`, `large36`)
     - RelFrob, Eig (eV/A^2), Cos, Low3, H_MAE
     - Harmonic frequency MAE (cm^-1, all / low <500 / high >=500), ZPVE MAE (kcal/mol),
       298.15 K Grimme-QRRHO vibrational free energy G_vib MAE (kcal/mol) & S_vib MAE (cal/mol/K)
  2. Large-Molecule Ground-Truth DFT FD-HVP Suite (N = 154-675 atoms, `dft_fd_hvp_n154_675.npz`)
     - Linear-scaling `predict_hvp` vs DFT FD-HVP and OrbMol-v2 autograd HVP (mw_vib_hvp_rel_rmse, cos, latency, VRAM)
"""

from __future__ import annotations

import argparse
import csv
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

import numpy as np
import torch
from ase import Atoms

from hip_orb.chunked_hvp import predict_hvp
from hip_orb.equivariant_head import EquivariantHIPOrb
from hip_orb.graphs import canonical_message_graph, refresh_message_vectors
from hip_orb.packed_eq_training import (
    _CachedDFTStructure,
    _vib_basis_np,
    compare_pred_to_cached_dft,
    load_cached_dft_npz,
    summarize_dft_rows,
)
from hip_orb.rigid_projection import RigidProjection

# CODATA 2018 exact constants for harmonic spectroscopy & Grimme QRRHO thermochemistry
_E_CHARGE = 1.602176634e-19       # J / eV
_AMU_KG = 1.66053906660e-27       # kg / amu
_C_CM_S = 2.99792458e10           # cm / s
_H_PLANCK = 6.62607015e-34        # J * s
_HBAR = _H_PLANCK / (2.0 * math.pi)
_KB = 1.380649e-23                # J / K
_NA = 6.02214076e23               # 1 / mol
_R_KCAL = (_KB * _NA) / 4184.0    # kcal / (mol * K) = 0.00198720425864083...
_WAVENUMBER_FACTOR = math.sqrt(_E_CHARGE * 1e20 / _AMU_KG) / (2.0 * math.pi * _C_CM_S)  # 521.47083... cm^-1
_CM1_TO_KCAL_MOL = (_H_PLANCK * _C_CM_S * _NA) / 4184.0  # 0.002859144... kcal/mol


def eigvals_to_signed_cm1(w_ev_a2_amu: np.ndarray) -> np.ndarray:
    w = np.asarray(w_ev_a2_amu, dtype=np.float64)
    return np.sign(w) * np.sqrt(np.abs(w)) * _WAVENUMBER_FACTOR


def grimme_qrrho_thermo(
    nu_cm1: np.ndarray,
    temp_k: float = 298.15,
    omega0_cm1: float = 100.0,
    b_av_kg_m2: float = 1.0e-44,
) -> dict[str, float]:
    """Compute ZPVE (kcal/mol), E_vib_thermal (kcal/mol), S_vib (cal/mol/K), and G_vib (kcal/mol)."""
    nu = np.asarray(nu_cm1, dtype=np.float64)
    pos_nu = nu[nu > 0.0]
    zpve_kcal = float(0.5 * _CM1_TO_KCAL_MOL * np.sum(pos_nu)) if pos_nu.size else 0.0

    # Filter modes > 1.0 cm^-1 for thermal population / entropy
    real_nu = nu[nu > 1.0]
    if real_nu.size == 0:
        return {
            "zpve_kcal": zpve_kcal,
            "etherm_kcal": 0.0,
            "svib_cal_molK": 0.0,
            "gvib_kcal": zpve_kcal,
        }

    hc_nu_j = _H_PLANCK * _C_CM_S * real_nu
    theta = np.minimum(hc_nu_j / (_KB * temp_k), 500.0)
    expm1_t = np.expm1(theta)
    exp_neg_t = np.exp(-theta)

    # Harmonic thermal vibrational energy & entropy
    etherm_kcal = float(_R_KCAL * temp_k * np.sum(theta / expm1_t))
    s_harm_r = (theta / expm1_t) - np.log(np.maximum(1.0 - exp_neg_t, 1e-300))

    # Grimme (2012) free-rotor entropy interpolation for low-frequency modes
    omega_rad_s = 2.0 * math.pi * _C_CM_S * real_nu
    mu = _HBAR / (2.0 * omega_rad_s)
    mu_eff = (mu * b_av_kg_m2) / (mu + b_av_kg_m2)
    s_rot_r = 0.5 + 0.5 * np.log((8.0 * (math.pi**3) * mu_eff * _KB * temp_k) / (_H_PLANCK**2))

    w_damp = 1.0 / (1.0 + (omega0_cm1 / real_nu) ** 4)
    s_qrrho_kcal_K = float(_R_KCAL * np.sum(w_damp * s_harm_r + (1.0 - w_damp) * s_rot_r))
    gvib_kcal = zpve_kcal + etherm_kcal - temp_k * s_qrrho_kcal_K
    return {
        "zpve_kcal": zpve_kcal,
        "etherm_kcal": etherm_kcal,
        "svib_cal_molK": s_qrrho_kcal_K * 1000.0,
        "gvib_kcal": gvib_kcal,
    }


def compare_with_thermo(h_pred: np.ndarray, ref: _CachedDFTStructure) -> dict[str, float]:
    row = compare_pred_to_cached_dft(h_pred, ref)
    hp = 0.5 * (np.asarray(h_pred, dtype=np.float64) + np.asarray(h_pred, dtype=np.float64).T)
    mw_p = hp / np.outer(ref.sm3, ref.sm3)
    red_p = ref.basis.T @ mw_p @ ref.basis
    red_p = 0.5 * (red_p + red_p.T)
    wp = np.linalg.eigvalsh(red_p)

    nu_pred = eigvals_to_signed_cm1(wp)
    nu_ref = eigvals_to_signed_cm1(ref.w_ref)
    abs_df = np.abs(nu_pred - nu_ref)
    row["freq_mae_cm1"] = float(abs_df.mean())

    low_mask = (nu_ref > 0.0) & (nu_ref < 500.0)
    high_mask = nu_ref >= 500.0
    if np.any(low_mask):
        row["freq_low500_mae_cm1"] = float(abs_df[low_mask].mean())
    if np.any(high_mask):
        row["freq_high500_mae_cm1"] = float(abs_df[high_mask].mean())

    th_p = grimme_qrrho_thermo(nu_pred)
    th_r = grimme_qrrho_thermo(nu_ref)
    row["zpve_mae_kcal"] = abs(th_p["zpve_kcal"] - th_r["zpve_kcal"])
    row["gvib_298k_mae_kcal"] = abs(th_p["gvib_kcal"] - th_r["gvib_kcal"])
    row["svib_298k_mae_cal_molK"] = abs(th_p["svib_cal_molK"] - th_r["svib_cal_molK"])
    row["n_imag_pred"] = float(np.sum(nu_pred < -15.0))
    row["n_imag_ref"] = float(np.sum(nu_ref < -15.0))
    row["imag_count_match"] = float(int(np.sum(nu_pred < -15.0) == np.sum(nu_ref < -15.0)))

    # Measure direct Cartesian translational and rotational zero-mode residuals on raw prediction
    n_at = ref.natoms
    if n_at >= 1:
        tr_vecs = np.zeros((3 * n_at, 3), dtype=np.float64)
        for ax in range(3):
            tr_vecs[ax::3, ax] = 1.0 / math.sqrt(n_at)
        row["trans_null_rmse"] = float(np.linalg.norm(hp @ tr_vecs) / math.sqrt(3.0))
        dx_c = ref.pos - ref.pos.mean(axis=0, keepdims=True)
        rot_vecs = []
        for ax in range(3):
            e_ax = np.zeros(3, dtype=np.float64)
            e_ax[ax] = 1.0
            rv = np.cross(e_ax[None, :], dx_c).reshape(-1)
            rn = float(np.linalg.norm(rv))
            if rn > 1e-10:
                rot_vecs.append(rv / rn)
        if rot_vecs:
            rmat = np.stack(rot_vecs, axis=1)
            row["rot_null_rmse"] = float(np.linalg.norm(hp @ rmat) / math.sqrt(len(rot_vecs)))
        else:
            row["rot_null_rmse"] = 0.0
    return row


def summarize_full_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    out = summarize_dft_rows(rows)
    extra_keys = (
        "freq_mae_cm1",
        "freq_low500_mae_cm1",
        "freq_high500_mae_cm1",
        "zpve_mae_kcal",
        "gvib_298k_mae_kcal",
        "svib_298k_mae_cal_molK",
        "trans_null_rmse",
        "rot_null_rmse",
    )
    for k in extra_keys:
        vals = [r[k] for r in rows if k in r and math.isfinite(r[k])]
        if vals:
            out[f"median_{k}"] = float(np.median(vals))
            out[f"mean_{k}"] = float(np.mean(vals))
    matches = [r["imag_count_match"] for r in rows if "imag_count_match" in r]
    if matches:
        out["imag_count_accuracy"] = float(np.mean(matches))
    return out


def load_any_orb_model(spec: str, weights_path: Path, device: str = "cuda"):
    """Load an Equivariant/Cartesian checkpoint, a legacy HIPOrb checkpoint (`legacy:path`), or `autograd`."""
    if spec == "autograd":
        from hip_orb.cartesian_tensor_head import CartesianTensorHIPOrb

        m = CartesianTensorHIPOrb.pretrained(
            device=device,
            precision="float32-highest",
            weights_path=weights_path,
            channels=64,
            num_layers=1,
            readout_hidden=64,
            readout_version=2,
            use_bf16_gemms=False,
        )
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return "autograd", m, None

    if spec.startswith("legacy:"):
        ckpt_path = Path(spec.split(":", 1)[1])
        from hip_orb.benchmark import enable_batched_harmonics
        from hip_orb.benchmark_speed import head_options
        from hip_orb.model import HIPOrb

        enable_batched_harmonics()
        s = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = dict(s["head_config"])
        options = head_options(cfg)
        options["cutoff"] = cfg.get("cutoff")
        if cfg.get("extra_orb_initialization") == "random":
            options.setdefault("orb_initialization", "random")
        m = HIPOrb.pretrained(
            device=device,
            precision="float32-highest",
            weights_path=weights_path,
            **options,
        )
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        m.head.load_state_dict(s["head"], strict=True)
        m.eval()
        return "legacy", m, None

    ckpt_path = Path(spec)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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
    m = ModelCls.pretrained(
        device=device,
        precision="float32-highest",
        weights_path=weights_path,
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

    m.head.load_state_dict(ckpt["head"], strict=True)
    if ckpt.get("ema") is not None and "shadow" in ckpt["ema"]:
        with torch.no_grad():
            for name, param in m.head.named_parameters():
                if name in ckpt["ema"]["shadow"]:
                    param.copy_(ckpt["ema"]["shadow"][name].to(device=device, dtype=param.dtype))
    m._base_modified = False
    if ckpt.get("base") is not None:
        m.base.load_state_dict(ckpt["base"], strict=True)
        m._base_modified = True
        if ckpt.get("base_ema") is not None and "shadow" in ckpt["base_ema"]:
            with torch.no_grad():
                for name, param in m.base.named_parameters():
                    if name in ckpt["base_ema"]["shadow"]:
                        param.copy_(ckpt["base_ema"]["shadow"][name].to(device=device, dtype=param.dtype))
    m.eval()
    is_bh = bool(hc.get("born_huang_basis", False))
    projector = None
    if ckpt.get("table") is not None:
        projector = RigidProjection(np.asarray(ckpt["table"]), steps=6).to(device)
    elif not is_bh and (ckpt_path.parent / "table_best.npy").exists():
        projector = RigidProjection(np.load(ckpt_path.parent / "table_best.npy"), steps=6).to(device)
    return "equivariant", m, projector


def orb_autograd_dense_hessian(model, atoms: Atoms, device: str = "cuda") -> np.ndarray:
    base, adapter = model.base, model.adapter
    n = len(atoms)
    base.train(True)
    try:
        with torch.enable_grad():
            g = refresh_message_vectors(canonical_message_graph(adapter.from_ase_atoms_list([atoms], device=device)))
            pos = g.node_features["positions"]
            pos.requires_grad_(True)
            f = base.predict(g, split=False)[base.grad_forces_name].reshape(-1)
            cols = []
            for k in range(3 * n):
                gk = -torch.autograd.grad(f[k], pos, retain_graph=(k + 1 < 3 * n))[0].detach().double().cpu().numpy().reshape(-1)
                cols.append(gk)
            h = np.stack(cols, axis=1)
            return 0.5 * (h + h.T)
    finally:
        base.train(False)


def eval_dft_cohort_full(
    kind: str,
    model,
    projector: RigidProjection | None,
    cohort: list[_CachedDFTStructure],
    device: str = "cuda",
) -> dict[str, dict[str, float]]:
    raw_rows: list[dict[str, float]] = []
    proj_rows: list[dict[str, float]] = []
    raw_ms: list[float] = []
    proj_ms: list[float] = []

    for idx, s in enumerate(cohort):
        atoms = Atoms(numbers=s.z, positions=s.pos, info={"charge": s.charge, "spin": s.spin})
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if kind == "autograd":
            h_raw = orb_autograd_dense_hessian(model, atoms, device=device)
            torch.cuda.synchronize()
            raw_ms.append((time.perf_counter() - t0) * 1000.0)
            raw_rows.append(compare_with_thermo(h_raw, s))
            continue

        g = refresh_message_vectors(canonical_message_graph(model.adapter.from_ase_atoms_list([atoms], device=device)))
        with torch.no_grad():
            hs = model(g)
            if isinstance(hs, dict):
                hs = hs["hessian"]
            if isinstance(hs, (list, tuple)):
                hs = hs[0]
            h_t = hs.reshape(3 * s.natoms, 3 * s.natoms).double()
        torch.cuda.synchronize()
        dt_raw = (time.perf_counter() - t0) * 1000.0
        raw_ms.append(dt_raw)
        h_raw = h_t.detach().cpu().numpy()
        raw_rows.append(compare_with_thermo(h_raw, s))

        if projector is not None:
            torch.cuda.synchronize()
            tp0 = time.perf_counter()
            with torch.enable_grad():
                ef = model.base(g)
            f_orb = ef[model.base.grad_forces_name].detach().double()
            with torch.no_grad():
                pos64 = torch.as_tensor(s.pos, device=device, dtype=torch.float64)
                z_t = torch.as_tensor(s.z, device=device, dtype=torch.long)
                h_p = projector(h_t, pos64, f_orb, z_t).detach().cpu().numpy()
            torch.cuda.synchronize()
            proj_ms.append(dt_raw + (time.perf_counter() - tp0) * 1000.0)
            proj_rows.append(compare_with_thermo(h_p, s))

    res = {"raw": summarize_full_rows(raw_rows)}
    if raw_ms:
        res["raw"]["median_latency_ms"] = float(np.median(raw_ms))
    if proj_rows:
        res["projected"] = summarize_full_rows(proj_rows)
        res["projected"]["median_latency_ms"] = float(np.median(proj_ms))
    return res


def _project_rigid_free_cart(vec: np.ndarray, pos: np.ndarray) -> np.ndarray:
    n = pos.shape[0]
    r = pos - pos.mean(axis=0, keepdims=True)
    basis = []
    for k in range(3):
        b = np.zeros((n, 3), dtype=np.float64)
        b[:, k] = 1.0
        basis.append(b.reshape(-1))
    for k in range(3):
        ax = np.zeros(3, dtype=np.float64)
        ax[k] = 1.0
        basis.append(np.cross(ax[None, :], r).reshape(-1))
    q, rmat = np.linalg.qr(np.stack(basis, axis=1))
    keep = np.abs(np.diag(rmat)) > 1e-10
    q = q[:, keep]
    x = vec.reshape(-1).astype(np.float64)
    return (x - q @ (q.T @ x)).reshape(n, 3)


def _fd_hvp_metrics(hv: np.ndarray, ref: np.ndarray, v: np.ndarray, z: np.ndarray, pos: np.ndarray) -> dict[str, float]:
    hv64 = np.asarray(hv, dtype=np.float64)
    ref64 = np.asarray(ref, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    diff = hv64 - ref64
    hv_n = float(np.linalg.norm(hv64))
    ref_n = float(np.linalg.norm(ref64))
    cos = float(np.sum(hv64 * ref64) / (max(hv_n, 1e-30) * max(ref_n, 1e-30)))
    curv = float(np.sum(v64 * hv64))
    curv_ref = float(np.sum(v64 * ref64))

    hv_rf = _project_rigid_free_cart(hv64, pos)
    ref_rf = _project_rigid_free_cart(ref64, pos)
    rf_cos = float(np.sum(hv_rf * ref_rf) / (max(np.linalg.norm(hv_rf), 1e-30) * max(np.linalg.norm(ref_rf), 1e-30)))
    rf_rel = float(np.linalg.norm(hv_rf - ref_rf) / max(np.linalg.norm(ref_rf), 1e-30))

    basis, sm3 = _vib_basis_np(z, pos)
    hv_mw = basis @ (basis.T @ (hv64.reshape(-1) / sm3))
    ref_mw = basis @ (basis.T @ (ref64.reshape(-1) / sm3))
    mw_cos = float(np.sum(hv_mw * ref_mw) / (max(np.linalg.norm(hv_mw), 1e-30) * max(np.linalg.norm(ref_mw), 1e-30)))
    mw_rel = float(np.linalg.norm(hv_mw - ref_mw) / max(np.linalg.norm(ref_mw), 1e-30))
    return {
        "cart_hvp_rel_rmse": float(np.linalg.norm(diff) / max(ref_n, 1e-30)),
        "cart_hvp_cos": cos,
        "rf_hvp_rel_rmse": rf_rel,
        "rf_hvp_cos": rf_cos,
        "mw_vib_hvp_rel_rmse": mw_rel,
        "mw_vib_hvp_cos": mw_cos,
        "curv_rel_err": abs(curv - curv_ref) / max(abs(curv_ref), 1e-12),
    }


def _make_padded_atoms(z: np.ndarray, pos: np.ndarray, charge: int, spin: int) -> Atoms:
    p = np.asarray(pos, dtype=np.float64)
    low = p.min(axis=0)
    ext = p.max(axis=0) - low
    atoms = Atoms(numbers=z, positions=p - low + 20.0, cell=np.diag(ext + 40.0), pbc=False)
    atoms.info.update(charge=int(charge), spin=int(spin))
    return atoms


def _orb_autograd_hvp(model, z: np.ndarray, pos: np.ndarray, charge: int, spin: int, v: np.ndarray, device: str = "cuda") -> tuple[np.ndarray, float]:
    base, adapter = model.base, model.adapter
    atoms = _make_padded_atoms(z, pos, charge, spin)
    base.train(True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        with torch.enable_grad():
            g = refresh_message_vectors(canonical_message_graph(adapter.from_ase_atoms_list([atoms], device=device)))
            positions = g.node_features["positions"]
            positions.requires_grad_(True)
            force = base.predict(g, split=False)[base.grad_forces_name].reshape(-1)
            vt = torch.as_tensor(v.reshape(-1), device=force.device, dtype=force.dtype)
            hv = -torch.autograd.grad((force * vt).sum(), positions)[0].detach().double().cpu().numpy()
            torch.cuda.synchronize()
            return hv.reshape(len(z), 3), (time.perf_counter() - t0) * 1000.0
    finally:
        base.train(False)


def eval_ef_drift_and_dft_forces(
    model,
    ref_model,
    cohorts: dict[str, list[_CachedDFTStructure]],
    dft1078_forces_npz: Path | None,
    device: str = "cuda",
) -> dict[str, dict[str, float]]:
    """Evaluate Energy/Force drift vs unmodified OrbMol-v2 and Force MAE/RMSE vs ORCA dft1078_forces.npz."""
    dft_force_map: dict[int, np.ndarray] = {}
    if dft1078_forces_npz is not None and dft1078_forces_npz.exists():
        fd = np.load(dft1078_forces_npz, allow_pickle=True)
        oids = fd["omol_index"]
        aptr = fd["atom_ptr"]
        f_all = fd["forces"]
        has_f = fd["has_forces"]
        for i, oid in enumerate(oids):
            if bool(has_f[i]):
                dft_force_map[int(oid)] = np.asarray(f_all[int(aptr[i]) : int(aptr[i + 1])], dtype=np.float64)

    out: dict[str, dict[str, float]] = {}
    for cname, structs in cohorts.items():
        if not structs:
            continue
        e_drifts_mev_atom: list[float] = []
        f_drifts_mev_a: list[float] = []
        f_dft_maes_mev_a: list[float] = []
        f_dft_rmses_mev_a: list[float] = []
        for s in structs:
            atoms = Atoms(numbers=s.z, positions=s.pos, info={"charge": s.charge, "spin": s.spin})
            g = refresh_message_vectors(canonical_message_graph(model.adapter.from_ase_atoms_list([atoms], device=device)))
            with torch.enable_grad():
                ef = model.base(g)
            e_p = float(
                (
                    ef[model.base.energy_name].detach().double().cpu().reshape(-1)
                    + model.base.heads[model.base.energy_name].reference(g.atomic_numbers, g.n_node).detach().double().cpu().reshape(-1)
                ).item()
            )
            f_p = ef[model.base.grad_forces_name].detach().double().cpu().numpy().reshape(-1, 3)

            if ref_model is model:
                e_drifts_mev_atom.append(0.0)
                f_drifts_mev_a.append(0.0)
            else:
                g_r = refresh_message_vectors(canonical_message_graph(ref_model.adapter.from_ase_atoms_list([atoms], device=device)))
                with torch.enable_grad():
                    ef_r = ref_model.base(g_r)
                e_r = float(
                    (
                        ef_r[ref_model.base.energy_name].detach().double().cpu().reshape(-1)
                        + ref_model.base.heads[ref_model.base.energy_name].reference(g_r.atomic_numbers, g_r.n_node).detach().double().cpu().reshape(-1)
                    ).item()
                )
                f_r = ef_r[ref_model.base.grad_forces_name].detach().double().cpu().numpy().reshape(-1, 3)
                e_drifts_mev_atom.append(abs(e_p - e_r) * 1000.0 / max(1, s.natoms))
                f_drifts_mev_a.append(float(np.abs(f_p - f_r).mean() * 1000.0))

            if int(s.omol_index) in dft_force_map:
                f_dft = dft_force_map[int(s.omol_index)]
                if f_dft.shape == f_p.shape:
                    diff = (f_p - f_dft) * 1000.0
                    f_dft_maes_mev_a.append(float(np.abs(diff).mean()))
                    f_dft_rmses_mev_a.append(float(np.sqrt(np.mean(diff**2))))

        row = {
            "n_structures": len(structs),
            "mean_teacher_e_drift_mev_per_atom": float(np.mean(e_drifts_mev_atom)),
            "median_teacher_e_drift_mev_per_atom": float(np.median(e_drifts_mev_atom)),
            "mean_teacher_f_drift_mev_per_A": float(np.mean(f_drifts_mev_a)),
            "median_teacher_f_drift_mev_per_A": float(np.median(f_drifts_mev_a)),
        }
        if f_dft_maes_mev_a:
            row["n_dft_forces"] = len(f_dft_maes_mev_a)
            row["mean_dft_force_mae_mev_per_A"] = float(np.mean(f_dft_maes_mev_a))
            row["median_dft_force_mae_mev_per_A"] = float(np.median(f_dft_maes_mev_a))
            row["mean_dft_force_rmse_mev_per_A"] = float(np.mean(f_dft_rmses_mev_a))
        out[cname] = row
    return out


def eval_fd_hvp_n154_675(
    models_dict: dict[str, tuple[str, object, object]],
    fd_npz_path: Path,
    out_csv: Path | None,
    device: str = "cuda",
    ref_base_model: object | None = None,
) -> dict[str, dict[str, float]]:
    hvp = np.load(fd_npz_path, allow_pickle=True)
    sap = hvp["atom_ptr"]
    pp = hvp["probe_ptr"]
    sids = hvp["structure_id"]
    funcs = hvp["functional"]
    pnames = hvp["probe_name"]
    n_probes = len(hvp["probe_structure_idx"])

    any_model = ref_base_model if ref_base_model is not None else next(iter(models_dict.values()))[1]
    orb_ad_cache: dict[int, tuple[np.ndarray, float]] = {}
    for pidx in range(n_probes):
        sidx = int(hvp["probe_structure_idx"][pidx])
        s, e = int(sap[sidx]), int(sap[sidx + 1])
        p0, p1 = int(pp[pidx]), int(pp[pidx + 1])
        z = hvp["atomic_numbers"][s:e].astype(np.int64)
        pos = hvp["coords"][s:e].astype(np.float64)
        v = hvp["probe_v"][p0:p1].astype(np.float64)
        ch, sp = int(hvp["charge"][sidx]), int(hvp["spin_multiplicity"][sidx])
        orb_ad_cache[pidx] = _orb_autograd_hvp(any_model, z, pos, ch, sp, v, device=device)

    all_rows: list[dict] = []
    per_model_dft: dict[str, list[dict[str, float]]] = {k: [] for k in list(models_dict) + ["orbmol_v2_autograd"]}
    per_model_teacher: dict[str, list[dict[str, float]]] = {k: [] for k in models_dict}
    per_model_ms: dict[str, list[float]] = {k: [] for k in list(models_dict) + ["orbmol_v2_autograd"]}

    for pidx in range(n_probes):
        sidx = int(hvp["probe_structure_idx"][pidx])
        s, e = int(sap[sidx]), int(sap[sidx + 1])
        p0, p1 = int(pp[pidx]), int(pp[pidx + 1])
        n = int(hvp["natoms"][sidx])
        z = hvp["atomic_numbers"][s:e].astype(np.int64)
        pos = hvp["coords"][s:e].astype(np.float64)
        v = hvp["probe_v"][p0:p1].astype(np.float64)
        dft_hv = hvp["probe_hvp"][p0:p1].astype(np.float64)
        ch, sp = int(hvp["charge"][sidx]), int(hvp["spin_multiplicity"][sidx])
        func = str(funcs[sidx])

        ad_hv, ad_ms = orb_ad_cache[pidx]
        per_model_ms["orbmol_v2_autograd"].append(ad_ms)
        m_ad_dft = _fd_hvp_metrics(ad_hv, dft_hv, v, z, pos)
        per_model_dft["orbmol_v2_autograd"].append(m_ad_dft)
        all_rows.append({"probe_idx": pidx, "structure_id": str(sids[sidx]), "natoms": n, "functional": func,
                         "probe_name": str(pnames[pidx]), "model": "orbmol_v2_autograd", "reference": "dft_fd_hvp",
                         "latency_ms": round(ad_ms, 2), **m_ad_dft})

        atoms = _make_padded_atoms(z, pos, ch, sp)
        for label, (kind, model, _) in models_dict.items():
            if kind == "autograd":
                continue
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            g = refresh_message_vectors(canonical_message_graph(model.adapter.from_ase_atoms_list([atoms], device=device)))
            g._hip_known_molecular = True
            with torch.no_grad():
                if kind == "legacy":
                    h_dense = model(g)
                    if isinstance(h_dense, (list, tuple)):
                        h_dense = h_dense[0]
                    h_mat = h_dense.reshape(3 * n, 3 * n).double()
                    h_mat = 0.5 * (h_mat + h_mat.T)
                    vt = torch.as_tensor(v.reshape(-1), device=device, dtype=torch.float64)
                    hv_np = (h_mat @ vt).detach().cpu().numpy().reshape(n, 3)
                else:
                    hv_t = predict_hvp(model, g, v, chunk_pairs=65536)
                    hv_np = hv_t.detach().double().cpu().numpy().reshape(n, 3)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            per_model_ms[label].append(ms)

            md = _fd_hvp_metrics(hv_np, dft_hv, v, z, pos)
            mt = _fd_hvp_metrics(hv_np, ad_hv, v, z, pos)
            per_model_dft[label].append(md)
            per_model_teacher[label].append(mt)
            all_rows.append({"probe_idx": pidx, "structure_id": str(sids[sidx]), "natoms": n, "functional": func,
                             "probe_name": str(pnames[pidx]), "model": label, "reference": "dft_fd_hvp",
                             "latency_ms": round(ms, 2), **md})
            all_rows.append({"probe_idx": pidx, "structure_id": str(sids[sidx]), "natoms": n, "functional": func,
                             "probe_name": str(pnames[pidx]), "model": label, "reference": "orbmol_v2_autograd",
                             "latency_ms": round(ms, 2), **mt})

    if out_csv is not None and all_rows:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)

    summary: dict[str, dict[str, float]] = {}
    for mname, drows in per_model_dft.items():
        if not drows:
            continue
        s_entry = {
            "n_probes": len(drows),
            "median_dft_mw_vib_rel_rmse": float(np.median([r["mw_vib_hvp_rel_rmse"] for r in drows])),
            "median_dft_rf_rel_rmse": float(np.median([r["rf_hvp_rel_rmse"] for r in drows])),
            "median_dft_cart_rel_rmse": float(np.median([r["cart_hvp_rel_rmse"] for r in drows])),
            "median_dft_mw_vib_cos": float(np.median([r["mw_vib_hvp_cos"] for r in drows])),
            "median_dft_curv_rel_err": float(np.median([r["curv_rel_err"] for r in drows])),
            "median_latency_ms": float(np.median(per_model_ms[mname])),
        }
        trows = per_model_teacher.get(mname, [])
        if trows:
            s_entry["median_teacher_mw_vib_rel_rmse"] = float(np.median([r["mw_vib_hvp_rel_rmse"] for r in trows]))
            s_entry["median_teacher_mw_vib_cos"] = float(np.median([r["mw_vib_hvp_cos"] for r in trows]))
        summary[mname] = s_entry
    return summary


def _env_path(*names: str) -> Path | None:
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return Path(val)
    return None


def main() -> None:
    def_weights = _env_path("HIP_ORB_WEIGHTS_PATH", "HIP_STEP_CHECKPOINT")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-path", type=Path, default=def_weights, required=(def_weights is None))
    parser.add_argument("--dft-val-npz", type=Path, default=_env_path("HIP_DFT_VAL_NPZ"))
    parser.add_argument("--dft-dev-ids", type=Path, default=_env_path("HIP_DFT_DEV_IDS"))
    parser.add_argument("--dft-large-npz", type=Path, default=_env_path("HIP_DFT_LARGE_NPZ"))
    parser.add_argument("--dft1078-forces-npz", type=Path, default=_env_path("HIP_DFT1078_FORCES_NPZ"))
    parser.add_argument("--eval-ef-drift", action="store_true", help="Also evaluate Energy/Force drift and ORCA DFT Force MAE")
    parser.add_argument("--fd-hvp-npz", type=Path, default=_env_path("HIP_FD_HVP_NPZ"))
    parser.add_argument("--model", action="append", default=[], help="LABEL=SPEC (path, legacy:path, or autograd)")
    parser.add_argument("--skip-cohorts", type=str, default="", help="Comma-separated subset of dev895,holdout183,large36 to skip")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--fd-hvp-csv", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    skip = {x.strip() for x in args.skip_cohorts.split(",") if x.strip()}
    dev895, hold183, large36 = [], [], []
    if args.dft_val_npz is not None and args.dft_val_npz.exists():
        all_val = load_cached_dft_npz(args.dft_val_npz)
        if args.dft_dev_ids is not None and args.dft_dev_ids.exists():
            dev_ids = set(json.loads(args.dft_dev_ids.read_text()))
            dev895 = [s for s in all_val if s.omol_index in dev_ids]
            hold183 = [s for s in all_val if s.omol_index not in dev_ids]
        else:
            dev895 = all_val
    if args.dft_large_npz is not None and args.dft_large_npz.exists():
        large36 = load_cached_dft_npz(args.dft_large_npz)

    loaded_models: dict[str, tuple[str, object, object]] = {}
    results: dict[str, dict] = {"models": {}, "fd_hvp_n154_675": {}}
    ref_base_model: object | None = None

    for spec_pair in args.model:
        label, spec = spec_pair.split("=", 1)
        print(f"\n=== Loading {label} ({spec}) ===", flush=True)
        kind, model, proj = load_any_orb_model(spec, args.weights_path, device=args.device)
        loaded_models[label] = (kind, model, proj)
        if not getattr(model, "_base_modified", False) and ref_base_model is None:
            ref_base_model = model
        m_res = {}
        if dev895 and "dev895" not in skip:
            m_res["dev895"] = eval_dft_cohort_full(kind, model, proj, dev895, device=args.device)
            print(f"  [{label}] dev895: {json.dumps(m_res['dev895'])}", flush=True)
        if hold183 and "holdout183" not in skip:
            m_res["holdout183"] = eval_dft_cohort_full(kind, model, proj, hold183, device=args.device)
            print(f"  [{label}] holdout183: {json.dumps(m_res['holdout183'])}", flush=True)
        if large36 and "large36" not in skip:
            m_res["large36"] = eval_dft_cohort_full(kind, model, proj, large36, device=args.device)
            print(f"  [{label}] large36: {json.dumps(m_res['large36'])}", flush=True)
        if args.eval_ef_drift or getattr(model, "_base_modified", False):
            if ref_base_model is None:
                _, ref_base_model, _ = load_any_orb_model("autograd", args.weights_path, device=args.device)
            ef_cohorts = {
                k: v
                for k, v in (("dev895", dev895), ("holdout183", hold183), ("large36", large36))
                if v and k not in skip
            }
            m_res["ef_metrics"] = eval_ef_drift_and_dft_forces(
                model, ref_base_model, ef_cohorts, args.dft1078_forces_npz, device=args.device
            )
            print(f"  [{label}] ef_metrics: {json.dumps(m_res['ef_metrics'])}", flush=True)
        results["models"][label] = m_res

    if args.fd_hvp_npz is not None and args.fd_hvp_npz.exists() and loaded_models:
        if ref_base_model is None:
            _, ref_base_model, _ = load_any_orb_model("autograd", args.weights_path, device=args.device)
        print("\n=== Evaluating N=154-675 Ground-Truth DFT FD-HVP Suite ===", flush=True)
        fd_summary = eval_fd_hvp_n154_675(
            loaded_models, args.fd_hvp_npz, args.fd_hvp_csv, device=args.device, ref_base_model=ref_base_model
        )
        results["fd_hvp_n154_675"] = fd_summary
        print(f"  FD-HVP summary: {json.dumps(fd_summary, indent=2)}", flush=True)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = args.output_json.with_suffix(".tmp")
    tmp_p.write_text(json.dumps(results, indent=2) + "\n")
    tmp_p.replace(args.output_json)
    print(f"\nSaved unified paper suite evaluation to {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
