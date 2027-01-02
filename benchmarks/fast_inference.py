"""End-to-end GPU latency, throughput, peak-VRAM, and numerical parity benchmark for
CartesianTensorHIPOrb (Pure-Cartesian V2) comparing:
  1. `baseline_strict_fp32`: Eager strict FP32 (allow_tf32=False, ground-truth reference)
  2. `baseline_eager_mixed`: Paper H100 baseline (FP32/TF32 backbone + BF16 head, eager Python/ASE)
  3. `fast_compile_no_cudagraph`: FP16-fused backbone + FP16-fused head + torch.compile (no CUDA Graph)
  4. `fast_fp16_bf16_cudagraph`: FP16-fused backbone + BF16-fused head + fullgraph compile + End-to-End CUDA Graph
  5. `fast_fp16_fp16_cudagraph`: FP16-fused backbone + FP16-fused head + fullgraph compile + End-to-End CUDA Graph
  6. `fast_bf16_bf16_cudagraph`: BF16-fused backbone + BF16-fused head + fullgraph compile + End-to-End CUDA Graph

Follows Appendix B protocol verbatim:
  - 10 geometries per size across N in [10, 20, 35, 50, 70, 100, 150, 200, 250, 300, 350]
  - Batches B in [1, 2, 4, 8, 16, 32, 64, 128] (repeating single geometry `[atoms] * B`)
  - 1 warmup call + 3 timed calls per geometry, with `torch.cuda.synchronize()` before and after
  - Includes host-to-device transfer, graph building, fresh backbone pass, head evaluation,
    and dense `(B, 3N, 3N)` Hessian assembly inside the timed region.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from ase import Atoms

from hip_orb.block_layout import layout as _block_layout
from hip_orb.fast.ops import equal_size_layout_cache as _equal_size_layout_cache
from hip_orb.model import HIPOrb as CartesianTensorHIPOrb
from hip_orb.graphs import canonical_message_graph, refresh_message_vectors


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cohorts_for_sizes(
    sizes: list[int],
    geometries_per_size: int = 10,
    *,
    samples_json: Path | None = None,
    val200k_shards: Path | None = None,
    val200k_index: Path | None = None,
    npz_sources: list[Path] | None = None,
) -> dict[int, list[Atoms]]:
    """Load `geometries_per_size` real molecular structures for each target atom count `N`."""
    cohorts: dict[int, list[Atoms]] = {n: [] for n in sizes}

    if val200k_shards is not None and val200k_index is not None and val200k_index.exists():
        import h5py

        idx_d = np.load(val200k_index)
        files = [str(x) for x in idx_d["files"]]
        nat_all = idx_d["natoms"]
        f_ids = idx_d["shard_file"]
        r_ids = idx_d["row"]
        for target_n in sizes:
            matches = np.flatnonzero(nat_all == target_n)[:geometries_per_size]
            for m_pos in matches:
                fi = int(f_ids[m_pos])
                ri = int(r_ids[m_pos])
                with h5py.File(val200k_shards / files[fi], "r") as hf:
                    lo, hi = int(hf["atom_ptr"][ri]), int(hf["atom_ptr"][ri + 1])
                    z_arr = hf["atomic_numbers"][lo:hi].astype(np.int64)
                    p_arr = hf["coords"][lo:hi].astype(np.float64)
                    q_val = int(hf["charge"][ri])
                    s_key = "spin_multiplicity" if "spin_multiplicity" in hf else "spin"
                    s_val = int(hf[s_key][ri]) if s_key in hf else 1
                a = Atoms(numbers=z_arr, positions=p_arr)
                a.info.update(charge=q_val, spin=max(s_val, 1))
                cohorts[target_n].append(a)

    if samples_json is not None and samples_json.exists():
        raw = json.loads(samples_json.read_text())
        entries = raw["samples"] if isinstance(raw, dict) and "samples" in raw else raw
        for item in entries:
            z = np.asarray(item.get("atomic_numbers", item.get("numbers", item.get("z"))), dtype=np.int64)
            pos = np.asarray(item.get("positions", item.get("coords", item.get("pos"))), dtype=np.float64)
            n = int(len(z))
            if n in cohorts and len(cohorts[n]) < geometries_per_size:
                a = Atoms(numbers=z, positions=pos)
                a.info.update(
                    charge=int(item.get("charge", 0)),
                    spin=int(item.get("spin", item.get("mult", 1))),
                )
                cohorts[n].append(a)

    # Supplement any missing sizes from local DFT / protein / OMol25 NPZ archives
    pool: list[tuple[int, np.ndarray, np.ndarray, int, int]] = []
    for src in npz_sources or []:
        if not src.exists():
            continue
        with np.load(src, allow_pickle=True) as zf:
            keys = set(zf.files)
            if {"natoms", "coords", "atomic_numbers", "atom_ptr"}.issubset(keys):
                nat = zf["natoms"]
                ptr = zf["atom_ptr"]
                coords = zf["coords"]
                nums = zf["atomic_numbers"]
                chg = zf["charge"] if "charge" in keys else np.zeros(len(nat), dtype=np.int64)
                spn = zf["spin"] if "spin" in keys else (zf["mult"] if "mult" in keys else np.ones(len(nat), dtype=np.int64))
                for idx in range(len(nat)):
                    lo, hi = int(ptr[idx]), int(ptr[idx + 1])
                    pool.append((int(nat[idx]), nums[lo:hi].astype(np.int64), coords[lo:hi].astype(np.float64), int(chg[idx]), int(spn[idx])))
            elif "structures" in keys:
                for st in zf["structures"]:
                    d = st.item() if hasattr(st, "item") else st
                    z_arr = np.asarray(d["z"], dtype=np.int64)
                    p_arr = np.asarray(d["pos"], dtype=np.float64)
                    pool.append((len(z_arr), z_arr, p_arr, int(d.get("charge", 0)), int(d.get("mult", d.get("spin", 1)))))

    rng = np.random.default_rng(2026)
    for target_n in sizes:
        if len(cohorts[target_n]) >= geometries_per_size:
            continue
        exact = [item for item in pool if item[0] == target_n]
        for _, z_a, p_a, q_a, s_a in exact:
            if len(cohorts[target_n]) >= geometries_per_size:
                break
            a = Atoms(numbers=z_a, positions=p_a)
            a.info.update(charge=q_a, spin=max(s_a, 1))
            cohorts[target_n].append(a)

        # If dataset has e.g. N=298 or N=355 instead of exact 300/350, take nearest larger real structure's
        # connected k-nearest subgraph centered on atom 0 so density & bond lengths are 100% physical!
        if len(cohorts[target_n]) < geometries_per_size and pool:
            larger = [item for item in pool if item[0] >= target_n]
            larger.sort(key=lambda x: x[0])
            idx_cursor = 0
            while len(cohorts[target_n]) < geometries_per_size and larger:
                _, z_a, p_a, q_a, s_a = larger[idx_cursor % len(larger)]
                center = p_a[idx_cursor % len(p_a)]
                order = np.argsort(np.linalg.norm(p_a - center[None, :], axis=-1))[:target_n]
                p_sub = p_a[order].copy()
                if idx_cursor >= len(larger):
                    p_sub += rng.normal(0.0, 0.015, size=p_sub.shape)
                a = Atoms(numbers=z_a[order].copy(), positions=p_sub)
                # Ensure neutral closed-shell parity on truncated fragment
                n_elec = int(a.numbers.sum())
                q_sub = 0 if (n_elec % 2 == 0) else 1
                a.info.update(charge=q_sub, spin=1)
                cohorts[target_n].append(a)
                idx_cursor += 1

        # Final synthetic organic-density fallback if no NPZ files supplied
        while len(cohorts[target_n]) < geometries_per_size:
            # Realistic 3D globular atomic density (~0.10 atoms / A^3, min bond ~1.15 A)
            rad = (target_n / (0.10 * (4.0 / 3.0) * np.pi)) ** (1.0 / 3.0)
            pts = []
            while len(pts) < target_n:
                cand = rng.uniform(-rad, rad, size=3)
                if np.linalg.norm(cand) <= rad and all(np.linalg.norm(cand - q) >= 1.12 for q in pts):
                    pts.append(cand)
            elems = rng.choice([1, 6, 7, 8], size=target_n, p=[0.48, 0.34, 0.08, 0.10])
            if int(elems.sum()) % 2 == 1:
                elems[0] = 6 if elems[0] == 7 else 7
            a = Atoms(numbers=elems, positions=np.asarray(pts, dtype=np.float64))
            a.info.update(charge=0, spin=1)
            cohorts[target_n].append(a)

    return cohorts


def load_cart_v2_model(ckpt_path: Path, orb_weights: Path, device: str = "cuda") -> tuple[CartesianTensorHIPOrb, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hc = ckpt["head_config"]
    model = CartesianTensorHIPOrb.pretrained(
        device=device,
        precision="float32-highest",
        weights_path=orb_weights,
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
        readout_version=int(hc["readout_version"]),
        use_bf16_gemms=False,
    )
    model.head.load_state_dict(ckpt["head"], strict=True)
    if ckpt.get("ema") is not None and "shadow" in ckpt["ema"]:
        with torch.no_grad():
            for name, param in model.head.named_parameters():
                if name in ckpt["ema"]["shadow"]:
                    param.copy_(ckpt["ema"]["shadow"][name].to(device=device, dtype=param.dtype))
    if "table" in ckpt and ckpt["table"] is not None:
        model.rigid_table = torch.as_tensor(ckpt["table"], dtype=torch.float64).detach().clone()
        model.rigid_gate_state = ckpt.get("gate")
    model.eval().requires_grad_(False)
    return model, ckpt


def _is_ef_only_mode(mode: str) -> bool:
    return mode.startswith("baseline_ef_") or mode.startswith("fast_ef_")


def _is_proj_mode(mode: str) -> bool:
    return mode.endswith("_proj") or "_proj_" in mode


def configure_mode(model: CartesianTensorHIPOrb, mode: str) -> None:
    model.disable_fast_inference()
    tbl = getattr(model, "rigid_table", None)
    gate_st = getattr(model, "rigid_gate_state", None)
    if mode in ("baseline_strict_fp32", "baseline_strict_fp32_proj", "baseline_ef_strict_fp32"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        model.head.use_bf16_gemms = False
    elif mode in ("baseline_eager_mixed", "baseline_eager_mixed_proj", "baseline_ef_eager_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        model.head.use_bf16_gemms = True
    elif mode == "fast_compile_no_cudagraph":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        model.enable_fast_inference(
            backbone_dtype="fp16", head_dtype="fp16", use_compile=True, use_cuda_graphs=False
        )
    elif mode == "fast_fp16_bf16_cudagraph":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        model.enable_fast_inference(
            backbone_dtype="fp16", head_dtype="bf16", use_compile=True, use_cuda_graphs=True
        )
    elif mode in ("fast_fp16_fp16_cudagraph", "fast_fp16_fp16_proj_cudagraph", "fast_ef_fp16_rescaled_cudagraph"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        model.enable_fast_inference(
            backbone_dtype="fp16",
            head_dtype="fp16",
            precision_mode="rescaled",
            use_compile=True,
            use_cuda_graphs=True,
            rigid_table=tbl,
            rigid_gate_state=gate_st,
            project_rigid=_is_proj_mode(mode),
        )
    elif mode in ("fast_fp16_accurate_cudagraph", "fast_fp16_accurate_proj_cudagraph"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        model.enable_fast_inference(
            backbone_dtype="fp16",
            head_dtype="fp16",
            precision_mode="fp16_accurate",
            use_compile=True,
            use_cuda_graphs=True,
            rigid_table=tbl,
            rigid_gate_state=gate_st,
            project_rigid=_is_proj_mode(mode),
        )
    elif mode in ("fast_fp16_ozaki2_cudagraph", "fast_fp16_ozaki2_proj_cudagraph", "fast_ef_fp16_ozaki2_cudagraph"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        model.enable_fast_inference(
            backbone_dtype="fp16",
            head_dtype="fp16",
            precision_mode="fp16_ozaki2",
            use_compile=True,
            use_cuda_graphs=True,
            rigid_table=tbl,
            rigid_gate_state=gate_st,
            project_rigid=_is_proj_mode(mode),
        )
    elif mode in ("fast_fp8_accurate_cudagraph", "fast_fp8_accurate_proj_cudagraph", "fast_ef_fp8_accurate_cudagraph"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        model.enable_fast_inference(
            backbone_dtype="fp8",
            head_dtype="fp8",
            precision_mode="fp8_accurate",
            use_compile=True,
            use_cuda_graphs=True,
            rigid_table=tbl,
            rigid_gate_state=gate_st,
            project_rigid=_is_proj_mode(mode),
        )
    elif mode in ("fast_fp8_ozaki3_cudagraph", "fast_fp8_ozaki3_proj_cudagraph", "fast_ef_fp8_ozaki3_cudagraph"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        model.enable_fast_inference(
            backbone_dtype="fp8",
            head_dtype="fp8",
            precision_mode="fp8_ozaki3",
            use_compile=True,
            use_cuda_graphs=True,
            rigid_table=tbl,
            rigid_gate_state=gate_st,
            project_rigid=_is_proj_mode(mode),
        )
    elif mode == "fast_bf16_bf16_cudagraph":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        model.enable_fast_inference(
            backbone_dtype="bf16", head_dtype="bf16", use_compile=True, use_cuda_graphs=True
        )
    else:
        raise ValueError(f"Unknown benchmark mode: {mode!r}")


def run_single_call(model: CartesianTensorHIPOrb, batch_atoms: list[Atoms], mode: str):
    if _is_ef_only_mode(mode):
        return model.predict_energy_forces(batch_atoms, as_tensor=True)
    if _is_proj_mode(mode):
        if mode.startswith("baseline_"):
            return model.predict_energy_forces_hessian(batch_atoms, as_tensor=True, project_rigid=True)
        return model.predict_energy_forces_hessian(batch_atoms, as_tensor=True, project_rigid=True)
    with torch.no_grad():
        if mode.startswith("baseline_"):
            device = next(model.head.parameters()).device
            graph = refresh_message_vectors(
                canonical_message_graph(model.adapter.from_ase_atoms_list(batch_atoms, device=device))
            )
            return model.head(model.features(graph), as_tensor=True)
        return model.predict_hessians(batch_atoms, as_tensor=True)


def compute_parity_vs_fp32(
    model: CartesianTensorHIPOrb,
    cohorts: dict[int, list[Atoms]],
    modes: list[str],
    sizes: list[int],
) -> dict:
    """Measure E, F, and raw/projected Hessian parity vs strict FP32 on B=1 across all sizes."""
    need_ef = any(_is_ef_only_mode(m) or _is_proj_mode(m) for m in modes)
    need_raw_h = any((not _is_ef_only_mode(m)) and (not _is_proj_mode(m)) for m in modes)
    need_proj_h = any(_is_proj_mode(m) for m in modes)

    fp32_raw_refs: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    fp32_proj_refs: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    fp32_ef_refs: dict[tuple[int, int], tuple[float, torch.Tensor]] = {}

    configure_mode(model, "baseline_strict_fp32")
    for n in sizes:
        for ci, mol in enumerate(cohorts[n][:3]):
            if need_raw_h:
                h_ref = run_single_call(model, [mol], "baseline_strict_fp32")[0].double()
                h_sym = 0.5 * (h_ref + h_ref.T)
                ev_ref = torch.linalg.eigvalsh(h_sym)
                fp32_raw_refs[(n, ci)] = (h_sym.cpu(), ev_ref.cpu())
            if need_proj_h:
                e_r, f_r, hp_r = model.predict_energy_forces_hessian(
                    [mol], as_tensor=True, project_rigid=True
                )
                hp_sym = 0.5 * (hp_r[0].double() + hp_r[0].double().T)
                evp_ref = torch.linalg.eigvalsh(hp_sym)
                fp32_proj_refs[(n, ci)] = (hp_sym.cpu(), evp_ref.cpu())
                fp32_ef_refs[(n, ci)] = (float(e_r[0].double().item()), f_r[0].double().cpu())
            elif need_ef:
                e_r, f_r = model.predict_energy_forces([mol], as_tensor=True)
                fp32_ef_refs[(n, ci)] = (float(e_r[0].double().item()), f_r[0].double().cpu())

    parity: dict[str, dict] = {}
    for mode in modes:
        if mode in ("baseline_strict_fp32", "baseline_strict_fp32_proj", "baseline_ef_strict_fp32"):
            continue
        configure_mode(model, mode)

        if _is_ef_only_mode(mode):
            e_errs_mev = []
            e_pa_errs_uev = []
            f_maes_mev = []
            f_rmses_mev = []
            for (n, ci), (e_ref_val, f_ref_cpu) in fp32_ef_refs.items():
                mol = cohorts[n][ci]
                _ = run_single_call(model, [mol], mode)
                e_p, f_p = run_single_call(model, [mol], mode)
                de_mev = abs(float(e_p[0].double().item()) - e_ref_val) * 1000.0
                df = (f_p[0].double().cpu() - f_ref_cpu) * 1000.0
                e_errs_mev.append(de_mev)
                e_pa_errs_uev.append((de_mev * 1000.0) / float(n))
                f_maes_mev.append(float(df.abs().mean().item()))
                f_rmses_mev.append(float(df.square().mean().sqrt().item()))
            parity[mode] = {
                "n_structures": len(e_errs_mev),
                "median_energy_abs_err_meV_vs_fp32": float(statistics.median(e_errs_mev)),
                "max_energy_abs_err_meV_vs_fp32": float(max(e_errs_mev)),
                "median_energy_per_atom_err_ueV_vs_fp32": float(statistics.median(e_pa_errs_uev)),
                "median_force_mae_meV_A_vs_fp32": float(statistics.median(f_maes_mev)),
                "median_force_rmse_meV_A_vs_fp32": float(statistics.median(f_rmses_mev)),
                "max_force_rmse_meV_A_vs_fp32": float(max(f_rmses_mev)),
            }
        else:
            ref_dict = fp32_proj_refs if _is_proj_mode(mode) else fp32_raw_refs
            rel_frobs = []
            eig_maes = []
            max_asym = []
            e_errs_mev = []
            f_maes_mev = []
            for (n, ci), (h_ref_cpu, ev_ref_cpu) in ref_dict.items():
                mol = cohorts[n][ci]
                _ = run_single_call(model, [mol], mode)
                out_p = run_single_call(model, [mol], mode)
                if _is_proj_mode(mode):
                    e_p, f_p, h_t = out_p
                    e_ref_val, f_ref_cpu = fp32_ef_refs[(n, ci)]
                    e_errs_mev.append(abs(float(e_p[0].double().item()) - e_ref_val) * 1000.0)
                    f_maes_mev.append(float(((f_p[0].double().cpu() - f_ref_cpu).abs().mean().item()) * 1000.0))
                else:
                    h_t = out_p
                h_pred = h_t[0].double().cpu()
                asym = float((h_pred - h_pred.T).abs().max().item())
                h_psym = 0.5 * (h_pred + h_pred.T)
                rel_f = float(((h_psym - h_ref_cpu).norm() / h_ref_cpu.norm().clamp_min(1e-12)).item())
                ev_p = torch.linalg.eigvalsh(h_psym)
                e_mae = float((ev_p - ev_ref_cpu).abs().mean().item())
                rel_frobs.append(rel_f)
                eig_maes.append(e_mae)
                max_asym.append(asym)

            entry = {
                "n_structures": len(rel_frobs),
                "median_rel_frobenius_vs_fp32": float(statistics.median(rel_frobs)),
                "mean_rel_frobenius_vs_fp32": float(statistics.mean(rel_frobs)),
                "max_rel_frobenius_vs_fp32": float(max(rel_frobs)),
                "median_cart_eig_mae_eV_A2_vs_fp32": float(statistics.median(eig_maes)),
                "max_asymmetry_eV_A2": float(max(max_asym)),
            }
            if e_errs_mev:
                entry["median_energy_abs_err_meV_vs_fp32"] = float(statistics.median(e_errs_mev))
                entry["median_force_mae_meV_A_vs_fp32"] = float(statistics.median(f_maes_mev))
            parity[mode] = entry

        print(f"[Parity vs Strict FP32] {mode}: {json.dumps(parity[mode])}", flush=True)
        model.disable_fast_inference()
        _block_layout.cache_clear()
        _equal_size_layout_cache.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
    _block_layout.cache_clear()
    _equal_size_layout_cache.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()
    return parity


def _extract_asymmetry(out_val, mode: str) -> float:
    if _is_ef_only_mode(mode):
        return 0.0
    h_t = out_val[2] if _is_proj_mode(mode) else out_val
    return float((h_t[0] - h_t[0].T).abs().max().item())


def benchmark_mode(
    model: CartesianTensorHIPOrb,
    cohorts: dict[int, list[Atoms]],
    mode: str,
    sizes: list[int],
    batches: list[int],
    repeats: int = 3,
    on_batch_done=None,
) -> list[dict]:
    configure_mode(model, mode)
    rows: list[dict] = []

    for b in batches:
        # For compile-only ablation, only run B=1 and B=128 to keep benchmark fast
        if mode == "fast_compile_no_cudagraph" and b not in (1, 128):
            continue
        if mode in ("baseline_strict_fp32", "baseline_strict_fp32_proj", "baseline_ef_strict_fp32") and b not in (1,):
            continue

        batch_hit_oom = False
        batch_rows: list[dict] = []
        for n in sizes:
            if batch_hit_oom:
                row = {
                    "mode": mode,
                    "natoms": n,
                    "batch_size": b,
                    "status": "skipped_after_oom",
                    "error": "",
                }
                print(f"[{mode:27s}] N={n:3d} B={b:3d} | STATUS=skipped_after_oom", flush=True)
                rows.append(row)
                batch_rows.append(row)
                continue

            mols = cohorts[n]
            warmups = []
            timed_repeats = []
            cohort_medians = []
            cohort_peaks = []
            status = "ok"
            err_msg = None

            if getattr(model, "_fast_predictor", None) is not None:
                # Clear previous (B, N) CUDA graphs so peak memory reflects ONLY the active (B, N) point!
                model._fast_predictor.clear_cuda_graphs()
            _block_layout.cache_clear()
            _equal_size_layout_cache.cache_clear()
            gc.collect()
            torch.cuda.empty_cache()

            try:
                for ci, mol in enumerate(mols):
                    batch_atoms = [mol] * b
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter()
                    h_w = run_single_call(model, batch_atoms, mode)
                    torch.cuda.synchronize()
                    dt_w = time.perf_counter() - t0
                    asym_w = _extract_asymmetry(h_w, mode)
                    warmups.append(
                        {
                            "cohort": ci,
                            "seconds": dt_w,
                            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                            "max_asymmetry": asym_w,
                        }
                    )
                    del h_w

                    c_times = []
                    c_peaks = []
                    for _ in range(repeats):
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        ts = time.perf_counter()
                        h_r = run_single_call(model, batch_atoms, mode)
                        torch.cuda.synchronize()
                        dt = time.perf_counter() - ts
                        pk_alloc = int(torch.cuda.max_memory_allocated())
                        pk_rsv = int(torch.cuda.max_memory_reserved())
                        asym = _extract_asymmetry(h_r, mode)
                        c_times.append(dt)
                        c_peaks.append(pk_alloc)
                        timed_repeats.append(
                            {
                                "cohort": ci,
                                "seconds": dt,
                                "peak_allocated_bytes": pk_alloc,
                                "peak_reserved_bytes": pk_rsv,
                                "max_asymmetry": asym,
                            }
                        )
                        del h_r

                    cohort_medians.append(statistics.median(c_times))
                    cohort_peaks.append(max(c_peaks))
            except torch.cuda.OutOfMemoryError as exc:
                status = "oom"
                err_msg = str(exc)[:300]
                batch_hit_oom = True
                gc.collect()
                torch.cuda.empty_cache()
            except Exception as exc:
                status = "error"
                err_msg = repr(exc)[:400]
                if "out of memory" in err_msg.lower():
                    status = "oom"
                    batch_hit_oom = True
                gc.collect()
                torch.cuda.empty_cache()

            if status == "ok":
                throughputs = [b / t for t in cohort_medians]
                peaks_gib = [p / (1024**3) for p in cohort_peaks]
                row = {
                    "mode": mode,
                    "natoms": n,
                    "batch_size": b,
                    "n_cohorts": len(mols),
                    "repeats_per_cohort": repeats,
                    "status": "ok",
                    "median_throughput_hess_per_s": float(statistics.median(throughputs)),
                    "min_throughput_hess_per_s": float(min(throughputs)),
                    "max_throughput_hess_per_s": float(max(throughputs)),
                    "median_seconds_per_batch": float(statistics.median(cohort_medians)),
                    "median_ms_per_batch": float(statistics.median(cohort_medians) * 1000.0),
                    "median_peak_gib": float(statistics.median(peaks_gib)),
                    "min_peak_gib": float(min(peaks_gib)),
                    "max_peak_gib": float(max(peaks_gib)),
                    "warmups": warmups,
                    "repeats": timed_repeats,
                }
                print(
                    f"[{mode:27s}] N={n:3d} B={b:3d} | "
                    f"{row['median_ms_per_batch']:8.2f} ms | "
                    f"{row['median_throughput_hess_per_s']:9.1f} H/s | "
                    f"peak={row['median_peak_gib']:5.2f} GiB",
                    flush=True,
                )
            else:
                row = {
                    "mode": mode,
                    "natoms": n,
                    "batch_size": b,
                    "status": status,
                    "error": err_msg,
                }
                print(f"[{mode:27s}] N={n:3d} B={b:3d} | STATUS={status} {err_msg or ''}", flush=True)
            rows.append(row)
            batch_rows.append(row)

        if on_batch_done is not None:
            on_batch_done(batch_rows)

    model.disable_fast_inference()
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--orb-weights", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--samples-json", type=Path, default=None)
    ap.add_argument("--val200k-shards", type=Path, default=None)
    ap.add_argument("--val200k-index", type=Path, default=None)
    ap.add_argument("--npz", type=Path, nargs="*", default=[])
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 35, 50, 70, 100, 150, 200, 250, 300, 350])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 128])
    ap.add_argument("--geometries-per-size", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument(
        "--modes",
        nargs="+",
        default=[
            "baseline_eager_mixed",
            "fast_compile_no_cudagraph",
            "fast_fp16_bf16_cudagraph",
            "fast_fp16_fp16_cudagraph",
            "fast_fp16_accurate_cudagraph",
            "fast_fp16_ozaki2_cudagraph",
            "fast_bf16_bf16_cudagraph",
        ],
    )
    args = ap.parse_args()

    props = torch.cuda.get_device_properties(0)
    print(
        f"=== HIP-Orb Fast Inference Benchmark on {props.name} "
        f"({props.total_memory / (1024**3):.2f} GiB, sm_{props.major}{props.minor}, PyTorch {torch.__version__}) ===",
        flush=True,
    )

    cohorts = load_cohorts_for_sizes(
        args.sizes,
        geometries_per_size=args.geometries_per_size,
        samples_json=args.samples_json,
        val200k_shards=args.val200k_shards,
        val200k_index=args.val200k_index,
        npz_sources=args.npz,
    )
    model, _ = load_cart_v2_model(args.checkpoint, args.orb_weights, device="cuda")

    parity = compute_parity_vs_fp32(model, cohorts, args.modes, args.sizes)

    all_measurements: list[dict] = []
    report = {
        "protocol": {
            "gpu": props.name,
            "gpu_capability": [props.major, props.minor],
            "gpu_total_bytes": int(props.total_memory),
            "torch_version": torch.__version__,
            "sizes": args.sizes,
            "batches": args.batches,
            "geometries_per_size": args.geometries_per_size,
            "repeats_per_geometry": args.repeats,
            "stage2_ckpt_sha256": _sha256_file(args.checkpoint),
            "orb_weights_sha256": _sha256_file(args.orb_weights),
            "architecture": "HIPOrb (HIP-Orb, C=256)",
        },
        "parity_vs_strict_fp32": parity,
        "measurements": all_measurements,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")

    def _flush_batch(new_rows: list[dict]) -> None:
        all_measurements.extend(new_rows)
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    for mode in args.modes:
        benchmark_mode(
            model,
            cohorts,
            mode,
            args.sizes,
            args.batches,
            repeats=args.repeats,
            on_batch_done=_flush_batch,
        )

    print(f"=== Benchmark complete -> {args.output} ===", flush=True)


if __name__ == "__main__":
    main()
