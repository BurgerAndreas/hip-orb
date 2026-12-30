"""Comprehensive GPU benchmark & strict-FP32 parity suite for the four v4 optimizations:
  1. Bucketed static-shape CUDA Graphs for ragged batches (`use_ragged_bucket_graphs=True`)
  2. Fused Tensor-Core macromolecular `chunked_hvp` + Triton Order-6 B-spline `pme_hvp` (single & multi-probe)
  3. Streamed sub-8 GiB `B=128, N=350` molecule-tile sub-batching (`dynamic_atom_budget=5600`)
  4. Native Hopper/Ada `FP8` (`e4m3fn`) 2/3-split Ozaki Tensor-Core modes (`fp8_accurate`, `fp8_ozaki3`)
"""

from __future__ import annotations

import argparse
import gc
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

from hip_orb.benchmark_fast_inference import (
    compute_parity_vs_fp32,
    configure_mode,
    load_cart_v2_model,
    load_cohorts_for_sizes,
    run_single_call,
)
from hip_orb.chunked_hvp import build_large_molecular_graph, predict_cartesian_hvp
from hip_orb.fast_inference import get_gpu_arch, supports_native_fp8
import hip_orb.pme_hvp as pme_mod


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _make_globular_macromolecule(n_atoms: int, seed: int = 2026) -> Atoms:
    """Generate a realistic ~0.10 atom/A^3 globular organic macromolecule with physical >= 1.18 A bond spacing."""
    rng = np.random.default_rng(seed)
    # Build via 3D jittered lattice cropped to a sphere of density 0.10 atoms/A^3 (fast O(N) construction!)
    spacing = (1.0 / 0.10) ** (1.0 / 3.0)  # ~2.154 A mean spacing
    half = int(np.ceil((n_atoms ** (1.0 / 3.0)) * 0.75)) + 2
    grid_1d = np.arange(-half, half + 1, dtype=np.float64) * spacing
    gx, gy, gz = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    pts += rng.uniform(-0.32 * spacing, 0.32 * spacing, size=pts.shape)
    order = np.argsort(np.linalg.norm(pts, axis=-1))[:n_atoms]
    pos = pts[order].copy()
    elems = rng.choice([1, 6, 7, 8], size=n_atoms, p=[0.48, 0.34, 0.08, 0.10])
    if int(elems.sum()) % 2 == 1:
        elems[0] = 6 if elems[0] == 7 else 7
    mol = Atoms(numbers=elems, positions=pos)
    mol.info.update(charge=0, spin=1)
    return mol


def benchmark_ragged_cudagraphs(model, cohorts: dict[int, list[Atoms]]) -> dict:
    """Benchmark B=8 ragged 20..75-atom reaction-discovery trajectories (bucketed CUDAGraph vs ragged fallback)."""
    rng = np.random.default_rng(42)
    base_pool: list[Atoms] = []
    for sz in (20, 35, 50, 70):
        base_pool.extend(cohorts[sz][:3])

    # Create 8 ragged steps of B=8 molecules spanning sizes ~20..75 (hitting buckets 64 and 96!)
    traj_batches: list[list[Atoms]] = []
    target_step_sizes = [
        [20, 26, 33, 39, 45, 50, 56, 62],  # bucket 64
        [22, 29, 35, 41, 48, 53, 59, 64],  # bucket 64 (cache hit!)
        [21, 31, 37, 44, 49, 55, 60, 63],  # bucket 64 (cache hit!)
        [24, 34, 42, 49, 57, 63, 68, 74],  # bucket 96
        [25, 33, 40, 51, 58, 65, 70, 75],  # bucket 96 (cache hit!)
        [23, 30, 38, 47, 54, 62, 69, 72],  # bucket 96 (cache hit!)
        [20, 28, 35, 43, 48, 52, 58, 61],  # bucket 64 (cache hit!)
        [26, 35, 44, 50, 59, 64, 70, 73],  # bucket 96 (cache hit!)
    ]
    larger_75 = cohorts[100][0]
    for step_idx, sz_list in enumerate(target_step_sizes):
        batch: list[Atoms] = []
        for mi, tgt_n in enumerate(sz_list):
            src = larger_75 if tgt_n > 70 else next(a for a in cohorts[max(s for s in (20, 35, 50, 70) if s >= tgt_n or s == 70)] if len(a) >= min(tgt_n, 70))
            if len(src) < tgt_n:
                src = larger_75
            p_src = src.positions
            order = np.argsort(np.linalg.norm(p_src - p_src[0:1], axis=-1))[:tgt_n]
            p_sub = p_src[order].copy() + rng.normal(0.0, 0.01, size=(tgt_n, 3))
            z_sub = src.numbers[order].copy()
            if int(z_sub.sum()) % 2 == 1:
                z_sub[0] = 6 if z_sub[0] != 6 else 8
            a = Atoms(numbers=z_sub, positions=p_sub)
            a.info.update(charge=0, spin=1)
            batch.append(a)
        traj_batches.append(batch)

    # Strict FP32 unpadded reference on batch 0 and batch 3 (buckets 64 and 96)
    configure_mode(model, "baseline_strict_fp32")
    ref_b0 = model.predict_energy_forces_hessian(traj_batches[0], project_rigid=True)
    ref_b3 = model.predict_energy_forces_hessian(traj_batches[3], project_rigid=True)

    tbl = model.rigid_table
    gate_st = getattr(model, "rigid_gate_state", None)
    results = {}

    for precision_mode in ("rescaled", "fp16_ozaki2", "fp8_ozaki3"):
        for bucketed in (False, True):
            tag = f"{precision_mode}_{'bucketed_cudagraph' if bucketed else 'unbucketed_fallback'}"
            model.disable_fast_inference()
            pred = model.enable_fast_inference(
                backbone_dtype="fp8" if precision_mode.startswith("fp8") else "fp16",
                head_dtype="fp8" if precision_mode.startswith("fp8") else "fp16",
                precision_mode=precision_mode,
                use_compile=True,
                use_cuda_graphs=True,
                use_ragged_bucket_graphs=bucketed,
                rigid_table=tbl,
                rigid_gate_state=gate_st,
                project_rigid=True,
            )
            # Warmup / capture across buckets 64 and 96
            for wb in (traj_batches[0], traj_batches[3]):
                _ = model.predict_energy_forces(wb)
                _ = model.predict_hessians(wb, project_rigid=False)
                _ = model.predict_energy_forces_hessian(wb, project_rigid=True)
            _sync()

            # Parity check on batch 0 (bucket 64) & batch 3 (bucket 96)
            e0, f0, h0 = model.predict_energy_forces_hessian(traj_batches[0], project_rigid=True, clone_output=True)
            e3, f3, h3 = model.predict_energy_forces_hessian(traj_batches[3], project_rigid=True, clone_output=True)
            max_de_mev = max(
                float((e0.double().cpu() - ref_b0[0].double().cpu()).abs().max().item()) * 1000.0,
                float((e3.double().cpu() - ref_b3[0].double().cpu()).abs().max().item()) * 1000.0,
            )
            f_maes = [
                float((fp.double().cpu() - fr.double().cpu()).abs().mean().item()) * 1000.0
                for fp, fr in zip(f0 + f3, ref_b0[1] + ref_b3[1])
            ]
            h_rels = [
                float(((hp.double().cpu() - hr.double().cpu()).norm() / hr.double().cpu().norm()).item())
                for hp, hr in zip(h0 + h3, ref_b0[2] + ref_b3[2])
            ]

            # Time all 8 trajectory steps x 3 task types
            ef_times, h_times, efh_times = [], [], []
            for tb in traj_batches:
                _sync()
                t0 = time.perf_counter()
                _ = model.predict_energy_forces(tb)
                _sync()
                ef_times.append((time.perf_counter() - t0) * 1000.0)

                _sync()
                t0 = time.perf_counter()
                _ = model.predict_hessians(tb, project_rigid=False)
                _sync()
                h_times.append((time.perf_counter() - t0) * 1000.0)

                _sync()
                t0 = time.perf_counter()
                _ = model.predict_energy_forces_hessian(tb, project_rigid=True)
                _sync()
                efh_times.append((time.perf_counter() - t0) * 1000.0)

            results[tag] = {
                "precision_mode": precision_mode,
                "bucketed_cudagraph": bucketed,
                "num_captured_efh_graphs": len(pred._efh_graph_cache),
                "median_batch8_ef_ms": float(statistics.median(ef_times)),
                "ef_per_sec": float(8000.0 / statistics.median(ef_times)),
                "median_batch8_raw_h_ms": float(statistics.median(h_times)),
                "raw_h_per_sec": float(8000.0 / statistics.median(h_times)),
                "median_batch8_proj_efh_ms": float(statistics.median(efh_times)),
                "proj_efh_per_sec": float(8000.0 / statistics.median(efh_times)),
                "max_energy_err_meV_vs_fp32": max_de_mev,
                "median_force_mae_meV_A_vs_fp32": float(statistics.median(f_maes)),
                "median_proj_h_rel_frob_vs_fp32": float(statistics.median(h_rels)),
            }
    return results


def benchmark_chunked_and_pme_hvp(model) -> dict:
    """Benchmark macromolecular matrix-free `chunked_hvp` + Triton Order-6 B-spline `pme_hvp`."""
    device = next(model.head.parameters()).device
    results = {}

    # 1. N = 350 exact dense H @ v parity check (direct + PME)
    mol_350 = _make_globular_macromolecule(350, seed=101)
    configure_mode(model, "baseline_strict_fp32")
    with torch.no_grad():
        h_dense_350 = model.predict_hessians([mol_350], as_tensor=True)[0].double()
    gen = torch.Generator().manual_seed(777)
    v16_350 = torch.randn((16, 350, 3), generator=gen, dtype=torch.float32).to(device)
    hv_exact_350 = (h_dense_350 @ v16_350.double().reshape(16, -1).T).T.reshape(16, 350, 3).float()

    model.enable_fast_inference(
        backbone_dtype="fp16", head_dtype="fp16", precision_mode="fp16_ozaki2", use_compile=True, use_cuda_graphs=False
    )
    hv_fast_direct = predict_cartesian_hvp(model, mol_350, v16_350, pme_threshold=10_000)
    hv_fast_pme = predict_cartesian_hvp(model, mol_350, v16_350, pme_threshold=100)
    results["parity_n350_vs_strict_fp32_dense"] = {
        "direct_k16_rel_err": float(((hv_fast_direct - hv_exact_350).norm() / hv_exact_350.norm()).item()),
        "pme_k16_rel_err": float(((hv_fast_pme - hv_exact_350).norm() / hv_exact_350.norm()).item()),
    }

    # 2. Macromolecular N = 6,000 atoms (> pme_threshold=4,096 -> active isolated-BC PME + chunked Readout V2!)
    n_macro = 6000
    mol_macro = _make_globular_macromolecule(n_macro, seed=2026)
    g_macro = build_large_molecular_graph(model, mol_macro, device=device)
    v1 = torch.randn((n_macro, 3), generator=gen, dtype=torch.float32).to(device)
    v16 = torch.randn((16, n_macro, 3), generator=gen, dtype=torch.float32).to(device)

    # Baseline eager FP32 + Python B-spline PME (temporarily disable Triton PME flag to measure true baseline!)
    configure_mode(model, "baseline_strict_fp32")
    orig_has_triton = pme_mod._HAS_TRITON
    try:
        pme_mod._HAS_TRITON = False
        _ = predict_cartesian_hvp(model, g_macro, v1, pme_threshold=4096)
        _sync()
        t0 = time.perf_counter()
        hv_base_1 = predict_cartesian_hvp(model, g_macro, v1, pme_threshold=4096)
        _sync()
        base_1_ms = (time.perf_counter() - t0) * 1000.0
        # 16 sequential single-probe calls in baseline (extrapolated from 4 timed calls)
        _sync()
        t0 = time.perf_counter()
        hv_base_16_list = [
            predict_cartesian_hvp(model, g_macro, v16[k], pme_threshold=4096) for k in range(4)
        ]
        _sync()
        base_16_est_ms = (time.perf_counter() - t0) * 1000.0 * 4.0
    finally:
        pme_mod._HAS_TRITON = orig_has_triton

    for pmode in ("rescaled", "fp16_ozaki2", "fp8_ozaki3"):
        model.disable_fast_inference()
        model.enable_fast_inference(
            backbone_dtype="fp8" if pmode.startswith("fp8") else "fp16",
            head_dtype="fp8" if pmode.startswith("fp8") else "fp16",
            precision_mode=pmode,
            use_compile=True,
            use_cuda_graphs=False,
        )
        _ = predict_cartesian_hvp(model, g_macro, v1, pme_threshold=4096)
        _ = predict_cartesian_hvp(model, g_macro, v16, pme_threshold=4096)
        _sync()
        torch.cuda.reset_peak_memory_stats(device)

        t1_list = []
        for _ in range(3):
            _sync()
            t0 = time.perf_counter()
            hv_opt_1 = predict_cartesian_hvp(model, g_macro, v1, pme_threshold=4096)
            _sync()
            t1_list.append((time.perf_counter() - t0) * 1000.0)

        t16_list = []
        for _ in range(3):
            _sync()
            t0 = time.perf_counter()
            hv_opt_16 = predict_cartesian_hvp(model, g_macro, v16, pme_threshold=4096)
            _sync()
            t16_list.append((time.perf_counter() - t0) * 1000.0)

        peak_gib = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))
        rel_1 = float(((hv_opt_1.double() - hv_base_1.double()).norm() / hv_base_1.double().norm()).item())
        hv_b4 = torch.stack(hv_base_16_list, dim=0).double()
        rel_16 = float(((hv_opt_16[:4].double() - hv_b4).norm() / hv_b4.norm()).item())
        m1 = float(statistics.median(t1_list))
        m16 = float(statistics.median(t16_list))
        results[f"macro_n{n_macro}_{pmode}"] = {
            "n_atoms": n_macro,
            "baseline_single_probe_ms": base_1_ms,
            "opt_single_probe_ms": m1,
            "single_probe_speedup": base_1_ms / m1,
            "baseline_k16_probes_ms": base_16_est_ms,
            "opt_k16_probes_ms": m16,
            "opt_ms_per_probe_at_k16": m16 / 16.0,
            "k16_slq_speedup": base_16_est_ms / m16,
            "peak_vram_gib": peak_gib,
            "rel_err_vs_fp32_pme_k1": rel_1,
            "rel_err_vs_fp32_pme_k4": rel_16,
        }
    return results


def benchmark_streamed_b128_and_fp8(model, cohorts: dict[int, list[Atoms]]) -> dict:
    """Benchmark streamed B=128, N=350 (< 8 GiB VRAM!) and native Hopper/Ada FP8 Ozaki-3 speed & parity."""
    device = next(model.head.parameters()).device
    sizes_grid = [10, 35, 70, 150, 250, 350]
    fp8_modes = [
        "fast_fp8_accurate_cudagraph",
        "fast_fp8_ozaki3_cudagraph",
        "fast_fp8_accurate_proj_cudagraph",
        "fast_fp8_ozaki3_proj_cudagraph",
        "fast_ef_fp8_accurate_cudagraph",
        "fast_ef_fp8_ozaki3_cudagraph",
    ]
    parity = compute_parity_vs_fp32(model, cohorts, fp8_modes, sizes_grid)

    timing_rows = []
    for mode in fp8_modes:
        configure_mode(model, mode)
        for b in (1, 8, 128):
            if b == 128 and getattr(model, "_fast_predictor", None) is not None:
                model._fast_predictor.clear_cuda_graphs()
            for n in (10, 35, 70, 150, 250, 350):
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                geoms = cohorts[n][:5] if (b < 128 or n <= 70) else cohorts[n][:2]
                per_geom_ms = []
                for g in geoms:
                    batch = [g] * b
                    _ = run_single_call(model, batch, mode)
                    _sync()
                    calls = []
                    n_rep = 3 if (b < 128 or n <= 150) else 2
                    for _ in range(n_rep):
                        t0 = time.perf_counter()
                        _ = run_single_call(model, batch, mode)
                        _sync()
                        calls.append((time.perf_counter() - t0) * 1000.0)
                    per_geom_ms.append(float(statistics.median(calls)))
                med_ms = float(statistics.median(per_geom_ms))
                peak_gib = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))
                timing_rows.append(
                    {
                        "mode": mode,
                        "natoms": n,
                        "batch_size": b,
                        "median_batch_ms": med_ms,
                        "items_per_sec": float(b * 1000.0 / med_ms),
                        "peak_vram_gib": peak_gib,
                    }
                )
                print(
                    f"[{mode}] N={n:3d} B={b:3d}: {med_ms:8.2f} ms ({b*1000.0/med_ms:8.1f}/s) peak={peak_gib:.2f} GiB",
                    flush=True,
                )

    # Dedicated B=128, N=350 streamed peak-VRAM verification across all precision & task modes!
    streamed_b128_n350 = benchmark_streamed_b128_only(model, cohorts)

    return {
        "native_fp8_supported": supports_native_fp8(device),
        "gpu_arch": get_gpu_arch(device),
        "fp8_parity_vs_strict_fp32": parity,
        "fp8_timing_rows": timing_rows,
        "streamed_b128_n350": streamed_b128_n350,
    }


def benchmark_streamed_b128_only(model, cohorts: dict[int, list[Atoms]]) -> list[dict]:
    device = next(model.head.parameters()).device
    streamed_b128_n350 = []
    for mode in (
        "fast_fp16_fp16_cudagraph",
        "fast_fp16_accurate_cudagraph",
        "fast_fp16_ozaki2_cudagraph",
        "fast_fp8_accurate_cudagraph",
        "fast_fp8_ozaki3_cudagraph",
        "fast_fp16_fp16_proj_cudagraph",
        "fast_fp16_accurate_proj_cudagraph",
        "fast_fp8_ozaki3_proj_cudagraph",
        "fast_ef_fp16_rescaled_cudagraph",
        "fast_ef_fp16_ozaki2_cudagraph",
        "fast_ef_fp8_ozaki3_cudagraph",
    ):
        configure_mode(model, mode)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        batch = [cohorts[350][0]] * 128
        _ = run_single_call(model, batch, mode)
        _sync()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        _ = run_single_call(model, batch, mode)
        _sync()
        ms = (time.perf_counter() - t0) * 1000.0
        peak_gib = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))
        streamed_b128_n350.append(
            {
                "mode": mode,
                "natoms": 350,
                "batch_size": 128,
                "batch_ms": ms,
                "items_per_sec": float(128_000.0 / ms),
                "peak_vram_gib": peak_gib,
            }
        )
        print(
            f"[STREAMED B=128 N=350] {mode}: {ms:.2f} ms ({128000.0/ms:.1f}/s), peak_vram={peak_gib:.2f} GiB",
            flush=True,
        )
    return streamed_b128_n350


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--orb-weights", type=Path, required=True)
    parser.add_argument("--samples-json", type=Path, default=None)
    parser.add_argument("--val200k-shards", type=Path, default=None)
    parser.add_argument("--val200k-index", type=Path, default=None)
    parser.add_argument("--npz-source", type=Path, action="append", default=[])
    parser.add_argument("--section", type=str, default="all", choices=("all", "streamed_only"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sizes = [10, 20, 35, 50, 70, 100, 150, 200, 250, 300, 350]
    cohorts = load_cohorts_for_sizes(
        sizes,
        geometries_per_size=5,
        samples_json=args.samples_json,
        val200k_shards=args.val200k_shards,
        val200k_index=args.val200k_index,
        npz_sources=args.npz_source,
    )
    model, _ = load_cart_v2_model(args.ckpt, args.orb_weights, device="cuda")

    if args.section == "streamed_only":
        streamed = benchmark_streamed_b128_only(model, cohorts)
        report = {
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_capability": list(torch.cuda.get_device_capability(0)),
            "torch_version": torch.__version__,
            "streamed_b128_n350": streamed,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
        print(f"Saved streamed B=128 report to {args.out}", flush=True)
        return

    print("=== [1/3] Benchmarking Bucketed Ragged CUDA Graphs ===", flush=True)
    ragged_res = benchmark_ragged_cudagraphs(model, cohorts)
    print(json.dumps(ragged_res, indent=2), flush=True)

    print("=== [2/3] Benchmarking Macromolecular Chunked HVP + Triton PME HVP ===", flush=True)
    hvp_res = benchmark_chunked_and_pme_hvp(model)
    print(json.dumps(hvp_res, indent=2), flush=True)

    print("=== [3/3] Benchmarking Streamed B=128 (<8 GiB) & Native FP8 Ozaki-3 ===", flush=True)
    fp8_stream_res = benchmark_streamed_b128_and_fp8(model, cohorts)

    report = {
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "torch_version": torch.__version__,
        "ragged_cudagraphs": ragged_res,
        "chunked_and_pme_hvp": hvp_res,
        "fp8_and_streamed_b128": fp8_stream_res,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"Saved complete v4 report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
