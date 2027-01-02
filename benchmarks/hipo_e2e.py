"""End-to-end H100 benchmark for HIPO + FastHIPOrbPredictor & SparseHIPOrbBackend (PME Krylov).

Measures real production wall-clock speedups and accuracy of `HIPO` (`batched_minimize`,
`prfo_search`, `neb_search`, `thermochemistry`, plus `N = 6,000` macromolecular
`SparseHIPOrbBackend` `evaluate_energy_forces`, `evaluate_sparse_hessian`, `lanczos_nma`,
`davidson_nma`, `slq_thermo`, and `relax_large`) on `1x NVIDIA H100`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch


def _make_organic_chain(n_atoms: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a realistic 3D branched hydrocarbon/heteroatom geometry of `n_atoms` atoms."""
    gen = torch.Generator().manual_seed(seed)
    n_heavy = max(2, n_atoms // 3)
    n_h = n_atoms - n_heavy
    heavy_choices = torch.tensor([6, 6, 6, 7, 8], dtype=torch.long)
    z_heavy = heavy_choices[torch.randint(0, len(heavy_choices), (n_heavy,), generator=gen)]
    z_all = torch.cat((z_heavy, torch.ones(n_h, dtype=torch.long)), dim=0)

    coords = torch.zeros((n_atoms, 3), dtype=torch.float64)
    for i in range(1, n_heavy):
        parent = i - 1 if i % 4 != 0 else max(0, i - 2)
        theta = 0.85 * i + 0.2 * float(torch.randn((), generator=gen).item())
        phi = 1.15 * i + 0.15 * float(torch.randn((), generator=gen).item())
        d = torch.tensor([math.cos(theta) * math.sin(phi), math.sin(theta) * math.sin(phi), math.cos(phi)], dtype=torch.float64)
        coords[i] = coords[parent] + 1.50 * d

    for h_idx in range(n_h):
        parent = h_idx % n_heavy
        ang1 = 2.094 * (h_idx // n_heavy + 1) + 0.37 * parent
        ang2 = 1.2 + 0.5 * (h_idx % 3)
        d = torch.tensor([math.cos(ang1) * math.sin(ang2), math.sin(ang1) * math.sin(ang2), math.cos(ang2)], dtype=torch.float64)
        coords[n_heavy + h_idx] = coords[parent] + 1.09 * d

    # Gentle random perturbation so forces are non-zero (~0.4-1.2 eV/A) for realistic optimization
    coords = coords + 0.045 * torch.randn((n_atoms, 3), generator=gen, dtype=torch.float64)
    return z_all, coords


def _make_biomolecule_lattice(n_atoms: int, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a compact 3D biomolecular-density cluster (~0.10 atoms/A^3) without steric clashes."""
    gen = torch.Generator().manual_seed(seed)
    side = int(math.ceil((n_atoms / 2.0) ** (1.0 / 3.0)))
    spacing = 2.75
    pts = []
    zs = []
    elems = [6, 1, 7, 1, 8, 6, 1, 1]
    idx = 0
    for ix in range(side):
        for iy in range(side):
            for iz in range(side):
                for sub in range(2):
                    if idx >= n_atoms:
                        break
                    base = torch.tensor([ix * spacing, iy * spacing, iz * spacing], dtype=torch.float64)
                    if sub == 1:
                        base = base + torch.tensor([0.82, 0.76, 0.64], dtype=torch.float64)
                    jit = 0.08 * torch.randn(3, generator=gen, dtype=torch.float64)
                    pts.append(base + jit)
                    zs.append(elems[idx % len(elems)])
                    idx += 1
                if idx >= n_atoms:
                    break
            if idx >= n_atoms:
                break
        if idx >= n_atoms:
            break
    return torch.tensor(zs, dtype=torch.long), torch.stack(pts, dim=0)


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--orb-weights", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--large-atoms", type=int, default=6000)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    import hipo
    from hipo.large import SparseHIPOrbBackend, davidson_nma, lanczos_nma, relax_large, slq_thermo
    from hip_orb.chunked_hvp import predict_cartesian_hvp

    dev = args.device
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== HIPO + HIP-Orb End-to-End Benchmark on {gpu_name} ===", flush=True)

    # Ragged batch of 8 molecules (15..44 atoms)
    ragged_sizes = [15, 18, 22, 25, 29, 34, 39, 44]
    ragged_mols = [_make_organic_chain(sz, 100 + i) for i, sz in enumerate(ragged_sizes)]

    # Reaction pair for NEB & P-RFO (8-atom proton-transfer-like distortion)
    z_rxn = torch.tensor([8, 6, 8, 1, 1, 1, 7, 1], dtype=torch.long)
    r_pos = torch.tensor(
        [
            [-1.25, 0.00, 0.00],
            [0.00, 0.65, 0.00],
            [1.25, 0.00, 0.00],
            [0.00, 1.30, 0.89],
            [0.00, 1.30, -0.89],
            [-0.95, -0.95, 0.00],
            [0.00, -1.65, 0.00],
            [0.00, -2.66, 0.00],
        ],
        dtype=torch.float64,
    )
    p_pos = r_pos.clone()
    p_pos[5] = torch.tensor([0.95, -0.95, 0.00], dtype=torch.float64)
    ts_guesses = []
    ts_tangents = []
    for k in range(8):
        frac = 0.38 + 0.035 * k
        g_k = (1.0 - frac) * r_pos + frac * p_pos
        t_k = p_pos - r_pos
        ts_guesses.append((z_rxn, g_k))
        ts_tangents.append(t_k)

    results: dict[str, object] = {
        "gpu": gpu_name,
        "ragged_sizes": ragged_sizes,
        "dense_hipo": {},
        "large_hipo": {},
    }

    configs = [
        ("eager_fp32", dict(fast_inference=False)),
        ("fast_rescaled", dict(fast_inference=True, precision_mode="rescaled")),
        ("fast_fp16_accurate", dict(fast_inference=True, precision_mode="fp16_accurate")),
        ("fast_fp16_ozaki2", dict(fast_inference=True, precision_mode="fp16_ozaki2")),
        ("fast_fp8_ozaki3", dict(fast_inference=True, precision_mode="fp8_ozaki3")),
    ]

    ref_min_e = None
    ref_thermo_g = None

    for name, kw in configs:
        print(f"\n--- Config: {name} ---", flush=True)
        backend = hipo.HIPOrbBackend.from_pretrained(
            device=dev,
            head_checkpoint=args.checkpoint,
            orb_weights=args.orb_weights,
            max_structures=16,
            max_atoms=1024,
            **kw,
        )

        # Warmup compile + CUDA Graph capture on identical shapes
        _ = hipo.thermochemistry(backend, ragged_mols)
        _ = hipo.minimize(backend, ragged_mols, max_steps=2, fmax=1e-5)
        _ = hipo.prfo_search(backend, ts_guesses, tangents=ts_tangents, max_steps=2, fmax=1e-5)
        _ = hipo.neb_search(
            backend,
            [((z_rxn, r_pos), (z_rxn, p_pos))],
            n_images=8,
            string_steps=2,
            early_handoff_fmax=1e-5,
            polish=True,
            saddle_steps=2,
            saddle_fmax=1e-5,
            retry_adjacent=False,
        )
        _sync(dev)

        # 1. Batched Thermochemistry (single fused E+F+H+proj pass across B=8 ragged molecules)
        backend.stats.reset()
        _sync(dev)
        t0 = time.perf_counter()
        for _ in range(5):
            th = hipo.thermochemistry(backend, ragged_mols)
        _sync(dev)
        thermo_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

        # 2. Batched Newton-Marquardt Minimization (12 steps on B=8 ragged 15..44-atom molecules)
        backend.stats.reset()
        _sync(dev)
        t0 = time.perf_counter()
        min_res = hipo.minimize(backend, ragged_mols, max_steps=12, fmax=1e-5)
        _sync(dev)
        min_ms = (time.perf_counter() - t0) * 1000.0

        # 3. Batched P-RFO Transition-State Search (12 steps on B=8 TS candidates)
        backend.stats.reset()
        _sync(dev)
        t0 = time.perf_counter()
        ts_res = hipo.prfo_search(backend, ts_guesses, tangents=ts_tangents, max_steps=12, fmax=1e-5)
        _sync(dev)
        prfo_ms = (time.perf_counter() - t0) * 1000.0

        # 4. Climbing-Image NEB + P-RFO polish (8 images, 10 string steps + 5 P-RFO steps)
        backend.stats.reset()
        _sync(dev)
        t0 = time.perf_counter()
        [neb_res] = hipo.neb_search(
            backend,
            [((z_rxn, r_pos), (z_rxn, p_pos))],
            n_images=8,
            string_steps=10,
            early_handoff_fmax=1e-5,
            polish=True,
            saddle_steps=5,
            saddle_fmax=1e-5,
            retry_adjacent=False,
        )
        _sync(dev)
        neb_ms = (time.perf_counter() - t0) * 1000.0

        if ref_min_e is None:
            ref_min_e = min_res.energies.detach().clone()
            ref_thermo_g = th.gibbs_qrrho_eV.detach().clone()
            min_e_mae_mev = 0.0
            gibbs_mae_mev = 0.0
        else:
            min_e_mae_mev = float((min_res.energies - ref_min_e).abs().mean().item() * 1000.0)
            gibbs_mae_mev = float((th.gibbs_qrrho_eV - ref_thermo_g).abs().mean().item() * 1000.0)

        row = {
            "thermo_b8_ragged_ms": round(thermo_ms, 2),
            "minimize_12steps_b8_ms": round(min_ms, 2),
            "prfo_search_12steps_b8_ms": round(prfo_ms, 2),
            "neb_8img_10str_5prfo_ms": round(neb_ms, 2),
            "min_energy_mae_vs_fp32_meV": round(min_e_mae_mev, 4),
            "gibbs_qrrho_mae_vs_fp32_meV": round(gibbs_mae_mev, 4),
            "neb_barrier_eV": round(float(neb_res.barrier_eV), 4),
            "prfo_mean_energy_eV": round(float(ts_res.energies.mean().item()), 4),
        }
        results["dense_hipo"][name] = row
        print(json.dumps(row, indent=2), flush=True)
        del backend
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ==========================================================================
    # PART 2: Macromolecular `SparseHIPOrbBackend` (`N = 6,000` atoms, PME 1-FFT Krylov)
    # ==========================================================================
    n_lg = int(args.large_atoms)
    print(f"\n=== Macromolecular SparseHIPOrbBackend Benchmark (N = {n_lg} atoms) ===", flush=True)
    sp_orb = SparseHIPOrbBackend.from_pretrained(
        device=dev,
        head_checkpoint=args.checkpoint,
        orb_weights=args.orb_weights,
        precision_mode="fp16_accurate",
        pme_threshold=2048,
    )

    # First verify conservative PME force accuracy at N = 240 against dense `predict_energy_forces`!
    z_240, pos_240 = _make_biomolecule_lattice(240, seed=19)
    z_240_g = z_240.to(dev)
    pos_240_g = pos_240.to(dev)
    e_ref_240, f_ref_240 = sp_orb.hip.predict_energy_forces_padded_tensors(pos_240_g[None], z_240_g[None])
    sp_orb_force_pme = SparseHIPOrbBackend(sp_orb.hip, device=dev, pme_threshold=64)
    e_pme_240, f_pme_240 = sp_orb_force_pme.evaluate_energy_forces(z_240_g, pos_240_g)
    e_err_240_mev = abs(e_pme_240 - float(e_ref_240[0].item())) * 1000.0
    f_rel_240 = float((f_pme_240 - f_ref_240[0].double()).norm() / f_ref_240[0].double().norm())
    print(f"[Parity N=240] PME E_err = {e_err_240_mev:.3f} meV | PME F_rel = {f_rel_240:.3e}", flush=True)

    # Now benchmark N = 6,000 macromolecule
    z_lg, pos_lg = _make_biomolecule_lattice(n_lg, seed=42)
    z_lg = z_lg.to(dev)
    pos_lg = pos_lg.to(dev)

    # Warmup
    _ = sp_orb.evaluate_energy_forces(z_lg, pos_lg)
    pme_h = sp_orb.evaluate_sparse_hessian(z_lg, pos_lg, readout_cutoff=12.0)
    v1 = torch.randn(3 * n_lg, device=dev, dtype=torch.float64)
    V16 = torch.randn((3 * n_lg, 16), device=dev, dtype=torch.float64)
    _ = pme_h.matvec(v1)
    _ = pme_h.matmat(V16)
    _sync(dev)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    _sync(dev)
    t0 = time.perf_counter()
    for _ in range(3):
        e_lg, f_lg = sp_orb.evaluate_energy_forces(z_lg, pos_lg)
    _sync(dev)
    ef_lg_ms = (time.perf_counter() - t0) * 1000.0 / 3.0
    ef_lg_vram_gib = (torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    _sync(dev)
    t0 = time.perf_counter()
    pme_h = sp_orb.evaluate_sparse_hessian(z_lg, pos_lg, readout_cutoff=12.0)
    _sync(dev)
    prep_ms = (time.perf_counter() - t0) * 1000.0

    # Force CSR build once before timing per-iteration Krylov matvec/matmat
    hv_cached_1 = pme_h.matvec(v1)
    _sync(dev)
    t0 = time.perf_counter()
    for _ in range(10):
        _ = pme_h.matvec(v1)
    _sync(dev)
    matvec_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    _sync(dev)
    t0 = time.perf_counter()
    for _ in range(5):
        _ = pme_h.matmat(V16)
    _sync(dev)
    matmat16_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    # Cross-check cached 1-FFT `PMESparseBlockHessian.matvec` vs un-cached `predict_cartesian_hvp` at N = 6,000!
    from hip_orb.chunked_hvp import build_molecular_graph_tensors

    g_lg = build_molecular_graph_tensors(pos_lg.float(), z_lg, device=dev)
    _sync(dev)
    t0 = time.perf_counter()
    hv_uncached = predict_cartesian_hvp(sp_orb.hip, g_lg, v1.reshape(n_lg, 3), pme_threshold=2048).reshape(-1)
    _sync(dev)
    uncached_hvp_ms = (time.perf_counter() - t0) * 1000.0
    rel_cached_vs_uncached = float((hv_cached_1 - hv_uncached).norm() / hv_uncached.norm())

    # End-to-end `hipo.large` solvers on N = 6,000 atoms!
    _sync(dev)
    t0 = time.perf_counter()
    lan_res = lanczos_nma(pme_h, pos_lg, k=12, m_steps=40)
    _sync(dev)
    lanczos_40_ms = (time.perf_counter() - t0) * 1000.0

    _sync(dev)
    t0 = time.perf_counter()
    dav_res = davidson_nma(
        pme_h.mw_matvec,
        pos_lg,
        pme_h.masses,
        k=8,
        tol=1e-4,
        sp_H_precond=pme_h,
        precond_m=40,
        max_hvps=60,
    )
    _sync(dev)
    davidson_ms = (time.perf_counter() - t0) * 1000.0

    _sync(dev)
    t0 = time.perf_counter()
    slq_res = slq_thermo(
        pme_h,
        pos_lg,
        temperature_K=298.15,
        n_probes=64,
        lanczos_steps=30,
        probe_batch=16,
        deflate_vecs=lan_res.eigenvectors_mw,
        deflate_vals=lan_res.eigenvalues,
    )
    _sync(dev)
    slq_64x30_ms = (time.perf_counter() - t0) * 1000.0

    _sync(dev)
    t0 = time.perf_counter()
    rlx_res = relax_large(
        lambda x: sp_orb.evaluate_energy_forces(z_lg, x),
        lambda x: sp_orb.evaluate_sparse_hessian(z_lg, x, readout_cutoff=12.0),
        pos_lg,
        max_steps=5,
        fmax_tol=0.02,
        krylov_m=24,
        refresh_every=5,
    )
    _sync(dev)
    relax_5steps_ms = (time.perf_counter() - t0) * 1000.0
    large_peak_vram_gib = (torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0

    large_summary = {
        "n_atoms": n_lg,
        "dim_3n": 3 * n_lg,
        "num_sr_pairs_12A": pme_h.n_pairs,
        "sparse_csr_memory_mb": round(pme_h.memory_mb, 2),
        "pme_parity_n240_e_err_meV": round(e_err_240_mev, 4),
        "pme_parity_n240_f_rel": f_rel_240,
        "evaluate_energy_forces_ms": round(ef_lg_ms, 2),
        "evaluate_energy_forces_vram_gib": round(ef_lg_vram_gib, 3),
        "prepare_sparse_pme_hessian_ms": round(prep_ms, 2),
        "uncached_single_hvp_ms": round(uncached_hvp_ms, 2),
        "cached_matvec_k1_ms": round(matvec_ms, 2),
        "cached_matvec_speedup_vs_uncached": round(uncached_hvp_ms / max(matvec_ms, 1e-6), 1),
        "cached_matmat_k16_ms": round(matmat16_ms, 2),
        "cached_matmat_per_probe_ms": round(matmat16_ms / 16.0, 2),
        "cached_vs_uncached_rel_err": rel_cached_vs_uncached,
        "lanczos_nma_k12_m40_ms": round(lanczos_40_ms, 2),
        "davidson_nma_k8_ms": round(davidson_ms, 2),
        "davidson_iters": int(dav_res.n_iters),
        "davidson_matvecs": int(dav_res.n_matvecs),
        "slq_thermo_64probes_30steps_ms": round(slq_64x30_ms, 2),
        "slq_zpe_eV": round(float(slq_res.zpe_eV), 3),
        "relax_large_5steps_ms": round(relax_5steps_ms, 2),
        "relax_initial_fmax_eV_A": round(float(f_lg.norm(dim=-1).max().item()), 4),
        "relax_final_fmax_eV_A": round(float(rlx_res.fmax), 4),
        "peak_vram_gib": round(large_peak_vram_gib, 3),
    }
    results["large_hipo"] = large_summary
    print(json.dumps(large_summary, indent=2), flush=True)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
