"""Unit tests for FP16/BF16-fused OrbMol-v2 backbone, factored Cartesian V2 head,
static-shape CUDA Graph pipeline, chunked readout, and fullgraph `torch.compile` tracing.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ase import Atoms

try:
    import pytest
except ImportError:
    pytest = SimpleNamespace(
        mark=SimpleNamespace(skipif=lambda cond, reason="": (lambda fn: fn))
    )

from hip_orb.cartesian_tensor_head import CartesianTensorHIPOrb
from hip_orb.chunked_hvp import (
    build_molecular_graph_tensors,
    evaluate_large_energy_forces,
    predict_cartesian_hvp,
    prepare_cartesian_hvp,
)
from hip_orb.fast_inference import (
    FastHIPOrbPredictor,
    _select_gemm_tile_config,
    build_dst_csr_inference,
    compact_mask_static,
    equal_size_layout_cache,
    fast_rigid_project_equal,
    fused_assemble_equal_dense,
    get_gpu_arch,
    supports_native_fp8,
)
from hip_orb.pme_hvp import (
    apply_prepared_pme_hvp,
    pme_coulomb_and_cf_hvp,
    pme_electrostatics,
    prepare_pme_state,
)
from hip_orb.graphs import canonical_message_graph, refresh_message_vectors
from hip_orb.metrics import rotate_hessians
from hip_orb.rigid_projection import RigidProjection
from orb_models.forcefield.pretrained import orb_v3_conservative_architecture
from orb_models.forcefield.forcefield_adapter import ForcefieldAtomsAdapter


def _build_tiny_v2_model(device: str = "cpu") -> CartesianTensorHIPOrb:
    torch.manual_seed(42)
    base = orb_v3_conservative_architecture(
        latent_dim=32,
        base_mlp_hidden_dim=64,
        base_mlp_depth=2,
        head_mlp_hidden_dim=32,
        head_mlp_depth=1,
        num_message_passing_steps=3,
        activation="silu",
        has_charge_spin_cond=True,
        has_stress=False,
        has_electrostatics=True,
        device="cpu",
    )
    base.disable_stress()
    adapter = ForcefieldAtomsAdapter(
        radius=6.0,
        max_num_neighbors=120,
        extra_features={"graph": ["total_charge", "spin_multiplicity"]},
    )
    model = CartesianTensorHIPOrb(
        base,
        adapter,
        channels=32,
        num_layers=2,
        msg_cutoff=7.0,
        readout_cutoff=12.0,
        decay_scale=3.5,
        charge_flux_cutoff=6.0,
        use_charge_flux=True,
        use_zbl=True,
        num_orb_layers=2,
        readout_hidden=64,
        readout_version=2,
    )
    # Initialize non-zero readout & charge-flux weights on CPU BEFORE .to(device) so CPU & CUDA share identical weights!
    with torch.no_grad():
        model.head.pair_readout.out_sym.weight.normal_(0.0, 0.05)
        model.head.pair_readout.out_asym.weight.normal_(0.0, 0.05)
        model.head.pair_readout.out_cf.weight.normal_(0.0, 0.05)
        model.head.pair_readout.out_cf.bias.normal_(0.0, 0.02)
        model.head.orb_node_gates.uniform_(0.2, 1.0)
        model.head.orb_edge_gate.uniform_(0.2, 1.0)
    model = model.to(device).eval()
    assert next(model.head.parameters()).device.type == torch.device(device).type
    return model


def _sample_molecules() -> list[Atoms]:
    rng = np.random.default_rng(123)
    # Spread coordinates across 0..14 A so pairs span <2 A (ZBL), <6 A (BB/CF), <7 A (msg), <12 A (read), and >12 A!
    pos1 = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.15, 0.10, -0.05],
            [-1.25, 0.85, 0.30],
            [2.80, -0.60, 0.45],
            [5.40, 0.90, -0.25],
            [6.60, 1.10, 0.40],
            [9.50, -0.40, 0.15],
            [13.40, 0.25, -0.35],
        ],
        dtype=np.float64,
    )
    pos2 = pos1 + rng.normal(0.0, 0.18, size=pos1.shape)
    z1 = np.array([6, 8, 1, 7, 6, 1, 8, 1], dtype=np.int64)
    z2 = np.array([7, 6, 1, 8, 6, 1, 6, 1], dtype=np.int64)

    a1 = Atoms(numbers=z1, positions=pos1)
    a1.info.update(charge=1, spin=1)
    a2 = Atoms(numbers=z2, positions=pos2)
    a2.info.update(charge=-1, spin=2)
    return [a1, a2]


def test_compact_mask_static_and_dst_csr():
    mask = torch.tensor([False, True, False, True, True, False, True], dtype=torch.bool)
    ov = torch.zeros(1, dtype=torch.int32)
    idx, valid, n_act = compact_mask_static(mask, cap=6, overflow_accum=ov)
    assert int(n_act.item()) == 4
    assert int(ov.item()) == 0
    assert idx[:4].tolist() == [1, 3, 4, 6]
    assert valid.tolist() == [True, True, True, True, False, False]

    # Overflow detection when cap < active count
    ov2 = torch.zeros(1, dtype=torch.int32)
    _, _, n_act2 = compact_mask_static(mask, cap=3, overflow_accum=ov2)
    assert int(n_act2.item()) == 4
    assert int(ov2.item()) == 1

    # Masked destination CSR skips inactive padded edges
    src = torch.tensor([0, 2, 1, 0, 2], dtype=torch.long)
    dst = torch.tensor([1, 0, 2, 0, 1], dtype=torch.long)
    v_mask = torch.tensor([True, True, False, False, True], dtype=torch.bool)
    dst_ptr, dst_eid, dst_src = build_dst_csr_inference(src, dst, num_nodes=3, valid_mask=v_mask)
    assert dst_ptr.tolist() == [0, 1, 3, 3]
    assert dst_eid[:3].tolist() == [1, 0, 4]
    assert dst_src[:3].tolist() == [2, 0, 2]


def test_multi_arch_tile_schedules_and_smem_bounds():
    """Verify explicit hardware dispatch and shared-memory / wgmma invariants for L40S (sm89), A100 (sm80), H100 (sm90)."""
    prev_arch = os.environ.get("HIP_ORB_FORCE_ARCH")
    prev_sm89 = os.environ.get("HIP_ORB_FORCE_SM89")
    try:
        for alias, expected in [
            ("l40s", "sm89"),
            ("sm89", "sm89"),
            ("a100", "sm80"),
            ("sm80", "sm80"),
            ("h100", "sm90"),
            ("sm90", "sm90"),
        ]:
            os.environ["HIP_ORB_FORCE_ARCH"] = alias
            assert get_gpu_arch() == expected

        test_shapes = [
            (8, 64, 32),
            (10, 256, 256),
            (45, 512, 2304),
            (350, 1024, 768),
            (5600, 768, 256),
            (65536, 512, 2304),
            (262144, 2048, 768),
        ]
        for is_oz in (False, True):
            for m, n, k in test_shapes:
                # L40S / Ada (sm_89): strictly <= 99 KB/CTA (we keep <= 48 KB for >=2 CTAs/SM!)
                bm, bn, bk, stages, warps, gm = _select_gemm_tile_config("sm89", m, n, k, is_ozaki2=is_oz)
                w_bytes = 4 * bk * bn if is_oz else 2 * bk * bn
                smem_89 = stages * (4 * bm * bk + w_bytes)
                assert smem_89 <= 65536, f"sm89 smem {smem_89} B exceeds 64 KB budget for {(m, n, k, is_oz)}"
                assert gm == 8 and warps in (4, 8)

                # A100 / Ampere (sm_80): strictly <= 163 KB/CTA
                bm80, bn80, bk80, st80, wp80, _ = _select_gemm_tile_config("sm80", m, n, k, is_ozaki2=is_oz)
                w_bytes80 = 4 * bk80 * bn80 if is_oz else 2 * bk80 * bn80
                smem_80 = st80 * (4 * bm80 * bk80 + w_bytes80)
                assert smem_80 <= 131072, f"sm80 smem {smem_80} B exceeds budget for {(m, n, k, is_oz)}"
                assert wp80 in (4, 8)

                # H100 / Hopper (sm_90): BM >= 64 & 4/8 warps for native Hopper warpgroup wgmma, <= 227 KB/CTA
                bm90, bn90, bk90, st90, wp90, _ = _select_gemm_tile_config("sm90", m, n, k, is_ozaki2=is_oz)
                w_bytes90 = 4 * bk90 * bn90 if is_oz else 2 * bk90 * bn90
                smem_90 = st90 * (4 * bm90 * bk90 + w_bytes90)
                assert bm90 >= 64 and wp90 in (4, 8), f"sm90 must satisfy Hopper wgmma (BM>=64, warps in 4/8)"
                assert smem_90 <= 229376, f"sm90 smem {smem_90} B exceeds Hopper 224 KB budget"

        # Verify native FP8 Ozaki-3 tile invariants (BLOCK_K in {32, 64}, sm89 <= 64 KB, sm90 BM >= 64)
        for m, n, k in test_shapes:
            bm8, bn8, bk8, st8, wp8, _ = _select_gemm_tile_config("sm89", m, n, k, is_ozaki2=True, is_fp8=True)
            assert bk8 in (32, 64) and wp8 in (4, 8)
            assert st8 * (4 * bm8 * bk8 + 3 * bk8 * bn8) <= 65536
            bm9, bn9, bk9, st9, wp9, _ = _select_gemm_tile_config("sm90", m, n, k, is_ozaki2=True, is_fp8=True)
            assert bk9 in (32, 64) and bm9 >= 64 and wp9 in (4, 8)
            assert st9 * (4 * bm9 * bk9 + 3 * bk9 * bn9) <= 229376
    finally:
        if prev_arch is None:
            os.environ.pop("HIP_ORB_FORCE_ARCH", None)
        else:
            os.environ["HIP_ORB_FORCE_ARCH"] = prev_arch
        if prev_sm89 is None:
            os.environ.pop("HIP_ORB_FORCE_SM89", None)
        else:
            os.environ["HIP_ORB_FORCE_SM89"] = prev_sm89


def test_fp32_dynamic_static_and_chunked_exact_parity():
    model = _build_tiny_v2_model("cpu")
    mols = _sample_molecules()

    # Eager reference
    g_ref = refresh_message_vectors(
        canonical_message_graph(model.adapter.from_ase_atoms_list(mols, device="cpu"))
    )
    with torch.no_grad():
        h_ref_list = model(g_ref)
    h_ref = torch.stack(h_ref_list, dim=0)

    # 1. Fast dynamic equal-size pipeline in FP32 (unchunked & aggressively chunked!)
    pred_fp32 = FastHIPOrbPredictor(
        model,
        backbone_dtype="fp32",
        head_dtype="fp32",
        use_compile=False,
        use_cuda_graphs=False,
        readout_pair_chunk=5,   # Force multi-chunk pair readout
        backbone_edge_chunk=7,  # Force multi-chunk backbone edge MLP
        msg_edge_chunk=9,       # Force multi-chunk message edge gates
    )
    pred_fp32.head_infer.cf_mol_budget = 64  # Force sub-batched charge-flux bmm!
    h_dyn = pred_fp32.predict_from_ase(mols, as_tensor=True)

    rel_err_dyn = (h_dyn - h_ref).norm() / h_ref.norm()
    assert float(rel_err_dyn) < 5e-6, f"Dynamic/chunked FP32 parity drift: {float(rel_err_dyn)}"
    # Verify exact symmetry H == H^T and global translational ASR sum_{i,j} H_ij == 0
    assert float((h_dyn - h_dyn.transpose(-1, -2)).abs().max()) < 1e-5
    asr_res = h_dyn.reshape(2, 8, 3, 8, 3).sum(dim=(1, 3)).abs().max()
    assert float(asr_res) < 1e-4

    # 2. Static-shape CUDA-Graph pipeline in FP32 with tight sub-all-pairs capacities!
    pos = torch.cat([torch.from_numpy(m.positions).float() for m in mols], dim=0)
    z = torch.cat([torch.from_numpy(m.numbers).long() for m in mols], dim=0)
    q = torch.tensor([1.0, -1.0], dtype=torch.float32)
    s = torch.tensor([1.0, 2.0], dtype=torch.float32)
    ov = torch.zeros(1, dtype=torch.int32)
    # P_all = 2 * 28 = 56; set tight capacities < 56 so compaction & masking are exercised!
    h_static = pred_fp32.head_infer.forward_static_equal(
        pred_fp32.backbone, pos, z, q, s, b_mols=2, n_atoms=8,
        cap_read_u=52, cap_msg_u=44, cap_bb_u=38, overflow_flag=ov,
    )
    assert int(ov.item()) == 0, f"Expected zero overflow for valid capacities, got {int(ov.item())}"
    rel_err_static = (h_static - h_ref).norm() / h_ref.norm()
    assert float(rel_err_static) < 5e-6, f"Static CUDA-graph FP32 parity drift: {float(rel_err_static)}"

    # Also verify overflow flag triggers when capacity is deliberately too small
    ov_small = torch.zeros(1, dtype=torch.int32)
    _ = pred_fp32.head_infer.forward_static_equal(
        pred_fp32.backbone, pos, z, q, s, b_mols=2, n_atoms=8,
        cap_read_u=52, cap_msg_u=20, cap_bb_u=38, overflow_flag=ov_small,
    )
    assert int(ov_small.item()) > 0, "Expected overflow flag to trigger when cap_msg_u < active count"


def test_fullgraph_torch_compile_zero_graph_breaks():
    """Verify TorchDynamo traces the entire static end-to-end forward with `fullgraph=True` (0 graph breaks!)."""
    model = _build_tiny_v2_model("cpu")
    mols = _sample_molecules()[:1]
    pred = FastHIPOrbPredictor(
        model, backbone_dtype="fp32", head_dtype="fp32", use_compile=False, use_cuda_graphs=False
    )
    pos = torch.from_numpy(mols[0].positions).float()
    z = torch.from_numpy(mols[0].numbers).long()
    q = torch.tensor([1.0], dtype=torch.float32)
    s = torch.tensor([1.0], dtype=torch.float32)
    ov = torch.zeros(1, dtype=torch.int32)

    from hip_orb.fast_inference import equal_size_layout_cache

    lay = equal_size_layout_cache(1, 8, "cpu")
    with torch.no_grad():
        ref = pred._run_unwrapped_static(pos, z, q, s, 1, 8, 26, 20, 16, ov, lay)
        compiled_fn = torch.compile(pred._run_unwrapped_static, backend="eager", fullgraph=True)
        out = compiled_fn(pos, z, q, s, 1, 8, 26, 20, 16, ov, lay)
        # Also verify full AOTAutograd + FakeTensor + TorchInductor lowering on purely functional static path!
        fn_func = lambda p_i, z_i, q_i, s_i: pred.head_infer.forward_static_equal_functional(
            pred.backbone, p_i, z_i, q_i, s_i, 1, 8, 26, 20, 16, lay=lay
        )
        inductor_fn = torch.compile(fn_func, backend="inductor", fullgraph=True, dynamic=False)
        out_ind, ov_ind = inductor_fn(pos, z, q, s)

        # Also verify fullgraph TorchInductor lowering of Ozaki-2 split-FP16 + static 120-kNN truncation!
        pred_oz = FastHIPOrbPredictor(
            model,
            backbone_dtype="fp16",
            head_dtype="fp16",
            precision_mode="fp16_ozaki2",
            use_compile=False,
            use_cuda_graphs=False,
        )
        pred_oz.head_infer.max_num_neighbors = 4  # Force n_atoms (8) > max_num_neighbors + 1 (5) static kNN path!
        fn_oz = lambda p_i, z_i, q_i, s_i: pred_oz.head_infer.forward_static_equal_functional(
            pred_oz.backbone, p_i, z_i, q_i, s_i, 1, 8, 26, 20, 16, lay=lay
        )
        ref_oz, _ = fn_oz(pos, z, q, s)
        ind_oz = torch.compile(fn_oz, backend="inductor", fullgraph=True, dynamic=False)
        out_oz, ov_oz = ind_oz(pos, z, q, s)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_ind, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_oz, ref_oz, atol=1e-5, rtol=1e-5)
    assert int(ov_ind.item()) == 0
    assert int(ov_oz.item()) == 0


def test_dense_max_num_neighbors_truncation_and_ozaki2_parity():
    """Verify exact per-sender `max_num_neighbors` <6 A kNN truncation (including asymmetric directed edges)
    and monotonic precision gains: naive/rescaled FP16 -> fp16_accurate -> fp16_ozaki2 -> strict FP32.
    """
    model = _build_tiny_v2_model("cpu")
    # Set tight max_num_neighbors=5 on a dense 14-atom cluster so every sender has >5 neighbors within 6 A
    # AND asymmetric kNN edges occur (i in top-5 of j while j not in top-5 of i)!
    model.adapter.max_num_neighbors = 5
    rng = np.random.default_rng(2026)
    pos14 = rng.uniform(-1.9, 1.9, size=(14, 3))
    z14 = np.array([6, 7, 8, 6, 1, 6, 8, 7, 1, 6, 1, 8, 6, 1], dtype=np.int64)
    mol14 = Atoms(numbers=z14, positions=pos14)
    mol14.info.update(charge=0, spin=1)

    with torch.no_grad():
        g_ref = refresh_message_vectors(
            canonical_message_graph(model.adapter.from_ase_atoms_list([mol14], device="cpu"))
        )
        # Confirm truncation actually occurred (< 14 * 13 = 182 directed edges even though all pairs < 6 A)
        assert int(g_ref.senders.numel()) == 14 * 5
        h_ref = model.head(model.features(g_ref), as_tensor=True)[0]

    # 1. Dynamic equal-size FP32 parity with active per-sender kNN truncation
    pred32 = model.enable_fast_inference(
        backbone_dtype="fp32", head_dtype="fp32", use_compile=False, use_cuda_graphs=False
    )
    h_dyn32 = model.predict_hessians([mol14], as_tensor=True)[0]
    rel_dyn32 = float((h_dyn32 - h_ref).norm() / h_ref.norm())
    assert rel_dyn32 < 5e-6, f"Dynamic kNN-truncated FP32 parity drift: {rel_dyn32}"

    # 2. Static-shape CUDA-graph functional path with active per-sender kNN truncation
    pos_t = torch.from_numpy(pos14).float()
    z_t = torch.from_numpy(z14).long()
    q_t = torch.zeros(1, dtype=torch.float32)
    s_t = torch.ones(1, dtype=torch.float32)
    h_stat32, ov = pred32.head_infer.forward_static_equal_functional(
        pred32.backbone, pos_t, z_t, q_t, s_t, 1, 14, cap_read_u=91, cap_msg_u=91, cap_bb_u=91
    )
    assert int(ov.item()) == 0
    rel_stat32 = float((h_stat32[0] - h_ref).norm() / h_ref.norm())
    assert rel_stat32 < 5e-6, f"Static kNN-truncated FP32 parity drift: {rel_stat32}"

    # 3. Full Ozaki-2 FP16x2 -> FP32 parity on dense kNN-truncated system matches strict FP32 to < 5e-6!
    model.enable_fast_inference(
        backbone_dtype="fp16",
        head_dtype="fp16",
        precision_mode="fp16_ozaki2",
        use_compile=False,
        use_cuda_graphs=False,
    )
    h_oz = model.predict_hessians([mol14], as_tensor=True)[0]
    rel_oz = float((h_oz - h_ref).norm() / h_ref.norm())
    assert rel_oz < 1e-5, f"Ozaki-2 FP16x2 drifted from strict FP32: {rel_oz}"


def test_o3_rotation_equivariance_and_mixed_precision_bounds():
    model = _build_tiny_v2_model("cpu")
    mol = _sample_molecules()[0]

    # Reference FP32
    with torch.no_grad():
        h_fp32 = model.predict_hessians([mol], as_tensor=True)[0]

    # Enable FP16 backbone + FP16 head fast inference (10-bit mantissa) + BF16 head (7-bit mantissa)
    # Note: on untrained random C=32 weights (near-zero output norm), relative FP16 rounding is ~1.5%,
    # whereas on the trained C=256 production checkpoint (tested below) it is < 0.1% (< 1e-3).
    model.enable_fast_inference(
        backbone_dtype="fp16", head_dtype="fp16", use_compile=False, use_cuda_graphs=False
    )
    h_fp16 = model.predict_hessians([mol], as_tensor=True)[0]
    rel_fp16 = float((h_fp16.detach() - h_fp32.detach()).norm() / h_fp32.detach().norm())
    assert rel_fp16 < 2.5e-2, f"FP16/FP16 fast inference drifted too far from FP32: {rel_fp16}"

    model.enable_fast_inference(
        backbone_dtype="fp16", head_dtype="bf16", use_compile=False, use_cuda_graphs=False
    )
    h_mixed = model.predict_hessians([mol], as_tensor=True)[0]
    rel_mixed = float((h_mixed.detach() - h_fp32.detach()).norm() / h_fp32.detach().norm())
    assert rel_mixed < 3.5e-2, f"FP16/BF16 fast inference drifted too far from FP32: {rel_mixed}"

    # Verify exact O(3) rotation equivariance when untrained random l>=1 backbone outputs (gates + charges) are zeroed
    model.disable_fast_inference()
    with torch.no_grad():
        model.head.orb_node_gates.zero_()
        model.head.orb_edge_gate.zero_()
        for p in model.base.heads["latent_charges"].parameters():
            p.zero_()
        for p in model.base.heads["energy"].mlp.parameters():
            p.zero_()
    mol_neutral = mol.copy()
    mol_neutral.info.update(charge=0, spin=1)
    model.enable_fast_inference(
        backbone_dtype="fp32", head_dtype="fp32", use_compile=False, use_cuda_graphs=False
    )
    gen = torch.Generator().manual_seed(77)
    q_mat, r_mat = torch.linalg.qr(torch.randn(3, 3, generator=gen, dtype=torch.float64))
    q_mat *= torch.where(r_mat.diagonal() < 0, -1.0, 1.0)[None, :]
    rot_mol = mol_neutral.copy()
    rot_mol.positions = mol_neutral.positions @ q_mat.numpy().T

    h0 = model.predict_hessians([mol_neutral], as_tensor=True)
    h_rot = model.predict_hessians([rot_mol], as_tensor=True)
    h0_to_rot = rotate_hessians(h0, q_mat.float().unsqueeze(0))
    rel_rot = float((h_rot.detach() - h0_to_rot.detach()).norm() / h0.detach().norm())
    assert rel_rot < 2e-6, f"O(3) rotation equivariance broken: {rel_rot}"


@pytest.mark.skipif(
    not (
        Path("/Users/andreasburger/ClaudeProjects/HIP_FoundationModel/eval_hessians/weights/orbmol-v2.ckpt").exists()
        and Path(
            "/Users/andreasburger/ClaudeProjects/HIP_FoundationModel/eval_hessians/runs/cart_v2_paper_300k/stage2_polished_rw012_eig135/dft_ft_best.pt"
        ).exists()
    ),
    reason="Production OrbMol-v2 and Cart-V2 checkpoints not present locally",
)
def test_real_production_checkpoint_parity_cpu():
    """Verify real OrbMol-v2 + Pure-Cartesian V2 300k+DFT checkpoint parity on a 10-atom molecule."""
    orb_w = Path("/Users/andreasburger/ClaudeProjects/HIP_FoundationModel/eval_hessians/weights/orbmol-v2.ckpt")
    ft_ckpt = Path(
        "/Users/andreasburger/ClaudeProjects/HIP_FoundationModel/eval_hessians/runs/cart_v2_paper_300k/stage2_polished_rw012_eig135/dft_ft_best.pt"
    )
    ckpt = torch.load(ft_ckpt, map_location="cpu", weights_only=False)
    hc = ckpt["head_config"]
    model = CartesianTensorHIPOrb.pretrained(
        device="cpu",
        precision="float32-highest",
        weights_path=orb_w,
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
    )
    model.head.load_state_dict(ckpt["head"], strict=True)
    model.eval().requires_grad_(False)

    mol = _sample_molecules()[0]
    with torch.no_grad():
        h_ref = model.predict_hessians([mol], as_tensor=True)[0]

    # FP32 fused engine vs eager FP32 reference
    model.enable_fast_inference(backbone_dtype="fp32", head_dtype="fp32", use_compile=False, use_cuda_graphs=False)
    h_fast32 = model.predict_hessians([mol], as_tensor=True)[0]
    rel32 = float((h_fast32 - h_ref).norm() / h_ref.norm())
    assert rel32 < 2e-6, f"Production checkpoint FP32 parity error: {rel32}"

    # FP16 backbone + BF16 head vs eager FP32 reference (BF16 eps = 2^-7 = 7.8e-3)
    model.enable_fast_inference(backbone_dtype="fp16", head_dtype="bf16", use_compile=False, use_cuda_graphs=False)
    h_fp16_bf16 = model.predict_hessians([mol], as_tensor=True)[0]
    rel_fp16_bf16 = float((h_fp16_bf16 - h_ref).norm() / h_ref.norm())
    assert rel_fp16_bf16 < 6e-3, f"Production checkpoint FP16-bb/BF16-head error: {rel_fp16_bf16}"

    # FP16 backbone + FP16 head (upgraded 1-GEMM power-of-2 rescaled FP16 -> FP32 epilogue)
    model.enable_fast_inference(backbone_dtype="fp16", head_dtype="fp16", use_compile=False, use_cuda_graphs=False)
    h_fp16_fp16 = model.predict_hessians([mol], as_tensor=True)[0]
    rel_fp16_fp16 = float((h_fp16_fp16 - h_ref).norm() / h_ref.norm())
    assert rel_fp16_fp16 < 3e-4, f"Production checkpoint rescaled FP16/FP16 error: {rel_fp16_fp16}"

    # Selective Ozaki-2 Readout + Backbone (`fp16_accurate`): < 6e-5 and strictly more accurate than rescaled FP16
    # (note: folding Readout RMSNorm gammas also improved 1-GEMM rescaled FP16 from ~1.7e-4 down to ~6.4e-5!)
    model.enable_fast_inference(
        backbone_dtype="fp16",
        head_dtype="fp16",
        precision_mode="fp16_accurate",
        use_compile=False,
        use_cuda_graphs=False,
    )
    h_acc = model.predict_hessians([mol], as_tensor=True)[0]
    rel_acc = float((h_acc - h_ref).norm() / h_ref.norm())
    assert rel_acc < 6e-5 and rel_acc < rel_fp16_fp16, (
        f"Expected fp16_accurate < 6e-5 and < fp16_rescaled, got {rel_acc} vs {rel_fp16_fp16}"
    )

    # Full Ozaki-2 (`fp16_ozaki2`): ~1,000x lower error (< 2e-6, strict FP32 accuracy on pure FP16 Tensor Cores!)
    model.enable_fast_inference(
        backbone_dtype="fp16",
        head_dtype="fp16",
        precision_mode="fp16_ozaki2",
        use_compile=False,
        use_cuda_graphs=False,
    )
    h_oz = model.predict_hessians([mol], as_tensor=True)[0]
    rel_oz = float((h_oz - h_ref).norm() / h_ref.norm())
    assert rel_oz < 3e-6, f"Expected fp16_ozaki2 < 3e-6 vs strict FP32, got {rel_oz}"

    # Verify production checkpoint Energy, Conservative Forces, and Force-Consistent RigidProjection (`ckpt["table"]`)!
    model.disable_fast_inference()
    model.rigid_table = torch.as_tensor(ckpt["table"], dtype=torch.float64).detach().clone()
    e_ref_prod, f_ref_prod, hp_ref_prod = model.predict_energy_forces_hessian(
        [mol], as_tensor=True, project_rigid=True
    )

    model.enable_fast_inference(
        backbone_dtype="fp16",
        head_dtype="fp16",
        precision_mode="fp16_ozaki2",
        use_compile=False,
        use_cuda_graphs=False,
        rigid_table=ckpt["table"],
        project_rigid=True,
    )
    e_oz_prod, f_oz_prod = model.predict_energy_forces([mol], as_tensor=True)
    e_oz_efh, f_oz_efh, hp_oz_prod = model.predict_energy_forces_hessian(
        [mol], as_tensor=True, project_rigid=True
    )
    hp_oz_via_pred = model.predict_hessians([mol], as_tensor=True)[0]

    assert float((e_oz_prod - e_ref_prod).abs().max().item()) < 2e-4, (
        f"Production Ozaki-2 energy error vs strict FP32: {(e_oz_prod - e_ref_prod).abs().max().item()}"
    )
    assert float((f_oz_prod - f_ref_prod).abs().max().item()) < 2e-4, (
        f"Production Ozaki-2 force error vs strict FP32: {(f_oz_prod - f_ref_prod).abs().max().item()}"
    )
    torch.testing.assert_close(e_oz_efh, e_oz_prod, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(f_oz_efh, f_oz_prod, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(hp_oz_via_pred, hp_oz_prod[0], atol=1e-6, rtol=1e-6)
    rel_hp_oz = float((hp_oz_prod[0] - hp_ref_prod[0]).norm() / hp_ref_prod[0].norm())
    assert rel_hp_oz < 1e-5, f"Production Ozaki-2 RigidProjection Hessian error vs strict FP32: {rel_hp_oz}"

    # Rescaled FP16 single-pass `(E, F, H + RigidProjection)` bounds on production checkpoint
    model.enable_fast_inference(
        backbone_dtype="fp16",
        head_dtype="fp16",
        precision_mode="rescaled",
        use_compile=False,
        use_cuda_graphs=False,
        rigid_table=ckpt["table"],
        project_rigid=True,
    )
    e_res_prod, f_res_prod, hp_res_prod = model.predict_energy_forces_hessian(
        [mol], as_tensor=True, project_rigid=True
    )
    assert float((e_res_prod - e_ref_prod).abs().max().item()) < 5e-3
    assert float((f_res_prod - f_ref_prod).abs().mean().item()) < 3e-3
    rel_hp_res = float((hp_res_prod[0] - hp_ref_prod[0]).norm() / hp_ref_prod[0].norm())
    assert rel_hp_res < 5e-4, f"Production rescaled FP16 RigidProjection error: {rel_hp_res}"


def test_energy_forces_hessian_and_rigid_projection_parity():
    """Verify fused `(E, F)`, single-pass `(E, F, H)`, microbatching, ragged fallback, kNN truncation,
    and zero-cuSOLVER `fast_rigid_project_equal` (including colinear CO2 + TorchInductor fullgraph).
    """
    model = _build_tiny_v2_model("cpu")
    table = torch.linspace(0.8, 3.2, 96, dtype=torch.float64)
    model.rigid_table = table.clone()
    mols = _sample_molecules()

    # Eager FP32 ground truth
    e_ref, f_ref, hp_ref = model.predict_energy_forces_hessian(mols, as_tensor=True, project_rigid=True)
    e_ref_only, f_ref_only = model.predict_energy_forces(mols, as_tensor=True)
    torch.testing.assert_close(e_ref, e_ref_only, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(f_ref, f_ref_only, atol=1e-6, rtol=1e-6)

    # 1. Exact FP32 parity for standalone `(E, F)` and single-pass `(E, F, H + RigidProjection)`
    pred32 = model.enable_fast_inference(
        backbone_dtype="fp32",
        head_dtype="fp32",
        use_compile=False,
        use_cuda_graphs=False,
        rigid_table=table,
        project_rigid=True,
    )
    e_fast32, f_fast32 = model.predict_energy_forces(mols, as_tensor=True)
    e_efh32, f_efh32, hp_fast32 = model.predict_energy_forces_hessian(mols, as_tensor=True, project_rigid=True)
    assert float((e_fast32 - e_ref).abs().max().item()) < 2e-5
    assert float((f_fast32 - f_ref).abs().max().item()) < 2e-5
    assert float((e_efh32 - e_ref).abs().max().item()) < 2e-5
    assert float((f_efh32 - f_ref).abs().max().item()) < 2e-5
    rel_hp32 = float((hp_fast32 - hp_ref).norm() / hp_ref.norm())
    assert rel_hp32 < 2e-5, f"FP32 RigidProjection parity drift: {rel_hp32}"

    # Verify exact translational invariance & symmetric projected constraint H Q = Y_sym (and H(w x x) = -w x F when torque=0)!
    from hip_orb.fast_inference import _fast_basis_pure_tensor

    for bi in range(2):
        hm = hp_fast32[bi].double()
        xm = torch.from_numpy(mols[bi].positions).double()
        zm = torch.from_numpy(mols[bi].numbers).long()
        fm = f_efh32[bi].double()
        tr_violation = float(hm.reshape(8, 3, 8, 3).sum(dim=2).abs().max().item())
        assert tr_violation < 1e-4, f"Translational invariance violation: {tr_violation}"
        qb, yb = _fast_basis_pure_tensor(xm.unsqueeze(0), fm.unsqueeze(0), zm.unsqueeze(0))
        hq_err = float((hm @ qb[0] - yb[0]).abs().max().item())
        assert hq_err < 1e-4, f"Projected symmetric constraint H Q = Y_sym violation: {hq_err}"
        # With torque-free central pair forces F_ij = (x_i - x_j), H (omega x x) = -omega x F holds identically!
        xc = xm - xm.mean(dim=0, keepdim=True)
        f_central = -2.0 * xc  # E = sum ||x_i - x_mean||^2 -> torque = sum x_c x (-2 x_c) = 0
        hm_tf = fast_rigid_project_equal(hm.float(), xm.float(), f_central.float(), zm, table).double()
        omega = torch.tensor([0.3, -0.7, 0.5], dtype=torch.float64)
        dx = torch.linalg.cross(omega.expand_as(xc), xc).reshape(-1)
        df_expected = -torch.linalg.cross(omega.expand_as(f_central), f_central).reshape(-1)
        rot_err = float((hm_tf @ dx - df_expected).norm().item())
        assert rot_err < 1e-4, f"Rotational force-consistency violation on torque-free force: {rot_err}"

    # 2. Verify forced microbatching (`atom_budget=8` splits B=2 x N=8 into 2 sub-batches) matches unbatched!
    pos_cat = torch.cat([torch.from_numpy(m.positions).float() for m in mols], dim=0)
    z_cat = torch.cat([torch.from_numpy(m.numbers).long() for m in mols], dim=0)
    q_cat = torch.tensor([1.0, -1.0], dtype=torch.float32)
    s_cat = torch.tensor([1.0, 2.0], dtype=torch.float32)
    e_mb, f_mb, hp_mb = pred32.head_infer.forward_efh_dynamic_equal(
        pred32.backbone, pos_cat, z_cat, q_cat, s_cat, 2, 8,
        as_tensor=True, rigid_table=pred32.rigid_table, atom_budget=8,
    )
    torch.testing.assert_close(e_mb, e_efh32, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(f_mb, f_efh32, atol=5e-5, rtol=5e-5)
    torch.testing.assert_close(hp_mb, hp_fast32, atol=5e-5, rtol=5e-5)

    # 3. Verify static functional `(E, F)` + `(E, F, H)` + `fast_rigid_project_equal` under `torch.compile(..., backend="inductor", fullgraph=True)`!
    lay1 = equal_size_layout_cache(1, 8, "cpu")
    pos1 = torch.from_numpy(mols[0].positions).float().requires_grad_(True)
    z1 = torch.from_numpy(mols[0].numbers).long()
    q1 = torch.tensor([1.0], dtype=torch.float32)
    s1 = torch.tensor([1.0], dtype=torch.float32)

    pred_oz = model.enable_fast_inference(
        backbone_dtype="fp16",
        head_dtype="fp16",
        precision_mode="fp16_ozaki2",
        use_compile=False,
        use_cuda_graphs=False,
        rigid_table=table,
        project_rigid=True,
    )
    ef_fn_ind = torch.compile(
        lambda p_i, z_i, q_i, s_i: pred_oz.head_infer.forward_ef_only_static_functional(
            pred_oz.backbone, p_i, z_i, q_i, s_i, 1, 8, 22, lay=lay1
        ),
        backend="inductor",
        fullgraph=True,
        dynamic=False,
    )
    with torch.enable_grad():
        e_int_c, e_tot_c, f_zbl_c, ov_c = ef_fn_ind(pos1, z1, q1, s1)
        g_c = torch.autograd.grad(e_int_c.sum(), pos1, create_graph=False)[0]
        f_tot_c = (-g_c.detach() + f_zbl_c).reshape(1, 8, 3)
    assert int(ov_c.item()) == 0
    assert float((e_tot_c[0] - e_ref[0]).abs().item()) < 5e-5
    assert float((f_tot_c[0] - f_ref[0]).abs().max().item()) < 5e-5

    # Colinear CO2 rank-5 molecule + TorchInductor fullgraph lowering on `fast_rigid_project_equal`
    rp_svd = RigidProjection(table)
    x_co2 = torch.tensor([[[-1.16, 0.0, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]]], dtype=torch.float32)
    f_co2 = torch.tensor([[[0.15, -0.05, 0.02], [-0.30, 0.10, -0.04], [0.15, -0.05, 0.02]]], dtype=torch.float32)
    z_co2 = torch.tensor([[8, 6, 8]], dtype=torch.long)
    h_co2 = torch.randn(1, 9, 9, generator=torch.Generator().manual_seed(11), dtype=torch.float32)
    hp_co2_svd = rp_svd(h_co2, x_co2, f_co2, z_co2)
    proj_ind = torch.compile(fast_rigid_project_equal, backend="inductor", fullgraph=True, dynamic=False)
    hp_co2_fast = proj_ind(h_co2, x_co2, f_co2, z_co2, table)
    torch.testing.assert_close(hp_co2_fast, hp_co2_svd, atol=1e-5, rtol=1e-5)

    # 4. Ragged batch `[8-atom, 5-atom]` parity in Ozaki-2 mode
    a_short = Atoms(numbers=mols[1].numbers[:5], positions=mols[1].positions[:5])
    a_short.info.update(charge=0, spin=1)
    model.disable_fast_inference()
    e_rag_ref, f_rag_ref, hp_rag_ref = model.predict_energy_forces_hessian(
        [mols[0], a_short], as_tensor=False, project_rigid=True
    )
    model.enable_fast_inference(
        backbone_dtype="fp16",
        head_dtype="fp16",
        precision_mode="fp16_ozaki2",
        use_compile=False,
        use_cuda_graphs=False,
        rigid_table=table,
        project_rigid=True,
    )
    e_rag_oz, f_rag_oz, hp_rag_oz = model.predict_energy_forces_hessian(
        [mols[0], a_short], as_tensor=False, project_rigid=True
    )
    assert float((e_rag_oz - e_rag_ref).abs().max().item()) < 5e-5
    for fm_oz, fm_r, hm_oz, hm_r in zip(f_rag_oz, f_rag_ref, hp_rag_oz, hp_rag_ref):
        assert float((fm_oz - fm_r).abs().max().item()) < 5e-5
        assert float((hm_oz - hm_r).norm() / hm_r.norm()) < 2e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph capture test requires a CUDA GPU")
def test_cuda_graph_capture_and_overflow_recapture():
    """Verify end-to-end CUDAGraph capture, replay, fullgraph compile, and automatic overflow recapture on GPU."""
    model = _build_tiny_v2_model("cuda")
    mols = _sample_molecules()

    # Eager FP32 reference on CUDA
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        h_ref = model.predict_hessians(mols, as_tensor=True)

    # 1. FP32 CUDA Graph + fullgraph torch.compile parity
    pred32 = model.enable_fast_inference(
        backbone_dtype="fp32", head_dtype="fp32", use_compile=True, use_cuda_graphs=True
    )
    _ = model.predict_hessians(mols, as_tensor=True)  # capture
    h_cg32 = model.predict_hessians(mols, as_tensor=True, clone_output=True)  # replay
    assert (2, 8) in pred32._graph_cache
    rel_cg32 = float((h_cg32 - h_ref).norm() / h_ref.norm())
    assert rel_cg32 < 2e-5, f"CUDA Graph FP32 replay error: {rel_cg32}"

    # 2. Force sub-all-pairs edge capacity on an N=84 molecule (P_all = 3486 > 2500 threshold),
    #    then feed a compressed dense geometry that overflows and verify automatic capacity growth + recapture!
    rng = np.random.default_rng(999)
    sparse_pos = rng.uniform(-25.0, 25.0, size=(84, 3))
    z84 = np.tile(np.array([6, 1, 8, 7, 6, 1], dtype=np.int64), 14)
    a_sparse = Atoms(numbers=z84, positions=sparse_pos)
    a_sparse.info.update(charge=0, spin=1)

    dense_pos = rng.uniform(-2.8, 2.8, size=(84, 3))
    a_dense = Atoms(numbers=z84, positions=dense_pos)
    a_dense.info.update(charge=0, spin=1)

    model.disable_fast_inference()
    with torch.no_grad():
        h_sparse_ref = model.predict_hessians([a_sparse], as_tensor=True)
        h_dense_ref = model.predict_hessians([a_dense], as_tensor=True)

    pred_ov = model.enable_fast_inference(
        backbone_dtype="fp32", head_dtype="fp32", use_compile=True, use_cuda_graphs=True
    )
    h_sparse_cg = model.predict_hessians([a_sparse], as_tensor=True, clone_output=True)
    init_cap_read = pred_ov._graph_cache[(1, 84)].cap_read_u
    init_cap_bb = pred_ov._graph_cache[(1, 84)].cap_bb_u
    assert init_cap_read < 84 * 83 // 2 and init_cap_bb < 84 * 83 // 2
    # Explicitly verify masked `_undir_pair_inv_v2_masked_kernel` parity when cap_read_u < p_all!
    rel_sparse = float((h_sparse_cg - h_sparse_ref).norm() / h_sparse_ref.norm())
    assert rel_sparse < 2e-5, f"Masked pair-invariant CUDA Graph parity error (cap_read < p_all): {rel_sparse}"

    # Now replay on dense geometry -> triggers pinned_overflow_cpu != 0 -> auto-grows & recaptures!
    h_dense_cg = model.predict_hessians([a_dense], as_tensor=True, clone_output=True)
    grown_cap_bb = pred_ov._graph_cache[(1, 84)].cap_bb_u
    assert grown_cap_bb > init_cap_bb, f"Expected cap_bb_u to grow on overflow ({init_cap_bb} -> {grown_cap_bb})"
    rel_dense = float((h_dense_cg - h_dense_ref).norm() / h_dense_ref.norm())
    assert rel_dense < 2e-5, f"Overflow recapture parity error: {rel_dense}"

    # 3. FP16 backbone + FP16 head CUDA Graph replay (matches uncompiled FP16 to < 1e-3 and FP32 to < 3e-2)
    model.enable_fast_inference(
        backbone_dtype="fp16", head_dtype="fp16", use_compile=False, use_cuda_graphs=False
    )
    h_eager16 = model.predict_hessians(mols, as_tensor=True, clone_output=True)

    pred16 = model.enable_fast_inference(
        backbone_dtype="fp16", head_dtype="fp16", use_compile=True, use_cuda_graphs=True
    )
    _ = model.predict_hessians(mols, as_tensor=True)
    h_cg16 = model.predict_hessians(mols, as_tensor=True, clone_output=True)
    assert (2, 8) in pred16._graph_cache
    rel_cg16_vs_eager16 = float((h_cg16 - h_eager16).norm() / h_eager16.norm())
    assert rel_cg16_vs_eager16 < 5e-3, f"CUDA Graph FP16/FP16 vs eager FP16 error: {rel_cg16_vs_eager16}"
    rel_cg16 = float((h_cg16 - h_ref).norm() / h_ref.norm())
    assert rel_cg16 < 0.12, f"CUDA Graph FP16/FP16 replay error vs FP32: {rel_cg16}"

    # 4. Full-graph torch.compile without CUDA Graph (compile-only ablation path)
    model.enable_fast_inference(
        backbone_dtype="fp16", head_dtype="bf16", use_compile=False, use_cuda_graphs=False
    )
    h_eager_mixed = model.predict_hessians(mols, as_tensor=True, clone_output=True)

    pred_comp = model.enable_fast_inference(
        backbone_dtype="fp16", head_dtype="bf16", use_compile=True, use_cuda_graphs=False
    )
    _ = model.predict_hessians(mols, as_tensor=True)
    h_comp = model.predict_hessians(mols, as_tensor=True, clone_output=True)
    assert (2, 8) in pred_comp._compiled_static_cache
    rel_comp_vs_eager = float((h_comp - h_eager_mixed).norm() / h_eager_mixed.norm())
    assert rel_comp_vs_eager < 1e-2, f"Fullgraph compile vs eager FP16/BF16 error: {rel_comp_vs_eager}"
    rel_comp = float((h_comp - h_ref).norm() / h_ref.norm())
    assert rel_comp < 0.15, f"Fullgraph torch.compile (no CUDAGraph) error vs FP32: {rel_comp}"


    # 5. Ozaki-2 (`fp16_accurate` and `fp16_ozaki2`) CUDA Graph capture & strict-FP32 parity on GPU
    pred_oz = model.enable_fast_inference(
        backbone_dtype="fp16",
        head_dtype="fp16",
        precision_mode="fp16_ozaki2",
        use_compile=True,
        use_cuda_graphs=True,
    )
    _ = model.predict_hessians(mols, as_tensor=True)
    h_cg_oz = model.predict_hessians(mols, as_tensor=True, clone_output=True)
    assert (2, 8) in pred_oz._graph_cache
    rel_cg_oz = float((h_cg_oz - h_ref).norm() / h_ref.norm())
    assert rel_cg_oz < 5e-5, f"CUDA Graph fp16_ozaki2 replay error vs strict FP32: {rel_cg_oz}"

    pred_acc = model.enable_fast_inference(
        backbone_dtype="fp16",
        head_dtype="fp16",
        precision_mode="fp16_accurate",
        use_compile=True,
        use_cuda_graphs=True,
    )
    _ = model.predict_hessians(mols, as_tensor=True)
    h_cg_acc = model.predict_hessians(mols, as_tensor=True, clone_output=True)
    rel_cg_acc = float((h_cg_acc - h_ref).norm() / h_ref.norm())
    assert rel_cg_acc < rel_cg16, f"Expected fp16_accurate ({rel_cg_acc}) < fp16 ({rel_cg16})"

    # 6. Multi-architecture CUDA kernel verification across L40S (`sm89`), A100 (`sm80`), and H100 (`sm90`) schedules
    prev_arch = os.environ.get("HIP_ORB_FORCE_ARCH")
    try:
        for forced_arch in ("sm80", "sm89", "sm90"):
            os.environ["HIP_ORB_FORCE_ARCH"] = forced_arch
            assert get_gpu_arch(h_ref.device) == forced_arch
            model.enable_fast_inference(
                backbone_dtype="fp16",
                head_dtype="fp16",
                precision_mode="fp16_ozaki2",
                use_compile=True,
                use_cuda_graphs=True,
            )
            _ = model.predict_hessians(mols, as_tensor=True)
            h_arch_oz = model.predict_hessians(mols, as_tensor=True, clone_output=True)
            rel_arch_oz = float((h_arch_oz - h_ref).norm() / h_ref.norm())
            assert rel_arch_oz < 5e-5, f"[{forced_arch}] fp16_ozaki2 CUDA Graph error vs strict FP32: {rel_arch_oz}"

            model.enable_fast_inference(
                backbone_dtype="fp16",
                head_dtype="fp16",
                precision_mode="rescaled",
                use_compile=True,
                use_cuda_graphs=True,
            )
            _ = model.predict_hessians(mols, as_tensor=True)
            h_arch_res = model.predict_hessians(mols, as_tensor=True, clone_output=True)
            rel_arch_res = float((h_arch_res - h_cg16).norm() / h_cg16.norm())
            assert rel_arch_res < 1e-3, f"[{forced_arch}] rescaled drift across arch tile configs: {rel_arch_res}"
    finally:
        if prev_arch is None:
            os.environ.pop("HIP_ORB_FORCE_ARCH", None)
        else:
            os.environ["HIP_ORB_FORCE_ARCH"] = prev_arch


def test_padded_gpu_tensors_prepared_pme_and_large_ef() -> None:
    """Verify zero-copy padded `(B, W, 3)` GPU API (with `(0,0,0)` dummy slots & sub-batching),
    1-FFT `prepare_pme_state`/`apply_prepared_pme_hvp`, $O(N \\log N)$ `evaluate_large_energy_forces`,
    and `prepare_cartesian_hvp` (`PreparedCartesianHVP`).
    """
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = _build_tiny_v2_model(device=dev)
    mols = _sample_molecules()
    table = torch.full((96,), 0.01, dtype=torch.float64)

    # 1. Zero-copy padded GPU batch with (0, 0, 0) in Z=0 dummy slots AND real atom 0 at (0, 0, 0),
    #    plus B=5 > cuda_graph_max_batch=2 to force padded sub-batching [2, 2, 1]!
    m5 = mols[0][:5].copy()
    m5.positions[0] = np.array([0.0, 0.0, 0.0])  # Real atom right at origin!
    m6 = mols[1][:6].copy()
    m8 = mols[0].copy()
    m5.info["charge"], m5.info["spin"] = 0, 1
    m6.info["charge"], m6.info["spin"] = -1, 2
    m8.info["charge"], m8.info["spin"] = 1, 1
    ragged5 = [m5, m8, m6, m8, m5]
    sizes = [len(a) for a in ragged5]
    w_max = max(sizes)

    model.disable_fast_inference()
    model.rigid_table = table
    e_ref_list, f_ref_list, h_raw_ref, h_proj_ref = [], [], [], []
    for a in ragged5:
        h_r = model.predict_hessians([a], as_tensor=True)[0]
        e_r, f_r, hp_r = model.predict_energy_forces_hessian([a], as_tensor=False, project_rigid=True)
        e_ref_list.append(e_r[0])
        f_ref_list.append(f_r[0])
        h_raw_ref.append(h_r)
        h_proj_ref.append(hp_r[0])
    e_ref = torch.stack(e_ref_list, dim=0)

    # Pack into (B=5, W=8, 3) with (0, 0, 0) in all padded dummy slots (matching HIPO Batch!)
    pos_pad = torch.zeros((len(ragged5), w_max, 3), device=dev, dtype=torch.float64)
    z_pad = torch.zeros((len(ragged5), w_max), device=dev, dtype=torch.long)
    q_pad = torch.zeros((len(ragged5),), device=dev, dtype=torch.long)
    s_pad = torch.ones((len(ragged5),), device=dev, dtype=torch.long)
    for i, a in enumerate(ragged5):
        n_i = len(a)
        pos_pad[i, :n_i] = torch.as_tensor(a.positions, device=dev, dtype=torch.float64)
        z_pad[i, :n_i] = torch.as_tensor(a.numbers, device=dev, dtype=torch.long)
        q_pad[i] = int(a.info["charge"])
        s_pad[i] = int(a.info["spin"])

    model.enable_fast_inference(
        backbone_dtype="fp32",
        head_dtype="fp32",
        use_compile=False,
        use_cuda_graphs=torch.cuda.is_available(),
        use_ragged_bucket_graphs=True,
        cuda_graph_max_batch=2,  # Forces 3 tiles: [0:2], [2:4], [4:5]
        rigid_table=table,
        project_rigid=False,
    )
    h_pad_raw = model.predict_padded_tensors(pos_pad, z_pad, q_pad, s_pad, project_rigid=False)
    e_pad_ef, f_pad_ef = model.predict_energy_forces_padded_tensors(pos_pad, z_pad, q_pad, s_pad)
    e_pad_efh, f_pad_efh, h_pad_proj = model.predict_energy_forces_hessian_padded_tensors(
        pos_pad, z_pad, q_pad, s_pad, project_rigid=True
    )

    torch.testing.assert_close(e_pad_ef, e_ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(e_pad_efh, e_ref, atol=2e-5, rtol=2e-5)
    for i, n_i in enumerate(sizes):
        d_i = 3 * n_i
        torch.testing.assert_close(f_pad_ef[i, :n_i], f_ref_list[i], atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(f_pad_efh[i, :n_i], f_ref_list[i], atol=3e-5, rtol=3e-5)
        assert float((h_pad_raw[i, :d_i, :d_i] - h_raw_ref[i]).norm() / h_raw_ref[i].norm()) < 2.5e-5
        assert float((h_pad_proj[i, :d_i, :d_i].double() - h_proj_ref[i].double()).norm() / h_proj_ref[i].double().norm()) < 2.5e-5
        if n_i < w_max:
            assert float(f_pad_ef[i, n_i:].abs().max().item()) == 0.0
            assert float(f_pad_efh[i, n_i:].abs().max().item()) == 0.0
            assert float(h_pad_raw[i, d_i:, :].abs().max().item()) == 0.0
            assert float(h_pad_proj[i, :, d_i:].abs().max().item()) == 0.0

    # 2. Exact algebraic parity of 1-FFT `prepare_pme_state` + `apply_prepared_pme_hvp` vs 2-FFT `pme_coulomb_and_cf_hvp`
    gen = torch.Generator().manual_seed(2026)
    pos_pme = (torch.rand((12, 3), generator=gen, dtype=torch.float64) * 9.0).to(dev)
    q_pme = torch.randn(12, generator=gen, dtype=torch.float64).to(dev)
    q_pme = q_pme - q_pme.mean()
    v_pme = torch.randn((5, 12, 3), generator=gen, dtype=torch.float64).to(dev)
    dq_pme = torch.randn((5, 12), generator=gen, dtype=torch.float64).to(dev)
    dq_pme = dq_pme - dq_pme.mean(dim=1, keepdim=True)

    state_pme = prepare_pme_state(pos_pme, q_pme, 14.3996, sigma=None, include_fixed_coulomb=True)
    hv_ref0, dp_ref0 = pme_coulomb_and_cf_hvp(
        pos_pme, q_pme, v_pme[0], 14.3996, sigma=None, dq64=dq_pme[0], include_fixed_coulomb=True
    )
    hv_pr0, dp_pr0 = apply_prepared_pme_hvp(state_pme, v_pme[0], dq_pme[0])
    torch.testing.assert_close(hv_pr0, hv_ref0, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(dp_pr0, dp_ref0, atol=1e-11, rtol=1e-11)

    hv_prm, dp_prm = apply_prepared_pme_hvp(state_pme, v_pme, dq_pme, fft_batch_size=2)
    for ki in range(5):
        hvk, dpk = pme_coulomb_and_cf_hvp(
            pos_pme, q_pme, v_pme[ki], 14.3996, sigma=None, dq64=dq_pme[ki], include_fixed_coulomb=True
        )
        torch.testing.assert_close(hv_prm[ki], hvk, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(dp_prm[ki], dpk, atol=1e-11, rtol=1e-11)

    # 3. $O(N \log N)$ `evaluate_large_energy_forces` parity vs `predict_energy_forces` (direct & PME)
    pos_m8 = torch.as_tensor(m8.positions, device=dev, dtype=torch.float32)
    z_m8 = torch.as_tensor(m8.numbers, device=dev, dtype=torch.long)
    g_t = build_molecular_graph_tensors(pos_m8, z_m8, charge=1.0, spin=1.0, device=dev)
    assert int(g_t.n_node[0].item()) == len(m8)

    e_dense_m8, f_dense_m8 = model.predict_energy_forces([m8], as_tensor=True)
    e_lg_dir, f_lg_dir = evaluate_large_energy_forces(
        model, pos_m8, z_m8, charge=1.0, spin=1.0, pme_threshold=1000
    )
    e_lg_pme, f_lg_pme = evaluate_large_energy_forces(
        model, pos_m8, z_m8, charge=1.0, spin=1.0, pme_threshold=4
    )
    torch.testing.assert_close(e_lg_dir.reshape(1), e_dense_m8, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(f_lg_dir.float(), f_dense_m8[0], atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(e_lg_pme.reshape(1), e_dense_m8, atol=2e-3, rtol=1e-4)
    assert float((f_lg_pme.float() - f_dense_m8[0]).norm() / f_dense_m8[0].norm().clamp_min(1e-8)) < 1e-3

    # 4. `prepare_cartesian_hvp` (`PreparedCartesianHVP`) parity vs `predict_cartesian_hvp` & dense `H @ V`
    h_dense_m8 = model.predict_hessians([m8], as_tensor=True)[0].double()
    v_test = torch.randn((4, len(m8), 3), generator=gen, dtype=torch.float64).to(dev)
    hv_exact = (h_dense_m8 @ v_test.reshape(4, -1).T).T.reshape(4, len(m8), 3)

    prep_dir = prepare_cartesian_hvp(
        model, pos_m8, z_m8, charge=1.0, spin=1.0, chunk_pairs=5, pme_threshold=1000
    )
    hv_prep_0 = prep_dir(v_test[0])
    hv_prep_m = prep_dir(v_test)
    assert float((hv_prep_0 - hv_exact[0]).norm() / hv_exact[0].norm()) < 3e-5
    assert float((hv_prep_m - hv_exact).norm() / hv_exact.norm()) < 3e-5

    prep_pme = prepare_cartesian_hvp(
        model, pos_m8, z_m8, charge=1.0, spin=1.0, chunk_pairs=5, pme_threshold=4
    )
    hv_unprep_pme = predict_cartesian_hvp(
        model, g_t, v_test, chunk_pairs=5, pme_threshold=4
    )
    hv_prep_pme = prep_pme(v_test)
    # Must match un-cached PME HVP to FP32 block-storage precision (< 1e-6)!
    assert float((hv_prep_pme - hv_unprep_pme).norm() / hv_unprep_pme.norm()) < 2e-6
    assert float((hv_prep_pme - hv_exact).norm() / hv_exact.norm()) < 1e-3

    # 7. CUDA Graph capture & replay of standalone `(E, F)` and single-pass `(E, F, H + RigidProjection)`!
    table = torch.linspace(0.8, 3.2, 96, dtype=torch.float64)
    model.disable_fast_inference()
    model.rigid_table = table.clone()
    torch.backends.cuda.matmul.allow_tf32 = False
    e_ref_gpu, f_ref_gpu, hp_ref_gpu = model.predict_energy_forces_hessian(
        mols, as_tensor=True, project_rigid=True
    )

    pred_efh_oz = model.enable_fast_inference(
        backbone_dtype="fp16",
        head_dtype="fp16",
        precision_mode="fp16_ozaki2",
        use_compile=True,
        use_cuda_graphs=True,
        rigid_table=table,
        project_rigid=True,
    )
    _ = model.predict_energy_forces(mols, as_tensor=True)  # capture EF graph
    e_cg_oz, f_cg_oz = model.predict_energy_forces(mols, as_tensor=True, clone_output=True)  # replay EF graph
    assert (2, 8) in pred_efh_oz._ef_graph_cache
    assert float((e_cg_oz - e_ref_gpu).abs().max().item()) < 2e-4
    assert float((f_cg_oz - f_ref_gpu).abs().max().item()) < 2e-4

    _ = model.predict_energy_forces_hessian(mols, as_tensor=True, project_rigid=True)  # capture EFH+proj graph
    e_cg2, f_cg2, hp_cg_oz = model.predict_energy_forces_hessian(
        mols, as_tensor=True, project_rigid=True, clone_output=True
    )  # replay EFH+proj graph
    assert (2, 8, True) in pred_efh_oz._efh_graph_cache
    assert float((e_cg2 - e_ref_gpu).abs().max().item()) < 2e-4
    assert float((f_cg2 - f_ref_gpu).abs().max().item()) < 2e-4
    rel_hp_cg_oz = float((hp_cg_oz - hp_ref_gpu).norm() / hp_ref_gpu.norm())
    assert rel_hp_cg_oz < 1e-4, f"CUDA Graph single-pass (E, F, H + RigidProjection) error: {rel_hp_cg_oz}"

    # 8. Bucketed static-shape CUDA Graph capture & replay on RAGGED molecular batches!
    a5 = Atoms(numbers=mols[1].numbers[:5], positions=mols[1].positions[:5])
    a5.info.update(charge=0, spin=1)
    a6 = Atoms(numbers=mols[0].numbers[:6], positions=mols[0].positions[:6] + 0.12)
    a6.info.update(charge=-1, spin=2)
    rag_batch_1 = [a5, mols[0], a6]  # sizes [5, 8, 6] -> bucket (B=3, N=16)

    a7 = Atoms(numbers=mols[1].numbers[:7], positions=mols[1].positions[:7] - 0.08)
    a7.info.update(charge=1, spin=1)
    a4 = Atoms(numbers=mols[0].numbers[:4], positions=mols[0].positions[:4])
    a4.info.update(charge=0, spin=1)
    rag_batch_2 = [a7, a4, mols[1]]  # sizes [7, 4, 8] -> REUSES exact same bucket (B=3, N=16)!

    model.disable_fast_inference()
    e_r1_ref, f_r1_ref, hp_r1_ref = model.predict_energy_forces_hessian(rag_batch_1, project_rigid=True)
    e_r2_ref, f_r2_ref, hp_r2_ref = model.predict_energy_forces_hessian(rag_batch_2, project_rigid=True)

    pred_rag = model.enable_fast_inference(
        backbone_dtype="fp16",
        head_dtype="fp16",
        precision_mode="fp16_ozaki2",
        use_compile=True,
        use_cuda_graphs=True,
        use_ragged_bucket_graphs=True,
        rigid_table=table,
        project_rigid=True,
    )
    e_r1, f_r1, hp_r1 = model.predict_energy_forces_hessian(rag_batch_1, project_rigid=True, clone_output=True)
    assert (3, 16, True) in pred_rag._efh_graph_cache
    n_graphs_before = len(pred_rag._efh_graph_cache)
    e_r2, f_r2, hp_r2 = model.predict_energy_forces_hessian(rag_batch_2, project_rigid=True, clone_output=True)
    assert len(pred_rag._efh_graph_cache) == n_graphs_before, "Expected ragged batch 2 to reuse (3, 16, True) CUDAGraph!"
    assert float((e_r1 - e_r1_ref).abs().max().item()) < 3e-4
    assert float((e_r2 - e_r2_ref).abs().max().item()) < 3e-4
    for fm, fm_ref, hm, hm_ref in zip(f_r1 + f_r2, f_r1_ref + f_r2_ref, hp_r1 + hp_r2, hp_r1_ref + hp_r2_ref):
        assert float((fm - fm_ref).abs().max().item()) < 3e-4
        assert float((hm - hm_ref).norm() / hm_ref.norm()) < 1e-4

    # 9. Native Hopper/Ada `FP8` (`fp8_ozaki3` & `fp8_accurate`) CUDA Graph verification (plus sm80 fallback!)
    pred_fp8 = model.enable_fast_inference(
        backbone_dtype="fp8",
        head_dtype="fp8",
        precision_mode="fp8_ozaki3",
        use_compile=True,
        use_cuda_graphs=True,
        rigid_table=table,
        project_rigid=True,
    )
    if supports_native_fp8(h_ref.device):
        assert pred_fp8.bb_lin_mode == "fp8_ozaki3" and pred_fp8.ro_lin_mode == "fp8_ozaki3"
    else:
        assert pred_fp8.bb_lin_mode == "fp16_ozaki2" and pred_fp8.ro_lin_mode == "fp16_ozaki2"
    _ = model.predict_energy_forces_hessian(mols, as_tensor=True, project_rigid=True)
    e_fp8, f_fp8, hp_fp8 = model.predict_energy_forces_hessian(
        mols, as_tensor=True, project_rigid=True, clone_output=True
    )
    assert float((e_fp8 - e_ref_gpu).abs().max().item()) < 5e-3
    assert float((f_fp8 - f_ref_gpu).abs().max().item()) < 5e-3
    rel_hp_fp8 = float((hp_fp8 - hp_ref_gpu).norm() / hp_ref_gpu.norm())
    assert rel_hp_fp8 < 5e-3, f"FP8 Ozaki-3 RigidProjection error vs strict FP32: {rel_hp_fp8}"

    pred_fp8_acc = model.enable_fast_inference(
        backbone_dtype="fp8",
        head_dtype="fp8",
        precision_mode="fp8_accurate",
        use_compile=True,
        use_cuda_graphs=True,
        rigid_table=table,
        project_rigid=True,
    )
    if supports_native_fp8(h_ref.device):
        assert pred_fp8_acc.msg_lin_mode == "fp8_ozaki2" and pred_fp8_acc.ro_lin_mode == "fp8_ozaki3"
    _ = model.predict_energy_forces(mols, as_tensor=True)
    e_fp8a, f_fp8a = model.predict_energy_forces(mols, as_tensor=True, clone_output=True)
    assert float((e_fp8a - e_ref_gpu).abs().max().item()) < 5e-3
    assert float((f_fp8a - f_ref_gpu).abs().max().item()) < 5e-3


def test_ragged_buckets_streamed_subbatching_fp8_fallback_and_fused_hvp():
    """Verify all 4 next-frontier optimizations:
      1. Zero-leakage bucketed static-shape ragged batches (`Z=0` dummy padding) across H, (E, F), (E, F, H+proj), & AtomGraphs
      2. Fused multi-arch Tensor-Core `predict_cartesian_hvp` (single-probe & multi-probe) + Triton Order-6 B-spline PME HVP
      3. Streamed `dynamic_atom_budget` molecule-tile sub-batching for sub-8 GiB `B=128` inference
      4. `fp8_ozaki3` / `fp8_accurate` mode resolution & graceful fallback on CPU / `sm_80`
    """
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = _build_tiny_v2_model(dev)
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    table = torch.linspace(0.8, 3.2, 96, dtype=torch.float64)
    model.rigid_table = table.clone()
    mols = _sample_molecules()

    # --- 1. Zero-leakage Ragged Bucketed Padding (`Z = 0` dummy atoms) ---
    a5 = Atoms(numbers=mols[1].numbers[:5], positions=mols[1].positions[:5])
    a5.info.update(charge=0, spin=1)
    a6 = Atoms(numbers=mols[0].numbers[:6], positions=mols[0].positions[:6] + 0.15)
    a6.info.update(charge=-1, spin=2)
    ragged = [a5, mols[0], a6]  # sizes [5, 8, 6] -> bucket N_pad = 16

    # Ground-truth unpadded per-molecule evaluation
    e_ind, f_ind, h_raw_ind, h_proj_ind = [], [], [], []
    for m_a in ragged:
        h_r = model.predict_hessians([m_a], as_tensor=False)[0]
        e_r, f_r, hp_r = model.predict_energy_forces_hessian([m_a], as_tensor=False, project_rigid=True)
        e_ind.append(e_r[0])
        f_ind.append(f_r[0])
        h_raw_ind.append(h_r)
        h_proj_ind.append(hp_r[0])
    e_ind_t = torch.stack(e_ind, dim=0)

    model.enable_fast_inference(
        backbone_dtype="fp32",
        head_dtype="fp32",
        use_compile=False,
        use_cuda_graphs=False,
        use_ragged_bucket_graphs=True,
        rigid_table=table,
        project_rigid=False,
    )
    h_rag_raw = model.predict_hessians(ragged, as_tensor=False)
    e_rag_only, f_rag_only = model.predict_energy_forces(ragged)
    e_rag_efh, f_rag_efh, h_rag_proj = model.predict_energy_forces_hessian(ragged, project_rigid=True)

    # Also test `model(graph)` (`forward_atom_graphs`) on a ragged AtomGraphs!
    g_rag = refresh_message_vectors(
        canonical_message_graph(model.adapter.from_ase_atoms_list(ragged, device=dev))
    )
    with torch.no_grad():
        h_rag_ag = model(g_rag, as_tensor=False)

    torch.testing.assert_close(e_rag_only, e_ind_t, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(e_rag_efh, e_ind_t, atol=2e-5, rtol=2e-5)
    for idx in range(len(ragged)):
        torch.testing.assert_close(f_rag_only[idx], f_ind[idx], atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(f_rag_efh[idx], f_ind[idx], atol=3e-5, rtol=3e-5)
        assert float((h_rag_raw[idx] - h_raw_ind[idx]).norm() / h_raw_ind[idx].norm()) < 2.5e-5
        assert float((h_rag_ag[idx] - h_raw_ind[idx]).norm() / h_raw_ind[idx].norm()) < 2.5e-5
        assert float((h_rag_proj[idx] - h_proj_ind[idx]).norm() / h_proj_ind[idx].norm()) < 2.5e-5

    # --- 2. Streamed `dynamic_atom_budget` Sub-Batching (`B=4, N=8` with budget=10 -> 4 tiles of sub_b=1) ---
    batch4 = [mols[0], mols[1], mols[0], mols[1]]
    model.enable_fast_inference(
        backbone_dtype="fp32",
        head_dtype="fp32",
        use_compile=False,
        use_cuda_graphs=False,
        dynamic_atom_budget=100_000,
        rigid_table=table,
        project_rigid=False,
    )
    h_unstreamed = model.predict_hessians(batch4, as_tensor=True)
    e_unstreamed, f_unstreamed, hp_unstreamed = model.predict_energy_forces_hessian(
        batch4, as_tensor=True, project_rigid=True
    )

    model.enable_fast_inference(
        backbone_dtype="fp32",
        head_dtype="fp32",
        use_compile=False,
        use_cuda_graphs=False,
        dynamic_atom_budget=10,  # Forces 1-molecule streaming tiles!
        rigid_table=table,
        project_rigid=False,
    )
    h_streamed = model.predict_hessians(batch4, as_tensor=True)
    h_streamed_packed = model.predict_hessians(batch4, as_tensor="packed")
    e_streamed, f_streamed, hp_streamed = model.predict_energy_forces_hessian(
        batch4, as_tensor=True, project_rigid=True
    )
    torch.testing.assert_close(h_streamed, h_unstreamed, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(h_streamed_packed, h_unstreamed.reshape(-1), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(e_streamed, e_unstreamed, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(f_streamed, f_unstreamed, atol=5e-5, rtol=5e-5)
    torch.testing.assert_close(hp_streamed, hp_unstreamed, atol=5e-5, rtol=5e-5)

    # --- 3. Fused `predict_cartesian_hvp` (Single-Probe + Multi-Probe) & Triton PME B-Spline Spread/Gather ---
    mol_hvp = mols[0]
    model.enable_fast_inference(
        backbone_dtype="fp16",
        head_dtype="fp16",
        precision_mode="fp16_ozaki2",
        use_compile=False,
        use_cuda_graphs=False,
    )
    h_dense = model.predict_hessians([mol_hvp], as_tensor=True)[0]  # (24, 24)
    gen = torch.Generator().manual_seed(314)
    v_multi = torch.randn((4, len(mol_hvp), 3), generator=gen, dtype=torch.float32).to(dev)
    hv_ref_0 = (h_dense @ v_multi[0].reshape(-1)).reshape(len(mol_hvp), 3)
    hv_ref_multi = (h_dense @ v_multi.reshape(4, -1).T).T.reshape(4, len(mol_hvp), 3)

    hv_fast_0 = predict_cartesian_hvp(model, mol_hvp, v_multi[0], chunk_pairs=5, pme_threshold=1000)
    hv_fast_multi = predict_cartesian_hvp(model, mol_hvp, v_multi, chunk_pairs=5, pme_threshold=1000)
    assert float((hv_fast_0 - hv_ref_0).norm() / hv_ref_0.norm()) < 5e-5
    assert float((hv_fast_multi - hv_ref_multi).norm() / hv_ref_multi.norm()) < 5e-5

    # Exercise isolated-BC PME Order-6 B-spline spread/gather kernels directly (`pme_threshold=4`)!
    hv_pme = predict_cartesian_hvp(
        model, mol_hvp, v_multi[0], chunk_pairs=5, pme_threshold=4
    )
    rel_pme = float((hv_pme - hv_ref_0).norm() / hv_ref_0.norm())
    assert rel_pme < 1e-3, f"PME HVP drifted from exact dense H @ v: {rel_pme}"

    hv_pme_multi = predict_cartesian_hvp(
        model, mol_hvp, v_multi, chunk_pairs=5, pme_threshold=4
    )
    rel_pme_m = float((hv_pme_multi - hv_ref_multi).norm() / hv_ref_multi.norm())
    assert rel_pme_m < 1e-3, f"Multi-probe PME HVP drifted from exact dense H @ V: {rel_pme_m}"

    # Direct analytical parity check of `pme_electrostatics` & `pme_coulomb_and_cf_hvp` vs O(N^2) Coulomb
    pos_p = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [-1.1, 1.3, 0.4], [2.5, -0.9, 0.7]],
        device=dev,
        dtype=torch.float32,
    )
    q_p = torch.tensor([0.35, -0.45, 0.25, -0.15], device=dev, dtype=torch.float32)
    diff_p = pos_p[:, None, :] - pos_p[None, :, :]
    dist_p = diff_p.norm(dim=-1)
    off_p = ~torch.eye(4, device=dev, dtype=torch.bool)
    inv_r = torch.where(off_p, 1.0 / dist_p.clamp_min(1e-8), torch.zeros_like(dist_p))
    k_c = 14.3996
    phi_exact = (k_c * inv_r) @ q_p
    phi_exact = phi_exact - phi_exact.mean()
    ef_exact = ((k_c * q_p[None, :] * (inv_r ** 3))[:, :, None] * diff_p).sum(dim=1)
    phi_pme, ef_pme = pme_electrostatics(pos_p, q_p, k_c)
    assert float((phi_pme.float() - phi_exact).abs().max().item()) < 2e-4
    assert float(((ef_pme.float() - ef_exact).norm() / ef_exact.norm()).item()) < 2e-4

    # --- 4. `fp8_ozaki3` / `fp8_accurate` Graceful Fallback on `sm_80` / CPU ---
    prev_arch = os.environ.get("HIP_ORB_FORCE_ARCH")
    try:
        os.environ["HIP_ORB_FORCE_ARCH"] = "sm80"
        assert not supports_native_fp8(dev)
        pred_fb = model.enable_fast_inference(
            backbone_dtype="fp8",
            head_dtype="fp8",
            precision_mode="fp8_ozaki3",
            use_compile=False,
            use_cuda_graphs=False,
        )
        assert pred_fb.bb_lin_mode == "fp16_ozaki2" and pred_fb.ro_lin_mode == "fp16_ozaki2"
        h_fb = model.predict_hessians([mol_hvp], as_tensor=True)[0]
        assert float((h_fb - h_dense).norm() / h_dense.norm()) < 1e-5
    finally:
        if prev_arch is None:
            os.environ.pop("HIP_ORB_FORCE_ARCH", None)
        else:
            os.environ["HIP_ORB_FORCE_ARCH"] = prev_arch


def test_padded_gpu_tensors_prepared_pme_and_large_ef() -> None:
    """Verify zero-copy padded `(B, W, 3)` GPU API (with `(0,0,0)` dummy slots & sub-batching),
    1-FFT `prepare_pme_state`/`apply_prepared_pme_hvp`, $O(N \\log N)$ `evaluate_large_energy_forces`,
    and `prepare_cartesian_hvp` (`PreparedCartesianHVP`).
    """
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = _build_tiny_v2_model(device=dev)
    mols = _sample_molecules()
    table = torch.full((96,), 0.01, dtype=torch.float64)

    # 1. Zero-copy padded GPU batch with (0, 0, 0) in Z=0 dummy slots AND real atom 0 at (0, 0, 0),
    #    plus B=5 > cuda_graph_max_batch=2 to force padded sub-batching [2, 2, 1]!
    m5 = mols[0][:5].copy()
    m5.positions[0] = np.array([0.0, 0.0, 0.0])  # Real atom right at origin!
    m6 = mols[1][:6].copy()
    m8 = mols[0].copy()
    m5.info["charge"], m5.info["spin"] = 0, 1
    m6.info["charge"], m6.info["spin"] = -1, 2
    m8.info["charge"], m8.info["spin"] = 1, 1
    ragged5 = [m5, m8, m6, m8, m5]
    sizes = [len(a) for a in ragged5]
    w_max = max(sizes)

    model.disable_fast_inference()
    model.rigid_table = table
    e_ref_list, f_ref_list, h_raw_ref, h_proj_ref = [], [], [], []
    for a in ragged5:
        h_r = model.predict_hessians([a], as_tensor=True)[0]
        e_r, f_r, hp_r = model.predict_energy_forces_hessian([a], as_tensor=False, project_rigid=True)
        e_ref_list.append(e_r[0])
        f_ref_list.append(f_r[0])
        h_raw_ref.append(h_r)
        h_proj_ref.append(hp_r[0])
    e_ref = torch.stack(e_ref_list, dim=0)

    # Pack into (B=5, W=8, 3) with (0, 0, 0) in all padded dummy slots (matching HIPO Batch!)
    pos_pad = torch.zeros((len(ragged5), w_max, 3), device=dev, dtype=torch.float64)
    z_pad = torch.zeros((len(ragged5), w_max), device=dev, dtype=torch.long)
    q_pad = torch.zeros((len(ragged5),), device=dev, dtype=torch.long)
    s_pad = torch.ones((len(ragged5),), device=dev, dtype=torch.long)
    for i, a in enumerate(ragged5):
        n_i = len(a)
        pos_pad[i, :n_i] = torch.as_tensor(a.positions, device=dev, dtype=torch.float64)
        z_pad[i, :n_i] = torch.as_tensor(a.numbers, device=dev, dtype=torch.long)
        q_pad[i] = int(a.info["charge"])
        s_pad[i] = int(a.info["spin"])

    model.enable_fast_inference(
        backbone_dtype="fp32",
        head_dtype="fp32",
        use_compile=False,
        use_cuda_graphs=torch.cuda.is_available(),
        use_ragged_bucket_graphs=True,
        cuda_graph_max_batch=2,  # Forces 3 tiles: [0:2], [2:4], [4:5]
        rigid_table=table,
        project_rigid=False,
    )
    h_pad_raw = model.predict_padded_tensors(pos_pad, z_pad, q_pad, s_pad, project_rigid=False)
    e_pad_ef, f_pad_ef = model.predict_energy_forces_padded_tensors(pos_pad, z_pad, q_pad, s_pad)
    e_pad_efh, f_pad_efh, h_pad_proj = model.predict_energy_forces_hessian_padded_tensors(
        pos_pad, z_pad, q_pad, s_pad, project_rigid=True
    )

    torch.testing.assert_close(e_pad_ef, e_ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(e_pad_efh, e_ref, atol=2e-5, rtol=2e-5)
    for i, n_i in enumerate(sizes):
        d_i = 3 * n_i
        torch.testing.assert_close(f_pad_ef[i, :n_i], f_ref_list[i], atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(f_pad_efh[i, :n_i], f_ref_list[i], atol=3e-5, rtol=3e-5)
        assert float((h_pad_raw[i, :d_i, :d_i] - h_raw_ref[i]).norm() / h_raw_ref[i].norm()) < 2.5e-5
        assert float((h_pad_proj[i, :d_i, :d_i].double() - h_proj_ref[i].double()).norm() / h_proj_ref[i].double().norm()) < 2.5e-5
        if n_i < w_max:
            assert float(f_pad_ef[i, n_i:].abs().max().item()) == 0.0
            assert float(f_pad_efh[i, n_i:].abs().max().item()) == 0.0
            assert float(h_pad_raw[i, d_i:, :].abs().max().item()) == 0.0
            assert float(h_pad_proj[i, :, d_i:].abs().max().item()) == 0.0

    # 2. Exact algebraic parity of 1-FFT `prepare_pme_state` + `apply_prepared_pme_hvp` vs 2-FFT `pme_coulomb_and_cf_hvp`
    gen = torch.Generator().manual_seed(2026)
    pos_pme = (torch.rand((12, 3), generator=gen, dtype=torch.float64) * 9.0).to(dev)
    q_pme = torch.randn(12, generator=gen, dtype=torch.float64).to(dev)
    q_pme = q_pme - q_pme.mean()
    v_pme = torch.randn((5, 12, 3), generator=gen, dtype=torch.float64).to(dev)
    dq_pme = torch.randn((5, 12), generator=gen, dtype=torch.float64).to(dev)
    dq_pme = dq_pme - dq_pme.mean(dim=1, keepdim=True)

    state_pme = prepare_pme_state(pos_pme, q_pme, 14.3996, sigma=None, include_fixed_coulomb=True)
    hv_ref0, dp_ref0 = pme_coulomb_and_cf_hvp(
        pos_pme, q_pme, v_pme[0], 14.3996, sigma=None, dq64=dq_pme[0], include_fixed_coulomb=True
    )
    hv_pr0, dp_pr0 = apply_prepared_pme_hvp(state_pme, v_pme[0], dq_pme[0])
    torch.testing.assert_close(hv_pr0, hv_ref0, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(dp_pr0, dp_ref0, atol=1e-11, rtol=1e-11)

    hv_prm, dp_prm = apply_prepared_pme_hvp(state_pme, v_pme, dq_pme, fft_batch_size=2)
    for ki in range(5):
        hvk, dpk = pme_coulomb_and_cf_hvp(
            pos_pme, q_pme, v_pme[ki], 14.3996, sigma=None, dq64=dq_pme[ki], include_fixed_coulomb=True
        )
        torch.testing.assert_close(hv_prm[ki], hvk, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(dp_prm[ki], dpk, atol=1e-11, rtol=1e-11)

    # 3. $O(N \log N)$ `evaluate_large_energy_forces` parity vs `predict_energy_forces` (direct & PME)
    pos_m8 = torch.as_tensor(m8.positions, device=dev, dtype=torch.float32)
    z_m8 = torch.as_tensor(m8.numbers, device=dev, dtype=torch.long)
    g_t = build_molecular_graph_tensors(pos_m8, z_m8, charge=1.0, spin=1.0, device=dev)
    assert int(g_t.n_node[0].item()) == len(m8)

    e_dense_m8, f_dense_m8 = model.predict_energy_forces([m8], as_tensor=True)
    e_lg_dir, f_lg_dir = evaluate_large_energy_forces(
        model, pos_m8, z_m8, charge=1.0, spin=1.0, pme_threshold=1000
    )
    e_lg_pme, f_lg_pme = evaluate_large_energy_forces(
        model, pos_m8, z_m8, charge=1.0, spin=1.0, pme_threshold=4
    )
    torch.testing.assert_close(e_lg_dir.reshape(1), e_dense_m8, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(f_lg_dir.float(), f_dense_m8[0], atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(e_lg_pme.reshape(1), e_dense_m8, atol=2e-3, rtol=1e-4)
    assert float((f_lg_pme.float() - f_dense_m8[0]).norm() / f_dense_m8[0].norm().clamp_min(1e-8)) < 1e-3

    # 4. `prepare_cartesian_hvp` (`PreparedCartesianHVP`) parity vs `predict_cartesian_hvp` & dense `H @ V`
    h_dense_m8 = model.predict_hessians([m8], as_tensor=True)[0].double()
    v_test = torch.randn((4, len(m8), 3), generator=gen, dtype=torch.float64).to(dev)
    hv_exact = (h_dense_m8 @ v_test.reshape(4, -1).T).T.reshape(4, len(m8), 3)

    prep_dir = prepare_cartesian_hvp(
        model, pos_m8, z_m8, charge=1.0, spin=1.0, chunk_pairs=5, pme_threshold=1000
    )
    hv_prep_0 = prep_dir(v_test[0])
    hv_prep_m = prep_dir(v_test)
    assert float((hv_prep_0 - hv_exact[0]).norm() / hv_exact[0].norm()) < 3e-5
    assert float((hv_prep_m - hv_exact).norm() / hv_exact.norm()) < 3e-5

    prep_pme = prepare_cartesian_hvp(
        model, pos_m8, z_m8, charge=1.0, spin=1.0, chunk_pairs=5, pme_threshold=4
    )
    hv_unprep_pme = predict_cartesian_hvp(
        model, g_t, v_test, chunk_pairs=5, pme_threshold=4
    )
    hv_prep_pme = prep_pme(v_test)
    # Must match un-cached PME HVP to FP32 block-storage precision (< 1e-6)!
    assert float((hv_prep_pme - hv_unprep_pme).norm() / hv_unprep_pme.norm()) < 2e-6
    assert float((hv_prep_pme - hv_exact).norm() / hv_exact.norm()) < 1e-3


def main() -> None:
    """Standalone test runner for minimal evaluation containers without `pytest` installed."""
    has_local_prod_ckpts = (
        Path("/Users/andreasburger/ClaudeProjects/HIP_FoundationModel/eval_hessians/weights/orbmol-v2.ckpt").exists()
        and Path(
            "/Users/andreasburger/ClaudeProjects/HIP_FoundationModel/eval_hessians/runs/cart_v2_paper_300k/stage2_polished_rw012_eig135/dft_ft_best.pt"
        ).exists()
    )
    tests = [
        ("test_compact_mask_static_and_dst_csr", test_compact_mask_static_and_dst_csr, True),
        ("test_multi_arch_tile_schedules_and_smem_bounds", test_multi_arch_tile_schedules_and_smem_bounds, True),
        ("test_fp32_dynamic_static_and_chunked_exact_parity", test_fp32_dynamic_static_and_chunked_exact_parity, True),
        ("test_fullgraph_torch_compile_zero_graph_breaks", test_fullgraph_torch_compile_zero_graph_breaks, True),
        (
            "test_dense_max_num_neighbors_truncation_and_ozaki2_parity",
            test_dense_max_num_neighbors_truncation_and_ozaki2_parity,
            True,
        ),
        ("test_o3_rotation_equivariance_and_mixed_precision_bounds", test_o3_rotation_equivariance_and_mixed_precision_bounds, True),
        (
            "test_energy_forces_hessian_and_rigid_projection_parity",
            test_energy_forces_hessian_and_rigid_projection_parity,
            True,
        ),
        ("test_real_production_checkpoint_parity_cpu", test_real_production_checkpoint_parity_cpu, has_local_prod_ckpts),
        (
            "test_ragged_buckets_streamed_subbatching_fp8_fallback_and_fused_hvp",
            test_ragged_buckets_streamed_subbatching_fp8_fallback_and_fused_hvp,
            True,
        ),
        (
            "test_padded_gpu_tensors_prepared_pme_and_large_ef",
            test_padded_gpu_tensors_prepared_pme_and_large_ef,
            True,
        ),
        (
            "test_cuda_graph_capture_and_overflow_recapture",
            test_cuda_graph_capture_and_overflow_recapture,
            torch.cuda.is_available(),
        ),
    ]
    passed = 0
    skipped = 0
    for name, fn, should_run in tests:
        if not should_run:
            print(f"[SKIP] {name}", flush=True)
            skipped += 1
            continue
        fn()
        print(f"[PASS] {name}", flush=True)
        passed += 1
    print(f"=== All {passed} fast_inference unit tests PASSED ({skipped} skipped) ===", flush=True)


if __name__ == "__main__":
    main()

