"""Comprehensive unit tests for HIP-Orb V3 physics upgrades:
1. Fast GPU mass-weighted Eckart congruence teacher & baseline projection (project_packed_blocks_eckart).
2. Structural Born-Huang torque-free & translation-free basis (born_huang_basis=True).
3. Strictly O(N) local bond charge-transfer + 2nd-order phi nabla^2 q + cell-list + B-spline PME HVP.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from hip_orb.block_layout import assemble, layout
from hip_orb.cartesian_tensor_head import CartesianTensorHIPHead
from hip_orb.chunked_hvp import (
    _electrostatics_chunked,
    _local_charge_flux_hvp_chunked,
    coulomb_hvp_chunked,
    predict_hvp,
)
from hip_orb.metrics import rotate_hessians
from hip_orb.packed_eq_training import _ASE_MASSES_FP64, _vib_basis_np, equivariant_packed_loss
from hip_orb.packed_training import atomic_mass_table, compact_indices
from hip_orb.pme_hvp import cell_list_radius_pairs, pme_coulomb_and_cf_hvp, pme_electrostatics
from hip_orb.v3_physics import (
    build_star_inertia_pinv,
    contract_q2_symmetric_blocks,
    local_charge_flux_adj,
    local_charge_flux_dq,
    project_packed_blocks_eckart,
)
from tests.hip.test_equivariant_head import _haar_rotation, _MockEqFeatures, _MockZBL


def _brute_radius_pairs(pos: torch.Tensor, cutoff: float) -> tuple[torch.Tensor, torch.Tensor]:
    n = pos.shape[0]
    i, j = torch.triu_indices(n, n, offset=1, device=pos.device)
    d2 = (pos[j].double() - pos[i].double()).square().sum(dim=-1)
    keep = d2 < (cutoff * cutoff)
    return i[keep].to(torch.int32), j[keep].to(torch.int32)


def _check_rigid_nullspace(h: torch.Tensor, pos: torch.Tensor, tol: float) -> None:
    n = pos.shape[0]
    h64 = h.double()
    pos64 = pos.double()
    scale = float(h64.abs().max().clamp_min(1.0).item())

    # Symmetry
    assert float((h64 - h64.T).abs().max().item()) / scale < tol

    # 3 rigid translations
    t_basis = torch.eye(3, dtype=torch.float64, device=h.device).repeat(n, 1)
    assert float((h64 @ t_basis).abs().max().item()) / scale < tol

    # 3 rigid rotations around arbitrary origin (since H t == 0, origin shift is also in nullspace!)
    eye3 = torch.eye(3, dtype=torch.float64, device=h.device)
    rot_vecs = torch.linalg.cross(eye3[:, None, :], pos64[None, :, :], dim=-1).reshape(3, 3 * n).T
    assert float((h64 @ rot_vecs).abs().max().item()) / scale < tol


def test_eckart_congruence_projection_preserves_vibrations_and_kills_rigid_leakage():
    """Verify project_packed_blocks_eckart across 3D, planar, linear (CO2), diatomic (N2), and monoatomic (Ar)."""
    gen = torch.Generator().manual_seed(17)
    pos_3d = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.32, 0.14, -0.09],
            [-1.25, 0.61, 0.23],
            [1.89, 1.05, 0.41],
            [-1.78, -0.42, 0.51],
            [0.12, -1.11, -0.35],
        ],
        dtype=torch.float64,
    )
    z_3d = torch.tensor([6, 8, 7, 1, 1, 1], dtype=torch.long)

    # Planar H2O in xy plane
    pos_planar = torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], dtype=torch.float64)
    z_planar = torch.tensor([8, 1, 1], dtype=torch.long)

    # Oblique linear CO2 along non-axis direction [1, 2, 3]
    axis = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    axis = axis / axis.norm()
    pos_linear = torch.stack([-1.16 * axis, 0.0 * axis, 1.16 * axis], dim=0) + torch.tensor([0.5, -0.3, 0.8])
    z_linear = torch.tensor([8, 6, 8], dtype=torch.long)

    # Diatomic N2
    pos_diatomic = torch.stack([-0.55 * axis, 0.55 * axis], dim=0)
    z_diatomic = torch.tensor([7, 7], dtype=torch.long)

    # Monoatomic Ar
    pos_mono = torch.tensor([[1.2, -0.7, 0.4]], dtype=torch.float64)
    z_mono = torch.tensor([18], dtype=torch.long)

    mols = [
        (pos_3d, z_3d, 12),
        (pos_planar, z_planar, 3),
        (pos_linear, z_linear, 4),
        (pos_diatomic, z_diatomic, 1),
        (pos_mono, z_mono, 0),
    ]
    sizes = [len(p) for p, _, _ in mols]
    pos_all = torch.cat([p for p, _, _ in mols], dim=0)
    z_all = torch.cat([z for _, z, _ in mols], dim=0)
    masses_all = torch.as_tensor(_ASE_MASSES_FP64[z_all.numpy()], dtype=torch.float64)
    ix = compact_indices(tuple(sizes), "cpu")

    # Build noisy non-conservative asymmetric teacher Hessians with large rigid leakage
    raw_dense_list = []
    pair_list = []
    diag_list = []
    for p, _, _ in mols:
        n = len(p)
        a = torch.randn((3 * n, 3 * n), generator=gen, dtype=torch.float64)
        # Deliberately asymmetric + strong rigid translation/rotation leakage
        h_noisy = a + 0.7 * a.T
        raw_dense_list.append(h_noisy)
        blks = h_noisy.reshape(n, 3, n, 3).permute(0, 2, 1, 3)
        d_idx = torch.arange(n)
        diag_list.append(blks[d_idx, d_idx])
        if n > 1:
            pi, pj = torch.triu_indices(n, n, offset=1)
            # Symmetrize off-diagonal pair representation 0.5*(H_ij + H_ji^T) for packed upper storage
            pair_list.append(0.5 * (blks[pi, pj] + blks[pj, pi].transpose(-1, -2)))

    raw_pairs = torch.cat(pair_list, dim=0)
    raw_diags = torch.cat(diag_list, dim=0)

    clean_pairs, clean_diags = project_packed_blocks_eckart(
        raw_pairs,
        raw_diags,
        pos_all,
        masses_all,
        ix["i"],
        ix["j"],
        ix["node_owner"],
        len(sizes),
    )
    clean_dense_list = assemble(layout(tuple(sizes), "cpu"), pos_all, sizes, clean_pairs, clean_diags, as_tensor=False)

    for (p, z, expected_nvib), h_raw, h_clean in zip(mols, raw_dense_list, clean_dense_list, strict=True):
        _check_rigid_nullspace(h_clean, p, tol=1e-13)
        basis, sm3 = _vib_basis_np(z.numpy(), p.numpy())
        assert basis.shape[1] == expected_nvib
        if expected_nvib > 0:
            h_sym = 0.5 * (h_raw.numpy() + h_raw.numpy().T)
            red_raw = basis.T @ (h_sym / np.outer(sm3, sm3)) @ basis
            red_clean = basis.T @ (h_clean.numpy() / np.outer(sm3, sm3)) @ basis
            np.testing.assert_allclose(red_clean, red_raw, atol=1e-12, rtol=1e-12)
            w_raw = np.linalg.eigvalsh(0.5 * (red_raw + red_raw.T))
            w_clean = np.linalg.eigvalsh(0.5 * (red_clean + red_clean.T))
            np.testing.assert_allclose(w_clean, w_raw, atol=1e-12, rtol=1e-12)

    # Also test equivariant_packed_loss(clean_teacher_eckart=True): when pred == clean target, loss & rot_loss == 0
    upper_chunks = []
    for h_raw in raw_dense_list:
        h_s = 0.5 * (h_raw + h_raw.T)
        r_idx, c_idx = torch.triu_indices(h_s.shape[0], h_s.shape[1], offset=0)
        upper_chunks.append(h_s[r_idx, c_idx].float())
    upper_all = torch.cat(upper_chunks, dim=0)
    loss_val, terms = equivariant_packed_loss(
        clean_pairs.float(),
        clean_diags.float(),
        upper_all,
        torch.eye(3, dtype=torch.float32),
        pos_all.float(),
        masses_all.float(),
        ix,
        len(sizes),
        loss_mode="composite",
        clean_teacher_eckart=True,
    )
    assert float(loss_val.item()) < 1e-6
    assert float(terms["rot_loss"]) < 1e-6


def test_local_charge_flux_and_q2_identities():
    """Verify O(N) local charge conservation, rotational invariance, transpose identity, and swap-odd Q2."""
    gen = torch.Generator().manual_seed(31)
    n, c = 7, 16
    pos = torch.randn((n, 3), generator=gen, dtype=torch.float64) * 1.5
    pi, pj = torch.triu_indices(n, n, offset=1)
    d = pos[pj] - pos[pi]
    r = d.norm(dim=-1)
    u = d / r.unsqueeze(-1)
    star_cutoff = 7.0
    cf_cutoff = 6.0

    star_geom, star_sub = build_star_inertia_pinv(pos, pi, pj, r, star_cutoff)
    cf_idx = torch.nonzero(r < cf_cutoff, as_tuple=False).reshape(-1)
    assert cf_idx.numel() > 0
    cf_i, cf_j = pi[cf_idx], pj[cf_idx]
    cf_in_star = torch.searchsorted(star_sub, cf_idx)

    q_ij = torch.randn((cf_i.numel(), 3), generator=gen, dtype=torch.float64)
    q_ji = torch.randn((cf_i.numel(), 3), generator=gen, dtype=torch.float64)

    # 1. Exact charge conservation sum_a dq_a == 0 for arbitrary displacements
    v_rand = torch.randn((n, 3, 5), generator=gen, dtype=torch.float64)
    dq = local_charge_flux_dq(v_rand, cf_i, cf_j, q_ij, q_ji, star_geom=star_geom, cf_in_star_idx=cf_in_star)
    torch.testing.assert_close(dq.sum(dim=0), torch.zeros(5, dtype=torch.float64), atol=1e-13, rtol=0)

    # 2. Exact rotational & translational invariance: J_q @ t == 0 and J_q @ (omega x pos) == 0
    eye3 = torch.eye(3, dtype=torch.float64)
    v_tr = eye3[None, :, :].expand(n, 3, 3)
    v_rot = torch.linalg.cross(eye3[None, :, :], pos[:, :, None], dim=1)  # (N, 3, 3)
    dq_tr = local_charge_flux_dq(v_tr, cf_i, cf_j, q_ij, q_ji, star_geom=star_geom, cf_in_star_idx=cf_in_star)
    dq_rot = local_charge_flux_dq(v_rot, cf_i, cf_j, q_ij, q_ji, star_geom=star_geom, cf_in_star_idx=cf_in_star)
    torch.testing.assert_close(dq_tr, torch.zeros_like(dq_tr), atol=1e-13, rtol=0)
    torch.testing.assert_close(dq_rot, torch.zeros_like(dq_rot), atol=1e-13, rtol=0)

    # 3. Exact adjoint identity <psi, J_q v> == <J_q^T psi, v>
    psi = torch.randn((n, 5), generator=gen, dtype=torch.float64)
    jt_psi = local_charge_flux_adj(psi, cf_i, cf_j, q_ij, q_ji, star_geom=star_geom, cf_in_star_idx=cf_in_star)
    lhs = (psi * dq).sum(dim=0)
    rhs = (jt_psi * v_rand).sum(dim=(0, 1))
    torch.testing.assert_close(lhs, rhs, atol=1e-12, rtol=1e-12)

    # 4. Swap-odd & O(3)-equivariant 2nd-order charge curvature Theta_{ij}
    hp = torch.randn((n, 12, c), generator=gen, dtype=torch.float32)
    raw_odd = torch.randn((cf_i.numel(), 2 + 5 * c), generator=gen, dtype=torch.float32)
    cf_u = u[cf_idx].float()
    theta_fwd = contract_q2_symmetric_blocks(hp, cf_i, cf_j, cf_u, raw_odd, scale=0.1)
    theta_rev = contract_q2_symmetric_blocks(hp, cf_j, cf_i, -cf_u, -raw_odd, scale=0.1)
    torch.testing.assert_close(theta_fwd, theta_fwd.transpose(-1, -2), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(theta_rev, -theta_fwd, atol=1e-6, rtol=1e-6)

    # Improper O(3) reflection equivariance of Theta_{ij}
    q_orth = _haar_rotation(41)
    q_orth[:, 2] *= -1.0  # det = -1
    x_mat = hp[:, :9, :].reshape(n, 3, 3, c)
    p_vec = hp[:, 9:12, :]
    x_rot = torch.einsum("ab,nbdc,ed->naec", q_orth, x_mat, q_orth).reshape(n, 9, c)
    p_rot = torch.einsum("ab,nbc->nac", q_orth, p_vec)
    hp_rot = torch.cat((x_rot, p_rot), dim=1)
    theta_rot = contract_q2_symmetric_blocks(hp_rot, cf_i, cf_j, cf_u @ q_orth.T, raw_odd, scale=0.1)
    torch.testing.assert_close(theta_rot, q_orth @ theta_fwd @ q_orth.T, atol=2e-5, rtol=2e-5)


def test_cartesian_v3_born_huang_nullspace_equivariance_buckets_and_grads():
    """Verify exact rotational+translational zero modes, O(3)/perm equivariance, >96 two-bucket split, and DDP grads."""
    torch.manual_seed(53)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head = CartesianTensorHIPHead(
        orb_latent_dim=16,
        channels=24,
        num_layers=2,
        msg_cutoff=6.5,
        readout_cutoff=10.5,
        charge_flux_cutoff=5.5,
        use_charge_flux=True,
        use_zbl=True,
        num_orb_layers=2,
        readout_hidden=48,
        readout_version=2,
        born_huang_basis=True,
        charge_response_v2=True,
        num_angular_channels=6,
    ).to(dev)
    # Activate all zero-initialized V3 outputs so every term contributes non-trivially!
    with torch.no_grad():
        head.pair_readout.out_sym.weight.normal_(0, 0.06)
        head.pair_readout.out_asym.weight.normal_(0, 0.06)
        head.pair_readout.out_cf.weight.normal_(0, 0.06)
        head.pair_readout.out_q2.weight.normal_(0, 0.06)
        head.pair_readout.out_ang.weight.normal_(0, 0.08)
        head.pair_readout.ang_stiff.weight.normal_(0, 0.08)
        head.pair_readout.ang_stiff.bias.normal_(0, 0.05)

    gen = torch.Generator().manual_seed(59)
    n = 6
    pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.29, 0.17, -0.06],
            [-1.28, 0.54, 0.21],
            [1.91, 1.01, 0.36],
            [-1.82, -0.37, 0.49],
            [0.14, -1.07, 0.31],
        ],
        dtype=torch.float32,
        device=dev,
    )
    z = torch.tensor([6, 8, 7, 1, 1, 1], dtype=torch.long, device=dev)
    charges = torch.tensor([0.38, -0.46, -0.22, 0.10, 0.10, 0.10], device=dev)
    orb_layers = [torch.randn(n, 16, generator=gen).to(dev) for _ in range(2)]
    senders = torch.tensor([0, 1, 0, 2, 1, 3], dtype=torch.long, device=dev)
    receivers = torch.tensor([1, 0, 2, 0, 3, 1], dtype=torch.long, device=dev)
    edges = torch.randn(len(senders), 16, generator=gen).to(dev)
    e_atom = torch.randn(n, generator=gen).to(dev)
    zbl = _MockZBL(dtype=torch.float32)
    for attr in ("c", "d", "p", "a_exp", "a_prefactor", "covalent_radii"):
        setattr(zbl, attr, getattr(zbl, attr).to(dev))

    def make_feat(p: torch.Tensor, z_in=z, q_in=charges, perm: torch.Tensor | None = None) -> _MockEqFeatures:
        m = len(p)
        if perm is not None:
            inv_perm = torch.argsort(perm)
            return _MockEqFeatures(
                orb_node_layers=[x[perm] for x in orb_layers],
                edges=edges,
                senders=inv_perm[senders],
                receivers=inv_perm[receivers],
                positions=p[perm],
                atomic_numbers=z_in[perm],
                charges=q_in[perm],
                per_atom_energy=e_atom[perm],
                sizes=torch.tensor([m], dtype=torch.long, device=dev),
                constant=14.3996,
                sigma=None,
                total_charge=torch.tensor([0.0], device=dev),
                spin_multiplicity=torch.tensor([1.0], device=dev),
                zbl_module=zbl,
            )
        return _MockEqFeatures(
            orb_node_layers=[x[:m] for x in orb_layers],
            edges=edges if m == n else edges[:0],
            senders=senders if m == n else senders[:0],
            receivers=receivers if m == n else receivers[:0],
            positions=p,
            atomic_numbers=z_in,
            charges=q_in,
            per_atom_energy=e_atom[:m],
            sizes=torch.tensor([m], dtype=torch.long, device=dev),
            constant=14.3996,
            sigma=None,
            total_charge=torch.tensor([0.0], device=dev),
            spin_multiplicity=torch.tensor([1.0], device=dev),
            zbl_module=zbl,
        )

    head.eval()
    perm = torch.tensor([3, 5, 0, 4, 1, 2], dtype=torch.long, device=dev)
    with torch.no_grad():
        h0 = head(make_feat(pos))[0]
        _check_rigid_nullspace(h0, pos, tol=2e-6)

        # Also test strictly linear triatomic CO2 (rank-deficient star inertia tensor!)
        ax = torch.tensor([1.0, -2.0, 1.5], device=dev)
        ax = ax / ax.norm()
        pos_co2 = torch.stack([-1.16 * ax, 0.0 * ax, 1.16 * ax], dim=0)
        z_co2 = torch.tensor([8, 6, 8], dtype=torch.long, device=dev)
        q_co2 = torch.tensor([-0.32, 0.64, -0.32], device=dev)
        h_co2 = head(make_feat(pos_co2, z_in=z_co2, q_in=q_co2))[0]
        _check_rigid_nullspace(h_co2, pos_co2, tol=2e-6)

        # Proper SO(3), improper O(3) reflection, and permutation equivariance
        r_prop = _haar_rotation(109).to(dev)
        r_improp = r_prop.clone()
        r_improp[:, 0] *= -1.0
        h_prop = head(make_feat(pos @ r_prop.T))[0]
        h_improp = head(make_feat(pos @ r_improp.T))[0]
        h_perm = head(make_feat(pos, perm=perm))[0]

    torch.testing.assert_close(h_prop, rotate_hessians(h0.unsqueeze(0), r_prop)[0], atol=3e-5, rtol=2e-5)
    torch.testing.assert_close(h_improp, rotate_hessians(h0.unsqueeze(0), r_improp)[0], atol=3e-5, rtol=2e-5)
    h0_perm_ref = h0.reshape(n, 3, n, 3)[perm][:, :, perm, :].reshape(3 * n, 3 * n)
    torch.testing.assert_close(h_perm, h0_perm_ref, atol=3e-5, rtol=2e-5)

    # Test mixed small+large packed batch [4, 5, 98] (>96 two-bucket split in born_huang & local_charge_flux!)
    sizes_mix = [4, 5, 98]
    n_mix = sum(sizes_mix)
    pos_mix = torch.randn((n_mix, 3), generator=gen).to(dev) * 2.2
    z_mix = torch.randint(1, 9, (n_mix,), generator=gen).to(dev)
    q_mix = torch.randn(n_mix, generator=gen).to(dev) * 0.2
    feat_mix = _MockEqFeatures(
        orb_node_layers=[torch.randn(n_mix, 16, generator=gen).to(dev) for _ in range(2)],
        edges=torch.randn((4, 16), generator=gen).to(dev),
        senders=torch.tensor([0, 1, 9, 10], dtype=torch.long, device=dev),
        receivers=torch.tensor([1, 0, 10, 9], dtype=torch.long, device=dev),
        positions=pos_mix,
        atomic_numbers=z_mix,
        charges=q_mix,
        per_atom_energy=torch.randn(n_mix, generator=gen).to(dev),
        sizes=torch.tensor(sizes_mix, dtype=torch.long, device=dev),
        constant=14.3996,
        sigma=None,
        total_charge=torch.zeros(3, device=dev),
        spin_multiplicity=torch.ones(3, device=dev),
        zbl_module=zbl,
    )
    head.train()
    head.zero_grad(set_to_none=True)
    hs_mix = head(feat_mix)
    offset = 0
    for sz, hm in zip(sizes_mix, hs_mix, strict=True):
        _check_rigid_nullspace(hm.detach(), pos_mix[offset : offset + sz], tol=5e-6)
        offset += sz

    loss = sum(hm.square().mean() for hm in hs_mix)
    loss.backward()
    for name, param in head.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter {name} received None grad (breaks DDP!)"
            assert bool(torch.isfinite(param.grad).all()), f"Parameter {name} received non-finite grad!"


def test_cell_list_pme_and_chunked_hvp_match_dense_v3():
    """Verify bit-exact cell_list_radius_pairs, PME electrostatics/HVP, and predict_hvp vs dense V3 forward."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=dev).manual_seed(73)

    # 1. Bit-exact cell_list_radius_pairs vs brute-force across isotropic + elongated clouds
    pos_cloud = torch.randn((320, 3), generator=gen, device=dev) * torch.tensor([18.0, 4.0, 9.0], device=dev)
    for rc in (3.5, 7.0, 12.0):
        ci, cj = cell_list_radius_pairs(pos_cloud, rc)
        bi, bj = _brute_radius_pairs(pos_cloud, rc)
        assert torch.equal(ci, bi) and torch.equal(cj, bj)

    # 2. PME electrostatics & PME Coulomb+CF HVP accuracy vs exact O(N^2) direct
    q_cloud = torch.randn(320, generator=gen, device=dev)
    q_cloud = q_cloud - q_cloud.mean()
    phi_ref, ef_ref = _electrostatics_chunked(pos_cloud, q_cloud, 14.3996)
    phi_pme, ef_pme = pme_electrostatics(pos_cloud, q_cloud, 14.3996)
    assert float((phi_pme - phi_ref).norm() / phi_ref.norm()) < 2e-4
    assert float((ef_pme - ef_ref).norm() / ef_ref.norm()) < 3e-4

    v_cloud = torch.randn((320, 3), generator=gen, device=dev, dtype=torch.float64)
    cf_i, cf_j = cell_list_radius_pairs(pos_cloud, 5.5)
    cf_i_l, cf_j_l = cf_i.long(), cf_j.long()
    q_ij = torch.randn((cf_i_l.numel(), 3), generator=gen, device=dev, dtype=torch.float64) * 0.1
    q_ji = torch.randn((cf_i_l.numel(), 3), generator=gen, device=dev, dtype=torch.float64) * 0.1
    dq_cloud = local_charge_flux_dq(v_cloud.unsqueeze(-1), cf_i_l, cf_j_l, q_ij, q_ji).squeeze(-1)

    for sigma in (None, 0.85):
        hv_direct = coulomb_hvp_chunked(pos_cloud, q_cloud, v_cloud, 14.3996, sigma=sigma) + _local_charge_flux_hvp_chunked(
            pos_cloud, q_cloud, v_cloud, cf_i_l, cf_j_l, q_ij, q_ji, 14.3996
        )
        hv_pme_pos, dphi_pme = pme_coulomb_and_cf_hvp(
            pos_cloud, q_cloud, v_cloud, 14.3996, sigma=sigma, dq64=dq_cloud, include_fixed_coulomb=True
        )
        hv_pme_tot = hv_pme_pos + local_charge_flux_adj(dphi_pme.unsqueeze(-1), cf_i_l, cf_j_l, q_ij, q_ji).squeeze(-1)
        rel_err = float((hv_pme_tot - hv_direct).norm() / hv_direct.norm())
        assert rel_err < 3e-4, f"PME HVP rel_err={rel_err} exceeded 3e-4 for sigma={sigma}"

    # 3. End-to-end predict_hvp (chunk_pairs=4 multi-chunk streaming, both direct & PME) vs dense head forward
    class _StubGNNLayer(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.latent_dim = dim
            self.lin_n = nn.Linear(dim, dim)
            self.lin_e = nn.Linear(dim, dim)

        def forward(self, nodes: torch.Tensor, edges: torch.Tensor, *args, **kwargs):
            return self.lin_n(nodes), self.lin_e(edges)

    class _StubBackbone(nn.Module):
        def __init__(self, dim: int = 16):
            super().__init__()
            self.gnn_stacks = nn.ModuleList([_StubGNNLayer(dim), _StubGNNLayer(dim)])
            self.node_emb = nn.Embedding(30, dim)
            self.edge_proj = nn.Linear(3, dim)
            self.conditioner = None

        def featurize_edges(self, graph):
            if graph.senders.numel() > 0:
                return self.edge_proj(graph.edge_features["vectors"])
            return graph.node_features["positions"].new_zeros((0, 16))

        def featurize_nodes(self, graph):
            return self.node_emb(graph.node_features["atomic_numbers"].long())

        def _encoder(self, node_features, edge_features):
            return node_features, edge_features

        def forward(self, graph):
            nodes, edges = self._encoder(self.featurize_nodes(graph), self.featurize_edges(graph))
            for layer in self.gnn_stacks:
                nodes, edges = layer(nodes, edges)
            return {"node_features": nodes, "edge_features": edges}

    class _StubChargeHead(nn.Module):
        def __init__(self, dim: int = 16):
            super().__init__()
            self.mlp = nn.Linear(dim, 1)

        def forward(self, nodes, graph):
            raw = self.mlp(nodes).squeeze(-1)
            return (raw - raw.mean()).unsqueeze(-1)

    class _StubEnergyHead(nn.Module):
        def __init__(self, dim: int = 16):
            super().__init__()
            self.mlp = nn.Linear(dim + 1, 1)
            self.normalizer = SimpleNamespace(inverse=lambda t: t)

    class _StubBase(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _StubBackbone(16)
            self.energy_name = "energy"
            self.heads = nn.ModuleDict({"latent_charges": _StubChargeHead(16), "energy": _StubEnergyHead(16)})
            self.coulomb_module = SimpleNamespace(coulomb_constant=14.3996, direct_coulomb_erf_damping_sigma=0.8)
            self.pair_repulsion = True
            self.pair_repulsion_fn = _MockZBL(dtype=torch.float32)
            for attr in ("c", "d", "p", "a_exp", "a_prefactor", "covalent_radii"):
                setattr(self.pair_repulsion_fn, attr, getattr(self.pair_repulsion_fn, attr).to(dev))

    from hip_orb.cartesian_tensor_head import CartesianTensorHIPOrb

    torch.manual_seed(89)
    stub_model = CartesianTensorHIPOrb(
        _StubBase().to(dev),
        adapter=None,
        channels=16,
        num_layers=2,
        msg_cutoff=6.5,
        readout_cutoff=10.5,
        charge_flux_cutoff=5.5,
        use_charge_flux=True,
        use_zbl=True,
        num_orb_layers=2,
        readout_hidden=32,
        readout_version=2,
        born_huang_basis=True,
        charge_response_v2=True,
        num_angular_channels=4,
    ).to(dev).eval()
    with torch.no_grad():
        stub_model.head.pair_readout.out_sym.weight.normal_(0, 0.06)
        stub_model.head.pair_readout.out_asym.weight.normal_(0, 0.06)
        stub_model.head.pair_readout.out_cf.weight.normal_(0, 0.06)
        stub_model.head.pair_readout.out_q2.weight.normal_(0, 0.06)
        stub_model.head.pair_readout.out_ang.weight.normal_(0, 0.08)
        stub_model.head.pair_readout.ang_stiff.weight.normal_(0, 0.08)

    n_mol = 14
    pos_m = (torch.randn((n_mol, 3), generator=gen, device=dev) * 1.4).float()
    z_m = torch.tensor([6, 8, 7, 6, 1, 1, 8, 6, 7, 1, 1, 6, 1, 1], dtype=torch.long, device=dev)
    bi, bj = _brute_radius_pairs(pos_m, 6.0)
    senders_m = torch.cat((bi.long(), bj.long()), dim=0)
    receivers_m = torch.cat((bj.long(), bi.long()), dim=0)
    graph_m = SimpleNamespace(
        node_features={"positions": pos_m, "atomic_numbers": z_m},
        edge_features={"vectors": pos_m[receivers_m] - pos_m[senders_m]},
        senders=senders_m,
        receivers=receivers_m,
        n_node=torch.tensor([n_mol], dtype=torch.long, device=dev),
        system_features={
            "total_charge": torch.tensor([0.0], device=dev),
            "spin_multiplicity": torch.tensor([1.0], device=dev),
            "pbc": torch.zeros((1, 3), dtype=torch.bool, device=dev),
        },
    )

    with torch.no_grad():
        h_dense = stub_model(graph_m)[0].double()
    v_test = torch.randn((n_mol, 3), generator=gen, device=dev, dtype=torch.float64)
    hv_dense = (h_dense @ v_test.reshape(-1)).reshape(n_mol, 3)

    # Multi-chunk streaming (chunk_pairs=4) in direct mode
    hv_stream_direct = predict_hvp(stub_model, graph_m, v_test, chunk_pairs=4, pme_threshold=999999)
    torch.testing.assert_close(hv_stream_direct, hv_dense, atol=2e-5, rtol=2e-5)

    # Multi-chunk streaming (chunk_pairs=4) in PME mode (pme_threshold=1)
    hv_stream_pme = predict_hvp(stub_model, graph_m, v_test, chunk_pairs=4, pme_threshold=1)
    assert float((hv_stream_pme - hv_dense).norm() / hv_dense.norm()) < 4e-4

    # Both direct and PME HVP preserve exact machine-precision translational & rotational zero modes!
    v_tr_test = torch.tensor([0.7, -1.2, 0.4], device=dev, dtype=torch.float64).expand(n_mol, 3)
    v_rot_test = torch.linalg.cross(
        torch.tensor([0.5, -0.8, 1.1], device=dev, dtype=torch.float64)[None, :], pos_m.double(), dim=-1
    )
    for pme_th in (999999, 1):
        hv_tr = predict_hvp(stub_model, graph_m, v_tr_test, chunk_pairs=4, pme_threshold=pme_th)
        hv_rot = predict_hvp(stub_model, graph_m, v_rot_test, chunk_pairs=4, pme_threshold=pme_th)
        assert float(hv_tr.abs().max().item()) < 1e-12
        assert float(hv_rot.abs().max().item()) < 1e-12
