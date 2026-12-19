"""Unit tests for EquivariantHIPHead, analytical ZBL Hessian, and sparse coherent HVP loss."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hip_orb.cartesian_kernels import (
    _cartesian_pair_contract_eager,
    _cartesian_pair_invariants_eager,
    _csr_cartesian_mp_eager,
    build_bidirectional_csr,
    cartesian_pair_contract,
    cartesian_pair_invariants,
    csr_cartesian_mp,
)
from hip_orb.cartesian_tensor_head import CartesianTensorHIPHead
from hip_orb.equivariant_head import (
    EquivariantHIPHead,
    _build_orthonormal_3x3_basis,
    build_edge_frames_and_wigner,
)
from hip_orb.metrics import rotate_hessians
from hip_orb.packed_eq_training import build_coherent_test_modes, equivariant_packed_loss
from hip_orb.packed_training import compact_indices
from hip_orb.zbl import zbl_hessian


class _MockZBL:
    """Minimal pure-PyTorch replica of OrbMol-v2 ZBLBasis buffers for autograd verification."""

    def __init__(self, dtype: torch.dtype = torch.float64):
        self.p = torch.tensor(5, dtype=torch.int64)
        self.a_exp = torch.tensor(0.23, dtype=dtype)
        self.a_prefactor = torch.tensor(0.8854, dtype=dtype)
        self.c = torch.tensor([0.1818, 0.5099, 0.2802, 0.02817], dtype=dtype)
        self.d = torch.tensor([3.2, 0.9423, 0.4028, 0.2016], dtype=dtype)
        radii = torch.linspace(0.3, 2.1, 120, dtype=dtype)
        radii[7] = 0.76  # Z=6 -> z_idx = Z+1 = 7
        radii[2] = 0.31  # Z=1 -> z_idx = Z+1 = 2
        radii[9] = 0.66  # Z=8 -> z_idx = Z+1 = 9
        self.covalent_radii = radii
        self.node_aggregation = "sum"

    def energy(self, positions: torch.Tensor, atomic_numbers: torch.Tensor) -> torch.Tensor:
        n = positions.shape[0]
        i, j = torch.triu_indices(n, n, offset=1, device=positions.device)
        r = torch.linalg.norm(positions[i] - positions[j], dim=-1)
        zu = (atomic_numbers[i] + 1).double()
        zv = (atomic_numbers[j] + 1).double()
        rm = self.covalent_radii[(atomic_numbers[i] + 1)] + self.covalent_radii[(atomic_numbers[j] + 1)]
        keep = r < rm
        r, zu, zv, rm = r[keep], zu[keep], zv[keep], rm[keep]
        a = (self.a_prefactor * 0.529) / (zu.pow(self.a_exp) + zv.pow(self.a_exp))
        phi = (self.c[:, None] * torch.exp(-self.d[:, None] * (r / a)[None, :])).sum(dim=0)
        p = float(self.p.item())
        A = 0.5 * (p + 1.0) * (p + 2.0)
        B = p * (p + 2.0)
        C = 0.5 * p * (p + 1.0)
        t = r / rm
        env = 1.0 - A * t.pow(p) + B * t.pow(p + 1.0) - C * t.pow(p + 2.0)
        return (14.3996 * zu * zv / r * phi * env).sum()


@dataclass
class _MockEqFeatures:
    orb_node_layers: list[torch.Tensor]
    edges: torch.Tensor
    senders: torch.Tensor
    receivers: torch.Tensor
    positions: torch.Tensor
    atomic_numbers: torch.Tensor
    charges: torch.Tensor
    per_atom_energy: torch.Tensor
    sizes: torch.Tensor
    constant: float
    sigma: float | None
    total_charge: torch.Tensor | None
    spin_multiplicity: torch.Tensor | None
    zbl_module: object | None
    packed_layout: dict | None = None


def _haar_rotation(seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=gen, dtype=torch.float64))
    q *= torch.where(r.diagonal() < 0, -1.0, 1.0)[None, :]
    if torch.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q.float()


def test_orthonormal_3x3_basis_and_wigner_orthogonality():
    B = _build_orthonormal_3x3_basis()
    gram = torch.einsum("aij,bij->ab", B, B)
    torch.testing.assert_close(gram, torch.eye(9), atol=1e-6, rtol=1e-6)

    gen = torch.Generator().manual_seed(11)
    u = torch.randn(17, 3, generator=gen)
    u = u / u.norm(dim=-1, keepdim=True)
    D1, D2 = build_edge_frames_and_wigner(u, B[1:4], B[4:9])
    torch.testing.assert_close(
        torch.bmm(D1, D1.transpose(-1, -2)),
        torch.eye(3).expand(17, 3, 3),
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(
        torch.bmm(D2, D2.transpose(-1, -2)),
        torch.eye(5).expand(17, 5, 5),
        atol=1e-6,
        rtol=1e-6,
    )


def test_zbl_analytical_hessian_matches_autograd_fp64():
    gen = torch.Generator().manual_seed(19)
    pos = (torch.randn(5, 3, generator=gen, dtype=torch.float64) * 0.45).requires_grad_(True)
    z = torch.tensor([6, 1, 8, 6, 1], dtype=torch.long)
    zbl = _MockZBL(dtype=torch.float64)

    e = zbl.energy(pos, z)
    g = torch.autograd.grad(e, pos, create_graph=True)[0].reshape(-1)
    h_auto = torch.stack(
        [torch.autograd.grad(g[k], pos, retain_graph=True)[0].reshape(-1) for k in range(g.numel())]
    )
    h_anal = zbl_hessian(pos.detach(), z, zbl)
    torch.testing.assert_close(h_anal, h_auto, atol=1e-10, rtol=1e-10)


def test_equivariant_head_symmetry_roll_asr_and_so3_equivariance():
    torch.manual_seed(23)
    head = EquivariantHIPHead(
        orb_latent_dim=16,
        channels=24,
        num_layers=2,
        msg_cutoff=6.0,
        readout_cutoff=9.0,
        use_charge_flux=True,
        use_zbl=True,
        num_orb_layers=2,
        readout_hidden=32,
    ).eval()
    with torch.no_grad():
        head.pair_readout.m0_head[-1].weight[3].normal_(0, 0.05)
        head.pair_readout.m1_conv2.w_re[2].normal_(0, 0.05)
        head.pair_readout.m1_conv2.w_im[2].normal_(0, 0.05)

    n = 6
    gen = torch.Generator().manual_seed(29)
    pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.28, 0.15, -0.05],
            [-1.31, 0.55, 0.20],
            [1.92, 1.02, 0.35],
            [-1.85, -0.35, 0.48],
            [0.15, -1.08, 0.32],
        ],
        dtype=torch.float32,
    )
    z = torch.tensor([6, 8, 7, 1, 1, 1], dtype=torch.long)
    charges = torch.tensor([0.35, -0.45, -0.20, 0.10, 0.10, 0.10])
    orb_layers = [torch.randn(n, 16, generator=gen) for _ in range(2)]
    senders = torch.tensor([0, 1, 0, 2, 1, 3], dtype=torch.long)
    receivers = torch.tensor([1, 0, 2, 0, 3, 1], dtype=torch.long)
    edges = torch.randn(len(senders), 16, generator=gen)
    e_atom = torch.randn(n, generator=gen)
    zbl = _MockZBL(dtype=torch.float32)

    def make_feat(p: torch.Tensor) -> _MockEqFeatures:
        return _MockEqFeatures(
            orb_node_layers=orb_layers,
            edges=edges,
            senders=senders,
            receivers=receivers,
            positions=p,
            atomic_numbers=z,
            charges=charges,
            per_atom_energy=e_atom,
            sizes=torch.tensor([n], dtype=torch.long),
            constant=14.3996,
            sigma=None,
            total_charge=torch.tensor([0.0]),
            spin_multiplicity=torch.tensor([1.0]),
            zbl_module=zbl,
        )

    with torch.no_grad():
        h0 = head(make_feat(pos))[0]
        h_roll = head(make_feat(pos), roll_angle=1.37)[0]
        R = _haar_rotation(41)
        h_rot = head(make_feat(pos @ R.T))[0]
        h_rot_expected = rotate_hessians(h0.unsqueeze(0), R)[0]

    # Exact symmetry, SO(2) roll invariance, translation nullspace, and SO(3) equivariance
    torch.testing.assert_close(h0, h0.T, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(h0, h_roll, atol=3e-6, rtol=3e-6)
    t_basis = torch.eye(3).repeat(n, 1)
    assert float((t_basis.T @ h0 @ t_basis).abs().max() / h0.abs().max().clamp_min(1.0)) < 1e-6
    torch.testing.assert_close(h_rot, h_rot_expected, atol=2e-5, rtol=1e-5)

    # Multi-molecule batched-bmm charge-flux vs single-molecule equivalence
    pos2 = torch.tensor(
        [[0.0, 0.0, 0.0], [1.09, 0.0, 0.0], [-0.36, 1.03, 0.0], [-0.36, -0.51, 0.89]],
        dtype=torch.float32,
    )
    z2 = torch.tensor([6, 1, 1, 1], dtype=torch.long)
    q2 = torch.tensor([-0.3, 0.1, 0.1, 0.1])
    orb2 = [torch.randn(4, 16, generator=gen) for _ in range(2)]
    e2 = torch.randn(4, generator=gen)
    feat2 = _MockEqFeatures(
        orb_node_layers=orb2,
        edges=torch.zeros((0, 16)),
        senders=torch.zeros((0,), dtype=torch.long),
        receivers=torch.zeros((0,), dtype=torch.long),
        positions=pos2,
        atomic_numbers=z2,
        charges=q2,
        per_atom_energy=e2,
        sizes=torch.tensor([4], dtype=torch.long),
        constant=14.3996,
        sigma=None,
        total_charge=torch.tensor([0.0]),
        spin_multiplicity=torch.tensor([1.0]),
        zbl_module=zbl,
    )
    feat_batch = _MockEqFeatures(
        orb_node_layers=[torch.cat((a, b), dim=0) for a, b in zip(orb_layers, orb2, strict=True)],
        edges=edges,
        senders=senders,
        receivers=receivers,
        positions=torch.cat((pos, pos2), dim=0),
        atomic_numbers=torch.cat((z, z2), dim=0),
        charges=torch.cat((charges, q2), dim=0),
        per_atom_energy=torch.cat((e_atom, e2), dim=0),
        sizes=torch.tensor([n, 4], dtype=torch.long),
        constant=14.3996,
        sigma=None,
        total_charge=torch.tensor([0.0, 0.0]),
        spin_multiplicity=torch.tensor([1.0, 1.0]),
        zbl_module=zbl,
    )
    with torch.no_grad():
        h_single_2 = head(feat2)[0]
        h_b0, h_b1 = head(feat_batch)
    torch.testing.assert_close(h_b0, h0, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(h_b1, h_single_2, atol=2e-6, rtol=2e-6)


def test_sparse_coherent_hvp_modes_and_composite_loss():
    gen = torch.Generator().manual_seed(53)
    sizes = (5, 4)
    idx = compact_indices(sizes, "cpu")
    n_tot = sum(sizes)
    n_pairs = len(idx["i"])
    pos = torch.randn((n_tot, 3), generator=gen)
    masses = torch.tensor([12.0, 1.0, 16.0, 1.0, 14.0, 12.0, 1.0, 1.0, 1.0])

    Q = build_coherent_test_modes(pos, masses, idx["node_owner"], len(sizes), step_seed=91)
    assert Q.shape == (n_tot, 3, 12)
    # Vibrational test modes (3..11) must be strictly orthogonal to mass-weighted translations
    q0 = Q[:5].reshape(15, 12)
    t0 = (masses[:5].sqrt()[:, None, None] * torch.eye(3)[None]).reshape(15, 3)
    assert float((t0.T @ q0[:, 3:]).abs().max()) < 1e-5

    pred_b = torch.randn((n_pairs, 3, 3), generator=gen, requires_grad=True)
    pred_d = torch.randn((n_tot, 3, 3), generator=gen, requires_grad=True)
    n_up = sum((3 * s) * (3 * s + 1) // 2 for s in sizes)
    upper = torch.randn((n_up,), generator=gen)
    rot = torch.eye(3)

    loss, terms = equivariant_packed_loss(
        pred_b, pred_d, upper, rot, pos, masses, idx, len(sizes), loss_mode="composite"
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert pred_b.grad is not None and torch.isfinite(pred_b.grad).all()
    assert pred_d.grad is not None and torch.isfinite(pred_d.grad).all()
    assert terms["rot_loss"] > 0.0 and terms["hvp_loss"] > 0.0


def test_cartesian_tensor_head_full_o3_equivariance_and_triton_kernels():
    torch.manual_seed(61)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head = CartesianTensorHIPHead(
        orb_latent_dim=16,
        channels=64,
        num_layers=2,
        msg_cutoff=6.0,
        readout_cutoff=9.0,
        use_charge_flux=True,
        use_zbl=True,
        num_orb_layers=2,
        readout_hidden=64,
    ).to(dev).eval()
    with torch.no_grad():
        last = head.pair_readout.pair_mlp[-1]
        last.weight[2].normal_(0, 0.05)
        last.weight[3 + 6 * 64 : 3 + 8 * 64].normal_(0, 0.05)

    n = 6
    gen = torch.Generator().manual_seed(67)
    pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.28, 0.15, -0.05],
            [-1.31, 0.55, 0.20],
            [1.92, 1.02, 0.35],
            [-1.85, -0.35, 0.48],
            [0.15, -1.08, 0.32],
        ],
        dtype=torch.float32,
        device=dev,
    )
    z = torch.tensor([6, 8, 7, 1, 1, 1], dtype=torch.long, device=dev)
    charges = torch.tensor([0.35, -0.45, -0.20, 0.10, 0.10, 0.10], device=dev)
    orb_layers = [torch.randn(n, 16, generator=gen).to(dev) for _ in range(2)]
    senders = torch.tensor([0, 1, 0, 2, 1, 3], dtype=torch.long, device=dev)
    receivers = torch.tensor([1, 0, 2, 0, 3, 1], dtype=torch.long, device=dev)
    edges = torch.randn(len(senders), 16, generator=gen).to(dev)
    e_atom = torch.randn(n, generator=gen).to(dev)
    zbl = _MockZBL(dtype=torch.float32)
    zbl.c = zbl.c.to(dev)
    zbl.d = zbl.d.to(dev)
    zbl.p = zbl.p.to(dev)
    zbl.a_exp = zbl.a_exp.to(dev)
    zbl.a_prefactor = zbl.a_prefactor.to(dev)
    zbl.covalent_radii = zbl.covalent_radii.to(dev)

    def make_feat(p: torch.Tensor) -> _MockEqFeatures:
        return _MockEqFeatures(
            orb_node_layers=orb_layers,
            edges=edges,
            senders=senders,
            receivers=receivers,
            positions=p,
            atomic_numbers=z,
            charges=charges,
            per_atom_energy=e_atom,
            sizes=torch.tensor([n], dtype=torch.long, device=dev),
            constant=14.3996,
            sigma=None,
            total_charge=torch.tensor([0.0], device=dev),
            spin_multiplicity=torch.tensor([1.0], device=dev),
            zbl_module=zbl,
        )

    with torch.no_grad():
        h0 = head(make_feat(pos))[0]
        R_prop = _haar_rotation(71).to(dev)
        R_improp = R_prop.clone()
        R_improp[:, 0] *= -1.0  # det = -1 improper reflection
        h_prop = head(make_feat(pos @ R_prop.T))[0]
        h_improp = head(make_feat(pos @ R_improp.T))[0]

    torch.testing.assert_close(h0, h0.T, atol=1e-6, rtol=1e-6)
    t_basis = torch.eye(3, device=dev).repeat(n, 1)
    assert float((t_basis.T @ h0 @ t_basis).abs().max() / h0.abs().max().clamp_min(1.0)) < 1e-6
    torch.testing.assert_close(h_prop, rotate_hessians(h0.unsqueeze(0), R_prop)[0], atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(h_improp, rotate_hessians(h0.unsqueeze(0), R_improp)[0], atol=2e-5, rtol=1e-5)

    if dev.type == "cuda":
        src_k = torch.randint(0, 16, (64,), device=dev)
        dst_k = torch.randint(0, 16, (64,), device=dev)
        eu_k = torch.randn((64, 3), device=dev)
        eu_k = eu_k / eu_k.norm(dim=-1, keepdim=True)
        csr_k = build_bidirectional_csr(src_k, dst_k, 16)

        u1 = torch.randn((16, 12, 64), device=dev, requires_grad=True)
        v1 = torch.randn((16, 12, 64), device=dev, requires_grad=True)
        g1 = torch.randn((64, 8, 64), device=dev, requires_grad=True)
        u2, v2, g2 = (t.detach().clone().requires_grad_(True) for t in (u1, v1, g1))
        o1 = csr_cartesian_mp(u1, v1, g1, eu_k, csr_k)
        o2 = _csr_cartesian_mp_eager(u2, v2, g2, eu_k, csr_k)
        go = torch.randn_like(o1)
        (o1 * go).sum().backward()
        (o2 * go).sum().backward()
        torch.testing.assert_close(o1, o2, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(u1.grad, u2.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(v1.grad, v2.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(g1.grad, g2.grad, atol=1e-5, rtol=1e-5)

        h1 = torch.randn((16, 12, 64), device=dev, requires_grad=True)
        w1 = torch.randn((64, 8 * 64), device=dev, requires_grad=True)
        h2, w2 = h1.detach().clone().requires_grad_(True), w1.detach().clone().requires_grad_(True)
        inv1 = cartesian_pair_invariants(h1, src_k, dst_k, eu_k, csr_k)
        inv2 = _cartesian_pair_invariants_eager(h2, src_k, dst_k, eu_k)
        b1, q1 = cartesian_pair_contract(h1, w1, src_k, dst_k, eu_k, csr_k)
        b2, q2 = _cartesian_pair_contract_eager(h2, w2, src_k, dst_k, eu_k)
        gi, gb, gq = torch.randn_like(inv1), torch.randn_like(b1), torch.randn_like(q1)
        ((inv1 * gi).sum() + (b1 * gb).sum() + (q1 * gq).sum()).backward()
        ((inv2 * gi).sum() + (b2 * gb).sum() + (q2 * gq).sum()).backward()
        torch.testing.assert_close(inv1, inv2, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(b1, b2, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(q1, q2, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(h1.grad, h2.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(w1.grad, w2.grad, atol=1e-5, rtol=1e-5)


def test_cartesian_readout_v2_equivariance_permutation_and_triton_grad():
    from hip_orb.cartesian_kernels import (
        _cartesian_undir_pair_block_v2_eager,
        _cartesian_undir_pair_cf_v2_eager,
        _cartesian_undir_pair_invariants_v2_eager,
        cartesian_undir_pair_block_v2,
        cartesian_undir_pair_cf_v2,
        cartesian_undir_pair_invariants_v2,
    )

    torch.manual_seed(91)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head = CartesianTensorHIPHead(
        orb_latent_dim=16,
        channels=64,
        num_layers=2,
        msg_cutoff=6.0,
        readout_cutoff=9.0,
        use_charge_flux=True,
        use_zbl=True,
        num_orb_layers=2,
        readout_hidden=64,
        readout_version=2,
    ).to(dev).eval()
    with torch.no_grad():
        head.pair_readout.out_cf.weight.normal_(0, 0.05)

    n = 6
    gen = torch.Generator().manual_seed(97)
    pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.28, 0.15, -0.05],
            [-1.31, 0.55, 0.20],
            [1.92, 1.02, 0.35],
            [-1.85, -0.35, 0.48],
            [0.15, -1.08, 0.32],
        ],
        dtype=torch.float32,
        device=dev,
    )
    z = torch.tensor([6, 8, 7, 1, 1, 1], dtype=torch.long, device=dev)
    charges = torch.tensor([0.35, -0.45, -0.20, 0.10, 0.10, 0.10], device=dev)
    orb_layers = [torch.randn(n, 16, generator=gen).to(dev) for _ in range(2)]
    senders = torch.tensor([0, 1, 0, 2, 1, 3], dtype=torch.long, device=dev)
    receivers = torch.tensor([1, 0, 2, 0, 3, 1], dtype=torch.long, device=dev)
    edges = torch.randn(len(senders), 16, generator=gen).to(dev)
    e_atom = torch.randn(n, generator=gen).to(dev)
    zbl = _MockZBL(dtype=torch.float32)
    zbl.c = zbl.c.to(dev)
    zbl.d = zbl.d.to(dev)
    zbl.p = zbl.p.to(dev)
    zbl.a_exp = zbl.a_exp.to(dev)
    zbl.a_prefactor = zbl.a_prefactor.to(dev)
    zbl.covalent_radii = zbl.covalent_radii.to(dev)

    def make_feat(p: torch.Tensor, perm: torch.Tensor | None = None) -> _MockEqFeatures:
        if perm is None:
            return _MockEqFeatures(
                orb_node_layers=orb_layers,
                edges=edges,
                senders=senders,
                receivers=receivers,
                positions=p,
                atomic_numbers=z,
                charges=charges,
                per_atom_energy=e_atom,
                sizes=torch.tensor([n], dtype=torch.long, device=dev),
                constant=14.3996,
                sigma=None,
                total_charge=torch.tensor([0.0], device=dev),
                spin_multiplicity=torch.tensor([1.0], device=dev),
                zbl_module=zbl,
            )
        inv_perm = torch.argsort(perm)
        return _MockEqFeatures(
            orb_node_layers=[x[perm] for x in orb_layers],
            edges=edges,
            senders=inv_perm[senders],
            receivers=inv_perm[receivers],
            positions=p[perm],
            atomic_numbers=z[perm],
            charges=charges[perm],
            per_atom_energy=e_atom[perm],
            sizes=torch.tensor([n], dtype=torch.long, device=dev),
            constant=14.3996,
            sigma=None,
            total_charge=torch.tensor([0.0], device=dev),
            spin_multiplicity=torch.tensor([1.0], device=dev),
            zbl_module=zbl,
        )

    perm = torch.tensor([4, 1, 5, 0, 3, 2], dtype=torch.long, device=dev)
    with torch.no_grad():
        h0 = head(make_feat(pos))[0]
        R_prop = _haar_rotation(101).to(dev)
        R_improp = R_prop.clone()
        R_improp[:, 1] *= -1.0  # det = -1 reflection
        h_prop = head(make_feat(pos @ R_prop.T))[0]
        h_improp = head(make_feat(pos @ R_improp.T))[0]
        h_perm = head(make_feat(pos, perm=perm))[0]

    # Exact symmetry, ASR, proper SO(3), improper O(3), AND atom-permutation equivariance!
    torch.testing.assert_close(h0, h0.T, atol=1e-6, rtol=1e-6)
    t_basis = torch.eye(3, device=dev).repeat(n, 1)
    assert float((t_basis.T @ h0 @ t_basis).abs().max() / h0.abs().max().clamp_min(1.0)) < 1e-6
    torch.testing.assert_close(h_prop, rotate_hessians(h0.unsqueeze(0), R_prop)[0], atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(h_improp, rotate_hessians(h0.unsqueeze(0), R_improp)[0], atol=2e-5, rtol=1e-5)
    h0_blk = h0.reshape(n, 3, n, 3)[perm][:, :, perm, :].reshape(3 * n, 3 * n)
    torch.testing.assert_close(h_perm, h0_blk, atol=2e-5, rtol=1e-5)

    # Exact Triton vs Eager forward + backward gradient parity for all 3 V2 kernels!
    if dev.type == "cuda":
        pi = torch.randint(0, 16, (64,), device=dev)
        pj = torch.randint(0, 16, (64,), device=dev)
        eu = torch.randn((64, 3), device=dev)
        eu = eu / eu.norm(dim=-1, keepdim=True)
        csr_u = build_bidirectional_csr(pi, pj, 16)

        ha = torch.randn((16, 12, 64), device=dev, requires_grad=True)
        wb = torch.randn((64, 19 * 64), device=dev, requires_grad=True)
        wcf = torch.randn((64, 8 * 64), device=dev, requires_grad=True)
        hb, wb2, wcf2 = (t.detach().clone().requires_grad_(True) for t in (ha, wb, wcf))

        ie1, io1 = cartesian_undir_pair_invariants_v2(ha, pi, pj, eu, csr_u)
        ie2, io2 = _cartesian_undir_pair_invariants_v2_eager(hb, pi, pj, eu)
        b1 = cartesian_undir_pair_block_v2(ha, wb, pi, pj, eu, csr_u)
        b2 = _cartesian_undir_pair_block_v2_eager(hb, wb2, pi, pj, eu)
        qij1, qji1 = cartesian_undir_pair_cf_v2(ha, wcf, pi, pj, eu, csr_u)
        qij2, qji2 = _cartesian_undir_pair_cf_v2_eager(hb, wcf2, pi, pj, eu)

        gie, gio, gb, gq1, gq2 = (
            torch.randn_like(ie1),
            torch.randn_like(io1),
            torch.randn_like(b1),
            torch.randn_like(qij1),
            torch.randn_like(qji1),
        )
        ((ie1 * gie).sum() + (io1 * gio).sum() + (b1 * gb).sum() + (qij1 * gq1).sum() + (qji1 * gq2).sum()).backward()
        ((ie2 * gie).sum() + (io2 * gio).sum() + (b2 * gb).sum() + (qij2 * gq1).sum() + (qji2 * gq2).sum()).backward()

        torch.testing.assert_close(ie1, ie2, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(io1, io2, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(b1, b2, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(qij1, qij2, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(qji1, qji2, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ha.grad, hb.grad, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(wb.grad, wb2.grad, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(wcf.grad, wcf2.grad, atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
    test_orthonormal_3x3_basis_and_wigner_orthogonality()
    test_zbl_analytical_hessian_matches_autograd_fp64()
    test_equivariant_head_symmetry_roll_asr_and_so3_equivariance()
    test_sparse_coherent_hvp_modes_and_composite_loss()
    test_cartesian_tensor_head_full_o3_equivariance_and_triton_kernels()
    test_cartesian_readout_v2_equivariance_permutation_and_triton_grad()
    print("ALL 6 UNIT TEST SUITES IN test_equivariant_head.py PASSED!")
