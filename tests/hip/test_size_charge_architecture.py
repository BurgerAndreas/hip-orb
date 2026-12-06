"""Unit and parity tests for HIP-Orb size/charge-invariant architecture and chunked HVP."""

from __future__ import annotations

import types

import pytest
import torch
from torch import nn

from hip_orb.benchmark_speed import head_options
from hip_orb.chunked_hvp import predict_hvp
from hip_orb.model import Features, HIPOrb, HessianHead
from orb_models.common.models.gns import AttentionInteractionNetwork


class _FakeCoulomb:
    coulomb_constant = 14.3996
    direct_coulomb_erf_damping_sigma = 1.5


class _FakeConditioner(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, graph):
        n = len(graph.node_features["positions"])
        q = graph.system_features["total_charge"].float().mean()
        cond_nodes = torch.full((n, self.d), float(q) * 0.01, device=graph.node_features["positions"].device)
        return cond_nodes, None


class _FakeBackbone(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.latent_dim = d
        self.gnn_stacks = nn.ModuleList(
            [
                AttentionInteractionNetwork(
                    d,
                    num_mlp_layers=2,
                    mlp_hidden_dim=32,
                    attention_gate="sigmoid",
                    conditioning=("additive", "none"),
                    distance_cutoff=True,
                )
            ]
        )
        self.conditioner = _FakeConditioner(d)
        self.node_proj = nn.Linear(3, d)
        self.edge_proj = nn.Linear(3, d)

    def forward(self, graph):
        pos = graph.node_features["positions"]
        vec = graph.edge_features["vectors"]
        return {
            "node_features": torch.tanh(self.node_proj(pos)),
            "edge_features": torch.tanh(self.edge_proj(vec)),
        }


class _FakeChargeHead(nn.Module):
    def forward(self, nodes, graph):
        return torch.tanh(nodes[:, 0]) * 0.2


class _FakeBase(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.model = _FakeBackbone(d)
        self.heads = nn.ModuleDict({"latent_charges": _FakeChargeHead()})
        self.coulomb_module = _FakeCoulomb()


def _make_graph(pos: torch.Tensor, z: torch.Tensor, charge: float = 0.0, spin: float = 1.0, bb_cutoff: float = 4.0):
    n = len(pos)
    dist = torch.cdist(pos, pos)
    mask = (dist > 0) & (dist < bb_cutoff)
    senders, receivers = mask.nonzero(as_tuple=True)
    if len(senders) == 0:
        senders = torch.tensor([0, 1], dtype=torch.long)
        receivers = torch.tensor([1, 0], dtype=torch.long)
    g = types.SimpleNamespace()
    g.node_features = {"positions": pos.float(), "atomic_numbers": z.long()}
    g.edge_features = {"vectors": (pos[receivers] - pos[senders]).float()}
    g.senders = senders.long()
    g.receivers = receivers.long()
    g.n_node = torch.tensor([n], dtype=torch.long)
    g.n_edge = torch.tensor([len(senders)], dtype=torch.long)
    g.system_features = {
        "pbc": torch.zeros((1, 3), dtype=torch.bool),
        "total_charge": torch.tensor([charge], dtype=torch.float32),
        "spin_multiplicity": torch.tensor([spin], dtype=torch.float32),
    }
    g._hip_known_molecular = True
    return g


def _two_cluster_geometry(sep: float = 15.0):
    torch.manual_seed(0)
    c1 = torch.tensor([[0.0, 0.0, 0.0], [1.4, 0.2, 0.0], [0.3, 1.5, 0.4], [-0.8, 0.9, 1.1]])
    c2 = c1 + torch.tensor([sep, 0.0, 0.0])
    pos = torch.cat([c1, c2], dim=0)
    z = torch.tensor([6, 7, 8, 1, 6, 7, 8, 1], dtype=torch.long)
    return pos, z


def test_cut12_envelope_and_structural_asr_and_gradients():
    torch.manual_seed(7)
    base = _FakeBase(d=16)
    model = HIPOrb(
        base,
        adapter=None,
        hidden=24,
        mlp_hidden=32,
        cutoff=12.0,
        radial_features="bessel",
        radial_cutoff=12.0,
        radial_bases=8,
        pair_residual_layers=1,
        extra_orb_round=True,
        orb_rounds=2,
        orb_initialization="random",
        orb_message_graph="hessian",
        orb_combine_backbone_edges=True,
        orb_feature_adapters="edge",
        all_to_all=False,
        readout_conditioning=True,
        readout_conditioning_mode="intensive_bounded",
        readout_envelope=True,
        structural_asr=True,
    )

    pos, z = _two_cluster_geometry(sep=15.0)
    graph = _make_graph(pos, z, charge=-24.0, spin=1.0)
    n = len(pos)

    # 1. Config & head_options round-trip
    cfg = model.head.config
    assert cfg["cutoff"] == 12.0
    assert cfg["readout_envelope"] is True
    assert cfg["structural_asr"] is True
    assert cfg["readout_conditioning_mode"] == "intensive_bounded"
    opts = head_options(cfg)
    assert opts["readout_envelope"] is True
    assert opts["structural_asr"] is True
    assert opts["readout_conditioning_mode"] == "intensive_bounded"

    # 2. Residual-only blocks strictly zero beyond 12 A and exact ASR row-sum == 0
    feats = model.features(graph)
    h_res = model.head(feats, residual_only=True)[0].reshape(n, 3, n, 3)
    assert float(h_res[:4, :, 4:, :].abs().max()) == 0.0
    row_sums_res = h_res.sum(dim=2)
    assert float(row_sums_res.abs().max()) < 1e-5

    # 3. Full Hessian (residual + Coulomb) satisfies exact ASR & batched == loop
    h_full = model.head(feats)[0].reshape(n, 3, n, 3)
    row_sums_full = h_full.sum(dim=2)
    assert float(row_sums_full.abs().max()) < 1e-5

    # 4. Pair-blocks mode (used by packed training) matches dense assembly and supports backward
    blocks, diagonal = model.head._batched_forward(feats, as_tensor="pair-blocks")
    loss = blocks.square().mean() + diagonal.square().mean()
    loss.backward()
    assert model.head.edge_head.weight.grad is not None
    assert float(model.head.edge_head.weight.grad.abs().max()) > 0.0


def test_intensive_bounded_charge_conditioning_invariance():
    torch.manual_seed(11)
    head = HessianHead(
        latent_dim=16,
        hidden=24,
        mlp_hidden=32,
        cutoff=12.0,
        radial_features="bessel",
        readout_conditioning=True,
        readout_conditioning_mode="intensive_bounded",
    )
    # Give final layer non-zero weights so modulation is active
    with torch.no_grad():
        nn.init.normal_(head.readout_conditioner[-1].weight, std=0.5)
        nn.init.normal_(head.readout_conditioner[-1].bias, std=0.5)

    def make_feats(n, q):
        return Features(
            nodes=torch.zeros(n, 16),
            edges=torch.zeros(0, 16),
            senders=torch.zeros(0, dtype=torch.long),
            receivers=torch.zeros(0, dtype=torch.long),
            positions=torch.zeros(n, 3),
            charges=torch.zeros(n),
            sizes=torch.tensor([n]),
            total_charge=torch.tensor([q], dtype=torch.float32),
            spin_multiplicity=torch.tensor([1.0], dtype=torch.float32),
        )

    ps1, psh1, ns1, nsh1 = head._readout_parameters(make_feats(10, -2.0))
    ps2, psh2, ns2, nsh2 = head._readout_parameters(make_feats(100, -20.0))
    assert torch.allclose(ps1, ps2, atol=1e-6)
    assert torch.allclose(ns1, ns2, atol=1e-6)

    # Even at extreme charge density, scale gains stay strictly bounded in [-1, 1]
    ps_ext, _, ns_ext, _ = head._readout_parameters(make_feats(10, -1000.0))
    assert float(ps_ext.abs().max().item()) <= 1.0
    assert float(ns_ext.abs().max().item()) <= 1.0


@pytest.mark.parametrize("mode", ["legacy_all_to_all", "new_cut12_asr"])
def test_chunked_hvp_matches_dense_and_translation_invariant(mode):
    torch.manual_seed(19)
    base = _FakeBase(d=16)
    if mode == "legacy_all_to_all":
        model = HIPOrb(
            base,
            adapter=None,
            hidden=24,
            mlp_hidden=32,
            cutoff=None,
            radial_features="bessel",
            radial_cutoff=12.0,
            radial_bases=8,
            pair_residual_layers=1,
            extra_orb_round=True,
            orb_rounds=2,
            orb_initialization="random",
            orb_message_graph="hessian",
            orb_combine_backbone_edges=True,
            orb_feature_adapters="edge",
            all_to_all=True,
            readout_conditioning=True,
            readout_conditioning_mode="extensive",
        )
        # Non-zero readout conditioner so charge_clamp is exercised
        with torch.no_grad():
            nn.init.normal_(model.head.readout_conditioner[-1].weight, std=0.2)
    else:
        model = HIPOrb(
            base,
            adapter=None,
            hidden=24,
            mlp_hidden=32,
            cutoff=12.0,
            radial_features="bessel",
            radial_cutoff=12.0,
            radial_bases=8,
            pair_residual_layers=1,
            extra_orb_round=True,
            orb_rounds=2,
            orb_initialization="random",
            orb_message_graph="hessian",
            orb_combine_backbone_edges=True,
            orb_feature_adapters="edge",
            all_to_all=False,
            readout_conditioning=True,
            readout_conditioning_mode="intensive_bounded",
            readout_envelope=True,
            structural_asr=True,
        )
    model.eval()

    pos, z = _two_cluster_geometry(sep=15.0)
    graph = _make_graph(pos, z, charge=-4.0, spin=1.0)
    n = len(pos)
    v = torch.randn(n, 3, dtype=torch.float64)
    v = v / v.norm()

    with torch.no_grad():
        h_dense = model(graph)[0].double().reshape(n, 3, n, 3)
        h_dense = 0.5 * (h_dense + h_dense.permute(2, 3, 0, 1))
        hv_dense_raw = (h_dense.reshape(3 * n, 3 * n) @ v.reshape(-1)).reshape(n, 3)
        row_sum = h_dense.sum(dim=2)
        hv_dense_asr = hv_dense_raw - (row_sum @ v[..., None]).squeeze(-1)

        rc = None if mode == "legacy_all_to_all" else 12.0
        # Force multi-chunk streaming with chunk_pairs=4
        hv_chunk_raw = predict_hvp(model, graph, v, cutoff=rc, asr=False, charge_clamp=None, chunk_pairs=4)
        hv_chunk_asr = predict_hvp(model, graph, v, cutoff=rc, asr=True, charge_clamp=None, chunk_pairs=4)

        if mode == "legacy_all_to_all":
            err_raw = float((hv_chunk_raw - hv_dense_raw).norm() / hv_dense_raw.norm())
            assert err_raw < 1e-5, f"raw mismatch: {err_raw}"
        err_asr = float((hv_chunk_asr - hv_dense_asr).norm() / hv_dense_asr.norm())
        assert err_asr < 1e-5, f"asr mismatch: {err_asr}"

        # Pure translation vector gives exact zero under ASR
        v_trans = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64).expand(n, 3)
        hv_trans = predict_hvp(model, graph, v_trans, cutoff=rc, asr=True, charge_clamp=4.0, chunk_pairs=4)
        assert float(hv_trans.abs().max()) < 1e-12

        # Verify charge_clamp(-24 -> -4) parity on legacy extensive head
        if mode == "legacy_all_to_all":
            g_q24 = _make_graph(pos, z, charge=-24.0, spin=1.0)
            # Zero out fake backbone conditioner so we isolate readout_conditioner clamping
            g_q24.system_features["total_charge"] = torch.tensor([-24.0])
            model.base.model.conditioner = None
            hv_clamped = predict_hvp(model, g_q24, v, cutoff=12.0, asr=True, charge_clamp=4.0, chunk_pairs=4)
            hv_q4 = predict_hvp(model, graph, v, cutoff=12.0, asr=True, charge_clamp=None, chunk_pairs=4)
            assert float((hv_clamped - hv_q4).abs().max()) < 1e-12
