"""HIP-Orb: O(3)-equivariant Cartesian Hessian head on frozen OrbMol-v2.

Every atom carries a global Cartesian state of shape ``(N, 12, C)``:
  - ``0..8``: parity-even 3x3 matrix X (transforming as Q X Q^T for Q in O(3))
  - ``9..11``: parity-odd 3D polar vector p (transforming as Q p for Q in O(3))
Combined with undirected parity-split pair readout (< 12 A), short-range charge-flux
polarization (< 6 A), analytical damped Coulomb, and ZBL nuclear repulsion.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import math
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from hip_orb.block_layout import assemble, layout
from hip_orb.kernels.cartesian import (
    BidirectionalCSR,
    build_bidirectional_csr,
    cartesian_undir_pair_block_v2_split,
    cartesian_undir_pair_cf_v2,
    cartesian_undir_pair_invariants_v2,
    csr_cartesian_mp,
    csr_cat_edge_traces,
    csr_pair_feature_gather,
    unique_index_select,
)
from hip_orb.physics.coulomb import fixed_charge_blocks
from hip_orb.physics.zbl import zbl_pair_blocks

DEFAULT_HF_REPO_ID = "andreasburger/HIP-OrbMol-OMol25"
DEFAULT_HF_FILENAME = "checkpoints/hip-orb-dft/head.pt"


def poly_envelope(r: torch.Tensor, cutoff: float) -> torch.Tensor:
    """C^2 smooth quintic cutoff: 1 - 10 t^3 + 15 t^4 - 6 t^5 for t = r / cutoff < 1."""
    t = (r / cutoff).clamp(min=0.0, max=1.0)
    t3 = t * t * t
    env = 1.0 - t3 * (10.0 - t * (15.0 - 6.0 * t))
    return env * (r < cutoff).to(r.dtype)


class RadialBesselInvR(nn.Module):
    """Smooth radial basis combining trainable Bessel sines, rational inverse powers, and log(1+r)."""

    def __init__(self, cutoff: float, num_bessel: int = 16, num_invr: int = 8):
        super().__init__()
        self.cutoff = float(cutoff)
        freqs = torch.arange(1, num_bessel + 1, dtype=torch.float32) * (math.pi / self.cutoff)
        self.freqs = nn.Parameter(freqs)
        centers = torch.linspace(0.8, 5.0, num_invr)
        self.register_buffer("invr_scales", centers)
        self.out_dim = num_bessel + num_invr + 1

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        r_safe = r.clamp_min(1e-4).unsqueeze(-1)
        bessel = torch.sin(self.freqs * r_safe) / (r_safe / self.cutoff + 0.1)
        invr = 1.0 / (1.0 + (r_safe / self.invr_scales).square())
        log_r = torch.log1p(r_safe)
        return torch.cat((bessel, invr, log_r), dim=-1)


def shape_known_conditioning(self, batch):
    """Preserve OrbMol-v2 charge/spin conditioning math with shape-known repeat_interleave."""
    assert (
        batch.system_features is not None
        and "total_charge" in batch.system_features
        and "spin_multiplicity" in batch.system_features
    )
    combined = torch.cat(
        (
            self.charge_embedding(batch.system_features["total_charge"]),
            self.spin_embedding(batch.system_features["spin_multiplicity"]),
        ),
        dim=-1,
    )
    nodes = (
        combined.repeat_interleave(
            batch.n_node, dim=0, output_size=batch.node_features["positions"].shape[0]
        )
        if self.emits_node_embs
        else None
    )
    edges = (
        combined.repeat_interleave(batch.n_edge, dim=0, output_size=batch.senders.shape[0])
        if self.emits_edge_embs
        else None
    )
    return nodes, edges

def _decompose_3x3_and_p(h: torch.Tensor):
    """Decompose (N, 12, C) into trace s (N, 1, C), skew A (N, 9, C), sym-traceless S (N, 9, C), polar p (N, 3, C)."""
    x = h[:, :9, :]
    p = h[:, 9:12, :]
    s = (x[:, 0:1, :] + x[:, 4:5, :] + x[:, 8:9, :]) * (1.0 / 3.0)

    # Transpose permutation of flattened 3x3 row-major indices: [0, 3, 6, 1, 4, 7, 2, 5, 8]
    xt = x[:, (0, 3, 6, 1, 4, 7, 2, 5, 8), :]
    a_mat = 0.5 * (x - xt)
    s_mat = 0.5 * (x + xt)
    # Subtract trace from diagonal slots 0, 4, 8
    d0 = s_mat[:, 0:1, :] - s
    d4 = s_mat[:, 4:5, :] - s
    d8 = s_mat[:, 8:9, :] - s
    s_trless = torch.cat(
        (
            d0,
            s_mat[:, 1:4, :],
            d4,
            s_mat[:, 5:8, :],
            d8,
        ),
        dim=1,
    )
    return s, a_mat, s_trless, p


class _FusedRMSNorm(nn.RMSNorm):
    """nn.RMSNorm subclass that casts weight to input.dtype so BF16 autocast dispatches to fused CUDA kernel."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(x.dtype) if self.weight is not None else None
        return F.rms_norm(x, self.normalized_shape, w, self.eps)


class CartesianEquivariantRMSNorm(nn.Module):
    """O(3)-equivariant RMS normalization across channels separately for trace (0+), skew (1+), sym0 (2+), polar (1-)."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.g0 = nn.Parameter(torch.ones(1, 1, channels))
        self.g1 = nn.Parameter(torch.ones(1, 1, channels))
        self.g2 = nn.Parameter(torch.ones(1, 1, channels))
        self.gp = nn.Parameter(torch.ones(1, 1, channels))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float() if h.dtype in (torch.float16, torch.bfloat16) else h
        s, a_mat, s_mat, p = _decompose_3x3_and_p(hf)

        rms0 = s.square().mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        rms1 = a_mat.square().sum(dim=1, keepdim=True).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        rms2 = s_mat.square().sum(dim=1, keepdim=True).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        rmsp = p.square().sum(dim=1, keepdim=True).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()

        s_n = s * rms0 * self.g0
        x_out = a_mat * (rms1 * self.g1) + s_mat * (rms2 * self.g2)
        # Add normalized trace to diagonal slots 0, 4, 8
        x0 = x_out[:, 0:1, :] + s_n
        x4 = x_out[:, 4:5, :] + s_n
        x8 = x_out[:, 8:9, :] + s_n
        x_full = torch.cat((x0, x_out[:, 1:4, :], x4, x_out[:, 5:8, :], x8), dim=1)
        p_full = p * (rmsp * self.gp)
        return torch.cat((x_full, p_full), dim=1).to(h.dtype)


class CartesianEquivariantLinear(nn.Module):
    """Most general O(3)-equivariant channel-mixing linear layer on (N, 12, C) via 4 Tensor-Core GEMMs."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.w2 = nn.Linear(in_channels, out_channels, bias=False)
        self.w1_diff = nn.Linear(in_channels, out_channels, bias=False)
        self.w0_diff = nn.Linear(in_channels, out_channels, bias=False)
        self.wp = nn.Linear(in_channels, out_channels, bias=False)
        # Match variance across irreps at init
        with torch.no_grad():
            self.w1_diff.weight.mul_(0.5)
            self.w0_diff.weight.mul_(0.5)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (N, 12, C_in)
        x = h[:, :9, :]
        p = h[:, 9:12, :]

        # Base GEMM on all 9 matrix slots: (N, 9, C_out)
        base = self.w2(x)
        # Skew correction on 3 independent skew entries (01, 02, 12)
        a3 = torch.stack(
            (
                0.5 * (x[:, 1, :] - x[:, 3, :]),
                0.5 * (x[:, 2, :] - x[:, 6, :]),
                0.5 * (x[:, 5, :] - x[:, 7, :]),
            ),
            dim=1,
        )
        da = self.w1_diff(a3)  # (N, 3, C_out)
        # Trace correction on 1 scalar trace entry
        tr = ((x[:, 0, :] + x[:, 4, :] + x[:, 8, :]) * (1.0 / 3.0)).unsqueeze(1)
        ds = self.w0_diff(tr)  # (N, 1, C_out)

        c0 = base[:, 0:1, :] + ds
        c1 = base[:, 1:2, :] + da[:, 0:1, :]
        c2 = base[:, 2:3, :] + da[:, 1:2, :]
        c3 = base[:, 3:4, :] - da[:, 0:1, :]
        c4 = base[:, 4:5, :] + ds
        c5 = base[:, 5:6, :] + da[:, 2:3, :]
        c6 = base[:, 6:7, :] - da[:, 1:2, :]
        c7 = base[:, 7:8, :] - da[:, 2:3, :]
        c8 = base[:, 8:9, :] + ds

        p_out = self.wp(p)
        return torch.cat((c0, c1, c2, c3, c4, c5, c6, c7, c8, p_out), dim=1)


class CartesianAtomFFN(nn.Module):
    """Intra-atom O(3)-equivariant 3x3 matrix product + polar tensor product + gated channel FFN."""

    def __init__(self, channels: int, hidden_mult: int = 2):
        super().__init__()
        self.norm = CartesianEquivariantRMSNorm(channels)
        self.lin_u = CartesianEquivariantLinear(channels, channels)
        self.lin_w = CartesianEquivariantLinear(channels, channels)
        self.lin_skip = CartesianEquivariantLinear(channels, channels)
        self.lin_quad = CartesianEquivariantLinear(channels, channels)

        mid = channels * hidden_mult
        self.scalar_mlp = nn.Sequential(
            nn.Linear(6 * channels, mid),
            nn.SiLU(),
            nn.Linear(mid, 5 * channels),  # d_trace, g1, g2, gp, g_quad
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (N, 12, C)
        hn = self.norm(h)
        s_n, a_n, sm_n, p_n = _decompose_3x3_and_p(hn)

        u = self.lin_u(hn)
        w = self.lin_w(hn)

        # On-site 3x3 matrix product + polar outer product: (N, C, 3, 3)
        n, _, c = h.shape
        xu = u[:, :9, :].permute(0, 2, 1).reshape(n, c, 3, 3)
        xw = w[:, :9, :].permute(0, 2, 1).reshape(n, c, 3, 3)
        pu = u[:, 9:12, :].permute(0, 2, 1)  # (N, C, 3)
        pw = w[:, 9:12, :].permute(0, 2, 1)

        m_prod = torch.matmul(xu, xw) + pu[:, :, :, None] * pw[:, :, None, :]
        q_prod = torch.matmul(xu, pw.unsqueeze(-1)).squeeze(-1)  # (N, C, 3)

        tr_m = m_prod.diagonal(dim1=-2, dim2=-1).mean(dim=-1)  # (N, C)
        dot_p = (pu * pw).sum(dim=-1)  # (N, C)
        norm_a = a_n.square().sum(dim=1)
        norm_s = sm_n.square().sum(dim=1)
        norm_p = p_n.square().sum(dim=1)

        s_in = torch.cat((s_n.squeeze(1), norm_a, norm_s, norm_p, tr_m, dot_p), dim=-1)
        d_tr, g1, g2, gp, gq = self.scalar_mlp(s_in).chunk(5, dim=-1)

        quad_h = torch.cat((m_prod.reshape(n, c, 9), q_prod), dim=-1).permute(0, 2, 1)
        mixed = self.lin_skip(hn) + self.lin_quad(quad_h) * gq.unsqueeze(1)
        s_m, a_m, sm_m, p_m = _decompose_3x3_and_p(mixed)

        s_new = s_m + d_tr.unsqueeze(1)
        x_body = a_m * g1.unsqueeze(1) + sm_m * g2.unsqueeze(1)
        x0 = x_body[:, 0:1, :] + s_new
        x4 = x_body[:, 4:5, :] + s_new
        x8 = x_body[:, 8:9, :] + s_new
        delta = torch.cat((x0, x_body[:, 1:4, :], x4, x_body[:, 5:8, :], x8, p_m * gp.unsqueeze(1)), dim=1)
        return h + delta


class CartesianMessageBlock(nn.Module):
    """Pure-Cartesian O(3) message passing powered by zero-atomic CSR Triton kernel."""

    def __init__(
        self,
        channels: int,
        edge_cond_dim: int,
        cutoff: float = 7.0,
        avg_degree: float = 16.0,
    ):
        super().__init__()
        self.channels = channels
        self.cutoff = float(cutoff)
        self.inv_sqrt_deg = 1.0 / math.sqrt(avg_degree)
        self.norm = CartesianEquivariantRMSNorm(channels)
        self.src_lin = CartesianEquivariantLinear(channels, channels)
        self.dst_lin = CartesianEquivariantLinear(channels, channels)
        self.agg_lin = CartesianEquivariantLinear(channels, channels)

        # Edge MLP maps edge_cond + endpoint scalar traces (2C) -> 8C gate channels
        self.edge_mlp = nn.Sequential(
            _FusedRMSNorm(edge_cond_dim + 2 * channels),
            nn.Linear(edge_cond_dim + 2 * channels, 3 * channels),
            nn.SiLU(),
            nn.Linear(3 * channels, 8 * channels),
        )
        with torch.no_grad():
            self.edge_mlp[-1].weight.mul_(0.5)
            self.edge_mlp[-1].bias.zero_()
        self.ffn = CartesianAtomFFN(channels)

    def forward(
        self,
        h: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_u: torch.Tensor,
        edge_cond: torch.Tensor,
        env: torch.Tensor,
        csr: BidirectionalCSR,
    ) -> torch.Tensor:
        if csr.num_edges == 0:
            return self.ffn(h)

        c = self.channels
        hn = self.norm(h)
        u_node = self.src_lin(hn)
        v_node = self.dst_lin(hn)

        # Endpoint scalar traces (N, C) -> fused zero-atomic CSR concatenation onto edges
        tr_node = (hn[:, 0, :] + hn[:, 4, :] + hn[:, 8, :]) * (1.0 / 3.0)
        g_in = csr_cat_edge_traces(edge_cond, tr_node, src, dst, csr)
        scale = (env * self.inv_sqrt_deg)[:, None, None]
        gates = self.edge_mlp(g_in).reshape(-1, 8, c) * scale.to(h.dtype)

        agg = csr_cartesian_mp(u_node, v_node, gates, edge_u, csr)
        return self.ffn(h + self.agg_lin(agg))


def _empty_csr(device: torch.device, num_nodes: int) -> BidirectionalCSR:
    z_ptr = torch.zeros(num_nodes + 1, device=device, dtype=torch.int32)
    z_empty = torch.empty(0, device=device, dtype=torch.int32)
    return BidirectionalCSR(num_nodes, 0, z_ptr, z_empty, z_empty, z_ptr, z_empty, z_empty)




class CartesianPairReadout(nn.Module):
    """Undirected parity-split O(3)-equivariant Cartesian pair readout (< 12 A) and charge-flux (< 6 A)."""

    def __init__(
        self,
        channels: int,
        cond_even_dim: int,
        cond_odd_dim: int,
        hidden: int = 512,
        predict_charge_flux: bool = True,
    ):
        super().__init__()
        self.channels = int(channels)
        self.predict_charge_flux = bool(predict_charge_flux)
        self.b_scale = 1.0 / math.sqrt(12.0 * channels)
        self.q_scale = 1.0 / math.sqrt(4.0 * channels)

        self.norm = CartesianEquivariantRMSNorm(channels)
        self.read_lin = CartesianEquivariantLinear(channels, channels)

        self.even_norm = _FusedRMSNorm(9 * channels)
        self.odd_norm = _FusedRMSNorm(5 * channels)
        self.inv_even_proj = nn.Linear(9 * channels, hidden, bias=True)
        self.inv_odd_proj = nn.Linear(5 * channels, hidden, bias=False)

        self.cond_even_mlp = nn.Sequential(
            _FusedRMSNorm(cond_even_dim),
            nn.Linear(cond_even_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * hidden),
        )
        self.cond_odd_norm = _FusedRMSNorm(cond_odd_dim)
        self.cond_odd_proj = nn.Linear(cond_odd_dim, hidden, bias=False)

        self.mid_mlp = nn.Sequential(
            _FusedRMSNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

        self.out_sym = nn.Linear(hidden, 2 + 5 * channels)
        self.out_asym = nn.Linear(hidden, 7 * channels)
        self.out_cf = nn.Linear(hidden, 1 + 4 * channels) if self.predict_charge_flux else None

        with torch.no_grad():
            self.cond_even_mlp[-1].weight.mul_(0.2)
            self.cond_even_mlp[-1].bias.zero_()
            self.mid_mlp[-1].weight.mul_(0.2)
            self.mid_mlp[-1].bias.zero_()
            self.out_sym.weight.mul_(0.2)
            self.out_sym.bias.zero_()
            self.out_asym.weight.mul_(0.2)
            self.out_asym.bias.zero_()
            if self.out_cf is not None:
                self.out_cf.weight.zero_()
                self.out_cf.bias.zero_()

    def project_nodes(self, h: torch.Tensor) -> torch.Tensor:
        return self.read_lin(self.norm(h))

    def _eval_pair_mlps(
        self,
        inv_even: torch.Tensor,
        inv_odd: torch.Tensor,
        cond_even: torch.Tensor,
        cond_odd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c_bias, c_gate = self.cond_even_mlp(cond_even).chunk(2, dim=-1)
        c_odd = self.cond_odd_proj(self.cond_odd_norm(cond_odd))

        gate = 1.0 + c_gate
        h_plus = (self.inv_even_proj(self.even_norm(inv_even)) + c_bias) * gate
        h_minus = (self.inv_odd_proj(self.odd_norm(inv_odd)) + c_odd) * gate

        z_both = F.silu(torch.cat((h_plus + h_minus, h_plus - h_minus), dim=0))
        z_both = z_both + self.mid_mlp(z_both)
        z_ij, z_ji = z_both.chunk(2, dim=0)
        z_plus = 0.5 * (z_ij + z_ji)

        raw_sym = self.out_sym(z_plus)
        direct = raw_sym[:, :2].float()
        w_sym = raw_sym[:, 2:].contiguous()
        w_asym = self.out_asym(z_both)
        return direct, w_sym, w_asym, z_ij, z_ji

    def forward_projected_undirected(
        self,
        hp: torch.Tensor,
        pair_i: torch.Tensor,
        pair_j: torch.Tensor,
        pair_r: torch.Tensor,
        pair_u: torch.Tensor,
        cond_even: torch.Tensor,
        cond_odd: torch.Tensor,
        read_csr: BidirectionalCSR,
        *,
        cf_cutoff: float,
        n_atoms: int,
    ):
        p = int(pair_i.numel())
        if p == 0:
            return hp.new_zeros((0, 3, 3), dtype=torch.float32), None

        inv_even, inv_odd = cartesian_undir_pair_invariants_v2(hp, pair_i, pair_j, pair_u, read_csr)
        mlp_fn = getattr(self, "_compiled_pair_mlps", None)
        if mlp_fn is not None and bool(torch.backends.cuda.matmul.allow_tf32):
            direct, w_sym, w_asym, z_ij, z_ji = mlp_fn(inv_even, inv_odd, cond_even, cond_odd)
        else:
            direct, w_sym, w_asym, z_ij, z_ji = self._eval_pair_mlps(inv_even, inv_odd, cond_even, cond_odd)

        b_mat = (
            cartesian_undir_pair_block_v2_split(hp, w_sym, w_asym, pair_i, pair_j, pair_u, read_csr)
            * self.b_scale
        )
        u32 = pair_u.float()
        eye = torch.eye(3, device=hp.device, dtype=torch.float32)[None]
        e2 = u32[:, :, None] * u32[:, None, :] - (1.0 / 3.0) * eye
        b_mat = b_mat + direct[:, 0, None, None] * eye + direct[:, 1, None, None] * e2

        cf_data = None
        if self.predict_charge_flux and self.out_cf is not None:
            cf_idx = torch.nonzero(pair_r < cf_cutoff, as_tuple=False).reshape(-1)
            if cf_idx.numel() > 0:
                p_cf = int(cf_idx.numel())
                cf_i = pair_i.index_select(0, cf_idx)
                cf_j = pair_j.index_select(0, cf_idx)
                cf_r = pair_r.index_select(0, cf_idx)
                cf_u = pair_u.index_select(0, cf_idx)
                cf_csr = (
                    build_bidirectional_csr(cf_i, cf_j, n_atoms)
                    if torch.is_grad_enabled()
                    else _empty_csr(hp.device, n_atoms)
                )
                z_cf_ij = unique_index_select(z_ij, cf_idx)
                z_cf_ji = unique_index_select(z_ji, cf_idx)
                raw_cf = self.out_cf(torch.cat((z_cf_ij, z_cf_ji), dim=0))
                raw_cf_ij, raw_cf_ji = raw_cf.split(p_cf, dim=0)
                d_cf_ij = raw_cf_ij[:, 0:1].float()
                d_cf_ji = raw_cf_ji[:, 0:1].float()
                w_cf = torch.cat((raw_cf_ij[:, 1:], raw_cf_ji[:, 1:]), dim=-1)
                q_ij, q_ji = cartesian_undir_pair_cf_v2(hp, w_cf, cf_i, cf_j, cf_u, cf_csr)
                u_cf32 = cf_u.float()
                q_ij = q_ij * self.q_scale + d_cf_ij * u_cf32
                q_ji = q_ji * self.q_scale - d_cf_ji * u_cf32
                cf_env = poly_envelope(cf_r.float(), cf_cutoff)
                q_ij_env = q_ij * cf_env[:, None]
                q_ji_env = q_ji * cf_env[:, None]
                cf_data = (
                    torch.cat((cf_i, cf_j), dim=0),
                    torch.cat((cf_j, cf_i), dim=0),
                    torch.cat((q_ij_env, q_ji_env), dim=0),
                )
            elif torch.is_grad_enabled():
                zero_touch = 0.0 * sum(p_t.sum() for p_t in self.out_cf.parameters())
                b_mat = b_mat + zero_touch.float()

        return b_mat, cf_data

    def forward(
        self,
        h: torch.Tensor,
        pair_i: torch.Tensor,
        pair_j: torch.Tensor,
        pair_r: torch.Tensor,
        pair_u: torch.Tensor,
        cond_even: torch.Tensor,
        cond_odd: torch.Tensor,
        read_csr: BidirectionalCSR,
        *,
        cf_cutoff: float,
    ):
        hp = self.project_nodes(h)
        return self.forward_projected_undirected(
            hp,
            pair_i,
            pair_j,
            pair_r,
            pair_u,
            cond_even,
            cond_odd,
            read_csr,
            cf_cutoff=cf_cutoff,
            n_atoms=int(h.shape[0]),
        )


CartesianPairReadoutV2 = CartesianPairReadout


class HIPOrbHead(nn.Module):
    """O(3)-equivariant Cartesian Hessian head with analytical ZBL and polarizable Coulomb."""

    def __init__(
        self,
        orb_latent_dim: int = 256,
        channels: int = 256,
        num_layers: int = 3,
        msg_cutoff: float = 7.0,
        readout_cutoff: float = 12.0,
        decay_scale: float = 3.5,
        charge_flux_cutoff: float = 6.0,
        use_charge_flux: bool = True,
        use_zbl: bool = True,
        num_orb_layers: int = 3,
        readout_hidden: int = 512,
        use_bf16_gemms: bool = False,
        readout_version: int = 2,
    ):
        super().__init__()
        if int(readout_version) != 2:
            raise ValueError("Only HIP-Orb (readout_version=2) is supported on main")
        self.orb_latent_dim = int(orb_latent_dim)
        self.channels = int(channels)
        self.num_layers = int(num_layers)
        self.msg_cutoff = float(msg_cutoff)
        self.readout_cutoff = float(readout_cutoff)
        self.decay_scale = float(decay_scale)
        self.charge_flux_cutoff = float(charge_flux_cutoff)
        self.use_charge_flux = bool(use_charge_flux)
        self.use_zbl = bool(use_zbl)
        self.num_orb_layers = int(num_orb_layers)
        self.use_bf16_gemms = bool(use_bf16_gemms)
        self.readout_version = 2
        self.born_huang_basis = False
        self.charge_response_v2 = False
        self.translation_projection = False

        self.config = {
            "head_type": "cartesian_tensor_o3",
            "latent_dim": self.orb_latent_dim,
            "channels": self.channels,
            "num_layers": self.num_layers,
            "msg_cutoff": self.msg_cutoff,
            "cutoff": self.readout_cutoff,
            "decay_scale": self.decay_scale,
            "charge_flux_cutoff": self.charge_flux_cutoff,
            "use_charge_flux": self.use_charge_flux,
            "use_zbl": self.use_zbl,
            "num_orb_layers": self.num_orb_layers,
            "readout_hidden": int(readout_hidden),
            "readout_version": 2,
            "structural_asr": True,
        }

        self.register_buffer("orb_node_gates", torch.ones(self.num_orb_layers, self.orb_latent_dim))
        self.register_buffer("orb_edge_gate", torch.ones(self.orb_latent_dim))
        self.register_buffer("gates_calibrated", torch.tensor(False, dtype=torch.bool))

        self.atom_emb = nn.Embedding(119, 64)
        self.orb_node_norms = nn.ModuleList(
            nn.RMSNorm(self.orb_latent_dim) for _ in range(self.num_orb_layers)
        )
        self.orb_edge_norm = nn.RMSNorm(self.orb_latent_dim)
        self.orb_edge_proj = nn.Linear(self.orb_latent_dim, 64, bias=False)

        node_in_dim = 64 + self.num_orb_layers * self.orb_latent_dim + 6
        self.node_init_mlp = nn.Sequential(
            nn.Linear(node_in_dim, 2 * self.channels),
            nn.SiLU(),
            nn.Linear(2 * self.channels, 3 * self.channels),
        )

        self.msg_radial = RadialBesselInvR(self.msg_cutoff, num_bessel=16, num_invr=8)
        self.read_radial = RadialBesselInvR(self.readout_cutoff, num_bessel=20, num_invr=10)

        msg_cond_dim = self.msg_radial.out_dim + 64 * 4 + 5
        self.blocks = nn.ModuleList(
            CartesianMessageBlock(self.channels, msg_cond_dim, cutoff=self.msg_cutoff)
            for _ in range(self.num_layers)
        )

        cond_even_dim = self.read_radial.out_dim + 64 * 2 + 3
        cond_odd_dim = 64 * 2 + 2
        self.pair_readout = CartesianPairReadout(
            self.channels,
            cond_even_dim=cond_even_dim,
            cond_odd_dim=cond_odd_dim,
            hidden=readout_hidden,
            predict_charge_flux=self.use_charge_flux,
        )

    def enable_compiled_submodules(self) -> None:
        """Compile pure-PyTorch node FFN / equivariant linear / norm / readout MLP blocks in-place."""
        self._compiled_mods: list[nn.Module] = []
        for blk in self.blocks:
            for m in (blk.norm, blk.src_lin, blk.dst_lin, blk.agg_lin, blk.ffn):
                m.compile(dynamic=True)
                self._compiled_mods.append(m)
        for m in (self.pair_readout.norm, self.pair_readout.read_lin):
            m.compile(dynamic=True)
            self._compiled_mods.append(m)
        self.pair_readout._compiled_pair_mlps = torch.compile(
            self.pair_readout._eval_pair_mlps, dynamic=True
        )

    def _compute_electrostatics(
        self,
        positions: torch.Tensor,
        charges: torch.Tensor,
        i: torch.Tensor,
        j: torch.Tensor,
        sizes: list[int],
        node_owner: torch.Tensor,
        constant: float,
        sizes_gpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_atoms = positions.shape[0]
        dtype = positions.dtype
        device = positions.device
        phi = torch.zeros(n_atoms, device=device, dtype=dtype)
        efield = torch.zeros((n_atoms, 3), device=device, dtype=dtype)
        if i.numel() == 0:
            return phi, efield
        delta = positions[i] - positions[j]
        r = delta.norm(dim=-1).clamp_min(1e-8)
        inv_r = 1.0 / r
        inv_r3 = inv_r * inv_r * inv_r
        qi, qj = charges[i], charges[j]
        k = float(constant)
        phi.index_add_(0, i, k * qj * inv_r)
        phi.index_add_(0, j, k * qi * inv_r)
        n_sys = len(sizes)
        if sizes_gpu is not None:
            sys_counts = sizes_gpu.to(dtype=dtype).clamp_min(1.0)
        else:
            sys_counts = torch.tensor(sizes, device=device, dtype=dtype).clamp_min(1.0)
        sys_sum = torch.zeros(n_sys, device=device, dtype=dtype).index_add_(0, node_owner, phi)
        phi_centered = phi - (sys_sum / sys_counts)[node_owner]
        efield.index_add_(0, i, (k * qj * inv_r3)[:, None] * delta)
        efield.index_add_(0, j, -(k * qi * inv_r3)[:, None] * delta)
        return phi_centered, efield


    def _charge_flux_hessian_blocks(
        self,
        positions: torch.Tensor,
        charges: torch.Tensor,
        sizes: list[int],
        node_owner: torch.Tensor,
        i_all: torch.Tensor,
        j_all: torch.Tensor,
        cf_src: torch.Tensor,
        cf_dst: torch.Tensor,
        cf_vec: torch.Tensor,
        constant: float,
        sizes_gpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact analytical polarization Hessian blocks from predicted d q_a / d x_b."""
        n_total = positions.shape[0]
        orig_dtype = positions.dtype
        device = positions.device
        if cf_src.numel() == 0:
            return positions.new_zeros((i_all.numel(), 3, 3)), positions.new_zeros((n_total, 3, 3))

        with torch.amp.autocast(device_type=device.type, enabled=False):
            from hip_orb.kernels.cartesian import unique_index_select

            pos = positions.float() if orig_dtype in (torch.float16, torch.bfloat16) else positions
            q_all = charges.to(pos.dtype)
            gv_all = cf_vec.to(pos.dtype)
            k_const = float(constant)
            n_mols = len(sizes)
            n_max = max(sizes)

            def _eval_padded_bucket(
                b_mols: int,
                b_max: int,
                b_sizes_t: torch.Tensor,
                edge_mol: torch.Tensor,
                edge_la_src: torch.Tensor,
                edge_la_dst: torch.Tensor,
                edge_gv: torch.Tensor,
                node_mol: torch.Tensor,
                node_la: torch.Tensor,
                node_pos: torch.Tensor,
                node_q: torch.Tensor,
            ) -> torch.Tensor:
                """Evaluate (B, b_max, b_max, 3, 3) polarization Hessian blocks using zero-atomic 1D ops."""
                d_idx = torch.arange(b_max, device=device, dtype=torch.long)
                diag_lin = (d_idx * b_max + d_idx)[None, :, None].expand(b_mols, b_max, 3)

                lin_e = (edge_mol * b_max + edge_la_src) * b_max + edge_la_dst
                J_flat = pos.new_zeros((b_mols * b_max * b_max, 3)).index_add(0, lin_e, edge_gv)
                J = J_flat.reshape(b_mols, b_max, b_max, 3)
                J = J.reshape(b_mols, b_max * b_max, 3).scatter(1, diag_lin, -J.sum(dim=2)).reshape(
                    b_mols, b_max, b_max, 3
                )

                valid_1d = (d_idx[None, :] < b_sizes_t[:, None]).to(pos.dtype)
                denom = b_sizes_t[:, None, None, None].to(pos.dtype).clamp_min(1.0)
                J = (J - J.sum(dim=1, keepdim=True) / denom) * (
                    valid_1d[:, :, None, None] * valid_1d[:, None, :, None]
                )

                node_lin = node_mol * b_max + node_la
                pos_pad = pos.new_zeros((b_mols * b_max, 3)).index_copy(0, node_lin, node_pos).reshape(
                    b_mols, b_max, 3
                )
                q_pad = pos.new_zeros((b_mols * b_max,)).index_copy(0, node_lin, node_q).reshape(b_mols, b_max)

                diff = pos_pad[:, :, None, :] - pos_pad[:, None, :, :]
                off_valid = ((valid_1d[:, :, None] * valid_1d[:, None, :]) > 0.5) & (
                    d_idx[:, None] != d_idx[None, :]
                )[None, :, :]
                dist = diff.norm(dim=-1)
                inv_r = torch.where(off_valid, 1.0 / dist.clamp_min(1e-8), torch.zeros_like(dist))
                K_coul = k_const * inv_r
                inv_r3 = inv_r * inv_r * inv_r
                G_phi = k_const * q_pad[:, None, :, None] * diff * inv_r3[:, :, :, None]
                G_phi = G_phi.reshape(b_mols, b_max * b_max, 3).scatter(
                    1, diag_lin, -G_phi.sum(dim=2)
                ).reshape(b_mols, b_max, b_max, 3)

                J_mat = J.reshape(b_mols, b_max, 3 * b_max)
                G_mat = G_phi.reshape(b_mols, b_max, 3 * b_max)
                KJ = torch.bmm(K_coul, J_mat) + G_mat
                H_pol = torch.bmm(J_mat.transpose(1, 2), KJ) + torch.bmm(G_mat.transpose(1, 2), J_mat)
                return H_pol.reshape(b_mols, b_max, 3, b_max, 3).permute(0, 1, 3, 2, 4).contiguous()

            def _eval_single_mol(
                n: int,
                sa: torch.Tensor,
                sb: torch.Tensor,
                gv: torch.Tensor,
                pos_m: torch.Tensor,
                q_m: torch.Tensor,
            ) -> torch.Tensor:
                d_idx = torch.arange(n, device=device, dtype=torch.long)
                diag_lin = (d_idx * n + d_idx)[:, None].expand(n, 3)
                lin_e = sa * n + sb
                J = pos.new_zeros((n * n, 3)).index_add(0, lin_e, gv).reshape(n, n, 3)
                J = J.reshape(n * n, 3).scatter(0, diag_lin, -J.sum(dim=1)).reshape(n, n, 3)
                J = J - J.mean(dim=0, keepdim=True)
                J_mat = J.reshape(n, 3 * n)

                diff = pos_m[:, None, :] - pos_m[None, :, :]
                dist = diff.norm(dim=-1)
                inv_r = torch.where(dist > 0, 1.0 / dist.clamp_min(1e-8), torch.zeros_like(dist))
                K_coul = k_const * inv_r
                inv_r3 = inv_r * inv_r * inv_r
                G_phi = k_const * q_m[None, :, None] * diff * inv_r3[:, :, None]
                G_phi = G_phi.reshape(n * n, 3).scatter(0, diag_lin, -G_phi.sum(dim=1)).reshape(n, n, 3)
                G_phi_mat = G_phi.reshape(n, 3 * n)

                KJ = K_coul @ J_mat + G_phi_mat
                H_pol = J_mat.T @ KJ + G_phi_mat.T @ J_mat
                return H_pol.reshape(n, 3, n, 3).permute(0, 2, 1, 3).contiguous()

            # Avoid O(B * n_max^3) padding waste when 1-3 large molecules share a batch with many small molecules!
            # Only use single uniform padded bmm when average cubic work is at least 50% of padded cubic work.
            sum_n3 = sum(n * n * n for n in sizes)
            padded_n3 = n_mols * n_max * n_max * n_max
            if n_mols > 1 and n_mols * n_max * n_max <= 8_000_000 and (n_max <= 72 or 2 * sum_n3 >= padded_n3):
                sizes_t = sizes_gpu if sizes_gpu is not None else torch.tensor(sizes, device=device, dtype=torch.long)
                offsets = F.pad(sizes_t.cumsum(0), (1, 0))[:-1]
                local_atom = torch.arange(n_total, device=device, dtype=torch.long) - offsets[node_owner]
                mol_e = node_owner.index_select(0, cf_src)
                H_pol_flat = _eval_padded_bucket(
                    n_mols,
                    n_max,
                    sizes_t,
                    mol_e,
                    local_atom.index_select(0, cf_src),
                    local_atom.index_select(0, cf_dst),
                    gv_all,
                    node_owner,
                    local_atom,
                    pos,
                    q_all,
                ).reshape(-1, 3, 3)

                lin_diag = (node_owner * n_max + local_atom) * n_max + local_atom
                diag_out = unique_index_select(H_pol_flat, lin_diag)
                if i_all.numel() > 0:
                    pair_mol = node_owner.index_select(0, i_all)
                    la_i = local_atom.index_select(0, i_all)
                    la_j = local_atom.index_select(0, j_all)
                    lin_pair = (pair_mol * n_max + la_i) * n_max + la_j
                    off_out = unique_index_select(H_pol_flat, lin_pair)
                else:
                    off_out = pos.new_zeros((0, 3, 3))
                return off_out.to(orig_dtype), diag_out.to(orig_dtype)

            # Two-bucket split path: batch all small/medium molecules (n <= 72) in one tight bmm,
            # and evaluate only the 1-3 large molecules (n > 72) at their exact size!
            if n_mols > 2 and any(1 < n <= 72 for n in sizes):
                sizes_t = sizes_gpu if sizes_gpu is not None else torch.tensor(sizes, device=device, dtype=torch.long)
                offsets = F.pad(sizes_t.cumsum(0), (1, 0))[:-1]
                local_atom = torch.arange(n_total, device=device, dtype=torch.long) - offsets[node_owner]
                mol_e = node_owner.index_select(0, cf_src)
                pair_mol = node_owner.index_select(0, i_all) if i_all.numel() > 0 else i_all

                off_out = pos.new_zeros((i_all.numel(), 3, 3))
                diag_out = pos.new_zeros((n_total, 3, 3))

                small_ids = [m for m, n in enumerate(sizes) if 1 < n <= 72]
                if small_ids:
                    n_s_mols = len(small_ids)
                    n_s_max = max(sizes[m] for m in small_ids)
                    s_map = torch.full((n_mols,), -1, device=device, dtype=torch.long)
                    s_ids_t = torch.tensor(small_ids, device=device, dtype=torch.long)
                    s_map[s_ids_t] = torch.arange(n_s_mols, device=device, dtype=torch.long)
                    s_sizes_t = sizes_t.index_select(0, s_ids_t)

                    node_s = s_map.index_select(0, node_owner)
                    sn_idx = torch.nonzero(node_s >= 0, as_tuple=False).reshape(-1)
                    edge_s = s_map.index_select(0, mol_e)
                    se_idx = torch.nonzero(edge_s >= 0, as_tuple=False).reshape(-1)

                    if se_idx.numel() > 0:
                        la_sn = local_atom.index_select(0, sn_idx)
                        ns_sn = node_s.index_select(0, sn_idx)
                        Hp_s_flat = _eval_padded_bucket(
                            n_s_mols,
                            n_s_max,
                            s_sizes_t,
                            edge_s.index_select(0, se_idx),
                            local_atom.index_select(0, cf_src.index_select(0, se_idx)),
                            local_atom.index_select(0, cf_dst.index_select(0, se_idx)),
                            unique_index_select(gv_all, se_idx),
                            ns_sn,
                            la_sn,
                            unique_index_select(pos, sn_idx),
                            unique_index_select(q_all, sn_idx),
                        ).reshape(-1, 3, 3)

                        lin_ds = (ns_sn * n_s_max + la_sn) * n_s_max + la_sn
                        diag_out.index_copy_(0, sn_idx, unique_index_select(Hp_s_flat, lin_ds))
                        if i_all.numel() > 0:
                            pair_s = s_map.index_select(0, pair_mol)
                            sp_idx = torch.nonzero(pair_s >= 0, as_tuple=False).reshape(-1)
                            if sp_idx.numel() > 0:
                                ps_sp = pair_s.index_select(0, sp_idx)
                                lai_sp = local_atom.index_select(0, i_all.index_select(0, sp_idx))
                                laj_sp = local_atom.index_select(0, j_all.index_select(0, sp_idx))
                                lin_ps = (ps_sp * n_s_max + lai_sp) * n_s_max + laj_sp
                                off_out.index_copy_(0, sp_idx, unique_index_select(Hp_s_flat, lin_ps))

                # Evaluate only the remaining 1-3 large molecules (n > 72) individually
                atom_offset = 0
                pair_offset = 0
                for m, n in enumerate(sizes):
                    n_pairs = n * (n - 1) // 2
                    if n <= 72:
                        atom_offset += n
                        pair_offset += n_pairs
                        continue
                    e_idx = torch.nonzero(mol_e == m, as_tuple=False).reshape(-1)
                    if e_idx.numel() > 0:
                        sa = cf_src.index_select(0, e_idx) - atom_offset
                        sb = cf_dst.index_select(0, e_idx) - atom_offset
                        gv = unique_index_select(gv_all, e_idx)
                        H_pol_flat = _eval_single_mol(
                            n,
                            sa,
                            sb,
                            gv,
                            pos[atom_offset : atom_offset + n],
                            q_all[atom_offset : atom_offset + n],
                        ).reshape(-1, 3, 3)
                        d_idx = torch.arange(n, device=device, dtype=torch.long)
                        diag_out[atom_offset : atom_offset + n] = unique_index_select(
                            H_pol_flat, d_idx * n + d_idx
                        )
                        if n_pairs > 0:
                            ui = i_all[pair_offset : pair_offset + n_pairs] - atom_offset
                            uj = j_all[pair_offset : pair_offset + n_pairs] - atom_offset
                            off_out[pair_offset : pair_offset + n_pairs] = unique_index_select(
                                H_pol_flat, ui * n + uj
                            )
                    atom_offset += n
                    pair_offset += n_pairs
                return off_out.to(orig_dtype), diag_out.to(orig_dtype)

            # Single-molecule or all-large exact slice path
            off_out = pos.new_zeros((i_all.numel(), 3, 3))
            diag_out = pos.new_zeros((n_total, 3, 3))
            atom_offset = 0
            pair_offset = 0
            for n in sizes:
                n_pairs = n * (n - 1) // 2
                if n <= 1:
                    atom_offset += n
                    pair_offset += n_pairs
                    continue
                e_idx = torch.nonzero(
                    (cf_src >= atom_offset) & (cf_src < atom_offset + n), as_tuple=False
                ).reshape(-1)
                if e_idx.numel() > 0:
                    sa = cf_src.index_select(0, e_idx) - atom_offset
                    sb = cf_dst.index_select(0, e_idx) - atom_offset
                    gv = unique_index_select(gv_all, e_idx)
                    H_pol_flat = _eval_single_mol(
                        n,
                        sa,
                        sb,
                        gv,
                        pos[atom_offset : atom_offset + n],
                        q_all[atom_offset : atom_offset + n],
                    ).reshape(-1, 3, 3)
                    d_idx = torch.arange(n, device=device, dtype=torch.long)
                    diag_out[atom_offset : atom_offset + n] = unique_index_select(
                        H_pol_flat, d_idx * n + d_idx
                    )
                    if n_pairs > 0:
                        ui = i_all[pair_offset : pair_offset + n_pairs] - atom_offset
                        uj = j_all[pair_offset : pair_offset + n_pairs] - atom_offset
                        off_out[pair_offset : pair_offset + n_pairs] = unique_index_select(
                            H_pol_flat, ui * n + uj
                        )
                atom_offset += n
                pair_offset += n_pairs
            return off_out.to(orig_dtype), diag_out.to(orig_dtype)

    def forward(self, features, *, residual_only: bool = False, as_tensor=False, **kwargs):
        return self._batched_forward(features, residual_only=residual_only, as_tensor=as_tensor)

    def _batched_forward(self, features, *, residual_only: bool = False, as_tensor=False):
        sizes = [int(n) for n in features.sizes.tolist()]
        device = features.positions.device
        dtype = features.positions.dtype
        n_atoms = features.positions.shape[0]

        indices = getattr(features, "packed_layout", None)
        if indices is None or (as_tensor != "pair-blocks" and "dense_sizes" not in indices):
            indices = layout(tuple(sizes), str(device))
        i_all, j_all = indices["i"], indices["j"]
        node_owner = indices["node_owner"]
        sizes_gpu = indices.get("sizes_gpu")

        charges = features.charges.reshape(-1)
        numbers = features.atomic_numbers.long()

        # 1. Exact centered electrostatics
        phi_c, efield = self._compute_electrostatics(
            features.positions, charges, i_all, j_all, sizes, node_owner, features.constant, sizes_gpu=sizes_gpu
        )
        phi_scaled = phi_c * 0.1
        efield_scaled = efield * 0.1
        efield_norm = efield_scaled.norm(dim=-1, keepdim=True)

        nat_f = (
            sizes_gpu.to(dtype=dtype).clamp_min(1.0)
            if sizes_gpu is not None
            else torch.tensor(sizes, device=device, dtype=dtype).clamp_min(1.0)
        )
        q_tot = (
            features.total_charge.to(device=device, dtype=dtype) / nat_f
            if features.total_charge is not None
            else torch.zeros(len(sizes), device=device, dtype=dtype)
        )
        s_tot = (
            (features.spin_multiplicity.to(device=device, dtype=dtype) - 1.0) / nat_f
            if features.spin_multiplicity is not None
            else torch.zeros(len(sizes), device=device, dtype=dtype)
        )

        # 2. Initialize pure-Cartesian (N, 12, C) node tensor state
        z_emb = self.atom_emb(numbers)
        normed_orb = [
            norm(x * self.orb_node_gates[li].to(x.dtype))
            for li, (norm, x) in enumerate(zip(self.orb_node_norms, features.orb_node_layers, strict=True))
        ]
        per_atom_e = features.per_atom_energy.reshape(-1, 1) * 0.1

        scalar_in = torch.cat(
            (
                z_emb,
                *normed_orb,
                charges[:, None],
                per_atom_e,
                phi_scaled[:, None],
                efield_norm,
                q_tot[node_owner, None],
                s_tot[node_owner, None],
            ),
            dim=-1,
        )
        h0_init, ep_scale, e2_scale = self.node_init_mlp(scalar_in).chunk(3, dim=-1)  # each (N, C)

        # E_i outer product traceless (N, 9) + trace I
        ee = efield_scaled[:, :, None] * efield_scaled[:, None, :]
        ee_tr = (efield_scaled.square().sum(dim=-1) * (1.0 / 3.0))[:, None, None]
        eye3 = torch.eye(3, device=device, dtype=dtype)[None]
        ee_trless = (ee - ee_tr * eye3).reshape(n_atoms, 9)  # (N, 9)

        x_init = ee_trless[:, :, None] * e2_scale[:, None, :]  # (N, 9, C)
        x0 = x_init[:, 0:1, :] + h0_init[:, None, :]
        x4 = x_init[:, 4:5, :] + h0_init[:, None, :]
        x8 = x_init[:, 8:9, :] + h0_init[:, None, :]
        p_init = efield_scaled[:, :, None] * ep_scale[:, None, :]  # (N, 3, C)
        h = torch.cat((x0, x_init[:, 1:4, :], x4, x_init[:, 5:8, :], x8, p_init), dim=1)  # (N, 12, C)

        # Map frozen backbone (<6 A) edge features
        gated_edges = features.edges * self.orb_edge_gate.to(features.edges.dtype)
        bb_proj = self.orb_edge_proj(self.orb_edge_norm(gated_edges))
        total_n = n_atoms
        if features.senders.numel() > 0 and i_all.numel() > 0:
            bb_keys, bb_order = (features.senders.long() * total_n + features.receivers.long()).sort()
            bb_unique = bool((bb_keys[1:] != bb_keys[:-1]).all()) if bb_keys.numel() > 1 else True

            def lookup_bb(a_idx, b_idx):
                n_q = int(a_idx.numel())
                val = bb_proj.new_zeros((n_q, bb_proj.shape[-1]))
                if n_q == 0:
                    return val, torch.zeros(0, device=device, dtype=dtype)
                q = a_idx.long() * total_n + b_idx.long()
                slot = torch.searchsorted(bb_keys, q).clamp_max(len(bb_keys) - 1)
                found = bb_keys.index_select(0, slot) == q
                found_idx = torch.nonzero(found, as_tuple=False).reshape(-1)
                if found_idx.numel() > 0:
                    src_rows = bb_order.index_select(0, slot.index_select(0, found_idx))
                    matched = (
                        unique_index_select(bb_proj, src_rows)
                        if bb_unique
                        else bb_proj.index_select(0, src_rows)
                    )
                    val.index_copy_(0, found_idx, matched)
                return val, found.to(dtype)
        else:
            def lookup_bb(a_idx, b_idx):
                return bb_proj.new_zeros((len(a_idx), 64)), torch.zeros(len(a_idx), device=device, dtype=dtype)

        # 3. Build < 12 A readout graph and < 7 A message graph + CSR schedules (ZERO Wigner frames!)
        delta_ij = features.positions[j_all] - features.positions[i_all]
        dist_ij = delta_ij.norm(dim=-1)
        read_idx = torch.nonzero(dist_ij < self.readout_cutoff, as_tuple=False).reshape(-1)

        ir = i_all.index_select(0, read_idx)
        jr = j_all.index_select(0, read_idx)
        dr = unique_index_select(dist_ij, read_idx)
        ur = unique_index_select(delta_ij, read_idx) / dr.clamp_min(1e-8).unsqueeze(-1)
        n_read_u = ir.numel()

        # Look up backbone edge features ONCE on undirected pairs (zero sentinel atomic collisions!)
        e_ij_u, pres_ij_u = lookup_bb(ir, jr)
        e_ji_u, pres_ji_u = lookup_bb(jr, ir)
        e_sym_u = 0.5 * (e_ij_u + e_ji_u)
        e_anti_u = 0.5 * (e_ij_u - e_ji_u)
        pres_u = torch.maximum(pres_ij_u, pres_ji_u)

        msg_u = torch.nonzero(dr < self.msg_cutoff, as_tuple=False).reshape(-1)
        mi, mj = ir.index_select(0, msg_u), jr.index_select(0, msg_u)
        mr, mu = unique_index_select(dr, msg_u), unique_index_select(ur, msg_u)
        m_src = torch.cat((mi, mj), dim=0)
        m_dst = torch.cat((mj, mi), dim=0)
        m_r = torch.cat((mr, mr), dim=0)
        m_u = torch.cat((mu, -mu), dim=0)
        m_env = poly_envelope(m_r, self.msg_cutoff)
        mr_rad = self.msg_radial(mr)
        m_rad_dir = torch.cat((mr_rad, mr_rad), dim=0)
        e_sym_m = unique_index_select(e_sym_u, msg_u)
        e_anti_m = unique_index_select(e_anti_u, msg_u)
        pres_m = unique_index_select(pres_u, msg_u)
        m_esym_dir = torch.cat((e_sym_m, e_sym_m), dim=0)
        m_eanti_dir = torch.cat((e_anti_m, -e_anti_m), dim=0)
        m_pres_dir = torch.cat((pres_m, pres_m), dim=0)
        msg_csr = build_bidirectional_csr(m_src, m_dst, n_atoms)
        z_msrc, z_mdst = csr_pair_feature_gather(z_emb, m_src, m_dst, msg_csr)
        q_msrc = charges.index_select(0, m_src)
        q_mdst = charges.index_select(0, m_dst)
        phi_msrc = phi_scaled.index_select(0, m_src)
        phi_mdst = phi_scaled.index_select(0, m_dst)
        m_cond = torch.cat(
            (
                m_rad_dir,
                z_msrc,
                z_mdst,
                m_esym_dir,
                m_eanti_dir,
                q_msrc[:, None],
                q_mdst[:, None],
                (q_msrc * q_mdst)[:, None],
                (phi_msrc - phi_mdst)[:, None],
                m_pres_dir[:, None],
            ),
            dim=-1,
        )

        use_bf16 = bool(self.use_bf16_gemms and device.type == "cuda" and dtype == torch.float32)

        read_csr = (
            build_bidirectional_csr(ir, jr, n_atoms)
            if (n_read_u > 0 and torch.is_grad_enabled())
            else _empty_csr(device, n_atoms)
        )
        if n_read_u > 0:
            z_ir, z_jr = csr_pair_feature_gather(z_emb, ir, jr, read_csr)
            q_ir = charges.index_select(0, ir)
            q_jr = charges.index_select(0, jr)
            phi_ir = phi_scaled.index_select(0, ir)
            phi_jr = phi_scaled.index_select(0, jr)
            cond_even = torch.cat(
                (
                    self.read_radial(dr),
                    0.5 * (z_ir + z_jr),
                    e_sym_u,
                    0.5 * (q_ir + q_jr)[:, None],
                    (q_ir * q_jr)[:, None],
                    pres_u[:, None],
                ),
                dim=-1,
            )
            cond_odd = torch.cat(
                (
                    0.5 * (z_ir - z_jr),
                    e_anti_u,
                    0.5 * (q_ir - q_jr)[:, None],
                    (phi_ir - phi_jr)[:, None],
                ),
                dim=-1,
            )
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            h_work = h.to(torch.bfloat16) if use_bf16 else h
            for block in self.blocks:
                h_work = block(h_work, m_src, m_dst, m_u, m_cond, m_env, msg_csr)
            if n_read_u > 0:
                b_undir, cf_data = self.pair_readout(
                    h_work,
                    ir,
                    jr,
                    dr,
                    ur,
                    cond_even,
                    cond_odd,
                    read_csr,
                    cf_cutoff=self.charge_flux_cutoff,
                )
            else:
                b_undir = None
                cf_data = None

        if n_read_u > 0:
            w_phys_u = (1.0 / (1.0 + (dr / self.decay_scale).pow(3))) * poly_envelope(
                dr, self.readout_cutoff
            )
            active_blocks = b_undir.to(dtype) * w_phys_u[:, None, None]
        else:
            active_blocks = features.positions.new_zeros((0, 3, 3))
            cf_data = None

        row_sum = features.positions.new_zeros((n_atoms, 3, 3))
        if n_read_u > 0:
            row_sum.index_add_(0, ir, active_blocks)
            row_sum.index_add_(0, jr, active_blocks.transpose(-1, -2))
        diagonal = -0.5 * (row_sum + row_sum.transpose(-1, -2))

        blocks = features.positions.new_zeros((i_all.numel(), 3, 3))
        if n_read_u > 0:
            blocks.index_copy_(0, read_idx, active_blocks)

        if self.use_charge_flux and cf_data is not None:
            cf_src_v2, cf_dst_v2, cf_vec_v2 = cf_data
            pol_off, pol_diag = self._charge_flux_hessian_blocks(
                features.positions,
                charges,
                sizes,
                node_owner,
                i_all,
                j_all,
                cf_src_v2,
                cf_dst_v2,
                cf_vec_v2.to(dtype),
                features.constant,
                sizes_gpu=sizes_gpu,
            )
            blocks = blocks + pol_off
            diagonal = diagonal + pol_diag

        if not residual_only:
            phys_off, phys_diag = fixed_charge_blocks(
                features.positions, charges, i_all, j_all, features.constant, features.sigma
            )
            if self.use_zbl and features.zbl_module is not None:
                zbl_off, zbl_diag = zbl_pair_blocks(
                    features.positions,
                    numbers,
                    i_all,
                    j_all,
                    features.zbl_module,
                    sizes=sizes_gpu if sizes_gpu is not None else features.sizes,
                    node_owner=node_owner,
                )
                phys_off = phys_off + zbl_off
                phys_diag = phys_diag + zbl_diag
            blocks = blocks + phys_off
            diagonal = diagonal + phys_diag

        if as_tensor == "pair-blocks":
            return blocks, diagonal
        return assemble(indices, features.positions, sizes, blocks, diagonal, as_tensor=as_tensor)


CartesianTensorHIPHead = HIPOrbHead


class HIPOrb(nn.Module):
    """Frozen OrbMol-v2 backbone + O(3)-equivariant Cartesian HIP-Orb Hessian head."""

    def __init__(
        self,
        base,
        adapter,
        *,
        channels: int = 256,
        num_layers: int = 3,
        msg_cutoff: float = 7.0,
        readout_cutoff: float = 12.0,
        decay_scale: float = 3.5,
        charge_flux_cutoff: float = 6.0,
        use_charge_flux: bool = True,
        use_zbl: bool = True,
        num_orb_layers: int = 3,
        readout_hidden: int = 512,
        use_bf16_gemms: bool = False,
        readout_version: int = 2,
        pure_geometry_only: bool = False,
    ):
        super().__init__()
        self._train_base = False
        self.pure_geometry_only = bool(pure_geometry_only)
        self.base = base.requires_grad_(False).eval()
        self.adapter = adapter
        latent_dim = base.model.gnn_stacks[-1].latent_dim
        self.head = HIPOrbHead(
            orb_latent_dim=latent_dim,
            channels=channels,
            num_layers=num_layers,
            msg_cutoff=msg_cutoff,
            readout_cutoff=readout_cutoff,
            decay_scale=decay_scale,
            charge_flux_cutoff=charge_flux_cutoff,
            use_charge_flux=use_charge_flux,
            use_zbl=use_zbl,
            num_orb_layers=num_orb_layers,
            readout_hidden=readout_hidden,
            use_bf16_gemms=use_bf16_gemms,
            readout_version=readout_version,
        )
        if self.pure_geometry_only:
            self.head.config["pure_geometry_only"] = True
        self.head.to(next(base.parameters()))

    def set_train_base(self, enabled: bool = True):
        self._train_base = bool(enabled)
        self.base.requires_grad_(self._train_base)
        if not self._train_base:
            self.base.eval()
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        if not getattr(self, "_train_base", False):
            self.base.eval()
        return self

    def enable_compiled_backbone(self) -> None:
        """Compile frozen OrbMol-v2 GNS feature extraction with shape-known conditioning (hook-free)."""
        from types import MethodType
        
        from orb_models.common.models.nn_util import get_cutoff

        gns = self.base.model
        conditioner = getattr(gns, "conditioner", None)
        if conditioner is not None and getattr(self, "_orig_cond_forward", None) is None:
            self._orig_cond_forward = conditioner.forward
            conditioner.forward = MethodType(shape_known_conditioning, conditioner)

        k_layers = self.head.num_orb_layers

        def _gns_last_k(batch):
            edge_features = gns.featurize_edges(batch)
            node_features = gns.featurize_nodes(batch)
            if gns.conditioner is not None:
                cond_nodes, cond_edges = gns.conditioner(batch)
            else:
                cond_nodes, cond_edges = None, None
            nodes, edges = gns._encoder(node_features, edge_features)
            cutoff = get_cutoff(batch.edge_features["vectors"].norm(dim=-1))
            n_stacks = len(gns.gnn_stacks)
            captured = []
            for idx, gnn in enumerate(gns.gnn_stacks):
                nodes, edges = gnn(
                    nodes,
                    edges,
                    batch.senders,
                    batch.receivers,
                    cutoff,
                    cond_nodes=cond_nodes,
                    cond_edges=cond_edges,
                )
                if idx >= n_stacks - k_layers:
                    captured.append(nodes)
            return tuple(captured), edges, nodes

        self._compiled_gns_last_k = torch.compile(
            _gns_last_k,
            dynamic=True,
            fullgraph=True,
            options={"force_same_precision": True},
        )

    def features(self, graph, *, sizes=None, base_out=None):
        from dataclasses import dataclass
        from orb_models.common.models.nn_util import get_cutoff

        @dataclass
        class EqFeatures:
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

        k_layers = self.head.num_orb_layers
        train_base = bool(getattr(self, "_train_base", False)) and torch.is_grad_enabled()
        compiled_fn = getattr(self, "_compiled_gns_last_k", None)
        use_compiled = (not train_base) and compiled_fn is not None and bool(torch.backends.cuda.matmul.allow_tf32)
        grad_ctx = contextlib.nullcontext() if train_base else torch.no_grad()

        with grad_ctx:
            if use_compiled:
                cap_tup, edges_final, nodes_final = compiled_fn(graph)
                captured = [x.detach() for x in cap_tup]
                edges_final = edges_final.detach()
                nodes_final = nodes_final.detach()
            else:
                gns = self.base.model
                edge_features = gns.featurize_edges(graph)
                node_features = gns.featurize_nodes(graph)
                if gns.conditioner is not None:
                    cond_nodes, cond_edges = gns.conditioner(graph)
                else:
                    cond_nodes, cond_edges = None, None
                nodes, edges = gns._encoder(node_features, edge_features)
                cutoff = get_cutoff(graph.edge_features["vectors"].norm(dim=-1))
                n_stacks = len(gns.gnn_stacks)
                captured = []
                for idx, gnn in enumerate(gns.gnn_stacks):
                    nodes, edges = gnn(
                        nodes,
                        edges,
                        graph.senders,
                        graph.receivers,
                        cutoff,
                        cond_nodes=cond_nodes,
                        cond_edges=cond_edges,
                    )
                    if idx >= n_stacks - k_layers:
                        captured.append(nodes if train_base else nodes.detach())
                nodes_final = nodes if train_base else nodes.detach()
                edges_final = edges if train_base else edges.detach()

            q_lat = self.base.heads["latent_charges"](nodes_final, graph)
            ehead = self.base.heads[self.base.energy_name]
            e_atom_raw = ehead.normalizer.inverse(
                ehead.mlp(torch.cat((nodes_final, q_lat), dim=-1)).squeeze(-1)
            )
            e_atom = e_atom_raw if train_base else e_atom_raw.detach()
            charges = q_lat.reshape(-1) if train_base else q_lat.reshape(-1).detach()

        if self.pure_geometry_only:
            captured = [torch.zeros_like(x) for x in captured]
            edges_final = torch.zeros_like(edges_final)
            charges = torch.zeros_like(charges)
            e_atom = torch.zeros_like(e_atom)

        coulomb = self.base.coulomb_module
        zbl_mod = getattr(self.base, "pair_repulsion_fn", None) if getattr(self.base, "pair_repulsion", False) else None
        return EqFeatures(
            orb_node_layers=captured,
            edges=edges_final,
            senders=graph.senders,
            receivers=graph.receivers,
            positions=graph.node_features["positions"].detach(),
            atomic_numbers=graph.node_features["atomic_numbers"].detach(),
            charges=charges,
            per_atom_energy=e_atom,
            sizes=graph.n_node if sizes is None else sizes,
            constant=float(coulomb.coulomb_constant),
            sigma=coulomb.direct_coulomb_erf_damping_sigma,
            total_charge=graph.system_features.get("total_charge"),
            spin_multiplicity=graph.system_features.get("spin_multiplicity"),
            zbl_module=zbl_mod,
        )

    def enable_fast_inference(
        self,
        *,
        backbone_dtype: str | torch.dtype = "fp16",
        head_dtype: str | torch.dtype = "fp16",
        precision_mode: str = "rescaled",
        use_compile: bool = True,
        use_cuda_graphs: bool = True,
        use_ragged_bucket_graphs: bool = True,
        cuda_graph_max_batch: int = 8,
        cuda_graph_max_total_atoms: int = 2800,
        dynamic_atom_budget: int = 1400,
        readout_pair_chunk: int = 65_536,
        backbone_edge_chunk: int = 262_144,
        msg_edge_chunk: int = 262_144,
        rigid_table=None,
        rigid_gate_state: dict | None = None,
        project_rigid: bool = False,
        rigid_steps: int = 6,
    ):
        """Enable FP16/BF16/FP8-fused backbone, factored V2 head, full-graph compile & CUDA Graph capture.

        `precision_mode` controls the speed-accuracy tradeoff on Tensor Cores:
          - `"auto"` / `"rescaled"` (default): 1-GEMM power-of-2 row-rescaled FP16/BF16 -> FP32 epilogue,
            FP32 norms/residuals/L2-node tensors, and exact `max_num_neighbors` kNN truncation (~1.0x peak speed).
          - `"fp16_accurate"`: 2-split Ozaki `FP16x2 -> FP32` on Backbone + PairReadout V2 + 1-GEMM rescaled FP16
            on MessageBlocks (~50x lower error vs naive FP16 with minimal latency overhead).
          - `"fp16_ozaki2"`: Full 2-split Ozaki `FP16x2 -> FP32` across all linear layers (~34,000x lower max error,
            strict-FP32 accuracy running 100% on FP16 Tensor Cores).
          - `"fp8_accurate"`: Native Ada/Hopper `FP8` (`e4m3fn`) 3-split Ozaki on Backbone + PairReadout V2 and
            2-split Ozaki `FP8` on MessageBlocks (gracefully falls back to `fp16_accurate` on `sm_80` A100 / CPU).
          - `"fp8_ozaki3"`: Full 3-split Ozaki `FP8_e4m3x3 -> FP32` across all 114 GEMMs on Ada/Hopper `FP8`
            Tensor Cores (~16-bit precision, gracefully falls back to `fp16_ozaki2` on `sm_80` A100 / CPU).

        Pass `rigid_table=ckpt["table"]` and `project_rigid=True` to fuse single-pass conservative forces `F = -dE/dR`
        and pure-tensor force-consistent `RigidProjection` directly into the CUDA Graph (including bucketed ragged batches)!
        """
        from hip_orb.fast.predictor import FastHIPOrbPredictor

        if rigid_table is not None:
            self.rigid_table = torch.as_tensor(rigid_table, dtype=torch.float64).detach().clone()
            self.rigid_gate_state = rigid_gate_state

        self._fast_predictor = FastHIPOrbPredictor(
            self,
            backbone_dtype=backbone_dtype,
            head_dtype=head_dtype,
            precision_mode=precision_mode,
            use_compile=use_compile,
            use_cuda_graphs=use_cuda_graphs,
            use_ragged_bucket_graphs=use_ragged_bucket_graphs,
            cuda_graph_max_batch=cuda_graph_max_batch,
            cuda_graph_max_total_atoms=cuda_graph_max_total_atoms,
            dynamic_atom_budget=dynamic_atom_budget,
            readout_pair_chunk=readout_pair_chunk,
            backbone_edge_chunk=backbone_edge_chunk,
            msg_edge_chunk=msg_edge_chunk,
            rigid_table=rigid_table if rigid_table is not None else getattr(self, "rigid_table", None),
            rigid_gate_state=rigid_gate_state if rigid_gate_state is not None else getattr(self, "rigid_gate_state", None),
            project_rigid=project_rigid,
            rigid_steps=rigid_steps,
        )
        return self._fast_predictor

    def disable_fast_inference(self) -> None:
        pred = getattr(self, "_fast_predictor", None)
        if pred is not None:
            pred.clear_cuda_graphs()
        self._fast_predictor = None

    @torch.no_grad()
    def predict_hessians(
        self,
        atoms_list: list,
        *,
        as_tensor: bool | str = False,
        clone_output: bool = False,
        project_rigid: bool | None = None,
    ):
        """Predict dense Hessians from a list of `ase.Atoms` using the fast inference engine if enabled."""
        pred = getattr(self, "_fast_predictor", None)
        if pred is not None and not self.training:
            return pred.predict_from_ase(
                atoms_list,
                as_tensor=as_tensor,
                clone_output=clone_output,
                project_rigid=project_rigid,
            )
        if project_rigid:
            _, _, h_proj = self.predict_energy_forces_hessian(
                atoms_list, as_tensor=as_tensor, project_rigid=True
            )
            return h_proj
        from hip_orb.graphs import canonical_message_graph, refresh_message_vectors

        device = next(self.head.parameters()).device
        graph = refresh_message_vectors(
            canonical_message_graph(self.adapter.from_ase_atoms_list(atoms_list, device=device))
        )
        return self.head(self.features(graph), as_tensor=as_tensor)

    def predict_energy_forces(
        self,
        atoms_list: list,
        *,
        as_tensor: bool = True,
        fp64_energy: bool = True,
        clone_output: bool = False,
    ):
        """Predict absolute molecular energies `[B]` (eV) and conservative forces `F = -dE/dR` (eV/A)."""
        pred = getattr(self, "_fast_predictor", None)
        if pred is not None and not self.training:
            return pred.predict_energy_forces(
                atoms_list,
                as_tensor=as_tensor,
                fp64_energy=fp64_energy,
                clone_output=clone_output,
            )
        from hip_orb.graphs import canonical_message_graph, refresh_message_vectors

        device = next(self.head.parameters()).device
        graph = refresh_message_vectors(
            canonical_message_graph(self.adapter.from_ase_atoms_list(atoms_list, device=device))
        )
        with torch.enable_grad():
            out = self.base.predict(graph, fp64_energy=fp64_energy)
        e_name = getattr(self.base, "energy_name", "energy")
        f_name = getattr(self.base, "grad_forces_name", "grad_forces")
        energies = out[e_name].detach()
        forces_flat = out[f_name].detach()
        sizes = [int(v) for v in graph.n_node.tolist()]
        f_splits = list(forces_flat.split(sizes, dim=0))
        if as_tensor and len(set(sizes)) == 1:
            return energies, torch.stack(f_splits, dim=0)
        return energies, f_splits

    def predict_energy_forces_hessian(
        self,
        atoms_list: list,
        *,
        as_tensor: bool = False,
        project_rigid: bool | None = None,
        fp64_energy: bool = True,
        clone_output: bool = False,
    ):
        """Predict `(energies, forces, hessians)` in a single backbone pass (with optional `RigidProjection`)."""
        pred = getattr(self, "_fast_predictor", None)
        if pred is not None and not self.training:
            return pred.predict_energy_forces_hessian(
                atoms_list,
                as_tensor=as_tensor,
                project_rigid=project_rigid,
                fp64_energy=fp64_energy,
                clone_output=clone_output,
            )
        from hip_orb.graphs import canonical_message_graph, refresh_message_vectors
        from hip_orb.physics.rigid_projection import RigidProjection

        device = next(self.head.parameters()).device
        graph = refresh_message_vectors(
            canonical_message_graph(self.adapter.from_ase_atoms_list(atoms_list, device=device))
        )
        with torch.enable_grad():
            base_out = self.base(graph)
        e_name = getattr(self.base, "energy_name", "energy")
        f_name = getattr(self.base, "grad_forces_name", "grad_forces")
        e_head = self.base.heads[e_name]
        energies = e_head.absolute_energy(base_out[e_name].detach(), graph, fp64=fp64_energy).detach()
        forces_flat = base_out[f_name].detach()
        sizes = [int(v) for v in graph.n_node.tolist()]
        f_splits = list(forces_flat.split(sizes, dim=0))

        with torch.no_grad():
            feats = self.features(graph, sizes=graph.n_node, base_out=base_out)
            equal_sizes = len(set(sizes)) == 1
            h_raw = self.head(feats, as_tensor=True if (as_tensor and equal_sizes) else False)
            do_proj = bool(project_rigid)
            if do_proj:
                tbl = getattr(self, "rigid_table", None)
                if tbl is None:
                    raise ValueError("project_rigid=True requires model.rigid_table (96 positive variances)")
                rp = RigidProjection(tbl, getattr(self, "rigid_gate_state", None)).to(device)
                pos_splits = list(graph.node_features["positions"].detach().split(sizes, dim=0))
                z_splits = list(graph.node_features["atomic_numbers"].detach().long().split(sizes, dim=0))
                if isinstance(h_raw, torch.Tensor):
                    h_raw = rp(
                        h_raw,
                        torch.stack(pos_splits, dim=0),
                        torch.stack(f_splits, dim=0),
                        torch.stack(z_splits, dim=0),
                    )
                else:
                    h_raw = [rp(hm, pm, fm, zm) for hm, pm, fm, zm in zip(h_raw, pos_splits, f_splits, z_splits)]

        if as_tensor and len(set(sizes)) == 1:
            f_out = torch.stack(f_splits, dim=0)
            h_out = h_raw if isinstance(h_raw, torch.Tensor) else torch.stack(h_raw, dim=0)
            return energies, f_out, h_out
        h_list = list(h_raw.unbind(0)) if isinstance(h_raw, torch.Tensor) else h_raw
        return energies, f_splits, h_list

    def _require_fast_predictor_for_padded(self):
        pred = getattr(self, "_fast_predictor", None)
        if pred is None or self.training:
            pred = self.enable_fast_inference(
                backbone_dtype="fp32",
                head_dtype="fp32",
                precision_mode="rescaled",
                use_compile=False,
                use_cuda_graphs=False,
                project_rigid=getattr(self, "rigid_table", None) is not None,
            )
        return pred

    @torch.no_grad()
    def predict_padded_tensors(
        self,
        positions_b: torch.Tensor,
        numbers_b: torch.Tensor,
        total_charge: torch.Tensor | float | int | None = None,
        spin_multiplicity: torch.Tensor | float | int | None = None,
        *,
        project_rigid: bool | None = None,
        clone_output: bool = False,
    ) -> torch.Tensor:
        """Predict padded dense Hessians `[B, 3W, 3W]` directly from GPU `(B, W, 3)` positions & `(B, W)` `Z` (`Z=0` padding)."""
        pred = self._require_fast_predictor_for_padded()
        return pred.predict_padded_tensors(
            positions_b,
            numbers_b,
            total_charge,
            spin_multiplicity,
            project_rigid=project_rigid,
            clone_output=clone_output,
        )

    def predict_energy_forces_padded_tensors(
        self,
        positions_b: torch.Tensor,
        numbers_b: torch.Tensor,
        total_charge: torch.Tensor | float | int | None = None,
        spin_multiplicity: torch.Tensor | float | int | None = None,
        *,
        fp64_energy: bool = True,
        clone_output: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict padded energies `[B]` & conservative forces `[B, W, 3]` directly from GPU `(B, W, 3)` & `(B, W)` tensors."""
        pred = self._require_fast_predictor_for_padded()
        return pred.predict_energy_forces_padded_tensors(
            positions_b,
            numbers_b,
            total_charge,
            spin_multiplicity,
            fp64_energy=fp64_energy,
            clone_output=clone_output,
        )

    def predict_energy_forces_hessian_padded_tensors(
        self,
        positions_b: torch.Tensor,
        numbers_b: torch.Tensor,
        total_charge: torch.Tensor | float | int | None = None,
        spin_multiplicity: torch.Tensor | float | int | None = None,
        *,
        project_rigid: bool | None = None,
        fp64_energy: bool = True,
        clone_output: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-backbone-pass padded `(E [B], F [B, W, 3], H [B, 3W, 3W])` directly from GPU tensors (`0` ASE/NumPy)."""
        pred = self._require_fast_predictor_for_padded()
        return pred.predict_energy_forces_hessian_padded_tensors(
            positions_b,
            numbers_b,
            total_charge,
            spin_multiplicity,
            project_rigid=project_rigid,
            fp64_energy=fp64_energy,
            clone_output=clone_output,
        )


    def forward(self, graph, *, as_tensor: bool | str = False):
        pred = getattr(self, "_fast_predictor", None)
        if (
            pred is not None
            and not self.training
            and not self.pure_geometry_only
            and (not torch.is_grad_enabled() or not any(p.requires_grad for p in self.head.parameters()))
        ):
            return pred.forward_atom_graphs(graph, as_tensor=as_tensor)
        return self.head(self.features(graph), as_tensor=as_tensor)

    @classmethod
    def pretrained(cls, device="cuda", precision="float32-high", weights_path=None, **kwargs):
        from orb_models.forcefield.pretrained import orbmol_v2

        options = {"device": device, "precision": precision, "compile": False}
        if weights_path is not None:
            options["weights_path"] = str(weights_path)
        base, adapter = orbmol_v2(**options)
        base.disable_stress()
        return cls(base, adapter, **kwargs)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path | None = None,
        *,
        device: str = "cuda",
        precision: str = "float32-highest",
        orb_weights_path: str | Path | None = None,
        repo_id: str = DEFAULT_HF_REPO_ID,
        filename: str = DEFAULT_HF_FILENAME,
        fast_inference: bool | None = None,
        precision_mode: str = "rescaled",
        apply_rigid_projection: bool = True,
        **fast_kwargs,
    ) -> HIPOrb:
        """Load a pretrained HIP-Orb / HIP-Orb-DFT checkpoint (fast mixed-precision enabled by default on CUDA)."""
        if checkpoint_path is None:
            from huggingface_hub import hf_hub_download

            checkpoint_path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
        saved = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        hc = dict(saved["head_config"])
        if hc.get("head_type") not in ("cartesian_tensor_o3", "hip_orb") or int(hc.get("readout_version", 2)) != 2:
            raise ValueError(f"Unsupported checkpoint head_config on main: {hc.get('head_type')} (v={hc.get('readout_version')})")

        is_cuda = torch.device(device).type == "cuda"
        use_fast = bool(is_cuda) if fast_inference is None else bool(fast_inference)
        if is_cuda:
            if (not use_fast) and precision == "float32-highest":
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                torch.set_float32_matmul_precision("highest")
            elif use_fast and str(precision_mode).lower() in ("auto", "rescaled", "bf16"):
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                torch.set_float32_matmul_precision("high")

        model = cls.pretrained(
            device=device,
            precision=precision,
            weights_path=str(orb_weights_path) if orb_weights_path is not None else None,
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
            readout_version=2,
            use_bf16_gemms=False,
        )
        model.head.load_state_dict(saved["head"], strict=True)
        if saved.get("ema") is not None and "shadow" in saved["ema"]:
            shadow = saved["ema"]["shadow"]
            with torch.no_grad():
                for name, param in model.head.named_parameters():
                    if name in shadow:
                        param.copy_(shadow[name].to(device=device, dtype=param.dtype))
        if saved.get("base") is not None:
            model.base.load_state_dict(saved["base"], strict=True)
            if saved.get("base_ema") is not None and "shadow" in saved["base_ema"]:
                bshadow = saved["base_ema"]["shadow"]
                with torch.no_grad():
                    for name, param in model.base.named_parameters():
                        if name in bshadow:
                            param.copy_(bshadow[name].to(device=device, dtype=param.dtype))

        if saved.get("table") is not None:
            model.rigid_table = torch.as_tensor(saved["table"], dtype=torch.float64).detach().clone()
            model.rigid_gate_state = saved.get("gate")

        model.eval().requires_grad_(False)
        if use_fast:
            has_tbl = bool(apply_rigid_projection and getattr(model, "rigid_table", None) is not None)
            model.enable_fast_inference(
                precision_mode=precision_mode,
                rigid_table=getattr(model, "rigid_table", None),
                rigid_gate_state=getattr(model, "rigid_gate_state", None),
                project_rigid=has_tbl,
                **fast_kwargs,
            )
        return model


CartesianTensorHIPOrb = HIPOrb

@torch.no_grad()
def calibrate_orb_scalar_gates(
    eq_model: HIPOrb,
    atoms_list: list,
    *,
    n_rotations: int = 16,
    slope: float = 4.0,
    seed: int = 123,
) -> dict:
    """Calibrate per-channel SO(3) scalar-purity gates on frozen Orb node and edge features.

    Rotates ``positions`` and ``edge_features['vectors']`` on the fixed canonical message
    graph of each molecule so both node and edge indices remain aligned across rotations.
    Stores resulting gates directly in ``eq_model.head.orb_node_gates`` and ``orb_edge_gate``.
    """
    from hip_orb.graphs import canonical_message_graph, refresh_message_vectors

    device = next(eq_model.head.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    k_layers = eq_model.head.num_orb_layers

    rots = []
    for _ in range(n_rotations):
        q, r = torch.linalg.qr(torch.randn(3, 3, generator=gen, dtype=torch.float64))
        q *= torch.where(r.diagonal() < 0, -1.0, 1.0)[None, :]
        if torch.linalg.det(q) < 0:
            q[:, 0] *= -1.0
        rots.append(q.to(device=device, dtype=torch.float32))

    layer_pvars = [[] for _ in range(k_layers)]
    edge_pvars = []

    for atoms in atoms_list:
        gr_base = refresh_message_vectors(
            canonical_message_graph(eq_model.adapter.from_ase_atoms_list([atoms], device=device))
        )
        pos0 = gr_base.node_features["positions"].detach().clone()
        vec0 = gr_base.edge_features["vectors"].detach().clone()
        if vec0.shape[0] == 0:
            continue

        node_runs = [[] for _ in range(k_layers)]
        edge_runs = []
        for R_mat in rots:
            gr_base.node_features["positions"] = pos0 @ R_mat.T
            gr_base.edge_features["vectors"] = vec0 @ R_mat.T
            feat = eq_model.features(gr_base)
            for li in range(k_layers):
                node_runs[li].append(feat.orb_node_layers[li])
            edge_runs.append(feat.edges)

        for li in range(k_layers):
            stk = torch.stack(node_runs[li], dim=0)  # (R, N, D)
            pvar = stk.var(dim=0).mean(dim=0) / stk.var(dim=(0, 1)).clamp_min(1e-8)
            layer_pvars[li].append(pvar)
        estk = torch.stack(edge_runs, dim=0)  # (R, E, D)
        epvar = estk.var(dim=0).mean(dim=0) / estk.var(dim=(0, 1)).clamp_min(1e-8)
        edge_pvars.append(epvar)

    node_gates = []
    stats = {"node_layers": []}
    for li in range(k_layers):
        pv = torch.stack(layer_pvars[li], dim=0).mean(dim=0)
        g = (1.0 - float(slope) * pv).clamp(min=0.0, max=1.0)
        node_gates.append(g)
        stats["node_layers"].append(
            {
                "layer_offset": -(k_layers - li),
                "median_pvar": float(pv.median().item()),
                "active_channels": int((g > 0).sum().item()),
                "mean_gate": float(g.mean().item()),
            }
        )
    epv = torch.stack(edge_pvars, dim=0).mean(dim=0)
    eg = (1.0 - float(slope) * epv).clamp(min=0.0, max=1.0)
    stats["edge"] = {
        "median_pvar": float(epv.median().item()),
        "active_channels": int((eg > 0).sum().item()),
        "mean_gate": float(eg.mean().item()),
    }

    eq_model.head.orb_node_gates.copy_(torch.stack(node_gates, dim=0).to(eq_model.head.orb_node_gates))
    eq_model.head.orb_edge_gate.copy_(eg.to(eq_model.head.orb_edge_gate))
    eq_model.head.gates_calibrated.fill_(True)
    return stats
