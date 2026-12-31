"""100% Pure-Cartesian O(3) Rank-2 Matrix + Polar-Vector Hessian Head with Fused CSR Triton Kernels.

Eliminates all local edge frames, reference-axis chart switches, and Wigner-D rotations.
Every atom state is stored directly in global Cartesian space as ``(N, 12, C)``:
  - ``0..8``: parity-even 3x3 global Cartesian matrix X (transforming as Q X Q^T for all Q in O(3))
  - ``9..11``: parity-odd 3D global Cartesian polar vector p (transforming as Q p for all Q in O(3))
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from hip_orb.block_layout import assemble, layout
from hip_orb.cartesian_kernels import (
    BidirectionalCSR,
    build_bidirectional_csr,
    cartesian_pair_contract,
    cartesian_pair_invariants,
    cartesian_undir_pair_block_v2_split,
    cartesian_undir_pair_cf_v2,
    cartesian_undir_pair_invariants_v2,
    csr_cartesian_mp,
    csr_cat_edge_traces,
    csr_pair_feature_gather,
    unique_index_select,
)
from hip_orb.coulomb import fixed_charge_blocks
from hip_orb.equivariant_head import RadialBesselInvR, poly_envelope
from hip_orb.packed_training import atomic_mass_table
from hip_orb.v3_physics import (
    born_huang_assemble_blocks,
    project_packed_blocks_eckart,
    sparse_local_charge_flux_hessian_blocks,
)
from hip_orb.zbl import zbl_pair_blocks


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


class CartesianPairReadout(nn.Module):
    """Pure-Cartesian O(3) Bilinear Pair Readout powered by fused Triton invariant & contraction kernels."""

    def __init__(self, channels: int, pair_cond_dim: int, hidden: int = 384, predict_charge_flux: bool = True):
        super().__init__()
        self.channels = channels
        self.predict_charge_flux = predict_charge_flux
        self.b_scale = 1.0 / math.sqrt(6.0 * channels)
        self.q_scale = 1.0 / math.sqrt(2.0 * channels)
        self.norm = CartesianEquivariantRMSNorm(channels)
        self.read_lin = CartesianEquivariantLinear(channels, channels)

        in_dim = 8 * channels + pair_cond_dim
        self.pair_mlp = nn.Sequential(
            _FusedRMSNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3 + 8 * channels),
        )

        # Small initial residual scale + zero-init charge-flux rows (direct scalar index 2, slots 6 & 7)
        with torch.no_grad():
            last = self.pair_mlp[-1]
            last.weight.mul_(0.2)
            last.bias.zero_()
            last.weight[2].zero_()
            last.weight[3 + 6 * channels : 3 + 8 * channels].zero_()

    def forward(
        self,
        h: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        pair_u: torch.Tensor,
        pair_cond: torch.Tensor,
        csr: BidirectionalCSR,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hn = self.norm(h)
        hp = self.read_lin(hn)

        inv = cartesian_pair_invariants(hp, src, dst, pair_u, csr)  # (E_read, 8*C)
        raw = self.pair_mlp(torch.cat((inv, pair_cond), dim=-1))
        direct = raw[:, :3].float()
        w_contract = raw[:, 3:]

        b_mat, q_vec = cartesian_pair_contract(hp, w_contract, src, dst, pair_u, csr)
        b_mat = b_mat * self.b_scale
        q_vec = q_vec * self.q_scale

        u32 = pair_u.float()
        eye = torch.eye(3, device=h.device, dtype=torch.float32)
        e2 = u32[:, :, None] * u32[:, None, :] - (1.0 / 3.0) * eye[None]
        b_mat = b_mat + direct[:, 0, None, None] * eye[None] + direct[:, 1, None, None] * e2

        if self.predict_charge_flux:
            q_out = q_vec + direct[:, 2:3] * u32
        else:
            q_out = None
        return b_mat, q_out


def _empty_csr(device: torch.device, num_nodes: int) -> BidirectionalCSR:
    z_ptr = torch.zeros(num_nodes + 1, device=device, dtype=torch.int32)
    z_empty = torch.empty(0, device=device, dtype=torch.int32)
    return BidirectionalCSR(num_nodes, 0, z_ptr, z_empty, z_empty, z_ptr, z_empty, z_empty)


class CartesianPairReadoutV2(nn.Module):
    """Undirected Parity-Split Complete O(3) Pure-Cartesian Pair Readout (V2).

    Improvements over V1 (both speed and accuracy):
      1. Evaluates invariants, input projections, FiLM conditioning, and rank-2 contraction
         ONCE per undirected pair (P instead of 2P directed edges -> 2.0x fewer node reads
         and 25% less invariant HBM) while preserving exact atom-permutation equivariance
         via swap-even / swap-odd parity decomposition.
      2. Spans all 12 O(3) rank-2 tensor operator families: linear symmetric/skew {X_i, X_i^T, X_j, X_j^T},
         3D matrix products & commutators {X_i X_j, X_j X_i}, all 8 bond-shear m=+-1 projections
         {(X u) u^T, u (X u)^T, p u^T, u p^T} at both endpoints, and transverse m=+-2 / m=0-twist
         bilinear dihedral vector outer products {(X_i u)(X_j u)^T, p_i p_j^T, p_j p_i^T, p_i (X_j u)^T}.
      3. Evaluates bilateral short-range charge-flux d q_i / d x_j (using both endpoint tensors &
         polar vectors) ONLY on pairs within charge_flux_cutoff (< 6 A, up to 8x fewer pairs).
      4. Decouples tensor-invariant normalization from radial-chemical FiLM gating.
    """

    def __init__(
        self,
        channels: int,
        cond_even_dim: int,
        cond_odd_dim: int,
        hidden: int = 512,
        predict_charge_flux: bool = True,
        charge_response_v2: bool = False,
        born_huang_basis: bool = False,
        num_angular_channels: int = 8,
    ):
        super().__init__()
        self.channels = int(channels)
        self.predict_charge_flux = bool(predict_charge_flux)
        self.charge_response_v2 = bool(charge_response_v2)
        self.born_huang_basis = bool(born_huang_basis)
        self.num_angular_channels = int(num_angular_channels) if self.born_huang_basis else 0
        self.b_scale = 1.0 / math.sqrt(12.0 * channels)
        self.q_scale = 1.0 / math.sqrt(4.0 * channels)
        self.q2_scale = 1.0 / math.sqrt(5.0 * channels)

        self.norm = CartesianEquivariantRMSNorm(channels)
        self.read_lin = CartesianEquivariantLinear(channels, channels)

        # Strict swap-even & swap-odd (bias=False, _FusedRMSNorm) input pathways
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
        # Complete 2nd-order charge curvature Theta_{ij} = nabla^2 tau_{ij} (strictly swap-odd -> bias=False)
        self.out_q2 = (
            nn.Linear(hidden, 2 + 5 * channels, bias=False)
            if (self.predict_charge_flux and self.charge_response_v2)
            else None
        )
        # Explicit 3-body cross-bond angular spring channels for Born-Huang torque-free basis
        if self.born_huang_basis and self.num_angular_channels > 0:
            m_ang = self.num_angular_channels
            self.ang_node_lin = CartesianEquivariantLinear(channels, m_ang)
            self.out_ang = nn.Linear(hidden, 5 * m_ang)
            self.ang_stiff = nn.Linear(channels, m_ang)
        else:
            self.ang_node_lin = None
            self.out_ang = None
            self.ang_stiff = None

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
            if self.out_q2 is not None:
                self.out_q2.weight.zero_()
            if self.out_ang is not None and self.ang_stiff is not None:
                self.out_ang.weight.mul_(0.2)
                self.out_ang.bias.zero_()
                self.ang_stiff.weight.zero_()
                self.ang_stiff.bias.zero_()

    def project_nodes(self, h: torch.Tensor) -> torch.Tensor:
        return self.read_lin(self.norm(h))

    def _eval_pair_mlps(
        self,
        inv_even: torch.Tensor,
        inv_odd: torch.Tensor,
        cond_even: torch.Tensor,
        cond_odd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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

    def compute_angular_node_state(
        self, hp: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compute low-rank (N, 12, M_ang) node tensors and (N, M_ang) signed angular stiffnesses."""
        if self.ang_node_lin is None or self.ang_stiff is None:
            return None, None
        h_ang = self.ang_node_lin(hp)
        tr_hp = (hp[:, 0, :] + hp[:, 4, :] + hp[:, 8, :]) * (1.0 / 3.0)
        lam = self.ang_stiff(tr_hp).float()
        return h_ang, lam

    def eval_angular_edges(
        self,
        h_ang: torch.Tensor,
        z_ij_sub: torch.Tensor,
        z_ji_sub: torch.Tensor,
        si: torch.Tensor,
        sj: torch.Tensor,
        sr: torch.Tensor,
        su: torch.Tensor,
        star_cutoff: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build O(3)-equivariant 3-body angular coupling vectors (g_ij, g_ji) in (P_star, 3, M_ang)."""
        assert self.out_ang is not None
        p_s = int(si.numel())
        m_ang = self.num_angular_channels
        if p_s == 0:
            z_e = h_ang.new_zeros((0, 3, m_ang), dtype=torch.float32)
            return z_e, z_e

        raw_both = self.out_ang(torch.cat((z_ij_sub, z_ji_sub), dim=0)).float()  # (2*P_s, 5*M_ang)
        raw_ij, raw_ji = raw_both.split(p_s, dim=0)

        ha_i = h_ang.index_select(0, si).float()  # (P_s, 12, M_ang)
        ha_j = h_ang.index_select(0, sj).float()
        xi = ha_i[:, :9, :].permute(0, 2, 1).reshape(p_s, m_ang, 3, 3)
        xj = ha_j[:, :9, :].permute(0, 2, 1).reshape(p_s, m_ang, 3, 3)
        pi = ha_i[:, 9:12, :]  # (P_s, 3, M_ang)
        pj = ha_j[:, 9:12, :]
        u32 = su.float()  # (P_s, 3)

        # Matrix-vector contractions X_i u and X_j u in (P_s, 3, M_ang)
        xi_u = torch.matmul(xi, u32[:, None, :, None]).squeeze(-1).permute(0, 2, 1)
        xj_u = torch.matmul(xj, u32[:, None, :, None]).squeeze(-1).permute(0, 2, 1)
        w_s = poly_envelope(sr.float(), float(star_cutoff))[:, None, None]

        def _combine(raw_w: torch.Tensor, u_dir: torch.Tensor, xa_u: torch.Tensor, xb_u: torch.Tensor, pa: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
            cu, cxa, cxb, cpa, cpb = raw_w.split(m_ang, dim=-1)  # each (P_s, M_ang)
            vec = (
                u_dir[:, :, None] * cu[:, None, :]
                + xa_u * cxa[:, None, :]
                + xb_u * cxb[:, None, :]
                + pa * cpa[:, None, :]
                + pb * cpb[:, None, :]
            )
            return vec * w_s

        # Note: for reverse direction (j -> i), unit vector is -u32 so Xa (-u) = -xj_u, Xb (-u) = -xi_u
        g_ij = _combine(raw_ij, u32, xi_u, xj_u, pi, pj)
        g_ji = _combine(raw_ji, -u32, -xj_u, -xi_u, pj, pi)
        return g_ij, g_ji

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
        star_cutoff: float | None = None,
        h_ang: torch.Tensor | None = None,
    ):
        p = int(pair_i.numel())
        if p == 0:
            if self.born_huang_basis:
                return hp.new_zeros((0, 3, 3), dtype=torch.float32), None, None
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

                if self.charge_response_v2:
                    theta_q2 = None
                    if self.out_q2 is not None:
                        from hip_orb.v3_physics import contract_q2_symmetric_blocks

                        z_minus_cf = 0.5 * (z_cf_ij - z_cf_ji)
                        raw_q2 = self.out_q2(z_minus_cf)
                        theta_raw = contract_q2_symmetric_blocks(
                            hp, cf_i, cf_j, cf_u, raw_q2, self.q2_scale
                        )
                        theta_q2 = theta_raw * cf_env[:, None, None]
                    cf_data = {
                        "cf_idx": cf_idx,
                        "cf_i": cf_i,
                        "cf_j": cf_j,
                        "q_ij": q_ij_env,
                        "q_ji": q_ji_env,
                        "theta_q2": theta_q2,
                    }
                else:
                    cf_data = (
                        torch.cat((cf_i, cf_j), dim=0),
                        torch.cat((cf_j, cf_i), dim=0),
                        torch.cat((q_ij_env, q_ji_env), dim=0),
                    )
            elif torch.is_grad_enabled():
                # Ensure DDP(find_unused_parameters=False) sees zero grad rather than None on degenerate batches
                zero_touch = 0.0 * sum(p_t.sum() for p_t in self.out_cf.parameters())
                if self.out_q2 is not None:
                    zero_touch = zero_touch + 0.0 * sum(p_t.sum() for p_t in self.out_q2.parameters())
                b_mat = b_mat + zero_touch.float()

        if not self.born_huang_basis:
            return b_mat, cf_data

        ang_data = None
        if self.out_ang is not None and h_ang is not None and star_cutoff is not None:
            star_sub = torch.nonzero(pair_r < float(star_cutoff), as_tuple=False).reshape(-1)
            if star_sub.numel() > 0:
                g_ij, g_ji = self.eval_angular_edges(
                    h_ang,
                    unique_index_select(z_ij, star_sub),
                    unique_index_select(z_ji, star_sub),
                    pair_i.index_select(0, star_sub),
                    pair_j.index_select(0, star_sub),
                    pair_r.index_select(0, star_sub),
                    pair_u.index_select(0, star_sub),
                    float(star_cutoff),
                )
                ang_data = (star_sub, g_ij, g_ji)
            elif torch.is_grad_enabled():
                z_ang = 0.0 * sum(p_t.sum() for p_t in self.out_ang.parameters())
                b_mat = b_mat + z_ang.float()
        return b_mat, cf_data, ang_data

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
        star_cutoff: float | None = None,
    ):
        hp = self.project_nodes(h)
        if not self.born_huang_basis:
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
        h_ang, ang_lam = self.compute_angular_node_state(hp)
        b_mat, cf_data, ang_data = self.forward_projected_undirected(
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
            star_cutoff=star_cutoff,
            h_ang=h_ang,
        )
        if ang_data is not None and ang_lam is not None:
            ang_pack = (ang_data[0], ang_data[1], ang_data[2], ang_lam)
        elif ang_lam is not None and torch.is_grad_enabled():
            b_mat = b_mat + 0.0 * ang_lam.sum() + (0.0 * h_ang.sum() if h_ang is not None else 0.0)
            ang_pack = None
        else:
            ang_pack = None
        return b_mat, cf_data, ang_pack


class CartesianTensorHIPHead(nn.Module):
    """100% Pure-Cartesian O(3) Rank-2 Matrix Hessian Head + Analytical ZBL + Polarizable Coulomb."""

    def __init__(
        self,
        orb_latent_dim: int = 256,
        channels: int = 192,
        num_layers: int = 3,
        msg_cutoff: float = 7.0,
        readout_cutoff: float = 12.0,
        decay_scale: float = 3.5,
        charge_flux_cutoff: float = 6.0,
        use_charge_flux: bool = True,
        use_zbl: bool = True,
        num_orb_layers: int = 3,
        readout_hidden: int = 384,
        use_bf16_gemms: bool = False,
        readout_version: int = 1,
        born_huang_basis: bool = False,
        charge_response_v2: bool = False,
        num_angular_channels: int = 8,
    ):
        super().__init__()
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
        self.readout_version = int(readout_version)
        self.born_huang_basis = bool(born_huang_basis)
        self.charge_response_v2 = bool(charge_response_v2)
        self.num_angular_channels = int(num_angular_channels)
        if (self.born_huang_basis or self.charge_response_v2) and self.readout_version != 2:
            raise ValueError("born_huang_basis and charge_response_v2 require readout_version == 2")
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
            "readout_version": self.readout_version,
            "structural_asr": True,
        }
        if self.born_huang_basis:
            self.config["born_huang_basis"] = True
            self.config["num_angular_channels"] = self.num_angular_channels
        if self.charge_response_v2:
            self.config["charge_response_v2"] = True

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
            nn.Linear(2 * self.channels, 3 * self.channels),  # trace I (C), polar E_i (C), traceless E_i E_i^T (C)
        )

        self.msg_radial = RadialBesselInvR(self.msg_cutoff, num_bessel=16, num_invr=8)
        self.read_radial = RadialBesselInvR(self.readout_cutoff, num_bessel=20, num_invr=10)

        msg_cond_dim = self.msg_radial.out_dim + 64 * 4 + 5
        self.blocks = nn.ModuleList(
            CartesianMessageBlock(self.channels, msg_cond_dim, cutoff=self.msg_cutoff)
            for _ in range(self.num_layers)
        )

        if self.readout_version == 2:
            cond_even_dim = self.read_radial.out_dim + 64 * 2 + 3
            cond_odd_dim = 64 * 2 + 2
            self.pair_readout = CartesianPairReadoutV2(
                self.channels,
                cond_even_dim=cond_even_dim,
                cond_odd_dim=cond_odd_dim,
                hidden=readout_hidden,
                predict_charge_flux=self.use_charge_flux,
                charge_response_v2=self.charge_response_v2,
                born_huang_basis=self.born_huang_basis,
                num_angular_channels=self.num_angular_channels,
            )
        else:
            read_cond_dim = self.read_radial.out_dim + 64 * 4 + 5
            self.pair_readout = CartesianPairReadout(
                self.channels,
                read_cond_dim,
                hidden=readout_hidden,
                predict_charge_flux=self.use_charge_flux,
            )

    def enable_compiled_submodules(self) -> None:
        """Compile pure-PyTorch node FFN / equivariant linear / norm / readout MLP blocks in-place (preserving state_dict)."""
        self._compiled_mods: list[nn.Module] = []
        for blk in self.blocks:
            for m in (blk.norm, blk.src_lin, blk.dst_lin, blk.agg_lin, blk.ffn):
                m.compile(dynamic=True)
                self._compiled_mods.append(m)
        if self.readout_version == 2:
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

    def _charge_flux_hessian_blocks(self, *args, **kwargs):
        from hip_orb.equivariant_head import EquivariantHIPHead

        return EquivariantHIPHead._charge_flux_hessian_blocks(self, *args, **kwargs)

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

        if self.readout_version == 2:
            star_cutoff = max(self.msg_cutoff, self.charge_flux_cutoff)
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
                    if self.born_huang_basis:
                        b_undir, cf_data, ang_pack = self.pair_readout(
                            h_work,
                            ir,
                            jr,
                            dr,
                            ur,
                            cond_even,
                            cond_odd,
                            read_csr,
                            cf_cutoff=self.charge_flux_cutoff,
                            star_cutoff=star_cutoff,
                        )
                    else:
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
                        ang_pack = None
                else:
                    b_undir = None
                    cf_data = None
                    ang_pack = None

            if n_read_u > 0:
                w_phys_u = (1.0 / (1.0 + (dr / self.decay_scale).pow(3))) * poly_envelope(
                    dr, self.readout_cutoff
                )
                active_blocks = b_undir.to(dtype) * w_phys_u[:, None, None]
                if (
                    self.use_charge_flux
                    and self.charge_response_v2
                    and isinstance(cf_data, dict)
                    and cf_data["theta_q2"] is not None
                ):
                    q2_blocks = (
                        phi_c[cf_data["cf_i"]] - phi_c[cf_data["cf_j"]]
                    )[:, None, None] * cf_data["theta_q2"].to(dtype)
                    active_blocks = active_blocks.index_add(0, cf_data["cf_idx"], q2_blocks)
            else:
                active_blocks = features.positions.new_zeros((0, 3, 3))
                cf_data = None
                ang_pack = None

            if self.born_huang_basis:
                b_sym = 0.5 * (active_blocks + active_blocks.transpose(-1, -2))
                ang_g_ij = ang_pack[1].to(dtype) if ang_pack is not None else None
                ang_g_ji = ang_pack[2].to(dtype) if ang_pack is not None else None
                ang_lam = ang_pack[3].to(dtype) if ang_pack is not None else None
                blocks, diagonal, star_geom, star_sub = born_huang_assemble_blocks(
                    features.positions,
                    sizes,
                    node_owner,
                    i_all,
                    j_all,
                    ir,
                    jr,
                    dr,
                    ur,
                    b_sym,
                    star_cutoff,
                    ang_g_ij=ang_g_ij,
                    ang_g_ji=ang_g_ji,
                    ang_lambda=ang_lam,
                    sizes_gpu=sizes_gpu,
                )
            else:
                star_geom = None
                star_sub = None
                row_sum = features.positions.new_zeros((n_atoms, 3, 3))
                if n_read_u > 0:
                    row_sum.index_add_(0, ir, active_blocks)
                    row_sum.index_add_(0, jr, active_blocks.transpose(-1, -2))
                diagonal = -0.5 * (row_sum + row_sum.transpose(-1, -2))

                blocks = features.positions.new_zeros((i_all.numel(), 3, 3))
                if n_read_u > 0:
                    blocks.index_copy_(0, read_idx, active_blocks)

            if self.use_charge_flux and cf_data is not None:
                if self.charge_response_v2 and isinstance(cf_data, dict):
                    cf_in_star = (
                        torch.searchsorted(star_sub, cf_data["cf_idx"])
                        if (self.born_huang_basis and star_sub is not None and star_sub.numel() > 0)
                        else None
                    )
                    pol_off, pol_diag = sparse_local_charge_flux_hessian_blocks(
                        features.positions,
                        charges,
                        sizes,
                        node_owner,
                        i_all,
                        j_all,
                        cf_data["cf_i"],
                        cf_data["cf_j"],
                        cf_data["q_ij"].to(dtype),
                        cf_data["q_ji"].to(dtype),
                        features.constant,
                        star_geom=star_geom if self.born_huang_basis else None,
                        cf_in_star_idx=cf_in_star,
                        sizes_gpu=sizes_gpu,
                    )
                else:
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
        else:
            dir_src = torch.cat((ir, jr), dim=0)
            dir_dst = torch.cat((jr, ir), dim=0)
            dir_r = torch.cat((dr, dr), dim=0)
            dir_u = torch.cat((ur, -ur), dim=0)
            common_pair_scalars = torch.cat(
                (
                    z_emb[dir_src],
                    z_emb[dir_dst],
                    torch.cat((e_sym_u, e_sym_u), dim=0),
                    torch.cat((e_anti_u, -e_anti_u), dim=0),
                    charges[dir_src, None],
                    charges[dir_dst, None],
                    (charges[dir_src] * charges[dir_dst])[:, None],
                    (phi_scaled[dir_src] - phi_scaled[dir_dst])[:, None],
                    torch.cat((pres_u, pres_u), dim=0)[:, None],
                ),
                dim=-1,
            )
            read_csr = (
                build_bidirectional_csr(dir_src, dir_dst, n_atoms)
                if (n_read_u > 0 and torch.is_grad_enabled())
                else _empty_csr(device, n_atoms)
            )

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                h_work = h.to(torch.bfloat16) if use_bf16 else h
                for block in self.blocks:
                    h_work = block(h_work, m_src, m_dst, m_u, m_cond, m_env, msg_csr)

                if n_read_u > 0:
                    dr_rad = self.read_radial(dr)
                    r_cond = torch.cat((torch.cat((dr_rad, dr_rad), dim=0), common_pair_scalars), dim=-1)
                    blocks_dir, qf_vec_dir = self.pair_readout(
                        h_work, dir_src, dir_dst, dir_u, r_cond, read_csr
                    )
                else:
                    blocks_dir = None
                    qf_vec_dir = None

            if n_read_u > 0:
                blocks_dir = blocks_dir.to(dtype)
                if qf_vec_dir is not None:
                    qf_vec_dir = qf_vec_dir.to(dtype)
                w_phys = (1.0 / (1.0 + (dir_r / self.decay_scale).pow(3))) * poly_envelope(
                    dir_r, self.readout_cutoff
                )
                blocks_dir = blocks_dir * w_phys[:, None, None]
                b_fwd, b_rev = blocks_dir.split(n_read_u, dim=0)
                active_blocks = 0.5 * (b_fwd + b_rev.transpose(-1, -2))
            else:
                active_blocks = features.positions.new_zeros((0, 3, 3))
                qf_vec_dir = None

            # Symmetric structural ASR
            row_sum = features.positions.new_zeros((n_atoms, 3, 3))
            if n_read_u > 0:
                row_sum.index_add_(0, ir, active_blocks)
                row_sum.index_add_(0, jr, active_blocks.transpose(-1, -2))
            diagonal = -0.5 * (row_sum + row_sum.transpose(-1, -2))

            blocks = features.positions.new_zeros((i_all.numel(), 3, 3))
            if n_read_u > 0:
                blocks.index_copy_(0, read_idx, active_blocks)

            # 5. Equivariant Charge-Flux Polarization Hessian
            if self.use_charge_flux and qf_vec_dir is not None and n_read_u > 0:
                cf_sub = torch.nonzero(dir_r < self.charge_flux_cutoff, as_tuple=False).reshape(-1)
                if cf_sub.numel() > 0:
                    cf_env = poly_envelope(dir_r[cf_sub], self.charge_flux_cutoff)
                    cf_v = qf_vec_dir[cf_sub] * cf_env[:, None]
                    pol_off, pol_diag = self._charge_flux_hessian_blocks(
                        features.positions,
                        charges,
                        sizes,
                        node_owner,
                        i_all,
                        j_all,
                        dir_src[cf_sub],
                        dir_dst[cf_sub],
                        cf_v,
                        features.constant,
                    )
                    blocks = blocks + pol_off
                    diagonal = diagonal + pol_diag

        # 6. Analytical Fixed-Charge Coulomb + ZBL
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

            if self.born_huang_basis:
                masses = atomic_mass_table(str(device))[numbers]
                phys_off, phys_diag = project_packed_blocks_eckart(
                    phys_off,
                    phys_diag,
                    features.positions,
                    masses,
                    i_all,
                    j_all,
                    node_owner,
                    len(sizes),
                )
            blocks = blocks + phys_off
            diagonal = diagonal + phys_diag

        if as_tensor == "pair-blocks":
            return blocks, diagonal
        return assemble(indices, features.positions, sizes, blocks, diagonal, as_tensor=as_tensor)


class CartesianTensorHIPOrb(nn.Module):
    """Frozen Cartesian OrbMol-v2 + 100% Pure-Cartesian O(3) Rank-2 Matrix Head + ZBL & Polarizable Coulomb."""

    def __init__(
        self,
        base,
        adapter,
        *,
        channels: int = 192,
        num_layers: int = 3,
        msg_cutoff: float = 7.0,
        readout_cutoff: float = 12.0,
        decay_scale: float = 3.5,
        charge_flux_cutoff: float = 6.0,
        use_charge_flux: bool = True,
        use_zbl: bool = True,
        num_orb_layers: int = 3,
        readout_hidden: int = 384,
        use_bf16_gemms: bool = False,
        readout_version: int = 1,
        born_huang_basis: bool = False,
        charge_response_v2: bool = False,
        num_angular_channels: int = 8,
        pure_geometry_only: bool = False,
    ):
        super().__init__()
        self._train_base = False
        self.pure_geometry_only = bool(pure_geometry_only)
        self.base = base.requires_grad_(False).eval()
        self.adapter = adapter
        latent_dim = base.model.gnn_stacks[-1].latent_dim
        self.head = CartesianTensorHIPHead(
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
            born_huang_basis=born_huang_basis,
            charge_response_v2=charge_response_v2,
            num_angular_channels=num_angular_channels,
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
        from hip_orb.equivariant_head import EquivariantHIPOrb

        EquivariantHIPOrb.enable_compiled_backbone(self)

    def enable_fast_inference(
        self,
        *,
        backbone_dtype: str | torch.dtype = "fp16",
        head_dtype: str | torch.dtype = "bf16",
        precision_mode: str = "auto",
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
        from hip_orb.fast_inference import FastHIPOrbPredictor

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
        from hip_orb.rigid_projection import RigidProjection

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

    def features(self, graph, *, sizes=None, base_out=None):
        from hip_orb.equivariant_head import EquivariantHIPOrb

        return EquivariantHIPOrb.features(self, graph, sizes=sizes, base_out=base_out)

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
