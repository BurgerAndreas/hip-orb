"""Exact SO(3)/SO(2) lmax=2 Equivariant Cartesian-Irrep Hessian Head + Physics Decomposition for Frozen OrbMol-v2."""

from __future__ import annotations

import contextlib
import math
import torch
from torch import nn
from torch.nn import functional as F

from hip_orb.block_layout import assemble, layout
from hip_orb.coulomb import fixed_charge_blocks
from hip_orb.zbl import zbl_pair_blocks


def _build_orthonormal_3x3_basis() -> torch.Tensor:
    """Return 9 orthonormal 3x3 basis matrices ordered as l=0 (1), l=1 (3), l=2 (5).

    Index layout in local z-aligned edge frame:
      0: l=0, m=0   (isotropic symmetric: I / sqrt(3))
      1: l=1, m=0   (axial skew xy: (E01 - E10) / sqrt(2))
      2: l=1, m=1c  (skew xz: (E02 - E20) / sqrt(2))
      3: l=1, m=1s  (skew yz: (E12 - E21) / sqrt(2))
      4: l=2, m=0   (longitudinal traceless: diag(-1, -1, 2) / sqrt(6))
      5: l=2, m=1c  (mixed symmetric xz: (E02 + E20) / sqrt(2))
      6: l=2, m=1s  (mixed symmetric yz: (E12 + E21) / sqrt(2))
      7: l=2, m=2c  (transverse traceless x^2-y^2: (E00 - E11) / sqrt(2))
      8: l=2, m=2s  (transverse traceless xy: (E01 + E10) / sqrt(2))
    """
    B = torch.zeros((9, 3, 3), dtype=torch.float64)
    s2 = 1.0 / math.sqrt(2.0)
    s3 = 1.0 / math.sqrt(3.0)
    s6 = 1.0 / math.sqrt(6.0)

    # 0: l=0, m=0
    B[0, 0, 0] = B[0, 1, 1] = B[0, 2, 2] = s3
    # 1: l=1, m=0
    B[1, 0, 1] = s2
    B[1, 1, 0] = -s2
    # 2: l=1, m=1c
    B[2, 0, 2] = s2
    B[2, 2, 0] = -s2
    # 3: l=1, m=1s
    B[3, 1, 2] = s2
    B[3, 2, 1] = -s2
    # 4: l=2, m=0
    B[4, 0, 0] = -s6
    B[4, 1, 1] = -s6
    B[4, 2, 2] = 2.0 * s6
    # 5: l=2, m=1c
    B[5, 0, 2] = B[5, 2, 0] = s2
    # 6: l=2, m=1s
    B[6, 1, 2] = B[6, 2, 1] = s2
    # 7: l=2, m=2c
    B[7, 0, 0] = s2
    B[7, 1, 1] = -s2
    # 8: l=2, m=2s
    B[8, 0, 1] = B[8, 1, 0] = s2
    return B.float()


def poly_envelope(r: torch.Tensor, cutoff: float) -> torch.Tensor:
    """C^2 smooth polynomial cutoff: 1 - 10 t^3 + 15 t^4 - 6 t^5 for t = r / cutoff < 1."""
    t = (r / cutoff).clamp(min=0.0, max=1.0)
    t3 = t * t * t
    env = 1.0 - t3 * (10.0 - t * (15.0 - 6.0 * t))
    return env * (r < cutoff).to(r.dtype)


def build_edge_frames_and_wigner(
    unit_vec: torch.Tensor,
    B_l1: torch.Tensor,
    B_l2: torch.Tensor,
    roll_angle: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct right-handed local frames Q = [e1, e2, u] and block-diagonal Wigner (D1, D2)."""
    with torch.amp.autocast(device_type=unit_vec.device.type, enabled=False):
        # Always compute frames in FP64 so D1, D2 are orthogonal to 1e-15 even under TF32/BF16
        u = unit_vec.to(torch.float64)
        u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        ex = torch.zeros_like(u)
        ex[:, 0] = 1.0
        ey = torch.zeros_like(u)
        ey[:, 1] = 1.0
        ref = torch.where(u[:, 0:1].abs() < 0.9, ex, ey)

        e2 = torch.linalg.cross(u, ref, dim=-1)
        e2 = e2 / e2.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        e1 = torch.linalg.cross(e2, u, dim=-1)

        if roll_angle is not None:
            ca = torch.cos(roll_angle.to(torch.float64)).unsqueeze(-1)
            sa = torch.sin(roll_angle.to(torch.float64)).unsqueeze(-1)
            e1_new = ca * e1 + sa * e2
            e2_new = -sa * e1 + ca * e2
            e1, e2 = e1_new, e2_new

        # Q columns are [e1, e2, u]: shape (E, 3, 3) -> Kronecker QQ: (E, 9, 9)
        Q = torch.stack((e1, e2, u), dim=-1)
        QQ = (Q[:, :, None, :, None] * Q[:, None, :, None, :]).reshape(-1, 9, 9)
        b12 = torch.cat(
            (
                B_l1.to(dtype=torch.float64, device=u.device).reshape(3, 9),
                B_l2.to(dtype=torch.float64, device=u.device).reshape(5, 9),
            ),
            dim=0,
        )  # (8, 9)
        D12 = torch.matmul(b12, torch.matmul(QQ, b12.T)).transpose(-1, -2)  # (E, 8, 8)
        D1 = D12[:, :3, :3].to(unit_vec.dtype).contiguous()
        D2 = D12[:, 3:, 3:].to(unit_vec.dtype).contiguous()
        return D1, D2


def to_edge_frame(h: torch.Tensor, D1: torch.Tensor, D2: torch.Tensor) -> torch.Tensor:
    """Rotate (E, C, 9) tensors from global frame into local edge frame."""
    d1 = D1.to(h.dtype)
    d2 = D2.to(h.dtype)
    h0 = h[:, :, 0:1]
    h1 = torch.bmm(h[:, :, 1:4], d1.transpose(-1, -2))
    h2 = torch.bmm(h[:, :, 4:9], d2.transpose(-1, -2))
    return torch.cat((h0, h1, h2), dim=-1)


def to_global_frame(h_loc: torch.Tensor, D1: torch.Tensor, D2: torch.Tensor) -> torch.Tensor:
    """Rotate (E, C, 9) or (E, 9) tensors from local edge frame back to global frame."""
    squeeze = h_loc.ndim == 2
    if squeeze:
        h_loc = h_loc.unsqueeze(1)
    d1 = D1.to(h_loc.dtype)
    d2 = D2.to(h_loc.dtype)
    h0 = h_loc[:, :, 0:1]
    h1 = torch.bmm(h_loc[:, :, 1:4], d1)
    h2 = torch.bmm(h_loc[:, :, 4:9], d2)
    out = torch.cat((h0, h1, h2), dim=-1)
    return out.squeeze(1) if squeeze else out


def vector_to_l1(vec: torch.Tensor) -> torch.Tensor:
    """Map polar 3D vector (..., 3) = (vx, vy, vz) to l=1 skew coefficients (-vz, +vy, -vx)."""
    return torch.stack((-vec[..., 2], vec[..., 1], -vec[..., 0]), dim=-1)


def l1_to_vector(c1: torch.Tensor) -> torch.Tensor:
    """Inverse map from l=1 skew coefficients (..., 3) = (c_m0, c_1c, c_1s) to 3D vector (vx, vy, vz)."""
    return torch.stack((-c1[..., 2], c1[..., 1], -c1[..., 0]), dim=-1)


class EquivariantRMSNorm(nn.Module):
    """SO(3)-equivariant RMS normalization across channels separately for l=0, l=1, l=2."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.g0 = nn.Parameter(torch.ones(1, channels, 1))
        self.g1 = nn.Parameter(torch.ones(1, channels, 1))
        self.g2 = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (N, C, 9) - compute RMS statistics in FP32 for numerical safety under BF16 autocast
        hf = h.float() if h.dtype in (torch.float16, torch.bfloat16) else h
        h0 = hf[:, :, 0:1]
        h1 = hf[:, :, 1:4]
        h2 = hf[:, :, 4:9]
        rms0 = h0.square().mean(dim=1, keepdim=True).add(self.eps).rsqrt()
        rms1 = h1.square().sum(dim=-1, keepdim=True).mean(dim=1, keepdim=True).add(self.eps).rsqrt()
        rms2 = h2.square().sum(dim=-1, keepdim=True).mean(dim=1, keepdim=True).add(self.eps).rsqrt()
        out = torch.cat(
            (h0 * rms0 * self.g0, h1 * rms1 * self.g1, h2 * rms2 * self.g2), dim=-1
        )
        return out.to(h.dtype)


class SO2ComplexLinear(nn.Module):
    """Exact SO(2)-equivariant complex linear layer (W_re + i W_im)(x + i y) via one GEMM."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        scale = 1.0 / math.sqrt(2.0 * in_channels)
        self.w_re = nn.Parameter(torch.randn(out_channels, in_channels) * scale)
        self.w_im = nn.Parameter(torch.randn(out_channels, in_channels) * scale)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Avoid allocating concatenated (E, 2*in) input and (2*out, 2*in) weight copies in HBM
        out_x = F.linear(x, self.w_re) - F.linear(y, self.w_im)
        out_y = F.linear(x, self.w_im) + F.linear(y, self.w_re)
        return out_x, out_y


class RadialBesselInvR(nn.Module):
    """Rich smooth radial basis combining trainable Bessel functions and smooth inverse powers."""

    def __init__(self, cutoff: float, num_bessel: int = 16, num_invr: int = 8):
        super().__init__()
        self.cutoff = float(cutoff)
        freqs = torch.arange(1, num_bessel + 1, dtype=torch.float32) * (math.pi / self.cutoff)
        self.freqs = nn.Parameter(freqs)
        centers = torch.linspace(0.8, 5.0, num_invr)
        self.register_buffer("invr_scales", centers)
        self.out_dim = num_bessel + num_invr + 1

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        # r: (E,)
        r_safe = r.clamp_min(1e-4).unsqueeze(-1)
        bessel = torch.sin(self.freqs * r_safe) / (r_safe / self.cutoff + 0.1)
        invr = 1.0 / (1.0 + (r_safe / self.invr_scales).square())
        log_r = torch.log1p(r_safe)
        return torch.cat((bessel, invr, log_r), dim=-1)


class EquivariantAtomFFN(nn.Module):
    """On-site intra-atom SO(3)-equivariant channel mixing + tensor product (l1 x l1 -> l0 + l2)."""

    def __init__(self, channels: int, hidden_mult: int = 2):
        super().__init__()
        self.norm = EquivariantRMSNorm(channels)
        mid = channels * hidden_mult
        # l1 projection for intra-atom l1 (x) l1 -> l0, l2
        self.l1_u = nn.Linear(channels, channels, bias=False)
        self.l1_v = nn.Linear(channels, channels, bias=False)

        # Scalar MLP takes l=0 (C) + ||l=1||^2 (C) + ||l=2||^2 (C) + <l1_u, l1_v> (C) -> mid -> 3*C (l0_out + g1 + g2)
        self.scalar_mlp = nn.Sequential(
            nn.Linear(4 * channels, mid),
            nn.SiLU(),
            nn.Linear(mid, 3 * channels),
        )
        self.l1_lin = nn.Linear(channels, channels, bias=False)
        self.l2_lin = nn.Linear(channels, channels, bias=False)
        self.l2_quad_lin = nn.Linear(channels, channels, bias=False)

    def forward(self, h: torch.Tensor, B_l2: torch.Tensor) -> torch.Tensor:
        # h: (N, C, 9)
        hn = self.norm(h)
        h0 = hn[:, :, 0]  # (N, C)
        h1 = hn[:, :, 1:4]  # (N, C, 3)
        h2 = hn[:, :, 4:9]  # (N, C, 5)

        n1 = h1.square().sum(dim=-1)  # (N, C) invariant
        n2 = h2.square().sum(dim=-1)  # (N, C) invariant

        # Convert l1 to 3D polar vectors (N, 3, C) -> linear mix -> (N, C, 3)
        v1 = l1_to_vector(h1).transpose(1, 2)  # (N, 3, C)
        u_vec = self.l1_u(v1).transpose(1, 2)  # (N, C, 3)
        w_vec = self.l1_v(v1).transpose(1, 2)  # (N, C, 3)
        dot_uw = (u_vec * w_vec).sum(dim=-1)  # (N, C) invariant

        # Direct closed-form symmetric traceless outer product projected onto B_l2 (5 components, zero 4D tensor)
        ux, uy, uz = u_vec[..., 0], u_vec[..., 1], u_vec[..., 2]
        wx, wy, wz = w_vec[..., 0], w_vec[..., 1], w_vec[..., 2]
        s2 = 0.7071067811865475  # 1 / sqrt(2)
        s6 = 0.4082482904638631  # 1 / sqrt(6)
        quad_l2 = torch.stack(
            (
                (-ux * wx - uy * wy + 2.0 * uz * wz) * s6,
                (ux * wz + uz * wx) * s2,
                (uy * wz + uz * wy) * s2,
                (ux * wx - uy * wy) * s2,
                (ux * wy + uy * wx) * s2,
            ),
            dim=-1,
        )

        s_in = torch.cat((h0, n1, n2, dot_uw), dim=-1)
        d0, g1, g2 = self.scalar_mlp(s_in).chunk(3, dim=-1)

        h1_mix = self.l1_lin(h1.transpose(1, 2)).transpose(1, 2) * g1.unsqueeze(-1)
        h2_mix = (
            self.l2_lin(h2.transpose(1, 2)).transpose(1, 2)
            + self.l2_quad_lin(quad_l2.transpose(1, 2)).transpose(1, 2)
        ) * g2.unsqueeze(-1)

        delta = torch.cat((d0.unsqueeze(-1), h1_mix, h2_mix), dim=-1)
        return h + delta


class SO2MessageBlock(nn.Module):
    """SO(3)/SO(2) lmax=2 equivariant message passing with Clebsch-Gordan m-stream products."""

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
        self.norm = EquivariantRMSNorm(channels)

        # Edge radial/chemical conditioning -> gates & biases
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_cond_dim, 2 * channels),
            nn.SiLU(),
            nn.Linear(2 * channels, 3 * channels),
        )

        # m=0 stream: src (3C) + dst (3C) + m1_dot (2C) + m1_cross (2C) + m2_dot (C) + edge_cond (C) = 12C
        self.m0_mlp = nn.Sequential(
            nn.Linear(12 * channels, 4 * channels),
            nn.SiLU(),
            nn.Linear(4 * channels, 7 * channels),  # 3C m0_out + 2C gate_m1 + C gate_m2 + C gate_geom
        )

        # m=1 stream: src (2C) + dst (2C) + CG(m2_src x bar{m1_dst}) (C) = 5C -> 2C
        self.m1_conv1 = SO2ComplexLinear(5 * channels, 2 * channels)
        self.m1_conv2 = SO2ComplexLinear(2 * channels, 2 * channels)

        # m=2 stream: src (C) + dst (C) + CG(m1_src x m1_dst) (C) + CG(m1_src^2) (C) = 4C -> C
        self.m2_conv1 = SO2ComplexLinear(4 * channels, channels)
        self.m2_conv2 = SO2ComplexLinear(channels, channels)

        self.ffn = EquivariantAtomFFN(channels)

    def forward(
        self,
        h: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_cond: torch.Tensor,
        env: torch.Tensor,
        D1: torch.Tensor,
        D2: torch.Tensor,
        B_l2: torch.Tensor,
    ) -> torch.Tensor:
        if src.numel() == 0:
            return self.ffn(h, B_l2)

        C = self.channels
        hn = self.norm(h)
        hi = to_edge_frame(hn[src], D1, D2)  # (E, C, 9)
        hj = to_edge_frame(hn[dst], D1, D2)  # (E, C, 9)

        e_mod0, e_mod1, e_mod2 = self.edge_mlp(edge_cond).chunk(3, dim=-1)  # each (E, C)

        # Extract m-streams:
        # m=0: indices [0, 1, 4] -> (E, 3C)
        m0_i = torch.cat((hi[:, :, 0], hi[:, :, 1], hi[:, :, 4]), dim=-1)
        m0_j = torch.cat((hj[:, :, 0], hj[:, :, 1], hj[:, :, 4]), dim=-1)

        # m=1: cos indices [2, 5], sin indices [3, 6] -> (E, 2C)
        x1_i = torch.cat((hi[:, :, 2], hi[:, :, 5]), dim=-1)
        y1_i = torch.cat((hi[:, :, 3], hi[:, :, 6]), dim=-1)
        x1_j = torch.cat((hj[:, :, 2], hj[:, :, 5]), dim=-1)
        y1_j = torch.cat((hj[:, :, 3], hj[:, :, 6]), dim=-1)

        # m=2: cos index 7, sin index 8 -> (E, C)
        x2_i, y2_i = hi[:, :, 7], hi[:, :, 8]
        x2_j, y2_j = hj[:, :, 7], hj[:, :, 8]

        # Exact SO(2) Clebsch-Gordan bilinear invariants & covariants!
        m1_dot = x1_i * x1_j + y1_i * y1_j  # (E, 2C), m=0
        m1_cross = y1_i * x1_j - x1_i * y1_j  # (E, 2C), m=0
        m2_dot = x2_i * x2_j + y2_i * y2_j  # (E, C), m=0

        # m=2 x bar{m=1} -> m=1 (use l=2 m=1 part hi[:,:,5/6])
        cg1_x = x2_i * hj[:, :, 5] + y2_i * hj[:, :, 6]  # (E, C)
        cg1_y = y2_i * hj[:, :, 5] - x2_i * hj[:, :, 6]  # (E, C)

        # m=1 x m=1 -> m=2 (use l=1 m=1 part hi[:,:,2/3] & l=2 m=1 part hi[:,:,5/6] summed)
        u1i_x = hi[:, :, 2] + hi[:, :, 5]
        u1i_y = hi[:, :, 3] + hi[:, :, 6]
        u1j_x = hj[:, :, 2] + hj[:, :, 5]
        u1j_y = hj[:, :, 3] + hj[:, :, 6]
        cg2_ij_x = u1i_x * u1j_x - u1i_y * u1j_y
        cg2_ij_y = u1i_x * u1j_y + u1i_y * u1j_x
        cg2_ii_x = u1i_x * u1i_x - u1i_y * u1i_y
        cg2_ii_y = 2.0 * u1i_x * u1i_y

        m0_in = torch.cat((m0_i, m0_j, m1_dot, m1_cross, m2_dot, e_mod0), dim=-1)
        m0_all = self.m0_mlp(m0_in)
        out_c0, out_c1, out_c4, g1_a, g1_b, g2, g_geom = m0_all.split(C, dim=-1)
        # Explicit edge unit-vector injection into longitudinal l=2 (c4) and axial/vector (c1):
        out_c4 = out_c4 + g_geom * e_mod2

        g1 = F.silu(torch.cat((g1_a, g1_b), dim=-1) + torch.cat((e_mod1, e_mod1), dim=-1))
        g2_act = F.silu(g2 + e_mod2)

        x1_in = torch.cat((x1_i, x1_j, cg1_x), dim=-1)
        y1_in = torch.cat((y1_i, y1_j, cg1_y), dim=-1)
        x1_h, y1_h = self.m1_conv1(x1_in, y1_in)
        out_x1, out_y1 = self.m1_conv2(x1_h * g1, y1_h * g1)
        out_c2, out_c5 = out_x1.chunk(2, dim=-1)
        out_c3, out_c6 = out_y1.chunk(2, dim=-1)

        x2_in = torch.cat((x2_i, x2_j, cg2_ij_x, cg2_ii_x), dim=-1)
        y2_in = torch.cat((y2_i, y2_j, cg2_ij_y, cg2_ii_y), dim=-1)
        x2_h, y2_h = self.m2_conv1(x2_in, y2_in)
        out_c7, out_c8 = self.m2_conv2(x2_h * g2_act, y2_h * g2_act)

        msg_loc = torch.stack(
            (out_c0, out_c1, out_c2, out_c3, out_c4, out_c5, out_c6, out_c7, out_c8), dim=-1
        )
        msg_loc = msg_loc * (env[:, None, None] * self.inv_sqrt_deg)
        msg_glob = to_global_frame(msg_loc, D1, D2)

        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg_glob)
        return self.ffn(h + agg, B_l2)


class SO2PairReadout(nn.Module):
    """SO(3)/SO(2) Clebsch-Gordan Bilinear Pair Readout -> general 3x3 block + optional 3D charge-flux vector."""

    def __init__(self, channels: int, pair_cond_dim: int, hidden: int = 384, predict_charge_flux: bool = True):
        super().__init__()
        self.channels = channels
        self.predict_charge_flux = predict_charge_flux
        self.norm = EquivariantRMSNorm(channels)

        self.cond_mlp = nn.Sequential(
            nn.Linear(pair_cond_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3 * channels),
        )

        # m=0 invariants: m0_i (3C) + m0_j (3C) + m1_dot (2C) + m1_cross (2C) + m2_dot (C) + m2_cross (C) + cond0 (C) = 13C
        m0_out_dim = 3 + int(predict_charge_flux)  # (c0, c1, c4) [+ qflux_z] + gates for m1 & m2!
        self.m0_head = nn.Sequential(
            nn.Linear(13 * channels, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, m0_out_dim + 3 * channels),
        )

        # m=1 doublets: src (2C) + dst (2C) + CG(m2_i x bar{m1_j}) (2C) + CG(m2_j x bar{m1_i}) (2C) = 8C -> 2C -> (2 + qflux_xy) doublets
        m1_out_doublets = 2 + int(predict_charge_flux)  # (c2/c3 skew, c5/c6 mixed_sym, [+ qflux_xy])
        self.m1_conv1 = SO2ComplexLinear(8 * channels, 2 * channels)
        self.m1_conv2 = SO2ComplexLinear(2 * channels, m1_out_doublets)

        # m=2 doublets: src (C) + dst (C) + CG(m1_i x m1_i) (2C) + CG(m1_j x m1_j) (2C) + CG(m1_i x m1_j) (2C) = 8C -> C -> 1 doublet (c7/c8 trless_T)
        self.m2_conv1 = SO2ComplexLinear(8 * channels, channels)
        self.m2_conv2 = SO2ComplexLinear(channels, 1)

        if predict_charge_flux:
            # Initialize charge-flux final rows to zero so training starts cleanly from fixed-charge Coulomb
            with torch.no_grad():
                self.m0_head[-1].weight[3].zero_()
                self.m0_head[-1].bias[3].zero_()
                self.m1_conv2.w_re[2].zero_()
                self.m1_conv2.w_im[2].zero_()

    def forward(
        self,
        h: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        pair_cond: torch.Tensor,
        D1: torch.Tensor,
        D2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        C = self.channels
        hn = self.norm(h)
        hi = to_edge_frame(hn[a], D1, D2)  # (P, C, 9)
        hj = to_edge_frame(hn[b], D1, D2)  # (P, C, 9)

        c_mod0, c_mod1, c_mod2 = self.cond_mlp(pair_cond).chunk(3, dim=-1)

        m0_i = torch.cat((hi[:, :, 0], hi[:, :, 1], hi[:, :, 4]), dim=-1)
        m0_j = torch.cat((hj[:, :, 0], hj[:, :, 1], hj[:, :, 4]), dim=-1)

        x1_i = torch.cat((hi[:, :, 2], hi[:, :, 5]), dim=-1)  # (P, 2C)
        y1_i = torch.cat((hi[:, :, 3], hi[:, :, 6]), dim=-1)
        x1_j = torch.cat((hj[:, :, 2], hj[:, :, 5]), dim=-1)
        y1_j = torch.cat((hj[:, :, 3], hj[:, :, 6]), dim=-1)

        x2_i, y2_i = hi[:, :, 7], hi[:, :, 8]  # (P, C)
        x2_j, y2_j = hj[:, :, 7], hj[:, :, 8]

        # All SO(2) invariants (dihedral cos & sin!)
        m1_dot = x1_i * x1_j + y1_i * y1_j  # (P, 2C)
        m1_cross = y1_i * x1_j - x1_i * y1_j  # (P, 2C)
        m2_dot = x2_i * x2_j + y2_i * y2_j  # (P, C)
        m2_cross = y2_i * x2_j - x2_i * y2_j  # (P, C)

        m0_in = torch.cat((m0_i, m0_j, m1_dot, m1_cross, m2_dot, m2_cross, c_mod0), dim=-1)
        m0_raw = self.m0_head(m0_in)
        n_m0_scalars = 3 + int(self.predict_charge_flux)
        m0_scalars = m0_raw[:, :n_m0_scalars]
        g1_raw, g2_raw = m0_raw[:, n_m0_scalars : n_m0_scalars + 2 * C], m0_raw[:, n_m0_scalars + 2 * C :]

        c0, c1, c4 = m0_scalars[:, 0:1], m0_scalars[:, 1:2], m0_scalars[:, 2:3]
        qf_m0 = m0_scalars[:, 3:4] if self.predict_charge_flux else None

        # Clebsch-Gordan m=2 x bar{m=1} -> m=1 (2C + 2C = 4C doublets)
        x2_i_rep = torch.cat((x2_i, x2_i), dim=-1)
        y2_i_rep = torch.cat((y2_i, y2_i), dim=-1)
        x2_j_rep = torch.cat((x2_j, x2_j), dim=-1)
        y2_j_rep = torch.cat((y2_j, y2_j), dim=-1)
        cg1_ij_x = x2_i_rep * x1_j + y2_i_rep * y1_j
        cg1_ij_y = y2_i_rep * x1_j - x2_i_rep * y1_j
        cg1_ji_x = x2_j_rep * x1_i + y2_j_rep * y1_i
        cg1_ji_y = y2_j_rep * x1_i - x2_j_rep * y1_i

        x1_all = torch.cat((x1_i, x1_j, cg1_ij_x, cg1_ji_x), dim=-1)  # (P, 8C)
        y1_all = torch.cat((y1_i, y1_j, cg1_ij_y, cg1_ji_y), dim=-1)
        x1_h, y1_h = self.m1_conv1(x1_all, y1_all)
        g1 = F.silu(g1_raw + torch.cat((c_mod1, c_mod1), dim=-1))
        m1_out_x, m1_out_y = self.m1_conv2(x1_h * g1, y1_h * g1)

        c2, c5 = m1_out_x[:, 0:1], m1_out_x[:, 1:2]
        c3, c6 = m1_out_y[:, 0:1], m1_out_y[:, 1:2]

        # Clebsch-Gordan m=1 x m=1 -> m=2 (angle planes & dihedral bisectors! 2C + 2C + 2C = 6C doublets)
        cg2_ii_x = x1_i * x1_i - y1_i * y1_i
        cg2_ii_y = 2.0 * x1_i * y1_i
        cg2_jj_x = x1_j * x1_j - y1_j * y1_j
        cg2_jj_y = 2.0 * x1_j * y1_j
        cg2_ij_x = x1_i * x1_j - y1_i * y1_j
        cg2_ij_y = x1_i * y1_j + y1_i * x1_j

        x2_all = torch.cat((x2_i, x2_j, cg2_ii_x, cg2_jj_x, cg2_ij_x), dim=-1)  # (P, 8C)
        y2_all = torch.cat((y2_i, y2_j, cg2_ii_y, cg2_jj_y, cg2_ij_y), dim=-1)
        x2_h, y2_h = self.m2_conv1(x2_all, y2_all)
        g2 = F.silu(g2_raw + c_mod2)
        c7, c8 = self.m2_conv2(x2_h * g2, y2_h * g2)

        c_loc = torch.cat((c0, c1, c2, c3, c4, c5, c6, c7, c8), dim=-1)  # (P, 9)
        c_glob = to_global_frame(c_loc, D1, D2)  # (P, 9)

        q_vec_glob = None
        if self.predict_charge_flux:
            qf_loc_l1 = torch.cat((qf_m0, m1_out_x[:, 2:3], m1_out_y[:, 2:3]), dim=-1)  # (P, 3)
            qf_glob_l1 = torch.bmm(qf_loc_l1.unsqueeze(1), D1.to(qf_loc_l1.dtype)).squeeze(1)
            q_vec_glob = l1_to_vector(qf_glob_l1)  # (P, 3) polar vector in global frame!

        return c_glob, q_vec_glob


class EquivariantHIPHead(nn.Module):
    """Full SO(3)/SO(2) Equivariant Hessian Head + Analytical ZBL + Fixed & Polarizable Coulomb."""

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
        self.translation_projection = False

        self.config = {
            "head_type": "equivariant_so2_l2",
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
            "structural_asr": True,
        }

        B = _build_orthonormal_3x3_basis()
        self.register_buffer("B_basis", B, persistent=False)
        self.register_buffer("B_basis_flat", B.reshape(9, 9).clone(), persistent=False)
        self.register_buffer("B_l1", B[1:4].clone(), persistent=False)
        self.register_buffer("B_l2", B[4:9].clone(), persistent=False)

        # Persistent per-channel SO(3) scalar-purity gates on frozen Orb node/edge features
        self.register_buffer("orb_node_gates", torch.ones(self.num_orb_layers, self.orb_latent_dim))
        self.register_buffer("orb_edge_gate", torch.ones(self.orb_latent_dim))
        self.register_buffer("gates_calibrated", torch.tensor(False, dtype=torch.bool))

        self.atom_emb = nn.Embedding(119, 64)
        self.orb_node_norms = nn.ModuleList(
            nn.RMSNorm(self.orb_latent_dim) for _ in range(self.num_orb_layers)
        )
        self.orb_edge_norm = nn.RMSNorm(self.orb_latent_dim)
        self.orb_edge_proj = nn.Linear(self.orb_latent_dim, 64, bias=False)

        # Scalar node input: AtomEmb(64) + num_orb_layers*256 + [q, eps, phi_tilde, ||E||, Q/N, (S-1)/N] (6)
        node_in_dim = 64 + self.num_orb_layers * self.orb_latent_dim + 6
        self.node_init_mlp = nn.Sequential(
            nn.Linear(node_in_dim, 2 * self.channels),
            nn.SiLU(),
            nn.Linear(2 * self.channels, 3 * self.channels),  # l=0 (C), E-field scale l=1 (C), E-field^2 scale l=2 (C)
        )

        self.msg_radial = RadialBesselInvR(self.msg_cutoff, num_bessel=16, num_invr=8)
        self.read_radial = RadialBesselInvR(self.readout_cutoff, num_bessel=20, num_invr=10)

        # Message edge cond: radial + AtomEmb_i(64) + AtomEmb_j(64) + e_bb_sym(64) + e_bb_anti(64) + [q_i, q_j, q_i*q_j, phi_i-phi_j, present_bb] (5)
        msg_cond_dim = self.msg_radial.out_dim + 64 * 4 + 5
        self.blocks = nn.ModuleList(
            SO2MessageBlock(self.channels, msg_cond_dim, cutoff=self.msg_cutoff)
            for _ in range(self.num_layers)
        )

        read_cond_dim = self.read_radial.out_dim + 64 * 4 + 5
        self.pair_readout = SO2PairReadout(
            self.channels,
            read_cond_dim,
            hidden=readout_hidden,
            predict_charge_flux=self.use_charge_flux,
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact per-atom centered potential (phi_i - mean_phi) and electric field E_i."""
        n_atoms = positions.shape[0]
        dtype = positions.dtype
        device = positions.device
        phi = torch.zeros(n_atoms, device=device, dtype=dtype)
        efield = torch.zeros((n_atoms, 3), device=device, dtype=dtype)
        if i.numel() == 0:
            return phi, efield

        delta = positions[i] - positions[j]  # (P, 3)
        r = delta.norm(dim=-1).clamp_min(1e-8)
        inv_r = 1.0 / r
        inv_r3 = inv_r * inv_r * inv_r

        qi = charges[i]
        qj = charges[j]
        k = float(constant)

        phi.index_add_(0, i, k * qj * inv_r)
        phi.index_add_(0, j, k * qi * inv_r)

        # Center phi per molecule
        n_sys = len(sizes)
        sys_counts = torch.tensor(sizes, device=device, dtype=dtype).clamp_min(1.0)
        sys_sum = torch.zeros(n_sys, device=device, dtype=dtype).index_add_(0, node_owner, phi)
        phi_centered = phi - (sys_sum / sys_counts)[node_owner]

        # E_i = -d phi_i / d x_i = sum_{j!=i} k q_j (x_i - x_j) / r_ij^3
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
            from hip_orb.cartesian_kernels import unique_index_select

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

    def forward(self, features, *, residual_only: bool = False, as_tensor=False, roll_angle: float | None = None):
        return self._batched_forward(features, residual_only=residual_only, as_tensor=as_tensor, roll_angle=roll_angle)

    def _batched_forward(self, features, *, residual_only: bool = False, as_tensor=False, roll_angle: float | None = None):
        sizes = [int(n) for n in features.sizes.tolist()]
        device = features.positions.device
        dtype = features.positions.dtype
        n_atoms = features.positions.shape[0]

        indices = getattr(features, "packed_layout", None)
        if indices is None or (as_tensor != "pair-blocks" and "dense_sizes" not in indices):
            indices = layout(tuple(sizes), str(device))
        i_all, j_all = indices["i"], indices["j"]  # unordered i < j across batch
        node_owner = indices["node_owner"]

        charges = features.charges.reshape(-1)
        numbers = features.atomic_numbers.long()

        # 1. Exact per-atom electrostatics (centered potential & electric field)
        phi_c, efield = self._compute_electrostatics(
            features.positions, charges, i_all, j_all, sizes, node_owner, features.constant
        )
        # Scale phi and E to O(1) numerical range
        phi_scaled = phi_c * 0.1
        efield_scaled = efield * 0.1
        efield_norm = efield_scaled.norm(dim=-1, keepdim=True)

        # Intensive charge and spin per molecule
        nat_f = torch.tensor(sizes, device=device, dtype=dtype).clamp_min(1.0)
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

        # 2. Initialize SO(3)-equivariant node states H_node: (N, C, 9)
        z_emb = self.atom_emb(numbers)
        orb_layers = features.orb_node_layers  # list of num_orb_layers tensors (N, 256)
        normed_orb = [
            norm(x * self.orb_node_gates[li].to(x.dtype))
            for li, (norm, x) in enumerate(zip(self.orb_node_norms, orb_layers, strict=True))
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
        h0_init, e1_scale, e2_scale = self.node_init_mlp(scalar_in).chunk(3, dim=-1)  # each (N, C)

        # l=1 from E_i: (N, 3) -> (N, 1, 3) * (N, C, 1)
        e_l1 = vector_to_l1(efield_scaled).unsqueeze(1) * e1_scale.unsqueeze(-1)
        # l=2 from E_i (x) E_i traceless (direct 5 components):
        ex_f, ey_f, ez_f = efield_scaled[:, 0], efield_scaled[:, 1], efield_scaled[:, 2]
        s2_c = 0.7071067811865475
        s6_c = 0.4082482904638631
        e_l2_base = torch.stack(
            (
                (-ex_f * ex_f - ey_f * ey_f + 2.0 * ez_f * ez_f) * s6_c,
                (2.0 * ex_f * ez_f) * s2_c,
                (2.0 * ey_f * ez_f) * s2_c,
                (ex_f * ex_f - ey_f * ey_f) * s2_c,
                (2.0 * ex_f * ey_f) * s2_c,
            ),
            dim=-1,
        )
        e_l2 = e_l2_base.unsqueeze(1) * e2_scale.unsqueeze(-1)

        h = torch.cat((h0_init.unsqueeze(-1), e_l1, e_l2), dim=-1)  # (N, C, 9)

        # Map frozen backbone (<6 A) edge features onto unordered pairs (i_all, j_all)
        gated_edges = features.edges * self.orb_edge_gate.to(features.edges.dtype)
        bb_proj = self.orb_edge_proj(self.orb_edge_norm(gated_edges))  # (E_bb, 64)
        total_n = n_atoms
        if features.senders.numel() > 0 and i_all.numel() > 0:
            bb_keys, bb_order = (features.senders.long() * total_n + features.receivers.long()).sort()

            def lookup_bb(a_idx, b_idx):
                q = a_idx.long() * total_n + b_idx.long()
                slot = torch.searchsorted(bb_keys, q).clamp_max(len(bb_keys) - 1)
                found = bb_keys[slot] == q
                padded = torch.cat((bb_proj, bb_proj.new_zeros((1, bb_proj.shape[-1]))), dim=0)
                val = padded[torch.where(found, bb_order[slot], len(bb_proj))]
                return val, found.to(dtype)
        else:
            def lookup_bb(a_idx, b_idx):
                return bb_proj.new_zeros((len(a_idx), 64)), torch.zeros(len(a_idx), device=device, dtype=dtype)

        # 3. Filter pairs within readout_cutoff (12.0 A) and msg_cutoff (7.0 A)
        delta_ij = features.positions[j_all] - features.positions[i_all]  # pointing i -> j!
        dist_ij = delta_ij.norm(dim=-1)
        read_mask = dist_ij < self.readout_cutoff
        read_idx = torch.nonzero(read_mask, as_tuple=False).reshape(-1)

        ir = i_all[read_idx]
        jr = j_all[read_idx]
        dr = dist_ij[read_idx]
        ur = delta_ij[read_idx] / dr.clamp_min(1e-8).unsqueeze(-1)  # unit i -> j

        # Build directed readout pairs: forward (ir -> jr, +ur) and reverse (jr -> ir, -ur)
        n_read_u = ir.numel()
        dir_src = torch.cat((ir, jr), dim=0)
        dir_dst = torch.cat((jr, ir), dim=0)
        dir_r = torch.cat((dr, dr), dim=0)
        dir_u = torch.cat((ur, -ur), dim=0)

        roll_t = (
            torch.full((dir_u.shape[0],), float(roll_angle), device=device, dtype=dtype)
            if roll_angle is not None
            else None
        )
        D1_dir, D2_dir = (
            build_edge_frames_and_wigner(dir_u, self.B_l1, self.B_l2, roll_angle=roll_t)
            if dir_u.shape[0] > 0
            else (
                features.positions.new_zeros((0, 3, 3)),
                features.positions.new_zeros((0, 5, 5)),
            )
        )

        e_fwd, pres_fwd = lookup_bb(dir_src, dir_dst)
        e_rev, pres_rev = lookup_bb(dir_dst, dir_src)
        e_sym = 0.5 * (e_fwd + e_rev)
        e_anti = 0.5 * (e_fwd - e_rev)
        pres = torch.maximum(pres_fwd, pres_rev)

        common_pair_scalars = torch.cat(
            (
                z_emb[dir_src],
                z_emb[dir_dst],
                e_sym,
                e_anti,
                charges[dir_src, None],
                charges[dir_dst, None],
                (charges[dir_src] * charges[dir_dst])[:, None],
                (phi_scaled[dir_src] - phi_scaled[dir_dst])[:, None],
                pres[:, None],
            ),
            dim=-1,
        )

        # Subset of directed edges inside msg_cutoff (7.0 A) for the 3 message-passing blocks!
        msg_sub = torch.nonzero(dir_r < self.msg_cutoff, as_tuple=False).reshape(-1)
        m_src = dir_src[msg_sub]
        m_dst = dir_dst[msg_sub]
        m_r = dir_r[msg_sub]
        m_env = poly_envelope(m_r, self.msg_cutoff)
        m_D1 = D1_dir[msg_sub]
        m_D2 = D2_dir[msg_sub]
        m_cond = torch.cat((self.msg_radial(m_r), common_pair_scalars[msg_sub]), dim=-1)

        use_bf16 = bool(self.use_bf16_gemms and device.type == "cuda" and dtype == torch.float32)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            for block in self.blocks:
                h = block(h, m_src, m_dst, m_cond, m_env, m_D1, m_D2, self.B_l2)

            # 4. Pair-Frame Bilinear Hessian Readout on all directed pairs < readout_cutoff
            if n_read_u > 0:
                if self.training and torch.is_grad_enabled() and n_read_u > 28672:
                    # Bound peak activation memory on ultra-dense packed batches via chunked checkpointing
                    from torch.utils.checkpoint import checkpoint as grad_ckpt

                    c_fwd_parts, c_rev_parts = [], []
                    q_fwd_parts, q_rev_parts = [], []
                    chunk_u = 20480
                    for st in range(0, n_read_u, chunk_u):
                        ed = min(st + chunk_u, n_read_u)
                        sub_idx = torch.cat(
                            (
                                torch.arange(st, ed, device=device),
                                torch.arange(n_read_u + st, n_read_u + ed, device=device),
                            ),
                            dim=0,
                        )

                        def _run_chunk(h_in, s_in, d_in, rc_in, d1_in, d2_in):
                            return self.pair_readout(h_in, s_in, d_in, rc_in, d1_in, d2_in)

                        rc_sub = torch.cat(
                            (self.read_radial(dir_r[sub_idx]), common_pair_scalars[sub_idx]), dim=-1
                        )
                        cg_sub, qf_sub = grad_ckpt(
                            _run_chunk,
                            h,
                            dir_src[sub_idx],
                            dir_dst[sub_idx],
                            rc_sub,
                            D1_dir[sub_idx],
                            D2_dir[sub_idx],
                            use_reentrant=False,
                        )
                        m_sub = ed - st
                        c_fwd_parts.append(cg_sub[:m_sub])
                        c_rev_parts.append(cg_sub[m_sub:])
                        if qf_sub is not None:
                            q_fwd_parts.append(qf_sub[:m_sub])
                            q_rev_parts.append(qf_sub[m_sub:])
                    c_glob_dir = torch.cat((*c_fwd_parts, *c_rev_parts), dim=0)
                    qf_vec_dir = (
                        torch.cat((*q_fwd_parts, *q_rev_parts), dim=0) if q_fwd_parts else None
                    )
                else:
                    r_cond = torch.cat((self.read_radial(dir_r), common_pair_scalars), dim=-1)
                    c_glob_dir, qf_vec_dir = self.pair_readout(
                        h, dir_src, dir_dst, r_cond, D1_dir, D2_dir
                    )
            else:
                c_glob_dir = None
                qf_vec_dir = None

        if n_read_u > 0:
            c_glob_dir = c_glob_dir.to(dtype)
            if qf_vec_dir is not None:
                qf_vec_dir = qf_vec_dir.to(dtype)

            # Smooth physical distance decay: 1 / (1 + (r / r_s)^3) * poly_envelope(r / R_cut)
            w_phys = (1.0 / (1.0 + (dir_r / self.decay_scale).pow(3))) * poly_envelope(
                dir_r, self.readout_cutoff
            )
            c_glob_dir = c_glob_dir * w_phys[:, None]

            blocks_dir = torch.matmul(c_glob_dir, self.B_basis_flat.to(dtype)).reshape(-1, 3, 3)
            b_fwd, b_rev = blocks_dir.split(n_read_u, dim=0)
            # Global symmetry H_ji = H_ij^T while preserving nonsymmetric skew on each 3x3 block!
            active_blocks = 0.5 * (b_fwd + b_rev.transpose(-1, -2))
        else:
            active_blocks = features.positions.new_zeros((0, 3, 3))
            qf_vec_dir = None

        # Symmetric structural ASR on neural residual: H_ii = -sum_{j != i} S_ij (guarantees exact H = H^T)
        row_sum = features.positions.new_zeros((n_atoms, 3, 3))
        if n_read_u > 0:
            row_sum.index_add_(0, ir, active_blocks)
            row_sum.index_add_(0, jr, active_blocks.transpose(-1, -2))
        diagonal = -0.5 * (row_sum + row_sum.transpose(-1, -2))

        blocks = features.positions.new_zeros((i_all.numel(), 3, 3))
        if n_read_u > 0:
            blocks.index_copy_(0, read_idx, active_blocks)

        # 5. Optional Equivariant Charge-Flux Polarization Hessian H_Coul_Jq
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

        # 6. Add Exact Analytical Fixed-Charge Coulomb + Exact Analytical ZBL Repulsion!
        if not residual_only:
            coul_off, coul_diag = fixed_charge_blocks(
                features.positions, charges, i_all, j_all, features.constant, features.sigma
            )
            blocks = blocks + coul_off
            diagonal = diagonal + coul_diag

            if self.use_zbl and features.zbl_module is not None:
                zbl_off, zbl_diag = zbl_pair_blocks(
                    features.positions,
                    numbers,
                    i_all,
                    j_all,
                    features.zbl_module,
                    sizes=features.sizes,
                )
                blocks = blocks + zbl_off
                diagonal = diagonal + zbl_diag

        if as_tensor == "pair-blocks":
            return blocks, diagonal
        return assemble(indices, features.positions, sizes, blocks, diagonal, as_tensor=as_tensor)


class EquivariantHIPOrb(nn.Module):
    """Frozen OrbMol-v2 + Exact SO(3)/SO(2) Equivariant Tensor Head + Exact ZBL & Polarizable Coulomb."""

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
        pure_geometry_only: bool = False,
    ):
        super().__init__()
        self._train_base = False
        self.pure_geometry_only = bool(pure_geometry_only)
        self.base = base.requires_grad_(False).eval()
        self.adapter = adapter
        latent_dim = base.model.gnn_stacks[-1].latent_dim
        self.head = EquivariantHIPHead(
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
        )
        if self.pure_geometry_only:
            self.head.config["pure_geometry_only"] = True
        self.head.to(next(base.parameters()))

    def set_train_base(self, enabled: bool = True):
        """Enable or disable end-to-end gradient flow through the OrbMol-v2 base model."""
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
        from hip_orb.compilation import shape_known_conditioning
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

    def forward(self, graph, *, roll_angle: float | None = None):
        return self.head(self.features(graph), roll_angle=roll_angle)

    @classmethod
    def pretrained(cls, device="cuda", precision="float32-high", weights_path=None, **kwargs):
        from orb_models.forcefield.pretrained import orbmol_v2

        options = {"device": device, "precision": precision, "compile": False}
        if weights_path is not None:
            options["weights_path"] = str(weights_path)
        base, adapter = orbmol_v2(**options)
        base.disable_stress()
        return cls(base, adapter, **kwargs)


@torch.no_grad()
def calibrate_orb_scalar_gates(
    eq_model: EquivariantHIPOrb,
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
