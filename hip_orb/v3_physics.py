"""HIP-Orb V3 Physics Modules:
1. Fast GPU Mass-Weighted Eckart Congruence Projection (teacher target cleaning & analytical baseline cleaning).
2. Structural Born-Huang Torque-Free & Translation-Free Basis (central springs + star-Eckart anisotropic & 3-body angular springs).
3. Strictly Local O(N) Bond Charge-Transfer + Complete 2nd-Order Charge-Curvature (sum_a phi_a nabla^2 q_a).
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from hip_orb.cartesian_kernels import unique_index_select
from hip_orb.equivariant_head import poly_envelope


def _safe_eigh_3x3(sym_mats64: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched 3x3 symmetric eigendecomposition in FP64 with CPU LAPACK fallback."""
    m = 0.5 * (sym_mats64 + sym_mats64.transpose(-1, -2))
    try:
        return torch.linalg.eigh(m)
    except RuntimeError:
        w_cpu, v_cpu = torch.linalg.eigh(m.cpu())
        return w_cpu.to(device=m.device), v_cpu.to(device=m.device)


def _cross_vec_multi(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cross product a x b where a is (E, 3) and b is (E, 3, K) -> (E, 3, K)."""
    ax = a[:, 0:1]
    ay = a[:, 1:2]
    az = a[:, 2:3]
    bx = b[:, 0, :]
    by = b[:, 1, :]
    bz = b[:, 2, :]
    cx = ay * bz - az * by
    cy = az * bx - ax * bz
    cz = ax * by - ay * bx
    return torch.stack((cx, cy, cz), dim=1)


# ---------------------------------------------------------------------------
# 1. Mass-Weighted Eckart Congruence Projector: H_tilde = P_Eck^T H_sym P_Eck
# ---------------------------------------------------------------------------


def build_rigid_eckart_frames(
    positions: torch.Tensor,
    masses: torch.Tensor,
    node_owner: torch.Tensor,
    n_mols: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build dual rigid-body frames (U, V) in (N_total, 3, 6) FP64 such that P_Eck = I - U V^T.

    Properties:
      - P_Eck @ t == 0 for all rigid translations t.
      - P_Eck @ (omega x positions) == 0 for all rigid rotations omega in R^3.
      - U_vib^T M^{-1/2} (P_Eck^T H P_Eck) M^{-1/2} U_vib === U_vib^T M^{-1/2} H M^{-1/2} U_vib
        (preserves 100% of all 3N-6 physical Eckart vibrational frequencies & modes!).
    """
    device = positions.device
    n_atoms = int(positions.shape[0])
    if n_atoms == 0 or n_mols == 0:
        empty = torch.zeros((n_atoms, 3, 6), device=device, dtype=torch.float64)
        return empty, empty

    pos64 = positions.detach().to(torch.float64)
    m64 = masses.detach().to(torch.float64).clamp_min(1e-3)
    sm = m64.sqrt()
    inv_sm = 1.0 / sm

    m_tot = torch.zeros(n_mols, device=device, dtype=torch.float64).index_add_(0, node_owner, m64).clamp_min(1e-12)
    mx = torch.zeros((n_mols, 3), device=device, dtype=torch.float64).index_add_(
        0, node_owner, m64[:, None] * pos64
    )
    com = mx / m_tot[:, None]
    dx = pos64 - com[node_owner]

    # Modes 0..2: mass-orthonormal rigid translations
    eye3 = torch.eye(3, device=device, dtype=torch.float64)
    tr_scale = sm / m_tot[node_owner].sqrt()  # (N,)
    q_tr = tr_scale[:, None, None] * eye3[None, :, :]  # (N, 3, 3)

    # Modes 3..5: mass-orthonormal rigid rotations around COM
    x, y, z = dx[:, 0], dx[:, 1], dx[:, 2]
    zeros = torch.zeros_like(x)
    r0 = torch.stack((zeros, -z, y), dim=-1) * sm[:, None]
    r1 = torch.stack((z, zeros, -x), dim=-1) * sm[:, None]
    r2 = torch.stack((-y, x, zeros), dim=-1) * sm[:, None]
    rot_raw = torch.stack((r0, r1, r2), dim=-1)  # (N, 3, 3)

    rot_gram_atom = torch.bmm(rot_raw.transpose(1, 2), rot_raw)
    rot_gram = torch.zeros((n_mols, 3, 3), device=device, dtype=torch.float64).index_add_(
        0, node_owner, rot_gram_atom
    )
    evals, evecs = _safe_eigh_3x3(rot_gram)
    ev_max = evals[:, -1:].clamp_min(1e-15)
    keep = (evals > 1e-10 * ev_max).to(torch.float64)
    inv_sqrt_ev = keep * evals.clamp_min(1e-15).rsqrt()
    proj_mat = evecs * inv_sqrt_ev[:, None, :]  # (B, 3, 3)
    q_rot = torch.bmm(rot_raw, proj_mat[node_owner])  # (N, 3, 3)

    q_mw = torch.cat((q_tr, q_rot), dim=-1)  # (N, 3, 6)
    u = inv_sm[:, None, None] * q_mw
    v = sm[:, None, None] * q_mw
    return u, v


def project_packed_blocks_eckart(
    pair_blocks: torch.Tensor,
    diag_blocks: torch.Tensor,
    positions: torch.Tensor,
    masses: torch.Tensor,
    i_idx: torch.Tensor,
    j_idx: torch.Tensor,
    node_owner: torch.Tensor,
    n_mols: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute H_tilde = P_Eck^T (0.5*(H + H^T)) P_Eck directly on packed (pair_blocks, diag_blocks) in O(P) time.

    Allocates zero 3N x 3N dense matrices and uses no 3N x 3N SVDs.
    """
    orig_dtype = diag_blocks.dtype
    if diag_blocks.shape[0] == 0:
        return pair_blocks, diag_blocks

    u, v = build_rigid_eckart_frames(positions, masses, node_owner, n_mols)
    h_diag64 = 0.5 * (diag_blocks.to(torch.float64) + diag_blocks.to(torch.float64).transpose(-1, -2))
    h_pair64 = pair_blocks.to(torch.float64)

    # Sparse block-HVP: W = H_sym @ U in (N, 3, 6)
    w = torch.bmm(h_diag64, u)
    if i_idx.numel() > 0:
        w.index_add_(0, i_idx, torch.bmm(h_pair64, u[j_idx]))
        w.index_add_(0, j_idx, torch.bmm(h_pair64.transpose(1, 2), u[i_idx]))

    # Per-molecule 6x6 rigid subspace leak C = U^T @ W
    c_atom = torch.bmm(u.transpose(1, 2), w)  # (N, 6, 6)
    c_mol = torch.zeros((n_mols, 6, 6), device=diag_blocks.device, dtype=torch.float64).index_add_(
        0, node_owner, c_atom
    )
    c_mol = 0.5 * (c_mol + c_mol.transpose(-1, -2))
    z = w - 0.5 * torch.bmm(v, c_mol[node_owner])  # (N, 3, 6)

    # H_tilde_{ab} = H_{ab} - V_a Z_b^T - Z_a V_b^T
    vz_diag = torch.bmm(v, z.transpose(1, 2))
    new_diag = h_diag64 - vz_diag - vz_diag.transpose(1, 2)
    new_diag = 0.5 * (new_diag + new_diag.transpose(1, 2))

    if i_idx.numel() > 0:
        vi = v[i_idx]
        vj = v[j_idx]
        zi = z[i_idx]
        zj = z[j_idx]
        new_pair = h_pair64 - torch.bmm(vi, zj.transpose(1, 2)) - torch.bmm(zi, vj.transpose(1, 2))
    else:
        new_pair = h_pair64

    return new_pair.to(orig_dtype), new_diag.to(orig_dtype)


def eckart_project_hvp(
    hvp_fn,
    v64: torch.Tensor,
    positions: torch.Tensor,
    masses: torch.Tensor,
) -> torch.Tensor:
    """Evaluate (P_Eck^T H P_Eck) @ v64 for a single molecule in O(N) memory & FLOPs."""
    n = int(positions.shape[0])
    device = positions.device
    if n <= 1:
        return torch.zeros((n, 3), device=device, dtype=torch.float64)
    owner = torch.zeros(n, device=device, dtype=torch.long)
    u, v_frame = build_rigid_eckart_frames(positions, masses, owner, 1)  # (N, 3, 6)
    v_in = v64.to(torch.float64).reshape(n, 3)

    # v_proj = (I - U V^T) v_in
    coeff_v = (v_frame * v_in[:, :, None]).sum(dim=(0, 1))  # (6,)
    v_proj = v_in - torch.matmul(u, coeff_v)

    w = hvp_fn(v_proj).to(torch.float64).reshape(n, 3)

    # w_proj = (I - V U^T) w
    coeff_w = (u * w[:, :, None]).sum(dim=(0, 1))  # (6,)
    return w - torch.matmul(v_frame, coeff_w)


# ---------------------------------------------------------------------------
# 2. Structural Born-Huang Torque-Free & Translation-Free Basis
# ---------------------------------------------------------------------------


class StarEckartGeometry:
    """Precomputed O(N) local star inertia pseudoinverses I_a^+ and edge displacements."""

    def __init__(
        self,
        n_atoms: int,
        star_i: torch.Tensor,
        star_j: torch.Tensor,
        star_d_ij: torch.Tensor,
        star_w: torch.Tensor,
        inv_inertia: torch.Tensor,
    ):
        self.n_atoms = int(n_atoms)
        self.star_i = star_i          # (P_star,) long, i < j
        self.star_j = star_j          # (P_star,) long
        self.star_d_ij = star_d_ij    # (P_star, 3) float64, pos[j] - pos[i]
        self.star_w = star_w          # (P_star,) float64, poly_envelope(r_ij, star_cutoff) > 0
        self.inv_inertia = inv_inertia  # (N, 3, 3) float64 symmetric pseudoinverse I_a^+


def build_star_inertia_pinv(
    positions: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    pair_r: torch.Tensor,
    star_cutoff: float,
) -> tuple[StarEckartGeometry, torch.Tensor]:
    """Build StarEckartGeometry over undirected pairs within star_cutoff in O(N) time & memory.

    Returns (star_geom, star_sub_idx) where star_sub_idx indexes into (pair_i, pair_j).
    """
    n_atoms = int(positions.shape[0])
    device = positions.device
    star_sub = torch.nonzero(pair_r < float(star_cutoff), as_tuple=False).reshape(-1)
    if star_sub.numel() == 0:
        z_long = torch.empty(0, device=device, dtype=torch.long)
        return (
            StarEckartGeometry(
                n_atoms,
                z_long,
                z_long,
                torch.empty((0, 3), device=device, dtype=torch.float64),
                torch.empty(0, device=device, dtype=torch.float64),
                torch.zeros((n_atoms, 3, 3), device=device, dtype=torch.float64),
            ),
            star_sub,
        )

    pos64 = positions.detach().to(torch.float64)
    si = pair_i[star_sub].long()
    sj = pair_j[star_sub].long()
    d_ij = pos64[sj] - pos64[si]  # r_{ji} = x_j - x_i (equals -r_{ij})
    r64 = d_ij.norm(dim=-1)
    w64 = poly_envelope(r64, float(star_cutoff))

    # Note: ||d||^2 I - d d^T is even in d, so star contribution is identical for endpoint i and endpoint j!
    r2 = (d_ij * d_ij).sum(dim=-1)
    eye3 = torch.eye(3, device=device, dtype=torch.float64)[None]
    edge_inertia = w64[:, None, None] * (r2[:, None, None] * eye3 - d_ij[:, :, None] * d_ij[:, None, :])

    inertia = torch.zeros((n_atoms, 3, 3), device=device, dtype=torch.float64)
    inertia.index_add_(0, si, edge_inertia)
    inertia.index_add_(0, sj, edge_inertia)

    evals, evecs = _safe_eigh_3x3(inertia)
    ev_max = evals[:, -1:].clamp_min(1e-15)
    keep = (evals > 1e-10 * ev_max).to(torch.float64)
    inv_ev = keep / evals.clamp_min(1e-15)
    inv_inertia = torch.bmm(evecs * inv_ev[:, None, :], evecs.transpose(1, 2))
    inv_inertia = 0.5 * (inv_inertia + inv_inertia.transpose(1, 2))

    return StarEckartGeometry(n_atoms, si, sj, d_ij, w64, inv_inertia), star_sub


def _star_omega_from_disp(geom: StarEckartGeometry, v: torch.Tensor) -> torch.Tensor:
    """Compute local optimal star rotation vectors omega_a(v) in (N, 3, K) from v in (N, 3, K)."""
    n = geom.n_atoms
    k = v.shape[2]
    if geom.star_i.numel() == 0:
        return torch.zeros((n, 3, k), device=v.device, dtype=v.dtype)

    si, sj = geom.star_i, geom.star_j
    d_ij = geom.star_d_ij.to(v.dtype)  # x_j - x_i
    w = geom.star_w.to(v.dtype)
    dv = v[sj] - v[si]  # v_j - v_i, shape (P_star, 3, K)

    # For endpoint i: r_{ji} = +d_ij, v_j - v_i = +dv -> d_ij x dv
    # For endpoint j: r_{ij} = -d_ij, v_i - v_j = -dv -> (-d_ij) x (-dv) = +(d_ij x dv)!
    c_edge = w[:, None, None] * _cross_vec_multi(d_ij, dv)
    l_mom = torch.zeros((n, 3, k), device=v.device, dtype=v.dtype)
    l_mom.index_add_(0, si, c_edge)
    l_mom.index_add_(0, sj, c_edge)
    return torch.bmm(geom.inv_inertia.to(v.dtype), l_mom)


def _star_adjoint_to_disp(
    geom: StarEckartGeometry,
    f_ij: torch.Tensor,
    f_ji: torch.Tensor,
    out_hv: torch.Tensor,
) -> None:
    """Accumulate exact adjoint of dr_tilde_{ij}(v) and dr_tilde_{ji}(v) weighted by (f_ij, f_ji) into out_hv."""
    if geom.star_i.numel() == 0:
        return
    n = geom.n_atoms
    k = out_hv.shape[2]
    si, sj = geom.star_i, geom.star_j
    d_ij = geom.star_d_ij.to(out_hv.dtype)  # x_j - x_i
    w = geom.star_w.to(out_hv.dtype)

    # 1. Direct difference adjoint:
    # f_ij^T (v_j - v_i) + f_ji^T (v_i - v_j) = (f_ij - f_ji)^T (v_j - v_i)
    f_net = f_ij - f_ji
    out_hv.index_add_(0, sj, f_net)
    out_hv.index_add_(0, si, -f_net)

    # 2. Star rotation adjoint:
    # dr_tilde_{ij} = (v_j - v_i) + d_ij x omega_i -> f_ij^T (d_ij x omega_i) = omega_i^T (f_ij x d_ij) = -omega_i^T (d_ij x f_ij)
    # dr_tilde_{ji} = (v_i - v_j) + (-d_ij) x omega_j -> f_ji^T ((-d_ij) x omega_j) = +omega_j^T (d_ij x f_ji)
    tau = torch.zeros((n, 3, k), device=out_hv.device, dtype=out_hv.dtype)
    tau.index_add_(0, si, -_cross_vec_multi(d_ij, f_ij))
    tau.index_add_(0, sj, _cross_vec_multi(d_ij, f_ji))

    mu = torch.bmm(geom.inv_inertia.to(out_hv.dtype), tau)  # (N, 3, K)
    # L_i = sum w (d_ij x (v_j - v_i)) & L_j = sum w (d_ij x (v_j - v_i))!
    # So (mu_i + mu_j)^T (w * (d_ij x (v_j - v_i))) = (v_j - v_i)^T [ -w * (d_ij x (mu_i + mu_j)) ]!
    mu_sum = mu[si] + mu[sj]
    h_rot = -w[:, None, None] * _cross_vec_multi(d_ij, mu_sum)
    out_hv.index_add_(0, sj, h_rot)
    out_hv.index_add_(0, si, -h_rot)


def born_huang_matvec(
    v_multi: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    pair_u: torch.Tensor,
    kappa_central: torch.Tensor,
    star_geom: StarEckartGeometry,
    s_perp_star: torch.Tensor,
    ang_g_ij: torch.Tensor | None = None,
    ang_g_ji: torch.Tensor | None = None,
    ang_lambda: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply Born-Huang Hessian H_BH to K vectors v_multi in (N, 3, K) -> (N, 3, K) in strict O(N * K) time.

    Used identically for:
      - K = 1 in chunked_hvp.py (13,212-atom 5CSC up to 100k+ atoms, zero dense matrices), and
      - K = 3 * n_bucket in batched training (full differentiable block extraction).
    """
    out = torch.zeros_like(v_multi)

    # 1. Central longitudinal pair springs (< readout_cutoff = 12.0 A):
    # Q_central = 0.5 * sum_e kappa_e * (u_e^T (v_j - v_i))^2
    if pair_i.numel() > 0:
        u = pair_u.to(v_multi.dtype)  # (P_read, 3)
        dv_all = v_multi[pair_j] - v_multi[pair_i]  # (P_read, 3, K)
        proj = (u[:, :, None] * dv_all).sum(dim=1)  # (P_read, K)
        f_central = u[:, :, None] * (kappa_central.to(v_multi.dtype)[:, None] * proj)[:, None, :]
        out.index_add_(0, pair_j, f_central)
        out.index_add_(0, pair_i, -f_central)

    # 2. Star-Eckart anisotropic pair springs & 3-body cross-bond angular springs (< star_cutoff = 7.0 A):
    if star_geom.star_i.numel() == 0:
        return out

    si, sj = star_geom.star_i, star_geom.star_j
    d_ij = star_geom.star_d_ij.to(v_multi.dtype)
    omega = _star_omega_from_disp(star_geom, v_multi)  # (N, 3, K)

    dv_s = v_multi[sj] - v_multi[si]
    dr_ij = dv_s + _cross_vec_multi(d_ij, omega[si])      # (P_star, 3, K)
    dr_ji = -dv_s - _cross_vec_multi(d_ij, omega[sj])     # (P_star, 3, K)

    sp = 0.5 * s_perp_star.to(v_multi.dtype)  # 0.5 split across endpoints i and j
    f_ij = torch.bmm(sp, dr_ij)
    f_ji = torch.bmm(sp, dr_ji)

    # Explicit 3-body cross-bond angular springs:
    # 0.5 * sum_a sum_m lambda_{a,m} * (sum_{b in star(a)} g_{ab,m}^T dr_tilde_{ab})^2
    if ang_g_ij is not None and ang_g_ji is not None and ang_lambda is not None:
        # ang_g_ij, ang_g_ji: (P_star, 3, M_ang), ang_lambda: (N, M_ang)
        n_atoms = star_geom.n_atoms
        m_ang = ang_g_ij.shape[2]
        k = v_multi.shape[2]
        g_ij = ang_g_ij.to(v_multi.dtype)
        g_ji = ang_g_ji.to(v_multi.dtype)

        xi = torch.zeros((n_atoms, m_ang, k), device=v_multi.device, dtype=v_multi.dtype)
        # g_ij^T @ dr_ij: (P_star, M_ang, 3) @ (P_star, 3, K) -> (P_star, M_ang, K)
        xi.index_add_(0, si, torch.bmm(g_ij.transpose(1, 2), dr_ij))
        xi.index_add_(0, sj, torch.bmm(g_ji.transpose(1, 2), dr_ji))

        scaled_xi = ang_lambda.to(v_multi.dtype)[:, :, None] * xi  # (N, M_ang, K)
        f_ij = f_ij + torch.bmm(g_ij, scaled_xi[si])
        f_ji = f_ji + torch.bmm(g_ji, scaled_xi[sj])

    _star_adjoint_to_disp(star_geom, f_ij, f_ji, out)
    return out


def decompose_born_huang_springs(
    b_sym_read: torch.Tensor,
    pair_u: torch.Tensor,
    pair_r: torch.Tensor,
    star_sub: torch.Tensor,
    star_cutoff: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose symmetric readout blocks B_sym = -S_e into central kappa_e (< 12 A) and transverse S_perp (< 7 A).

    Convention: standard off-diagonal block is H_{ij} = B_sym, corresponding to spring matrix S_e = -B_sym
    in 0.5 * (dx_j - dx_i)^T S_e (dx_j - dx_i).
    """
    s_mat = -0.5 * (b_sym_read + b_sym_read.transpose(-1, -2))  # (P_read, 3, 3)
    u = pair_u.to(s_mat.dtype)
    su = torch.bmm(s_mat, u.unsqueeze(-1)).squeeze(-1)  # (P_read, 3)
    kappa = (u * su).sum(dim=-1)  # (P_read,)

    if star_sub.numel() == 0:
        return kappa, s_mat.new_zeros((0, 3, 3))

    s_star = s_mat[star_sub]
    u_star = u[star_sub]
    k_star = kappa[star_sub]
    s_par = k_star[:, None, None] * (u_star[:, :, None] * u_star[:, None, :])
    w_star = poly_envelope(pair_r[star_sub].to(s_mat.dtype), float(star_cutoff))[:, None, None]
    s_perp = w_star * (s_star - s_par)
    return kappa, s_perp


def born_huang_assemble_blocks(
    positions: torch.Tensor,
    sizes: list[int],
    node_owner: torch.Tensor,
    i_all: torch.Tensor,
    j_all: torch.Tensor,
    read_ir: torch.Tensor,
    read_jr: torch.Tensor,
    read_dr: torch.Tensor,
    read_ur: torch.Tensor,
    b_sym_read: torch.Tensor,
    star_cutoff: float,
    *,
    ang_g_ij: torch.Tensor | None = None,
    ang_g_ji: torch.Tensor | None = None,
    ang_lambda: torch.Tensor | None = None,
    sizes_gpu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, StarEckartGeometry, torch.Tensor]:
    """Assemble exact (blocks, diagonal) for packed molecules using vectorized two-bucket born_huang_matvec."""
    n_total = int(positions.shape[0])
    device = positions.device
    orig_dtype = b_sym_read.dtype
    work_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype

    star_geom, star_sub = build_star_inertia_pinv(positions, read_ir, read_jr, read_dr, star_cutoff)
    if n_total == 0 or read_ir.numel() == 0:
        return (
            positions.new_zeros((i_all.numel(), 3, 3), dtype=orig_dtype),
            positions.new_zeros((n_total, 3, 3), dtype=orig_dtype),
            star_geom,
            star_sub,
        )

    b_work = b_sym_read.to(work_dtype)
    kappa, s_perp = decompose_born_huang_springs(b_work, read_ur, read_dr, star_sub, star_cutoff)

    sizes_t = sizes_gpu if sizes_gpu is not None else torch.tensor(sizes, device=device, dtype=torch.long)
    offsets = F.pad(sizes_t.cumsum(0), (1, 0))[:-1]
    local_atom = torch.arange(n_total, device=device, dtype=torch.long) - offsets[node_owner]
    n_max = max(sizes) if sizes else 0

    off_out = positions.new_zeros((i_all.numel(), 3, 3), dtype=work_dtype)
    diag_out = positions.new_zeros((n_total, 3, 3), dtype=work_dtype)
    xyz = torch.arange(3, device=device, dtype=torch.long)

    def _run_molecule_subset(mol_mask_atom: torch.Tensor | None, k_cols: int, local_idx: torch.Tensor) -> torch.Tensor:
        if mol_mask_atom is None:
            v_basis = torch.zeros((n_total, 3, k_cols), device=device, dtype=work_dtype)
            if n_total == 0:
                return v_basis
            all_atoms = torch.arange(n_total, device=device, dtype=torch.long)
            la = local_idx
            for alpha in range(3):
                v_basis[all_atoms, alpha, 3 * la + alpha] = 1.0
            return born_huang_matvec(
                v_basis,
                read_ir,
                read_jr,
                read_ur,
                kappa,
                star_geom,
                s_perp,
                ang_g_ij=ang_g_ij,
                ang_g_ji=ang_g_ji,
                ang_lambda=ang_lambda,
            )

        active_atoms = torch.nonzero(mol_mask_atom, as_tuple=False).reshape(-1)
        n_sub = int(active_atoms.numel())
        if n_sub == 0:
            return torch.zeros((0, 3, k_cols), device=device, dtype=work_dtype)

        # Induced subgraph compaction: evaluate ONLY on the active subset's atoms and edges
        # instead of allocating (n_total, 3, k_cols) and running over all P_read / P_star edges.
        atom_remap = torch.full((n_total,), -1, device=device, dtype=torch.long)
        atom_remap[active_atoms] = torch.arange(n_sub, device=device, dtype=torch.long)

        v_sub = torch.zeros((n_sub, 3, k_cols), device=device, dtype=work_dtype)
        sub_arange = torch.arange(n_sub, device=device, dtype=torch.long)
        la = local_idx.index_select(0, active_atoms)
        for alpha in range(3):
            v_sub[sub_arange, alpha, 3 * la + alpha] = 1.0

        read_sub = torch.nonzero(mol_mask_atom.index_select(0, read_ir), as_tuple=False).reshape(-1)
        sub_ir = atom_remap.index_select(0, read_ir.index_select(0, read_sub))
        sub_jr = atom_remap.index_select(0, read_jr.index_select(0, read_sub))
        sub_ur = read_ur.index_select(0, read_sub)
        sub_kappa = unique_index_select(kappa, read_sub)

        if star_geom.star_i.numel() > 0:
            star_keep = torch.nonzero(
                mol_mask_atom.index_select(0, star_geom.star_i), as_tuple=False
            ).reshape(-1)
        else:
            star_keep = read_sub.new_empty((0,))

        if star_keep.numel() > 0:
            sub_star_geom = StarEckartGeometry(
                n_sub,
                atom_remap.index_select(0, star_geom.star_i.index_select(0, star_keep)),
                atom_remap.index_select(0, star_geom.star_j.index_select(0, star_keep)),
                star_geom.star_d_ij.index_select(0, star_keep),
                star_geom.star_w.index_select(0, star_keep),
                star_geom.inv_inertia.index_select(0, active_atoms),
            )
            sub_s_perp = unique_index_select(s_perp, star_keep)
            sub_ang_g_ij = unique_index_select(ang_g_ij, star_keep) if ang_g_ij is not None else None
            sub_ang_g_ji = unique_index_select(ang_g_ji, star_keep) if ang_g_ji is not None else None
            sub_ang_lam = unique_index_select(ang_lambda, active_atoms) if ang_lambda is not None else None
        else:
            z_l = read_sub.new_empty((0,))
            sub_star_geom = StarEckartGeometry(
                n_sub,
                z_l,
                z_l,
                torch.empty((0, 3), device=device, dtype=torch.float64),
                torch.empty(0, device=device, dtype=torch.float64),
                star_geom.inv_inertia.index_select(0, active_atoms),
            )
            sub_s_perp = s_perp.new_empty((0, 3, 3))
            sub_ang_g_ij = None
            sub_ang_g_ji = None
            sub_ang_lam = None

        return born_huang_matvec(
            v_sub,
            sub_ir,
            sub_jr,
            sub_ur,
            sub_kappa,
            sub_star_geom,
            sub_s_perp,
            ang_g_ij=sub_ang_g_ij,
            ang_g_ji=sub_ang_g_ji,
            ang_lambda=sub_ang_lam,
        ), active_atoms, atom_remap

    # Single vectorized pass unless an outlier macromolecule (n_max > 180) shares a large batch
    # (n_total * n_max > 220,000), where a 2-bucket split avoids padding small molecules to 3 * n_max.
    if n_max <= 180 or len(sizes) <= 2 or (n_total * n_max <= 220_000):
        hv_all = _run_molecule_subset(None, 3 * n_max, local_atom)
        # Diagonal block H_{aa}[row, col] = (H e_{a, col})[a, row]
        col_diag = 3 * local_atom[:, None] + xyz[None, :]  # (N, 3)
        diag_raw = torch.gather(hv_all, 2, col_diag[:, None, :].expand(n_total, 3, 3))
        diag_out = 0.5 * (diag_raw + diag_raw.transpose(-1, -2))
        if i_all.numel() > 0:
            # For pair (i < j), H_{ij}[row_i, col_j] = (H e_{j, col_j})[i, row_i]
            col_j = 3 * local_atom[j_all][:, None] + xyz[None, :]  # (P_all, 3)
            off_out = torch.gather(hv_all[i_all], 2, col_j[:, None, :].expand(i_all.numel(), 3, 3))
        return off_out.to(orig_dtype), diag_out.to(orig_dtype), star_geom, star_sub

    mol_sizes_per_atom = sizes_t[node_owner]
    small_atom_mask = mol_sizes_per_atom <= 128
    if bool(small_atom_mask.any()):
        n_small_max = max(n for n in sizes if n <= 128)
        hv_s, s_atoms, s_remap = _run_molecule_subset(small_atom_mask, 3 * n_small_max, local_atom)
        col_d_s = 3 * local_atom.index_select(0, s_atoms)[:, None] + xyz[None, :]
        d_s = torch.gather(hv_s, 2, col_d_s[:, None, :].expand(s_atoms.numel(), 3, 3))
        diag_out.index_copy_(0, s_atoms, 0.5 * (d_s + d_s.transpose(-1, -2)))
        if i_all.numel() > 0:
            s_pairs = torch.nonzero(small_atom_mask.index_select(0, i_all), as_tuple=False).reshape(-1)
            if s_pairs.numel() > 0:
                ip_loc = s_remap.index_select(0, i_all.index_select(0, s_pairs))
                jp = j_all.index_select(0, s_pairs)
                col_jp = 3 * local_atom.index_select(0, jp)[:, None] + xyz[None, :]
                off_s = torch.gather(
                    hv_s.index_select(0, ip_loc), 2, col_jp[:, None, :].expand(s_pairs.numel(), 3, 3)
                )
                off_out.index_copy_(0, s_pairs, off_s)

    large_atom_mask = ~small_atom_mask
    if bool(large_atom_mask.any()):
        hv_l, l_atoms, l_remap = _run_molecule_subset(large_atom_mask, 3 * n_max, local_atom)
        col_d_l = 3 * local_atom.index_select(0, l_atoms)[:, None] + xyz[None, :]
        d_l = torch.gather(hv_l, 2, col_d_l[:, None, :].expand(l_atoms.numel(), 3, 3))
        diag_out.index_copy_(0, l_atoms, 0.5 * (d_l + d_l.transpose(-1, -2)))
        if i_all.numel() > 0:
            l_pairs = torch.nonzero(large_atom_mask.index_select(0, i_all), as_tuple=False).reshape(-1)
            if l_pairs.numel() > 0:
                ip_loc = l_remap.index_select(0, i_all.index_select(0, l_pairs))
                jp = j_all.index_select(0, l_pairs)
                col_jp = 3 * local_atom.index_select(0, jp)[:, None] + xyz[None, :]
                off_l = torch.gather(
                    hv_l.index_select(0, ip_loc), 2, col_jp[:, None, :].expand(l_pairs.numel(), 3, 3)
                )
                off_out.index_copy_(0, l_pairs, off_l)

    return off_out.to(orig_dtype), diag_out.to(orig_dtype), star_geom, star_sub


# ---------------------------------------------------------------------------
# 3. Strictly O(N) Local Bond Charge-Transfer + Complete 2nd-Order sum_i phi_i nabla^2 q_i
# ---------------------------------------------------------------------------


def contract_q2_symmetric_blocks(
    hp: torch.Tensor,
    cf_i: torch.Tensor,
    cf_j: torch.Tensor,
    cf_u: torch.Tensor,
    raw_q2_odd: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Build swap-odd O(3)-equivariant symmetric 3x3 charge-curvature blocks Theta_{ij} = nabla^2 tau_{ij}.

    Args:
        hp: (N, 12, C) projected pure-Cartesian node tensor states.
        cf_i, cf_j: (P_cf,) undirected short-range pairs (i < j, r < cf_cutoff).
        cf_u: (P_cf, 3) unit vector (x_j - x_i) / r.
        raw_q2_odd: (P_cf, 2 + 5*C) strictly swap-odd weights from bias-free Linear(z_ij - z_ji).
        scale: 1 / sqrt(5 * C) normalization constant.

    Returns:
        theta_ij: (P_cf, 3, 3) symmetric swap-odd matrix (flips sign under (i, j, u) -> (j, i, -u)).
    """
    p_cf = int(cf_i.numel())
    c = int(hp.shape[2])
    if p_cf == 0:
        return hp.new_zeros((0, 3, 3), dtype=torch.float32)

    hi = hp.index_select(0, cf_i).float()  # (P, 12, C)
    hj = hp.index_select(0, cf_j).float()
    xi = hi[:, :9, :].permute(0, 2, 1).reshape(p_cf, c, 3, 3)
    xj = hj[:, :9, :].permute(0, 2, 1).reshape(p_cf, c, 3, 3)
    pi = hi[:, 9:12, :].permute(0, 2, 1)  # (P, C, 3)
    pj = hj[:, 9:12, :].permute(0, 2, 1)
    u = cf_u.float()[:, None, :]  # (P, 1, 3)

    # 5 swap-even symmetric O(3)-equivariant 3x3 tensor families per channel:
    # 1. sym(X_i + X_j)
    s1 = 0.5 * ((xi + xj) + (xi + xj).transpose(-1, -2))
    # 2. sym(X_i X_j + X_j X_i)
    xixj = torch.matmul(xi, xj) + torch.matmul(xj, xi)
    s2 = 0.5 * (xixj + xixj.transpose(-1, -2))
    # 3. sym((X_i u) u^T + (X_j u) u^T)
    xiu = torch.matmul(xi, u.unsqueeze(-1)).squeeze(-1)  # (P, C, 3)
    xju = torch.matmul(xj, u.unsqueeze(-1)).squeeze(-1)
    b3 = (xiu + xju)[:, :, :, None] * u[:, :, None, :]
    s3 = 0.5 * (b3 + b3.transpose(-1, -2))
    # 4. sym((p_i - p_j) u^T) — note (p_i - p_j) flips sign AND u flips sign -> swap-EVEN!
    dp = pi - pj
    b4 = dp[:, :, :, None] * u[:, :, None, :]
    s4 = 0.5 * (b4 + b4.transpose(-1, -2))
    # 5. sym((X_i u)(X_j u)^T + p_i p_j^T) — swap-EVEN!
    b5 = xiu[:, :, :, None] * xju[:, :, None, :] + pi[:, :, :, None] * pj[:, :, None, :]
    s5 = 0.5 * (b5 + b5.transpose(-1, -2))

    raw = raw_q2_odd.float()
    d_iso = raw[:, 0]
    d_long = raw[:, 1]
    w1, w2, w3, w4, w5 = raw[:, 2:].split(c, dim=-1)

    contracted = (
        (w1[:, :, None, None] * s1).sum(dim=1)
        + (w2[:, :, None, None] * s2).sum(dim=1)
        + (w3[:, :, None, None] * s3).sum(dim=1)
        + (w4[:, :, None, None] * s4).sum(dim=1)
        + (w5[:, :, None, None] * s5).sum(dim=1)
    ) * float(scale)

    u0 = cf_u.float()
    eye3 = torch.eye(3, device=hp.device, dtype=torch.float32)[None]
    e2 = u0[:, :, None] * u0[:, None, :] - (1.0 / 3.0) * eye3
    theta = contracted + d_iso[:, None, None] * eye3 + d_long[:, None, None] * e2
    return 0.5 * (theta + theta.transpose(-1, -2))


def local_charge_flux_dq(
    v_multi: torch.Tensor,
    cf_i: torch.Tensor,
    cf_j: torch.Tensor,
    q_ij: torch.Tensor,
    q_ji: torch.Tensor,
    star_geom: StarEckartGeometry | None = None,
    cf_in_star_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute strictly local charge-conserving dq = J_q @ v_multi in (N, K) from v_multi in (N, 3, K).

    Each short-range edge (i < j, r < cf_cutoff) transfers d_tau_{ij} to atom i and -d_tau_{ij} to atom j,
    so sum_a dq_a === 0 identically with ZERO 1/N global mean subtraction!
    When star_geom is provided, uses rotation-free dr_tilde_{ij}, dr_tilde_{ji} so J_q @ (omega x pos) === 0!
    """
    n_atoms = int(v_multi.shape[0])
    k = int(v_multi.shape[2])
    dq = torch.zeros((n_atoms, k), device=v_multi.device, dtype=v_multi.dtype)
    if cf_i.numel() == 0:
        return dq

    q_a = q_ij.to(v_multi.dtype)  # (P_cf, 3)
    q_b = q_ji.to(v_multi.dtype)

    if star_geom is not None and cf_in_star_idx is not None:
        omega = _star_omega_from_disp(star_geom, v_multi)
        d_cf = star_geom.star_d_ij[cf_in_star_idx].to(v_multi.dtype)
        dv = v_multi[cf_j] - v_multi[cf_i]
        dr_ij = dv + _cross_vec_multi(d_cf, omega[cf_i])
        dr_ji = -dv - _cross_vec_multi(d_cf, omega[cf_j])
    else:
        dv = v_multi[cf_j] - v_multi[cf_i]
        dr_ij = dv
        dr_ji = -dv

    # Swap-antisymmetric local transfer: d_tau_{ij} = 0.5 * (q_ij . dr_ij - q_ji . dr_ji)
    dtau = 0.5 * (
        (q_a[:, :, None] * dr_ij).sum(dim=1) - (q_b[:, :, None] * dr_ji).sum(dim=1)
    )  # (P_cf, K)
    dq.index_add_(0, cf_i, dtau)
    dq.index_add_(0, cf_j, -dtau)
    return dq


def local_charge_flux_adj(
    psi_multi: torch.Tensor,
    cf_i: torch.Tensor,
    cf_j: torch.Tensor,
    q_ij: torch.Tensor,
    q_ji: torch.Tensor,
    star_geom: StarEckartGeometry | None = None,
    cf_in_star_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact transpose J_q^T @ psi_multi in (N, 3, K) for psi_multi in (N, K)."""
    n_atoms = int(psi_multi.shape[0])
    k = int(psi_multi.shape[1])
    out = torch.zeros((n_atoms, 3, k), device=psi_multi.device, dtype=psi_multi.dtype)
    if cf_i.numel() == 0:
        return out

    dpsi = 0.5 * (psi_multi[cf_i] - psi_multi[cf_j])  # (P_cf, K)
    f_cf_ij = q_ij.to(psi_multi.dtype)[:, :, None] * dpsi[:, None, :]   # (P_cf, 3, K)
    f_cf_ji = -q_ji.to(psi_multi.dtype)[:, :, None] * dpsi[:, None, :]  # (P_cf, 3, K)

    if star_geom is not None and cf_in_star_idx is not None:
        p_star = int(star_geom.star_i.numel())
        f_star_ij = torch.zeros((p_star, 3, k), device=psi_multi.device, dtype=psi_multi.dtype)
        f_star_ji = torch.zeros((p_star, 3, k), device=psi_multi.device, dtype=psi_multi.dtype)
        f_star_ij.index_add_(0, cf_in_star_idx, f_cf_ij)
        f_star_ji.index_add_(0, cf_in_star_idx, f_cf_ji)
        _star_adjoint_to_disp(star_geom, f_star_ij, f_star_ji, out)
    else:
        f_net = f_cf_ij - f_cf_ji
        out.index_add_(0, cf_j, f_net)
        out.index_add_(0, cf_i, -f_net)
    return out


def sparse_local_charge_flux_hessian_blocks(
    positions: torch.Tensor,
    charges: torch.Tensor,
    sizes: list[int],
    node_owner: torch.Tensor,
    i_all: torch.Tensor,
    j_all: torch.Tensor,
    cf_i: torch.Tensor,
    cf_j: torch.Tensor,
    q_ij: torch.Tensor,
    q_ji: torch.Tensor,
    constant: float,
    *,
    star_geom: StarEckartGeometry | None = None,
    cf_in_star_idx: torch.Tensor | None = None,
    sizes_gpu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble (J_q^T K_Coul J_q + J_q^T G_phi + G_phi^T J_q) blocks using strictly local J_q (no 1/N dense mean)."""
    n_total = int(positions.shape[0])
    orig_dtype = positions.dtype
    device = positions.device
    if cf_i.numel() == 0 or n_total <= 1:
        return positions.new_zeros((i_all.numel(), 3, 3)), positions.new_zeros((n_total, 3, 3))

    with torch.amp.autocast(device_type=device.type, enabled=False):
        pos = positions.float() if orig_dtype in (torch.float16, torch.bfloat16) else positions
        q_all = charges.to(pos.dtype)
        k_const = float(constant)
        sizes_t = sizes_gpu if sizes_gpu is not None else torch.tensor(sizes, device=device, dtype=torch.long)
        offsets = F.pad(sizes_t.cumsum(0), (1, 0))[:-1]
        local_atom = torch.arange(n_total, device=device, dtype=torch.long) - offsets[node_owner]
        n_max = max(sizes) if sizes else 0
        xyz = torch.arange(3, device=device, dtype=torch.long)

        off_out = pos.new_zeros((i_all.numel(), 3, 3))
        diag_out = pos.new_zeros((n_total, 3, 3))

        # Precompute intra-molecule Coulomb potential & G_phi pairs over (i_all, j_all) in O(P_all)!
        if i_all.numel() > 0:
            dvec_all = pos[i_all] - pos[j_all]  # x_i - x_j
            r_all = dvec_all.norm(dim=-1).clamp_min(1e-8)
            inv_r_all = 1.0 / r_all
            k_pair = k_const * inv_r_all  # (P_all,)
            u_pair = (k_const * inv_r_all * inv_r_all * inv_r_all)[:, None] * dvec_all  # k * (x_i - x_j) / r^3

        def _eval_subset(atom_mask: torch.Tensor | None, k_cols: int):
            if atom_mask is None:
                v_basis = pos.new_zeros((n_total, 3, k_cols))
                act = torch.arange(n_total, device=device, dtype=torch.long)
                for alpha in range(3):
                    v_basis[act, alpha, 3 * local_atom + alpha] = 1.0
                dq = local_charge_flux_dq(
                    v_basis, cf_i, cf_j, q_ij, q_ji, star_geom=star_geom, cf_in_star_idx=cf_in_star_idx
                )
                psi = pos.new_zeros((n_total, k_cols))
                hv = pos.new_zeros((n_total, 3, k_cols))
                if i_all.numel() > 0:
                    dqi = dq.index_select(0, i_all)
                    dqj = dq.index_select(0, j_all)
                    qi = q_all.index_select(0, i_all)
                    qj = q_all.index_select(0, j_all)
                    psi.index_add_(0, i_all, k_pair[:, None] * dqj)
                    psi.index_add_(0, j_all, k_pair[:, None] * dqi)

                    dv_b = v_basis.index_select(0, j_all) - v_basis.index_select(0, i_all)
                    dv_dot = (u_pair[:, :, None] * dv_b).sum(dim=1)
                    psi.index_add_(0, i_all, qj[:, None] * dv_dot)
                    psi.index_add_(0, j_all, qi[:, None] * dv_dot)

                    w_p = (dqi * qj[:, None] + dqj * qi[:, None])[:, None, :] * u_pair[:, :, None]
                    hv.index_add_(0, j_all, w_p)
                    hv.index_add_(0, i_all, -w_p)
                hv = hv + local_charge_flux_adj(
                    psi, cf_i, cf_j, q_ij, q_ji, star_geom=star_geom, cf_in_star_idx=cf_in_star_idx
                )
                return hv

            act = torch.nonzero(atom_mask, as_tuple=False).reshape(-1)
            n_sub = int(act.numel())
            if n_sub == 0:
                return pos.new_zeros((0, 3, k_cols)), act, act
            remap = torch.full((n_total,), -1, device=device, dtype=torch.long)
            remap[act] = torch.arange(n_sub, device=device, dtype=torch.long)

            v_sub = pos.new_zeros((n_sub, 3, k_cols))
            sub_ar = torch.arange(n_sub, device=device, dtype=torch.long)
            la = local_atom.index_select(0, act)
            for alpha in range(3):
                v_sub[sub_ar, alpha, 3 * la + alpha] = 1.0

            cf_keep = torch.nonzero(atom_mask.index_select(0, cf_i), as_tuple=False).reshape(-1)
            sub_cf_i = remap.index_select(0, cf_i.index_select(0, cf_keep))
            sub_cf_j = remap.index_select(0, cf_j.index_select(0, cf_keep))
            sub_q_ij = unique_index_select(q_ij, cf_keep)
            sub_q_ji = unique_index_select(q_ji, cf_keep)

            sub_star_geom = None
            sub_cf_in_star = None
            if star_geom is not None and cf_in_star_idx is not None:
                if star_geom.star_i.numel() > 0:
                    st_keep = torch.nonzero(
                        atom_mask.index_select(0, star_geom.star_i), as_tuple=False
                    ).reshape(-1)
                else:
                    st_keep = cf_keep.new_empty((0,))
                if st_keep.numel() > 0:
                    st_remap = torch.full(
                        (int(star_geom.star_i.numel()),), -1, device=device, dtype=torch.long
                    )
                    st_remap[st_keep] = torch.arange(st_keep.numel(), device=device, dtype=torch.long)
                    sub_star_geom = StarEckartGeometry(
                        n_sub,
                        remap.index_select(0, star_geom.star_i.index_select(0, st_keep)),
                        remap.index_select(0, star_geom.star_j.index_select(0, st_keep)),
                        star_geom.star_d_ij.index_select(0, st_keep),
                        star_geom.star_w.index_select(0, st_keep),
                        star_geom.inv_inertia.index_select(0, act),
                    )
                    sub_cf_in_star = st_remap.index_select(0, cf_in_star_idx.index_select(0, cf_keep))

            dq = local_charge_flux_dq(
                v_sub,
                sub_cf_i,
                sub_cf_j,
                sub_q_ij,
                sub_q_ji,
                star_geom=sub_star_geom,
                cf_in_star_idx=sub_cf_in_star,
            )

            psi = pos.new_zeros((n_sub, k_cols))
            hv = pos.new_zeros((n_sub, 3, k_cols))
            if i_all.numel() > 0:
                p_idx = torch.nonzero(atom_mask.index_select(0, i_all), as_tuple=False).reshape(-1)
                if p_idx.numel() > 0:
                    ii_g = i_all.index_select(0, p_idx)
                    jj_g = j_all.index_select(0, p_idx)
                    ii = remap.index_select(0, ii_g)
                    jj = remap.index_select(0, jj_g)
                    kp = unique_index_select(k_pair, p_idx)
                    up = unique_index_select(u_pair, p_idx)
                    dqi = dq.index_select(0, ii)
                    dqj = dq.index_select(0, jj)
                    qi = q_all.index_select(0, ii_g)
                    qj = q_all.index_select(0, jj_g)
                    psi.index_add_(0, ii, kp[:, None] * dqj)
                    psi.index_add_(0, jj, kp[:, None] * dqi)

                    dv_b = v_sub.index_select(0, jj) - v_sub.index_select(0, ii)
                    dv_dot = (up[:, :, None] * dv_b).sum(dim=1)
                    psi.index_add_(0, ii, qj[:, None] * dv_dot)
                    psi.index_add_(0, jj, qi[:, None] * dv_dot)

                    w_p = (dqi * qj[:, None] + dqj * qi[:, None])[:, None, :] * up[:, :, None]
                    hv.index_add_(0, jj, w_p)
                    hv.index_add_(0, ii, -w_p)

            hv = hv + local_charge_flux_adj(
                psi,
                sub_cf_i,
                sub_cf_j,
                sub_q_ij,
                sub_q_ji,
                star_geom=sub_star_geom,
                cf_in_star_idx=sub_cf_in_star,
            )
            return hv, act, remap

        if n_max <= 180 or len(sizes) <= 2 or (n_total * n_max <= 220_000):
            hv_all = _eval_subset(None, 3 * n_max)
            col_d = 3 * local_atom[:, None] + xyz[None, :]
            d_raw = torch.gather(hv_all, 2, col_d[:, None, :].expand(n_total, 3, 3))
            diag_out = 0.5 * (d_raw + d_raw.transpose(-1, -2))
            if i_all.numel() > 0:
                col_j = 3 * local_atom[j_all][:, None] + xyz[None, :]
                off_out = torch.gather(hv_all[i_all], 2, col_j[:, None, :].expand(i_all.numel(), 3, 3))
            return off_out.to(orig_dtype), diag_out.to(orig_dtype)

        mol_sz_atom = sizes_t[node_owner]
        sm_mask = mol_sz_atom <= 128
        if bool(sm_mask.any()):
            n_sm_max = max(n for n in sizes if n <= 128)
            hv_s, sa, s_remap = _eval_subset(sm_mask, 3 * n_sm_max)
            col_ds = 3 * local_atom.index_select(0, sa)[:, None] + xyz[None, :]
            ds = torch.gather(hv_s, 2, col_ds[:, None, :].expand(sa.numel(), 3, 3))
            diag_out.index_copy_(0, sa, 0.5 * (ds + ds.transpose(-1, -2)))
            if i_all.numel() > 0:
                sp = torch.nonzero(sm_mask.index_select(0, i_all), as_tuple=False).reshape(-1)
                if sp.numel() > 0:
                    ip_loc = s_remap.index_select(0, i_all.index_select(0, sp))
                    jp = j_all.index_select(0, sp)
                    col_jp = 3 * local_atom.index_select(0, jp)[:, None] + xyz[None, :]
                    off_s = torch.gather(
                        hv_s.index_select(0, ip_loc), 2, col_jp[:, None, :].expand(sp.numel(), 3, 3)
                    )
                    off_out.index_copy_(0, sp, off_s)

        lg_mask = ~sm_mask
        if bool(lg_mask.any()):
            hv_l, la_idx, l_remap = _eval_subset(lg_mask, 3 * n_max)
            col_dl = 3 * local_atom.index_select(0, la_idx)[:, None] + xyz[None, :]
            dl = torch.gather(hv_l, 2, col_dl[:, None, :].expand(la_idx.numel(), 3, 3))
            diag_out.index_copy_(0, la_idx, 0.5 * (dl + dl.transpose(-1, -2)))
            if i_all.numel() > 0:
                lp = torch.nonzero(lg_mask.index_select(0, i_all), as_tuple=False).reshape(-1)
                if lp.numel() > 0:
                    ip_loc = l_remap.index_select(0, i_all.index_select(0, lp))
                    jp = j_all.index_select(0, lp)
                    col_jp = 3 * local_atom.index_select(0, jp)[:, None] + xyz[None, :]
                    off_l = torch.gather(
                        hv_l.index_select(0, ip_loc), 2, col_jp[:, None, :].expand(lp.numel(), 3, 3)
                    )
                    off_out.index_copy_(0, lp, off_l)

        return off_out.to(orig_dtype), diag_out.to(orig_dtype)
