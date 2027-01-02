"""Mass-weighted Eckart congruence projection on packed Hessian blocks and HVPs."""

from __future__ import annotations

import torch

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

