"""Exact analytical Hessian of OrbMol-v2's ZBLBasis short-range pair repulsion."""

from __future__ import annotations

import torch


def zbl_pair_blocks(
    positions: torch.Tensor,
    atomic_numbers: torch.Tensor,
    i: torch.Tensor,
    j: torch.Tensor,
    zbl_module,
    sizes: torch.Tensor | None = None,
    node_owner: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return off-diagonal (i, j) blocks and diagonal (N, 3, 3) blocks of ZBLBasis.

    Matches ``orb_models.forcefield.models.pair_repulsion.ZBLBasis`` verbatim,
    including its ``Z_u = argmax(one_hot) + 1`` indexing convention and polynomial
    cutoff envelope. Computed in FP64 internally for numerical stability at short
    distances, then cast back to ``positions.dtype``.
    """
    orig_dtype = positions.dtype
    device = positions.device
    n_atoms = positions.shape[0]
    if i.numel() == 0:
        return (
            positions.new_zeros((0, 3, 3)),
            positions.new_zeros((n_atoms, 3, 3)),
        )

    cache = getattr(zbl_module, "_hip_zbl_cache", None)
    if cache is None or cache[0] != device:
        a_pref = float(zbl_module.a_prefactor.item())
        a_exp = float(zbl_module.a_exp.item())
        p_val = float(int(zbl_module.p.item()))
        cov_radii = zbl_module.covalent_radii.detach().to(device=device, dtype=torch.float64)
        c_vec = zbl_module.c.detach().to(device=device, dtype=torch.float64).reshape(-1, 1)
        d_vec = zbl_module.d.detach().to(device=device, dtype=torch.float64).reshape(-1, 1)
        eye64 = torch.eye(3, device=device, dtype=torch.float64)
        cache = (device, a_pref, a_exp, p_val, cov_radii, c_vec, d_vec, eye64)
        zbl_module._hip_zbl_cache = cache
    _, a_pref, a_exp, p_val, cov_radii, c_vec, d_vec, eye = cache

    pos64 = positions.double()
    delta = pos64[i] - pos64[j]  # (P, 3)
    r = torch.linalg.norm(delta, dim=-1)  # (P,)

    # Match ZBLBasis: one_hot = one_hot(atomic_numbers, 118); Z_u = argmax(one_hot) + 1
    z_idx = atomic_numbers.long() + 1
    z_u = z_idx[i]
    z_v = z_idx[j]

    r_max = cov_radii[z_u] + cov_radii[z_v]  # (P,)

    active = (r > 0.0) & (r < r_max)
    off_blocks = torch.zeros((i.numel(), 3, 3), device=device, dtype=torch.float64)
    diag_blocks = torch.zeros((n_atoms, 3, 3), device=device, dtype=torch.float64)

    act_idx = torch.nonzero(active, as_tuple=False).reshape(-1)
    if act_idx.numel() == 0:
        return off_blocks.to(orig_dtype), diag_blocks.to(orig_dtype)

    ia = i[act_idx]
    ja = j[act_idx]
    ra = r[act_idx]
    da = delta[act_idx]
    rm = r_max[act_idx]
    zu = z_u[act_idx].double()
    zv = z_v[act_idx].double()

    a_screen = (a_pref * 0.529) / (torch.pow(zu, a_exp) + torch.pow(zv, a_exp))  # (M,)
    inv_a = 1.0 / a_screen
    r_over_a = ra * inv_a  # (M,)

    exp_term = torch.exp(-d_vec * r_over_a.unsqueeze(0))  # (4, M)
    c_exp = c_vec * exp_term
    phi = c_exp.sum(dim=0)
    dphi = (-d_vec * c_exp).sum(dim=0) * inv_a
    d2phi = ((d_vec * d_vec) * c_exp).sum(dim=0) * (inv_a * inv_a)

    k_zz = 14.3996 * zu * zv
    inv_r = 1.0 / ra
    inv_r2 = inv_r * inv_r
    inv_r3 = inv_r2 * inv_r

    v_raw = k_zz * inv_r * phi
    dv_raw = k_zz * (-inv_r2 * phi + inv_r * dphi)
    d2v_raw = k_zz * (2.0 * inv_r3 * phi - 2.0 * inv_r2 * dphi + inv_r * d2phi)

    # Polynomial cutoff envelope:
    # e(t) = 1 - A t^p + B t^(p+1) - C t^(p+2)
    A = 0.5 * (p_val + 1.0) * (p_val + 2.0)
    B = p_val * (p_val + 2.0)
    C = 0.5 * p_val * (p_val + 1.0)

    inv_rm = 1.0 / rm
    t = ra * inv_rm
    tp_m2 = torch.pow(t, p_val - 2.0)
    tp_m1 = tp_m2 * t
    tp = tp_m1 * t
    tp_1 = tp * t
    tp_2 = tp_1 * t

    env = 1.0 - A * tp + B * tp_1 - C * tp_2
    denv = (-A * p_val * tp_m1 + B * (p_val + 1.0) * tp - C * (p_val + 2.0) * tp_1) * inv_rm
    d2env = (
        -A * p_val * (p_val - 1.0) * tp_m2
        + B * (p_val + 1.0) * p_val * tp_m1
        - C * (p_val + 2.0) * (p_val + 1.0) * tp
    ) * (inv_rm * inv_rm)

    # Total unordered pair energy is 2 * (0.5 * v_raw * env) = v_raw * env
    dv = dv_raw * env + v_raw * denv
    d2v = d2v_raw * env + 2.0 * dv_raw * denv + v_raw * d2env

    if getattr(zbl_module, "node_aggregation", "sum") == "mean":
        if sizes is None:
            scale = 1.0 / float(n_atoms)
        else:
            sizes_d = sizes.to(device=device, dtype=torch.float64)
            if node_owner is not None:
                owners = node_owner
            else:
                owners = torch.arange(len(sizes), device=device).repeat_interleave(
                    sizes.to(device), output_size=n_atoms
                )
            scale = 1.0 / sizes_d[owners[ia]]
        dv = dv * scale
        d2v = d2v * scale

    unit = da * inv_r[:, None]
    outer = unit[:, :, None] * unit[:, None, :]
    # d^2 V(r) / dx_i dx_i = (V'' - V'/r) u u^T + (V'/r) I
    b_ii = (d2v - dv * inv_r)[:, None, None] * outer + (dv * inv_r)[:, None, None] * eye

    off_blocks.index_copy_(0, act_idx, -b_ii)
    diag_blocks.index_add_(0, ia, b_ii)
    diag_blocks.index_add_(0, ja, b_ii)
    return off_blocks.to(orig_dtype), diag_blocks.to(orig_dtype)


def zbl_hessian(
    positions: torch.Tensor,
    atomic_numbers: torch.Tensor,
    zbl_module,
) -> torch.Tensor:
    """Return dense (3N, 3N) analytical Hessian of ZBLBasis for a single molecule."""
    n = positions.shape[0]
    i, j = torch.triu_indices(n, n, offset=1, device=positions.device)
    off, diag = zbl_pair_blocks(positions, atomic_numbers, i, j, zbl_module)
    h = positions.new_zeros((n, n, 3, 3))
    h[i, j] = off
    h[j, i] = off
    idx = torch.arange(n, device=positions.device)
    h[idx, idx] = diag
    return h.permute(0, 2, 1, 3).reshape(3 * n, 3 * n)
