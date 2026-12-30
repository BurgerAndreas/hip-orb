"""Linear-scaling O(N) spatial cell-list neighbor search and Isolated-BC Order-6 B-Spline PME HVP.

Eliminates all O(N^2) all-pairs scans and dense N x N Coulomb matrices in large-system
electrostatics, fixed-charge Coulomb HVPs, and polarizable charge-flux HVPs up to 100k+ atoms.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    from types import SimpleNamespace

    _HAS_TRITON = False
    triton = SimpleNamespace(jit=lambda fn: fn, cdiv=lambda x, y: (x + y - 1) // y)
    tl = SimpleNamespace(constexpr=int)


@triton.jit
def _pme_bspline6_spread_kernel(
    M0_ptr,
    W0_ptr,
    W1_ptr,
    Q_ptr,
    P_ptr,
    GRID_ptr,
    N_ATOMS,
    GX,
    GY,
    GZ,
    HAS_Q: tl.constexpr,
    HAS_P: tl.constexpr,
):
    """Zero-workspace FP64 6x6x6 B-spline monopole + dipole spread across sm_80 / sm_89 / sm_90."""
    a = tl.program_id(0).to(tl.int64)
    kx = tl.program_id(1).to(tl.int64)
    if a >= N_ATOMS:
        return

    offs_yz = tl.arange(0, 64).to(tl.int64)
    mask = offs_yz < 36
    ky = offs_yz // 6
    kz = offs_yz % 6

    m0x = tl.load(M0_ptr + a * 3 + 0).to(tl.int64)
    m0y = tl.load(M0_ptr + a * 3 + 1).to(tl.int64)
    m0z = tl.load(M0_ptr + a * 3 + 2).to(tl.int64)

    ix = ((m0x + kx) % GX) * (GY * GZ)
    iy = ((m0y + ky) % GY) * GZ
    iz = (m0z + kz) % GZ
    flat_idx = ix + iy + iz

    w_base = a * 18
    wx = tl.load(W0_ptr + w_base + 0 * 6 + kx).to(tl.float64)
    wy = tl.load(W0_ptr + w_base + 1 * 6 + ky, mask=mask, other=0.0).to(tl.float64)
    wz = tl.load(W0_ptr + w_base + 2 * 6 + kz, mask=mask, other=0.0).to(tl.float64)

    val = tl.zeros((64,), dtype=tl.float64)
    if HAS_Q:
        qa = tl.load(Q_ptr + a).to(tl.float64)
        val = val + qa * (wx * wy * wz)
    if HAS_P:
        dwx = tl.load(W1_ptr + w_base + 0 * 6 + kx).to(tl.float64)
        dwy = tl.load(W1_ptr + w_base + 1 * 6 + ky, mask=mask, other=0.0).to(tl.float64)
        dwz = tl.load(W1_ptr + w_base + 2 * 6 + kz, mask=mask, other=0.0).to(tl.float64)
        px = tl.load(P_ptr + a * 3 + 0).to(tl.float64)
        py = tl.load(P_ptr + a * 3 + 1).to(tl.float64)
        pz = tl.load(P_ptr + a * 3 + 2).to(tl.float64)
        val = val + (
            px * (dwx * wy * wz)
            + py * (wx * dwy * wz)
            + pz * (wx * wy * dwz)
        )
    tl.atomic_add(GRID_ptr + flat_idx, val, mask=mask)


@triton.jit
def _pme_bspline6_gather_kernel(
    PSI_ptr,
    M0_ptr,
    W0_ptr,
    W1_ptr,
    W2_ptr,
    V_ptr,
    POT_ptr,
    EFIELD_ptr,
    HESSV_ptr,
    N_ATOMS,
    GX,
    GY,
    GZ,
    WANT_FIELD: tl.constexpr,
    WANT_HESS: tl.constexpr,
):
    """Single-pass 216-point B-spline gather fusing potential, electric field, and Hessian-vector contraction."""
    a = tl.program_id(0).to(tl.int64)
    if a >= N_ATOMS:
        return

    offs = tl.arange(0, 256).to(tl.int64)
    mask = offs < 216
    kx = offs // 36
    rem = offs % 36
    ky = rem // 6
    kz = rem % 6

    m0x = tl.load(M0_ptr + a * 3 + 0).to(tl.int64)
    m0y = tl.load(M0_ptr + a * 3 + 1).to(tl.int64)
    m0z = tl.load(M0_ptr + a * 3 + 2).to(tl.int64)

    ix = ((m0x + kx) % GX) * (GY * GZ)
    iy = ((m0y + ky) % GY) * GZ
    iz = (m0z + kz) % GZ
    psi = tl.load(PSI_ptr + ix + iy + iz, mask=mask, other=0.0).to(tl.float64)

    w_base = a * 18
    wx = tl.load(W0_ptr + w_base + 0 * 6 + kx, mask=mask, other=0.0).to(tl.float64)
    wy = tl.load(W0_ptr + w_base + 1 * 6 + ky, mask=mask, other=0.0).to(tl.float64)
    wz = tl.load(W0_ptr + w_base + 2 * 6 + kz, mask=mask, other=0.0).to(tl.float64)

    pot = tl.sum(psi * (wx * wy * wz), axis=0)
    tl.store(POT_ptr + a, pot)

    if WANT_FIELD or WANT_HESS:
        dwx = tl.load(W1_ptr + w_base + 0 * 6 + kx, mask=mask, other=0.0).to(tl.float64)
        dwy = tl.load(W1_ptr + w_base + 1 * 6 + ky, mask=mask, other=0.0).to(tl.float64)
        dwz = tl.load(W1_ptr + w_base + 2 * 6 + kz, mask=mask, other=0.0).to(tl.float64)
        if WANT_FIELD:
            gx_v = tl.sum(psi * (dwx * wy * wz), axis=0)
            gy_v = tl.sum(psi * (wx * dwy * wz), axis=0)
            gz_v = tl.sum(psi * (wx * wy * dwz), axis=0)
            tl.store(EFIELD_ptr + a * 3 + 0, -gx_v)
            tl.store(EFIELD_ptr + a * 3 + 1, -gy_v)
            tl.store(EFIELD_ptr + a * 3 + 2, -gz_v)
        if WANT_HESS:
            d2wx = tl.load(W2_ptr + w_base + 0 * 6 + kx, mask=mask, other=0.0).to(tl.float64)
            d2wy = tl.load(W2_ptr + w_base + 1 * 6 + ky, mask=mask, other=0.0).to(tl.float64)
            d2wz = tl.load(W2_ptr + w_base + 2 * 6 + kz, mask=mask, other=0.0).to(tl.float64)
            hxx = tl.sum(psi * (d2wx * wy * wz), axis=0)
            hyy = tl.sum(psi * (wx * d2wy * wz), axis=0)
            hzz = tl.sum(psi * (wx * wy * d2wz), axis=0)
            hxy = tl.sum(psi * (dwx * dwy * wz), axis=0)
            hxz = tl.sum(psi * (dwx * wy * dwz), axis=0)
            hyz = tl.sum(psi * (wx * dwy * dwz), axis=0)
            vx = tl.load(V_ptr + a * 3 + 0).to(tl.float64)
            vy = tl.load(V_ptr + a * 3 + 1).to(tl.float64)
            vz = tl.load(V_ptr + a * 3 + 2).to(tl.float64)
            tl.store(HESSV_ptr + a * 3 + 0, hxx * vx + hxy * vy + hxz * vz)
            tl.store(HESSV_ptr + a * 3 + 1, hxy * vx + hyy * vy + hyz * vz)
            tl.store(HESSV_ptr + a * 3 + 2, hxz * vx + hyz * vy + hzz * vz)


# 13 lexicographically positive half-shell 3D cell offsets (plus (0,0,0) handled separately)
_HALF_SHELL_OFFSETS = (
    (0, 0, 1),
    (0, 1, -1),
    (0, 1, 0),
    (0, 1, 1),
    (1, -1, -1),
    (1, -1, 0),
    (1, -1, 1),
    (1, 0, -1),
    (1, 0, 0),
    (1, 0, 1),
    (1, 1, -1),
    (1, 1, 0),
    (1, 1, 1),
)


def cell_list_radius_pairs(
    pos: torch.Tensor,
    cutoff: float,
    *,
    max_pair_candidates: int = 4_000_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return sorted unique undirected pairs (i < j) with ||pos[j] - pos[i]|| < cutoff in O(N) memory.

    Uses sorted occupied 1D cell keys (no dense 3D voxel grid allocation), so memory is
    strictly O(N + num_pairs) regardless of bounding-box volume or aspect ratio.
    """
    n = int(pos.shape[0])
    device = pos.device
    if n <= 1 or cutoff <= 0.0:
        empty = torch.empty(0, device=device, dtype=torch.int32)
        return empty, empty

    pos64 = pos.detach().to(torch.float64)
    rc = float(cutoff)
    rc2 = rc * rc

    p_min = pos64.min(dim=0).values
    coords = torch.floor((pos64 - p_min) / rc).to(torch.int64)
    # Pad grid dimensions by +2 in y, z so +/-1 neighbor offsets cannot wrap across axes!
    dims = coords.max(dim=0).values + 3
    ny = int(dims[1].item())
    nz = int(dims[2].item())
    stride_x = ny * nz
    stride_y = nz

    c_shift = coords + 1  # >= 1 in every coordinate
    cell_keys = c_shift[:, 0] * stride_x + c_shift[:, 1] * stride_y + c_shift[:, 2]
    perm = torch.argsort(cell_keys)
    sorted_keys = cell_keys[perm]

    uniq_keys, counts = torch.unique_consecutive(sorted_keys, return_counts=True)
    num_cells = int(uniq_keys.numel())
    cell_end = counts.cumsum(0)
    cell_start = cell_end - counts
    max_c = int(counts.max().item())

    i_parts: list[torch.Tensor] = []
    j_parts: list[torch.Tensor] = []

    def _emit_filtered(a_atoms: torch.Tensor, b_atoms: torch.Tensor) -> None:
        if a_atoms.numel() == 0:
            return
        diff = pos64[b_atoms] - pos64[a_atoms]
        d2 = (diff * diff).sum(dim=-1)
        keep = d2 < rc2
        if bool(keep.any()):
            aa = a_atoms[keep]
            bb = b_atoms[keep]
            lo = torch.minimum(aa, bb).to(torch.int32)
            hi = torch.maximum(aa, bb).to(torch.int32)
            i_parts.append(lo)
            j_parts.append(hi)

    # 1. Intra-cell pairs (u < v within each occupied cell)
    if max_c > 1:
        # Process cells in chunks so num_cells_chunk * max_c^2 <= max_pair_candidates
        c_step = max(1, max_pair_candidates // max(max_c * max_c, 1))
        loc_r, loc_c = torch.triu_indices(max_c, max_c, offset=1, device=device)
        for c0 in range(0, num_cells, c_step):
            c1 = min(c0 + c_step, num_cells)
            cnt = counts[c0:c1]
            multi = cnt > 1
            if not bool(multi.any()):
                continue
            st = cell_start[c0:c1][multi]
            cn = cnt[multi]
            valid = loc_c[None, :] < cn[:, None]
            ci_cell, pair_k = valid.nonzero(as_tuple=True)
            a_idx = perm[st[ci_cell] + loc_r[pair_k]]
            b_idx = perm[st[ci_cell] + loc_c[pair_k]]
            _emit_filtered(a_idx, b_idx)

    # 2. Inter-cell pairs across 13 half-shell neighbor offsets
    grid_r = torch.arange(max_c, device=device)[:, None].expand(max_c, max_c).reshape(-1)
    grid_c = torch.arange(max_c, device=device)[None, :].expand(max_c, max_c).reshape(-1)
    c_step_inter = max(1, max_pair_candidates // max(max_c * max_c, 1))

    for dx, dy, dz in _HALF_SHELL_OFFSETS:
        delta_key = dx * stride_x + dy * stride_y + dz
        target = uniq_keys + delta_key
        slots = torch.searchsorted(uniq_keys, target).clamp_max(num_cells - 1)
        matched = uniq_keys[slots] == target
        if not bool(matched.any()):
            continue
        src_cells = matched.nonzero(as_tuple=False).reshape(-1)
        dst_cells = slots[src_cells]
        n_matched = int(src_cells.numel())
        for m0 in range(0, n_matched, c_step_inter):
            m1 = min(m0 + c_step_inter, n_matched)
            sc = src_cells[m0:m1]
            dc = dst_cells[m0:m1]
            s_st, s_cn = cell_start[sc], counts[sc]
            d_st, d_cn = cell_start[dc], counts[dc]
            valid = (grid_r[None, :] < s_cn[:, None]) & (grid_c[None, :] < d_cn[:, None])
            pair_m, pair_k = valid.nonzero(as_tuple=True)
            a_idx = perm[s_st[pair_m] + grid_r[pair_k]]
            b_idx = perm[d_st[pair_m] + grid_c[pair_k]]
            _emit_filtered(a_idx, b_idx)

    if not i_parts:
        empty = torch.empty(0, device=device, dtype=torch.int32)
        return empty, empty

    ii = torch.cat(i_parts, dim=0)
    jj = torch.cat(j_parts, dim=0)
    pair_keys = ii.to(torch.int64) * n + jj.to(torch.int64)
    order = torch.argsort(pair_keys)
    return ii[order], jj[order]


def _next_smooth_fft_size(min_n: int) -> int:
    """Smallest 2^a * 3^b * 5^c even integer >= min_n for fast cuFFT evaluation."""
    target = max(16, int(min_n))
    if target % 2 == 1:
        target += 1
    best = target * 2
    a = 1
    while a <= best:
        b = a
        while b <= best:
            c = b
            while c <= best:
                if c >= target and c % 2 == 0 and c < best:
                    best = c
                c *= 5
            b *= 3
        a *= 2
    return best


def _bspline6_weights_and_derivs(s: torch.Tensor, h: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Order-6 centered cardinal B-spline M_6 and exact 1st/2nd spatial derivatives via Cox-de Boor.

    Args:
        s: (N, 3) dimensionless grid coordinates x / h.
        h: grid spacing in Angstrom.

    Returns:
        m0: (N, 3) int64 starting grid index (nodes are m0 + k for k = 0..5).
        w0: (N, 3, 6) B-spline weights M_6(s - (m0 + k)), summing to 1 along dim=-1.
        w1: (N, 3, 6) d/dx M_6(x/h - (m0 + k)) = (1/h) M_6'(s - (m0 + k)).
        w2: (N, 3, 6) d^2/dx^2 M_6(x/h - (m0 + k)) = (1/h^2) M_6''(s - (m0 + k)).
    """
    fl = torch.floor(s)
    xi = s - fl  # in [0, 1), shape (N, 3)
    m0 = fl.to(torch.int64) - 2  # k = 0..5 corresponds to fl-2 .. fl+3

    # Let N_p[k] = cardinal B-spline N_p(t_k) on [0, p], where t_k = (5 - k) + xi for k = 0..5.
    # For p = 1: N_1(t) = 1 on [0, 1) -> active only at k = 5 (where t_5 = xi in [0, 1)).
    # Build p = 1 -> 2 -> 3 -> 4 -> 5 -> 6 on padded slots so shifted N_{p-1}(t - 1) is slot k + 1.
    z = torch.zeros_like(xi)
    # Represent N_p at k = 0..5; N_p(t_k - 1) = N_p(t_{k+1}) (0 for k+1 > 5).
    b = torch.stack((z, z, z, z, z, torch.ones_like(xi)), dim=-1)  # p = 1, shape (N, 3, 6)
    ks = torch.arange(6, device=s.device, dtype=s.dtype)[None, None, :]
    t = (5.0 - ks) + xi.unsqueeze(-1)  # (N, 3, 6)

    b4 = b
    b5 = b
    for p in range(2, 7):
        b_shift = torch.cat((b[..., 1:], z.unsqueeze(-1)), dim=-1)
        inv_pm1 = 1.0 / float(p - 1)
        b = (t * b + (float(p) - t) * b_shift) * inv_pm1
        if p == 4:
            b4 = b
        elif p == 5:
            b5 = b

    b5_s1 = torch.cat((b5[..., 1:], z.unsqueeze(-1)), dim=-1)
    d1 = (b5 - b5_s1) / float(h)

    b4_s1 = torch.cat((b4[..., 1:], z.unsqueeze(-1)), dim=-1)
    b4_s2 = torch.cat((b4[..., 2:], z.unsqueeze(-1), z.unsqueeze(-1)), dim=-1)
    d2 = (b4 - 2.0 * b4_s1 + b4_s2) / float(h * h)
    return m0, b, d1, d2


def _build_isolated_green_rfft(
    gx: int,
    gy: int,
    gz: int,
    h: float,
    alpha_eff: float,
    constant: float,
    device: torch.device,
) -> torch.Tensor:
    """Build deconvolved 3D rFFT Green's function for isolated erf(alpha_eff * r) / r with Order-6 B-splines."""
    def _signed_axis(g: int) -> torch.Tensor:
        idx = torch.arange(g, device=device, dtype=torch.float64)
        return torch.where(idx <= (g // 2), idx, idx - float(g)) * float(h)

    ax = _signed_axis(gx)[:, None, None]
    ay = _signed_axis(gy)[None, :, None]
    az = _signed_axis(gz)[None, None, :]
    r = torch.sqrt(ax * ax + ay * ay + az * az)
    g0 = float(constant) * (2.0 * float(alpha_eff) / math.sqrt(math.pi))
    kernel = torch.where(
        r > 1e-12,
        float(constant) * torch.erf(float(alpha_eff) * r) / r.clamp_min(1e-12),
        torch.full_like(r, g0),
    )
    g_hat = torch.fft.rfftn(kernel)

    # Order-6 centered B-spline discrete Fourier deconvolution factor:
    # M_6(0)=11/20, M_6(+-1)=13/60, M_6(+-2)=1/120 -> strictly >= 0.10 everywhere.
    def _bhat_1d(g: int, rfft: bool = False) -> torch.Tensor:
        m = (g // 2 + 1) if rfft else g
        k = torch.arange(m, device=device, dtype=torch.float64) * (2.0 * math.pi / float(g))
        b1 = (11.0 / 20.0) + (13.0 / 30.0) * torch.cos(k) + (1.0 / 60.0) * torch.cos(2.0 * k)
        return b1 * b1

    bx2 = _bhat_1d(gx, rfft=False)[:, None, None]
    by2 = _bhat_1d(gy, rfft=False)[None, :, None]
    bz2 = _bhat_1d(gz, rfft=True)[None, None, :]
    return g_hat / (bx2 * by2 * bz2)


def _setup_pme_grid(
    pos64: torch.Tensor,
    sigma: float | None,
    *,
    alpha: float = 0.36,
    sr_cutoff: float = 10.0,
    base_h: float = 0.90,
    max_grid_1d: int = 288,
):
    """Choose isolated Hockney-Eastwood grid parameters adapting cleanly up to 100k+ atoms."""
    p_min = pos64.min(dim=0).values
    p_max = pos64.max(dim=0).values
    span = (p_max - p_min).clamp_min(1.0)
    max_span = float(span.max().item())

    # Ensure 2x isolated zero-padding fits within max_grid_1d along the longest axis
    min_h = (2.0 * (max_span + 8.0 * base_h)) / float(max_grid_1d)
    h = max(float(base_h), min_h)
    # Keep dimensionless alpha * h <= 0.34 and alpha * r_sr >= 3.6 (< 4e-7 erfc tail)
    alpha_raw = min(float(alpha), 0.33 / h)
    a_sigma = None if sigma is None else (1.0 / (float(sigma) * math.sqrt(2.0)))
    if a_sigma is not None and a_sigma <= alpha_raw:
        alpha_eff = a_sigma
        eff_sr_cut = 0.0
    else:
        alpha_eff = alpha_raw
        eff_sr_cut = max(float(sr_cutoff), 3.65 / alpha_eff)

    margin = 4.0 * h
    origin = p_min - margin
    phys_cells = torch.ceil((p_max - origin + margin) / h).to(torch.int64)
    gx = _next_smooth_fft_size(2 * int(phys_cells[0].item()))
    gy = _next_smooth_fft_size(2 * int(phys_cells[1].item()))
    gz = _next_smooth_fft_size(2 * int(phys_cells[2].item()))
    return origin, h, alpha_eff, a_sigma, eff_sr_cut, (gx, gy, gz)


def _spread_monopoles_and_dipoles(
    m0: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    grid_shape: tuple[int, int, int],
    q: torch.Tensor | None,
    p: torch.Tensor | None = None,
    *,
    atom_chunk: int = 16384,
) -> torch.Tensor:
    """Spread monopoles q (N,) and/or dipoles p (N, 3) onto 3D grid via 6x6x6 B-spline tensor product."""
    gx, gy, gz = grid_shape
    device = w0.device
    grid_flat = torch.zeros(gx * gy * gz, device=device, dtype=torch.float64)
    n = int(m0.shape[0])
    if n == 0 or (q is None and p is None):
        return grid_flat.reshape(gx, gy, gz)

    if _HAS_TRITON and w0.is_cuda:
        m0_c = m0.contiguous()
        w0_c = w0.contiguous()
        w1_c = w1.contiguous()
        has_q = q is not None
        has_p = p is not None
        q_arg = q.contiguous() if has_q else grid_flat
        p_arg = p.contiguous() if has_p else grid_flat
        _pme_bspline6_spread_kernel[(n, 6)](
            m0_c,
            w0_c,
            w1_c,
            q_arg,
            p_arg,
            grid_flat,
            n,
            gx,
            gy,
            gz,
            HAS_Q=has_q,
            HAS_P=has_p,
            num_warps=2,
        )
        return grid_flat.reshape(gx, gy, gz)

    offs = torch.arange(6, device=device, dtype=torch.int64)
    stride_x = gy * gz
    stride_y = gz

    for a0 in range(0, n, atom_chunk):
        a1 = min(a0 + atom_chunk, n)
        ix = ((m0[a0:a1, 0:1] + offs[None, :]) % gx) * stride_x  # (B, 6)
        iy = ((m0[a0:a1, 1:2] + offs[None, :]) % gy) * stride_y  # (B, 6)
        iz = (m0[a0:a1, 2:3] + offs[None, :]) % gz               # (B, 6)
        flat_idx = (ix[:, :, None, None] + iy[:, None, :, None] + iz[:, None, None, :]).reshape(-1)

        wx, wy, wz = w0[a0:a1, 0], w0[a0:a1, 1], w0[a0:a1, 2]
        val = torch.zeros((a1 - a0, 6, 6, 6), device=device, dtype=torch.float64)
        if q is not None:
            qb = q[a0:a1, None, None, None]
            val = val + qb * (wx[:, :, None, None] * wy[:, None, :, None] * wz[:, None, None, :])
        if p is not None:
            dwx, dwy, dwz = w1[a0:a1, 0], w1[a0:a1, 1], w1[a0:a1, 2]
            px = p[a0:a1, 0, None, None, None]
            py = p[a0:a1, 1, None, None, None]
            pz = p[a0:a1, 2, None, None, None]
            val = val + (
                px * (dwx[:, :, None, None] * wy[:, None, :, None] * wz[:, None, None, :])
                + py * (wx[:, :, None, None] * dwy[:, None, :, None] * wz[:, None, None, :])
                + pz * (wx[:, :, None, None] * wy[:, None, :, None] * dwz[:, None, None, :])
            )
        grid_flat.index_add_(0, flat_idx, val.reshape(-1))
    return grid_flat.reshape(gx, gy, gz)


def _gather_potential_field_hessdiag(
    psi_grid: torch.Tensor,
    m0: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    *,
    want_field: bool = True,
    atom_chunk: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Interpolate potential psi_i, electric field E_i = -grad psi_i, and optional (nabla^2 psi_i) v_i."""
    gx, gy, gz = psi_grid.shape
    psi_flat = psi_grid.reshape(-1)
    device = w0.device
    n = int(m0.shape[0])
    offs = torch.arange(6, device=device, dtype=torch.int64)
    stride_x = gy * gz
    stride_y = gz

    pot = torch.empty(n, device=device, dtype=torch.float64)
    efield = torch.empty((n, 3), device=device, dtype=torch.float64) if want_field else None
    want_hess = w2 is not None and v is not None
    hess_v = torch.empty((n, 3), device=device, dtype=torch.float64) if want_hess else None
    if n == 0:
        return pot, efield, hess_v

    if _HAS_TRITON and w0.is_cuda:
        m0_c = m0.contiguous()
        w0_c = w0.contiguous()
        w1_c = w1.contiguous()
        w2_arg = w2.contiguous() if (want_hess and w2 is not None) else w0_c
        v_arg = v.contiguous() if (want_hess and v is not None) else pot
        ef_arg = efield if efield is not None else pot
        hv_arg = hess_v if hess_v is not None else pot
        _pme_bspline6_gather_kernel[(n,)](
            psi_flat.contiguous(),
            m0_c,
            w0_c,
            w1_c,
            w2_arg,
            v_arg,
            pot,
            ef_arg,
            hv_arg,
            n,
            gx,
            gy,
            gz,
            WANT_FIELD=bool(want_field),
            WANT_HESS=bool(want_hess),
            num_warps=4,
        )
        return pot, efield, hess_v

    for a0 in range(0, n, atom_chunk):
        a1 = min(a0 + atom_chunk, n)
        ix = ((m0[a0:a1, 0:1] + offs[None, :]) % gx) * stride_x
        iy = ((m0[a0:a1, 1:2] + offs[None, :]) % gy) * stride_y
        iz = (m0[a0:a1, 2:3] + offs[None, :]) % gz
        flat_idx = (ix[:, :, None, None] + iy[:, None, :, None] + iz[:, None, None, :]).reshape(-1)
        loc_psi = psi_flat[flat_idx].reshape(a1 - a0, 6, 6, 6)

        wx, wy, wz = w0[a0:a1, 0], w0[a0:a1, 1], w0[a0:a1, 2]
        dwx, dwy, dwz = w1[a0:a1, 0], w1[a0:a1, 1], w1[a0:a1, 2]

        # Contract z then y for efficient reuse
        p_xy = torch.einsum("bxyz,bz->bxy", loc_psi, wz)
        p_x = torch.einsum("bxy,by->bx", p_xy, wy)
        pot[a0:a1] = (p_x * wx).sum(dim=-1)

        if want_field or hess_v is not None:
            dp_dz_xy = torch.einsum("bxyz,bz->bxy", loc_psi, dwz)
            gx_val = (p_x * dwx).sum(dim=-1)
            gy_val = (torch.einsum("bxy,bx->by", p_xy, wx) * dwy).sum(dim=-1)
            gz_val = (torch.einsum("bxy,bx->by", dp_dz_xy, wx) * wy).sum(dim=-1)
            if efield is not None:
                efield[a0:a1, 0] = -gx_val
                efield[a0:a1, 1] = -gy_val
                efield[a0:a1, 2] = -gz_val

        if hess_v is not None and w2 is not None and v is not None:
            d2wx, d2wy, d2wz = w2[a0:a1, 0], w2[a0:a1, 1], w2[a0:a1, 2]
            d2p_dz2_xy = torch.einsum("bxyz,bz->bxy", loc_psi, d2wz)

            hxx = (p_x * d2wx).sum(dim=-1)
            hyy = (torch.einsum("bxy,bx->by", p_xy, wx) * d2wy).sum(dim=-1)
            hzz = (torch.einsum("bxy,bx->by", d2p_dz2_xy, wx) * wy).sum(dim=-1)
            hxy = (torch.einsum("bxy,bx->by", p_xy, dwx) * dwy).sum(dim=-1)
            hxz = (torch.einsum("bxy,bx->by", dp_dz_xy, dwx) * wy).sum(dim=-1)
            hyz = (torch.einsum("bxy,bx->by", dp_dz_xy, wx) * dwy).sum(dim=-1)

            vb = v[a0:a1]
            vx, vy, vz = vb[:, 0], vb[:, 1], vb[:, 2]
            hess_v[a0:a1, 0] = hxx * vx + hxy * vy + hxz * vz
            hess_v[a0:a1, 1] = hxy * vx + hyy * vy + hyz * vz
            hess_v[a0:a1, 2] = hxz * vx + hyz * vy + hzz * vz

    return pot, efield, hess_v


def pme_electrostatics(
    positions: torch.Tensor,
    charges: torch.Tensor,
    constant: float,
    *,
    alpha: float = 0.36,
    sr_cutoff: float = 10.0,
    base_h: float = 0.90,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute isolated-BC centered potential phi_c and electric field E_i in O(N log N) time & O(N) memory."""
    n = int(positions.shape[0])
    device = positions.device
    orig_dtype = positions.dtype
    if n <= 1:
        return torch.zeros(n, device=device, dtype=orig_dtype), torch.zeros((n, 3), device=device, dtype=orig_dtype)

    pos64 = positions.detach().to(torch.float64)
    q64 = charges.detach().reshape(-1).to(torch.float64)
    k = float(constant)

    origin, h, alpha_eff, _, eff_sr_cut, grid_shape = _setup_pme_grid(
        pos64, sigma=None, alpha=alpha, sr_cutoff=sr_cutoff, base_h=base_h
    )
    s = (pos64 - origin) / h
    m0, w0, w1, _ = _bspline6_weights_and_derivs(s, h)

    rho = _spread_monopoles_and_dipoles(m0, w0, w1, grid_shape, q64, None)
    g_hat = _build_isolated_green_rfft(*grid_shape, h, alpha_eff, k, device)
    psi_grid = torch.fft.irfftn(torch.fft.rfftn(rho) * g_hat, s=grid_shape)
    phi, efield, _ = _gather_potential_field_hessdiag(psi_grid, m0, w0, w1, want_field=True)
    assert efield is not None

    # Subtract smooth self-potential k * (2 * alpha_eff / sqrt(pi)) * q_i (self-field is 0 by symmetry)
    phi = phi - (k * (2.0 * alpha_eff / math.sqrt(math.pi))) * q64

    # Add exact short-range real-space erfc(alpha_eff * r) / r within eff_sr_cut via O(N) cell list
    if eff_sr_cut > 0.0:
        si, sj = cell_list_radius_pairs(pos64, eff_sr_cut)
        if si.numel() > 0:
            ii = si.long()
            jj = sj.long()
            # delta = x_i - x_j (matching _electrostatics_chunked convention!)
            dvec = pos64[ii] - pos64[jj]
            r = dvec.norm(dim=-1).clamp_min(1e-8)
            ar = alpha_eff * r
            erfc_ar = torch.erfc(ar)
            inv_r = 1.0 / r
            g_sr = k * erfc_ar * inv_r
            # -d/dr (erfc(alpha r)/r) / r = (erfc(alpha r)/r + (2 alpha / sqrt(pi)) exp(-alpha^2 r^2)) / r^2
            f_sr_over_r = k * (
                erfc_ar * inv_r + (2.0 * alpha_eff / math.sqrt(math.pi)) * torch.exp(-(ar * ar))
            ) * (inv_r * inv_r)

            qi = q64[ii]
            qj = q64[jj]
            phi.index_add_(0, ii, qj * g_sr)
            phi.index_add_(0, jj, qi * g_sr)
            efield.index_add_(0, ii, (qj * f_sr_over_r)[:, None] * dvec)
            efield.index_add_(0, jj, -(qi * f_sr_over_r)[:, None] * dvec)

    phi_c = phi - phi.mean()
    return phi_c.to(orig_dtype), efield.to(orig_dtype)


def pme_coulomb_and_cf_hvp(
    positions: torch.Tensor,
    charges: torch.Tensor,
    v64: torch.Tensor,
    constant: float,
    sigma: float | None = None,
    *,
    dq64: torch.Tensor | None = None,
    include_fixed_coulomb: bool = True,
    alpha: float = 0.36,
    sr_cutoff: float = 10.0,
    base_h: float = 0.90,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Matrix-free O(N log N) HVP for fixed-charge Coulomb + polarizable charge-flux electrostatics.

    Given displacement v64 (N, 3) and optional charge perturbation dq64 = J_q @ v64 (N,), returns:
      - hv_pos (N, 3): (H_Coul @ v64 if include_fixed_coulomb else 0) + (G_phi^T @ dq64 if dq64 is not None else 0)
      - delta_phi (N,): (K_Coul @ dq64 + G_phi @ v64) using bare 1/r Coulomb (ready for J_q^T @ delta_phi!)
    """
    n = int(positions.shape[0])
    device = positions.device
    if n <= 1:
        return (
            torch.zeros((n, 3), device=device, dtype=torch.float64),
            torch.zeros(n, device=device, dtype=torch.float64),
        )

    pos64 = positions.detach().to(torch.float64)
    q64 = charges.detach().reshape(-1).to(torch.float64)
    v = v64.to(torch.float64).reshape(n, 3)
    has_dq = dq64 is not None
    dq = dq64.to(torch.float64).reshape(n) if has_dq else None
    k = float(constant)

    # Note: Charge-flux polarization always uses bare 1/r kernel; fixed-charge Coulomb may use sigma damping.
    # Choose one unified Ewald grid with alpha_eff <= min(alpha, a_sigma) so the SAME FFT Green's function
    # serves BOTH fixed-charge Coulomb and bare-1/r charge-flux polarization simultaneously!
    origin, h, alpha_eff, a_sigma, _, grid_shape = _setup_pme_grid(
        pos64, sigma=sigma, alpha=alpha, sr_cutoff=sr_cutoff, base_h=base_h
    )
    sr_cut = max(float(sr_cutoff), 3.65 / alpha_eff)
    s = (pos64 - origin) / h
    m0, w0, w1, w2 = _bspline6_weights_and_derivs(s, h)
    g_hat = _build_isolated_green_rfft(*grid_shape, h, alpha_eff, k, device)

    # FFT Pair 1: Unperturbed smooth potential psi^{(0)} from monopoles q64
    rho0 = _spread_monopoles_and_dipoles(m0, w0, w1, grid_shape, q64, None)
    psi0_grid = torch.fft.irfftn(torch.fft.rfftn(rho0) * g_hat, s=grid_shape)
    _, efield0_lr, hess0_v_lr = _gather_potential_field_hessdiag(
        psi0_grid,
        m0,
        w0,
        w1,
        w2=w2 if include_fixed_coulomb else None,
        v=v if include_fixed_coulomb else None,
        want_field=True,
    )
    assert efield0_lr is not None

    # FFT Pair 2: Perturbed smooth potential delta_psi from monopoles dq AND dipoles -q_j * v_j!
    # Check sign of dipole term carefully:
    # Potential at grid node m is psi(m) = sum_j q_j(x) * (G_lr * W)(x_j - x_m).
    # Differentiating wrt (q_j -> q_j + dq_j, x_j -> x_j + v_j):
    #   d/dt [q_j(t) w_j(m; x_j + t v_j)] = dq_j * w_j(m) + q_j * (v_j . nabla_{x_j} w_j(m))!
    p_dip = q64[:, None] * v
    delta_rho = _spread_monopoles_and_dipoles(m0, w0, w1, grid_shape, dq, p_dip)
    dpsi_grid = torch.fft.irfftn(torch.fft.rfftn(delta_rho) * g_hat, s=grid_shape)
    dphi_lr, defield_lr, _ = _gather_potential_field_hessdiag(
        dpsi_grid, m0, w0, w1, want_field=(include_fixed_coulomb or has_dq)
    )

    # Now assemble exact 2nd derivatives of smooth grid energy E_lr = 0.5 * sum_i q_i * psi_lr(x_i):
    # Notice E_lr includes the smooth i == j self-term 0.5 * sum_i q_i^2 * g_lr(0) (plus B-spline grid self).
    # Specifically, for fixed charges, d/dx_i E_lr = q_i * nabla_{x_i} psi0(x_i) = -q_i * efield0_lr[i].
    # Differentiating -F_i = q_i * nabla_{x_i} psi(x_i) wrt (x -> x + v, q -> q + dq):
    #   delta(-F_i) = dq_i * nabla psi0(x_i) + q_i * nabla dpsi(x_i) + q_i * (nabla^2 psi0(x_i)) v_i
    #               = -dq_i * efield0_lr[i] - q_i * defield_lr[i] + q_i * hess0_v_lr[i]
    # WAIT: when dq is present, defield_lr contains BOTH the dipole contribution (-q*v) AND the monopole dq contribution!
    # If include_fixed_coulomb is False while has_dq is True, we would separate them, whereas in HIP-Orb
    # include_fixed_coulomb is True (or if False, we only spread dq). Let's handle include_fixed_coulomb=False cleanly too!
    g0_self = k * (2.0 * alpha_eff / math.sqrt(math.pi))
    # Subtract self-potential contribution to dphi_lr:
    # From j == i in dpsi: dq_i * g_lr(0) + q_i * (v_i . nabla g_lr(0)) + (v_i . nablapsi0_other(x_i)):
    # Wait: dphi_lr[i] = sum_m w_i(m) dpsi(m) evaluates delta_psi at fixed x_i, EXCEPT moving atom i itself
    # also changes phi_i by v_i . nabla_{x_i} phi_other(x_i) = -v_i . E_i^{(0)}!
    # Check: (K_Coul dq + G_phi v)_i = sum_{j!=i} k dq_j / r_ij + sum_{j!=i} k q_j (x_i - x_j).(v_j - v_i) / r_ij^3
    #   = [sum_{j!=i} (dq_j g(x_i - x_j) + q_j v_j . nabla_{x_j} g(x_i - x_j))] + v_i . nabla_{x_i} [sum_{j!=i} q_j g(x_i - x_j)]!
    # On the smooth grid:
    #   sum_m w_i(m) dpsi(m) = sum_j [dq_j G_tilde(x_i, x_j) + q_j v_j . nabla_{x_j} G_tilde(x_i, x_j)]
    #   (whose j == i self-term is dq_i * G_tilde(x_i, x_i) + q_i v_i . nabla_2 G_tilde(x_i, x_i) ~ dq_i * g0_self + 0!),
    #   AND v_i . nabla_{x_i} psi0_other(x_i) = -(v_i * efield0_lr).sum(dim=-1)!
    delta_phi = dphi_lr - (v * efield0_lr).sum(dim=-1)
    if dq is not None:
        delta_phi = delta_phi - g0_self * dq

    hv_pos = torch.zeros((n, 3), device=device, dtype=torch.float64)
    if include_fixed_coulomb and has_dq:
        assert defield_lr is not None and hess0_v_lr is not None and dq is not None
        hv_pos = hv_pos - dq[:, None] * efield0_lr - q64[:, None] * defield_lr + q64[:, None] * hess0_v_lr
    elif include_fixed_coulomb:
        assert defield_lr is not None and hess0_v_lr is not None
        hv_pos = hv_pos - q64[:, None] * defield_lr + q64[:, None] * hess0_v_lr
    elif has_dq and dq is not None:
        # Only G_phi^T @ dq wanted without fixed-charge H_Coul @ v
        rho_dq = _spread_monopoles_and_dipoles(m0, w0, w1, grid_shape, dq, None)
        psi_dq = torch.fft.irfftn(torch.fft.rfftn(rho_dq) * g_hat, s=grid_shape)
        _, ef_dq, _ = _gather_potential_field_hessdiag(psi_dq, m0, w0, w1, want_field=True)
        assert ef_dq is not None
        hv_pos = hv_pos - dq[:, None] * efield0_lr - q64[:, None] * ef_dq

    # Subtract exact smooth i == j self-Hessian artifact if any:
    # For g_lr(x_i - x_j) ~ g0 - c2 * ||x_i - x_j||^2 with c2 = k * 2 * alpha_eff^3 / (3 * sqrt(pi)):
    # In -q_i * defield_lr[i] + q_i * hess0_v_lr[i], the j == i term in defield_lr has (-nabla_1 nabla_2 g_lr(0)) q_i v_i = -2 c2 q_i v_i,
    # while the j == i term in hess0_v_lr has (nabla_1^2 g_lr(0)) q_i v_i = -2 c2 q_i v_i, so:
    #   -q_i * (-2 c2 q_i v_i) + q_i * (-2 c2 q_i v_i) = +2 c2 q_i^2 v_i - 2 c2 q_i^2 v_i === 0 IDENTICALLY!
    # The i == j dipole & diagonal self-terms cancel algebraically to ZERO!

    # Add exact short-range real-space corrections within sr_cut via O(N) cell list!
    si, sj = cell_list_radius_pairs(pos64, sr_cut)
    if si.numel() > 0:
        ii = si.long()
        jj = sj.long()
        dvec = pos64[ii] - pos64[jj]  # x_i - x_j
        r2 = (dvec * dvec).sum(dim=-1)
        r = r2.sqrt().clamp_min(1e-8)
        inv_r = 1.0 / r
        inv_r2 = inv_r * inv_r
        inv_r3 = inv_r2 * inv_r
        unit = dvec * inv_r[:, None]
        qi = q64[ii]
        qj = q64[jj]
        dv = v[jj] - v[ii]

        # Bare 1/r short-range residual: g_sr_bare(r) = k * erfc(alpha_eff * r) / r
        ar = alpha_eff * r
        erfc_ar = torch.erfc(ar)
        deriv_erf_a = (2.0 * alpha_eff / math.sqrt(math.pi)) * torch.exp(-(ar * ar))
        g_sr_bare = erfc_ar * inv_r
        # d/dr [erf(alpha r)/r] = deriv_erf_a / r - erf(alpha r) / r^2
        # d/dr [1/r - erf(alpha r)/r] = -erfc(alpha r)/r^2 - deriv_erf_a / r
        first_sr_bare = -erfc_ar * inv_r2 - deriv_erf_a * inv_r
        second_sr_bare = (
            2.0 * alpha_eff * alpha_eff * deriv_erf_a
            + 2.0 * deriv_erf_a * inv_r2
            + 2.0 * erfc_ar * inv_r3
        )

        # u_sr = -k * first_sr_bare * unit = k * (erfc/r^2 + deriv/r) * (x_i - x_j)/r
        u_sr = (-k * first_sr_bare)[:, None] * unit

        # Short-range delta_phi = K_sr @ dq + G_phi_sr @ v
        dv_dot = (u_sr * dv).sum(dim=-1)
        delta_phi.index_add_(0, ii, qj * dv_dot)
        delta_phi.index_add_(0, jj, qi * dv_dot)
        if dq is not None:
            dqi = dq[ii]
            dqj = dq[jj]
            delta_phi.index_add_(0, ii, k * dqj * g_sr_bare)
            delta_phi.index_add_(0, jj, k * dqi * g_sr_bare)

            # Short-range G_phi_sr^T @ dq
            w_pair = (dqi * qj + dqj * qi)[:, None] * u_sr
            hv_pos.index_add_(0, jj, w_pair)
            hv_pos.index_add_(0, ii, -w_pair)

        if include_fixed_coulomb:
            if a_sigma is None:
                first_c = first_sr_bare
                second_c = second_sr_bare
            elif abs(a_sigma - alpha_eff) <= 1e-12:
                first_c = None
                second_c = None
            else:
                sr_sig = a_sigma * r
                erf_s = torch.erf(sr_sig)
                der_s = (2.0 * a_sigma / math.sqrt(math.pi)) * torch.exp(-(sr_sig * sr_sig))
                first_true = der_s * inv_r - erf_s * inv_r2
                second_true = -2.0 * a_sigma * a_sigma * der_s - 2.0 * der_s * inv_r2 + 2.0 * erf_s * inv_r3

                erf_a = 1.0 - erfc_ar
                first_lr = deriv_erf_a * inv_r - erf_a * inv_r2
                second_lr = (
                    -2.0 * alpha_eff * alpha_eff * deriv_erf_a
                    - 2.0 * deriv_erf_a * inv_r2
                    + 2.0 * erf_a * inv_r3
                )
                first_c = first_true - first_lr
                second_c = second_true - second_lr

            if first_c is not None and second_c is not None:
                # Match coulomb_hvp_chunked block: c_ij = -((second - first/r) u u^T + (first/r) I) * (k q_i q_j)
                scale = k * qi * qj
                a_long = -(second_c - first_c * inv_r) * scale
                a_iso = -(first_c * inv_r) * scale
                u_dot_dv = (unit * dv).sum(dim=-1)
                msg = a_long[:, None] * u_dot_dv[:, None] * unit + a_iso[:, None] * dv
                hv_pos.index_add_(0, ii, msg)
                hv_pos.index_add_(0, jj, -msg)

    return hv_pos, delta_phi
