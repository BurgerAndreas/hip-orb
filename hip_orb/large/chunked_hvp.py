"""Matrix-free, edge-chunked HIP-Orb Hessian-vector product (HVP) inference.

Supports both legacy all-to-all checkpoints (e.g. cft3000000) and size/charge-invariant
cut12 + structural_asr checkpoints on arbitrarily large molecules (N > 10,000) in
O(N + chunk_pairs) memory.

Default large-system inference settings:
  - ``cutoff=12.0`` A matched sparse Hessian graph (same cutoff for message passing and
    neural readout; never decouples message/readout on all_to_all checkpoints where
    ``present=0`` is out-of-distribution).
  - ``asr=True`` exact blockwise acoustic sum rule:
        (H_asr v)_i = sum_{j!=i, r_ij < R} H_sym_ij (v_j - v_i) + (H_coul v)_i
  - ``charge_clamp=4.0`` symmetric clamp on ``total_charge`` in extensive
    ``readout_conditioner`` to prevent OOD extrapolation on highly charged biomolecules
    (ignored when ``readout_conditioning_mode == "intensive_bounded"``).
  - Exact matrix-free analytic fixed-charge Coulomb HVP (all-pair by default, or
    truncated at ``coulomb_cutoff``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import warnings

import torch

from hip_orb.backbone_chunks import bounded_backbone_mlps


def _edge_lookup(senders: torch.Tensor, receivers: torch.Tensor, n: int):
    ordered, order = (senders.long() * n + receivers.long()).sort()

    def lookup(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if len(ordered) == 0:
            return torch.full_like(a, -1)
        q = a.long() * n + b.long()
        slot = torch.searchsorted(ordered, q).clamp_max(len(ordered) - 1)
        return torch.where(ordered[slot] == q, order[slot], -1)

    return lookup


def _undirected_radius_pairs(
    pos: torch.Tensor,
    bb_senders: torch.Tensor,
    bb_receivers: torch.Tensor,
    cutoff: float | None,
    row_block: int = 512,
):
    """Return unique undirected pairs (i < j) within cutoff (union backbone edges)."""
    if cutoff is None:
        return None, None
    n = len(pos)
    device = pos.device
    rc2 = float(cutoff) * float(cutoff)
    i_parts, j_parts = [], []
    for start in range(0, n, row_block):
        stop = min(start + row_block, n)
        diff = pos[start:stop, None, :] - pos[None, start:n, :]
        d2 = (diff * diff).sum(dim=-1)
        rows = torch.arange(start, stop, device=device)[:, None]
        cols = torch.arange(start, n, device=device)[None, :]
        mask = (cols > rows) & (d2 < rc2)
        bi, bj = mask.nonzero(as_tuple=True)
        if len(bi):
            i_parts.append((bi + start).to(torch.int32))
            j_parts.append((bj + start).to(torch.int32))
    if len(bb_senders):
        bs = torch.minimum(bb_senders, bb_receivers).to(torch.int32)
        br = torch.maximum(bb_senders, bb_receivers).to(torch.int32)
        valid = bs < br
        if valid.any():
            i_parts.append(bs[valid])
            j_parts.append(br[valid])
    if not i_parts:
        empty = torch.empty(0, device=device, dtype=torch.int32)
        return empty, empty
    keys = torch.cat(i_parts).long() * n + torch.cat(j_parts).long()
    uniq = torch.unique(keys, sorted=True)
    return (uniq // n).to(torch.int32), (uniq % n).to(torch.int32)


def _iter_undirected_chunks(n: int, i_all, j_all, chunk_pairs: int, device):
    if i_all is not None:
        total = len(i_all)
        for start in range(0, total, chunk_pairs):
            stop = min(start + chunk_pairs, total)
            yield i_all[start:stop].long(), j_all[start:stop].long()
        return
    row_start = 0
    while row_start < n - 1:
        rem = n - 1 - row_start
        rows = max(1, min(rem, int(chunk_pairs // max(rem, 1)) + 1))
        while rows > 1:
            est = rows * (2 * (n - 1 - row_start) - (rows - 1)) // 2
            if est <= chunk_pairs:
                break
            rows = max(1, rows // 2)
        row_stop = min(n - 1, row_start + rows)
        bi = torch.cat([torch.full((n - 1 - r,), r, device=device, dtype=torch.long) for r in range(row_start, row_stop)])
        bj = torch.cat([torch.arange(r + 1, n, device=device, dtype=torch.long) for r in range(row_start, row_stop)])
        for start in range(0, len(bi), chunk_pairs):
            stop = min(start + chunk_pairs, len(bi))
            yield bi[start:stop], bj[start:stop]
        row_start = row_stop


def coulomb_hvp_chunked(
    positions: torch.Tensor,
    charges: torch.Tensor,
    v64: torch.Tensor,
    constant: float,
    sigma: float | None,
    *,
    cutoff: float | None = None,
    row_block: int = 512,
) -> torch.Tensor:
    """Exact matrix-free fixed-charge Coulomb HVP in FP64 (translation-invariant)."""
    n = len(positions)
    device = positions.device
    pos64 = positions.double()
    q64 = charges.reshape(-1).double()
    out = torch.zeros((n, 3), device=device, dtype=torch.float64)
    eye3 = torch.eye(3, device=device, dtype=torch.float64)
    a_coef = None if sigma is None else (1.0 / (float(sigma) * math.sqrt(2.0)))
    rc2 = None if cutoff is None else (float(cutoff) * float(cutoff))

    for start in range(0, n, row_block):
        stop = min(start + row_block, n)
        rows = torch.arange(start, stop, device=device)[:, None]
        cols = torch.arange(start, n, device=device)[None, :]
        delta = pos64[start:stop, None, :] - pos64[None, start:n, :]
        r2 = (delta * delta).sum(dim=-1)
        mask = cols > rows
        if rc2 is not None:
            mask = mask & (r2 < rc2)
        bi, bj = mask.nonzero(as_tuple=True)
        if len(bi) == 0:
            continue
        ii = bi + start
        jj = bj + start
        dvec = delta[bi, bj]
        r = r2[bi, bj].sqrt()
        if a_coef is None:
            first = -r.pow(-2)
            second = 2.0 * r.pow(-3)
        else:
            ar = a_coef * r
            erf_ar = torch.erf(ar)
            deriv = (2.0 * a_coef / math.sqrt(math.pi)) * torch.exp(-(ar * ar))
            first = deriv / r - erf_ar / (r * r)
            second = -2.0 * a_coef * a_coef * deriv - 2.0 * deriv / (r * r) + 2.0 * erf_ar / r.pow(3)
        unit = dvec / r[:, None]
        outer = unit[:, :, None] * unit[:, None, :]
        scale = float(constant) * q64[ii] * q64[jj]
        c_ij = -((second - first / r)[:, None, None] * outer + (first / r)[:, None, None] * eye3) * scale[:, None, None]
        dv = v64[jj] - v64[ii]
        msg = torch.bmm(c_ij, dv[:, :, None]).squeeze(-1)
        out.index_add_(0, ii, msg)
        out.index_add_(0, jj, -msg)
    return out


def _check_model(model, graph):
    if model.training or torch.is_grad_enabled():
        raise ValueError("Chunked HIP-Orb HVP supports frozen eval inference only")
    if len(graph.n_node) != 1:
        raise ValueError("Chunked HIP-Orb HVP requires a single molecule per call")
    if not getattr(graph, "_hip_known_molecular", False) and bool(graph.system_features["pbc"].any()):
        raise NotImplementedError("HIP-Orb analytical Coulomb supports nonperiodic molecules only")
    head = model.head
    if getattr(head, "config", {}).get("head_type") not in ("cartesian_tensor_o3", "hip_orb"):
        raise ValueError("Chunked HIP-Orb HVP requires a HIPOrb model")

def _undirected_strict_radius_pairs(
    pos: torch.Tensor,
    cutoff: float,
    row_block: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unique undirected pairs (i < j) strictly within cutoff in O(N) memory."""
    n = len(pos)
    if n >= 1024:
        from hip_orb.large.pme import cell_list_radius_pairs

        return cell_list_radius_pairs(pos, cutoff)
    device = pos.device
    rc2 = float(cutoff) * float(cutoff)
    i_parts, j_parts = [], []
    for start in range(0, n, row_block):
        stop = min(start + row_block, n)
        diff = pos[start:stop, None, :] - pos[None, start:n, :]
        d2 = (diff * diff).sum(dim=-1)
        rows = torch.arange(start, stop, device=device)[:, None]
        cols = torch.arange(start, n, device=device)[None, :]
        mask = (cols > rows) & (d2 < rc2)
        bi, bj = mask.nonzero(as_tuple=True)
        if len(bi):
            i_parts.append((bi + start).to(torch.int32))
            j_parts.append((bj + start).to(torch.int32))
    if not i_parts:
        empty = torch.empty(0, device=device, dtype=torch.int32)
        return empty, empty
    return torch.cat(i_parts), torch.cat(j_parts)


def _electrostatics_chunked(
    positions: torch.Tensor,
    charges: torch.Tensor,
    constant: float,
    row_block: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-blocked exact centered potential phi_c and electric field E_i in O(N * row_block) memory."""
    n = len(positions)
    device = positions.device
    dtype = positions.dtype
    phi = torch.zeros(n, device=device, dtype=dtype)
    efield = torch.zeros((n, 3), device=device, dtype=dtype)
    k = float(constant)
    for start in range(0, n, row_block):
        stop = min(start + row_block, n)
        rows = torch.arange(start, stop, device=device)[:, None]
        cols = torch.arange(start, n, device=device)[None, :]
        delta = positions[start:stop, None, :] - positions[None, start:n, :]
        r2 = (delta * delta).sum(dim=-1)
        bi, bj = (cols > rows).nonzero(as_tuple=True)
        if len(bi) == 0:
            continue
        ii = bi + start
        jj = bj + start
        dvec = delta[bi, bj]
        r = r2[bi, bj].sqrt().clamp_min(1e-8)
        inv_r = 1.0 / r
        inv_r3 = inv_r * inv_r * inv_r
        qi = charges[ii]
        qj = charges[jj]
        phi.index_add_(0, ii, k * qj * inv_r)
        phi.index_add_(0, jj, k * qi * inv_r)
        efield.index_add_(0, ii, (k * qj * inv_r3)[:, None] * dvec)
        efield.index_add_(0, jj, -(k * qi * inv_r3)[:, None] * dvec)
    phi_centered = phi - phi.mean()
    return phi_centered, efield


def _charge_flux_hvp_chunked(
    positions: torch.Tensor,
    charges: torch.Tensor,
    v64: torch.Tensor,
    cf_src: torch.Tensor,
    cf_dst: torch.Tensor,
    cf_vec: torch.Tensor,
    constant: float,
    row_block: int = 512,
) -> torch.Tensor:
    """Exact matrix-free polarizable Coulomb HVP: (J^T (K_coul J + G_phi) + G_phi^T J) v in O(N) memory."""
    n = len(positions)
    device = positions.device
    if cf_src.numel() == 0 or n <= 1:
        return torch.zeros((n, 3), device=device, dtype=torch.float64)

    pos64 = positions.double()
    q64 = charges.reshape(-1).double()
    gv64 = cf_vec.double()
    k = float(constant)

    # Step A: dq = J_tilde @ v in R^N
    dq_raw = torch.zeros(n, device=device, dtype=torch.float64)
    dv_edge = v64[cf_dst] - v64[cf_src]
    dq_raw.index_add_(0, cf_src, (gv64 * dv_edge).sum(dim=-1))
    dq = dq_raw - dq_raw.mean()

    # Step B & D in one row-blocked pass: psi = K_coul @ dq + G_phi @ v, and hv_G = G_phi^T @ dq
    psi = torch.zeros(n, device=device, dtype=torch.float64)
    hv_pol = torch.zeros((n, 3), device=device, dtype=torch.float64)
    for start in range(0, n, row_block):
        stop = min(start + row_block, n)
        rows = torch.arange(start, stop, device=device)[:, None]
        cols = torch.arange(start, n, device=device)[None, :]
        delta = pos64[start:stop, None, :] - pos64[None, start:n, :]
        r2 = (delta * delta).sum(dim=-1)
        bi, bj = (cols > rows).nonzero(as_tuple=True)
        if len(bi) == 0:
            continue
        ii = bi + start
        jj = bj + start
        dvec = delta[bi, bj]
        r = r2[bi, bj].sqrt().clamp_min(1e-8)
        inv_r = 1.0 / r
        inv_r3 = inv_r * inv_r * inv_r
        u_vec = (k * inv_r3)[:, None] * dvec  # k * (x_i - x_j) / r^3

        # K_coul @ dq
        psi.index_add_(0, ii, k * dq[jj] * inv_r)
        psi.index_add_(0, jj, k * dq[ii] * inv_r)

        # G_phi @ v
        dv_dot = (u_vec * (v64[jj] - v64[ii])).sum(dim=-1)
        psi.index_add_(0, ii, q64[jj] * dv_dot)
        psi.index_add_(0, jj, q64[ii] * dv_dot)

        # G_phi^T @ dq
        w_pair = (dq[ii] * q64[jj] + dq[jj] * q64[ii])[:, None] * u_vec
        hv_pol.index_add_(0, jj, w_pair)
        hv_pol.index_add_(0, ii, -w_pair)

    # Step C: J_tilde^T @ psi
    psi_c = psi - psi.mean()
    msg_j = psi_c[cf_src, None] * gv64
    hv_pol.index_add_(0, cf_dst, msg_j)
    hv_pol.index_add_(0, cf_src, -msg_j)
    return hv_pol



def build_molecular_graph_tensors(
    positions: torch.Tensor,
    numbers: torch.Tensor,
    *,
    charge: float = 0.0,
    spin: float = 1.0,
    radius: float = 6.0,
    max_num_neighbors: int = 120,
    device: torch.device | str | None = None,
):
    """Pure-PyTorch O(N) non-periodic molecular `AtomGraphs` builder (`0` ASE/NumPy/SciPy imports).

    Bypasses `nvalchemiops.neighbor_list`'s `det(cell) != 0` failure on non-PBC macromolecules (`N > 2048`)
    using `cell_list_radius_pairs`, exact per-sender `max_num_neighbors` truncation, and canonical `(s, r)` sort.
    """
    from torch.nn import functional as F
    from orb_models.common.atoms.batch.graph_batch import AtomGraphs
    from hip_orb.large.pme import cell_list_radius_pairs

    dev = torch.device(device) if device is not None else torch.as_tensor(positions).device
    pos = torch.as_tensor(positions, device=dev, dtype=torch.float32).reshape(-1, 3).contiguous()
    z = torch.as_tensor(numbers, device=dev, dtype=torch.long).reshape(-1).contiguous()
    n = int(pos.shape[0])
    rad = float(radius)
    max_nn = int(max_num_neighbors)

    ui, uj = cell_list_radius_pairs(pos, rad)
    if ui.numel() > 0:
        bi = ui.long()
        bj = uj.long()
        raw_s = torch.cat((bi, bj), dim=0)
        raw_r = torch.cat((bj, bi), dim=0)
        if max_nn > 0 and n > max_nn + 1:
            deg = torch.zeros(n, device=dev, dtype=torch.int32)
            deg.scatter_add_(0, raw_s, torch.ones_like(raw_s, dtype=torch.int32))
            if bool((deg > max_nn).any()):
                raw_d = (pos.index_select(0, raw_r) - pos.index_select(0, raw_s)).norm(dim=-1)
                m_dir = int(raw_s.numel())
                d_bits = raw_d.float().clamp_min(0.0).view(torch.int32).to(torch.int64)
                key_sd = (raw_s.to(torch.int64) << 32) | d_bits
                order_sd = torch.argsort(key_sd, stable=True)
                s_sd = raw_s.index_select(0, order_sd)
                idx_sd = torch.arange(m_dir, device=dev, dtype=torch.int64)
                is_first = torch.cat((idx_sd.new_ones(1, dtype=torch.bool), s_sd[1:] != s_sd[:-1]), dim=0)
                grp_start = torch.cummax(torch.where(is_first, idx_sd, idx_sd.new_zeros(1)), dim=0).values
                kept = order_sd.masked_select((idx_sd - grp_start) < max_nn)
                raw_s = raw_s.index_select(0, kept)
                raw_r = raw_r.index_select(0, kept)
        perm = torch.argsort(raw_s * n + raw_r, stable=True)
        senders = raw_s.index_select(0, perm)
        receivers = raw_r.index_select(0, perm)
    else:
        senders = torch.empty(0, device=dev, dtype=torch.long)
        receivers = torch.empty(0, device=dev, dtype=torch.long)

    e_cnt = int(senders.numel())
    vecs = pos.index_select(0, receivers) - pos.index_select(0, senders) if e_cnt > 0 else pos.new_empty((0, 3))

    g = AtomGraphs(
        senders=senders,
        receivers=receivers,
        n_node=torch.tensor([n], device=dev, dtype=torch.long),
        n_edge=torch.tensor([e_cnt], device=dev, dtype=torch.long),
        node_features={
            "positions": pos,
            "atomic_numbers": z,
            "atomic_numbers_embedding": F.one_hot(z.clamp(0, 117), num_classes=118).to(torch.float32),
            "atom_identity": torch.arange(n, device=dev, dtype=torch.long),
        },
        edge_features={
            "vectors": vecs,
            "unit_shifts": torch.zeros((e_cnt, 3), device=dev, dtype=torch.float32),
        },
        system_features={
            "cell": torch.zeros((1, 3, 3), device=dev, dtype=torch.float32),
            "pbc": torch.zeros((1, 3), device=dev, dtype=torch.bool),
            "total_charge": torch.tensor([float(charge)], device=dev, dtype=torch.float32),
            "spin_multiplicity": torch.tensor([float(spin)], device=dev, dtype=torch.float32),
        },
        node_targets={},
        edge_targets={},
        system_targets={},
        fix_atoms=None,
        tags=None,
        radius=rad,
        max_num_neighbors=torch.tensor([max_nn], device=dev, dtype=torch.long),
        system_id=None,
    )
    g._hip_known_molecular = True
    return g


def build_large_molecular_graph(model, atoms, device=None):
    """Linear-scaling O(N) non-periodic molecular `AtomGraphs` builder for macromolecules (`1k..200k+` atoms)."""
    pbc = getattr(atoms, "pbc", None)
    if pbc is not None and any(bool(x) for x in pbc):
        from hip_orb.graphs import canonical_message_graph, refresh_message_vectors

        dev_m = torch.device(device) if device is not None else next(model.head.parameters()).device
        return refresh_message_vectors(
            canonical_message_graph(model.adapter.from_ase_atoms_list([atoms], device=dev_m))
        )

    dev = torch.device(device) if device is not None else next(model.head.parameters()).device
    radius = float(getattr(model.adapter, "radius", 6.0) or 6.0)
    max_nn = int(getattr(model.adapter, "max_num_neighbors", 120) or 120)
    info = getattr(atoms, "info", {}) or {}
    q_val = float(info.get("charge", 0.0))
    s_val = float(info.get("spin", info.get("mult", 1.0)))
    return build_molecular_graph_tensors(
        torch.as_tensor(atoms.positions, device=dev, dtype=torch.float32),
        torch.as_tensor(atoms.numbers, device=dev, dtype=torch.long),
        charge=q_val,
        spin=s_val,
        radius=radius,
        max_num_neighbors=max_nn,
        device=dev,
    )


@torch.no_grad()

def predict_cartesian_hvp(
    model,
    graph,
    direction,
    *,
    coulomb_cutoff: float | None = None,
    include_coulomb: bool = True,
    chunk_pairs: int = 65536,
    backbone_chunk_rows: int = 65536,
    pme_threshold: int = 4096,
    return_diagnostics: bool = False,
):
    """Matrix-free O(N + chunk_pairs) HVP for CartesianTensorHIPOrb using fused CSR Triton kernels.

    Automatically accelerates backbone, banded <7 A message passing, and chunked <12 A Readout V2
    with multi-architecture (`sm80` / `sm89` / `sm90`) fused Tensor-Core kernels (`rescaled`,
    `fp16_accurate`, `fp16_ozaki2`, or `fp8_ozaki3`) whenever `model.enable_fast_inference(...)`
    is active! Supports both single probe `(N, 3)` / `(3N,)` and multi-probe `(K, N, 3)` / `(K, 3N)`.
    """
    from hip_orb.kernels.cartesian import build_bidirectional_csr
    from hip_orb.model import poly_envelope
    from hip_orb.physics.zbl import zbl_pair_blocks

    if not hasattr(graph, "node_features") and hasattr(graph, "positions"):
        dev_m = next(model.head.parameters()).device
        graph = build_large_molecular_graph(model, graph, device=dev_m)

    _check_model(model, graph)
    head = model.head
    pos = graph.node_features["positions"].detach()
    numbers = graph.node_features["atomic_numbers"].detach().long()
    n = len(pos)
    device = pos.device
    dtype = pos.dtype

    dir_t = torch.as_tensor(direction, device=device, dtype=torch.float64)
    multi_probe = (dir_t.ndim == 3) or (dir_t.ndim == 2 and dir_t.shape != (n, 3) and dir_t.shape[1] == 3 * n)
    if multi_probe:
        k_probes = int(dir_t.shape[0])
        v64_multi = dir_t.reshape(k_probes, n, 3)  # (K, N, 3)
        v64_n3k = v64_multi.permute(1, 2, 0).contiguous()  # (N, 3, K)
        v64 = v64_multi[0]
    else:
        k_probes = 1
        v64 = dir_t.reshape(n, 3)
        v64_multi = v64.unsqueeze(0)
        v64_n3k = v64.unsqueeze(-1)

    fast_pred = getattr(model, "_fast_predictor", None)
    use_fast = fast_pred is not None
    tc = graph.system_features.get("total_charge")
    sm = graph.system_features.get("spin_multiplicity")
    q_sys = tc.to(device=device, dtype=torch.float32).reshape(1) if tc is not None else torch.zeros(1, device=device, dtype=torch.float32)
    s_sys = sm.to(device=device, dtype=torch.float32).reshape(1) if sm is not None else torch.ones(1, device=device, dtype=torch.float32)
    sizes_gpu = torch.tensor([n], device=device, dtype=torch.long)
    node_owner = torch.zeros(n, device=device, dtype=torch.long)

    if use_fast:
        from hip_orb.fast.head import _fast_equiv_rms_norm
        from hip_orb.fast.ops import (
            csr_mp_infer_op,
            factored_head_gate_l0_silu_op,
            undir_pair_block_v2_infer_op,
            undir_pair_inv_v2_norm_infer_op,
        )
        from hip_orb.kernels.gemm import (
            _eval_packed_equiv_linear,
            _eval_tc_linear,
            get_gpu_arch,
        )

        bb_vecs = (
            pos.index_select(0, graph.receivers) - pos.index_select(0, graph.senders)
            if graph.senders.numel() > 0
            else pos.new_empty((0, 3))
        )
        captured, edges_final, charges, e_atom = fast_pred.backbone.forward_core(
            numbers,
            graph.senders,
            graph.receivers,
            bb_vecs,
            node_owner,
            sizes_gpu,
            q_sys,
            s_sys,
            allow_chunk=True,
        )
        constant = float(fast_pred.backbone.coulomb_constant)
        sigma = fast_pred.backbone.coulomb_sigma
    else:
        k_layers = head.num_orb_layers
        captured = []
        hooks = [
            layer.register_forward_hook(lambda mod, inp, res: captured.append(res[0].detach()))
            for layer in model.base.model.gnn_stacks[-k_layers:]
        ]
        try:
            if n > 2000:
                with bounded_backbone_mlps(model.base.model, rows=backbone_chunk_rows):
                    out = model.base.model(graph)
            else:
                out = model.base.model(graph)
            nodes_final = out["node_features"].detach()
            edges_final = out["edge_features"].detach()
            q_lat = model.base.heads["latent_charges"](nodes_final, graph)
            ehead = model.base.heads[model.base.energy_name]
            e_atom = ehead.normalizer.inverse(
                ehead.mlp(torch.cat((nodes_final, q_lat), dim=-1)).squeeze(-1)
            ).detach()
            charges = q_lat.reshape(-1).detach()
            del out, q_lat
        finally:
            for hk in hooks:
                hk.remove()
        coulomb = model.base.coulomb_module
        constant = float(coulomb.coulomb_constant)
        sigma = coulomb.direct_coulomb_erf_damping_sigma

    if getattr(model, "pure_geometry_only", False):
        captured = [torch.zeros_like(x) for x in captured]
        edges_final = torch.zeros_like(edges_final)
        charges = torch.zeros_like(charges)
        e_atom = torch.zeros_like(e_atom)

    if n >= pme_threshold:
        from hip_orb.large.pme import pme_electrostatics

        phi_c, efield = pme_electrostatics(pos, charges, constant)
    else:
        phi_c, efield = _electrostatics_chunked(pos, charges, constant)

    if use_fast:
        hi_fast = fast_pred.head_infer
        h, z_emb, phi_scaled = hi_fast._init_node_state(
            numbers, captured, charges, e_atom, phi_c, efield, node_owner, sizes_gpu, q_sys, s_sys
        )
        gated_edges = edges_final.float() * head.orb_edge_gate.float()
        bb_proj = _eval_tc_linear(gated_edges, hi_fast.orb_edge_proj_pack)
    else:
        phi_scaled = phi_c * 0.1
        efield_scaled = efield * 0.1
        efield_norm = efield_scaled.norm(dim=-1, keepdim=True)
        nat_f = float(max(n, 1))
        q_tot_val = (tc.to(device=device, dtype=dtype).reshape(-1)[0] / nat_f) if tc is not None else pos.new_zeros(())
        s_tot_val = ((sm.to(device=device, dtype=dtype).reshape(-1)[0] - 1.0) / nat_f) if sm is not None else pos.new_zeros(())

        z_emb = head.atom_emb(numbers)
        normed_orb = [
            norm(x * head.orb_node_gates[li].to(x.dtype))
            for li, (norm, x) in enumerate(zip(head.orb_node_norms, captured, strict=True))
        ]
        per_atom_e = e_atom.reshape(-1, 1) * 0.1
        scalar_in = torch.cat(
            (
                z_emb,
                *normed_orb,
                charges[:, None],
                per_atom_e,
                phi_scaled[:, None],
                efield_norm,
                q_tot_val.expand(n, 1),
                s_tot_val.expand(n, 1),
            ),
            dim=-1,
        )
        h0_init, ep_scale, e2_scale = head.node_init_mlp(scalar_in).chunk(3, dim=-1)
        ee = efield_scaled[:, :, None] * efield_scaled[:, None, :]
        ee_tr = (efield_scaled.square().sum(dim=-1) * (1.0 / 3.0))[:, None, None]
        eye3 = torch.eye(3, device=device, dtype=dtype)[None]
        ee_trless = (ee - ee_tr * eye3).reshape(n, 9)
        x_init = ee_trless[:, :, None] * e2_scale[:, None, :]
        x0 = x_init[:, 0:1, :] + h0_init[:, None, :]
        x4 = x_init[:, 4:5, :] + h0_init[:, None, :]
        x8 = x_init[:, 8:9, :] + h0_init[:, None, :]
        p_init = efield_scaled[:, :, None] * ep_scale[:, None, :]
        h = torch.cat((x0, x_init[:, 1:4, :], x4, x_init[:, 5:8, :], x8, p_init), dim=1)

        gated_edges = edges_final * head.orb_edge_gate.to(edges_final.dtype)
        bb_proj = head.orb_edge_proj(head.orb_edge_norm(gated_edges))

    bb_lookup = _edge_lookup(graph.senders, graph.receivers, n)
    bb_padded = (
        torch.cat((bb_proj, bb_proj.new_zeros((1, bb_proj.shape[-1]))), dim=0)
        if bb_proj.shape[0] > 0
        else None
    )
    bb_len = len(bb_proj)

    def lookup_bb(a_idx: torch.Tensor, b_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if bb_padded is None or a_idx.numel() == 0:
            return bb_proj.new_zeros((len(a_idx), 64)), torch.zeros(len(a_idx), device=device, dtype=bb_proj.dtype)
        slot = bb_lookup(a_idx, b_idx)
        found = slot >= 0
        val = bb_padded[torch.where(found, slot, bb_len)]
        return val, found.to(bb_proj.dtype)

    def build_common_scalars(s_idx: torch.Tensor, d_idx: torch.Tensor) -> torch.Tensor:
        e_fwd, pres_fwd = lookup_bb(s_idx, d_idx)
        e_rev, pres_rev = lookup_bb(d_idx, s_idx)
        return torch.cat(
            (
                z_emb[s_idx],
                z_emb[d_idx],
                0.5 * (e_fwd + e_rev),
                0.5 * (e_fwd - e_rev),
                charges[s_idx, None],
                charges[d_idx, None],
                (charges[s_idx] * charges[d_idx])[:, None],
                (phi_scaled[s_idx] - phi_scaled[d_idx])[:, None],
                torch.maximum(pres_fwd, pres_rev)[:, None],
            ),
            dim=-1,
        )

    # Message passing on < 7.0 A graph using zero-atomic CSR Triton kernel (true O(N + band) memory!)
    msg_i, msg_j = _undirected_strict_radius_pairs(pos, head.msg_cutoff)
    num_msg_dir = 2 * len(msg_i)
    if num_msg_dir > 262144:
        import triton
        from hip_orb.kernels.cartesian import _csr_mp_fwd_kernel

        mi = msg_i.long()
        mj = msg_j.long()
        dm = pos[mj] - pos[mi]
        rm = dm.norm(dim=-1)
        um = dm / rm.clamp_min(1e-8).unsqueeze(-1)
        raw_src = torch.cat((mi, mj), dim=0)
        raw_dst = torch.cat((mj, mi), dim=0)
        raw_r = torch.cat((rm, rm), dim=0)
        raw_u = torch.cat((um, -um), dim=0)
        del mi, mj, dm, rm, um

        dst_order = torch.argsort(raw_dst.to(torch.int32), stable=True)
        m_src_s = raw_src[dst_order].contiguous()
        m_dst_s = raw_dst[dst_order].contiguous()
        m_r_s = raw_r[dst_order].contiguous()
        m_u_s = raw_u[dst_order].contiguous()
        del raw_src, raw_dst, raw_r, raw_u, dst_order

        dst_counts = torch.bincount(m_dst_s.to(torch.int32), minlength=n).to(torch.int32)
        dst_ptr_all = torch.zeros(n + 1, device=device, dtype=torch.int32)
        torch.cumsum(dst_counts, dim=0, out=dst_ptr_all[1:])
        m_env_s = poly_envelope(m_r_s, head.msg_cutoff)

        node_band = 1536
        if use_fast:
            hi_fast = fast_pred.head_infer
            c_blk_w = hi_fast.channels
            empty_act = m_src_s.new_empty((0,), dtype=torch.int32)
            ffn_fn = getattr(hi_fast, "_compiled_node_ffn_dyn", None) or hi_fast._run_node_ffn
            arch = get_gpu_arch(device) if device.type == "cuda" else "sm80"
            bc_mp = 128 if c_blk_w >= 128 else 64
            wp_mp = 4 if bc_mp == 128 else 2
            st_mp = 2 if arch == "sm89" else 3
            nc_mp = triton.cdiv(c_blk_w, bc_mp)
            for bp in hi_fast.block_packs:
                hn, s_n, _, _, _ = _fast_equiv_rms_norm(
                    h, bp["norm_g0"], bp["norm_g1"], bp["norm_g2"], bp["norm_gp"], bp["norm_eps"], out_dtype=torch.float32
                )
                sd = _eval_packed_equiv_linear(hn, bp["sd_w"])
                u_node = sd[:, :, :c_blk_w].contiguous()
                v_node = sd[:, :, c_blk_w:].contiguous()
                tr32 = s_n.squeeze(1)
                s_tr = tr32.square().sum(dim=-1)
                tr_proj = _eval_tc_linear(tr32, bp["w_tr_both"])
                p_src = tr_proj[:, : 3 * c_blk_w]
                p_dst = tr_proj[:, 3 * c_blk_w :]
                agg = torch.zeros_like(u_node)
                for d0 in range(0, n, node_band):
                    d1 = min(d0 + node_band, n)
                    e0 = int(dst_ptr_all[d0].item())
                    e1 = int(dst_ptr_all[d1].item())
                    m_b = e1 - e0
                    if m_b <= 0:
                        continue
                    sb = m_src_s[e0:e1]
                    db = m_dst_s[e0:e1]
                    cond_b = torch.cat((head.msg_radial(m_r_s[e0:e1]), build_common_scalars(sb, db)), dim=-1).float()
                    s_ec_b = cond_b.square().sum(dim=-1)
                    ec_sub = _eval_tc_linear(cond_b, bp["ec_pack"])
                    g_mid = factored_head_gate_l0_silu_op(
                        ec_sub, s_ec_b, p_src, p_dst, s_tr, bp["gate_b0"],
                        sb, db, empty_act, hi_fast.gate_inv_dim, bp["gate_eps"],
                    )
                    sc = (m_env_s[e0:e1].float() * bp["inv_sqrt_deg"])[:, None, None]
                    gates_b = (_eval_tc_linear(g_mid, bp["gate_w1"]).reshape(m_b, 8, c_blk_w) * sc).contiguous()
                    del cond_b, s_ec_b, ec_sub, g_mid

                    ptr_b = (dst_ptr_all[d0 : d1 + 1] - e0).contiguous()
                    eid_b = torch.arange(m_b, device=device, dtype=torch.int32)
                    src32_b = sb.to(torch.int32).contiguous()
                    agg_b = torch.zeros((d1 - d0, 12, c_blk_w), device=device, dtype=u_node.dtype)
                    if device.type == "cuda":
                        _csr_mp_fwd_kernel[((d1 - d0) * nc_mp,)](
                            u_node,
                            v_node[d0:d1].contiguous(),
                            gates_b,
                            m_u_s[e0:e1].contiguous(),
                            ptr_b,
                            eid_b,
                            src32_b,
                            agg_b,
                            C=c_blk_w,
                            BLOCK_C=bc_mp,
                            C_FAST=True,
                            NC_BLOCKS=nc_mp,
                            num_warps=wp_mp,
                            num_stages=st_mp,
                        )
                    else:
                        agg_b = csr_mp_infer_op(
                            u_node, v_node[d0:d1], gates_b, m_u_s[e0:e1],
                            sb, db - d0, ptr_b, eid_b, src32_b,
                        )
                    agg[d0:d1] = agg_b
                    del gates_b, agg_b, ptr_b, eid_b, src32_b
                h = _eval_packed_equiv_linear(agg, bp["agg_w"], residual=h)
                h = ffn_fn(h, bp)
                del hn, sd, u_node, v_node, tr32, s_tr, tr_proj, p_src, p_dst, agg
        else:
            for block in head.blocks:
                c_blk_w = block.channels
                hn = block.norm(h).contiguous()
                u_node = block.src_lin(hn).contiguous()
                v_node = block.dst_lin(hn).contiguous()
                tr_node = (hn[:, 0, :] + hn[:, 4, :] + hn[:, 8, :]) * (1.0 / 3.0)
                agg = torch.zeros_like(u_node)
                for d0 in range(0, n, node_band):
                    d1 = min(d0 + node_band, n)
                    e0 = int(dst_ptr_all[d0].item())
                    e1 = int(dst_ptr_all[d1].item())
                    m_b = e1 - e0
                    if m_b <= 0:
                        continue
                    sb = m_src_s[e0:e1]
                    db = m_dst_s[e0:e1]
                    cond_b = torch.cat((head.msg_radial(m_r_s[e0:e1]), build_common_scalars(sb, db)), dim=-1)
                    g_in = torch.cat((cond_b, tr_node[sb], tr_node[db]), dim=-1)
                    sc = (m_env_s[e0:e1] * block.inv_sqrt_deg)[:, None, None].to(h.dtype)
                    gates_b = (block.edge_mlp(g_in).reshape(m_b, 8, c_blk_w) * sc).contiguous()
                    del cond_b, g_in

                    ptr_b = (dst_ptr_all[d0 : d1 + 1] - e0).contiguous()
                    eid_b = torch.arange(m_b, device=device, dtype=torch.int32)
                    src32_b = sb.to(torch.int32).contiguous()
                    agg_b = torch.zeros((d1 - d0, 12, c_blk_w), device=device, dtype=u_node.dtype)
                    _csr_mp_fwd_kernel[(d1 - d0, triton.cdiv(c_blk_w, 64))](
                        u_node,
                        v_node[d0:d1].contiguous(),
                        gates_b,
                        m_u_s[e0:e1].contiguous(),
                        ptr_b,
                        eid_b,
                        src32_b,
                        agg_b,
                        C=c_blk_w,
                        BLOCK_C=64,
                        num_warps=2,
                    )
                    agg[d0:d1] = agg_b
                    del gates_b, agg_b, ptr_b, eid_b, src32_b
                h = block.ffn(h + block.agg_lin(agg))
                del hn, u_node, v_node, tr_node, agg
        del m_src_s, m_dst_s, m_r_s, m_u_s, m_env_s, dst_ptr_all, dst_counts
    elif use_fast:
        from hip_orb.fast.ops import build_dst_csr_inference

        hi_fast = fast_pred.head_infer
        if len(msg_i) > 0:
            mi = msg_i.long()
            mj = msg_j.long()
            dm = pos[mj] - pos[mi]
            rm = dm.norm(dim=-1)
            um = dm / rm.clamp_min(1e-8).unsqueeze(-1)
            m_src = torch.cat((mi, mj), dim=0)
            m_dst = torch.cat((mj, mi), dim=0)
            m_r = torch.cat((rm, rm), dim=0)
            m_u = torch.cat((um, -um), dim=0)
            m_env = poly_envelope(m_r, head.msg_cutoff)
            m_cond = torch.cat((head.msg_radial(m_r), build_common_scalars(m_src, m_dst)), dim=-1)
            dst_ptr, dst_eid, dst_src = build_dst_csr_inference(m_src, m_dst, n)
        else:
            m_src = m_dst = torch.empty(0, device=device, dtype=torch.long)
            m_u = torch.empty((0, 3), device=device, dtype=torch.float32)
            m_cond = torch.empty((0, hi_fast.msg_cond_dim), device=device, dtype=torch.float32)
            m_env = torch.empty(0, device=device, dtype=torch.float32)
            dst_ptr = torch.zeros(n + 1, device=device, dtype=torch.int32)
            dst_eid = dst_src = torch.empty(0, device=device, dtype=torch.int32)
        h = hi_fast._run_message_blocks(
            h, m_src, m_dst, m_u, m_cond, m_env, dst_ptr, dst_eid, dst_src, allow_chunk=True
        )
        del m_src, m_dst, m_u, m_cond, m_env, dst_ptr, dst_eid, dst_src
    else:
        if len(msg_i) > 0:
            mi = msg_i.long()
            mj = msg_j.long()
            dm = pos[mj] - pos[mi]
            rm = dm.norm(dim=-1)
            um = dm / rm.clamp_min(1e-8).unsqueeze(-1)
            m_src = torch.cat((mi, mj), dim=0)
            m_dst = torch.cat((mj, mi), dim=0)
            m_r = torch.cat((rm, rm), dim=0)
            m_u = torch.cat((um, -um), dim=0)
            m_env = poly_envelope(m_r, head.msg_cutoff)
            m_cond = torch.cat((head.msg_radial(m_r), build_common_scalars(m_src, m_dst)), dim=-1)
            msg_csr = build_bidirectional_csr(m_src, m_dst, n)
        else:
            m_src = m_dst = torch.empty(0, device=device, dtype=torch.long)
            m_u = torch.empty((0, 3), device=device, dtype=dtype)
            m_cond = torch.empty((0, head.msg_radial.out_dim + 261), device=device, dtype=dtype)
            m_env = torch.empty(0, device=device, dtype=dtype)
            msg_csr = build_bidirectional_csr(m_src, m_dst, n)

        for block in head.blocks:
            h = block(h, m_src, m_dst, m_u, m_cond, m_env, msg_csr)
        del m_src, m_dst, m_u, m_cond, m_env, msg_csr

    # Chunked < 12 A pair readout via fused Triton kernels
    pair_i, pair_j = _undirected_strict_radius_pairs(pos, head.readout_cutoff)
    num_pairs = int(len(pair_i))
    pr = head.pair_readout
    if use_fast:
        hi_fast = fast_pred.head_infer
        hn_ro, _, _, _, _ = _fast_equiv_rms_norm(h, *hi_fast.ro_norm, out_dtype=torch.float32)
        hp = _eval_packed_equiv_linear(hn_ro, hi_fast.ro_lin_w)
    else:
        hp = pr.read_lin(pr.norm(h))
    star_cutoff = max(head.msg_cutoff, head.charge_flux_cutoff)
    dummy_csr = build_bidirectional_csr(
        torch.empty(0, device=device, dtype=torch.long),
        torch.empty(0, device=device, dtype=torch.long),
        n,
    )

    hv_off_n3k = torch.zeros((n, 3, k_probes), device=device, dtype=torch.float64)
    row_sum64 = torch.zeros((n, 3, 3), device=device, dtype=torch.float64)
    cf_src_parts: list[torch.Tensor] = []
    cf_dst_parts: list[torch.Tensor] = []
    cf_vec_parts: list[torch.Tensor] = []
    eye_f32 = torch.eye(3, device=device, dtype=torch.float32)[None]
    empty_act_ro = pair_i.new_empty((0,), dtype=torch.int32)

    for start in range(0, num_pairs, chunk_pairs):
        stop = min(start + chunk_pairs, num_pairs)
        ci = pair_i[start:stop].long()
        cj = pair_j[start:stop].long()
        d_ij = pos[cj] - pos[ci]
        r_ij = d_ij.norm(dim=-1)
        u_ij = d_ij / r_ij.clamp_min(1e-8).unsqueeze(-1)

        e_ij, pres_ij = lookup_bb(ci, cj)
        e_ji, pres_ji = lookup_bb(cj, ci)
        cond_even = torch.cat(
            (
                head.read_radial(r_ij),
                0.5 * (z_emb[ci] + z_emb[cj]),
                0.5 * (e_ij + e_ji),
                0.5 * (charges[ci] + charges[cj])[:, None],
                (charges[ci] * charges[cj])[:, None],
                torch.maximum(pres_ij, pres_ji)[:, None],
            ),
            dim=-1,
        )
        cond_odd = torch.cat(
            (
                0.5 * (z_emb[ci] - z_emb[cj]),
                0.5 * (e_ij - e_ji),
                0.5 * (charges[ci] - charges[cj])[:, None],
                (phi_scaled[ci] - phi_scaled[cj])[:, None],
            ),
            dim=-1,
        )
        if use_fast:
            hi_fast = fast_pred.head_infer
            inv_e, inv_o = undir_pair_inv_v2_norm_infer_op(
                hp, ci, cj, u_ij, empty_act_ro, hi_fast.ro_even_eps, hi_fast.ro_odd_eps
            )
            pair_mlps_fn = getattr(hi_fast, "_compiled_pair_mlps_dyn", None) or hi_fast._eval_pair_mlps_fast
            direct, w_sym, w_asym, z_ij, z_ji = pair_mlps_fn(
                inv_e, inv_o, cond_even.float(), cond_odd.float()
            )
            b_undir = undir_pair_block_v2_infer_op(hp, w_sym, w_asym, ci, cj, u_ij) * hi_fast.b_scale
            u32 = u_ij.float()
            e2 = u32[:, :, None] * u32[:, None, :] - (1.0 / 3.0) * eye_f32
            b_undir = b_undir + direct[:, 0, None, None] * eye_f32 + direct[:, 1, None, None] * e2
            cf_data = None
            if hi_fast.use_charge_flux and hi_fast.has_ro_cf:
                cf_sub = torch.nonzero(r_ij < head.charge_flux_cutoff, as_tuple=False).reshape(-1)
                if cf_sub.numel() > 0:
                    cf_data = hi_fast._eval_cf_from_z(
                        hp,
                        z_ij.index_select(0, cf_sub),
                        z_ji.index_select(0, cf_sub),
                        ci.index_select(0, cf_sub),
                        cj.index_select(0, cf_sub),
                        r_ij.index_select(0, cf_sub),
                        u_ij.index_select(0, cf_sub),
                    )
        else:
            b_undir, cf_data = pr.forward_projected_undirected(
                hp,
                ci,
                cj,
                r_ij,
                u_ij,
                cond_even,
                cond_odd,
                dummy_csr,
                cf_cutoff=head.charge_flux_cutoff,
                n_atoms=n,
            )

        w_phys_u = (1.0 / (1.0 + (r_ij / head.decay_scale).pow(3))) * poly_envelope(
            r_ij, head.readout_cutoff
        )
        blk64 = (b_undir * w_phys_u[:, None, None]).double()
        blk64_t = blk64.transpose(-1, -2)
        hv_off_n3k.index_add_(0, ci, torch.bmm(blk64, v64_n3k[cj]))
        hv_off_n3k.index_add_(0, cj, torch.bmm(blk64_t, v64_n3k[ci]))
        row_sum64.index_add_(0, ci, blk64)
        row_sum64.index_add_(0, cj, blk64_t)
        if head.use_charge_flux and cf_data is not None:
            cf_src_parts.append(cf_data[0])
            cf_dst_parts.append(cf_data[1])
            cf_vec_parts.append(cf_data[2])

    diag64 = -0.5 * (row_sum64 + row_sum64.transpose(-1, -2))
    hv_neural_n3k = hv_off_n3k + torch.bmm(diag64, v64_n3k)

    cf_src_all = torch.cat(cf_src_parts, dim=0) if cf_src_parts else None
    cf_dst_all = torch.cat(cf_dst_parts, dim=0) if cf_dst_parts else None
    cf_vec_all = torch.cat(cf_vec_parts, dim=0) if cf_vec_parts else None

    z_off64 = z_diag64 = zi_l = zj_l = None
    if include_coulomb:
        zbl_mod = getattr(model.base, "pair_repulsion_fn", None) if getattr(model.base, "pair_repulsion", False) else None
        if head.use_zbl and zbl_mod is not None:
            zbl_cut = (
                float(2.0 * zbl_mod.covalent_radii.max().item()) + 0.1
                if hasattr(zbl_mod, "covalent_radii")
                else 6.0
            )
            zi, zj = _undirected_strict_radius_pairs(pos, zbl_cut)
            if len(zi) > 0:
                zi_l, zj_l = zi.long(), zj.long()
                z_off, z_diag = zbl_pair_blocks(pos, numbers, zi_l, zj_l, zbl_mod, sizes=graph.n_node)
                z_off64 = z_off.double()
                z_diag64 = z_diag.double()

    use_pme = bool(n >= pme_threshold and coulomb_cutoff is None)

    def _eval_phys_and_pol_hvp(v_in64: torch.Tensor) -> torch.Tensor:
        hv_p = torch.zeros((n, 3), device=device, dtype=torch.float64)
        if use_pme:
            from hip_orb.large.pme import pme_coulomb_and_cf_hvp

            dq_v = None
            if head.use_charge_flux and cf_src_all is not None and cf_src_all.numel() > 0:
                dq_raw = torch.zeros(n, device=device, dtype=torch.float64)
                dv_e = v_in64[cf_dst_all] - v_in64[cf_src_all]
                dq_raw.index_add_(0, cf_src_all, (cf_vec_all.double() * dv_e).sum(dim=-1))
                dq_v = dq_raw - dq_raw.mean()

            if include_coulomb or dq_v is not None:
                hv_pme, dphi_pme = pme_coulomb_and_cf_hvp(
                    pos,
                    charges,
                    v_in64,
                    constant,
                    sigma=sigma,
                    dq64=dq_v,
                    include_fixed_coulomb=include_coulomb,
                )
                hv_p = hv_p + hv_pme
                if head.use_charge_flux and cf_src_all is not None and cf_src_all.numel() > 0:
                    psi_c = dphi_pme - dphi_pme.mean()
                    msg_j = psi_c[cf_src_all, None] * cf_vec_all.double()
                    hv_p.index_add_(0, cf_dst_all, msg_j)
                    hv_p.index_add_(0, cf_src_all, -msg_j)
        else:
            if head.use_charge_flux and cf_src_all is not None and cf_src_all.numel() > 0:
                hv_p = hv_p + _charge_flux_hvp_chunked(
                    pos, charges, v_in64, cf_src_all, cf_dst_all, cf_vec_all, constant
                )
            if include_coulomb:
                hv_p = hv_p + coulomb_hvp_chunked(pos, charges, v_in64, constant, sigma, cutoff=coulomb_cutoff)

        if z_off64 is not None and z_diag64 is not None and zi_l is not None and zj_l is not None:
            hv_p = hv_p + torch.bmm(z_diag64, v_in64[:, :, None]).squeeze(-1)
            hv_p.index_add_(0, zi_l, torch.bmm(z_off64, v_in64[zj_l, :, None]).squeeze(-1))
            hv_p.index_add_(0, zj_l, torch.bmm(z_off64.transpose(-1, -2), v_in64[zi_l, :, None]).squeeze(-1))
        return hv_p

    if multi_probe:
        hv = torch.stack([hv_neural_n3k[:, :, ki] + _eval_phys_and_pol_hvp(v64_multi[ki]) for ki in range(k_probes)], dim=0)
    else:
        hv = hv_neural_n3k.squeeze(-1) + _eval_phys_and_pol_hvp(v64)

    if return_diagnostics:
        return hv, dict(
            natoms=n,
            num_pairs=num_pairs,
            mean_deg=float(2.0 * num_pairs / max(n, 1)),
            cutoff=head.readout_cutoff,
            asr=True,
            fast_fused=use_fast,
            n_final_rms=float(h.pow(2).mean().sqrt().item()),
        )
    return hv

def _electrostatics_chunked_with_raw_phi(
    positions: torch.Tensor,
    charges: torch.Tensor,
    constant: float,
    sigma: float | None = None,
    row_block: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Row-blocked exact (phi_c, efield, phi_raw_f64) in O(N * row_block) memory."""
    n = len(positions)
    device = positions.device
    orig_dtype = positions.dtype
    pos64 = positions.detach().to(torch.float64)
    q64 = charges.detach().reshape(-1).to(torch.float64)
    phi = torch.zeros(n, device=device, dtype=torch.float64)
    efield = torch.zeros((n, 3), device=device, dtype=torch.float64)
    k = float(constant)
    a_sig = None if sigma is None else (1.0 / (float(sigma) * math.sqrt(2.0)))

    for start in range(0, n, row_block):
        stop = min(start + row_block, n)
        rows = torch.arange(start, stop, device=device)[:, None]
        cols = torch.arange(start, n, device=device)[None, :]
        delta = pos64[start:stop, None, :] - pos64[None, start:n, :]
        r2 = (delta * delta).sum(dim=-1)
        bi, bj = (cols > rows).nonzero(as_tuple=True)
        if len(bi) == 0:
            continue
        ii = bi + start
        jj = bj + start
        dvec = delta[bi, bj]
        r = r2[bi, bj].sqrt().clamp_min(1e-8)
        inv_r = 1.0 / r
        qi = q64[ii]
        qj = q64[jj]
        if a_sig is None:
            g_val = k * inv_r
            f_over_r = k * inv_r * inv_r * inv_r
        else:
            sr = a_sig * r
            erf_s = torch.erf(sr)
            der_s = (2.0 * a_sig / math.sqrt(math.pi)) * torch.exp(-(sr * sr))
            g_val = k * erf_s * inv_r
            f_over_r = k * (erf_s * inv_r - der_s) * (inv_r * inv_r)
        phi.index_add_(0, ii, qj * g_val)
        phi.index_add_(0, jj, qi * g_val)
        efield.index_add_(0, ii, (qj * f_over_r)[:, None] * dvec)
        efield.index_add_(0, jj, -(qi * f_over_r)[:, None] * dvec)

    phi_c = phi - phi.mean()
    return phi_c.to(orig_dtype), efield.to(orig_dtype), phi


def _coulomb_diag_blocks_chunked(
    positions: torch.Tensor,
    charges: torch.Tensor,
    constant: float,
    sigma: float | None,
    *,
    cutoff: float | None = None,
    row_block: int = 512,
) -> torch.Tensor:
    """Exact diagonal `3x3` blocks `H_Coul_ii = -sum_{j != i} c_ij` in O(N * row_block) memory."""
    n = len(positions)
    device = positions.device
    pos64 = positions.detach().to(torch.float64)
    q64 = charges.detach().reshape(-1).to(torch.float64)
    diag = torch.zeros((n, 3, 3), device=device, dtype=torch.float64)
    eye3 = torch.eye(3, device=device, dtype=torch.float64)
    a_coef = None if sigma is None else (1.0 / (float(sigma) * math.sqrt(2.0)))
    rc2 = None if cutoff is None else (float(cutoff) * float(cutoff))

    for start in range(0, n, row_block):
        stop = min(start + row_block, n)
        rows = torch.arange(start, stop, device=device)[:, None]
        cols = torch.arange(start, n, device=device)[None, :]
        delta = pos64[start:stop, None, :] - pos64[None, start:n, :]
        r2 = (delta * delta).sum(dim=-1)
        mask = cols > rows
        if rc2 is not None:
            mask = mask & (r2 < rc2)
        bi, bj = mask.nonzero(as_tuple=True)
        if len(bi) == 0:
            continue
        ii = bi + start
        jj = bj + start
        dvec = delta[bi, bj]
        r = r2[bi, bj].sqrt().clamp_min(1e-8)
        if a_coef is None:
            first = -r.pow(-2)
            second = 2.0 * r.pow(-3)
        else:
            ar = a_coef * r
            erf_ar = torch.erf(ar)
            deriv = (2.0 * a_coef / math.sqrt(math.pi)) * torch.exp(-(ar * ar))
            first = deriv / r - erf_ar / (r * r)
            second = -2.0 * a_coef * a_coef * deriv - 2.0 * deriv / (r * r) + 2.0 * erf_ar / r.pow(3)
        unit = dvec / r[:, None]
        outer = unit[:, :, None] * unit[:, None, :]
        scale = float(constant) * q64[ii] * q64[jj]
        neg_cij = ((second - first / r)[:, None, None] * outer + (first / r)[:, None, None] * eye3) * scale[:, None, None]
        diag.index_add_(0, ii, neg_cij)
        diag.index_add_(0, jj, neg_cij)
    return 0.5 * (diag + diag.mT)


def _zbl_directed_energy_forces(
    positions: torch.Tensor,
    atomic_numbers: torch.Tensor,
    senders: torch.Tensor,
    receivers: torch.Tensor,
    zbl_mod,
    n_atoms: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 analytical ZBL energy & conservative forces on directed `<6 A` backbone edges (`0` autograd)."""
    device = positions.device
    m = int(senders.numel())
    if zbl_mod is None or m == 0:
        return torch.zeros((), device=device, dtype=torch.float64), torch.zeros((n_atoms, 3), device=device, dtype=torch.float64)

    a_pref = float(zbl_mod.a_prefactor.item())
    a_exp = float(zbl_mod.a_exp.item())
    p_val = float(int(zbl_mod.p.item()))
    node_agg = str(getattr(zbl_mod, "node_aggregation", "sum"))
    cov_radii = zbl_mod.covalent_radii.detach().to(device=device, dtype=torch.float64)
    c_vec = zbl_mod.c.detach().to(device=device, dtype=torch.float64).reshape(-1, 1)
    d_vec = zbl_mod.d.detach().to(device=device, dtype=torch.float64).reshape(-1, 1)

    pos64 = positions.detach().to(torch.float64)
    da = pos64.index_select(0, senders) - pos64.index_select(0, receivers)
    r_raw = torch.linalg.norm(da, dim=-1)

    z_idx = atomic_numbers.long() + 1
    zu_i = z_idx.index_select(0, senders)
    zv_i = z_idx.index_select(0, receivers)
    rm = cov_radii.index_select(0, zu_i) + cov_radii.index_select(0, zv_i)
    active = (r_raw > 0.0) & (r_raw < rm)
    if not bool(active.any()):
        return torch.zeros((), device=device, dtype=torch.float64), torch.zeros((n_atoms, 3), device=device, dtype=torch.float64)

    ia = senders[active]
    ja = receivers[active]
    da_a = da[active]
    ra = r_raw[active]
    rm_a = rm[active]
    zu = zu_i[active].to(torch.float64)
    zv = zv_i[active].to(torch.float64)

    a_screen = (a_pref * 0.529) / (torch.pow(zu, a_exp) + torch.pow(zv, a_exp))
    inv_a = 1.0 / a_screen
    c_exp = c_vec * torch.exp(-d_vec * (ra * inv_a).unsqueeze(0))
    phi = c_exp.sum(dim=0)
    dphi = (-d_vec * c_exp).sum(dim=0) * inv_a

    k_zz = 14.3996 * zu * zv
    inv_r = 1.0 / ra
    inv_r2 = inv_r * inv_r
    v_raw = k_zz * inv_r * phi
    dv_raw = k_zz * (-inv_r2 * phi + inv_r * dphi)

    A = 0.5 * (p_val + 1.0) * (p_val + 2.0)
    B = p_val * (p_val + 2.0)
    C = 0.5 * p_val * (p_val + 1.0)
    inv_rm = 1.0 / rm_a
    t = ra * inv_rm
    tp_m1 = torch.pow(t, p_val - 1.0)
    tp = tp_m1 * t
    tp_1 = tp * t
    tp_2 = tp_1 * t

    env = 1.0 - A * tp + B * tp_1 - C * tp_2
    denv = (-A * p_val * tp_m1 + B * (p_val + 1.0) * tp - C * (p_val + 2.0) * tp_1) * inv_rm

    scale = 0.5 / float(max(n_atoms, 1)) if node_agg == "mean" else 0.5
    v_pair = (v_raw * env) * scale
    dv_pair = (dv_raw * env + v_raw * denv) * scale
    e_zbl = v_pair.sum()
    unit = da_a * inv_r[:, None]
    f_vec = (-dv_pair)[:, None] * unit
    f_zbl = torch.zeros((n_atoms, 3), device=device, dtype=torch.float64)
    f_zbl.index_add_(0, ia, f_vec)
    f_zbl.index_add_(0, ja, -f_vec)
    return e_zbl, f_zbl


def evaluate_large_energy_forces(
    model,
    positions_or_atoms,
    numbers: torch.Tensor | None = None,
    *,
    charge: float = 0.0,
    spin: float = 1.0,
    pme_threshold: int = 2048,
    fp64_energy: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate conservative molecular energy & forces in O(N log N) time and O(N) memory up to 100k+ atoms.

    Eliminates OrbMol-v2's dense O(N^2) Coulomb pair tensor in autograd by differentiating
    `E_SR(R) + sum_i q_i(R) * stop_grad(phi_raw[i])` through the sparse `<6 A` backbone in one pass
    and adding exact analytical `q_i * E_field[i] + F_ZBL[i]`. Accepts either `(model, positions, numbers)`
    (pure PyTorch tensors, zero ASE/NumPy) or `(model, atoms)`.
    """
    dev_m = next(model.head.parameters()).device
    if numbers is None and hasattr(positions_or_atoms, "positions") and hasattr(positions_or_atoms, "numbers"):
        atoms = positions_or_atoms
        info = getattr(atoms, "info", {}) or {}
        charge = float(info.get("charge", charge))
        spin = float(info.get("spin", info.get("mult", spin)))
        pos_in = torch.as_tensor(atoms.positions, device=dev_m, dtype=torch.float32).reshape(-1, 3)
        z_in = torch.as_tensor(atoms.numbers, device=dev_m, dtype=torch.long).reshape(-1)
    else:
        if numbers is None:
            raise ValueError("numbers must be provided when positions_or_atoms is a coordinate tensor")
        pos_in = torch.as_tensor(positions_or_atoms, device=dev_m, dtype=torch.float32).reshape(-1, 3)
        z_in = torch.as_tensor(numbers, device=dev_m, dtype=torch.long).reshape(-1)

    n = int(pos_in.shape[0])
    radius = float(getattr(model.adapter, "radius", 6.0) or 6.0)
    max_nn = int(getattr(model.adapter, "max_num_neighbors", 120) or 120)
    graph = build_molecular_graph_tensors(
        pos_in, z_in, charge=charge, spin=spin, radius=radius, max_num_neighbors=max_nn, device=dev_m
    )

    fast_pred = getattr(model, "_fast_predictor", None)
    pos_req = pos_in.detach().clone().requires_grad_(True)

    with torch.enable_grad():
        if fast_pred is not None:
            bb = fast_pred.backbone
            bb_vecs = (
                pos_req.index_select(0, graph.receivers) - pos_req.index_select(0, graph.senders)
                if graph.senders.numel() > 0
                else pos_req.new_empty((0, 3))
            )
            node_owner = torch.zeros(n, device=dev_m, dtype=torch.long)
            sizes_gpu = torch.tensor([n], device=dev_m, dtype=torch.long)
            q_sys = torch.tensor([float(charge)], device=dev_m, dtype=torch.float32)
            s_sys = torch.tensor([float(spin)], device=dev_m, dtype=torch.float32)
            _, _, charges, per_atom_e = bb.forward_core(
                z_in,
                graph.senders,
                graph.receivers,
                bb_vecs,
                node_owner,
                sizes_gpu,
                q_sys,
                s_sys,
                allow_chunk=True,
            )
            has_q = bool(bb.has_charges)
            constant = float(bb.coulomb_constant)
            sigma = bb.coulomb_sigma
            zbl_mod = bb.zbl_module
            e_ref_sys = bb.e_ref_table.index_select(0, z_in).sum()
        else:
            graph.node_features["positions"] = pos_req
            graph.edge_features["vectors"] = (
                pos_req.index_select(0, graph.receivers) - pos_req.index_select(0, graph.senders)
                if graph.senders.numel() > 0
                else pos_req.new_empty((0, 3))
            )
            out = model.base.model(graph)
            nodes_final = out["node_features"]
            has_q = "latent_charges" in model.base.heads
            if has_q:
                q_lat = model.base.heads["latent_charges"](nodes_final, graph)
                charges = q_lat.reshape(-1)
                e_in = torch.cat((nodes_final, q_lat), dim=-1)
            else:
                charges = torch.zeros(n, device=dev_m, dtype=torch.float32)
                e_in = nodes_final
            ehead = model.base.heads[model.base.energy_name]
            per_atom_e = ehead.normalizer.inverse(ehead.mlp(e_in).squeeze(-1))
            coulomb = getattr(model.base, "coulomb_module", None)
            constant = float(coulomb.coulomb_constant) if coulomb is not None else 14.3996
            sigma = coulomb.direct_coulomb_erf_damping_sigma if coulomb is not None else None
            zbl_mod = (
                getattr(model.base, "pair_repulsion_fn", None)
                if getattr(model.base, "pair_repulsion", False)
                else None
            )
            if hasattr(ehead, "reference") and hasattr(ehead.reference, "linear"):
                ref_tbl = ehead.reference.linear.weight.detach().reshape(-1).to(device=dev_m, dtype=torch.float64)
                e_ref_sys = ref_tbl.index_select(0, z_in).sum()
            else:
                e_ref_sys = torch.zeros((), device=dev_m, dtype=torch.float64)

        with torch.no_grad():
            if has_q and n > 1:
                if n >= pme_threshold:
                    from hip_orb.large.pme import pme_electrostatics

                    _, efield_det, phi_raw64 = pme_electrostatics(
                        pos_req.detach(), charges.detach(), constant, sigma=sigma, return_raw_phi=True
                    )
                    efield64 = efield_det.to(torch.float64)
                else:
                    _, efield_det, phi_raw64 = _electrostatics_chunked_with_raw_phi(
                        pos_req.detach(), charges.detach(), constant, sigma=sigma
                    )
                    efield64 = efield_det.to(torch.float64)
            else:
                phi_raw64 = torch.zeros(n, device=dev_m, dtype=torch.float64)
                efield64 = torch.zeros((n, 3), device=dev_m, dtype=torch.float64)

        obj64 = per_atom_e.double().sum() + (charges.double() * phi_raw64).sum()
        if obj64.requires_grad:
            g_sr_q = torch.autograd.grad(obj64, pos_req, create_graph=False)[0].detach().to(torch.float64)
        else:
            g_sr_q = torch.zeros((n, 3), device=dev_m, dtype=torch.float64)

    with torch.no_grad():
        q64 = charges.detach().to(torch.float64)
        e_sr64 = per_atom_e.detach().to(torch.float64).sum()
        e_coul64 = 0.5 * (q64 * phi_raw64).sum() if (has_q and n > 1) else torch.zeros((), device=dev_m, dtype=torch.float64)
        f_coul_fixed64 = q64[:, None] * efield64 if (has_q and n > 1) else torch.zeros((n, 3), device=dev_m, dtype=torch.float64)
        e_zbl64, f_zbl64 = _zbl_directed_energy_forces(
            pos_in, z_in, graph.senders, graph.receivers, zbl_mod, n
        )
        e_total = e_sr64 + e_coul64 + e_zbl64 + e_ref_sys
        f_total = -g_sr_q + f_coul_fixed64 + f_zbl64
        if not fp64_energy:
            return e_total.float(), f_total.float()
        return e_total, f_total


@dataclass
class PreparedCartesianHVP:
    """Geometry-cached macromolecular `CartesianTensorHIPOrb` V2 Hessian operator (`O(N log N)` 1-FFT HVP).

    Evaluates the frozen OrbMol-v2 backbone, `<7 A` Cartesian message blocks, `<12 A` PairReadout V2
    `3x3` blocks, `<6 A` ZBL blocks, and unperturbed PME grid state **ONCE** at geometry `positions`,
    so iterative Krylov / Lanczos / Davidson / SLQ matvecs execute in **cuSPARSE CSR SpMM + 1 FFT pair**
    (`~50x-250x` faster per iteration than re-running the neural network!).
    """

    n_atoms: int
    device: torch.device
    positions: torch.Tensor
    numbers: torch.Tensor
    charges: torch.Tensor
    constant: float
    sigma: float | None
    include_coulomb: bool
    coulomb_cutoff: float | None
    pair_i: torch.Tensor
    pair_j: torch.Tensor
    off_blocks: torch.Tensor      # (P, 3, 3) float32 (neural + ZBL)
    diag_blocks: torch.Tensor     # (N, 3, 3) float64 (neural ASR + ZBL)
    coulomb_diag_blocks: torch.Tensor  # (N, 3, 3) float64 (fixed-charge Coulomb diagonal for Block-Jacobi)
    cf_src: torch.Tensor | None
    cf_dst: torch.Tensor | None
    cf_vec: torch.Tensor | None   # (E_cf, 3) float64
    pme_state: object | None      # PreparedPMEState when using PME, else None
    _csr64: torch.Tensor | None = None

    @property
    def dim(self) -> int:
        return 3 * self.n_atoms

    @property
    def num_pairs(self) -> int:
        return int(self.pair_i.numel())

    def _get_csr64(self) -> torch.Tensor:
        if self._csr64 is not None:
            return self._csr64
        n, d = self.n_atoms, self.dim
        dev = self.device
        offs = torch.arange(3, device=dev, dtype=torch.long)
        r3, c3 = torch.meshgrid(offs, offs, indexing="ij")
        r3, c3 = r3.reshape(-1), c3.reshape(-1)

        diag_idx = torch.arange(n, device=dev, dtype=torch.long)
        diag_rows = (3 * diag_idx[:, None] + r3[None, :]).reshape(-1)
        diag_cols = (3 * diag_idx[:, None] + c3[None, :]).reshape(-1)
        diag_vals = self.diag_blocks.reshape(-1)

        if self.num_pairs > 0:
            pi = self.pair_i.long()
            pj = self.pair_j.long()
            ob64 = self.off_blocks.to(torch.float64)
            up_rows = (3 * pi[:, None] + r3[None, :]).reshape(-1)
            up_cols = (3 * pj[:, None] + c3[None, :]).reshape(-1)
            up_vals = ob64.reshape(-1)

            lo_rows = (3 * pj[:, None] + r3[None, :]).reshape(-1)
            lo_cols = (3 * pi[:, None] + c3[None, :]).reshape(-1)
            lo_vals = ob64.mT.reshape(-1)

            rows = torch.cat((diag_rows, up_rows, lo_rows), dim=0)
            cols = torch.cat((diag_cols, up_cols, lo_cols), dim=0)
            vals = torch.cat((diag_vals, up_vals, lo_vals), dim=0)
        else:
            rows, cols, vals = diag_rows, diag_cols, diag_vals

        indices = torch.stack((rows, cols), dim=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            coo = torch.sparse_coo_tensor(indices, vals, size=(d, d), device=dev, dtype=torch.float64).coalesce()
            self._csr64 = coo.to_sparse_csr()
        return self._csr64

    @torch.no_grad()
    def eval_electrostatic_hvp(self, V: torch.Tensor) -> torch.Tensor:
        """Evaluate fixed-charge Coulomb + polarizable charge-flux HVP on `(3N,)` or `(3N, K)` in FP64."""
        n, d = self.n_atoms, self.dim
        is_1d = V.ndim == 1
        mat = V.to(device=self.device, dtype=torch.float64).reshape(d, -1)
        k_probes = int(mat.shape[1])
        if n <= 1 or k_probes == 0:
            z = torch.zeros_like(mat)
            return z.squeeze(1) if is_1d else z

        has_cf = (
            self.cf_src is not None
            and self.cf_dst is not None
            and self.cf_vec is not None
            and self.cf_src.numel() > 0
        )
        if not self.include_coulomb and not has_cf:
            z = torch.zeros_like(mat)
            return z.squeeze(1) if is_1d else z

        v_kn3 = mat.T.reshape(k_probes, n, 3).contiguous()

        if self.pme_state is not None:
            from hip_orb.large.pme import apply_prepared_pme_hvp

            dq_kn = None
            if has_cf:
                assert self.cf_src is not None and self.cf_dst is not None and self.cf_vec is not None
                v_n3k = v_kn3.permute(1, 2, 0)
                dv_e = v_n3k.index_select(0, self.cf_dst) - v_n3k.index_select(0, self.cf_src)  # (E_cf, 3, K)
                dq_raw_nk = torch.zeros((n, k_probes), device=self.device, dtype=torch.float64)
                dq_raw_nk.index_add_(0, self.cf_src, (self.cf_vec[:, :, None] * dv_e).sum(dim=1))
                dq_kn = (dq_raw_nk - dq_raw_nk.mean(dim=0, keepdim=True)).T.contiguous()

            hv_kn3, dphi_kn = apply_prepared_pme_hvp(self.pme_state, v_kn3, dq_kn)
            if has_cf:
                assert self.cf_src is not None and self.cf_dst is not None and self.cf_vec is not None
                psi_c_nk = (dphi_kn - dphi_kn.mean(dim=1, keepdim=True)).T.contiguous()  # (N, K)
                msg_j = self.cf_vec[:, :, None] * psi_c_nk.index_select(0, self.cf_src)[:, None, :]  # (E_cf, 3, K)
                hv_n3k = hv_kn3.permute(1, 2, 0).contiguous()
                hv_n3k.index_add_(0, self.cf_dst, msg_j)
                hv_n3k.index_add_(0, self.cf_src, -msg_j)
                hv_kn3 = hv_n3k.permute(2, 0, 1).contiguous()
        else:
            outs = []
            for ki in range(k_probes):
                vk = v_kn3[ki]
                hv_k = torch.zeros((n, 3), device=self.device, dtype=torch.float64)
                if has_cf:
                    assert self.cf_src is not None and self.cf_dst is not None and self.cf_vec is not None
                    hv_k = hv_k + _charge_flux_hvp_chunked(
                        self.positions, self.charges, vk, self.cf_src, self.cf_dst, self.cf_vec, self.constant
                    )
                if self.include_coulomb:
                    hv_k = hv_k + coulomb_hvp_chunked(
                        self.positions, self.charges, vk, self.constant, self.sigma, cutoff=self.coulomb_cutoff
                    )
                outs.append(hv_k)
            hv_kn3 = torch.stack(outs, dim=0)

        out_mat = hv_kn3.reshape(k_probes, d).T.contiguous()
        return out_mat.squeeze(1) if is_1d else out_mat

    @torch.no_grad()
    def _sr_matmat_blockwise(self, mat: torch.Tensor, chunk_pairs: int = 524_288) -> torch.Tensor:
        n, k = self.n_atoms, int(mat.shape[1])
        v_n3k = mat.reshape(n, 3, k)
        out_n3k = torch.einsum("nij,njk->nik", self.diag_blocks, v_n3k).contiguous()
        for s in range(0, self.num_pairs, chunk_pairs):
            e = min(s + chunk_pairs, self.num_pairs)
            pi = self.pair_i[s:e].long()
            pj = self.pair_j[s:e].long()
            ob = self.off_blocks[s:e].to(torch.float64)
            out_n3k.index_add_(0, pi, torch.bmm(ob, v_n3k.index_select(0, pj)))
            out_n3k.index_add_(0, pj, torch.bmm(ob.mT, v_n3k.index_select(0, pi)))
        return out_n3k.reshape(self.dim, k)

    @torch.no_grad()
    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        """Exact float64 Cartesian HVP `H @ v` for `(3N,)` vector."""
        vec = v.to(device=self.device, dtype=torch.float64).reshape(self.dim, 1)
        if self._csr64 is None and self.num_pairs > 1_000_000:
            sr_out = self._sr_matmat_blockwise(vec).squeeze(1)
        else:
            sr_out = torch.sparse.mm(self._get_csr64(), vec).squeeze(1)
        return sr_out + self.eval_electrostatic_hvp(vec.squeeze(1))

    @torch.no_grad()
    def matmat(self, V: torch.Tensor) -> torch.Tensor:
        """Exact float64 Cartesian multi-probe HVP `H @ V` for `(3N, K)` matrix."""
        mat = V.to(device=self.device, dtype=torch.float64).reshape(self.dim, -1)
        if self._csr64 is None and self.num_pairs > 1_000_000:
            sr_out = self._sr_matmat_blockwise(mat)
        else:
            sr_out = torch.sparse.mm(self._get_csr64(), mat)
        return sr_out + self.eval_electrostatic_hvp(mat)

    @torch.no_grad()
    def __call__(self, direction: torch.Tensor) -> torch.Tensor:
        """Apply `H @ direction` supporting `(N, 3)`, `(3N,)`, `(K, N, 3)`, and `(K, 3N)`."""
        n, d = self.n_atoms, self.dim
        dir_t = torch.as_tensor(direction, device=self.device, dtype=torch.float64)
        multi = (dir_t.ndim == 3) or (dir_t.ndim == 2 and dir_t.shape != (n, 3) and dir_t.shape[1] == d)
        if multi:
            k_p = int(dir_t.shape[0])
            mat = dir_t.reshape(k_p, d).T.contiguous()
            return self.matmat(mat).T.reshape(k_p, n, 3).contiguous()
        out_flat = self.matvec(dir_t.reshape(d))
        return out_flat if (dir_t.ndim == 1 and dir_t.shape[0] == d) else out_flat.reshape(n, 3)


@torch.no_grad()
def prepare_cartesian_hvp(
    model,
    positions_or_graph,
    numbers: torch.Tensor | None = None,
    *,
    charge: float = 0.0,
    spin: float = 1.0,
    readout_cutoff: float | None = None,
    msg_cutoff: float | None = None,
    coulomb_cutoff: float | None = None,
    include_coulomb: bool = True,
    chunk_pairs: int = 65536,
    backbone_chunk_rows: int = 65536,
    pme_threshold: int = 2048,
) -> PreparedCartesianHVP:
    """Precompute `PreparedCartesianHVP` ONCE at fixed geometry for fast iterative Krylov/Lanczos/SLQ HVPs.

    Supports Pure-Cartesian V2 (`readout_version == 2`, `born_huang_basis == False`, `charge_response_v2 == False`)
    and V1 heads (`readout_version == 1`). Automatically uses fused Tensor-Core kernels when
    `model.enable_fast_inference(...)` is active.
    """
    from hip_orb.kernels.cartesian import build_bidirectional_csr
    from hip_orb.model import poly_envelope
    from hip_orb.physics.zbl import zbl_pair_blocks

    dev_m = next(model.head.parameters()).device
    if hasattr(positions_or_graph, "node_features"):
        graph = positions_or_graph
    elif numbers is None and hasattr(positions_or_graph, "positions") and hasattr(positions_or_graph, "numbers"):
        graph = build_large_molecular_graph(model, positions_or_graph, device=dev_m)
    else:
        if numbers is None:
            raise ValueError("numbers must be provided when positions_or_graph is a coordinate tensor")
        radius = float(getattr(model.adapter, "radius", 6.0) or 6.0)
        max_nn = int(getattr(model.adapter, "max_num_neighbors", 120) or 120)
        graph = build_molecular_graph_tensors(
            positions_or_graph,
            numbers,
            charge=charge,
            spin=spin,
            radius=radius,
            max_num_neighbors=max_nn,
            device=dev_m,
        )

    _check_model(model, graph)
    head = model.head
    if bool(getattr(head, "born_huang_basis", False)) or bool(getattr(head, "charge_response_v2", False)):
        raise NotImplementedError("prepare_cartesian_hvp supports standard CartesianTensorHIPOrb V1/V2 heads")

    pos = graph.node_features["positions"].detach()
    z = graph.node_features["atomic_numbers"].detach().long()
    n = len(pos)
    device = pos.device
    dtype = pos.dtype

    eff_ro_cut = float(head.readout_cutoff if readout_cutoff is None else min(float(readout_cutoff), float(head.readout_cutoff)))
    eff_msg_cut = float(head.msg_cutoff if msg_cutoff is None else min(float(msg_cutoff), float(head.msg_cutoff)))

    fast_pred = getattr(model, "_fast_predictor", None)
    readout_v = int(getattr(head, "readout_version", 1))
    use_fast = fast_pred is not None and readout_v == 2

    tc = graph.system_features.get("total_charge")
    sm = graph.system_features.get("spin_multiplicity")
    q_sys = tc.to(device=device, dtype=torch.float32).reshape(1) if tc is not None else torch.zeros(1, device=device, dtype=torch.float32)
    s_sys = sm.to(device=device, dtype=torch.float32).reshape(1) if sm is not None else torch.ones(1, device=device, dtype=torch.float32)
    sizes_gpu = torch.tensor([n], device=device, dtype=torch.long)
    node_owner = torch.zeros(n, device=device, dtype=torch.long)

    if use_fast:
        from hip_orb.fast.head import _fast_equiv_rms_norm
        from hip_orb.fast.ops import (
            csr_mp_infer_op,
            factored_head_gate_l0_silu_op,
            undir_pair_block_v2_infer_op,
            undir_pair_inv_v2_norm_infer_op,
        )
        from hip_orb.kernels.gemm import (
            _eval_packed_equiv_linear,
            _eval_tc_linear,
            get_gpu_arch,
        )

        bb_vecs = (
            pos.index_select(0, graph.receivers) - pos.index_select(0, graph.senders)
            if graph.senders.numel() > 0
            else pos.new_empty((0, 3))
        )
        captured, edges_final, charges, e_atom = fast_pred.backbone.forward_core(
            z,
            graph.senders,
            graph.receivers,
            bb_vecs,
            node_owner,
            sizes_gpu,
            q_sys,
            s_sys,
            allow_chunk=True,
        )
        constant = float(fast_pred.backbone.coulomb_constant)
        sigma = fast_pred.backbone.coulomb_sigma
    else:
        k_layers = head.num_orb_layers
        captured = []
        hooks = [
            layer.register_forward_hook(lambda mod, inp, res: captured.append(res[0].detach()))
            for layer in model.base.model.gnn_stacks[-k_layers:]
        ]
        try:
            if n > 2000:
                with bounded_backbone_mlps(model.base.model, rows=backbone_chunk_rows):
                    out = model.base.model(graph)
            else:
                out = model.base.model(graph)
            nodes_final = out["node_features"].detach()
            edges_final = out["edge_features"].detach()
            q_lat = model.base.heads["latent_charges"](nodes_final, graph)
            ehead = model.base.heads[model.base.energy_name]
            e_atom = ehead.normalizer.inverse(
                ehead.mlp(torch.cat((nodes_final, q_lat), dim=-1)).squeeze(-1)
            ).detach()
            charges = q_lat.reshape(-1).detach()
            del out, q_lat
        finally:
            for hk in hooks:
                hk.remove()
        coulomb = model.base.coulomb_module
        constant = float(coulomb.coulomb_constant)
        sigma = coulomb.direct_coulomb_erf_damping_sigma

    if getattr(model, "pure_geometry_only", False):
        captured = [torch.zeros_like(x) for x in captured]
        edges_final = torch.zeros_like(edges_final)
        charges = torch.zeros_like(charges)
        e_atom = torch.zeros_like(e_atom)

    if n >= pme_threshold:
        from hip_orb.large.pme import pme_electrostatics

        phi_c, efield = pme_electrostatics(pos, charges, constant)
    else:
        phi_c, efield = _electrostatics_chunked(pos, charges, constant)

    if use_fast:
        hi_fast = fast_pred.head_infer
        h, z_emb, phi_scaled = hi_fast._init_node_state(
            z, captured, charges, e_atom, phi_c, efield, node_owner, sizes_gpu, q_sys, s_sys
        )
        gated_edges = edges_final.float() * head.orb_edge_gate.float()
        bb_proj = _eval_tc_linear(gated_edges, hi_fast.orb_edge_proj_pack)
    else:
        phi_scaled = phi_c * 0.1
        efield_scaled = efield * 0.1
        efield_norm = efield_scaled.norm(dim=-1, keepdim=True)
        nat_f = float(max(n, 1))
        q_tot_val = (tc.to(device=device, dtype=dtype).reshape(-1)[0] / nat_f) if tc is not None else pos.new_zeros(())
        s_tot_val = ((sm.to(device=device, dtype=dtype).reshape(-1)[0] - 1.0) / nat_f) if sm is not None else pos.new_zeros(())

        z_emb = head.atom_emb(z)
        normed_orb = [
            norm(x * head.orb_node_gates[li].to(x.dtype))
            for li, (norm, x) in enumerate(zip(head.orb_node_norms, captured, strict=True))
        ]
        per_atom_e = e_atom.reshape(-1, 1) * 0.1
        scalar_in = torch.cat(
            (
                z_emb,
                *normed_orb,
                charges[:, None],
                per_atom_e,
                phi_scaled[:, None],
                efield_norm,
                q_tot_val.expand(n, 1),
                s_tot_val.expand(n, 1),
            ),
            dim=-1,
        )
        h0_init, ep_scale, e2_scale = head.node_init_mlp(scalar_in).chunk(3, dim=-1)
        ee = efield_scaled[:, :, None] * efield_scaled[:, None, :]
        ee_tr = (efield_scaled.square().sum(dim=-1) * (1.0 / 3.0))[:, None, None]
        eye3 = torch.eye(3, device=device, dtype=dtype)[None]
        ee_trless = (ee - ee_tr * eye3).reshape(n, 9)
        x_init = ee_trless[:, :, None] * e2_scale[:, None, :]
        x0 = x_init[:, 0:1, :] + h0_init[:, None, :]
        x4 = x_init[:, 4:5, :] + h0_init[:, None, :]
        x8 = x_init[:, 8:9, :] + h0_init[:, None, :]
        p_init = efield_scaled[:, :, None] * ep_scale[:, None, :]
        h = torch.cat((x0, x_init[:, 1:4, :], x4, x_init[:, 5:8, :], x8, p_init), dim=1)

        gated_edges = edges_final * head.orb_edge_gate.to(edges_final.dtype)
        bb_proj = head.orb_edge_proj(head.orb_edge_norm(gated_edges))

    bb_lookup = _edge_lookup(graph.senders, graph.receivers, n)
    bb_padded = (
        torch.cat((bb_proj, bb_proj.new_zeros((1, bb_proj.shape[-1]))), dim=0)
        if bb_proj.shape[0] > 0
        else None
    )
    bb_len = len(bb_proj)

    def lookup_bb(a_idx: torch.Tensor, b_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if bb_padded is None or a_idx.numel() == 0:
            return bb_proj.new_zeros((len(a_idx), 64)), torch.zeros(len(a_idx), device=device, dtype=bb_proj.dtype)
        slot = bb_lookup(a_idx, b_idx)
        found = slot >= 0
        val = bb_padded[torch.where(found, slot, bb_len)]
        return val, found.to(bb_proj.dtype)

    def build_common_scalars(s_idx: torch.Tensor, d_idx: torch.Tensor) -> torch.Tensor:
        e_fwd, pres_fwd = lookup_bb(s_idx, d_idx)
        e_rev, pres_rev = lookup_bb(d_idx, s_idx)
        return torch.cat(
            (
                z_emb[s_idx],
                z_emb[d_idx],
                0.5 * (e_fwd + e_rev),
                0.5 * (e_fwd - e_rev),
                charges[s_idx, None],
                charges[d_idx, None],
                (charges[s_idx] * charges[d_idx])[:, None],
                (phi_scaled[s_idx] - phi_scaled[d_idx])[:, None],
                torch.maximum(pres_fwd, pres_rev)[:, None],
            ),
            dim=-1,
        )

    # < 7.0 A Cartesian message blocks
    msg_i, msg_j = _undirected_strict_radius_pairs(pos, eff_msg_cut)
    num_msg_dir = 2 * len(msg_i)
    if num_msg_dir > 262144:
        import triton
        from hip_orb.kernels.cartesian import _csr_mp_fwd_kernel

        mi = msg_i.long()
        mj = msg_j.long()
        dm = pos[mj] - pos[mi]
        rm = dm.norm(dim=-1)
        um = dm / rm.clamp_min(1e-8).unsqueeze(-1)
        raw_src = torch.cat((mi, mj), dim=0)
        raw_dst = torch.cat((mj, mi), dim=0)
        raw_r = torch.cat((rm, rm), dim=0)
        raw_u = torch.cat((um, -um), dim=0)
        del mi, mj, dm, rm, um

        dst_order = torch.argsort(raw_dst.to(torch.int32), stable=True)
        m_src_s = raw_src[dst_order].contiguous()
        m_dst_s = raw_dst[dst_order].contiguous()
        m_r_s = raw_r[dst_order].contiguous()
        m_u_s = raw_u[dst_order].contiguous()
        del raw_src, raw_dst, raw_r, raw_u, dst_order

        dst_counts = torch.bincount(m_dst_s.to(torch.int32), minlength=n).to(torch.int32)
        dst_ptr_all = torch.zeros(n + 1, device=device, dtype=torch.int32)
        torch.cumsum(dst_counts, dim=0, out=dst_ptr_all[1:])
        m_env_s = poly_envelope(m_r_s, head.msg_cutoff)
        node_band = 1536

        if use_fast:
            hi_fast = fast_pred.head_infer
            c_blk_w = hi_fast.channels
            empty_act = m_src_s.new_empty((0,), dtype=torch.int32)
            ffn_fn = getattr(hi_fast, "_compiled_node_ffn_dyn", None) or hi_fast._run_node_ffn
            arch = get_gpu_arch(device) if device.type == "cuda" else "sm80"
            bc_mp = 128 if c_blk_w >= 128 else 64
            wp_mp = 4 if bc_mp == 128 else 2
            st_mp = 2 if arch == "sm89" else 3
            nc_mp = triton.cdiv(c_blk_w, bc_mp)
            for bp in hi_fast.block_packs:
                hn, s_n, _, _, _ = _fast_equiv_rms_norm(
                    h, bp["norm_g0"], bp["norm_g1"], bp["norm_g2"], bp["norm_gp"], bp["norm_eps"], out_dtype=torch.float32
                )
                sd = _eval_packed_equiv_linear(hn, bp["sd_w"])
                u_node = sd[:, :, :c_blk_w].contiguous()
                v_node = sd[:, :, c_blk_w:].contiguous()
                tr32 = s_n.squeeze(1)
                s_tr = tr32.square().sum(dim=-1)
                tr_proj = _eval_tc_linear(tr32, bp["w_tr_both"])
                p_src = tr_proj[:, : 3 * c_blk_w]
                p_dst = tr_proj[:, 3 * c_blk_w :]
                agg = torch.zeros_like(u_node)
                for d0 in range(0, n, node_band):
                    d1 = min(d0 + node_band, n)
                    e0 = int(dst_ptr_all[d0].item())
                    e1 = int(dst_ptr_all[d1].item())
                    m_b = e1 - e0
                    if m_b <= 0:
                        continue
                    sb = m_src_s[e0:e1]
                    db = m_dst_s[e0:e1]
                    cond_b = torch.cat((head.msg_radial(m_r_s[e0:e1]), build_common_scalars(sb, db)), dim=-1).float()
                    s_ec_b = cond_b.square().sum(dim=-1)
                    ec_sub = _eval_tc_linear(cond_b, bp["ec_pack"])
                    g_mid = factored_head_gate_l0_silu_op(
                        ec_sub, s_ec_b, p_src, p_dst, s_tr, bp["gate_b0"],
                        sb, db, empty_act, hi_fast.gate_inv_dim, bp["gate_eps"],
                    )
                    sc = (m_env_s[e0:e1].float() * bp["inv_sqrt_deg"])[:, None, None]
                    gates_b = (_eval_tc_linear(g_mid, bp["gate_w1"]).reshape(m_b, 8, c_blk_w) * sc).contiguous()
                    ptr_b = (dst_ptr_all[d0 : d1 + 1] - e0).contiguous()
                    eid_b = torch.arange(m_b, device=device, dtype=torch.int32)
                    src32_b = sb.to(torch.int32).contiguous()
                    agg_b = torch.zeros((d1 - d0, 12, c_blk_w), device=device, dtype=u_node.dtype)
                    if device.type == "cuda":
                        _csr_mp_fwd_kernel[((d1 - d0) * nc_mp,)](
                            u_node, v_node[d0:d1].contiguous(), gates_b, m_u_s[e0:e1].contiguous(),
                            ptr_b, eid_b, src32_b, agg_b,
                            C=c_blk_w, BLOCK_C=bc_mp, C_FAST=True, NC_BLOCKS=nc_mp, num_warps=wp_mp, num_stages=st_mp,
                        )
                    else:
                        agg_b = csr_mp_infer_op(
                            u_node, v_node[d0:d1], gates_b, m_u_s[e0:e1], sb, db - d0, ptr_b, eid_b, src32_b
                        )
                    agg[d0:d1] = agg_b
                h = _eval_packed_equiv_linear(agg, bp["agg_w"], residual=h)
                h = ffn_fn(h, bp)
        else:
            for block in head.blocks:
                c_blk_w = block.channels
                hn = block.norm(h).contiguous()
                u_node = block.src_lin(hn).contiguous()
                v_node = block.dst_lin(hn).contiguous()
                tr_node = (hn[:, 0, :] + hn[:, 4, :] + hn[:, 8, :]) * (1.0 / 3.0)
                agg = torch.zeros_like(u_node)
                for d0 in range(0, n, node_band):
                    d1 = min(d0 + node_band, n)
                    e0 = int(dst_ptr_all[d0].item())
                    e1 = int(dst_ptr_all[d1].item())
                    m_b = e1 - e0
                    if m_b <= 0:
                        continue
                    sb = m_src_s[e0:e1]
                    db = m_dst_s[e0:e1]
                    cond_b = torch.cat((head.msg_radial(m_r_s[e0:e1]), build_common_scalars(sb, db)), dim=-1)
                    g_in = torch.cat((cond_b, tr_node[sb], tr_node[db]), dim=-1)
                    sc = (m_env_s[e0:e1] * block.inv_sqrt_deg)[:, None, None].to(h.dtype)
                    gates_b = (block.edge_mlp(g_in).reshape(m_b, 8, c_blk_w) * sc).contiguous()
                    ptr_b = (dst_ptr_all[d0 : d1 + 1] - e0).contiguous()
                    eid_b = torch.arange(m_b, device=device, dtype=torch.int32)
                    src32_b = sb.to(torch.int32).contiguous()
                    agg_b = torch.zeros((d1 - d0, 12, c_blk_w), device=device, dtype=u_node.dtype)
                    _csr_mp_fwd_kernel[(d1 - d0, triton.cdiv(c_blk_w, 64))](
                        u_node, v_node[d0:d1].contiguous(), gates_b, m_u_s[e0:e1].contiguous(),
                        ptr_b, eid_b, src32_b, agg_b, C=c_blk_w, BLOCK_C=64, num_warps=2,
                    )
                    agg[d0:d1] = agg_b
                h = block.ffn(h + block.agg_lin(agg))
        del m_src_s, m_dst_s, m_r_s, m_u_s, m_env_s, dst_ptr_all, dst_counts
    elif use_fast:
        from hip_orb.fast.ops import build_dst_csr_inference

        hi_fast = fast_pred.head_infer
        if len(msg_i) > 0:
            mi = msg_i.long()
            mj = msg_j.long()
            dm = pos[mj] - pos[mi]
            rm = dm.norm(dim=-1)
            um = dm / rm.clamp_min(1e-8).unsqueeze(-1)
            m_src = torch.cat((mi, mj), dim=0)
            m_dst = torch.cat((mj, mi), dim=0)
            m_r = torch.cat((rm, rm), dim=0)
            m_u = torch.cat((um, -um), dim=0)
            m_env = poly_envelope(m_r, head.msg_cutoff)
            m_cond = torch.cat((head.msg_radial(m_r), build_common_scalars(m_src, m_dst)), dim=-1)
            dst_ptr, dst_eid, dst_src = build_dst_csr_inference(m_src, m_dst, n)
        else:
            m_src = m_dst = torch.empty(0, device=device, dtype=torch.long)
            m_u = torch.empty((0, 3), device=device, dtype=torch.float32)
            m_cond = torch.empty((0, hi_fast.msg_cond_dim), device=device, dtype=torch.float32)
            m_env = torch.empty(0, device=device, dtype=torch.float32)
            dst_ptr = torch.zeros(n + 1, device=device, dtype=torch.int32)
            dst_eid = dst_src = torch.empty(0, device=device, dtype=torch.int32)
        h = hi_fast._run_message_blocks(
            h, m_src, m_dst, m_u, m_cond, m_env, dst_ptr, dst_eid, dst_src, allow_chunk=True
        )
    else:
        if len(msg_i) > 0:
            mi = msg_i.long()
            mj = msg_j.long()
            dm = pos[mj] - pos[mi]
            rm = dm.norm(dim=-1)
            um = dm / rm.clamp_min(1e-8).unsqueeze(-1)
            m_src = torch.cat((mi, mj), dim=0)
            m_dst = torch.cat((mj, mi), dim=0)
            m_r = torch.cat((rm, rm), dim=0)
            m_u = torch.cat((um, -um), dim=0)
            m_env = poly_envelope(m_r, head.msg_cutoff)
            m_cond = torch.cat((head.msg_radial(m_r), build_common_scalars(m_src, m_dst)), dim=-1)
            msg_csr = build_bidirectional_csr(m_src, m_dst, n)
        else:
            m_src = m_dst = torch.empty(0, device=device, dtype=torch.long)
            m_u = torch.empty((0, 3), device=device, dtype=dtype)
            m_cond = torch.empty((0, head.msg_radial.out_dim + 261), device=device, dtype=dtype)
            m_env = torch.empty(0, device=device, dtype=dtype)
            msg_csr = build_bidirectional_csr(m_src, m_dst, n)
        for block in head.blocks:
            h = block(h, m_src, m_dst, m_u, m_cond, m_env, msg_csr)

    # < 12.0 A (or readout_cutoff) PairReadout assembly ONCE into (pair_i, pair_j, off_blocks [FP32], diag_blocks [FP64])
    pair_i, pair_j = _undirected_strict_radius_pairs(pos, eff_ro_cut)
    num_pairs = int(len(pair_i))
    pr = head.pair_readout
    if use_fast:
        hi_fast = fast_pred.head_infer
        hn_ro, _, _, _, _ = _fast_equiv_rms_norm(h, *hi_fast.ro_norm, out_dtype=torch.float32)
        hp = _eval_packed_equiv_linear(hn_ro, hi_fast.ro_lin_w)
    else:
        hp = pr.read_lin(pr.norm(h))

    dummy_csr = build_bidirectional_csr(
        torch.empty(0, device=device, dtype=torch.long),
        torch.empty(0, device=device, dtype=torch.long),
        n,
    )
    off_blocks = torch.empty((num_pairs, 3, 3), device=device, dtype=torch.float32)
    row_sum64 = torch.zeros((n, 3, 3), device=device, dtype=torch.float64)
    cf_src_parts: list[torch.Tensor] = []
    cf_dst_parts: list[torch.Tensor] = []
    cf_vec_parts: list[torch.Tensor] = []
    eye_f32 = torch.eye(3, device=device, dtype=torch.float32)[None]
    empty_act_ro = pair_i.new_empty((0,), dtype=torch.int32)

    for start in range(0, num_pairs, chunk_pairs):
        stop = min(start + chunk_pairs, num_pairs)
        ci = pair_i[start:stop].long()
        cj = pair_j[start:stop].long()
        m = len(ci)
        d_ij = pos[cj] - pos[ci]
        r_ij = d_ij.norm(dim=-1)
        u_ij = d_ij / r_ij.clamp_min(1e-8).unsqueeze(-1)

        e_ij, pres_ij = lookup_bb(ci, cj)
        e_ji, pres_ji = lookup_bb(cj, ci)
        cond_even = torch.cat(
            (
                head.read_radial(r_ij),
                0.5 * (z_emb[ci] + z_emb[cj]),
                0.5 * (e_ij + e_ji),
                0.5 * (charges[ci] + charges[cj])[:, None],
                (charges[ci] * charges[cj])[:, None],
                torch.maximum(pres_ij, pres_ji)[:, None],
            ),
            dim=-1,
        )
        cond_odd = torch.cat(
            (
                0.5 * (z_emb[ci] - z_emb[cj]),
                0.5 * (e_ij - e_ji),
                0.5 * (charges[ci] - charges[cj])[:, None],
                (phi_scaled[ci] - phi_scaled[cj])[:, None],
            ),
            dim=-1,
        )
        if use_fast:
            hi_fast = fast_pred.head_infer
            inv_e, inv_o = undir_pair_inv_v2_norm_infer_op(
                hp, ci, cj, u_ij, empty_act_ro, hi_fast.ro_even_eps, hi_fast.ro_odd_eps
            )
            pair_mlps_fn = getattr(hi_fast, "_compiled_pair_mlps_dyn", None) or hi_fast._eval_pair_mlps_fast
            direct, w_sym, w_asym, z_ij, z_ji = pair_mlps_fn(
                inv_e, inv_o, cond_even.float(), cond_odd.float()
            )
            b_undir = undir_pair_block_v2_infer_op(hp, w_sym, w_asym, ci, cj, u_ij) * hi_fast.b_scale
            u32 = u_ij.float()
            e2 = u32[:, :, None] * u32[:, None, :] - (1.0 / 3.0) * eye_f32
            b_undir = b_undir + direct[:, 0, None, None] * eye_f32 + direct[:, 1, None, None] * e2
            cf_data = None
            if hi_fast.use_charge_flux and hi_fast.has_ro_cf:
                cf_sub = torch.nonzero(r_ij < head.charge_flux_cutoff, as_tuple=False).reshape(-1)
                if cf_sub.numel() > 0:
                    cf_data = hi_fast._eval_cf_from_z(
                        hp,
                        z_ij.index_select(0, cf_sub),
                        z_ji.index_select(0, cf_sub),
                        ci.index_select(0, cf_sub),
                        cj.index_select(0, cf_sub),
                        r_ij.index_select(0, cf_sub),
                        u_ij.index_select(0, cf_sub),
                    )
        else:
            b_undir, cf_data = pr.forward_projected_undirected(
                hp, ci, cj, r_ij, u_ij, cond_even, cond_odd, dummy_csr,
                cf_cutoff=head.charge_flux_cutoff, n_atoms=n,
            )

        w_phys_u = (1.0 / (1.0 + (r_ij / head.decay_scale).pow(3))) * poly_envelope(r_ij, eff_ro_cut)
        blk32 = (b_undir * w_phys_u[:, None, None]).to(torch.float32)
        off_blocks[start:stop] = blk32
        blk64 = blk32.to(torch.float64)
        row_sum64.index_add_(0, ci, blk64)
        row_sum64.index_add_(0, cj, blk64.mT)
        if head.use_charge_flux and cf_data is not None:
            cf_src_parts.append(cf_data[0])
            cf_dst_parts.append(cf_data[1])
            cf_vec_parts.append(cf_data[2].to(torch.float64))


    diag_blocks = -0.5 * (row_sum64 + row_sum64.mT)

    # Merge sparse <6 A ZBL analytical blocks directly into (pair_i, pair_j, off_blocks, diag_blocks)
    if include_coulomb:
        zbl_mod = (
            getattr(model.base, "pair_repulsion_fn", None)
            if getattr(model.base, "pair_repulsion", False)
            else None
        )
        if head.use_zbl and zbl_mod is not None:
            zbl_cut = (
                float(2.0 * zbl_mod.covalent_radii.max().item()) + 0.1
                if hasattr(zbl_mod, "covalent_radii")
                else 6.0
            )
            zi, zj = _undirected_strict_radius_pairs(pos, zbl_cut)
            if len(zi) > 0:
                zi_l, zj_l = zi.long(), zj.long()
                z_off, z_diag = zbl_pair_blocks(pos, z, zi_l, zj_l, zbl_mod, sizes=graph.n_node)
                diag_blocks = diag_blocks + z_diag.to(torch.float64)
                diag_blocks = 0.5 * (diag_blocks + diag_blocks.mT)
                if num_pairs > 0:
                    p_keys = pair_i.long() * n + pair_j.long()
                    z_keys = zi_l * n + zj_l
                    slots = torch.searchsorted(p_keys, z_keys).clamp_max(num_pairs - 1)
                    matched = p_keys[slots] == z_keys
                    if bool(matched.all()):
                        off_blocks.index_add_(0, slots, z_off.to(off_blocks.dtype))
                    else:
                        off_blocks.index_add_(0, slots[matched], z_off[matched].to(off_blocks.dtype))
                        unm = ~matched
                        pair_i = torch.cat((pair_i, zi_l[unm].to(torch.int32)), dim=0)
                        pair_j = torch.cat((pair_j, zj_l[unm].to(torch.int32)), dim=0)
                        off_blocks = torch.cat((off_blocks, z_off[unm].to(off_blocks.dtype)), dim=0)
                else:
                    pair_i = zi_l.to(torch.int32)
                    pair_j = zj_l.to(torch.int32)
                    off_blocks = z_off.to(off_blocks.dtype)

    cf_src_all = torch.cat(cf_src_parts, dim=0) if cf_src_parts else None
    cf_dst_all = torch.cat(cf_dst_parts, dim=0) if cf_dst_parts else None
    cf_vec_all = torch.cat(cf_vec_parts, dim=0) if cf_vec_parts else None
    has_cf = cf_src_all is not None and cf_src_all.numel() > 0

    use_pme = bool(n >= pme_threshold and coulomb_cutoff is None)
    if use_pme and (include_coulomb or has_cf):
        from hip_orb.large.pme import prepare_pme_state

        pme_state = prepare_pme_state(
            pos,
            charges,
            constant,
            sigma=sigma,
            include_fixed_coulomb=include_coulomb,
        )
        coul_diag = pme_state.coulomb_diag_blocks
    else:
        pme_state = None
        if include_coulomb and n > 1:
            coul_diag = _coulomb_diag_blocks_chunked(pos, charges, constant, sigma, cutoff=coulomb_cutoff)
        else:
            coul_diag = torch.zeros((n, 3, 3), device=device, dtype=torch.float64)

    return PreparedCartesianHVP(
        n_atoms=n,
        device=device,
        positions=pos,
        numbers=z,
        charges=charges,
        constant=constant,
        sigma=sigma,
        include_coulomb=bool(include_coulomb),
        coulomb_cutoff=coulomb_cutoff,
        pair_i=pair_i,
        pair_j=pair_j,
        off_blocks=off_blocks,
        diag_blocks=diag_blocks,
        coulomb_diag_blocks=coul_diag,
        cf_src=cf_src_all,
        cf_dst=cf_dst_all,
        cf_vec=cf_vec_all,
        pme_state=pme_state,
    )


predict_hvp = predict_cartesian_hvp
