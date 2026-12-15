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

import math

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
    if head.neighbor_pooling:
        raise NotImplementedError("Use hip_orb.cutoff_inference for neighbor-pooling heads")
    if not hasattr(head, "orb_distance_encoder") or not hasattr(head, "orb_message_layer"):
        raise NotImplementedError("Chunked HVP requires the Hessian-graph Orb extension")
    if head.shared_geometry or head.readout_state_mode != "none" or head.pair_state_conditioning != "none":
        raise NotImplementedError("Chunked HVP does not support shared_geometry or state-conditioned readouts")


@torch.no_grad()
def predict_hvp(
    model,
    graph,
    direction,
    *,
    cutoff: float | None = 12.0,
    asr: bool = True,
    charge_clamp: float | None = 4.0,
    coulomb_cutoff: float | None = None,
    include_coulomb: bool = True,
    chunk_pairs: int = 131072,
    backbone_chunk_rows: int = 65536,
    return_diagnostics: bool = False,
):
    """Streamed HIP-Orb Hessian-vector product H @ direction in O(N + chunk_pairs) memory.

    Args:
        model: ``HIPOrb`` in eval mode.
        graph: Single-molecule canonical ``AtomGraphs`` on the model device.
        direction: Array or tensor of shape ``(n, 3)`` or ``(3 * n,)``.
        cutoff: Matched pair cutoff in Angstrom for both message passing and neural
            readout (default ``12.0``), or ``None`` for all pairs. If ``model.head.cutoff``
            is set, defaults to ``min(cutoff, model.head.cutoff)`` unless ``cutoff is None``.
        asr: If True (default) or ``model.head.structural_asr`` is True, enforce exact
            blockwise acoustic sum rule on the neural residual.
        charge_clamp: Symmetric clamp ``[-c, +c]`` on ``total_charge`` for legacy extensive
            ``readout_conditioner`` (default ``4.0``). Ignored for ``intensive_bounded`` heads.
        coulomb_cutoff: Optional cutoff for analytic fixed-charge Coulomb (``None`` = all pairs).
        include_coulomb: Whether to include the analytic fixed-charge Coulomb HVP (default True).
        chunk_pairs: Undirected pairs per chunk.
        backbone_chunk_rows: MLP chunk size for ``bounded_backbone_mlps`` when ``N > 2000``.
        return_diagnostics: If True, return ``(hv, diagnostics_dict)``.

    Returns:
        FP64 tensor of shape ``(n, 3)`` on ``graph``'s device (or ``(hv, diag)``).
    """
    _check_model(model, graph)
    if chunk_pairs < 1:
        raise ValueError("chunk_pairs must be positive")
    head = model.head
    asr = bool(asr or getattr(head, "structural_asr", False))
    eff_cutoff = head.cutoff if (cutoff is None and head.cutoff is not None) else cutoff

    pos = graph.node_features["positions"].detach()
    n = len(pos)
    device = pos.device
    v64 = torch.as_tensor(direction, device=device, dtype=torch.float64).reshape(n, 3)

    # 1. Frozen backbone forward (bounded MLP memory for large N)
    if n > 2000:
        with bounded_backbone_mlps(model.base.model, rows=backbone_chunk_rows):
            out = model.base.model(graph)
    else:
        out = model.base.model(graph)
    nodes_0 = out["node_features"].detach()
    bb_edges = out["edge_features"].detach()
    charges = model.base.heads["latent_charges"](nodes_0, graph).reshape(-1).detach()
    numbers = graph.node_features["atomic_numbers"].detach()
    conditioner = getattr(model.base.model, "conditioner", None)
    cond_nodes, _ = conditioner(graph) if conditioner is not None else (None, None)
    if cond_nodes is not None:
        cond_nodes = cond_nodes.detach()

    # Pre-project backbone edge residual once
    bb_lookup = _edge_lookup(graph.senders, graph.receivers, n)
    bb_proj = (
        head.orb_backbone_edge_residual.projection(head.orb_backbone_edge_residual.norm(bb_edges))
        if hasattr(head, "orb_backbone_edge_residual")
        else None
    )

    # 2. Build matched undirected pair graph (i < j)
    pair_i, pair_j = _undirected_radius_pairs(pos, graph.senders, graph.receivers, eff_cutoff)
    num_pairs = (n * (n - 1) // 2) if pair_i is None else len(pair_i)
    use_msg_envelope = head.cutoff is not None
    msg_env_cutoff = head.cutoff

    def compute_e0(s: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        vec = pos[r] - pos[s]
        e = head.orb_distance_encoder(vec)
        if bb_proj is not None:
            bb_ids = bb_lookup(s, r)
            present = bb_ids >= 0
            if present.any():
                e = e.clone()
                e[present] = e[present] + bb_proj[bb_ids[present]]
        if hasattr(head, "orb_feature_adapter"):
            e = e + head.orb_feature_adapter.edge_residual(e, numbers, pos, s, r)
        return e

    def msg_gate_cutoff(s: torch.Tensor, r: torch.Tensor) -> torch.Tensor | None:
        if not use_msg_envelope:
            return None
        d = (pos[r] - pos[s]).norm(dim=-1, keepdim=True)
        return 0.5 * (torch.cos(torch.pi * d / msg_env_cutoff) + 1.0) * (d < msg_env_cutoff).to(d.dtype)

    # 3. Message-passing rounds
    layers = [head.orb_message_layer, *getattr(head, "extra_orb_layers", ())]
    for layer in layers:
        if layer._attention_gate != "sigmoid" or layer._edge_cond != "none":
            raise NotImplementedError("Chunked HVP requires sigmoid attention and no edge conditioning")

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 16.0
    max_cache_pairs = 3_500_000 if vram_gb >= 60.0 else 1_000_000
    cache_edges = (pair_i is not None) and (num_pairs <= max_cache_pairs)

    e_fwd_buf = e_rev_buf = None
    if cache_edges:
        e_fwd_buf = torch.empty((num_pairs, nodes_0.shape[-1]), device=device, dtype=nodes_0.dtype)
        e_rev_buf = torch.empty((num_pairs, nodes_0.shape[-1]), device=device, dtype=nodes_0.dtype)

    nodes_cur = nodes_0
    node_inputs_hist = []  # Needed when streaming (recomputing edge updates across rounds)

    for r_idx, layer in enumerate(layers):
        n_in = (
            nodes_cur + layer._cond_node_proj(cond_nodes)
            if (layer._node_cond == "additive" and cond_nodes is not None)
            else nodes_cur
        )
        node_inputs_hist.append(n_in)
        sent = torch.zeros_like(n_in)
        recv = torch.zeros_like(n_in)
        offset = 0
        for ci, cj in _iter_undirected_chunks(n, pair_i, pair_j, chunk_pairs, device):
            m = len(ci)
            s = torch.cat((ci, cj))
            r = torch.cat((cj, ci))
            if r_idx == 0:
                e_cur = compute_e0(s, r)
            elif cache_edges:
                e_cur = torch.cat((e_fwd_buf[offset : offset + m], e_rev_buf[offset : offset + m]), dim=0)
            else:
                e_cur = compute_e0(s, r)
                for prev_idx in range(r_idx):
                    prev_layer = layers[prev_idx]
                    prev_n = node_inputs_hist[prev_idx]
                    e_cur = e_cur + prev_layer._edge_mlp(torch.cat((e_cur, prev_n[s], prev_n[r]), dim=-1))
            ra = layer._receive_attn(e_cur).sigmoid()
            sa = layer._send_attn(e_cur).sigmoid()
            mc = msg_gate_cutoff(s, r)
            if mc is not None and layer._distance_cutoff:
                ra = ra * mc
                sa = sa * mc
            de = layer._edge_mlp(torch.cat((e_cur, n_in[s], n_in[r]), dim=-1))
            sent.index_add_(0, s, de * sa)
            recv.index_add_(0, r, de * ra)
            if cache_edges:
                e_next = e_cur + de
                e_fwd_buf[offset : offset + m] = e_next[:m]
                e_rev_buf[offset : offset + m] = e_next[m:]
            offset += m
            del e_cur, ra, sa, de
        nodes_cur = n_in + layer._node_mlp(torch.cat((n_in, recv, sent), dim=-1))
        del sent, recv

    from hip_orb.model import use_ieee_readout

    nodes_final = nodes_cur

    # 4. Readout conditioning (with optional charge_clamp for legacy extensive heads)
    pair_scale = pair_shift = node_scale = node_shift = None
    if hasattr(head, "readout_conditioner"):
        class _MiniFeats:
            pass
        mf = _MiniFeats()
        mf.nodes = nodes_final
        mf.sizes = graph.n_node
        mf.total_charge = graph.system_features.get("total_charge")
        mf.spin_multiplicity = graph.system_features.get("spin_multiplicity")
        ps, psh, ns, nsh = head._readout_parameters(mf, charge_clamp=charge_clamp)
        pair_scale, pair_shift, node_scale, node_shift = ps[0], psh[0], ns[0], nsh[0]

    # 5. Neural HVP accumulation (FP64)
    if asr:
        hv_res = torch.zeros((n, 3), device=device, dtype=torch.float64)
    else:
        node_in = torch.cat((nodes_final, charges[:, None]), dim=-1)
        if node_scale is not None:
            node_in = node_in * (1.0 + node_scale) + node_shift
        diag_res = head.node_head(node_in).reshape(n, 3, 3)
        diag_res = 0.5 * (diag_res + diag_res.transpose(-1, -2))
        hv_res = torch.bmm(diag_res.double(), v64[:, :, None]).squeeze(-1)

    offset = 0
    for ci, cj in _iter_undirected_chunks(n, pair_i, pair_j, chunk_pairs, device):
        m = len(ci)
        if cache_edges:
            e_ij = e_fwd_buf[offset : offset + m]
            e_ji = e_rev_buf[offset : offset + m]
        else:
            s = torch.cat((ci, cj))
            r = torch.cat((cj, ci))
            e_cur = compute_e0(s, r)
            for l_idx, layer in enumerate(layers):
                n_in = node_inputs_hist[l_idx]
                e_cur = e_cur + layer._edge_mlp(torch.cat((e_cur, n_in[s], n_in[r]), dim=-1))
            e_ij, e_ji = e_cur[:m], e_cur[m:]
            del e_cur

        delta = pos[ci] - pos[cj]
        dist = delta.norm(dim=-1, keepdim=True)
        unit = delta / dist
        rad = head.radial_embedding(dist)
        pres = torch.ones((m, 1), device=device, dtype=nodes_final.dtype)
        inp_ij = torch.cat((nodes_final[ci], nodes_final[cj], e_ij, unit, rad, charges[ci, None], charges[cj, None], pres), dim=-1)
        inp_ji = torch.cat((nodes_final[cj], nodes_final[ci], e_ji, -unit, rad, charges[cj, None], charges[ci, None], pres), dim=-1)

        f_ij = head.pair_residual(head.pair_adapter(inp_ij))
        f_ji = head.pair_residual(head.pair_adapter(inp_ji))
        if pair_scale is not None and use_ieee_readout(head, f_ij):
            from hip_orb.affine_readout import affine_readout

            owners = ci.new_zeros(m)
            def project(features):
                return affine_readout(features, ps, psh, owners, head.edge_head.weight,
                                      head.edge_head.bias).reshape(-1, 3, 3)

            b_ij, b_ji = project(f_ij), project(f_ji)
        else:
            if pair_scale is not None:
                f_ij = f_ij * (1.0 + pair_scale) + pair_shift
                f_ji = f_ji * (1.0 + pair_scale) + pair_shift
            b_ij = head.edge_head(f_ij).reshape(-1, 3, 3)
            b_ji = head.edge_head(f_ji).reshape(-1, 3, 3)
        blk = 0.5 * (b_ij + b_ji.transpose(-1, -2))
        if getattr(head, "readout_envelope", False):
            env_c = head.cutoff if head.cutoff is not None else head.radial_cutoff
            env = 0.5 * (torch.cos(torch.pi * dist / env_c) + 1.0) * (dist < env_c).to(dist.dtype)
            blk = blk * env[:, :, None]
        elif head.cutoff is not None:
            blk = torch.where((dist < head.cutoff)[:, :, None], blk, 0)

        blk64 = blk.double()
        blk64_t = blk64.transpose(-1, -2)
        if asr:
            dv = v64[cj] - v64[ci]
            hv_res.index_add_(0, ci, torch.bmm(blk64, dv[:, :, None]).squeeze(-1))
            hv_res.index_add_(0, cj, torch.bmm(blk64_t, (-dv)[:, :, None]).squeeze(-1))
        else:
            hv_res.index_add_(0, ci, torch.bmm(blk64, v64[cj, :, None]).squeeze(-1))
            hv_res.index_add_(0, cj, torch.bmm(blk64_t, v64[ci, :, None]).squeeze(-1))
        offset += m
        del e_ij, e_ji, inp_ij, inp_ji, f_ij, f_ji, b_ij, b_ji, blk, blk64, blk64_t

    if e_fwd_buf is not None:
        del e_fwd_buf, e_rev_buf

    # 6. Analytic fixed-charge Coulomb HVP
    if include_coulomb:
        coulomb = model.base.coulomb_module
        hv_coul = coulomb_hvp_chunked(
            pos,
            charges,
            v64,
            float(coulomb.coulomb_constant),
            coulomb.direct_coulomb_erf_damping_sigma,
            cutoff=coulomb_cutoff,
        )
        hv = hv_res + hv_coul
    else:
        hv = hv_res

    if return_diagnostics:
        diag = dict(
            natoms=n,
            num_pairs=int(num_pairs),
            mean_deg=float(2.0 * num_pairs / max(n, 1)),
            cutoff=eff_cutoff,
            asr=asr,
            n_final_rms=float(nodes_final.pow(2).mean().sqrt().item()),
        )
        return hv, diag
    return hv
