"""FP16/BF16/FP8-fused & Layer-0-factored frozen OrbMol-v2 backbone (`FusedOrbBackbone`)."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from hip_orb.fast.ops import factored_bb_l0_silu_op
from hip_orb.kernels.gemm import (
    _eval_tc_linear,
    _pack_tc_linear,
    _resolve_dtype,
    _resolve_linear_modes,
)

# ==============================================================================
# PART 1: FP16 / BF16-FUSED & LAYER-0-FACTORED ORBMOL-V2 BACKBONE
# ==============================================================================


def _norm_eps(eps: float | None, dtype: torch.dtype = torch.float32) -> float:
    return float(eps) if eps is not None else float(torch.finfo(torch.float32).eps)


def _extract_mlp_and_norm(seq_mod: nn.Module, lin_mode: str, device: torch.device, *, with_bwd: bool = False):
    """Extract packed linear layers, activation type, and FP32 final norm from Orb's mlp_and_layer_norm."""
    mlp = seq_mod.mlp
    norm = seq_mod.layer_norm
    linears: list[dict[str, Any]] = []
    raw_first: tuple[torch.Tensor, torch.Tensor | None] | None = None
    act_kind = "silu"
    for child in mlp.children():
        if isinstance(child, nn.Linear):
            if raw_first is None:
                raw_first = (
                    child.weight.detach().to(device=device, dtype=torch.float32),
                    child.bias.detach().to(device=device, dtype=torch.float32) if child.bias is not None else None,
                )
            linears.append(_pack_tc_linear(child.weight, child.bias, lin_mode, device=device, with_bwd=with_bwd))
        elif isinstance(child, nn.SiLU):
            act_kind = "silu"
        elif isinstance(child, nn.Softplus):
            act_kind = "ssp"

    is_rms = isinstance(norm, nn.RMSNorm)
    norm_w = norm.weight.detach().to(device=device, dtype=torch.float32).contiguous() if norm.weight is not None else None
    norm_b = (
        norm.bias.detach().to(device=device, dtype=torch.float32).contiguous()
        if (not is_rms and getattr(norm, "bias", None) is not None)
        else None
    )
    eps = _norm_eps(norm.eps)
    return linears, raw_first, act_kind, is_rms, norm_w, norm_b, eps


def _apply_act(x: torch.Tensor, act_kind: str) -> torch.Tensor:
    if act_kind == "silu":
        return F.silu(x)
    # Shifted softplus: softplus(x) - ln(2)
    return F.softplus(x) - 0.6931471805599453


def _eval_packed_mlp(
    x: torch.Tensor,
    linears: list[dict[str, Any]],
    act_kind: str,
    is_rms: bool,
    norm_w: torch.Tensor | None,
    norm_b: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    n_lin = len(linears)
    for idx, pack in enumerate(linears):
        x = _eval_tc_linear(x, pack, act=act_kind if (idx + 1 < n_lin) else "none")
    dim = (x.shape[-1],)
    if is_rms:
        return F.rms_norm(x, dim, norm_w, eps)
    return F.layer_norm(x, dim, norm_w, norm_b, eps)


class FusedOrbBackbone(nn.Module):
    """FP16/BF16-fused, Layer-0-factored, zero-sync inference engine for frozen OrbMol-v2."""

    def __init__(
        self,
        base_regressor: nn.Module,
        *,
        num_orb_layers: int = 3,
        backbone_dtype: str | torch.dtype = "fp16",
        lin_mode: str | None = None,
        edge_chunk: int = 262_144,
    ):
        super().__init__()
        self.dtype = _resolve_dtype(backbone_dtype)
        self.lin_mode = lin_mode if lin_mode is not None else _resolve_linear_modes(backbone_dtype, "fp32", "auto")[0]
        self.num_orb_layers = int(num_orb_layers)
        self.edge_chunk = int(edge_chunk)

        gns = base_regressor.model
        device = next(gns.parameters()).device
        self.latent_dim = int(gns.gnn_stacks[-1].latent_dim)
        self.n_stacks = len(gns.gnn_stacks)
        self.outer_product_with_cutoff = bool(gns.outer_product_with_cutoff)
        self.use_embedding = bool(gns.use_embedding)

        # 1. Edge featurization constants (Bessel + lmax=3 Spherical Harmonics)
        rbf = gns.rbf_transform
        if hasattr(rbf, "bessel_weights"):
            self.is_bessel = True
            self.r_max = float(rbf.r_max.item())
            self.register_buffer("bessel_weights", rbf.bessel_weights.detach().to(device=device, dtype=torch.float32))
            self.bessel_prefactor = float(rbf.prefactor.item())
        else:
            self.is_bessel = False
            self._fallback_rbf = rbf
            self.r_max = 6.0

        ang = gns.angular_transform
        self.is_sh_l3 = getattr(ang, "_lmax", None) == 3 and getattr(ang, "normalization", "") == "component"
        if not self.is_sh_l3:
            self._fallback_ang = ang

        sh_scales = torch.tensor(
            [1.0] + [math.sqrt(3.0)] * 3 + [math.sqrt(5.0)] * 5 + [math.sqrt(7.0)] * 7,
            device=device,
            dtype=torch.float32,
        )
        self.register_buffer("sh_scales", sh_scales)

        # 2. Node embedding & charge/spin conditioner (kept in FP32: tiny B and 118x256 tables)
        if self.use_embedding:
            self.register_buffer(
                "atom_emb_weight",
                gns.atom_emb.embeddings.weight.detach().to(device=device, dtype=torch.float32).contiguous(),
            )
        cond = gns.conditioner
        self.has_cond = cond is not None and bool(getattr(cond, "emits_node_embs", False))
        if self.has_cond:
            self.register_buffer("charge_sin_w", cond.charge_embedding.W.detach().to(device=device, dtype=torch.float32))
            self.register_buffer("spin_sin_w", cond.spin_embedding.W.detach().to(device=device, dtype=torch.float32))
            cond_ws = []
            cond_bs = []
            for st in gns.gnn_stacks:
                cond_ws.append(st._cond_node_proj.weight.detach().to(device=device, dtype=torch.float32))
                cond_bs.append(st._cond_node_proj.bias.detach().to(device=device, dtype=torch.float32))
            self.register_buffer("cond_all_w", torch.cat(cond_ws, dim=0).contiguous())
            self.register_buffer("cond_all_b", torch.cat(cond_bs, dim=0).contiguous())

        # 3. Encoder MLPs (with transposed backward packs for conservative forces F = -dE/dR)
        enc_n_lins, _, enc_n_act, enc_n_rms, enc_n_nw, enc_n_nb, enc_n_eps = _extract_mlp_and_norm(
            gns._encoder._node_fn, self.lin_mode, device, with_bwd=True
        )
        enc_e_lins, _, enc_e_act, enc_e_rms, enc_e_nw, enc_e_nb, enc_e_eps = _extract_mlp_and_norm(
            gns._encoder._edge_fn, self.lin_mode, device, with_bwd=True
        )
        self.enc_node = (enc_n_lins, enc_n_act, enc_n_rms, enc_n_nw, enc_n_nb, enc_n_eps)
        self.enc_edge = (enc_e_lins, enc_e_act, enc_e_rms, enc_e_nw, enc_e_nb, enc_e_eps)

        # 4. Pre-packed & Layer-0-factored GNS Interaction Stacks
        self.stacks: list[dict[str, Any]] = []
        d = self.latent_dim
        for st in gns.gnn_stacks:
            e_lins, e_first, e_act, e_rms, e_nw, e_nb, e_eps = _extract_mlp_and_norm(
                st._edge_mlp, self.lin_mode, device, with_bwd=True
            )
            n_lins, _, n_act, n_rms, n_nw, n_nb, n_eps = _extract_mlp_and_norm(
                st._node_mlp, self.lin_mode, device, with_bwd=True
            )
            assert e_first is not None
            w0_f, b0_f = e_first
            # w0_f has shape (hidden, 3*d) operating on [edges (d), nodes[senders] (d), nodes[receivers] (d)]
            can_factor = w0_f.shape[1] == 3 * d and e_act == "silu"
            w_e_pack = (
                _pack_tc_linear(w0_f[:, :d], b0_f, self.lin_mode, device=device, with_bwd=True)
                if can_factor
                else None
            )
            w_sr_pack = (
                _pack_tc_linear(
                    torch.cat((w0_f[:, d : 2 * d], w0_f[:, 2 * d : 3 * d]), dim=0),
                    None,
                    self.lin_mode,
                    device=device,
                    with_bwd=True,
                )
                if can_factor
                else None
            )

            # 2-column scalar attention gates (<0.1% of backbone FLOPs) run in exact FP32
            w_attn = torch.cat(
                (
                    st._receive_attn.weight.detach().to(device=device, dtype=torch.float32),
                    st._send_attn.weight.detach().to(device=device, dtype=torch.float32),
                ),
                dim=0,
            ).contiguous()
            b_attn = torch.cat(
                (
                    st._receive_attn.bias.detach().to(device=device, dtype=torch.float32),
                    st._send_attn.bias.detach().to(device=device, dtype=torch.float32),
                ),
                dim=0,
            ).contiguous()

            self.stacks.append(
                {
                    "can_factor": can_factor,
                    "w_e": w_e_pack,
                    "w_sr": w_sr_pack,
                    "e_lins": e_lins,
                    "e_act": e_act,
                    "e_rms": e_rms,
                    "e_nw": e_nw,
                    "e_nb": e_nb,
                    "e_eps": e_eps,
                    "n_lins": n_lins,
                    "n_act": n_act,
                    "n_rms": n_rms,
                    "n_nw": n_nw,
                    "n_nb": n_nb,
                    "n_eps": n_eps,
                    "w_attn": w_attn,
                    "b_attn": b_attn,
                    "distance_cutoff": bool(st._distance_cutoff),
                }
            )

        # 5. Charge & Energy Heads (kept in FP32 for exact molecular charge neutrality!)
        self.has_charges = "latent_charges" in base_regressor.heads
        if self.has_charges:
            q_head = base_regressor.heads["latent_charges"]
            self.q_enforce_total = bool(q_head.enforce_total_charge)
            self.q_scale = float(q_head.charge_scale)
            self.q_linears: list[tuple[torch.Tensor, torch.Tensor | None]] = []
            self.q_act = "silu"
            for child in q_head.mlp.children():
                if isinstance(child, nn.Linear):
                    self.q_linears.append(
                        (
                            child.weight.detach().to(device=device, dtype=torch.float32).contiguous(),
                            child.bias.detach().to(device=device, dtype=torch.float32).contiguous()
                            if child.bias is not None
                            else None,
                        )
                    )
                elif isinstance(child, nn.Softplus):
                    self.q_act = "ssp"

        e_name = getattr(base_regressor, "energy_name", "energy")
        e_head = base_regressor.heads[e_name]
        self.e_linears: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        self.e_act = "silu"
        for child in e_head.mlp.children():
            if isinstance(child, nn.Linear):
                self.e_linears.append(
                    (
                        child.weight.detach().to(device=device, dtype=torch.float32).contiguous(),
                        child.bias.detach().to(device=device, dtype=torch.float32).contiguous()
                        if child.bias is not None
                        else None,
                    )
                )
            elif isinstance(child, nn.Softplus):
                self.e_act = "ssp"
        self.e_std = float(torch.sqrt(e_head.normalizer.bn.running_var).item())
        self.e_mean = float(e_head.normalizer.bn.running_mean.item())
        self.e_is_charge_cond = hasattr(e_head, "_use_spins")
        self.e_atom_avg = bool(getattr(e_head, "atom_avg", True))
        self.e_node_agg = str(getattr(e_head, "node_aggregation", "mean"))
        if hasattr(e_head, "reference") and hasattr(e_head.reference, "linear"):
            self.register_buffer(
                "e_ref_table",
                e_head.reference.linear.weight.detach().reshape(-1).to(device=device, dtype=torch.float64).contiguous(),
            )
        else:
            self.register_buffer("e_ref_table", torch.zeros(118, device=device, dtype=torch.float64))

        coulomb = getattr(base_regressor, "coulomb_module", None)
        self.coulomb_constant = float(coulomb.coulomb_constant) if coulomb is not None else 14.3996
        self.coulomb_sigma = (
            coulomb.direct_coulomb_erf_damping_sigma if coulomb is not None else None
        )
        self.zbl_module = (
            getattr(base_regressor, "pair_repulsion_fn", None)
            if getattr(base_regressor, "pair_repulsion", False)
            else None
        )
        if self.zbl_module is not None:
            self.zbl_a_pref = float(self.zbl_module.a_prefactor.item())
            self.zbl_a_exp = float(self.zbl_module.a_exp.item())
            self.zbl_p_val = float(int(self.zbl_module.p.item()))
            self.zbl_node_agg = str(getattr(self.zbl_module, "node_aggregation", "sum"))
            self.register_buffer(
                "zbl_cov_radii", self.zbl_module.covalent_radii.detach().to(device=device, dtype=torch.float64)
            )
            self.register_buffer(
                "zbl_c_vec", self.zbl_module.c.detach().to(device=device, dtype=torch.float64).reshape(-1, 1)
            )
            self.register_buffer(
                "zbl_d_vec", self.zbl_module.d.detach().to(device=device, dtype=torch.float64).reshape(-1, 1)
            )
            self.register_buffer("zbl_eye64", torch.eye(3, device=device, dtype=torch.float64))

    def _featurize_edges(
        self,
        vectors: torch.Tensor,
        edge_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-tensor zero-TorchScript Bessel x lmax=3 SH edge featurization + poly4 cutoff."""
        e_count = vectors.shape[0]
        if e_count == 0:
            return (
                vectors.new_empty((0, 128 if self.outer_product_with_cutoff else 23), dtype=torch.float32),
                vectors.new_empty((0, 1), dtype=torch.float32),
            )
        v32 = vectors.float()
        r2 = (v32 * v32).sum(dim=-1)
        has_len = r2 > 1e-24
        safe_r2 = torch.where(has_len, r2, torch.ones_like(r2))
        lengths = torch.where(has_len, torch.sqrt(safe_r2), torch.zeros_like(r2))
        in_cut = has_len & (lengths < 6.0)
        if edge_valid is not None:
            in_cut = in_cut & edge_valid

        u = lengths * (1.0 / 6.0)
        u2 = u * u
        u4 = u2 * u2
        env = 1.0 - u4 * (15.0 - u * (24.0 - 10.0 * u))
        cutoff32 = torch.where(in_cut, env, torch.zeros_like(env)).unsqueeze(-1)

        safe_len = torch.where(lengths > 1e-12, lengths, torch.ones_like(lengths))
        inv_len = torch.where(lengths > 1e-12, 1.0 / safe_len, torch.zeros_like(lengths))

        if self.is_bessel:
            rbfs = (self.bessel_prefactor * inv_len[:, None]) * torch.sin(
                lengths[:, None] * self.bessel_weights[None, :]
            )
        else:
            rbfs = self._fallback_rbf(safe_len)

        if self.is_sh_l3:
            unit = v32 * inv_len[:, None]
            x, y, z = unit[:, 0], unit[:, 1], unit[:, 2]
            s3 = 1.7320508075688772
            s5 = 2.23606797749979
            s5_6 = 0.9128709291752769
            s3_8 = 0.6123724356957945

            sh0 = torch.ones_like(x)
            sh2_0 = s3 * x * z
            sh2_1 = s3 * x * y
            y2 = y * y
            x2z2 = x * x + z * z
            sh2_2 = y2 - 0.5 * x2z2
            sh2_3 = s3 * y * z
            sh2_4 = (0.5 * s3) * (z * z - x * x)

            t_4y2_x2z2 = 4.0 * y2 - x2z2
            sh3_0 = s5_6 * (sh2_0 * z + sh2_4 * x)
            sh3_1 = s5 * sh2_0 * y
            sh3_2 = s3_8 * t_4y2_x2z2 * x
            sh3_3 = 0.5 * y * (2.0 * y2 - 3.0 * x2z2)
            sh3_4 = s3_8 * z * t_4y2_x2z2
            sh3_5 = s5 * sh2_4 * y
            sh3_6 = s5_6 * (sh2_4 * z - sh2_0 * x)

            sh = torch.stack(
                (
                    sh0,
                    x,
                    y,
                    z,
                    sh2_0,
                    sh2_1,
                    sh2_2,
                    sh2_3,
                    sh2_4,
                    sh3_0,
                    sh3_1,
                    sh3_2,
                    sh3_3,
                    sh3_4,
                    sh3_5,
                    sh3_6,
                ),
                dim=-1,
            ) * self.sh_scales[None, :]
        else:
            sh = self._fallback_ang(v32)

        if self.outer_product_with_cutoff:
            feat32 = ((cutoff32 * rbfs)[:, :, None] * sh[:, None, :]).reshape(e_count, -1)
        else:
            feat32 = torch.cat((rbfs, sh), dim=-1)
        return feat32, cutoff32

    def _condition_systems(self, total_charge: torch.Tensor, spin_mult: torch.Tensor) -> torch.Tensor:
        """Compute (B, n_stacks, latent_dim) additive node conditioning on B system rows."""
        q_proj = total_charge.float()[:, None] * self.charge_sin_w[None, :] * (2.0 * math.pi)
        q_emb = torch.cat((torch.sin(q_proj), torch.cos(q_proj)), dim=-1)

        s_f = spin_mult.float()
        s_proj = s_f[:, None] * self.spin_sin_w[None, :] * (2.0 * math.pi)
        s_emb = torch.cat((torch.sin(s_proj), torch.cos(s_proj)), dim=-1)
        s_emb = torch.where((s_f == 0.0)[:, None], torch.zeros_like(s_emb), s_emb)

        combined = torch.cat((q_emb, s_emb), dim=-1)
        all_proj = F.linear(combined, self.cond_all_w, self.cond_all_b)
        return all_proj.reshape(-1, self.n_stacks, self.latent_dim)

    def _eval_edge_fn_chunked(self, edge_feats: torch.Tensor, allow_chunk: bool) -> torch.Tensor:
        e_count = edge_feats.shape[0]
        if (not allow_chunk) or e_count <= self.edge_chunk:
            return _eval_packed_mlp(edge_feats, *self.enc_edge)
        out = edge_feats.new_empty((e_count, self.latent_dim), dtype=torch.float32)
        for st in range(0, e_count, self.edge_chunk):
            ed = min(st + self.edge_chunk, e_count)
            out[st:ed] = _eval_packed_mlp(edge_feats[st:ed], *self.enc_edge)
        return out

    def forward_core(
        self,
        atomic_numbers: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
        vectors: torch.Tensor,
        node_owner: torch.Tensor,
        sizes_gpu: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        *,
        edge_valid: torch.Tensor | None = None,
        n_active_bb: torch.Tensor | None = None,
        atom_valid: torch.Tensor | None = None,
        allow_chunk: bool = True,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run complete OrbMol-v2 feature extraction returning (orb_node_layers, edges, charges, per_atom_energy).

        Respects outer `torch.no_grad()` (pure Hessian inference) vs `torch.enable_grad()` (conservative forces!).
        """
        n_atoms = int(atomic_numbers.shape[0])
        e_count = int(senders.shape[0])
        b_mols = int(sizes_gpu.shape[0])
        grad_on = torch.is_grad_enabled() and vectors.requires_grad
        empty_act = atomic_numbers.new_empty((0,), dtype=torch.int32)
        act_arg = n_active_bb if (n_active_bb is not None and n_active_bb.numel() > 0) else empty_act

        # 1. Node & Edge Encoding
        node_in = self.atom_emb_weight.index_select(0, atomic_numbers.long())
        nodes = _eval_packed_mlp(node_in, *self.enc_node)

        grad_ckpt = bool(grad_on and allow_chunk and e_count > self.edge_chunk)
        if grad_ckpt:
            from torch.utils.checkpoint import checkpoint as _ckpt

            def _enc_tile(v_tile: torch.Tensor):
                ei_t, co_t = self._featurize_edges(v_tile, edge_valid=None)
                ed_t = _eval_packed_mlp(ei_t, *self.enc_edge)
                return ed_t, co_t

            e_parts: list[torch.Tensor] = []
            c_parts: list[torch.Tensor] = []
            for st in range(0, e_count, self.edge_chunk):
                ed = min(st + self.edge_chunk, e_count)
                ed_c, co_c = _ckpt(_enc_tile, vectors[st:ed], use_reentrant=False)
                if edge_valid is not None:
                    ev_c = edge_valid[st:ed].unsqueeze(-1)
                    ed_c = torch.where(ev_c, ed_c, torch.zeros_like(ed_c))
                    co_c = torch.where(ev_c, co_c, torch.zeros_like(co_c))
                e_parts.append(ed_c)
                c_parts.append(co_c)
            edges = torch.cat(e_parts, dim=0)
            cutoff = torch.cat(c_parts, dim=0)
        else:
            feat_fn = (
                self._compiled_featurize_dyn
                if (allow_chunk and (not grad_on) and getattr(self, "_compiled_featurize_dyn", None) is not None)
                else self._featurize_edges
            )
            edge_in, cutoff = feat_fn(vectors, edge_valid=edge_valid)
            edges = self._eval_edge_fn_chunked(edge_in, allow_chunk=(allow_chunk and not grad_on))

        cond_sys = (
            self._condition_systems(total_charge, spin_multiplicity)
            if self.has_cond
            else None
        )

        # 2. 5 GNS Interaction Layers with Layer-0 Factoring & FP32 Scatter Accumulation
        captured: list[torch.Tensor] = []
        send_l = senders.long()
        recv_l = receivers.long()
        d = self.latent_dim

        for idx, st_cfg in enumerate(self.stacks):
            if cond_sys is not None:
                nodes = nodes + cond_sys[:, idx, :].index_select(0, node_owner)

            if e_count > 0:
                attns = torch.sigmoid(F.linear(edges, st_cfg["w_attn"], st_cfg["b_attn"]))
                if st_cfg["distance_cutoff"]:
                    attns = attns * cutoff
                elif edge_valid is not None:
                    attns = torch.where(edge_valid.unsqueeze(-1), attns, torch.zeros_like(attns))
                recv_attn = attns[:, 0:1]
                send_attn = attns[:, 1:2]

                if st_cfg["can_factor"]:
                    node_sr = _eval_tc_linear(nodes, st_cfg["w_sr"])
                    h_mid = node_sr.shape[1] // 2
                    proj_s = node_sr[:, :h_mid]
                    proj_r = node_sr[:, h_mid:]
                    _, p_l1, p_l2 = st_cfg["e_lins"]

                    if grad_ckpt:
                        from torch.utils.checkpoint import checkpoint as _ckpt

                        def _edge_upd_tile(
                            e_tile: torch.Tensor,
                            ps_all: torch.Tensor,
                            pr_all: torch.Tensor,
                            s_tile: torch.Tensor,
                            r_tile: torch.Tensor,
                            _sc=st_cfg,
                            _l1=p_l1,
                            _l2=p_l2,
                        ) -> torch.Tensor:
                            pe = _eval_tc_linear(e_tile, _sc["w_e"])
                            h1_t = F.silu(pe + ps_all.index_select(0, s_tile) + pr_all.index_select(0, r_tile))
                            h2_t = _eval_tc_linear(h1_t, _l1, act="silu")
                            re_t = _eval_tc_linear(h2_t, _l2)
                            return (
                                F.rms_norm(re_t, (d,), _sc["e_nw"], _sc["e_eps"])
                                if _sc["e_rms"]
                                else F.layer_norm(re_t, (d,), _sc["e_nw"], _sc["e_nb"], _sc["e_eps"])
                            )

                        upd_parts: list[torch.Tensor] = []
                        for c_st in range(0, e_count, self.edge_chunk):
                            c_ed = min(c_st + self.edge_chunk, e_count)
                            u_c = _ckpt(
                                _edge_upd_tile,
                                edges[c_st:c_ed],
                                proj_s,
                                proj_r,
                                send_l[c_st:c_ed],
                                recv_l[c_st:c_ed],
                                use_reentrant=False,
                            )
                            if edge_valid is not None:
                                u_c = torch.where(edge_valid[c_st:c_ed].unsqueeze(-1), u_c, torch.zeros_like(u_c))
                            upd_parts.append(u_c)
                        upd_edges = torch.cat(upd_parts, dim=0)
                    elif grad_on:
                        pre_e = _eval_tc_linear(edges, st_cfg["w_e"])
                        z_l0 = pre_e + proj_s.index_select(0, send_l) + proj_r.index_select(0, recv_l)
                        h1 = F.silu(z_l0)
                        if edge_valid is not None:
                            h1 = torch.where(edge_valid.unsqueeze(-1), h1, torch.zeros_like(h1))
                        h2 = _eval_tc_linear(h1, p_l1, act="silu")
                        raw_e = _eval_tc_linear(h2, p_l2)
                        upd_edges = (
                            F.rms_norm(raw_e, (d,), st_cfg["e_nw"], st_cfg["e_eps"])
                            if st_cfg["e_rms"]
                            else F.layer_norm(raw_e, (d,), st_cfg["e_nw"], st_cfg["e_nb"], st_cfg["e_eps"])
                        )
                    elif (not allow_chunk) or e_count <= self.edge_chunk:
                        pre_e = _eval_tc_linear(edges, st_cfg["w_e"])
                        h1 = factored_bb_l0_silu_op(pre_e, proj_s, proj_r, senders, receivers, act_arg)
                        h2 = _eval_tc_linear(h1, p_l1, act="silu")
                        raw_e = _eval_tc_linear(h2, p_l2)
                        upd_edges = (
                            F.rms_norm(raw_e, (d,), st_cfg["e_nw"], st_cfg["e_eps"])
                            if st_cfg["e_rms"]
                            else F.layer_norm(raw_e, (d,), st_cfg["e_nw"], st_cfg["e_nb"], st_cfg["e_eps"])
                        )
                    else:
                        upd_edges = edges.new_empty((e_count, d), dtype=torch.float32)
                        for c_st in range(0, e_count, self.edge_chunk):
                            c_ed = min(c_st + self.edge_chunk, e_count)
                            pre_e = _eval_tc_linear(edges[c_st:c_ed], st_cfg["w_e"])
                            h1 = factored_bb_l0_silu_op(
                                pre_e, proj_s, proj_r, senders[c_st:c_ed], receivers[c_st:c_ed], empty_act
                            )
                            h2 = _eval_tc_linear(h1, p_l1, act="silu")
                            raw_e = _eval_tc_linear(h2, p_l2)
                            upd_edges[c_st:c_ed] = (
                                F.rms_norm(raw_e, (d,), st_cfg["e_nw"], st_cfg["e_eps"])
                                if st_cfg["e_rms"]
                                else F.layer_norm(raw_e, (d,), st_cfg["e_nw"], st_cfg["e_nb"], st_cfg["e_eps"])
                            )
                else:
                    cat_e = torch.cat((edges, nodes.index_select(0, send_l), nodes.index_select(0, recv_l)), dim=-1)
                    upd_edges = _eval_packed_mlp(
                        cat_e,
                        st_cfg["e_lins"],
                        st_cfg["e_act"],
                        st_cfg["e_rms"],
                        st_cfg["e_nw"],
                        st_cfg["e_nb"],
                        st_cfg["e_eps"],
                    )

                # Accumulate incoming & outgoing edge messages & keep (N, 3*d) node_cat in FP32
                if grad_on:
                    recv_agg = torch.zeros((n_atoms, d), device=nodes.device, dtype=torch.float32).index_add(
                        0, recv_l, upd_edges * recv_attn
                    )
                    send_agg = torch.zeros((n_atoms, d), device=nodes.device, dtype=torch.float32).index_add(
                        0, send_l, upd_edges * send_attn
                    )
                else:
                    recv_agg = torch.zeros((n_atoms, d), device=nodes.device, dtype=torch.float32)
                    send_agg = torch.zeros((n_atoms, d), device=nodes.device, dtype=torch.float32)
                    recv_agg.index_add_(0, recv_l, upd_edges * recv_attn)
                    send_agg.index_add_(0, send_l, upd_edges * send_attn)
                node_cat = torch.cat((nodes, recv_agg, send_agg), dim=-1)
                edges = edges + upd_edges
            else:
                zeros_n = torch.zeros((n_atoms, 2 * d), device=nodes.device, dtype=torch.float32)
                node_cat = torch.cat((nodes, zeros_n), dim=-1)

            upd_nodes = _eval_packed_mlp(
                node_cat,
                st_cfg["n_lins"],
                st_cfg["n_act"],
                st_cfg["n_rms"],
                st_cfg["n_nw"],
                st_cfg["n_nb"],
                st_cfg["n_eps"],
            )
            nodes = nodes + upd_nodes
            if idx >= self.n_stacks - self.num_orb_layers:
                captured.append(nodes.float().detach())

        if edge_valid is not None and e_count > 0:
            edges_out = torch.where(
                edge_valid.unsqueeze(-1), edges.float().detach(), torch.zeros_like(edges, dtype=torch.float32)
            )
        else:
            edges_out = edges.float().detach()

        nodes_f32 = nodes.float()

        # 3. FP32 Charge & Per-Atom Energy Readouts (zero repeat_interleave syncs & 0-ULP Z=0 dummy masking!)
        sizes_f = sizes_gpu.float().clamp_min(1.0)
        if self.has_charges:
            q_x = nodes_f32
            for qi, (qw, qb) in enumerate(self.q_linears):
                q_x = F.linear(q_x, qw, qb)
                if qi + 1 < len(self.q_linears):
                    q_x = _apply_act(q_x, self.q_act)
            if atom_valid is not None:
                q_mask = atom_valid.unsqueeze(-1)
                q_x = torch.where(q_mask, q_x, torch.zeros_like(q_x))
            if self.q_enforce_total:
                if b_mols == 1:
                    mean_q_atom = q_x.sum(dim=0, keepdim=True) / sizes_f[:, None]
                    shift_q_atom = (total_charge.float() / sizes_f)[:, None]
                    q_x = q_x - mean_q_atom + shift_q_atom
                else:
                    sys_q = torch.zeros((b_mols, 1), device=nodes_f32.device, dtype=torch.float32).index_add(
                        0, node_owner, q_x
                    )
                    mean_q = sys_q / sizes_f[:, None]
                    shift_q = (total_charge.float() / sizes_f)[:, None]
                    q_x = q_x - mean_q.index_select(0, node_owner) + shift_q.index_select(0, node_owner)
                if atom_valid is not None:
                    q_x = torch.where(atom_valid.unsqueeze(-1), q_x, torch.zeros_like(q_x))
            q_lat = q_x * self.q_scale
            e_in = torch.cat((nodes_f32, q_lat), dim=-1)
            charges = q_lat.reshape(-1)
        else:
            e_in = nodes_f32
            charges = torch.zeros(n_atoms, device=nodes_f32.device, dtype=torch.float32)

        e_x = e_in
        for ei, (ew, eb) in enumerate(self.e_linears):
            e_x = F.linear(e_x, ew, eb)
            if ei + 1 < len(self.e_linears):
                e_x = _apply_act(e_x, self.e_act)
        per_atom_e = e_x.squeeze(-1) * self.e_std + self.e_mean
        if atom_valid is not None:
            per_atom_e = torch.where(atom_valid, per_atom_e, torch.zeros_like(per_atom_e))

        return captured, edges_out, charges, per_atom_e


