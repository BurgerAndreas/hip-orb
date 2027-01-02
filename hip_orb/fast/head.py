"""Compiled & static-shape CUDA-Graph inference for the HIP-Orb Cartesian head and RigidProjection."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from hip_orb.block_layout import assemble, layout
from hip_orb.fast.backbone import FusedOrbBackbone, _norm_eps
from hip_orb.fast.ops import (
    build_dst_csr_inference,
    compact_mask_static_functional,
    csr_mp_infer_op,
    equal_size_layout_cache,
    factored_head_gate_l0_silu_op,
    fused_assemble_equal_dense,
    undir_pair_block_v2_infer_op,
    undir_pair_cf_v2_infer_op,
    undir_pair_inv_v2_norm_infer_op,
)
from hip_orb.kernels.gemm import (
    _eval_packed_equiv_linear,
    _eval_tc_linear,
    _pack_equiv_linears,
    _pack_tc_linear,
    _resolve_dtype,
    _resolve_linear_modes,
)
from hip_orb.model import poly_envelope
from hip_orb.physics.coulomb import fixed_charge_blocks
from hip_orb.physics.zbl import zbl_pair_blocks

def _fast_decompose_3x3_and_p(h: torch.Tensor):
    x = h[:, :9, :]
    p = h[:, 9:12, :]
    s = (x[:, 0:1, :] + x[:, 4:5, :] + x[:, 8:9, :]) * (1.0 / 3.0)
    xt = x.reshape(-1, 3, 3, x.shape[-1]).transpose(1, 2).reshape_as(x)
    a_mat = 0.5 * (x - xt)
    s_mat = 0.5 * (x + xt)
    s_trless = torch.cat(
        (
            s_mat[:, 0:1, :] - s,
            s_mat[:, 1:4, :],
            s_mat[:, 4:5, :] - s,
            s_mat[:, 5:8, :],
            s_mat[:, 8:9, :] - s,
        ),
        dim=1,
    )
    return s, a_mat, s_trless, p


def _fast_equiv_rms_norm(
    h: torch.Tensor,
    g0: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    gp: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused O(3)-equivariant RMSNorm returning normalized h (in `out_dtype`) AND its FP32 decomposed components."""
    hf = h.float()
    target_dt = out_dtype if out_dtype is not None else h.dtype
    s, a_mat, s_mat, p = _fast_decompose_3x3_and_p(hf)
    rms0 = s.square().mean(dim=-1, keepdim=True).add(eps).rsqrt()
    rms1 = a_mat.square().sum(dim=1, keepdim=True).mean(dim=-1, keepdim=True).add(eps).rsqrt()
    rms2 = s_mat.square().sum(dim=1, keepdim=True).mean(dim=-1, keepdim=True).add(eps).rsqrt()
    rmsp = p.square().sum(dim=1, keepdim=True).mean(dim=-1, keepdim=True).add(eps).rsqrt()

    s_n = s * (rms0 * g0)
    a_n = a_mat * (rms1 * g1)
    sm_n = s_mat * (rms2 * g2)
    p_n = p * (rmsp * gp)
    x_out = a_n + sm_n
    hn32 = torch.cat(
        (
            x_out[:, 0:1, :] + s_n,
            x_out[:, 1:4, :],
            x_out[:, 4:5, :] + s_n,
            x_out[:, 5:8, :],
            x_out[:, 8:9, :] + s_n,
            p_n,
        ),
        dim=1,
    )
    return hn32.to(target_dt), s_n, a_n, sm_n, p_n


class FusedCartesianHeadInference(nn.Module):
    """Fused, factored, chunk-capable & CUDA-Graph-ready inference wrapper for CartesianTensorHIPHead (V2)."""

    def __init__(
        self,
        head: nn.Module,
        *,
        head_dtype: str | torch.dtype = "bf16",
        msg_lin_mode: str | None = None,
        ro_lin_mode: str | None = None,
        max_num_neighbors: int = 120,
        readout_pair_chunk: int = 65_536,
        msg_edge_chunk: int = 262_144,
        cf_mol_budget: int = 4_000_000,
        dynamic_atom_budget: int = 1400,
    ):
        super().__init__()
        if int(getattr(head, "readout_version", 1)) != 2:
            raise ValueError("FusedCartesianHeadInference requires Pure-Cartesian Readout V2")
        if bool(getattr(head, "born_huang_basis", False)) or bool(getattr(head, "charge_response_v2", False)):
            raise ValueError("FusedCartesianHeadInference targets standard V2; use eager head for V3 Born-Huang")

        device = next(head.parameters()).device
        self.head = head
        self.dtype = _resolve_dtype(head_dtype)
        _, auto_msg, auto_ro = _resolve_linear_modes("fp32", head_dtype, "auto", device=device)
        self.msg_lin_mode = msg_lin_mode if msg_lin_mode is not None else auto_msg
        self.ro_lin_mode = ro_lin_mode if ro_lin_mode is not None else auto_ro
        self.max_num_neighbors = int(max_num_neighbors)
        self.channels = int(head.channels)
        self.num_layers = int(head.num_layers)
        self.msg_cutoff = float(head.msg_cutoff)
        self.readout_cutoff = float(head.readout_cutoff)
        self.decay_scale = float(head.decay_scale)
        self.charge_flux_cutoff = float(head.charge_flux_cutoff)
        self.use_charge_flux = bool(head.use_charge_flux)
        self.use_zbl = bool(head.use_zbl)
        self.readout_pair_chunk = int(readout_pair_chunk)
        self.msg_edge_chunk = int(msg_edge_chunk)
        self.cf_mol_budget = int(cf_mol_budget)
        self.dynamic_atom_budget = int(dynamic_atom_budget)
        c = self.channels

        # Pre-pack message passing blocks:
        #   - Merged (src_lin, dst_lin) -> 2*C
        #   - Factored edge_mlp: RMSNorm(D_cond + 2*C) + Linear(D_cond + 2*C, 3*C) + SiLU + Linear(3*C, 8*C)
        #   - Merged FFN (lin_u, lin_w, lin_skip) -> 3*C
        self.msg_cond_dim = int(head.msg_radial.out_dim + 64 * 4 + 5)
        self.gate_inv_dim = 1.0 / float(self.msg_cond_dim + 2 * c)

        ec_ws_f32 = []
        self.block_packs: list[dict[str, Any]] = []
        for blk in head.blocks:
            rn = blk.edge_mlp[0]
            l0 = blk.edge_mlp[1]
            l1 = blk.edge_mlp[3]
            gamma = rn.weight.detach().float()
            g_ec = gamma[: self.msg_cond_dim]
            g_src = gamma[self.msg_cond_dim : self.msg_cond_dim + c]
            g_dst = gamma[self.msg_cond_dim + c :]

            w0_f = l0.weight.detach().float()  # (3*C, D_cond + 2*C)
            w_ec_eff = (w0_f[:, : self.msg_cond_dim] * g_ec[None, :]).contiguous()
            ec_ws_f32.append(w_ec_eff)

            w_src_eff = w0_f[:, self.msg_cond_dim : self.msg_cond_dim + c] * g_src[None, :]
            w_dst_eff = w0_f[:, self.msg_cond_dim + c :] * g_dst[None, :]
            w_tr_both = torch.cat((w_src_eff, w_dst_eff), dim=0).contiguous()

            ffn = blk.ffn
            s_l0 = ffn.scalar_mlp[0]
            s_l1 = ffn.scalar_mlp[2]

            self.block_packs.append(
                {
                    "inv_sqrt_deg": float(blk.inv_sqrt_deg),
                    "norm_g0": blk.norm.g0.detach().to(device=device, dtype=torch.float32),
                    "norm_g1": blk.norm.g1.detach().to(device=device, dtype=torch.float32),
                    "norm_g2": blk.norm.g2.detach().to(device=device, dtype=torch.float32),
                    "norm_gp": blk.norm.gp.detach().to(device=device, dtype=torch.float32),
                    "norm_eps": float(blk.norm.eps),
                    "sd_w": _pack_equiv_linears([blk.src_lin, blk.dst_lin], self.msg_lin_mode, device),
                    "agg_w": _pack_equiv_linears([blk.agg_lin], self.msg_lin_mode, device),
                    "gate_eps": _norm_eps(rn.eps),
                    "ec_pack": _pack_tc_linear(w_ec_eff, None, self.msg_lin_mode, device=device),
                    "w_tr_both": _pack_tc_linear(w_tr_both, None, self.msg_lin_mode, device=device),
                    "gate_b0": l0.bias.detach().to(device=device, dtype=torch.float32).contiguous(),
                    "gate_w1": _pack_tc_linear(l1.weight, l1.bias, self.msg_lin_mode, device=device),
                    "ffn_g0": ffn.norm.g0.detach().to(device=device, dtype=torch.float32),
                    "ffn_g1": ffn.norm.g1.detach().to(device=device, dtype=torch.float32),
                    "ffn_g2": ffn.norm.g2.detach().to(device=device, dtype=torch.float32),
                    "ffn_gp": ffn.norm.gp.detach().to(device=device, dtype=torch.float32),
                    "ffn_eps": float(ffn.norm.eps),
                    "uws_w": _pack_equiv_linears([ffn.lin_u, ffn.lin_w, ffn.lin_skip], self.msg_lin_mode, device),
                    "quad_w": _pack_equiv_linears([ffn.lin_quad], self.msg_lin_mode, device),
                    "s_l0": _pack_tc_linear(s_l0.weight, s_l0.bias, self.msg_lin_mode, device=device),
                    "s_l1": _pack_tc_linear(s_l1.weight, s_l1.bias, self.msg_lin_mode, device=device),
                }
            )

        self.ec_all_pack = _pack_tc_linear(torch.cat(ec_ws_f32, dim=0), None, self.msg_lin_mode, device=device)

        # Pre-pack node_init_mlp and orb_edge_proj in `ro_lin_mode` (folding RMSNorm gamma into orb_edge_proj!)
        self.orb_edge_eps = _norm_eps(head.orb_edge_norm.eps)
        self.orb_edge_proj_pack = _pack_tc_linear(
            head.orb_edge_proj.weight,
            head.orb_edge_proj.bias,
            self.ro_lin_mode,
            device=device,
            rms_weight=head.orb_edge_norm.weight,
            rms_eps=self.orb_edge_eps,
        )
        self.node_init_0 = _pack_tc_linear(
            head.node_init_mlp[0].weight, head.node_init_mlp[0].bias, self.ro_lin_mode, device=device
        )
        self.node_init_1 = _pack_tc_linear(
            head.node_init_mlp[2].weight, head.node_init_mlp[2].bias, self.ro_lin_mode, device=device
        )

        # Pre-pack Readout V2 weights: fold all 5 RMSNorm gammas into static W_eff!
        # (Eliminates 5 full-tensor F.rms_norm HBM passes AND prevents small gamma ~ 3e-5 from pushing FP16 subnormal!)
        ro = head.pair_readout
        self.b_scale = float(ro.b_scale)
        self.q_scale = float(ro.q_scale)
        self.ro_norm = (
            ro.norm.g0.detach().to(device=device, dtype=torch.float32),
            ro.norm.g1.detach().to(device=device, dtype=torch.float32),
            ro.norm.g2.detach().to(device=device, dtype=torch.float32),
            ro.norm.gp.detach().to(device=device, dtype=torch.float32),
            float(ro.norm.eps),
        )
        self.ro_lin_w = _pack_equiv_linears([ro.read_lin], self.ro_lin_mode, device)

        # Note: `inv_even` and `inv_odd` arrive already unit-RMS normalized from `undir_pair_inv_v2_norm_infer_op`,
        # so we fold `ro.even_norm.weight` / `ro.odd_norm.weight` into `W_eff` with `rms_eps=None` (0 extra passes!).
        self.ro_even_eps = _norm_eps(ro.even_norm.eps)
        self.ro_odd_eps = _norm_eps(ro.odd_norm.eps)
        self.ro_inv_e = _pack_tc_linear(
            ro.inv_even_proj.weight,
            ro.inv_even_proj.bias,
            self.ro_lin_mode,
            device=device,
            rms_weight=ro.even_norm.weight,
        )
        self.ro_inv_o = _pack_tc_linear(
            ro.inv_odd_proj.weight,
            None,
            self.ro_lin_mode,
            device=device,
            rms_weight=ro.odd_norm.weight,
        )

        self.ro_ce_eps = _norm_eps(ro.cond_even_mlp[0].eps)
        self.ro_ce_0 = _pack_tc_linear(
            ro.cond_even_mlp[1].weight,
            ro.cond_even_mlp[1].bias,
            self.ro_lin_mode,
            device=device,
            rms_weight=ro.cond_even_mlp[0].weight,
            rms_eps=self.ro_ce_eps,
        )
        self.ro_ce_1 = _pack_tc_linear(
            ro.cond_even_mlp[3].weight, ro.cond_even_mlp[3].bias, self.ro_lin_mode, device=device
        )

        self.ro_co_eps = _norm_eps(ro.cond_odd_norm.eps)
        self.ro_co = _pack_tc_linear(
            ro.cond_odd_proj.weight,
            None,
            self.ro_lin_mode,
            device=device,
            rms_weight=ro.cond_odd_norm.weight,
            rms_eps=self.ro_co_eps,
        )

        self.ro_mid_eps = _norm_eps(ro.mid_mlp[0].eps)
        self.ro_mid_0 = _pack_tc_linear(
            ro.mid_mlp[1].weight,
            ro.mid_mlp[1].bias,
            self.ro_lin_mode,
            device=device,
            rms_weight=ro.mid_mlp[0].weight,
            rms_eps=self.ro_mid_eps,
        )
        self.ro_mid_1 = _pack_tc_linear(ro.mid_mlp[3].weight, ro.mid_mlp[3].bias, self.ro_lin_mode, device=device)

        # Direct 2-column bond-stretch terms (+/-80 eV/A^2) run in exact FP32 (0.15% of out_sym FLOPs)
        self.ro_sym_direct_w = ro.out_sym.weight[:2].detach().to(device=device, dtype=torch.float32).contiguous()
        self.ro_sym_direct_b = ro.out_sym.bias[:2].detach().to(device=device, dtype=torch.float32).contiguous()
        self.ro_sym_body = _pack_tc_linear(
            ro.out_sym.weight[2:], ro.out_sym.bias[2:], self.ro_lin_mode, device=device
        )
        self.ro_asym = _pack_tc_linear(ro.out_asym.weight, ro.out_asym.bias, self.ro_lin_mode, device=device)
        if self.use_charge_flux and ro.out_cf is not None:
            self.has_ro_cf = True
            self.ro_cf_direct_w = ro.out_cf.weight[:1].detach().to(device=device, dtype=torch.float32).contiguous()
            self.ro_cf_direct_b = ro.out_cf.bias[:1].detach().to(device=device, dtype=torch.float32).contiguous()
            self.ro_cf_body = _pack_tc_linear(
                ro.out_cf.weight[1:], ro.out_cf.bias[1:], self.ro_lin_mode, device=device
            )
        else:
            self.has_ro_cf = False
            self.ro_cf_direct_w = None
            self.ro_cf_direct_b = None
            self.ro_cf_body = None

    def _run_node_ffn(self, h: torch.Tensor, bp: dict[str, Any]) -> torch.Tensor:
        c = self.channels
        n = h.shape[0]
        hn, s_n, a_n, sm_n, p_n = _fast_equiv_rms_norm(
            h, bp["ffn_g0"], bp["ffn_g1"], bp["ffn_g2"], bp["ffn_gp"], bp["ffn_eps"], out_dtype=torch.float32
        )
        uws = _eval_packed_equiv_linear(hn, bp["uws_w"])
        u = uws[:, :, :c]
        w = uws[:, :, c : 2 * c]
        skip = uws[:, :, 2 * c :]

        xu = u[:, :9, :].permute(0, 2, 1).reshape(n, c, 3, 3)
        xw = w[:, :9, :].permute(0, 2, 1).reshape(n, c, 3, 3)
        pu = u[:, 9:12, :].permute(0, 2, 1)
        pw = w[:, 9:12, :].permute(0, 2, 1)

        m_prod = torch.matmul(xu, xw) + pu[:, :, :, None] * pw[:, :, None, :]
        q_prod = torch.matmul(xu, pw.unsqueeze(-1)).squeeze(-1)

        tr_m = m_prod.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        dot_p = (pu * pw).sum(dim=-1)
        norm_a = a_n.square().sum(dim=1)
        norm_s = sm_n.square().sum(dim=1)
        norm_p = p_n.square().sum(dim=1)

        s_in = torch.cat((s_n.squeeze(1), norm_a, norm_s, norm_p, tr_m, dot_p), dim=-1)
        s_mid = _eval_tc_linear(s_in, bp["s_l0"], act="silu")
        d_tr, g1, g2, gp, gq = _eval_tc_linear(s_mid, bp["s_l1"]).chunk(5, dim=-1)

        quad_h = torch.cat((m_prod.reshape(n, c, 9), q_prod), dim=-1).permute(0, 2, 1).contiguous()
        quad_lin = _eval_packed_equiv_linear(quad_h, bp["quad_w"])
        mixed = skip + quad_lin * gq.unsqueeze(1)
        s_m, a_m, sm_m, p_m = _fast_decompose_3x3_and_p(mixed)

        s_new = s_m + d_tr.unsqueeze(1)
        x_body = a_m * g1.unsqueeze(1) + sm_m * g2.unsqueeze(1)
        delta = torch.cat(
            (
                x_body[:, 0:1, :] + s_new,
                x_body[:, 1:4, :],
                x_body[:, 4:5, :] + s_new,
                x_body[:, 5:8, :],
                x_body[:, 8:9, :] + s_new,
                p_m * gp.unsqueeze(1),
            ),
            dim=1,
        )
        return h.float() + delta

    def _run_message_blocks(
        self,
        h: torch.Tensor,
        m_src: torch.Tensor,
        m_dst: torch.Tensor,
        m_u: torch.Tensor,
        m_cond: torch.Tensor,
        m_env: torch.Tensor,
        dst_ptr: torch.Tensor,
        dst_eid: torch.Tensor,
        dst_src: torch.Tensor,
        *,
        n_active_msg: torch.Tensor | None = None,
        allow_chunk: bool = True,
    ) -> torch.Tensor:
        c = self.channels
        e_msg = int(m_src.shape[0])
        h_work = h.float()
        ffn_fn = (
            self._compiled_node_ffn_dyn
            if (allow_chunk and getattr(self, "_compiled_node_ffn_dyn", None) is not None)
            else self._run_node_ffn
        )
        if e_msg == 0:
            for bp in self.block_packs:
                h_work = ffn_fn(h_work, bp)
            return h_work

        empty_act = m_src.new_empty((0,), dtype=torch.int32)
        act_arg = n_active_msg if (n_active_msg is not None and n_active_msg.numel() > 0) else empty_act

        mc_f32 = m_cond.float()
        s_ec = mc_f32.square().sum(dim=-1)
        use_unchunked_ec = (not allow_chunk) or e_msg <= self.msg_edge_chunk
        ec_projs = (
            _eval_tc_linear(mc_f32, self.ec_all_pack).split(3 * c, dim=-1)
            if use_unchunked_ec
            else None
        )

        for li, bp in enumerate(self.block_packs):
            hn, s_n, _, _, _ = _fast_equiv_rms_norm(
                h_work, bp["norm_g0"], bp["norm_g1"], bp["norm_g2"], bp["norm_gp"], bp["norm_eps"], out_dtype=torch.float32
            )
            sd = _eval_packed_equiv_linear(hn, bp["sd_w"])
            u_node = sd[:, :, :c]
            v_node = sd[:, :, c:]

            tr32 = s_n.squeeze(1)
            s_tr = tr32.square().sum(dim=-1)
            tr_proj = _eval_tc_linear(tr32, bp["w_tr_both"])
            p_src = tr_proj[:, : 3 * c]
            p_dst = tr_proj[:, 3 * c :]

            scale = (m_env.float() * bp["inv_sqrt_deg"])[:, None, None]

            if use_unchunked_ec:
                assert ec_projs is not None
                g_mid = factored_head_gate_l0_silu_op(
                    ec_projs[li], s_ec, p_src, p_dst, s_tr, bp["gate_b0"],
                    m_src, m_dst, act_arg, self.gate_inv_dim, bp["gate_eps"],
                )
                gates = _eval_tc_linear(g_mid, bp["gate_w1"]).reshape(e_msg, 8, c) * scale
            else:
                gate_store_dt = (
                    torch.float32
                    if (self.msg_lin_mode == "fp32" or (self.msg_lin_mode == "fp16_ozaki2" and e_msg <= 2_097_152) or e_msg <= 1_048_576)
                    else self.dtype
                )
                gates = h_work.new_empty((e_msg, 8, c), dtype=gate_store_dt)
                for st in range(0, e_msg, self.msg_edge_chunk):
                    ed = min(st + self.msg_edge_chunk, e_msg)
                    ec_sub = _eval_tc_linear(mc_f32[st:ed], bp["ec_pack"])
                    g_mid = factored_head_gate_l0_silu_op(
                        ec_sub, s_ec[st:ed], p_src, p_dst, s_tr, bp["gate_b0"],
                        m_src[st:ed], m_dst[st:ed], empty_act, self.gate_inv_dim, bp["gate_eps"],
                    )
                    g_sub = _eval_tc_linear(g_mid, bp["gate_w1"]).reshape(ed - st, 8, c) * scale[st:ed]
                    gates[st:ed] = g_sub.to(gate_store_dt)

            agg = csr_mp_infer_op(u_node, v_node, gates, m_u, m_src, m_dst, dst_ptr, dst_eid, dst_src)
            h_work = _eval_packed_equiv_linear(agg, bp["agg_w"], residual=h_work)
            h_work = ffn_fn(h_work, bp)

        return h_work

    def _eval_pair_mlps_fast(
        self,
        inv_even: torch.Tensor,
        inv_odd: torch.Tensor,
        cond_even: torch.Tensor,
        cond_odd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ce = _eval_tc_linear(cond_even, self.ro_ce_0, act="silu")
        c_bias, c_gate = _eval_tc_linear(ce, self.ro_ce_1).chunk(2, dim=-1)

        c_odd = _eval_tc_linear(cond_odd, self.ro_co)

        gate = 1.0 + c_gate
        h_plus = (_eval_tc_linear(inv_even, self.ro_inv_e) + c_bias) * gate
        h_minus = (_eval_tc_linear(inv_odd, self.ro_inv_o) + c_odd) * gate

        z_both = F.silu(torch.cat((h_plus + h_minus, h_plus - h_minus), dim=0))
        zm = _eval_tc_linear(z_both, self.ro_mid_0, act="silu")
        z_both = _eval_tc_linear(zm, self.ro_mid_1, residual=z_both)

        z_ij, z_ji = z_both.chunk(2, dim=0)
        z_plus = 0.5 * (z_ij + z_ji)

        direct = F.linear(z_plus, self.ro_sym_direct_w, self.ro_sym_direct_b)
        w_sym = _eval_tc_linear(z_plus, self.ro_sym_body)
        w_asym = _eval_tc_linear(z_both, self.ro_asym)
        return direct, w_sym, w_asym, z_ij, z_ji

    def _eval_cf_from_z(
        self,
        hp: torch.Tensor,
        z_cf_ij: torch.Tensor,
        z_cf_ji: torch.Tensor,
        cf_i: torch.Tensor,
        cf_j: torch.Tensor,
        cf_r: torch.Tensor,
        cf_u: torch.Tensor,
        cf_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_cf = int(cf_i.shape[0])
        z_cat = torch.cat((z_cf_ij.float(), z_cf_ji.float()), dim=0)
        d_both = F.linear(z_cat, self.ro_cf_direct_w, self.ro_cf_direct_b)
        d_ij, d_ji = d_both.split(p_cf, dim=0)
        w_both = _eval_tc_linear(z_cat, self.ro_cf_body)
        w_ij, w_ji = w_both.split(p_cf, dim=0)
        w_cf = torch.cat((w_ij, w_ji), dim=-1)
        q_ij, q_ji = undir_pair_cf_v2_infer_op(hp, w_cf, cf_i, cf_j, cf_u)
        u32 = cf_u.float()
        q_ij = q_ij * self.q_scale + d_ij * u32
        q_ji = q_ji * self.q_scale - d_ji * u32
        cf_env = poly_envelope(cf_r.float(), self.charge_flux_cutoff)
        if cf_valid is not None:
            cf_env = torch.where(cf_valid, cf_env, torch.zeros_like(cf_env))
        q_ij_env = q_ij * cf_env[:, None]
        q_ji_env = q_ji * cf_env[:, None]
        return (
            torch.cat((cf_i, cf_j), dim=0),
            torch.cat((cf_j, cf_i), dim=0),
            torch.cat((q_ij_env, q_ji_env), dim=0),
        )

    def _charge_flux_equal_batched(
        self,
        positions: torch.Tensor,
        charges: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        node_owner: torch.Tensor,
        local_atom: torch.Tensor,
        local_i: torch.Tensor,
        local_j: torch.Tensor,
        pair_mol: torch.Tensor,
        cf_src: torch.Tensor,
        cf_dst: torch.Tensor,
        cf_vec: torch.Tensor,
        constant: float,
        *,
        atom_valid: torch.Tensor | None = None,
        sizes_gpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized equal-size charge-flux polarization Hessian with automatic molecule sub-batching."""
        device = positions.device
        p_total = int(local_i.numel())
        n_total = b_mols * n_atoms
        if cf_src.numel() == 0 or n_atoms <= 1:
            return positions.new_zeros((p_total, 3, 3)), positions.new_zeros((n_total, 3, 3))

        pos = positions.float()
        q_all = charges.float()
        gv_all = cf_vec.float()
        k_const = float(constant)

        edge_mol = node_owner.index_select(0, cf_src)
        edge_la_s = local_atom.index_select(0, cf_src)
        edge_la_d = local_atom.index_select(0, cf_dst)

        d_idx = torch.arange(n_atoms, device=device, dtype=torch.long)
        off_mask_1 = (d_idx[:, None] != d_idx[None, :])[None, :, :]
        inv_n = 1.0 / float(n_atoms)
        av_b = atom_valid.reshape(b_mols, n_atoms) if atom_valid is not None else None
        inv_real_n_all = (
            (1.0 / sizes_gpu.float().clamp_min(1.0))[:, None, None, None]
            if sizes_gpu is not None
            else None
        )

        b_chunk = max(1, self.cf_mol_budget // max(n_atoms * n_atoms, 1))
        if b_chunk >= b_mols:
            diag_lin = (d_idx * n_atoms + d_idx)[None, :, None].expand(b_mols, n_atoms, 3)
            lin_e = (edge_mol * n_atoms + edge_la_s) * n_atoms + edge_la_d
            J = pos.new_zeros((b_mols * n_atoms * n_atoms, 3)).index_add(0, lin_e, gv_all).reshape(
                b_mols, n_atoms, n_atoms, 3
            )
            J = J.reshape(b_mols, n_atoms * n_atoms, 3).scatter(1, diag_lin, -J.sum(dim=2)).reshape(
                b_mols, n_atoms, n_atoms, 3
            )
            if av_b is not None and inv_real_n_all is not None:
                J = torch.where(
                    av_b[:, :, None, None],
                    J - J.sum(dim=1, keepdim=True) * inv_real_n_all,
                    torch.zeros_like(J),
                )
            else:
                J = J - J.sum(dim=1, keepdim=True) * inv_n

            pos_b = pos.reshape(b_mols, n_atoms, 3)
            q_b = q_all.reshape(b_mols, n_atoms)
            diff = pos_b[:, :, None, :] - pos_b[:, None, :, :]
            dist = diff.norm(dim=-1)
            pair_mask = off_mask_1 & av_b[:, :, None] & av_b[:, None, :] if av_b is not None else off_mask_1
            inv_r = torch.where(pair_mask, 1.0 / dist.clamp_min(1e-8), torch.zeros_like(dist))
            K_coul = k_const * inv_r
            inv_r3 = inv_r * inv_r * inv_r
            G_phi = k_const * q_b[:, None, :, None] * diff * inv_r3[:, :, :, None]
            G_phi = G_phi.reshape(b_mols, n_atoms * n_atoms, 3).scatter(
                1, diag_lin, -G_phi.sum(dim=2)
            ).reshape(b_mols, n_atoms, n_atoms, 3)

            J_mat = J.reshape(b_mols, n_atoms, 3 * n_atoms)
            G_mat = G_phi.reshape(b_mols, n_atoms, 3 * n_atoms)
            KJ = torch.bmm(K_coul, J_mat) + G_mat
            H_pol = torch.bmm(J_mat.transpose(1, 2), KJ) + torch.bmm(G_mat.transpose(1, 2), J_mat)
            H_flat = H_pol.reshape(b_mols, n_atoms, 3, n_atoms, 3).permute(0, 1, 3, 2, 4).contiguous().reshape(-1, 3, 3)

            lin_diag = (node_owner * n_atoms + local_atom) * n_atoms + local_atom
            diag_out = H_flat.index_select(0, lin_diag)
            lin_pair = (pair_mol.long() * n_atoms + local_i.long()) * n_atoms + local_j.long()
            off_out = H_flat.index_select(0, lin_pair)
            return off_out, diag_out

        # Sub-batched bmm path for B=128, N=200..350 (bounds VRAM to < 0.5 GiB with 4 bmm launches instead of 128!)
        p_single = n_atoms * (n_atoms - 1) // 2
        off_out = pos.new_zeros((p_total, 3, 3))
        diag_out = pos.new_zeros((n_total, 3, 3))
        li_single = local_i[:p_single].long()
        lj_single = local_j[:p_single].long()

        for m0 in range(0, b_mols, b_chunk):
            m1 = min(m0 + b_chunk, b_mols)
            bc = m1 - m0
            e_sub = torch.nonzero((edge_mol >= m0) & (edge_mol < m1), as_tuple=False).reshape(-1)
            if e_sub.numel() == 0:
                continue
            em = edge_mol.index_select(0, e_sub) - m0
            es = edge_la_s.index_select(0, e_sub)
            ed_a = edge_la_d.index_select(0, e_sub)
            egv = gv_all.index_select(0, e_sub)

            diag_lin = (d_idx * n_atoms + d_idx)[None, :, None].expand(bc, n_atoms, 3)
            lin_e = (em * n_atoms + es) * n_atoms + ed_a
            J = pos.new_zeros((bc * n_atoms * n_atoms, 3)).index_add(0, lin_e, egv).reshape(
                bc, n_atoms, n_atoms, 3
            )
            J = J.reshape(bc, n_atoms * n_atoms, 3).scatter(1, diag_lin, -J.sum(dim=2)).reshape(
                bc, n_atoms, n_atoms, 3
            )
            if av_b is not None and inv_real_n_all is not None:
                av_sub = av_b[m0:m1]
                J = torch.where(
                    av_sub[:, :, None, None],
                    J - J.sum(dim=1, keepdim=True) * inv_real_n_all[m0:m1],
                    torch.zeros_like(J),
                )
            else:
                J = J - J.sum(dim=1, keepdim=True) * inv_n

            pos_b = pos[m0 * n_atoms : m1 * n_atoms].reshape(bc, n_atoms, 3)
            q_b = q_all[m0 * n_atoms : m1 * n_atoms].reshape(bc, n_atoms)
            diff = pos_b[:, :, None, :] - pos_b[:, None, :, :]
            dist = diff.norm(dim=-1)
            pair_mask = (
                off_mask_1 & av_b[m0:m1, :, None] & av_b[m0:m1, None, :]
                if av_b is not None
                else off_mask_1
            )
            inv_r = torch.where(pair_mask, 1.0 / dist.clamp_min(1e-8), torch.zeros_like(dist))
            K_coul = k_const * inv_r
            inv_r3 = inv_r * inv_r * inv_r
            G_phi = k_const * q_b[:, None, :, None] * diff * inv_r3[:, :, :, None]
            G_phi = G_phi.reshape(bc, n_atoms * n_atoms, 3).scatter(
                1, diag_lin, -G_phi.sum(dim=2)
            ).reshape(bc, n_atoms, n_atoms, 3)

            J_mat = J.reshape(bc, n_atoms, 3 * n_atoms)
            G_mat = G_phi.reshape(bc, n_atoms, 3 * n_atoms)
            KJ = torch.bmm(K_coul, J_mat) + G_mat
            H_pol = torch.bmm(J_mat.transpose(1, 2), KJ) + torch.bmm(G_mat.transpose(1, 2), J_mat)
            H_flat = H_pol.reshape(bc, n_atoms, 3, n_atoms, 3).permute(0, 1, 3, 2, 4).contiguous().reshape(-1, 3, 3)

            bc_mols = torch.arange(bc, device=device, dtype=torch.long)
            lin_d = (bc_mols[:, None] * n_atoms + d_idx[None, :]) * n_atoms + d_idx[None, :]
            diag_out[m0 * n_atoms : m1 * n_atoms] = H_flat.index_select(0, lin_d.reshape(-1))
            if p_single > 0:
                lin_p = (bc_mols[:, None] * n_atoms + li_single[None, :]) * n_atoms + lj_single[None, :]
                off_out[m0 * p_single : m1 * p_single] = H_flat.index_select(0, lin_p.reshape(-1))

        return off_out, diag_out

    def _init_node_state(
        self,
        numbers: torch.Tensor,
        orb_node_layers: list[torch.Tensor],
        charges: torch.Tensor,
        per_atom_e: torch.Tensor,
        phi_c: torch.Tensor,
        efield: torch.Tensor,
        node_owner: torch.Tensor,
        sizes_gpu: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        head = self.head
        n_atoms = int(numbers.shape[0])
        device = numbers.device

        phi_scaled = phi_c * 0.1
        efield_scaled = efield * 0.1
        efield_norm = efield_scaled.norm(dim=-1, keepdim=True)
        nat_f = sizes_gpu.float().clamp_min(1.0)
        q_tot = total_charge.float() / nat_f
        s_tot = (spin_multiplicity.float() - 1.0) / nat_f

        z_emb = head.atom_emb(numbers)
        normed_orb = [
            norm(x * head.orb_node_gates[li].to(x.dtype))
            for li, (norm, x) in enumerate(zip(head.orb_node_norms, orb_node_layers, strict=True))
        ]
        scalar_in = torch.cat(
            (
                z_emb,
                *normed_orb,
                charges[:, None],
                per_atom_e.reshape(-1, 1) * 0.1,
                phi_scaled[:, None],
                efield_norm,
                q_tot.index_select(0, node_owner)[:, None],
                s_tot.index_select(0, node_owner)[:, None],
            ),
            dim=-1,
        )
        ni_mid = _eval_tc_linear(scalar_in, self.node_init_0, act="silu")
        h0_init, ep_scale, e2_scale = _eval_tc_linear(ni_mid, self.node_init_1).chunk(3, dim=-1)

        ee = efield_scaled[:, :, None] * efield_scaled[:, None, :]
        ee_tr = (efield_scaled.square().sum(dim=-1) * (1.0 / 3.0))[:, None, None]
        eye3 = torch.eye(3, device=device, dtype=torch.float32)[None]
        ee_trless = (ee - ee_tr * eye3).reshape(n_atoms, 9)

        x_init = ee_trless[:, :, None] * e2_scale[:, None, :]
        p_init = efield_scaled[:, :, None] * ep_scale[:, None, :]
        h = torch.cat(
            (
                x_init[:, 0:1, :] + h0_init[:, None, :],
                x_init[:, 1:4, :],
                x_init[:, 4:5, :] + h0_init[:, None, :],
                x_init[:, 5:8, :],
                x_init[:, 8:9, :] + h0_init[:, None, :],
                p_init,
            ),
            dim=1,
        )
        return h, z_emb, phi_scaled

    def _electrostatics_and_coulomb_from_geom(
        self,
        positions: torch.Tensor,
        charges: torch.Tensor,
        i_all: torch.Tensor,
        j_all: torch.Tensor,
        delta_ij: torch.Tensor,
        dist_ij: torch.Tensor,
        node_owner: torch.Tensor,
        sizes_gpu: torch.Tensor,
        constant: float,
        sigma: float | None,
        *,
        atom_valid: torch.Tensor | None = None,
        pair_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute centered (phi_c, efield) AND analytical fixed-charge Coulomb blocks in one distance pass."""
        n_atoms = int(positions.shape[0])
        b_mols = int(sizes_gpu.shape[0])
        device = positions.device
        phi = torch.zeros(n_atoms, device=device, dtype=torch.float32)
        efield = torch.zeros((n_atoms, 3), device=device, dtype=torch.float32)
        if i_all.numel() == 0:
            return (
                phi,
                efield,
                positions.new_zeros((0, 3, 3)),
                positions.new_zeros((n_atoms, 3, 3)),
            )

        # Note: delta_ij = pos[j] - pos[i], whereas pos[i] - pos[j] = -delta_ij
        r = dist_ij.clamp_min(1e-8)
        inv_r = torch.where(pair_valid, 1.0 / r, torch.zeros_like(r)) if pair_valid is not None else (1.0 / r)
        inv_r2 = inv_r * inv_r
        inv_r3 = inv_r2 * inv_r
        qi = charges.index_select(0, i_all)
        qj = charges.index_select(0, j_all)
        k = float(constant)

        phi.index_add_(0, i_all, k * qj * inv_r)
        phi.index_add_(0, j_all, k * qi * inv_r)
        phi_b = phi.reshape(b_mols, n_atoms // b_mols)
        if atom_valid is not None:
            av_b = atom_valid.reshape(b_mols, n_atoms // b_mols)
            phi_b = torch.where(av_b, phi_b, torch.zeros_like(phi_b))
            phi_mean = phi_b.sum(dim=1, keepdim=True) / sizes_gpu.float().clamp_min(1.0)[:, None]
            phi_c = torch.where(av_b, phi_b - phi_mean, torch.zeros_like(phi_b)).reshape(n_atoms)
        else:
            phi_c = (phi_b - phi_b.mean(dim=1, keepdim=True)).reshape(n_atoms)

        # E_i = sum k q_j (x_i - x_j) / r^3 = sum k q_j (-delta_ij) / r^3
        efield.index_add_(0, i_all, (-k * qj * inv_r3)[:, None] * delta_ij)
        efield.index_add_(0, j_all, (k * qi * inv_r3)[:, None] * delta_ij)

        # Fixed-charge damped/undamped Coulomb blocks reusing r & unit = -delta_ij * inv_r
        if sigma is None:
            first = -inv_r2
            second = 2.0 * inv_r3
        else:
            a = 1.0 / (float(sigma) * math.sqrt(2.0))
            ar = a * r
            erf_v = torch.erf(ar)
            deriv = (2.0 * a / math.sqrt(math.pi)) * torch.exp(-(ar * ar))
            first = deriv * inv_r - erf_v * inv_r2
            second = -2.0 * (a * a) * deriv - 2.0 * deriv * inv_r2 + 2.0 * erf_v * inv_r3

        unit = delta_ij * inv_r[:, None]  # u u^T is identical for +delta and -delta
        outer = unit[:, :, None] * unit[:, None, :]
        eye3 = torch.eye(3, device=device, dtype=torch.float32)[None]
        f_over_r = first * inv_r
        coul_ii = ((second - f_over_r)[:, None, None] * outer + f_over_r[:, None, None] * eye3) * (
            (k * qi * qj)[:, None, None]
        )
        coul_diag = torch.zeros((n_atoms, 3, 3), device=device, dtype=torch.float32)
        coul_diag.index_add_(0, i_all, coul_ii)
        coul_diag.index_add_(0, j_all, coul_ii)
        return phi_c, efield, -coul_ii, coul_diag

    @torch.no_grad()
    def forward_dynamic_equal(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        as_tensor: bool | str = True,
    ):
        """High-throughput dynamic-shape inference for equal-size batches (streamed so B=128, N=350 stays < 8 GiB VRAM)."""
        if (
            self.dynamic_atom_budget > 0
            and b_mols > 1
            and (b_mols * n_atoms) > self.dynamic_atom_budget
            and as_tensor != "pair-blocks"
        ):
            sub_b = max(1, self.dynamic_atom_budget // max(n_atoms, 1))
            if sub_b < b_mols:
                dim3 = 3 * n_atoms
                dense_out = positions.new_empty((b_mols, dim3, dim3))
                for m0 in range(0, b_mols, sub_b):
                    m1 = min(m0 + sub_b, b_mols)
                    a0, a1 = m0 * n_atoms, m1 * n_atoms
                    dense_out[m0:m1] = self._forward_dynamic_equal_tile(
                        backbone,
                        positions[a0:a1],
                        atomic_numbers[a0:a1],
                        total_charge[m0:m1],
                        spin_multiplicity[m0:m1],
                        m1 - m0,
                        n_atoms,
                        as_tensor=True,
                    )
                if as_tensor == "packed":
                    return dense_out.reshape(-1)
                if as_tensor:
                    return dense_out
                return list(dense_out.unbind(0))
        return self._forward_dynamic_equal_tile(
            backbone,
            positions,
            atomic_numbers,
            total_charge,
            spin_multiplicity,
            b_mols,
            n_atoms,
            as_tensor=as_tensor,
        )

    @torch.no_grad()
    def _forward_dynamic_equal_tile(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        as_tensor: bool | str = True,
    ):
        device = positions.device
        lay = equal_size_layout_cache(b_mols, n_atoms, str(device))
        i_all, j_all = lay["i"], lay["j"]
        node_owner = lay["node_owner"]
        sizes_gpu = lay["sizes_gpu"]
        n_total = b_mols * n_atoms
        p_all = int(i_all.numel())

        # 1. Single pairwise displacement & distance pass across all intramolecular pairs
        if p_all > 0:
            delta_ij = positions.index_select(0, j_all) - positions.index_select(0, i_all)
            dist_ij = delta_ij.norm(dim=-1)
        else:
            delta_ij = positions.new_empty((0, 3))
            dist_ij = positions.new_empty((0,))

        # 2. Filter < 12 A readout pairs and < 6 A backbone pairs from the SAME dist_ij
        read_idx = torch.nonzero(dist_ij < self.readout_cutoff, as_tuple=False).reshape(-1)
        n_read_u = int(read_idx.numel())
        ir = i_all.index_select(0, read_idx)
        jr = j_all.index_select(0, read_idx)
        dr = dist_ij.index_select(0, read_idx)
        delta_r = delta_ij.index_select(0, read_idx)
        ur = delta_r / dr.clamp_min(1e-8).unsqueeze(-1)

        bb_in_read = torch.nonzero(dr < 6.0, as_tuple=False).reshape(-1)
        p_bb = int(bb_in_read.numel())
        keep_raw_mask: torch.Tensor | None = None
        if p_bb > 0:
            bi = ir.index_select(0, bb_in_read)
            bj = jr.index_select(0, bb_in_read)
            bv = delta_r.index_select(0, bb_in_read)
            raw_s = torch.cat((bi, bj), dim=0)
            raw_r = torch.cat((bj, bi), dim=0)
            raw_v = torch.cat((bv, -bv), dim=0)

            # Enforce ForcefieldAtomsAdapter's exact per-sender `max_num_neighbors` (120) kNN cap when n_atoms > k+1
            need_knn = False
            if self.max_num_neighbors > 0 and n_atoms > self.max_num_neighbors + 1:
                deg = torch.zeros(n_total, device=device, dtype=torch.int32)
                deg.scatter_add_(0, raw_s, torch.ones_like(raw_s, dtype=torch.int32))
                need_knn = bool((deg > self.max_num_neighbors).any())

            if need_knn:
                bd = dr.index_select(0, bb_in_read)
                raw_d = torch.cat((bd, bd), dim=0)
                m_dir = int(raw_s.numel())
                d_bits = raw_d.float().clamp_min(0.0).view(torch.int32).to(torch.int64)
                key_sd = (raw_s.to(torch.int64) << 32) | d_bits
                order_sd = torch.argsort(key_sd, stable=True)
                s_sd = raw_s.index_select(0, order_sd)
                idx_sd = torch.arange(m_dir, device=device, dtype=torch.int64)
                is_first = torch.cat((idx_sd.new_ones(1, dtype=torch.bool), s_sd[1:] != s_sd[:-1]), dim=0)
                grp_start = torch.cummax(torch.where(is_first, idx_sd, idx_sd.new_zeros(1)), dim=0).values
                keep_sd = (idx_sd - grp_start) < self.max_num_neighbors
                kept_raw = order_sd.masked_select(keep_sd)
                keep_raw_mask = torch.zeros(m_dir, device=device, dtype=torch.bool)
                keep_raw_mask.index_fill_(0, kept_raw, True)

                sub_s = raw_s.index_select(0, kept_raw)
                sub_r = raw_r.index_select(0, kept_raw)
                sub_v = raw_v.index_select(0, kept_raw)
                sub_perm = torch.argsort(sub_s * n_total + sub_r, stable=True)
                bb_senders = sub_s.index_select(0, sub_perm)
                bb_receivers = sub_r.index_select(0, sub_perm)
                bb_vectors = sub_v.index_select(0, sub_perm)
                bb_to_raw = kept_raw.index_select(0, sub_perm)
            else:
                # Canonical (sender, receiver) sort + O(1) inverse scatter (zero searchsorted!)
                bb_to_raw = torch.argsort(raw_s * n_total + raw_r, stable=True)
                bb_senders = raw_s.index_select(0, bb_to_raw)
                bb_receivers = raw_r.index_select(0, bb_to_raw)
                bb_vectors = raw_v.index_select(0, bb_to_raw)
        else:
            bb_senders = i_all.new_empty((0,))
            bb_receivers = i_all.new_empty((0,))
            bb_vectors = positions.new_empty((0, 3))
            bb_to_raw = i_all.new_empty((0,))

        orb_layers, edges_final, charges, per_atom_e = backbone.forward_core(
            atomic_numbers, bb_senders, bb_receivers, bb_vectors,
            node_owner, sizes_gpu, total_charge, spin_multiplicity, allow_chunk=True,
        )
        e_sym_u = positions.new_zeros((n_read_u, 64))
        e_anti_u = positions.new_zeros((n_read_u, 64))
        pres_u = positions.new_zeros((n_read_u,))
        if p_bb > 0 and bb_senders.numel() > 0:
            gated_e = edges_final.float() * self.head.orb_edge_gate.float()
            bb_proj = _eval_tc_linear(gated_e, self.orb_edge_proj_pack)
            bb_raw = bb_proj.new_zeros((2 * p_bb, 64))
            bb_raw.index_copy_(0, bb_to_raw, bb_proj)
            e_ij_b = bb_raw[:p_bb]
            e_ji_b = bb_raw[p_bb:]
            e_sym_u.index_copy_(0, bb_in_read, 0.5 * (e_ij_b + e_ji_b))
            e_anti_u.index_copy_(0, bb_in_read, 0.5 * (e_ij_b - e_ji_b))
            if keep_raw_mask is not None:
                pres_b = torch.maximum(keep_raw_mask[:p_bb].float(), keep_raw_mask[p_bb:].float())
                pres_u.index_copy_(0, bb_in_read, pres_b)
            else:
                pres_u.index_fill_(0, bb_in_read, 1.0)

        # 3. Single-pass Electrostatics + Fixed-Charge Coulomb
        phi_c, efield, coul_off, coul_diag = self._electrostatics_and_coulomb_from_geom(
            positions, charges, i_all, j_all, delta_ij, dist_ij,
            node_owner, sizes_gpu, backbone.coulomb_constant, backbone.coulomb_sigma,
        )

        # 4. Initialize Node State & Run 3 Factored Message-Passing Blocks (< 7 A)
        numbers = atomic_numbers.long()
        h, z_emb, phi_scaled = self._init_node_state(
            numbers, orb_layers, charges, per_atom_e, phi_c, efield,
            node_owner, sizes_gpu, total_charge, spin_multiplicity,
        )

        msg_u = torch.nonzero(dr < self.msg_cutoff, as_tuple=False).reshape(-1)
        if msg_u.numel() > 0:
            mi, mj = ir.index_select(0, msg_u), jr.index_select(0, msg_u)
            mr, mu = dr.index_select(0, msg_u), ur.index_select(0, msg_u)
            m_src = torch.cat((mi, mj), dim=0)
            m_dst = torch.cat((mj, mi), dim=0)
            m_r = torch.cat((mr, mr), dim=0)
            m_u = torch.cat((mu, -mu), dim=0)
            m_env = poly_envelope(m_r, self.msg_cutoff)
            mr_rad = self.head.msg_radial(mr)
            e_sym_m = e_sym_u.index_select(0, msg_u)
            e_anti_m = e_anti_u.index_select(0, msg_u)
            pres_m = pres_u.index_select(0, msg_u)
            z_ms = z_emb.index_select(0, m_src)
            z_md = z_emb.index_select(0, m_dst)
            q_ms = charges.index_select(0, m_src)
            q_md = charges.index_select(0, m_dst)
            p_ms = phi_scaled.index_select(0, m_src)
            p_md = phi_scaled.index_select(0, m_dst)
            m_cond = torch.cat(
                (
                    torch.cat((mr_rad, mr_rad), dim=0),
                    z_ms,
                    z_md,
                    torch.cat((e_sym_m, e_sym_m), dim=0),
                    torch.cat((e_anti_m, -e_anti_m), dim=0),
                    q_ms[:, None],
                    q_md[:, None],
                    (q_ms * q_md)[:, None],
                    (p_ms - p_md)[:, None],
                    torch.cat((pres_m, pres_m), dim=0)[:, None],
                ),
                dim=-1,
            )
            dst_ptr, dst_eid, dst_src = build_dst_csr_inference(m_src, m_dst, n_total)
        else:
            m_src = i_all.new_empty((0,))
            m_dst = i_all.new_empty((0,))
            m_u = positions.new_empty((0, 3))
            m_cond = positions.new_empty((0, self.msg_cond_dim))
            m_env = positions.new_empty((0,))
            dst_ptr = torch.zeros(n_total + 1, device=device, dtype=torch.int32)
            dst_eid = dst_src = torch.empty(0, device=device, dtype=torch.int32)

        h_work = self._run_message_blocks(
            h, m_src, m_dst, m_u, m_cond, m_env, dst_ptr, dst_eid, dst_src, allow_chunk=True
        )

        # 5. Pair Readout V2 (Chunked over readout_pair_chunk when n_read_u > 65,536 so B=128 never OOMs!)
        hn_ro, _, _, _, _ = _fast_equiv_rms_norm(h_work, *self.ro_norm, out_dtype=torch.float32)
        hp = _eval_packed_equiv_linear(hn_ro, self.ro_lin_w)

        blocks = coul_off
        row_sum = positions.new_zeros((n_total, 3, 3))
        cf_srcs: list[torch.Tensor] = []
        cf_dsts: list[torch.Tensor] = []
        cf_vecs: list[torch.Tensor] = []
        empty_act = ir.new_empty((0,), dtype=torch.int32)
        eye3 = torch.eye(3, device=device, dtype=torch.float32)[None]

        if n_read_u > 0:
            for st in range(0, n_read_u, self.readout_pair_chunk):
                ed = min(st + self.readout_pair_chunk, n_read_u)
                ir_c = ir[st:ed]
                jr_c = jr[st:ed]
                dr_c = dr[st:ed]
                ur_c = ur[st:ed]
                z_ir = z_emb.index_select(0, ir_c)
                z_jr = z_emb.index_select(0, jr_c)
                q_ir = charges.index_select(0, ir_c)
                q_jr = charges.index_select(0, jr_c)
                p_ir = phi_scaled.index_select(0, ir_c)
                p_jr = phi_scaled.index_select(0, jr_c)

                cond_even = torch.cat(
                    (
                        self.head.read_radial(dr_c),
                        0.5 * (z_ir + z_jr),
                        e_sym_u[st:ed],
                        0.5 * (q_ir + q_jr)[:, None],
                        (q_ir * q_jr)[:, None],
                        pres_u[st:ed, None],
                    ),
                    dim=-1,
                )
                cond_odd = torch.cat(
                    (
                        0.5 * (z_ir - z_jr),
                        e_anti_u[st:ed],
                        0.5 * (q_ir - q_jr)[:, None],
                        (p_ir - p_jr)[:, None],
                    ),
                    dim=-1,
                )

                inv_e, inv_o = undir_pair_inv_v2_norm_infer_op(
                    hp, ir_c, jr_c, ur_c, empty_act, self.ro_even_eps, self.ro_odd_eps
                )
                pair_mlps_fn = getattr(self, "_compiled_pair_mlps_dyn", None) or self._eval_pair_mlps_fast
                direct, w_sym, w_asym, z_ij, z_ji = pair_mlps_fn(inv_e, inv_o, cond_even, cond_odd)
                b_mat = undir_pair_block_v2_infer_op(hp, w_sym, w_asym, ir_c, jr_c, ur_c) * self.b_scale

                u32 = ur_c.float()
                e2 = u32[:, :, None] * u32[:, None, :] - (1.0 / 3.0) * eye3
                b_mat = b_mat + direct[:, 0, None, None] * eye3 + direct[:, 1, None, None] * e2

                w_phys = (1.0 / (1.0 + (dr_c / self.decay_scale).pow(3))) * poly_envelope(
                    dr_c, self.readout_cutoff
                )
                act_blk = b_mat * w_phys[:, None, None]
                row_sum.index_add_(0, ir_c, act_blk)
                row_sum.index_add_(0, jr_c, act_blk.transpose(-1, -2))
                blocks.index_add_(0, read_idx[st:ed], act_blk)

                if self.use_charge_flux and self.has_ro_cf:
                    cf_sub = torch.nonzero(dr_c < self.charge_flux_cutoff, as_tuple=False).reshape(-1)
                    if cf_sub.numel() > 0:
                        cs, cd, cv = self._eval_cf_from_z(
                            hp,
                            z_ij.index_select(0, cf_sub),
                            z_ji.index_select(0, cf_sub),
                            ir_c.index_select(0, cf_sub),
                            jr_c.index_select(0, cf_sub),
                            dr_c.index_select(0, cf_sub),
                            ur_c.index_select(0, cf_sub),
                        )
                        cf_srcs.append(cs)
                        cf_dsts.append(cd)
                        cf_vecs.append(cv)

        diagonal = coul_diag - 0.5 * (row_sum + row_sum.transpose(-1, -2))

        # 6. Charge-Flux Polarization + Pre-Filtered (<6 A) ZBL
        if cf_srcs:
            pol_off, pol_diag = self._charge_flux_equal_batched(
                positions,
                charges,
                b_mols,
                n_atoms,
                node_owner,
                lay["local_atom"],
                lay["local_i"],
                lay["local_j"],
                lay["pair_mol"],
                torch.cat(cf_srcs, dim=0),
                torch.cat(cf_dsts, dim=0),
                torch.cat(cf_vecs, dim=0),
                backbone.coulomb_constant,
            )
            blocks = blocks + pol_off
            diagonal = diagonal + pol_diag

        if self.use_zbl and backbone.zbl_module is not None and p_bb > 0:
            # ZBL cutoff r_max = cov_r[Z_i] + cov_r[Z_j] <= 2 * 2.35 = 4.7 A < 6.0 A!
            # Evaluating ZBL only on the <6.0 A subset `bb_orig_idx` is 0-ULP bit-exact and 25x faster!
            bb_orig_idx = read_idx.index_select(0, bb_in_read)
            zbl_off_sub, zbl_diag = zbl_pair_blocks(
                positions,
                numbers,
                i_all.index_select(0, bb_orig_idx),
                j_all.index_select(0, bb_orig_idx),
                backbone.zbl_module,
                sizes=sizes_gpu,
                node_owner=node_owner,
            )
            blocks.index_add_(0, bb_orig_idx, zbl_off_sub)
            diagonal = diagonal + zbl_diag

        if as_tensor == "pair-blocks":
            return blocks, diagonal

        dense = fused_assemble_equal_dense(
            blocks, diagonal, lay["local_i"], lay["local_j"], lay["pair_mol"], b_mols, n_atoms
        )
        if as_tensor == "packed":
            return dense.reshape(-1)
        if as_tensor:
            return dense
        return list(dense.unbind(0))

    def _lookup_bb_fallback(self, edges_final, senders, receivers, ir, jr, n_total):
        gated_e = edges_final.float() * self.head.orb_edge_gate.float()
        bb_proj = _eval_tc_linear(gated_e, self.orb_edge_proj_pack)
        n_q = int(ir.numel())
        if senders.numel() == 0 or n_q == 0:
            z = bb_proj.new_zeros((n_q, 64))
            return z, z, bb_proj.new_zeros((n_q,))
        bb_keys, bb_order = (senders.long() * n_total + receivers.long()).sort()

        def _lk(a, b):
            q = a.long() * n_total + b.long()
            slot = torch.searchsorted(bb_keys, q).clamp_max(len(bb_keys) - 1)
            found = bb_keys.index_select(0, slot) == q
            f_idx = torch.nonzero(found, as_tuple=False).reshape(-1)
            val = bb_proj.new_zeros((n_q, 64))
            if f_idx.numel() > 0:
                val.index_copy_(0, f_idx, bb_proj.index_select(0, bb_order.index_select(0, slot.index_select(0, f_idx))))
            return val, found.float()

        e_ij, p_ij = _lk(ir, jr)
        e_ji, p_ji = _lk(jr, ir)
        return 0.5 * (e_ij + e_ji), 0.5 * (e_ij - e_ji), torch.maximum(p_ij, p_ji)

    # --------------------------------------------------------------------------
    # 100% STATIC-SHAPE ZERO-SYNC PIPELINE FOR END-TO-END CUDA GRAPH CAPTURE
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def forward_static_equal(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        cap_read_u: int,
        cap_msg_u: int,
        cap_bb_u: int,
        overflow_flag: torch.Tensor | None = None,
        *,
        lay: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        dense, ov_total = self.forward_static_equal_functional(
            backbone,
            positions,
            atomic_numbers,
            total_charge,
            spin_multiplicity,
            b_mols,
            n_atoms,
            cap_read_u,
            cap_msg_u,
            cap_bb_u,
            lay=lay,
        )
        if overflow_flag is not None:
            overflow_flag.copy_(ov_total)
        return dense

    @torch.no_grad()
    def forward_static_equal_functional(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        cap_read_u: int,
        cap_msg_u: int,
        cap_bb_u: int,
        *,
        lay: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """100% static-shape, purely functional zero-sync forward returning `(dense_hessians, overflow_count)`."""
        device = positions.device
        if lay is None:
            lay = equal_size_layout_cache(b_mols, n_atoms, str(device))
        i_all, j_all = lay["i"], lay["j"]
        node_owner = lay["node_owner"]
        sizes_gpu = lay["sizes_gpu"]
        n_total = b_mols * n_atoms
        p_all = int(i_all.numel())
        atom_valid = atomic_numbers > 0
        real_sizes_gpu = atom_valid.reshape(b_mols, n_atoms).sum(dim=1)

        ov_total = torch.zeros(1, device=device, dtype=torch.int32)
        if p_all == 0:
            return positions.new_zeros((b_mols, 3 * n_atoms, 3 * n_atoms)), ov_total

        pair_valid_atoms = atom_valid.index_select(0, i_all) & atom_valid.index_select(0, j_all)
        delta_ij = positions.index_select(0, j_all) - positions.index_select(0, i_all)
        dist_ij = delta_ij.norm(dim=-1)
        read_mask_all = pair_valid_atoms & (dist_ij < self.readout_cutoff)

        # 1. Static Readout (< 12 A) & Backbone (< 6 A) Compaction
        if cap_read_u >= p_all:
            read_idx = torch.arange(p_all, device=device, dtype=torch.long)
            read_valid = read_mask_all
            n_act_read = torch.full((1,), p_all, device=device, dtype=torch.int32)
        else:
            read_idx, read_valid, n_act_read, ov_r = compact_mask_static_functional(
                read_mask_all, cap_read_u
            )
            ov_total = ov_total + ov_r

        ir = i_all.index_select(0, read_idx)
        jr = j_all.index_select(0, read_idx)
        dr = dist_ij.index_select(0, read_idx)
        delta_r = delta_ij.index_select(0, read_idx)
        ur = torch.where(
            read_valid.unsqueeze(-1),
            delta_r / dr.clamp_min(1e-8).unsqueeze(-1),
            torch.zeros_like(delta_r),
        )

        bb_mask_in_read = read_valid & (dr < 6.0)
        if cap_bb_u >= cap_read_u:
            bb_in_read = torch.arange(cap_read_u, device=device, dtype=torch.long)
            bb_u_valid = bb_mask_in_read
        else:
            bb_in_read, bb_u_valid, _, ov_b = compact_mask_static_functional(bb_mask_in_read, cap_bb_u)
            ov_total = ov_total + ov_b

        bi = ir.index_select(0, bb_in_read)
        bj = jr.index_select(0, bb_in_read)
        bv = delta_r.index_select(0, bb_in_read)
        raw_s = torch.cat((bi, bj), dim=0)
        raw_r = torch.cat((bj, bi), dim=0)
        raw_v = torch.cat((bv, -bv), dim=0)
        bb_dir_valid = torch.cat((bb_u_valid, bb_u_valid), dim=0)

        # Purely functional static-shape per-sender `max_num_neighbors` (120) kNN truncation when n_atoms > k+1
        if self.max_num_neighbors > 0 and n_atoms > self.max_num_neighbors + 1:
            bd = dr.index_select(0, bb_in_read)
            raw_d = torch.cat((bd, bd), dim=0)
            m_dir = int(raw_s.numel())
            d_bits = raw_d.float().clamp_min(0.0).view(torch.int32).to(torch.int64)
            sentinel_sd = (int(n_total) << 32) | 0x7FFFFFFF
            key_sd = torch.where(
                bb_dir_valid,
                (raw_s.to(torch.int64) << 32) | d_bits,
                torch.full((m_dir,), sentinel_sd, device=device, dtype=torch.int64),
            )
            order_sd = torch.argsort(key_sd, stable=True)
            s_sd = raw_s.index_select(0, order_sd)
            val_sd = bb_dir_valid.index_select(0, order_sd)
            idx_sd = torch.arange(m_dir, device=device, dtype=torch.int64)
            is_first = torch.cat((idx_sd.new_ones(1, dtype=torch.bool), s_sd[1:] != s_sd[:-1]), dim=0)
            grp_start = torch.cummax(torch.where(is_first, idx_sd, idx_sd.new_zeros(1)), dim=0).values
            keep_sd = val_sd & ((idx_sd - grp_start) < self.max_num_neighbors)
            inv_order_sd = torch.argsort(order_sd)
            bb_dir_active = keep_sd.index_select(0, inv_order_sd)
        else:
            bb_dir_active = bb_dir_valid

        # Sort active directed backbone edges to the front in canonical (sender, receiver) order
        sentinel_key = int(n_total * n_total)
        raw_key = torch.where(bb_dir_active, raw_s * n_total + raw_r, torch.full_like(raw_s, sentinel_key))
        bb_perm = torch.argsort(raw_key, stable=True)
        bb_senders = raw_s.index_select(0, bb_perm)
        bb_receivers = raw_r.index_select(0, bb_perm)
        bb_vectors = raw_v.index_select(0, bb_perm)
        bb_sorted_valid = bb_dir_active.index_select(0, bb_perm)
        n_act_bb_dir = bb_sorted_valid.to(torch.int32).sum().unsqueeze(0)

        # 2. Frozen FP16/BF16/FP8-Fused Backbone
        orb_layers, edges_final, charges, per_atom_e = backbone.forward_core(
            atomic_numbers,
            bb_senders,
            bb_receivers,
            bb_vectors,
            node_owner,
            real_sizes_gpu,
            total_charge,
            spin_multiplicity,
            edge_valid=bb_sorted_valid,
            n_active_bb=n_act_bb_dir,
            atom_valid=atom_valid,
            allow_chunk=False,
        )

        gated_e = edges_final.float() * self.head.orb_edge_gate.float()
        bb_proj = _eval_tc_linear(gated_e, self.orb_edge_proj_pack)
        bb_proj = torch.where(bb_sorted_valid.unsqueeze(-1), bb_proj, torch.zeros_like(bb_proj))
        inv_bb_perm = torch.argsort(bb_perm)
        bb_raw = bb_proj.index_select(0, inv_bb_perm)
        p_bb_cap = int(bb_in_read.shape[0])
        e_ij_b = bb_raw[:p_bb_cap]
        e_ji_b = bb_raw[p_bb_cap:]
        act_ij = bb_dir_active[:p_bb_cap]
        act_ji = bb_dir_active[p_bb_cap:]
        pair_has_bb = act_ij | act_ji
        e_sym_b = torch.where(pair_has_bb.unsqueeze(-1), 0.5 * (e_ij_b + e_ji_b), torch.zeros_like(e_ij_b))
        e_anti_b = torch.where(pair_has_bb.unsqueeze(-1), 0.5 * (e_ij_b - e_ji_b), torch.zeros_like(e_ij_b))
        pres_b = torch.maximum(act_ij.float(), act_ji.float())

        if cap_bb_u >= cap_read_u:
            e_sym_u = e_sym_b
            e_anti_u = e_anti_b
            pres_u = pres_b
        else:
            e_sym_u = positions.new_zeros((cap_read_u, 64)).index_add(0, bb_in_read, e_sym_b)
            e_anti_u = positions.new_zeros((cap_read_u, 64)).index_add(0, bb_in_read, e_anti_b)
            pres_u = positions.new_zeros((cap_read_u,)).index_add(0, bb_in_read, pres_b)

        # 3. Electrostatics + Fixed-Charge Coulomb
        phi_c, efield, coul_off, coul_diag = self._electrostatics_and_coulomb_from_geom(
            positions,
            charges,
            i_all,
            j_all,
            delta_ij,
            dist_ij,
            node_owner,
            real_sizes_gpu,
            backbone.coulomb_constant,
            backbone.coulomb_sigma,
            atom_valid=atom_valid,
            pair_valid=pair_valid_atoms,
        )

        # 4. Node Init + Static < 7 A Message Passing
        numbers = atomic_numbers.long()
        h, z_emb, phi_scaled = self._init_node_state(
            numbers,
            orb_layers,
            charges,
            per_atom_e,
            phi_c,
            efield,
            node_owner,
            real_sizes_gpu,
            total_charge,
            spin_multiplicity,
        )

        msg_mask_in_read = read_valid & (dr < self.msg_cutoff)
        if cap_msg_u >= cap_read_u:
            msg_in_read = torch.arange(cap_read_u, device=device, dtype=torch.long)
            msg_u_valid = msg_mask_in_read
        else:
            msg_in_read, msg_u_valid, _, ov_m = compact_mask_static_functional(msg_mask_in_read, cap_msg_u)
            ov_total = ov_total + ov_m

        mi = ir.index_select(0, msg_in_read)
        mj = jr.index_select(0, msg_in_read)
        mr = dr.index_select(0, msg_in_read)
        mu = ur.index_select(0, msg_in_read)
        m_src = torch.cat((mi, mj), dim=0)
        m_dst = torch.cat((mj, mi), dim=0)
        m_dir_valid = torch.cat((msg_u_valid, msg_u_valid), dim=0)
        m_r = torch.cat((mr, mr), dim=0)
        m_u = torch.cat((mu, -mu), dim=0)
        m_env = torch.where(m_dir_valid, poly_envelope(m_r, self.msg_cutoff), torch.zeros_like(m_r))
        mr_rad = self.head.msg_radial(torch.where(msg_u_valid, mr, torch.ones_like(mr)))
        e_sym_m = e_sym_u.index_select(0, msg_in_read)
        e_anti_m = e_anti_u.index_select(0, msg_in_read)
        pres_m = pres_u.index_select(0, msg_in_read)
        z_ms = z_emb.index_select(0, m_src)
        z_md = z_emb.index_select(0, m_dst)
        q_ms = charges.index_select(0, m_src)
        q_md = charges.index_select(0, m_dst)
        p_ms = phi_scaled.index_select(0, m_src)
        p_md = phi_scaled.index_select(0, m_dst)
        m_cond = torch.cat(
            (
                torch.cat((mr_rad, mr_rad), dim=0),
                z_ms,
                z_md,
                torch.cat((e_sym_m, e_sym_m), dim=0),
                torch.cat((e_anti_m, -e_anti_m), dim=0),
                q_ms[:, None],
                q_md[:, None],
                (q_ms * q_md)[:, None],
                (p_ms - p_md)[:, None],
                torch.cat((pres_m, pres_m), dim=0)[:, None],
            ),
            dim=-1,
        )
        dst_ptr, dst_eid, dst_src = build_dst_csr_inference(
            m_src, m_dst, n_total, valid_mask=m_dir_valid
        )
        h_work = self._run_message_blocks(
            h, m_src, m_dst, m_u, m_cond, m_env, dst_ptr, dst_eid, dst_src, allow_chunk=False
        )

        # 5. Static Pair Readout V2 + Charge-Flux (< 6 A reuses bb_in_read!)
        hn_ro, _, _, _, _ = _fast_equiv_rms_norm(h_work, *self.ro_norm, out_dtype=torch.float32)
        hp = _eval_packed_equiv_linear(hn_ro, self.ro_lin_w)

        dr_safe = torch.where(read_valid, dr, torch.ones_like(dr))
        z_ir = z_emb.index_select(0, ir)
        z_jr = z_emb.index_select(0, jr)
        q_ir = charges.index_select(0, ir)
        q_jr = charges.index_select(0, jr)
        p_ir = phi_scaled.index_select(0, ir)
        p_jr = phi_scaled.index_select(0, jr)
        cond_even = torch.cat(
            (
                self.head.read_radial(dr_safe),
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
                (p_ir - p_jr)[:, None],
            ),
            dim=-1,
        )

        act_read_arg = ir.new_empty((0,), dtype=torch.int32) if cap_read_u >= p_all else n_act_read
        inv_e, inv_o = undir_pair_inv_v2_norm_infer_op(
            hp, ir, jr, ur, act_read_arg, self.ro_even_eps, self.ro_odd_eps
        )
        direct, w_sym, w_asym, z_ij, z_ji = self._eval_pair_mlps_fast(inv_e, inv_o, cond_even, cond_odd)
        b_mat = undir_pair_block_v2_infer_op(hp, w_sym, w_asym, ir, jr, ur) * self.b_scale

        eye3 = torch.eye(3, device=device, dtype=torch.float32)[None]
        u32 = ur.float()
        e2 = u32[:, :, None] * u32[:, None, :] - (1.0 / 3.0) * eye3
        b_mat = b_mat + direct[:, 0, None, None] * eye3 + direct[:, 1, None, None] * e2

        w_phys = torch.where(
            read_valid,
            (1.0 / (1.0 + (dr_safe / self.decay_scale).pow(3))) * poly_envelope(dr_safe, self.readout_cutoff),
            torch.zeros_like(dr),
        )
        act_blk = b_mat * w_phys[:, None, None]

        row_sum = positions.new_zeros((n_total, 3, 3))
        row_sum.index_add_(0, ir, act_blk)
        row_sum.index_add_(0, jr, act_blk.transpose(-1, -2))
        diagonal = coul_diag - 0.5 * (row_sum + row_sum.transpose(-1, -2))
        blocks = coul_off.index_add(0, read_idx, act_blk)

        if self.use_charge_flux and self.has_ro_cf:
            # Note: charge_flux_cutoff == 6.0 A in V2, otherwise compact dr < charge_flux_cutoff
            if abs(self.charge_flux_cutoff - 6.0) < 1e-6:
                cf_idx_in_read = bb_in_read
                cf_val = bb_u_valid
            else:
                cf_idx_in_read, cf_val, _, ov_cf = compact_mask_static_functional(
                    read_valid & (dr < self.charge_flux_cutoff), cap_bb_u
                )
                ov_total = ov_total + ov_cf
            cf_i = ir.index_select(0, cf_idx_in_read)
            cf_j = jr.index_select(0, cf_idx_in_read)
            cf_r = torch.where(cf_val, dr.index_select(0, cf_idx_in_read), torch.ones_like(cf_val, dtype=torch.float32) * self.charge_flux_cutoff)
            cf_u = ur.index_select(0, cf_idx_in_read)
            cs, cd, cv = self._eval_cf_from_z(
                hp,
                z_ij.index_select(0, cf_idx_in_read),
                z_ji.index_select(0, cf_idx_in_read),
                cf_i,
                cf_j,
                cf_r,
                cf_u,
                cf_valid=cf_val,
            )
            pol_off, pol_diag = self._charge_flux_equal_batched(
                positions,
                charges,
                b_mols,
                n_atoms,
                node_owner,
                lay["local_atom"],
                lay["local_i"],
                lay["local_j"],
                lay["pair_mol"],
                cs,
                cd,
                cv,
                backbone.coulomb_constant,
                atom_valid=atom_valid,
                sizes_gpu=real_sizes_gpu,
            )
            blocks = blocks + pol_off
            diagonal = diagonal + pol_diag

        if self.use_zbl and backbone.zbl_module is not None:
            zbl_off_sub, zbl_diag = self._zbl_static_blocks(
                positions,
                numbers,
                bi,
                bj,
                bb_u_valid,
                backbone,
                real_sizes_gpu.clamp_min(1),
                node_owner,
            )
            bb_orig = read_idx.index_select(0, bb_in_read)
            blocks = blocks.index_add(0, bb_orig, zbl_off_sub)
            diagonal = diagonal + zbl_diag

        dense = fused_assemble_equal_dense(
            blocks, diagonal, lay["local_i"], lay["local_j"], lay["pair_mol"], b_mols, n_atoms
        )
        return dense, ov_total

    @torch.no_grad()
    def _head_only_from_bb_static_functional(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        orb_layers: list[torch.Tensor],
        edges_final: torch.Tensor,
        charges: torch.Tensor,
        per_atom_e: torch.Tensor,
        delta_ij: torch.Tensor,
        dist_ij: torch.Tensor,
        read_idx: torch.Tensor,
        read_valid: torch.Tensor,
        n_act_read: torch.Tensor,
        ir: torch.Tensor,
        jr: torch.Tensor,
        dr: torch.Tensor,
        ur: torch.Tensor,
        bb_in_read: torch.Tensor,
        bb_u_valid: torch.Tensor,
        bi: torch.Tensor,
        bj: torch.Tensor,
        bb_dir_active: torch.Tensor,
        bb_perm: torch.Tensor,
        bb_sorted_valid: torch.Tensor,
        ov_in: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        cap_read_u: int,
        cap_msg_u: int,
        cap_bb_u: int,
        lay: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure `@torch.no_grad()` Cartesian V2 Hessian head assembly reusing detached backbone outputs."""
        device = positions.device
        i_all, j_all = lay["i"], lay["j"]
        node_owner = lay["node_owner"]
        n_total = b_mols * n_atoms
        p_all = int(i_all.numel())
        ov_total = ov_in
        atom_valid = atomic_numbers > 0
        real_sizes_gpu = atom_valid.reshape(b_mols, n_atoms).sum(dim=1)
        pair_valid_atoms = atom_valid.index_select(0, i_all) & atom_valid.index_select(0, j_all)

        gated_e = edges_final.float() * self.head.orb_edge_gate.float()
        bb_proj = _eval_tc_linear(gated_e, self.orb_edge_proj_pack)
        bb_proj = torch.where(bb_sorted_valid.unsqueeze(-1), bb_proj, torch.zeros_like(bb_proj))
        inv_bb_perm = torch.argsort(bb_perm)
        bb_raw = bb_proj.index_select(0, inv_bb_perm)
        p_bb_cap = int(bb_in_read.shape[0])
        e_ij_b = bb_raw[:p_bb_cap]
        e_ji_b = bb_raw[p_bb_cap:]
        act_ij = bb_dir_active[:p_bb_cap]
        act_ji = bb_dir_active[p_bb_cap:]
        pair_has_bb = act_ij | act_ji
        e_sym_b = torch.where(pair_has_bb.unsqueeze(-1), 0.5 * (e_ij_b + e_ji_b), torch.zeros_like(e_ij_b))
        e_anti_b = torch.where(pair_has_bb.unsqueeze(-1), 0.5 * (e_ij_b - e_ji_b), torch.zeros_like(e_ij_b))
        pres_b = torch.maximum(act_ij.float(), act_ji.float())

        if cap_bb_u >= cap_read_u:
            e_sym_u = e_sym_b
            e_anti_u = e_anti_b
            pres_u = pres_b
        else:
            e_sym_u = positions.new_zeros((cap_read_u, 64)).index_add(0, bb_in_read, e_sym_b)
            e_anti_u = positions.new_zeros((cap_read_u, 64)).index_add(0, bb_in_read, e_anti_b)
            pres_u = positions.new_zeros((cap_read_u,)).index_add(0, bb_in_read, pres_b)

        phi_c, efield, coul_off, coul_diag = self._electrostatics_and_coulomb_from_geom(
            positions,
            charges,
            i_all,
            j_all,
            delta_ij,
            dist_ij,
            node_owner,
            real_sizes_gpu,
            backbone.coulomb_constant,
            backbone.coulomb_sigma,
            atom_valid=atom_valid,
            pair_valid=pair_valid_atoms,
        )

        numbers = atomic_numbers.long()
        h, z_emb, phi_scaled = self._init_node_state(
            numbers,
            orb_layers,
            charges,
            per_atom_e,
            phi_c,
            efield,
            node_owner,
            real_sizes_gpu,
            total_charge,
            spin_multiplicity,
        )

        msg_mask_in_read = read_valid & (dr < self.msg_cutoff)
        if cap_msg_u >= cap_read_u:
            msg_in_read = torch.arange(cap_read_u, device=device, dtype=torch.long)
            msg_u_valid = msg_mask_in_read
        else:
            msg_in_read, msg_u_valid, _, ov_m = compact_mask_static_functional(msg_mask_in_read, cap_msg_u)
            ov_total = ov_total + ov_m

        mi = ir.index_select(0, msg_in_read)
        mj = jr.index_select(0, msg_in_read)
        mr = dr.index_select(0, msg_in_read)
        mu = ur.index_select(0, msg_in_read)
        m_src = torch.cat((mi, mj), dim=0)
        m_dst = torch.cat((mj, mi), dim=0)
        m_dir_valid = torch.cat((msg_u_valid, msg_u_valid), dim=0)
        m_r = torch.cat((mr, mr), dim=0)
        m_u = torch.cat((mu, -mu), dim=0)
        m_env = torch.where(m_dir_valid, poly_envelope(m_r, self.msg_cutoff), torch.zeros_like(m_r))
        mr_rad = self.head.msg_radial(torch.where(msg_u_valid, mr, torch.ones_like(mr)))
        e_sym_m = e_sym_u.index_select(0, msg_in_read)
        e_anti_m = e_anti_u.index_select(0, msg_in_read)
        pres_m = pres_u.index_select(0, msg_in_read)
        z_ms = z_emb.index_select(0, m_src)
        z_md = z_emb.index_select(0, m_dst)
        q_ms = charges.index_select(0, m_src)
        q_md = charges.index_select(0, m_dst)
        p_ms = phi_scaled.index_select(0, m_src)
        p_md = phi_scaled.index_select(0, m_dst)
        m_cond = torch.cat(
            (
                torch.cat((mr_rad, mr_rad), dim=0),
                z_ms,
                z_md,
                torch.cat((e_sym_m, e_sym_m), dim=0),
                torch.cat((e_anti_m, -e_anti_m), dim=0),
                q_ms[:, None],
                q_md[:, None],
                (q_ms * q_md)[:, None],
                (p_ms - p_md)[:, None],
                torch.cat((pres_m, pres_m), dim=0)[:, None],
            ),
            dim=-1,
        )
        dst_ptr, dst_eid, dst_src = build_dst_csr_inference(
            m_src, m_dst, n_total, valid_mask=m_dir_valid
        )
        h_work = self._run_message_blocks(
            h, m_src, m_dst, m_u, m_cond, m_env, dst_ptr, dst_eid, dst_src, allow_chunk=False
        )

        hn_ro, _, _, _, _ = _fast_equiv_rms_norm(h_work, *self.ro_norm, out_dtype=torch.float32)
        hp = _eval_packed_equiv_linear(hn_ro, self.ro_lin_w)

        dr_safe = torch.where(read_valid, dr, torch.ones_like(dr))
        z_ir = z_emb.index_select(0, ir)
        z_jr = z_emb.index_select(0, jr)
        q_ir = charges.index_select(0, ir)
        q_jr = charges.index_select(0, jr)
        p_ir = phi_scaled.index_select(0, ir)
        p_jr = phi_scaled.index_select(0, jr)
        cond_even = torch.cat(
            (
                self.head.read_radial(dr_safe),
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
                (p_ir - p_jr)[:, None],
            ),
            dim=-1,
        )

        act_read_arg = ir.new_empty((0,), dtype=torch.int32) if cap_read_u >= p_all else n_act_read
        inv_e, inv_o = undir_pair_inv_v2_norm_infer_op(
            hp, ir, jr, ur, act_read_arg, self.ro_even_eps, self.ro_odd_eps
        )
        direct, w_sym, w_asym, z_ij, z_ji = self._eval_pair_mlps_fast(inv_e, inv_o, cond_even, cond_odd)
        b_mat = undir_pair_block_v2_infer_op(hp, w_sym, w_asym, ir, jr, ur) * self.b_scale

        eye3 = torch.eye(3, device=device, dtype=torch.float32)[None]
        u32 = ur.float()
        e2 = u32[:, :, None] * u32[:, None, :] - (1.0 / 3.0) * eye3
        b_mat = b_mat + direct[:, 0, None, None] * eye3 + direct[:, 1, None, None] * e2

        w_phys = torch.where(
            read_valid,
            (1.0 / (1.0 + (dr_safe / self.decay_scale).pow(3))) * poly_envelope(dr_safe, self.readout_cutoff),
            torch.zeros_like(dr),
        )
        act_blk = b_mat * w_phys[:, None, None]

        row_sum = positions.new_zeros((n_total, 3, 3))
        row_sum.index_add_(0, ir, act_blk)
        row_sum.index_add_(0, jr, act_blk.transpose(-1, -2))
        diagonal = coul_diag - 0.5 * (row_sum + row_sum.transpose(-1, -2))
        blocks = coul_off.index_add(0, read_idx, act_blk)

        if self.use_charge_flux and self.has_ro_cf:
            if abs(self.charge_flux_cutoff - 6.0) < 1e-6:
                cf_idx_in_read = bb_in_read
                cf_val = bb_u_valid
            else:
                cf_idx_in_read, cf_val, _, ov_cf = compact_mask_static_functional(
                    read_valid & (dr < self.charge_flux_cutoff), cap_bb_u
                )
                ov_total = ov_total + ov_cf
            cf_i = ir.index_select(0, cf_idx_in_read)
            cf_j = jr.index_select(0, cf_idx_in_read)
            cf_r = torch.where(
                cf_val,
                dr.index_select(0, cf_idx_in_read),
                torch.ones_like(cf_val, dtype=torch.float32) * self.charge_flux_cutoff,
            )
            cf_u = ur.index_select(0, cf_idx_in_read)
            cs, cd, cv = self._eval_cf_from_z(
                hp,
                z_ij.index_select(0, cf_idx_in_read),
                z_ji.index_select(0, cf_idx_in_read),
                cf_i,
                cf_j,
                cf_r,
                cf_u,
                cf_valid=cf_val,
            )
            pol_off, pol_diag = self._charge_flux_equal_batched(
                positions,
                charges,
                b_mols,
                n_atoms,
                node_owner,
                lay["local_atom"],
                lay["local_i"],
                lay["local_j"],
                lay["pair_mol"],
                cs,
                cd,
                cv,
                backbone.coulomb_constant,
                atom_valid=atom_valid,
                sizes_gpu=real_sizes_gpu,
            )
            blocks = blocks + pol_off
            diagonal = diagonal + pol_diag

        if self.use_zbl and backbone.zbl_module is not None:
            zbl_off_sub, zbl_diag = self._zbl_static_blocks(
                positions,
                numbers,
                bi,
                bj,
                bb_u_valid,
                backbone,
                real_sizes_gpu.clamp_min(1),
                node_owner,
            )
            bb_orig = read_idx.index_select(0, bb_in_read)
            blocks = blocks.index_add(0, bb_orig, zbl_off_sub)
            diagonal = diagonal + zbl_diag

        dense = fused_assemble_equal_dense(
            blocks, diagonal, lay["local_i"], lay["local_j"], lay["pair_mol"], b_mols, n_atoms
        )
        return dense, ov_total

    def forward_ef_only_static_functional(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        cap_bb_u: int,
        *,
        lay: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Static-shape differentiable forward for standalone `(E, F)` (skips `<12 A` readout & `<7 A` message compaction!).

        Returns `(e_inter [B] (requires_grad), e_total_f64 [B], f_zbl [N_total, 3], overflow_count [1])`.
        """
        device = positions.device
        if lay is None:
            lay = equal_size_layout_cache(b_mols, n_atoms, str(device))
        i_all, j_all = lay["i"], lay["j"]
        node_owner = lay["node_owner"]
        n_total = b_mols * n_atoms
        p_all = int(i_all.numel())
        ov_total = torch.zeros(1, device=device, dtype=torch.int32)
        atom_valid = atomic_numbers > 0
        real_sizes_gpu = atom_valid.reshape(b_mols, n_atoms).sum(dim=1)

        if p_all == 0:
            orb_layers, edges_final, charges, per_atom_e = backbone.forward_core(
                atomic_numbers,
                i_all,
                j_all,
                positions.new_empty((0, 3)),
                node_owner,
                real_sizes_gpu,
                total_charge,
                spin_multiplicity,
                atom_valid=atom_valid,
                allow_chunk=False,
            )
            e_sr = (
                per_atom_e.sum().unsqueeze(0)
                if b_mols == 1
                else torch.zeros(b_mols, device=device, dtype=torch.float32).index_add(0, node_owner, per_atom_e)
            )
            with torch.no_grad():
                e_ref_atom = torch.where(
                    atom_valid,
                    backbone.e_ref_table.index_select(0, atomic_numbers.long()),
                    torch.zeros(n_total, device=device, dtype=torch.float64),
                )
                e_ref_sys = (
                    e_ref_atom.sum().unsqueeze(0)
                    if b_mols == 1
                    else torch.zeros(b_mols, device=device, dtype=torch.float64).index_add(0, node_owner, e_ref_atom)
                )
            return e_sr, e_sr.detach().double() + e_ref_sys, torch.zeros_like(positions), ov_total

        pair_valid_atoms = atom_valid.index_select(0, i_all) & atom_valid.index_select(0, j_all)
        delta_ij = positions.index_select(0, j_all) - positions.index_select(0, i_all)
        dist_ij = torch.sqrt((delta_ij * delta_ij).sum(dim=-1).clamp_min(1e-24))
        bb_mask_all = pair_valid_atoms & (dist_ij < 6.0)

        if cap_bb_u >= p_all:
            bb_idx = torch.arange(p_all, device=device, dtype=torch.long)
            bb_u_valid = bb_mask_all
        else:
            bb_idx, bb_u_valid, _, ov_b = compact_mask_static_functional(bb_mask_all, cap_bb_u)
            ov_total = ov_total + ov_b

        bi = i_all.index_select(0, bb_idx)
        bj = j_all.index_select(0, bb_idx)
        bv = delta_ij.index_select(0, bb_idx)
        raw_s = torch.cat((bi, bj), dim=0)
        raw_r = torch.cat((bj, bi), dim=0)
        raw_v = torch.cat((bv, -bv), dim=0)
        bb_dir_valid = torch.cat((bb_u_valid, bb_u_valid), dim=0)

        if self.max_num_neighbors > 0 and n_atoms > self.max_num_neighbors + 1:
            bd = dist_ij.index_select(0, bb_idx).detach()
            raw_d = torch.cat((bd, bd), dim=0)
            m_dir = int(raw_s.numel())
            d_bits = raw_d.float().clamp_min(0.0).view(torch.int32).to(torch.int64)
            sentinel_sd = (int(n_total) << 32) | 0x7FFFFFFF
            key_sd = torch.where(
                bb_dir_valid,
                (raw_s.to(torch.int64) << 32) | d_bits,
                torch.full((m_dir,), sentinel_sd, device=device, dtype=torch.int64),
            )
            order_sd = torch.argsort(key_sd, stable=True)
            s_sd = raw_s.index_select(0, order_sd)
            val_sd = bb_dir_valid.index_select(0, order_sd)
            idx_sd = torch.arange(m_dir, device=device, dtype=torch.int64)
            is_first = torch.cat((idx_sd.new_ones(1, dtype=torch.bool), s_sd[1:] != s_sd[:-1]), dim=0)
            grp_start = torch.cummax(torch.where(is_first, idx_sd, idx_sd.new_zeros(1)), dim=0).values
            keep_sd = val_sd & ((idx_sd - grp_start) < self.max_num_neighbors)
            inv_order_sd = torch.argsort(order_sd)
            bb_dir_active = keep_sd.index_select(0, inv_order_sd)
        else:
            bb_dir_active = bb_dir_valid

        sentinel_key = int(n_total * n_total)
        raw_key = torch.where(bb_dir_active, raw_s * n_total + raw_r, torch.full_like(raw_s, sentinel_key))
        bb_perm = torch.argsort(raw_key, stable=True)
        bb_senders = raw_s.index_select(0, bb_perm)
        bb_receivers = raw_r.index_select(0, bb_perm)
        bb_sorted_valid = bb_dir_active.index_select(0, bb_perm)
        bb_vectors = torch.where(
            bb_sorted_valid.unsqueeze(-1), raw_v.index_select(0, bb_perm), torch.zeros_like(raw_v)
        )
        n_act_bb_dir = bb_sorted_valid.to(torch.int32).sum().unsqueeze(0)

        _, _, charges, per_atom_e = backbone.forward_core(
            atomic_numbers,
            bb_senders,
            bb_receivers,
            bb_vectors,
            node_owner,
            real_sizes_gpu,
            total_charge,
            spin_multiplicity,
            edge_valid=bb_sorted_valid,
            n_active_bb=n_act_bb_dir,
            atom_valid=atom_valid,
            allow_chunk=False,
        )

        e_sr = (
            per_atom_e.sum().unsqueeze(0)
            if b_mols == 1
            else torch.zeros(b_mols, device=device, dtype=torch.float32).index_add(0, node_owner, per_atom_e)
        )
        if backbone.has_charges:
            q_pair = charges.index_select(0, i_all) * charges.index_select(0, j_all)
            safe_dist = torch.where(pair_valid_atoms, dist_ij, torch.ones_like(dist_ij))
            if backbone.coulomb_sigma is None:
                c_pair = q_pair / safe_dist
            else:
                inv_s = 1.0 / (float(backbone.coulomb_sigma) * math.sqrt(2.0))
                c_pair = q_pair * torch.erf(safe_dist * inv_s) / safe_dist
            c_pair = torch.where(pair_valid_atoms, c_pair, torch.zeros_like(c_pair))
            if b_mols == 1:
                e_coul = (float(backbone.coulomb_constant) * c_pair.sum()).unsqueeze(0)
            else:
                e_coul = float(backbone.coulomb_constant) * torch.zeros(
                    b_mols, device=device, dtype=torch.float32
                ).index_add(0, lay["pair_mol"], c_pair)
            e_inter = e_sr + e_coul
        else:
            e_inter = e_sr

        with torch.no_grad():
            p_bb_cap = int(bb_idx.shape[0])
            act_ij = bb_dir_active[:p_bb_cap]
            act_ji = bb_dir_active[p_bb_cap:]
            pair_has_bb = act_ij | act_ji
            if backbone.zbl_module is not None:
                w_pair = 0.5 * (act_ij.to(torch.float64) + act_ji.to(torch.float64))
                e_zbl_f64, f_zbl = self._zbl_static_energy_forces(
                    positions.detach(),
                    atomic_numbers,
                    bi,
                    bj,
                    w_pair,
                    pair_has_bb,
                    backbone,
                    b_mols,
                    real_sizes_gpu.clamp_min(1),
                    node_owner,
                )
            else:
                e_zbl_f64 = torch.zeros(b_mols, device=device, dtype=torch.float64)
                f_zbl = torch.zeros_like(positions)

            e_ref_atom = torch.where(
                atom_valid,
                backbone.e_ref_table.index_select(0, atomic_numbers.long()),
                torch.zeros(n_total, device=device, dtype=torch.float64),
            )
            e_ref_sys = (
                e_ref_atom.sum().unsqueeze(0)
                if b_mols == 1
                else torch.zeros(b_mols, device=device, dtype=torch.float64).index_add(0, node_owner, e_ref_atom)
            )
            e_total_f64 = e_inter.detach().double() + e_zbl_f64 + e_ref_sys

        return e_inter, e_total_f64, f_zbl, ov_total

    def forward_ef_for_efh_static_functional(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        cap_read_u: int,
        cap_bb_u: int,
        *,
        lay: dict[str, Any] | None = None,
    ):
        """Single-pass static differentiable backbone + `(E, F)` forward returning detached features for V2 Hessian head."""
        device = positions.device
        if lay is None:
            lay = equal_size_layout_cache(b_mols, n_atoms, str(device))
        i_all, j_all = lay["i"], lay["j"]
        node_owner = lay["node_owner"]
        n_total = b_mols * n_atoms
        p_all = int(i_all.numel())
        ov_total = torch.zeros(1, device=device, dtype=torch.int32)
        atom_valid = atomic_numbers > 0
        real_sizes_gpu = atom_valid.reshape(b_mols, n_atoms).sum(dim=1)
        pair_valid_atoms = (
            atom_valid.index_select(0, i_all) & atom_valid.index_select(0, j_all)
            if p_all > 0
            else atom_valid.new_empty((0,))
        )

        delta_ij = positions.index_select(0, j_all) - positions.index_select(0, i_all)
        dist_ij = torch.sqrt((delta_ij * delta_ij).sum(dim=-1).clamp_min(1e-24))

        with torch.no_grad():
            dist_det = dist_ij.detach()
            delta_det = delta_ij.detach()
            read_mask_all = pair_valid_atoms & (dist_det < self.readout_cutoff)
            if cap_read_u >= p_all:
                read_idx = torch.arange(p_all, device=device, dtype=torch.long)
                read_valid = read_mask_all
                n_act_read = torch.full((1,), p_all, device=device, dtype=torch.int32)
            else:
                read_idx, read_valid, n_act_read, ov_r = compact_mask_static_functional(
                    read_mask_all, cap_read_u
                )
                ov_total = ov_total + ov_r

            ir = i_all.index_select(0, read_idx)
            jr = j_all.index_select(0, read_idx)
            dr = dist_det.index_select(0, read_idx)
            delta_r_det = delta_det.index_select(0, read_idx)
            ur = torch.where(
                read_valid.unsqueeze(-1),
                delta_r_det / dr.clamp_min(1e-8).unsqueeze(-1),
                torch.zeros_like(delta_r_det),
            )

            bb_mask_in_read = read_valid & (dr < 6.0)
            if cap_bb_u >= cap_read_u:
                bb_in_read = torch.arange(cap_read_u, device=device, dtype=torch.long)
                bb_u_valid = bb_mask_in_read
            else:
                bb_in_read, bb_u_valid, _, ov_b = compact_mask_static_functional(bb_mask_in_read, cap_bb_u)
                ov_total = ov_total + ov_b

            bi = ir.index_select(0, bb_in_read)
            bj = jr.index_select(0, bb_in_read)
            raw_s = torch.cat((bi, bj), dim=0)
            raw_r = torch.cat((bj, bi), dim=0)
            bb_dir_valid = torch.cat((bb_u_valid, bb_u_valid), dim=0)

            if self.max_num_neighbors > 0 and n_atoms > self.max_num_neighbors + 1:
                bd = dr.index_select(0, bb_in_read)
                raw_d = torch.cat((bd, bd), dim=0)
                m_dir = int(raw_s.numel())
                d_bits = raw_d.float().clamp_min(0.0).view(torch.int32).to(torch.int64)
                sentinel_sd = (int(n_total) << 32) | 0x7FFFFFFF
                key_sd = torch.where(
                    bb_dir_valid,
                    (raw_s.to(torch.int64) << 32) | d_bits,
                    torch.full((m_dir,), sentinel_sd, device=device, dtype=torch.int64),
                )
                order_sd = torch.argsort(key_sd, stable=True)
                s_sd = raw_s.index_select(0, order_sd)
                val_sd = bb_dir_valid.index_select(0, order_sd)
                idx_sd = torch.arange(m_dir, device=device, dtype=torch.int64)
                is_first = torch.cat((idx_sd.new_ones(1, dtype=torch.bool), s_sd[1:] != s_sd[:-1]), dim=0)
                grp_start = torch.cummax(torch.where(is_first, idx_sd, idx_sd.new_zeros(1)), dim=0).values
                keep_sd = val_sd & ((idx_sd - grp_start) < self.max_num_neighbors)
                inv_order_sd = torch.argsort(order_sd)
                bb_dir_active = keep_sd.index_select(0, inv_order_sd)
            else:
                bb_dir_active = bb_dir_valid

            sentinel_key = int(n_total * n_total)
            raw_key = torch.where(bb_dir_active, raw_s * n_total + raw_r, torch.full_like(raw_s, sentinel_key))
            bb_perm = torch.argsort(raw_key, stable=True)
            bb_senders = raw_s.index_select(0, bb_perm)
            bb_receivers = raw_r.index_select(0, bb_perm)
            bb_sorted_valid = bb_dir_active.index_select(0, bb_perm)
            n_act_bb_dir = bb_sorted_valid.to(torch.int32).sum().unsqueeze(0)

        # Differentiable edge vectors from `positions` -> `bb_vectors`
        raw_bb_vec = positions.index_select(0, bb_receivers) - positions.index_select(0, bb_senders)
        bb_vectors = torch.where(bb_sorted_valid.unsqueeze(-1), raw_bb_vec, torch.zeros_like(raw_bb_vec))
        orb_layers, edges_final, charges, per_atom_e = backbone.forward_core(
            atomic_numbers,
            bb_senders,
            bb_receivers,
            bb_vectors,
            node_owner,
            real_sizes_gpu,
            total_charge,
            spin_multiplicity,
            edge_valid=bb_sorted_valid,
            n_active_bb=n_act_bb_dir,
            atom_valid=atom_valid,
            allow_chunk=False,
        )

        e_sr = (
            per_atom_e.sum().unsqueeze(0)
            if b_mols == 1
            else torch.zeros(b_mols, device=device, dtype=torch.float32).index_add(0, node_owner, per_atom_e)
        )
        if backbone.has_charges and p_all > 0:
            q_pair = charges.index_select(0, i_all) * charges.index_select(0, j_all)
            safe_dist = torch.where(pair_valid_atoms, dist_ij, torch.ones_like(dist_ij))
            if backbone.coulomb_sigma is None:
                c_pair = q_pair / safe_dist
            else:
                inv_s = 1.0 / (float(backbone.coulomb_sigma) * math.sqrt(2.0))
                c_pair = q_pair * torch.erf(safe_dist * inv_s) / safe_dist
            c_pair = torch.where(pair_valid_atoms, c_pair, torch.zeros_like(c_pair))
            if b_mols == 1:
                e_coul = (float(backbone.coulomb_constant) * c_pair.sum()).unsqueeze(0)
            else:
                e_coul = float(backbone.coulomb_constant) * torch.zeros(
                    b_mols, device=device, dtype=torch.float32
                ).index_add(0, lay["pair_mol"], c_pair)
            e_inter = e_sr + e_coul
        else:
            e_inter = e_sr

        with torch.no_grad():
            p_bb_cap = int(bb_in_read.shape[0])
            act_ij = bb_dir_active[:p_bb_cap]
            act_ji = bb_dir_active[p_bb_cap:]
            pair_has_bb = act_ij | act_ji
            if backbone.zbl_module is not None and p_bb_cap > 0:
                w_pair = 0.5 * (act_ij.to(torch.float64) + act_ji.to(torch.float64))
                e_zbl_f64, f_zbl = self._zbl_static_energy_forces(
                    positions.detach(),
                    atomic_numbers,
                    bi,
                    bj,
                    w_pair,
                    pair_has_bb,
                    backbone,
                    b_mols,
                    real_sizes_gpu.clamp_min(1),
                    node_owner,
                )
            else:
                e_zbl_f64 = torch.zeros(b_mols, device=device, dtype=torch.float64)
                f_zbl = torch.zeros_like(positions)

            e_ref_atom = torch.where(
                atom_valid,
                backbone.e_ref_table.index_select(0, atomic_numbers.long()),
                torch.zeros(n_total, device=device, dtype=torch.float64),
            )
            e_ref_sys = (
                e_ref_atom.sum().unsqueeze(0)
                if b_mols == 1
                else torch.zeros(b_mols, device=device, dtype=torch.float64).index_add(0, node_owner, e_ref_atom)
            )
            e_total_f64 = e_inter.detach().double() + e_zbl_f64 + e_ref_sys

        return (
            e_inter,
            e_total_f64,
            f_zbl,
            [t.detach() for t in orb_layers],
            edges_final.detach(),
            charges.detach(),
            per_atom_e.detach(),
            delta_det,
            dist_det,
            read_idx,
            read_valid,
            n_act_read,
            ir,
            jr,
            dr,
            ur,
            bb_in_read,
            bb_u_valid,
            bi,
            bj,
            bb_dir_active,
            bb_perm,
            bb_sorted_valid,
            ov_total,
        )

    def _ef_subbatch_dynamic_equal(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        return_features: bool = False,
    ):
        """Differentiable dynamic-shape `(E, F)` (and optional detached features) on an equal-size batch."""
        device = positions.device
        lay = equal_size_layout_cache(b_mols, n_atoms, str(device))
        i_all, j_all = lay["i"], lay["j"]
        node_owner = lay["node_owner"]
        sizes_gpu = lay["sizes_gpu"]
        n_total = b_mols * n_atoms
        p_all = int(i_all.numel())

        pos_req = positions.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            if p_all > 0:
                delta_ij = pos_req.index_select(0, j_all) - pos_req.index_select(0, i_all)
                dist_ij = torch.sqrt((delta_ij * delta_ij).sum(dim=-1).clamp_min(1e-24))
            else:
                delta_ij = pos_req.new_empty((0, 3))
                dist_ij = pos_req.new_empty((0,))

            with torch.no_grad():
                dist_det = dist_ij.detach()
                bb_u_idx = torch.nonzero(dist_det < 6.0, as_tuple=False).reshape(-1)
                p_bb = int(bb_u_idx.numel())
                keep_raw_mask: torch.Tensor | None = None
                if p_bb > 0:
                    bi = i_all.index_select(0, bb_u_idx)
                    bj = j_all.index_select(0, bb_u_idx)
                    raw_s = torch.cat((bi, bj), dim=0)
                    raw_r = torch.cat((bj, bi), dim=0)

                    need_knn = False
                    if self.max_num_neighbors > 0 and n_atoms > self.max_num_neighbors + 1:
                        deg = torch.zeros(n_total, device=device, dtype=torch.int32)
                        deg.scatter_add_(0, raw_s, torch.ones_like(raw_s, dtype=torch.int32))
                        need_knn = bool((deg > self.max_num_neighbors).any())

                    if need_knn:
                        bd = dist_det.index_select(0, bb_u_idx)
                        raw_d = torch.cat((bd, bd), dim=0)
                        m_dir = int(raw_s.numel())
                        d_bits = raw_d.float().clamp_min(0.0).view(torch.int32).to(torch.int64)
                        key_sd = (raw_s.to(torch.int64) << 32) | d_bits
                        order_sd = torch.argsort(key_sd, stable=True)
                        s_sd = raw_s.index_select(0, order_sd)
                        idx_sd = torch.arange(m_dir, device=device, dtype=torch.int64)
                        is_first = torch.cat((idx_sd.new_ones(1, dtype=torch.bool), s_sd[1:] != s_sd[:-1]), dim=0)
                        grp_start = torch.cummax(torch.where(is_first, idx_sd, idx_sd.new_zeros(1)), dim=0).values
                        keep_sd = (idx_sd - grp_start) < self.max_num_neighbors
                        kept_raw = order_sd.masked_select(keep_sd)
                        keep_raw_mask = torch.zeros(m_dir, device=device, dtype=torch.bool)
                        keep_raw_mask.index_fill_(0, kept_raw, True)

                        sub_s = raw_s.index_select(0, kept_raw)
                        sub_r = raw_r.index_select(0, kept_raw)
                        sub_perm = torch.argsort(sub_s * n_total + sub_r, stable=True)
                        bb_senders = sub_s.index_select(0, sub_perm)
                        bb_receivers = sub_r.index_select(0, sub_perm)
                        bb_to_raw = kept_raw.index_select(0, sub_perm)
                    else:
                        bb_to_raw = torch.argsort(raw_s * n_total + raw_r, stable=True)
                        bb_senders = raw_s.index_select(0, bb_to_raw)
                        bb_receivers = raw_r.index_select(0, bb_to_raw)
                else:
                    bi = i_all.new_empty((0,))
                    bj = i_all.new_empty((0,))
                    bb_senders = i_all.new_empty((0,))
                    bb_receivers = i_all.new_empty((0,))
                    bb_to_raw = i_all.new_empty((0,))

            bb_vectors = (
                pos_req.index_select(0, bb_receivers) - pos_req.index_select(0, bb_senders)
                if bb_senders.numel() > 0
                else pos_req.new_empty((0, 3))
            )
            orb_layers, edges_final, charges, per_atom_e = backbone.forward_core(
                atomic_numbers,
                bb_senders,
                bb_receivers,
                bb_vectors,
                node_owner,
                sizes_gpu,
                total_charge,
                spin_multiplicity,
                allow_chunk=False,
            )

            e_sr = (
                per_atom_e.sum().unsqueeze(0)
                if b_mols == 1
                else torch.zeros(b_mols, device=device, dtype=torch.float32).index_add(0, node_owner, per_atom_e)
            )
            if backbone.has_charges and p_all > 0:
                q_pair = charges.index_select(0, i_all) * charges.index_select(0, j_all)
                if backbone.coulomb_sigma is None:
                    c_pair = q_pair / dist_ij
                else:
                    inv_s = 1.0 / (float(backbone.coulomb_sigma) * math.sqrt(2.0))
                    c_pair = q_pair * torch.erf(dist_ij * inv_s) / dist_ij
                if b_mols == 1:
                    e_coul = (float(backbone.coulomb_constant) * c_pair.sum()).unsqueeze(0)
                else:
                    e_coul = float(backbone.coulomb_constant) * torch.zeros(
                        b_mols, device=device, dtype=torch.float32
                    ).index_add(0, lay["pair_mol"], c_pair)
                e_inter = e_sr + e_coul
            else:
                e_inter = e_sr

            if e_inter.requires_grad:
                g_pos = torch.autograd.grad(e_inter.sum(), pos_req, create_graph=False)[0]
                f_inter = -g_pos.detach()
            else:
                f_inter = torch.zeros_like(positions)

        with torch.no_grad():
            if backbone.zbl_module is not None and p_bb > 0:
                if keep_raw_mask is not None:
                    w_pair = 0.5 * (
                        keep_raw_mask[:p_bb].to(torch.float64) + keep_raw_mask[p_bb:].to(torch.float64)
                    )
                else:
                    w_pair = torch.ones(p_bb, device=device, dtype=torch.float64)
                pair_valid = torch.ones(p_bb, device=device, dtype=torch.bool)
                e_zbl_f64, f_zbl = self._zbl_static_energy_forces(
                    positions.detach(),
                    atomic_numbers,
                    bi,
                    bj,
                    w_pair,
                    pair_valid,
                    backbone,
                    b_mols,
                    sizes_gpu,
                    node_owner,
                )
            else:
                e_zbl_f64 = torch.zeros(b_mols, device=device, dtype=torch.float64)
                f_zbl = torch.zeros_like(positions)

            e_ref_atom = backbone.e_ref_table.index_select(0, atomic_numbers.long())
            e_ref_sys = (
                e_ref_atom.sum().unsqueeze(0)
                if b_mols == 1
                else torch.zeros(b_mols, device=device, dtype=torch.float64).index_add(0, node_owner, e_ref_atom)
            )
            e_total_f64 = e_inter.detach().double() + e_zbl_f64 + e_ref_sys
            forces_b = (f_inter + f_zbl).reshape(b_mols, n_atoms, 3)

        if not return_features:
            return e_total_f64, forces_b

        return (
            e_total_f64,
            forces_b,
            [t.detach() for t in orb_layers],
            edges_final.detach(),
            charges.detach(),
            per_atom_e.detach(),
            bb_u_idx,
            bb_to_raw,
            keep_raw_mask,
        )

    def forward_ef_dynamic_equal(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        atom_budget: int = 2800,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """High-throughput dynamic-shape `(E, F)` across arbitrary `B` (streamed so `B=128, N=350` stays < 8 GiB VRAM)."""
        eff_budget = (
            min(int(atom_budget), int(self.dynamic_atom_budget))
            if self.dynamic_atom_budget > 0
            else int(atom_budget)
        )
        if b_mols * n_atoms <= eff_budget or b_mols == 1 or eff_budget <= 0:
            return self._ef_subbatch_dynamic_equal(
                backbone, positions, atomic_numbers, total_charge, spin_multiplicity, b_mols, n_atoms
            )
        sub_b = max(1, eff_budget // max(1, n_atoms))
        e_out = torch.empty((b_mols,), device=positions.device, dtype=torch.float64)
        f_out = positions.new_empty((b_mols, n_atoms, 3))
        for m0 in range(0, b_mols, sub_b):
            m1 = min(m0 + sub_b, b_mols)
            a0, a1 = m0 * n_atoms, m1 * n_atoms
            e_c, f_c = self._ef_subbatch_dynamic_equal(
                backbone,
                positions[a0:a1],
                atomic_numbers[a0:a1],
                total_charge[m0:m1],
                spin_multiplicity[m0:m1],
                m1 - m0,
                n_atoms,
            )
            e_out[m0:m1] = e_c
            f_out[m0:m1] = f_c
        return e_out, f_out

    def forward_efh_dynamic_equal(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        as_tensor: bool | str = True,
        rigid_table: torch.Tensor | None = None,
        rigid_gate: nn.Module | None = None,
        rigid_steps: int = 6,
        atom_budget: int = 2800,
    ):
        """Single-backbone-pass dynamic `(E, F, H)` (streamed across molecule tiles so B=128, N=350 stays < 8 GiB VRAM)."""
        tile_budget = (
            min(int(atom_budget), int(self.dynamic_atom_budget))
            if self.dynamic_atom_budget > 0
            else int(atom_budget)
        )
        if (
            tile_budget > 0
            and b_mols > 1
            and (b_mols * n_atoms) > tile_budget
            and as_tensor != "pair-blocks"
        ):
            sub_b = max(1, tile_budget // max(n_atoms, 1))
            if sub_b < b_mols:
                dim3 = 3 * n_atoms
                energies_out = torch.empty((b_mols,), device=positions.device, dtype=torch.float64)
                forces_out = positions.new_empty((b_mols, n_atoms, 3))
                dense_out = positions.new_empty((b_mols, dim3, dim3))
                for m0 in range(0, b_mols, sub_b):
                    m1 = min(m0 + sub_b, b_mols)
                    a0, a1 = m0 * n_atoms, m1 * n_atoms
                    e_t, f_t, h_t = self._forward_efh_dynamic_equal_tile(
                        backbone,
                        positions[a0:a1],
                        atomic_numbers[a0:a1],
                        total_charge[m0:m1],
                        spin_multiplicity[m0:m1],
                        m1 - m0,
                        n_atoms,
                        as_tensor=True,
                        rigid_table=rigid_table,
                        rigid_gate=rigid_gate,
                        rigid_steps=rigid_steps,
                        atom_budget=atom_budget,
                    )
                    energies_out[m0:m1] = e_t
                    forces_out[m0:m1] = f_t
                    dense_out[m0:m1] = h_t
                if as_tensor == "packed":
                    return energies_out, forces_out, dense_out.reshape(-1)
                if as_tensor:
                    return energies_out, forces_out, dense_out
                return energies_out, list(forces_out.unbind(0)), list(dense_out.unbind(0))

        return self._forward_efh_dynamic_equal_tile(
            backbone,
            positions,
            atomic_numbers,
            total_charge,
            spin_multiplicity,
            b_mols,
            n_atoms,
            as_tensor=as_tensor,
            rigid_table=rigid_table,
            rigid_gate=rigid_gate,
            rigid_steps=rigid_steps,
            atom_budget=atom_budget,
        )

    def _forward_efh_dynamic_equal_tile(
        self,
        backbone: FusedOrbBackbone,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        as_tensor: bool | str = True,
        rigid_table: torch.Tensor | None = None,
        rigid_gate: nn.Module | None = None,
        rigid_steps: int = 6,
        atom_budget: int = 8192,
    ):
        device = positions.device
        sub_b = b_mols if (b_mols * n_atoms <= atom_budget or b_mols == 1) else max(1, atom_budget // max(1, n_atoms))

        e_all: list[torch.Tensor] = []
        f_all: list[torch.Tensor] = []
        orb_chunks: list[list[torch.Tensor]] = [[] for _ in range(backbone.num_orb_layers)]
        charges_chunks: list[torch.Tensor] = []
        pae_chunks: list[torch.Tensor] = []
        bb_proj_raw_chunks: list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor | None]] = []

        for m0 in range(0, b_mols, sub_b):
            m1 = min(m0 + sub_b, b_mols)
            cur_b = m1 - m0
            a0, a1 = m0 * n_atoms, m1 * n_atoms
            e_c, f_c, orb_c, edges_c, q_c, pae_c, bb_u_idx_c, bb_to_raw_c, keep_mask_c = (
                self._ef_subbatch_dynamic_equal(
                    backbone,
                    positions[a0:a1],
                    atomic_numbers[a0:a1],
                    total_charge[m0:m1],
                    spin_multiplicity[m0:m1],
                    cur_b,
                    n_atoms,
                    return_features=True,
                )
            )
            e_all.append(e_c)
            f_all.append(f_c)
            for li, t_l in enumerate(orb_c):
                orb_chunks[li].append(t_l)
            charges_chunks.append(q_c)
            pae_chunks.append(pae_c)
            p_bb_c = int(bb_u_idx_c.numel())
            if p_bb_c > 0 and edges_c.numel() > 0:
                with torch.no_grad():
                    gated_e = edges_c.float() * self.head.orb_edge_gate.float()
                    bb_proj_c = _eval_tc_linear(gated_e, self.orb_edge_proj_pack)
                    bb_raw_c = bb_proj_c.new_zeros((2 * p_bb_c, 64))
                    bb_raw_c.index_copy_(0, bb_to_raw_c, bb_proj_c)
            else:
                bb_raw_c = positions.new_zeros((0, 64))
            bb_proj_raw_chunks.append((m0, cur_b, bb_u_idx_c, bb_raw_c, keep_mask_c))

        with torch.no_grad():
            energies = torch.cat(e_all, dim=0)
            forces_b = torch.cat(f_all, dim=0)
            orb_layers = [torch.cat(ch, dim=0) for ch in orb_chunks]
            charges = torch.cat(charges_chunks, dim=0)
            per_atom_e = torch.cat(pae_chunks, dim=0)

            lay = equal_size_layout_cache(b_mols, n_atoms, str(device))
            i_all, j_all = lay["i"], lay["j"]
            node_owner = lay["node_owner"]
            sizes_gpu = lay["sizes_gpu"]
            n_total = b_mols * n_atoms
            p_all = int(i_all.numel())
            p_per_mol = n_atoms * (n_atoms - 1) // 2

            if p_all > 0:
                delta_ij = positions.index_select(0, j_all) - positions.index_select(0, i_all)
                dist_ij = delta_ij.norm(dim=-1)
            else:
                delta_ij = positions.new_empty((0, 3))
                dist_ij = positions.new_empty((0,))

            read_idx = torch.nonzero(dist_ij < self.readout_cutoff, as_tuple=False).reshape(-1)
            n_read_u = int(read_idx.numel())
            ir = i_all.index_select(0, read_idx)
            jr = j_all.index_select(0, read_idx)
            dr = dist_ij.index_select(0, read_idx)
            delta_r = delta_ij.index_select(0, read_idx)
            ur = delta_r / dr.clamp_min(1e-8).unsqueeze(-1)
            bb_in_read = torch.nonzero(dr < 6.0, as_tuple=False).reshape(-1)
            p_bb = int(bb_in_read.numel())

            e_sym_u = positions.new_zeros((n_read_u, 64))
            e_anti_u = positions.new_zeros((n_read_u, 64))
            pres_u = positions.new_zeros((n_read_u,))
            if p_bb > 0:
                # Scatter each sub-batch's <6 A projected edge features onto global pair slots, then gather at read_idx[bb_in_read]
                e_sym_list: list[torch.Tensor] = []
                e_anti_list: list[torch.Tensor] = []
                pres_list: list[torch.Tensor] = []
                for _, _, bb_u_idx_c, bb_raw_c, keep_mask_c in bb_proj_raw_chunks:
                    pc = int(bb_u_idx_c.numel())
                    if pc == 0:
                        continue
                    e_ij_b = bb_raw_c[:pc]
                    e_ji_b = bb_raw_c[pc:]
                    e_sym_list.append(0.5 * (e_ij_b + e_ji_b))
                    e_anti_list.append(0.5 * (e_ij_b - e_ji_b))
                    if keep_mask_c is not None:
                        pres_list.append(torch.maximum(keep_mask_c[:pc].float(), keep_mask_c[pc:].float()))
                    else:
                        pres_list.append(positions.new_ones((pc,)))
                if e_sym_list:
                    e_sym_u.index_copy_(0, bb_in_read, torch.cat(e_sym_list, dim=0))
                    e_anti_u.index_copy_(0, bb_in_read, torch.cat(e_anti_list, dim=0))
                    pres_u.index_copy_(0, bb_in_read, torch.cat(pres_list, dim=0))

            phi_c, efield, coul_off, coul_diag = self._electrostatics_and_coulomb_from_geom(
                positions, charges, i_all, j_all, delta_ij, dist_ij,
                node_owner, sizes_gpu, backbone.coulomb_constant, backbone.coulomb_sigma,
            )

            numbers = atomic_numbers.long()
            h, z_emb, phi_scaled = self._init_node_state(
                numbers, orb_layers, charges, per_atom_e, phi_c, efield,
                node_owner, sizes_gpu, total_charge, spin_multiplicity,
            )

            msg_u = torch.nonzero(dr < self.msg_cutoff, as_tuple=False).reshape(-1)
            if msg_u.numel() > 0:
                mi, mj = ir.index_select(0, msg_u), jr.index_select(0, msg_u)
                mr, mu = dr.index_select(0, msg_u), ur.index_select(0, msg_u)
                m_src = torch.cat((mi, mj), dim=0)
                m_dst = torch.cat((mj, mi), dim=0)
                m_r = torch.cat((mr, mr), dim=0)
                m_u = torch.cat((mu, -mu), dim=0)
                m_env = poly_envelope(m_r, self.msg_cutoff)
                mr_rad = self.head.msg_radial(mr)
                e_sym_m = e_sym_u.index_select(0, msg_u)
                e_anti_m = e_anti_u.index_select(0, msg_u)
                pres_m = pres_u.index_select(0, msg_u)
                z_ms = z_emb.index_select(0, m_src)
                z_md = z_emb.index_select(0, m_dst)
                q_ms = charges.index_select(0, m_src)
                q_md = charges.index_select(0, m_dst)
                p_ms = phi_scaled.index_select(0, m_src)
                p_md = phi_scaled.index_select(0, m_dst)
                m_cond = torch.cat(
                    (
                        torch.cat((mr_rad, mr_rad), dim=0),
                        z_ms,
                        z_md,
                        torch.cat((e_sym_m, e_sym_m), dim=0),
                        torch.cat((e_anti_m, -e_anti_m), dim=0),
                        q_ms[:, None],
                        q_md[:, None],
                        (q_ms * q_md)[:, None],
                        (p_ms - p_md)[:, None],
                        torch.cat((pres_m, pres_m), dim=0)[:, None],
                    ),
                    dim=-1,
                )
                dst_ptr, dst_eid, dst_src = build_dst_csr_inference(m_src, m_dst, n_total)
            else:
                m_src = i_all.new_empty((0,))
                m_dst = i_all.new_empty((0,))
                m_u = positions.new_empty((0, 3))
                m_cond = positions.new_empty((0, self.msg_cond_dim))
                m_env = positions.new_empty((0,))
                dst_ptr = torch.zeros(n_total + 1, device=device, dtype=torch.int32)
                dst_eid = dst_src = torch.empty(0, device=device, dtype=torch.int32)

            h_work = self._run_message_blocks(
                h, m_src, m_dst, m_u, m_cond, m_env, dst_ptr, dst_eid, dst_src, allow_chunk=True
            )

            hn_ro, _, _, _, _ = _fast_equiv_rms_norm(h_work, *self.ro_norm, out_dtype=torch.float32)
            hp = _eval_packed_equiv_linear(hn_ro, self.ro_lin_w)

            blocks = coul_off
            row_sum = positions.new_zeros((n_total, 3, 3))
            cf_srcs: list[torch.Tensor] = []
            cf_dsts: list[torch.Tensor] = []
            cf_vecs: list[torch.Tensor] = []
            empty_act = ir.new_empty((0,), dtype=torch.int32)
            eye3 = torch.eye(3, device=device, dtype=torch.float32)[None]

            if n_read_u > 0:
                for st in range(0, n_read_u, self.readout_pair_chunk):
                    ed = min(st + self.readout_pair_chunk, n_read_u)
                    ir_c = ir[st:ed]
                    jr_c = jr[st:ed]
                    dr_c = dr[st:ed]
                    ur_c = ur[st:ed]
                    z_ir = z_emb.index_select(0, ir_c)
                    z_jr = z_emb.index_select(0, jr_c)
                    q_ir = charges.index_select(0, ir_c)
                    q_jr = charges.index_select(0, jr_c)
                    p_ir = phi_scaled.index_select(0, ir_c)
                    p_jr = phi_scaled.index_select(0, jr_c)

                    cond_even = torch.cat(
                        (
                            self.head.read_radial(dr_c),
                            0.5 * (z_ir + z_jr),
                            e_sym_u[st:ed],
                            0.5 * (q_ir + q_jr)[:, None],
                            (q_ir * q_jr)[:, None],
                            pres_u[st:ed, None],
                        ),
                        dim=-1,
                    )
                    cond_odd = torch.cat(
                        (
                            0.5 * (z_ir - z_jr),
                            e_anti_u[st:ed],
                            0.5 * (q_ir - q_jr)[:, None],
                            (p_ir - p_jr)[:, None],
                        ),
                        dim=-1,
                    )

                    inv_e, inv_o = undir_pair_inv_v2_norm_infer_op(
                        hp, ir_c, jr_c, ur_c, empty_act, self.ro_even_eps, self.ro_odd_eps
                    )
                    pair_mlps_fn = getattr(self, "_compiled_pair_mlps_dyn", None) or self._eval_pair_mlps_fast
                    direct, w_sym, w_asym, z_ij, z_ji = pair_mlps_fn(inv_e, inv_o, cond_even, cond_odd)
                    b_mat = undir_pair_block_v2_infer_op(hp, w_sym, w_asym, ir_c, jr_c, ur_c) * self.b_scale

                    u32 = ur_c.float()
                    e2 = u32[:, :, None] * u32[:, None, :] - (1.0 / 3.0) * eye3
                    b_mat = b_mat + direct[:, 0, None, None] * eye3 + direct[:, 1, None, None] * e2

                    w_phys = (1.0 / (1.0 + (dr_c / self.decay_scale).pow(3))) * poly_envelope(
                        dr_c, self.readout_cutoff
                    )
                    act_blk = b_mat * w_phys[:, None, None]
                    row_sum.index_add_(0, ir_c, act_blk)
                    row_sum.index_add_(0, jr_c, act_blk.transpose(-1, -2))
                    blocks.index_add_(0, read_idx[st:ed], act_blk)

                    if self.use_charge_flux and self.has_ro_cf:
                        cf_sub = torch.nonzero(dr_c < self.charge_flux_cutoff, as_tuple=False).reshape(-1)
                        if cf_sub.numel() > 0:
                            cs, cd, cv = self._eval_cf_from_z(
                                hp,
                                z_ij.index_select(0, cf_sub),
                                z_ji.index_select(0, cf_sub),
                                ir_c.index_select(0, cf_sub),
                                jr_c.index_select(0, cf_sub),
                                dr_c.index_select(0, cf_sub),
                                ur_c.index_select(0, cf_sub),
                            )
                            cf_srcs.append(cs)
                            cf_dsts.append(cd)
                            cf_vecs.append(cv)

            diagonal = coul_diag - 0.5 * (row_sum + row_sum.transpose(-1, -2))
            if cf_srcs:
                pol_off, pol_diag = self._charge_flux_equal_batched(
                    positions,
                    charges,
                    b_mols,
                    n_atoms,
                    node_owner,
                    lay["local_atom"],
                    lay["local_i"],
                    lay["local_j"],
                    lay["pair_mol"],
                    torch.cat(cf_srcs, dim=0),
                    torch.cat(cf_dsts, dim=0),
                    torch.cat(cf_vecs, dim=0),
                    backbone.coulomb_constant,
                )
                blocks = blocks + pol_off
                diagonal = diagonal + pol_diag

            if self.use_zbl and backbone.zbl_module is not None and p_bb > 0:
                bb_orig_idx = read_idx.index_select(0, bb_in_read)
                zbl_off_sub, zbl_diag = zbl_pair_blocks(
                    positions,
                    numbers,
                    i_all.index_select(0, bb_orig_idx),
                    j_all.index_select(0, bb_orig_idx),
                    backbone.zbl_module,
                    sizes=sizes_gpu,
                    node_owner=node_owner,
                )
                blocks.index_add_(0, bb_orig_idx, zbl_off_sub)
                diagonal = diagonal + zbl_diag

            if as_tensor == "pair-blocks" and rigid_table is None:
                return energies, forces_b, (blocks, diagonal)

            dense = fused_assemble_equal_dense(
                blocks, diagonal, lay["local_i"], lay["local_j"], lay["pair_mol"], b_mols, n_atoms
            )
            if rigid_table is not None:
                dense = fast_rigid_project_equal(
                    dense,
                    positions.reshape(b_mols, n_atoms, 3),
                    forces_b,
                    numbers.reshape(b_mols, n_atoms),
                    rigid_table,
                    gate=rigid_gate,
                    steps=rigid_steps,
                )

            if as_tensor == "packed":
                return energies, forces_b, dense.reshape(-1)
            if as_tensor:
                return energies, forces_b, dense
            return energies, list(forces_b.unbind(0)), list(dense.unbind(0))

    @staticmethod
    def _zbl_static_energy_forces(
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        ia: torch.Tensor,
        ja: torch.Tensor,
        w_pair: torch.Tensor,
        pair_valid: torch.Tensor,
        backbone: FusedOrbBackbone,
        b_mols: int,
        sizes_gpu: torch.Tensor,
        node_owner: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """100% static-shape analytical FP64 ZBL pair energy `[B]` and conservative forces `[N_total, 3]`."""
        device = positions.device
        n_atoms_tot = int(positions.shape[0])
        m = int(ia.numel())
        if m == 0:
            return (
                torch.zeros(b_mols, device=device, dtype=torch.float64),
                torch.zeros_like(positions),
            )

        a_pref = backbone.zbl_a_pref
        a_exp = backbone.zbl_a_exp
        p_val = backbone.zbl_p_val
        cov_radii = backbone.zbl_cov_radii
        c_vec = backbone.zbl_c_vec
        d_vec = backbone.zbl_d_vec

        pos64 = positions.double()
        da = pos64.index_select(0, ia) - pos64.index_select(0, ja)
        r_raw = torch.linalg.norm(da, dim=-1)

        z_idx = atomic_numbers.long() + 1
        zu_i = z_idx.index_select(0, ia)
        zv_i = z_idx.index_select(0, ja)
        rm = cov_radii.index_select(0, zu_i) + cov_radii.index_select(0, zv_i)
        active = pair_valid & (r_raw > 0.0) & (r_raw < rm) & (w_pair > 0.0)

        ra = torch.where(active, r_raw, torch.ones_like(r_raw))
        rm_safe = torch.where(active, rm, torch.full_like(rm, 2.0))
        zu = zu_i.double()
        zv = zv_i.double()

        a_screen = (a_pref * 0.529) / (torch.pow(zu, a_exp) + torch.pow(zv, a_exp))
        inv_a = 1.0 / a_screen
        exp_term = torch.exp(-d_vec * (ra * inv_a).unsqueeze(0))
        c_exp = c_vec * exp_term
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
        inv_rm = 1.0 / rm_safe
        t = ra * inv_rm
        tp_m1 = torch.pow(t, p_val - 1.0)
        tp = tp_m1 * t
        tp_1 = tp * t
        tp_2 = tp_1 * t

        env = 1.0 - A * tp + B * tp_1 - C * tp_2
        denv = (-A * p_val * tp_m1 + B * (p_val + 1.0) * tp - C * (p_val + 2.0) * tp_1) * inv_rm

        pair_owner = node_owner.index_select(0, ia)
        scale = w_pair
        if backbone.zbl_node_agg == "mean":
            sizes_d = sizes_gpu.to(dtype=torch.float64)
            scale = scale / sizes_d.index_select(0, pair_owner)

        v_pair = torch.where(active, (v_raw * env) * scale, torch.zeros_like(v_raw))
        dv_pair = torch.where(active, (dv_raw * env + v_raw * denv) * scale, torch.zeros_like(dv_raw))

        if b_mols == 1:
            e_zbl = v_pair.sum().unsqueeze(0)
        else:
            e_zbl = torch.zeros(b_mols, device=device, dtype=torch.float64).index_add(0, pair_owner, v_pair)

        unit = da * inv_r[:, None]
        f_vec = (-dv_pair)[:, None] * unit  # Force on ia from ja: -dV/dx_ia = -V'(r) * (x_ia - x_ja)/r
        f_zbl64 = torch.zeros((n_atoms_tot, 3), device=device, dtype=torch.float64)
        f_zbl64.index_add_(0, ia, f_vec)
        f_zbl64.index_add_(0, ja, -f_vec)
        return e_zbl, f_zbl64.to(positions.dtype)

    @staticmethod
    def _zbl_static_blocks(
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        ia: torch.Tensor,
        ja: torch.Tensor,
        pair_valid: torch.Tensor,
        backbone: FusedOrbBackbone,
        sizes_gpu: torch.Tensor,
        node_owner: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """100% static-shape (zero `nonzero`, fullgraph-compile safe) analytical FP64 ZBL pair blocks."""
        orig_dtype = positions.dtype
        device = positions.device
        n_atoms = int(positions.shape[0])
        m = int(ia.numel())
        if m == 0:
            return positions.new_zeros((0, 3, 3)), positions.new_zeros((n_atoms, 3, 3))

        a_pref = backbone.zbl_a_pref
        a_exp = backbone.zbl_a_exp
        p_val = backbone.zbl_p_val
        cov_radii = backbone.zbl_cov_radii
        c_vec = backbone.zbl_c_vec
        d_vec = backbone.zbl_d_vec
        eye = backbone.zbl_eye64

        pos64 = positions.double()
        da = pos64.index_select(0, ia) - pos64.index_select(0, ja)
        r_raw = torch.linalg.norm(da, dim=-1)

        z_idx = atomic_numbers.long() + 1
        zu_i = z_idx.index_select(0, ia)
        zv_i = z_idx.index_select(0, ja)
        rm = cov_radii.index_select(0, zu_i) + cov_radii.index_select(0, zv_i)
        active = pair_valid & (r_raw > 0.0) & (r_raw < rm)

        ra = torch.where(active, r_raw, torch.ones_like(r_raw))
        rm_safe = torch.where(active, rm, torch.full_like(rm, 2.0))
        zu = zu_i.double()
        zv = zv_i.double()

        a_screen = (a_pref * 0.529) / (torch.pow(zu, a_exp) + torch.pow(zv, a_exp))
        inv_a = 1.0 / a_screen
        exp_term = torch.exp(-d_vec * (ra * inv_a).unsqueeze(0))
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

        A = 0.5 * (p_val + 1.0) * (p_val + 2.0)
        B = p_val * (p_val + 2.0)
        C = 0.5 * p_val * (p_val + 1.0)
        inv_rm = 1.0 / rm_safe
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

        dv = dv_raw * env + v_raw * denv
        d2v = d2v_raw * env + 2.0 * dv_raw * denv + v_raw * d2env
        if backbone.zbl_node_agg == "mean":
            sizes_d = sizes_gpu.to(dtype=torch.float64)
            scale = 1.0 / sizes_d.index_select(0, node_owner.index_select(0, ia))
            dv = dv * scale
            d2v = d2v * scale

        unit = da * inv_r[:, None]
        outer = unit[:, :, None] * unit[:, None, :]
        b_ii = (d2v - dv * inv_r)[:, None, None] * outer + (dv * inv_r)[:, None, None] * eye[None]
        b_ii = torch.where(active[:, None, None], b_ii, torch.zeros_like(b_ii))

        diag_blocks = torch.zeros((n_atoms, 3, 3), device=device, dtype=torch.float64)
        diag_blocks.index_add_(0, ia, b_ii)
        diag_blocks.index_add_(0, ja, b_ii)
        return (-b_ii).to(orig_dtype), diag_blocks.to(orig_dtype)


# ==============================================================================
# PART 3: PURE-TENSOR RIGID PROJECTION, END-TO-END CUDA GRAPH ENGINE & PREDICTOR
# ==============================================================================


def _fast_basis_pure_tensor(
    x: torch.Tensor,
    f: torch.Tensor,
    z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-tensor FP64 rigid-motion basis `(Q [B, 3N, 6], Y [B, 3N, 6])` with zero cuSOLVER/SVD calls.

    Exploits exact block-diagonality `[tr, rot(x)]^T [tr, rot(x)] = blkdiag(N_valid * I_3, I_rot_3x3)`
    after centroid centering, diagonalizing `I_rot_3x3` via 8 unrolled cyclic Jacobi sweeps (< 1e-15 vs SVD,
    rank-deficient safe for colinear molecules like CO2/N2 and single atoms).
    """
    b_sz, _, _ = x.shape
    mask = (z > 0).unsqueeze(-1).to(x.dtype)
    n_val = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    eye = torch.eye(3, device=x.device, dtype=x.dtype)

    xc = (x - (x * mask).sum(dim=1, keepdim=True) / n_val) * mask
    fc = (f - (f * mask).sum(dim=1, keepdim=True) / n_val) * mask
    rx = torch.linalg.cross(eye[None, None], xc[:, :, None, :]).mT.flatten(1, 2)
    br = (-torch.linalg.cross(eye[None, None], fc[:, :, None, :]).mT).flatten(1, 2)

    tr = (mask[..., None] * eye).flatten(1, 2)
    d_tr = n_val.squeeze(-1).sqrt().expand(b_sz, 3)
    has_atoms = (mask.sum(dim=1).squeeze(-1) > 0.5)[:, None]
    q_tr = torch.where(has_atoms[:, None, :], tr / d_tr[:, None, :], torch.zeros_like(tr))
    y_tr = torch.zeros_like(q_tr)

    g = rx.mT @ rx
    v = eye.unsqueeze(0).expand(b_sz, 3, 3).clone()
    pairs = ((0, 1, 2), (0, 2, 1), (1, 2, 0))
    for _ in range(8):
        for p, q_idx, r_idx in pairs:
            g_pp = g[:, p, p]
            g_qq = g[:, q_idx, q_idx]
            g_pq = g[:, p, q_idx]
            active = g_pq.abs() > 1e-30
            tau = (g_qq - g_pp) / torch.where(active, 2.0 * g_pq, torch.ones_like(g_pq))
            t = torch.where(
                tau >= 0.0,
                1.0 / (tau + torch.sqrt(1.0 + tau * tau)),
                -1.0 / (-tau + torch.sqrt(1.0 + tau * tau)),
            )
            t = torch.where(active, t, torch.zeros_like(t))
            c = torch.rsqrt(1.0 + t * t)
            s = t * c

            n_pp = c * c * g_pp - 2.0 * s * c * g_pq + s * s * g_qq
            n_qq = s * s * g_pp + 2.0 * s * c * g_pq + c * c * g_qq
            g_pr = g[:, p, r_idx]
            g_qr = g[:, q_idx, r_idx]
            n_pr = c * g_pr - s * g_qr
            n_qr = s * g_pr + c * g_qr
            z_off = torch.zeros_like(g_pq)

            rows = [None, None, None]
            row_p = [None, None, None]
            row_p[p], row_p[q_idx], row_p[r_idx] = n_pp, z_off, n_pr
            row_q = [None, None, None]
            row_q[p], row_q[q_idx], row_q[r_idx] = z_off, n_qq, n_qr
            row_r = [None, None, None]
            row_r[p], row_r[q_idx], row_r[r_idx] = n_pr, n_qr, g[:, r_idx, r_idx]
            rows[p] = torch.stack(row_p, dim=-1)
            rows[q_idx] = torch.stack(row_q, dim=-1)
            rows[r_idx] = torch.stack(row_r, dim=-1)
            g = torch.stack(rows, dim=-2)

            vp, vq, vr = v[:, :, p], v[:, :, q_idx], v[:, :, r_idx]
            cols = [None, None, None]
            cols[p] = c[:, None] * vp - s[:, None] * vq
            cols[q_idx] = s[:, None] * vp + c[:, None] * vq
            cols[r_idx] = vr
            v = torch.stack(cols, dim=-1)

    evals = torch.diagonal(g, dim1=-2, dim2=-1).clamp_min(0.0)
    d_rot = torch.sqrt(evals)
    d_max = torch.maximum(d_tr.amax(dim=-1, keepdim=True), d_rot.amax(dim=-1, keepdim=True))
    keep_tr = (d_tr > d_max * 1e-7) & has_atoms
    keep_rot = d_rot > d_max * 1e-7

    q_tr = q_tr * keep_tr[:, None, :]
    inv_d_rot = torch.where(keep_rot, 1.0 / d_rot.clamp_min(1e-10), torch.zeros_like(d_rot))
    q_rot = (rx @ v) * inv_d_rot[:, None, :]
    y_rot = (br @ v) * inv_d_rot[:, None, :]

    q_all = torch.cat((q_tr, q_rot), dim=-1)
    y_all = torch.cat((y_tr, y_rot), dim=-1)
    t_mat = q_all.mT @ y_all
    return q_all, y_all - q_all @ ((t_mat - t_mat.mT) * 0.5)


def _spd_inv_6x6(m: torch.Tensor) -> torch.Tensor:
    """Pure-tensor unrolled `6x6` Cholesky inverse (zero cuSOLVER/MAGMA calls, 100% TorchInductor-fusible)."""
    eps = torch.finfo(m.dtype).tiny
    l_mat: list[list[Any]] = [[None] * 6 for _ in range(6)]
    for i in range(6):
        for j in range(i + 1):
            s = m[..., i, j]
            for k in range(j):
                s = s - l_mat[i][k] * l_mat[j][k]
            if i == j:
                l_mat[i][i] = torch.sqrt(s.clamp_min(eps))
            else:
                l_mat[i][j] = s / l_mat[j][j]

    z_mat: list[list[Any]] = [[None] * 6 for _ in range(6)]
    z0 = torch.zeros_like(m[..., 0, 0])
    o1 = torch.ones_like(z0)
    for i in range(6):
        for j in range(i + 1):
            s = o1 if i == j else z0
            for k in range(j, i):
                s = s - l_mat[i][k] * z_mat[k][j]
            z_mat[i][j] = s / l_mat[i][i]

    rows: list[list[Any]] = []
    for i in range(6):
        row: list[Any] = []
        for j in range(6):
            if j < i:
                row.append(rows[j][i])
            else:
                s = z_mat[j][i] * z_mat[j][j]
                for k in range(j + 1, 6):
                    s = s + z_mat[k][i] * z_mat[k][j]
                row.append(s)
        rows.append(row)
    return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)


def _fast_rigid_weights(
    x: torch.Tensor,
    z: torch.Tensor,
    table_f64: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = (z == 1).long()
    diff = x[:, :, None] - x[:, None]
    d = torch.sqrt((diff * diff).sum(dim=-1))
    v = (4.0 * d + 0.5).clamp(1.0, 31.0)
    i = v.long().clamp_max(30)
    a = v - i.to(x.dtype)
    a = a.square() * (3.0 - 2.0 * a)
    ix = 32 * (g[:, :, None] + g[:, None])
    t = table_f64.log()
    flat_shape = ix.shape
    t_ix = t.index_select(0, ix.reshape(-1)).reshape(flat_shape)
    t_lo = t.index_select(0, (ix + i).reshape(-1)).reshape(flat_shape)
    t_hi = t.index_select(0, (ix + i + 1).reshape(-1)).reshape(flat_shape)
    w = torch.where(d == 0.0, t_ix, torch.lerp(t_lo, t_hi, a)).exp() / table_f64[0]
    return w, d


def fast_rigid_project_equal(
    hessian: torch.Tensor,
    positions_b: torch.Tensor,
    forces_b: torch.Tensor,
    z_b: torch.Tensor,
    table_f64: torch.Tensor,
    *,
    gate: nn.Module | None = None,
    steps: int = 6,
) -> torch.Tensor:
    """Zero-cuSOLVER, TorchInductor & CUDAGraph-safe force-consistent `RigidProjection` on `[B, 3N, 3N]`."""
    single = hessian.ndim == 2
    if single:
        hessian = hessian.unsqueeze(0)
        positions_b = positions_b.unsqueeze(0)
        forces_b = forces_b.unsqueeze(0)
        z_b = z_b.unsqueeze(0)

    dtype = torch.float64 if hessian.dtype == torch.float64 else torch.float32
    b_sz, n_at = positions_b.shape[:2]
    x64 = positions_b.double()
    f64 = forces_b.double()
    t64 = table_f64.double()
    q64, y64 = _fast_basis_pure_tensor(x64, f64, z_b)
    w64, d64 = _fast_rigid_weights(x64, z_b, t64)
    atom_valid = z_b > 0
    pair_valid = atom_valid[:, :, None] & atom_valid[:, None, :]
    w64 = torch.where(pair_valid, w64, torch.zeros_like(w64))
    if gate is not None:
        w = gate(hessian.float(), z_b, forces_b.float(), d64.float(), w64.float()).to(dtype)
        w = torch.where(pair_valid, w, torch.zeros_like(w))
    else:
        w = w64.to(dtype)

    q = q64.to(dtype)
    y = y64.to(dtype)
    h = hessian.to(dtype)
    s = (h + h.mT) * 0.5

    # Preconditioner inverse in FP64 via unrolled 6x6 Cholesky (zero cuSOLVER!) -> cast to solve dtype
    atom64 = q64.reshape(b_sz, n_at, 3, 6)
    gram64 = (w64 @ (atom64.mT @ atom64).flatten(2)).reshape(b_sz, n_at, 6, 6)
    ridge64 = gram64.diagonal(dim1=-2, dim2=-1).amax(-1, keepdim=True) * torch.finfo(dtype).eps
    inactive64 = (q64.square().sum(1) < 0.5).to(torch.float64)
    dummy_atom64 = (~atom_valid).to(torch.float64).unsqueeze(-1)
    inv = _spd_inv_6x6(gram64 + torch.diag_embed(inactive64[:, None, :] + dummy_atom64 + ridge64)).to(dtype)

    def _pre(r_in: torch.Tensor) -> torch.Tensor:
        return (r_in.reshape(b_sz, n_at, 3, 6) @ inv).reshape_as(r_in)

    def _apply(p_in: torch.Tensor) -> torch.Tensor:
        c = p_in @ q.mT
        return ((c + c.mT).reshape(b_sz, n_at, 3, n_at, 3) * w[:, :, None, :, None]).reshape_as(s)

    def _dot(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return (left * right).sum((1, 2), keepdim=True)

    r = y - s @ q
    p = _pre(r)
    rr = _dot(r, p)
    sol = torch.zeros_like(p)
    for _ in range(steps):
        v = _apply(p) @ q
        den = _dot(p, v)
        alpha = torch.where(den > 1e-18, rr / den.clamp_min(1e-18), torch.zeros_like(den))
        sol = sol + alpha * p
        r = r - alpha * v
        g_vec = _pre(r)
        nxt = _dot(r, g_vec)
        p = g_vec + (nxt / rr.clamp_min(1e-18)) * p
        rr = nxt

    mat = s + _apply(sol)
    e = y - mat @ q
    m = e @ q.mT
    out = mat + m + m.mT - q @ (q.mT @ e) @ q.mT
    res = 0.5 * (out + out.mT)
    return res[0] if single else res


FusedHIPOrbHead = FusedCartesianHeadInference
