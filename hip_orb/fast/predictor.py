"""End-to-end `FastHIPOrbPredictor` with ragged `(N_pad, E_pad)` CUDA Graphs, zero-copy padded GPU tensors, and sub-8 GiB streaming."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hip_orb.block_layout import layout
from hip_orb.fast.backbone import FusedOrbBackbone
from hip_orb.fast.head import FusedCartesianHeadInference, FusedHIPOrbHead, fast_rigid_project_equal
from hip_orb.fast.ops import equal_size_layout_cache
from hip_orb.kernels.gemm import _resolve_linear_modes

@dataclass
class _CapturedGraphEntry:
    b_mols: int
    n_atoms: int
    cap_read_u: int
    cap_msg_u: int
    cap_bb_u: int
    can_overflow: bool
    graph: Any  # torch.cuda.CUDAGraph | None
    compiled_fn: Any
    static_pos: torch.Tensor
    static_z: torch.Tensor
    static_q: torch.Tensor
    static_s: torch.Tensor
    static_overflow_gpu: torch.Tensor
    pinned_overflow_cpu: torch.Tensor
    static_out: torch.Tensor


@dataclass
class _CapturedEFGraphEntry:
    b_mols: int
    n_atoms: int
    cap_bb_u: int
    can_overflow: bool
    graph: Any
    compiled_fn: Any
    static_pos: torch.Tensor
    static_z: torch.Tensor
    static_q: torch.Tensor
    static_s: torch.Tensor
    static_overflow_gpu: torch.Tensor
    pinned_overflow_cpu: torch.Tensor
    static_e: torch.Tensor
    static_f: torch.Tensor


@dataclass
class _CapturedEFHGraphEntry:
    b_mols: int
    n_atoms: int
    cap_read_u: int
    cap_msg_u: int
    cap_bb_u: int
    do_proj: bool
    can_overflow: bool
    graph: Any
    static_pos: torch.Tensor
    static_z: torch.Tensor
    static_q: torch.Tensor
    static_s: torch.Tensor
    static_overflow_gpu: torch.Tensor
    pinned_overflow_cpu: torch.Tensor
    static_e: torch.Tensor
    static_f: torch.Tensor
    static_h: torch.Tensor


RAGGED_ATOM_BUCKETS: tuple[int, ...] = (16, 32, 48, 64, 96, 128, 192, 256, 384, 512)


def _pick_atom_bucket(max_n: int, buckets: tuple[int, ...] = RAGGED_ATOM_BUCKETS) -> int:
    for b in buckets:
        if b >= max_n:
            return b
    return max_n


class FastHIPOrbPredictor:
    """High-speed inference orchestrator combining FusedOrbBackbone, FusedCartesianHeadInference,
    single-pass `(E, F)` & `(E, F, H + RigidProjection)`, bucketed ragged `CUDAGraph`s, and streamed sub-batching.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        backbone_dtype: str | torch.dtype = "fp16",
        head_dtype: str | torch.dtype = "fp16",
        precision_mode: str = "rescaled",
        use_compile: bool = True,
        use_cuda_graphs: bool = True,
        use_ragged_bucket_graphs: bool = True,
        ragged_atom_buckets: tuple[int, ...] = RAGGED_ATOM_BUCKETS,
        cuda_graph_max_batch: int = 8,
        cuda_graph_max_total_atoms: int = 2800,
        dynamic_atom_budget: int = 1400,
        readout_pair_chunk: int = 65_536,
        backbone_edge_chunk: int = 262_144,
        msg_edge_chunk: int = 262_144,
        rigid_table: Any = None,
        rigid_gate_state: dict | None = None,
        project_rigid: bool = False,
        rigid_steps: int = 6,
    ):
        self.model = model
        self.device = next(model.head.parameters()).device
        self.precision_mode = str(precision_mode).lower().strip()
        self.bb_lin_mode, self.msg_lin_mode, self.ro_lin_mode = _resolve_linear_modes(
            backbone_dtype, head_dtype, precision_mode, device=self.device
        )
        if self.device.type == "cuda" and any(
            m in ("fp16_ozaki2", "fp8_ozaki3", "fp8_ozaki2")
            for m in (self.bb_lin_mode, self.msg_lin_mode, self.ro_lin_mode)
        ):
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
        self.use_compile = bool(use_compile and self.device.type == "cuda")
        self.use_cuda_graphs = bool(use_cuda_graphs and self.device.type == "cuda")
        self.use_ragged_bucket_graphs = bool(use_ragged_bucket_graphs)
        self.ragged_atom_buckets = tuple(int(x) for x in ragged_atom_buckets)
        self.cuda_graph_max_batch = int(cuda_graph_max_batch)
        self.cuda_graph_max_total_atoms = int(cuda_graph_max_total_atoms)
        self.dynamic_atom_budget = int(dynamic_atom_budget)
        adapter = getattr(model, "adapter", None)
        max_nn = int(getattr(adapter, "max_num_neighbors", 120) or 120) if adapter is not None else 120

        if rigid_table is None:
            rigid_table = getattr(model, "rigid_table", None)
        if rigid_gate_state is None:
            rigid_gate_state = getattr(model, "rigid_gate_state", None)
        self.rigid_table: torch.Tensor | None = None
        self.rigid_gate: nn.Module | None = None
        if rigid_table is not None:
            tbl = torch.as_tensor(rigid_table, dtype=torch.float64, device=self.device).detach().clone()
            if tbl.shape != (96,) or not bool(torch.isfinite(tbl).all()) or bool((tbl <= 0).any()):
                raise ValueError("Expected 96 positive finite block variances for rigid_table")
            self.rigid_table = tbl
            if rigid_gate_state is not None:
                from hip_orb.physics.rigid_projection import _Gate

                g_mod = _Gate().to(self.device).eval().requires_grad_(False)
                g_mod.load_state_dict(rigid_gate_state)
                self.rigid_gate = g_mod
        self.project_rigid = bool(project_rigid)
        self.rigid_steps = int(rigid_steps)
        if self.project_rigid and self.rigid_table is None:
            raise ValueError("project_rigid=True requires rigid_table (96 positive variances, e.g. ckpt['table'])")

        self.backbone = FusedOrbBackbone(
            model.base,
            num_orb_layers=model.head.num_orb_layers,
            backbone_dtype=backbone_dtype,
            lin_mode=self.bb_lin_mode,
            edge_chunk=backbone_edge_chunk,
        ).to(self.device).eval()

        self.head_infer = FusedCartesianHeadInference(
            model.head,
            head_dtype=head_dtype,
            msg_lin_mode=self.msg_lin_mode,
            ro_lin_mode=self.ro_lin_mode,
            max_num_neighbors=max_nn,
            readout_pair_chunk=readout_pair_chunk,
            msg_edge_chunk=msg_edge_chunk,
            dynamic_atom_budget=dynamic_atom_budget,
        ).to(self.device).eval()

        self._graph_cache: dict[tuple[int, int], _CapturedGraphEntry] = {}
        self._ef_graph_cache: dict[tuple[int, int], _CapturedEFGraphEntry] = {}
        self._efh_graph_cache: dict[tuple[int, int, bool], _CapturedEFHGraphEntry] = {}
        self._compiled_static_cache: dict[tuple[int, int], tuple[tuple[int, int, int], bool, Any, torch.Tensor]] = {}
        self._pinned_host_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        if self.use_compile:
            if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
                dc = torch._dynamo.config
                dc.cache_size_limit = max(getattr(dc, "cache_size_limit", 8), 256)
                if hasattr(dc, "recompile_limit"):
                    dc.recompile_limit = max(getattr(dc, "recompile_limit", 8), 256)
                if hasattr(dc, "accumulated_cache_size_limit"):
                    dc.accumulated_cache_size_limit = max(getattr(dc, "accumulated_cache_size_limit", 64), 512)
            self.head_infer._compiled_node_ffn_dyn = torch.compile(self.head_infer._run_node_ffn, dynamic=True)
            self.head_infer._compiled_pair_mlps_dyn = torch.compile(self.head_infer._eval_pair_mlps_fast, dynamic=True)
            self.backbone._compiled_featurize_dyn = torch.compile(self.backbone._featurize_edges, dynamic=True)

    def _run_unwrapped_static(
        self,
        pos: torch.Tensor,
        z: torch.Tensor,
        q: torch.Tensor,
        s: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        cap_read: int,
        cap_msg: int,
        cap_bb: int,
        overflow_gpu: torch.Tensor,
        lay: dict[str, Any],
    ) -> torch.Tensor:
        return self.head_infer.forward_static_equal(
            self.backbone, pos, z, q, s, b_mols, n_atoms, cap_read, cap_msg, cap_bb, overflow_gpu, lay=lay
        )

    def _build_static_callable(
        self,
        b_mols: int,
        n_atoms: int,
        caps: tuple[int, int, int],
    ):
        cap_read, cap_msg, cap_bb = caps
        lay = equal_size_layout_cache(b_mols, n_atoms, str(self.device))

        def _specialized_static(
            p_in: torch.Tensor,
            z_in: torch.Tensor,
            q_in: torch.Tensor,
            s_in: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return self.head_infer.forward_static_equal_functional(
                self.backbone,
                p_in,
                z_in,
                q_in,
                s_in,
                b_mols,
                n_atoms,
                cap_read,
                cap_msg,
                cap_bb,
                lay=lay,
            )

        if self.use_compile:
            return torch.compile(_specialized_static, fullgraph=True, dynamic=False)
        return _specialized_static

    def _build_ef_static_callable(
        self,
        b_mols: int,
        n_atoms: int,
        cap_bb: int,
    ):
        lay = equal_size_layout_cache(b_mols, n_atoms, str(self.device))

        def _specialized_ef(
            p_in: torch.Tensor,
            z_in: torch.Tensor,
            q_in: torch.Tensor,
            s_in: torch.Tensor,
        ):
            return self.head_infer.forward_ef_only_static_functional(
                self.backbone,
                p_in,
                z_in,
                q_in,
                s_in,
                b_mols,
                n_atoms,
                cap_bb,
                lay=lay,
            )

        if self.use_compile:
            return torch.compile(_specialized_ef, fullgraph=True, dynamic=False)
        return _specialized_ef

    def _build_efh_static_callables(
        self,
        b_mols: int,
        n_atoms: int,
        caps: tuple[int, int, int],
        do_proj: bool,
    ):
        cap_read, cap_msg, cap_bb = caps
        lay = equal_size_layout_cache(b_mols, n_atoms, str(self.device))
        rigid_tbl = self.rigid_table
        rigid_gate = self.rigid_gate
        rigid_steps = self.rigid_steps

        def _ef_stage(
            p_in: torch.Tensor,
            z_in: torch.Tensor,
            q_in: torch.Tensor,
            s_in: torch.Tensor,
        ):
            return self.head_infer.forward_ef_for_efh_static_functional(
                self.backbone,
                p_in,
                z_in,
                q_in,
                s_in,
                b_mols,
                n_atoms,
                cap_read,
                cap_bb,
                lay=lay,
            )

        def _head_stage(
            p_det: torch.Tensor,
            z_in: torch.Tensor,
            q_in: torch.Tensor,
            s_in: torch.Tensor,
            forces_b: torch.Tensor,
            orb_layers: list[torch.Tensor],
            edges_final: torch.Tensor,
            charges: torch.Tensor,
            per_atom_e: torch.Tensor,
            delta_det: torch.Tensor,
            dist_det: torch.Tensor,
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
        ) -> tuple[torch.Tensor, torch.Tensor]:
            p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
            if p_all == 0:
                dense = p_det.new_zeros((b_mols, 3 * n_atoms, 3 * n_atoms))
                ov_out = ov_in
            else:
                dense, ov_out = self.head_infer._head_only_from_bb_static_functional(
                    self.backbone,
                    p_det,
                    z_in,
                    q_in,
                    s_in,
                    orb_layers,
                    edges_final,
                    charges,
                    per_atom_e,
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
                    ov_in,
                    b_mols,
                    n_atoms,
                    cap_read,
                    cap_msg,
                    cap_bb,
                    lay,
                )
            if do_proj and rigid_tbl is not None:
                dense = fast_rigid_project_equal(
                    dense,
                    p_det.reshape(b_mols, n_atoms, 3),
                    forces_b,
                    z_in.reshape(b_mols, n_atoms),
                    rigid_tbl,
                    gate=rigid_gate,
                    steps=rigid_steps,
                )
            return dense, ov_out

        if self.use_compile:
            return (
                torch.compile(_ef_stage, fullgraph=True, dynamic=False),
                torch.compile(_head_stage, fullgraph=True, dynamic=False),
            )
        return _ef_stage, _head_stage

    def clear_cuda_graphs(self) -> None:
        self._graph_cache.clear()
        self._ef_graph_cache.clear()
        self._efh_graph_cache.clear()
        self._compiled_static_cache.clear()
        self._pinned_host_cache.clear()
        equal_size_layout_cache.cache_clear()

    @staticmethod
    def _round_cap(observed: int, max_possible: int, margin: float = 1.45, floor_val: int = 256) -> int:
        if max_possible <= 2500:
            return max_possible
        est = max(floor_val, int(math.ceil(observed * margin)))
        aligned = ((est + 255) // 256) * 256
        return min(max_possible, aligned)

    def _estimate_initial_caps(
        self,
        positions_gpu: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        z_gpu: torch.Tensor | None = None,
    ) -> tuple[int, int, int]:
        p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
        if p_all <= 2500:
            return p_all, p_all, p_all
        lay = equal_size_layout_cache(b_mols, n_atoms, str(self.device))
        delta = positions_gpu.index_select(0, lay["j"]) - positions_gpu.index_select(0, lay["i"])
        dist = delta.norm(dim=-1)
        if z_gpu is not None:
            av = z_gpu > 0
            pv = av.index_select(0, lay["i"]) & av.index_select(0, lay["j"])
            obs_read = int((pv & (dist < self.head_infer.readout_cutoff)).sum().item())
            obs_msg = int((pv & (dist < self.head_infer.msg_cutoff)).sum().item())
            obs_bb = int((pv & (dist < 6.0)).sum().item())
        else:
            obs_read = int((dist < self.head_infer.readout_cutoff).sum().item())
            obs_msg = int((dist < self.head_infer.msg_cutoff).sum().item())
            obs_bb = int((dist < 6.0).sum().item())
        cap_read = self._round_cap(obs_read, p_all, margin=1.40, floor_val=512)
        cap_msg = min(cap_read, self._round_cap(obs_msg, p_all, margin=1.45, floor_val=512))
        cap_bb = min(cap_read, self._round_cap(obs_bb, p_all, margin=1.45, floor_val=512))
        return cap_read, cap_msg, cap_bb

    def _capture_graph(
        self,
        pos_gpu: torch.Tensor,
        z_gpu: torch.Tensor,
        q_gpu: torch.Tensor,
        s_gpu: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        caps: tuple[int, int, int],
    ) -> _CapturedGraphEntry:
        cap_read, cap_msg, cap_bb = caps
        p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
        can_overflow = (cap_read < p_all) or (cap_msg < p_all) or (cap_bb < p_all)

        static_pos = pos_gpu.clone()
        static_z = z_gpu.clone()
        static_q = q_gpu.clone()
        static_s = s_gpu.clone()
        static_overflow_gpu = torch.zeros(1, device=self.device, dtype=torch.int32)
        pinned_overflow_cpu = torch.zeros(1, dtype=torch.int32, pin_memory=True)

        static_fn = self._build_static_callable(b_mols, n_atoms, caps)

        def _step():
            out, ov_out = static_fn(static_pos, static_z, static_q, static_s)
            if can_overflow:
                static_overflow_gpu.copy_(ov_out)
                pinned_overflow_cpu.copy_(static_overflow_gpu, non_blocking=True)
            return out

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(2):
                _ = _step()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g, stream=s):
            static_out = _step()
        torch.cuda.synchronize(self.device)

        entry = _CapturedGraphEntry(
            b_mols=b_mols,
            n_atoms=n_atoms,
            cap_read_u=cap_read,
            cap_msg_u=cap_msg,
            cap_bb_u=cap_bb,
            can_overflow=can_overflow,
            graph=g,
            compiled_fn=static_fn,
            static_pos=static_pos,
            static_z=static_z,
            static_q=static_q,
            static_s=static_s,
            static_overflow_gpu=static_overflow_gpu,
            pinned_overflow_cpu=pinned_overflow_cpu,
            static_out=static_out,
        )
        self._graph_cache[(b_mols, n_atoms)] = entry
        return entry

    def _capture_ef_graph(
        self,
        pos_gpu: torch.Tensor,
        z_gpu: torch.Tensor,
        q_gpu: torch.Tensor,
        s_gpu: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        cap_bb: int,
    ) -> _CapturedEFGraphEntry:
        p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
        can_overflow = cap_bb < p_all

        static_pos = pos_gpu.detach().clone().requires_grad_(True)
        static_z = z_gpu.detach().clone()
        static_q = q_gpu.detach().clone()
        static_s = s_gpu.detach().clone()
        static_overflow_gpu = torch.zeros(1, device=self.device, dtype=torch.int32)
        pinned_overflow_cpu = torch.zeros(1, dtype=torch.int32, pin_memory=True)

        ef_fn = self._build_ef_static_callable(b_mols, n_atoms, cap_bb)

        def _step():
            with torch.enable_grad():
                e_inter, e_tot, f_zbl, ov_out = ef_fn(static_pos, static_z, static_q, static_s)
                if p_all > 0:
                    g_pos = torch.autograd.grad(e_inter.sum(), static_pos, create_graph=False)[0]
                    forces_b = (-g_pos.detach() + f_zbl).reshape(b_mols, n_atoms, 3)
                else:
                    forces_b = torch.zeros((b_mols, n_atoms, 3), device=self.device, dtype=torch.float32)
            if can_overflow:
                static_overflow_gpu.copy_(ov_out)
                pinned_overflow_cpu.copy_(static_overflow_gpu, non_blocking=True)
            return e_tot, forces_b

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                _ = _step()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            static_e, static_f = _step()
        torch.cuda.synchronize(self.device)

        entry = _CapturedEFGraphEntry(
            b_mols=b_mols,
            n_atoms=n_atoms,
            cap_bb_u=cap_bb,
            can_overflow=can_overflow,
            graph=g,
            compiled_fn=ef_fn,
            static_pos=static_pos,
            static_z=static_z,
            static_q=static_q,
            static_s=static_s,
            static_overflow_gpu=static_overflow_gpu,
            pinned_overflow_cpu=pinned_overflow_cpu,
            static_e=static_e,
            static_f=static_f,
        )
        self._ef_graph_cache[(b_mols, n_atoms)] = entry
        return entry

    def _capture_efh_graph(
        self,
        pos_gpu: torch.Tensor,
        z_gpu: torch.Tensor,
        q_gpu: torch.Tensor,
        s_gpu: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        caps: tuple[int, int, int],
        do_proj: bool,
    ) -> _CapturedEFHGraphEntry:
        cap_read, cap_msg, cap_bb = caps
        p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
        can_overflow = (cap_read < p_all) or (cap_msg < p_all) or (cap_bb < p_all)

        static_pos = pos_gpu.detach().clone().requires_grad_(True)
        static_pos_det = static_pos.detach()
        static_z = z_gpu.detach().clone()
        static_q = q_gpu.detach().clone()
        static_s = s_gpu.detach().clone()
        static_overflow_gpu = torch.zeros(1, device=self.device, dtype=torch.int32)
        pinned_overflow_cpu = torch.zeros(1, dtype=torch.int32, pin_memory=True)

        ef_stage, head_stage = self._build_efh_static_callables(b_mols, n_atoms, caps, do_proj)

        def _step():
            with torch.enable_grad():
                res = ef_stage(static_pos, static_z, static_q, static_s)
                e_inter, e_tot, f_zbl = res[0], res[1], res[2]
                if p_all > 0:
                    g_pos = torch.autograd.grad(e_inter.sum(), static_pos, create_graph=False)[0]
                    forces_b = (-g_pos.detach() + f_zbl).reshape(b_mols, n_atoms, 3)
                else:
                    forces_b = torch.zeros((b_mols, n_atoms, 3), device=self.device, dtype=torch.float32)
            with torch.no_grad():
                dense, ov_out = head_stage(
                    static_pos_det, static_z, static_q, static_s, forces_b, *res[3:]
                )
                if can_overflow:
                    static_overflow_gpu.copy_(ov_out)
                    pinned_overflow_cpu.copy_(static_overflow_gpu, non_blocking=True)
            return e_tot, forces_b, dense

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                _ = _step()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            static_e, static_f, static_h = _step()
        torch.cuda.synchronize(self.device)

        entry = _CapturedEFHGraphEntry(
            b_mols=b_mols,
            n_atoms=n_atoms,
            cap_read_u=cap_read,
            cap_msg_u=cap_msg,
            cap_bb_u=cap_bb,
            do_proj=do_proj,
            can_overflow=can_overflow,
            graph=g,
            static_pos=static_pos,
            static_z=static_z,
            static_q=static_q,
            static_s=static_s,
            static_overflow_gpu=static_overflow_gpu,
            pinned_overflow_cpu=pinned_overflow_cpu,
            static_e=static_e,
            static_f=static_f,
            static_h=static_h,
        )
        self._efh_graph_cache[(b_mols, n_atoms, do_proj)] = entry
        return entry

    def _transfer_equal_host_batch(
        self,
        pos_np: np.ndarray,
        z_np: np.ndarray,
        q_np: np.ndarray,
        s_np: np.ndarray,
        b_mols: int,
        n_atoms: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.device.type != "cuda":
            return (
                torch.from_numpy(pos_np).to(self.device),
                torch.from_numpy(z_np).to(self.device),
                torch.from_numpy(q_np).to(self.device),
                torch.from_numpy(s_np).to(self.device),
            )
        key = (b_mols, n_atoms)
        bufs = self._pinned_host_cache.get(key)
        if bufs is None:
            bufs = (
                torch.empty((b_mols * n_atoms, 3), dtype=torch.float32, pin_memory=True),
                torch.empty((b_mols * n_atoms,), dtype=torch.int64, pin_memory=True),
                torch.empty((b_mols,), dtype=torch.float32, pin_memory=True),
                torch.empty((b_mols,), dtype=torch.float32, pin_memory=True),
            )
            self._pinned_host_cache[key] = bufs
        p_pin, z_pin, q_pin, s_pin = bufs
        p_pin.numpy()[:] = pos_np
        z_pin.numpy()[:] = z_np
        q_pin.numpy()[:] = q_np
        s_pin.numpy()[:] = s_np
        return (
            p_pin.to(self.device, non_blocking=True),
            z_pin.to(self.device, non_blocking=True),
            q_pin.to(self.device, non_blocking=True),
            s_pin.to(self.device, non_blocking=True),
        )

    def _try_stage_equal_ase(
        self,
        atoms_list: list,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int] | None:
        b_mols = len(atoms_list)
        a0 = atoms_list[0]
        n0 = len(a0)
        all_same_obj = b_mols > 1 and all(a is a0 for a in atoms_list)
        if all_same_obj and not bool(np.any(a0.pbc)) and n0 <= 512:
            p0 = np.ascontiguousarray(a0.positions, dtype=np.float32)
            z0 = np.ascontiguousarray(a0.numbers, dtype=np.int64)
            pos_np = np.tile(p0, (b_mols, 1))
            z_np = np.tile(z0, b_mols)
            q_val = float(a0.info.get("charge", 0.0))
            s_val = float(a0.info.get("spin", 1.0))
            q_np = np.full(b_mols, q_val, dtype=np.float32)
            s_np = np.full(b_mols, s_val, dtype=np.float32)
            pos_g, z_g, q_g, s_g = self._transfer_equal_host_batch(pos_np, z_np, q_np, s_np, b_mols, n0)
            return pos_g, z_g, q_g, s_g, b_mols, n0

        for a in atoms_list:
            if len(a) != n0 or bool(np.any(a.pbc)):
                return None
        if n0 > 512:
            return None

        if b_mols == 1:
            pos_np = np.ascontiguousarray(a0.positions, dtype=np.float32)
            z_np = np.ascontiguousarray(a0.numbers, dtype=np.int64)
            q_np = np.array([float(a0.info.get("charge", 0.0))], dtype=np.float32)
            s_np = np.array([float(a0.info.get("spin", 1.0))], dtype=np.float32)
        else:
            pos_np = np.empty((b_mols * n0, 3), dtype=np.float32)
            z_np = np.empty((b_mols * n0,), dtype=np.int64)
            q_np = np.empty((b_mols,), dtype=np.float32)
            s_np = np.empty((b_mols,), dtype=np.float32)
            for idx, a in enumerate(atoms_list):
                st = idx * n0
                ed = st + n0
                pos_np[st:ed] = a.positions
                z_np[st:ed] = a.numbers
                q_np[idx] = float(a.info.get("charge", 0.0))
                s_np[idx] = float(a.info.get("spin", 1.0))
        pos_g, z_g, q_g, s_g = self._transfer_equal_host_batch(pos_np, z_np, q_np, s_np, b_mols, n0)
        return pos_g, z_g, q_g, s_g, b_mols, n0

    def _try_stage_ragged_bucketed_ase(
        self,
        atoms_list: list,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, list[int]] | None:
        """Stage a ragged non-PBC `list[ase.Atoms]` into a bucketed `(B, N_bucket)` static batch with `Z=0` padding.

        Eliminates per-step graph construction and Python/ASE overhead on ragged reaction-discovery trajectories
        (e.g. `20..75` atom TS/IRC batches) by replaying a pre-captured `(B, N_bucket)` CUDA Graph with 0-ULP dummy masking.
        """
        if not self.use_ragged_bucket_graphs:
            return None
        b_mols = len(atoms_list)
        if b_mols < 1:
            return None
        sizes: list[int] = []
        for a in atoms_list:
            if bool(np.any(a.pbc)):
                return None
            n_a = len(a)
            if n_a <= 0 or n_a > 512:
                return None
            sizes.append(n_a)

        max_n = max(sizes)
        min_n = min(sizes)
        n_pad = _pick_atom_bucket(max_n, self.ragged_atom_buckets)
        # Note: if batch is already equal-size, `_try_stage_equal_ase` handles it unless caller explicitly disabled equal fast-path
        if min_n == max_n and n_pad == max_n:
            return None

        fits_static_graph = (
            b_mols <= self.cuda_graph_max_batch
            and (b_mols * n_pad) <= self.cuda_graph_max_total_atoms
        )
        if not fits_static_graph:
            return None

        pos_np = np.zeros((b_mols * n_pad, 3), dtype=np.float32)
        z_np = np.zeros((b_mols * n_pad,), dtype=np.int64)
        q_np = np.empty((b_mols,), dtype=np.float32)
        s_np = np.empty((b_mols,), dtype=np.float32)
        dummy_x = 1000.0 + 20.0 * np.arange(n_pad, dtype=np.float32)
        for idx, (a, n_m) in enumerate(zip(atoms_list, sizes)):
            st = idx * n_pad
            ed = st + n_m
            pos_np[st:ed] = a.positions
            if n_m < n_pad:
                pos_np[ed : st + n_pad, 0] = dummy_x[n_m:]
            z_np[st:ed] = a.numbers
            q_np[idx] = float(a.info.get("charge", 0.0))
            s_np[idx] = float(a.info.get("spin", 1.0))

        pos_g, z_g, q_g, s_g = self._transfer_equal_host_batch(pos_np, z_np, q_np, s_np, b_mols, n_pad)
        return pos_g, z_g, q_g, s_g, b_mols, n_pad, sizes

    def predict_energy_forces_equal_tensors(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        as_tensor: bool = True,
        fp64_energy: bool = True,
        clone_output: bool = False,
    ):
        can_static_small = (
            positions.is_cuda
            and b_mols <= self.cuda_graph_max_batch
            and (b_mols * n_atoms) <= self.cuda_graph_max_total_atoms
        )
        if self.use_cuda_graphs and can_static_small:
            key = (b_mols, n_atoms)
            entry = self._ef_graph_cache.get(key)
            if entry is None:
                _, _, cap_bb = self._estimate_initial_caps(positions.detach(), b_mols, n_atoms, atomic_numbers)
                entry = self._capture_ef_graph(
                    positions, atomic_numbers, total_charge, spin_multiplicity, b_mols, n_atoms, cap_bb
                )
            else:
                with torch.no_grad():
                    entry.static_pos.copy_(positions.detach())
                    entry.static_z.copy_(atomic_numbers)
                    entry.static_q.copy_(total_charge)
                    entry.static_s.copy_(spin_multiplicity)

            entry.graph.replay()
            if entry.can_overflow:
                torch.cuda.current_stream(self.device).synchronize()
                if int(entry.pinned_overflow_cpu[0].item()) != 0:
                    p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
                    _, _, est_bb = self._estimate_initial_caps(positions.detach(), b_mols, n_atoms, atomic_numbers)
                    new_bb = min(p_all, max(est_bb, entry.cap_bb_u + 512, int(entry.cap_bb_u * 1.6)))
                    entry = self._capture_ef_graph(
                        positions, atomic_numbers, total_charge, spin_multiplicity, b_mols, n_atoms, new_bb
                    )
                    entry.graph.replay()

            e_out = entry.static_e.clone() if clone_output else entry.static_e
            f_out = entry.static_f.clone() if clone_output else entry.static_f
        else:
            e_out, f_out = self.head_infer.forward_ef_dynamic_equal(
                self.backbone,
                positions,
                atomic_numbers,
                total_charge,
                spin_multiplicity,
                b_mols,
                n_atoms,
            )

        if not fp64_energy:
            e_out = e_out.float()
        if as_tensor:
            return e_out, f_out
        return e_out, list(f_out.unbind(0))

    def predict_energy_forces_hessian_equal_tensors(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        as_tensor: bool | str = True,
        project_rigid: bool | None = None,
        fp64_energy: bool = True,
        clone_output: bool = False,
    ):
        do_proj = self.project_rigid if project_rigid is None else bool(project_rigid)
        if do_proj and self.rigid_table is None:
            raise ValueError("project_rigid=True requires rigid_table (96 positive variances, e.g. ckpt['table'])")

        can_static_small = (
            positions.is_cuda
            and b_mols <= self.cuda_graph_max_batch
            and (b_mols * n_atoms) <= self.cuda_graph_max_total_atoms
            and as_tensor != "pair-blocks"
        )
        if self.use_cuda_graphs and can_static_small:
            key = (b_mols, n_atoms, do_proj)
            entry = self._efh_graph_cache.get(key)
            if entry is None:
                caps = self._estimate_initial_caps(positions.detach(), b_mols, n_atoms, atomic_numbers)
                entry = self._capture_efh_graph(
                    positions, atomic_numbers, total_charge, spin_multiplicity, b_mols, n_atoms, caps, do_proj
                )
            else:
                with torch.no_grad():
                    entry.static_pos.copy_(positions.detach())
                    entry.static_z.copy_(atomic_numbers)
                    entry.static_q.copy_(total_charge)
                    entry.static_s.copy_(spin_multiplicity)

            entry.graph.replay()
            if entry.can_overflow:
                torch.cuda.current_stream(self.device).synchronize()
                if int(entry.pinned_overflow_cpu[0].item()) != 0:
                    p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
                    est_caps = self._estimate_initial_caps(positions.detach(), b_mols, n_atoms, atomic_numbers)
                    new_caps = (
                        min(p_all, max(est_caps[0], entry.cap_read_u + 512, int(entry.cap_read_u * 1.6))),
                        min(p_all, max(est_caps[1], entry.cap_msg_u + 512, int(entry.cap_msg_u * 1.6))),
                        min(p_all, max(est_caps[2], entry.cap_bb_u + 512, int(entry.cap_bb_u * 1.6))),
                    )
                    entry = self._capture_efh_graph(
                        positions, atomic_numbers, total_charge, spin_multiplicity, b_mols, n_atoms, new_caps, do_proj
                    )
                    entry.graph.replay()

            e_out = entry.static_e.clone() if clone_output else entry.static_e
            f_out = entry.static_f.clone() if clone_output else entry.static_f
            dense = entry.static_h.clone() if clone_output else entry.static_h
            if not fp64_energy:
                e_out = e_out.float()
            if as_tensor == "packed":
                return e_out, f_out, dense.reshape(-1)
            if as_tensor:
                return e_out, f_out, dense
            return e_out, list(f_out.unbind(0)), list(dense.unbind(0))

        e_out, f_out, h_out = self.head_infer.forward_efh_dynamic_equal(
            self.backbone,
            positions,
            atomic_numbers,
            total_charge,
            spin_multiplicity,
            b_mols,
            n_atoms,
            as_tensor=as_tensor,
            rigid_table=self.rigid_table if do_proj else None,
            rigid_gate=self.rigid_gate if do_proj else None,
            rigid_steps=self.rigid_steps,
        )
        if not fp64_energy:
            e_out = e_out.float()
        return e_out, f_out, h_out

    @torch.no_grad()
    def predict_equal_tensors(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        total_charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        b_mols: int,
        n_atoms: int,
        *,
        as_tensor: bool | str = True,
        clone_output: bool = False,
        project_rigid: bool | None = None,
    ):
        do_proj = self.project_rigid if project_rigid is None else bool(project_rigid)
        if do_proj:
            _, _, h_proj = self.predict_energy_forces_hessian_equal_tensors(
                positions,
                atomic_numbers,
                total_charge,
                spin_multiplicity,
                b_mols,
                n_atoms,
                as_tensor=as_tensor,
                project_rigid=True,
                clone_output=clone_output,
            )
            return h_proj

        can_static_small = (
            positions.is_cuda
            and b_mols <= self.cuda_graph_max_batch
            and (b_mols * n_atoms) <= self.cuda_graph_max_total_atoms
            and as_tensor != "pair-blocks"
        )
        if self.use_cuda_graphs and can_static_small:
            key = (b_mols, n_atoms)
            entry = self._graph_cache.get(key)
            if entry is None:
                caps = self._estimate_initial_caps(positions, b_mols, n_atoms, atomic_numbers)
                entry = self._capture_graph(
                    positions, atomic_numbers, total_charge, spin_multiplicity, b_mols, n_atoms, caps
                )
            else:
                entry.static_pos.copy_(positions)
                entry.static_z.copy_(atomic_numbers)
                entry.static_q.copy_(total_charge)
                entry.static_s.copy_(spin_multiplicity)

            entry.graph.replay()
            if entry.can_overflow:
                torch.cuda.current_stream(self.device).synchronize()
                if int(entry.pinned_overflow_cpu[0].item()) != 0:
                    p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
                    est_caps = self._estimate_initial_caps(positions, b_mols, n_atoms, atomic_numbers)
                    new_caps = (
                        min(p_all, max(est_caps[0], entry.cap_read_u + 512, int(entry.cap_read_u * 1.6))),
                        min(p_all, max(est_caps[1], entry.cap_msg_u + 512, int(entry.cap_msg_u * 1.6))),
                        min(p_all, max(est_caps[2], entry.cap_bb_u + 512, int(entry.cap_bb_u * 1.6))),
                    )
                    entry = self._capture_graph(
                        positions, atomic_numbers, total_charge, spin_multiplicity, b_mols, n_atoms, new_caps
                    )
                    entry.graph.replay()

            dense = entry.static_out.clone() if clone_output else entry.static_out
            if as_tensor == "packed":
                return dense.reshape(-1)
            if as_tensor:
                return dense
            return list(dense.unbind(0))

        if (not self.use_cuda_graphs) and can_static_small and bool((atomic_numbers == 0).any()):
            caps = self._estimate_initial_caps(positions, b_mols, n_atoms, atomic_numbers)
            c_fn = self._build_static_callable(b_mols, n_atoms, caps)
            dense, _ = c_fn(positions, atomic_numbers, total_charge, spin_multiplicity)
            if as_tensor == "packed":
                return dense.reshape(-1)
            if as_tensor:
                return dense
            return list(dense.unbind(0))

        if self.use_compile and (not self.use_cuda_graphs) and can_static_small:
            key = (b_mols, n_atoms)
            cached = self._compiled_static_cache.get(key)
            if cached is None:
                caps = self._estimate_initial_caps(positions, b_mols, n_atoms, atomic_numbers)
                p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
                can_ov = (caps[0] < p_all) or (caps[1] < p_all) or (caps[2] < p_all)
                ov_gpu = torch.zeros(1, device=self.device, dtype=torch.int32)
                c_fn = self._build_static_callable(b_mols, n_atoms, caps)
                cached = (caps, can_ov, c_fn, ov_gpu)
                self._compiled_static_cache[key] = cached
            caps, can_ov, c_fn, ov_gpu = cached
            dense, ov_out = c_fn(positions, atomic_numbers, total_charge, spin_multiplicity)
            if can_ov and int(ov_out[0].item()) != 0:
                p_all = b_mols * (n_atoms * (n_atoms - 1) // 2)
                est_caps = self._estimate_initial_caps(positions, b_mols, n_atoms, atomic_numbers)
                new_caps = (
                    min(p_all, max(est_caps[0], caps[0] + 512, int(caps[0] * 1.6))),
                    min(p_all, max(est_caps[1], caps[1] + 512, int(caps[1] * 1.6))),
                    min(p_all, max(est_caps[2], caps[2] + 512, int(caps[2] * 1.6))),
                )
                can_ov2 = (new_caps[0] < p_all) or (new_caps[1] < p_all) or (new_caps[2] < p_all)
                c_fn = self._build_static_callable(b_mols, n_atoms, new_caps)
                self._compiled_static_cache[key] = (new_caps, can_ov2, c_fn, ov_gpu)
                dense, _ = c_fn(positions, atomic_numbers, total_charge, spin_multiplicity)
            if as_tensor == "packed":
                return dense.reshape(-1)
            if as_tensor:
                return dense
            return list(dense.unbind(0))

        return self.head_infer.forward_dynamic_equal(
            self.backbone,
            positions,
            atomic_numbers,
            total_charge,
            spin_multiplicity,
            b_mols,
            n_atoms,
            as_tensor=as_tensor,
        )

    def _prepare_padded_gpu_inputs(
        self,
        positions_b: torch.Tensor,
        numbers_b: torch.Tensor,
        total_charge: torch.Tensor | float | int | None = None,
        spin_multiplicity: torch.Tensor | float | int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, bool]:
        """Stage GPU-resident `(B, W, 3)` positions + `(B, W)` atomic numbers (`Z = 0` dummy padding) with zero ASE/NumPy."""
        pos_in = torch.as_tensor(positions_b, device=self.device, dtype=torch.float32)
        z_in = torch.as_tensor(numbers_b, device=self.device, dtype=torch.long)
        if pos_in.ndim != 3 or pos_in.shape[2] != 3:
            raise ValueError(f"Expected positions_b of shape (B, W, 3), got {tuple(pos_in.shape)}")
        if z_in.ndim != 2 or z_in.shape != pos_in.shape[:2]:
            raise ValueError(f"Expected numbers_b of shape {tuple(pos_in.shape[:2])}, got {tuple(z_in.shape)}")
        b_mols, w_in = int(z_in.shape[0]), int(z_in.shape[1])
        if b_mols == 0 or w_in == 0:
            raise ValueError("Padded batch must have B >= 1 and W >= 1")

        if total_charge is None:
            q_g = torch.zeros(b_mols, device=self.device, dtype=torch.float32)
        else:
            q_t = torch.as_tensor(total_charge, device=self.device, dtype=torch.float32)
            q_g = q_t.expand(b_mols).contiguous() if q_t.numel() == 1 else q_t.reshape(b_mols).contiguous()

        if spin_multiplicity is None:
            s_g = torch.ones(b_mols, device=self.device, dtype=torch.float32)
        else:
            s_t = torch.as_tensor(spin_multiplicity, device=self.device, dtype=torch.float32)
            s_g = s_t.expand(b_mols).contiguous() if s_t.numel() == 1 else s_t.reshape(b_mols).contiguous()

        has_padding = bool((z_in <= 0).any())
        if not has_padding:
            return (
                pos_in.reshape(b_mols * w_in, 3).contiguous(),
                z_in.reshape(b_mols * w_in).contiguous(),
                q_g,
                s_g,
                b_mols,
                w_in,
                w_in,
                False,
            )

        real_counts = (z_in > 0).sum(dim=1)
        if bool((real_counts <= 0).any()):
            raise ValueError("Every molecule in a padded batch must contain at least one real atom (Z > 0)")

        if self.use_ragged_bucket_graphs and self.ragged_atom_buckets and w_in <= max(self.ragged_atom_buckets):
            n_pad = _pick_atom_bucket(w_in, self.ragged_atom_buckets)
        else:
            n_pad = w_in

        z_pad = z_in.clamp_min(0)
        pos_pad = pos_in
        if n_pad > w_in:
            pad_cols = n_pad - w_in
            z_pad = F.pad(z_pad, (0, pad_cols), value=0)
            pos_pad = F.pad(pos_pad, (0, 0, 0, pad_cols), value=0.0)

        # Place Z=0 dummy slots at isolated coordinates (>= 20 A apart and >= 1000 A from real atoms)
        # so zero-padded HIPO coordinates (0, 0, 0) never collide with real atoms near the origin.
        dummy_coords = torch.zeros((1, n_pad, 3), device=self.device, dtype=torch.float32)
        dummy_coords[0, :, 0] = 1000.0 + 20.0 * torch.arange(n_pad, device=self.device, dtype=torch.float32)
        pos_pad = torch.where((z_pad > 0).unsqueeze(-1), pos_pad, dummy_coords.expand(b_mols, n_pad, 3))
        return (
            pos_pad.reshape(b_mols * n_pad, 3).contiguous(),
            z_pad.reshape(b_mols * n_pad).contiguous(),
            q_g,
            s_g,
            b_mols,
            w_in,
            n_pad,
            True,
        )

    def _padded_subbatch_size(self, b_mols: int, n_pad: int) -> int:
        max_b_atoms = max(1, int(self.cuda_graph_max_total_atoms) // max(int(n_pad), 1))
        return max(1, min(int(b_mols), int(self.cuda_graph_max_batch), max_b_atoms))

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
        """Zero-copy GPU padded `(B, W, 3)` + `(B, W)` (`Z = 0` dummy padding) energy `[B]` & forces `[B, W, 3]`."""
        pos_g, z_g, q_g, s_g, b_mols, w_in, n_pad, has_pad = self._prepare_padded_gpu_inputs(
            positions_b, numbers_b, total_charge, spin_multiplicity
        )
        if not has_pad:
            return self.predict_energy_forces_equal_tensors(
                pos_g,
                z_g,
                q_g,
                s_g,
                b_mols,
                w_in,
                as_tensor=True,
                fp64_energy=fp64_energy,
                clone_output=clone_output,
            )

        sub_b = self._padded_subbatch_size(b_mols, n_pad)
        e_dtype = torch.float64 if fp64_energy else torch.float32
        e_out = torch.empty((b_mols,), device=self.device, dtype=e_dtype)
        f_out = torch.zeros((b_mols, w_in, 3), device=self.device, dtype=torch.float32)

        for m0 in range(0, b_mols, sub_b):
            m1 = min(m0 + sub_b, b_mols)
            cur_b = m1 - m0
            a0, a1 = m0 * n_pad, m1 * n_pad
            pos_t = pos_g[a0:a1]
            z_t = z_g[a0:a1]
            q_t = q_g[m0:m1]
            s_t = s_g[m0:m1]

            can_graph = (
                self.use_cuda_graphs
                and pos_t.is_cuda
                and cur_b <= self.cuda_graph_max_batch
                and (cur_b * n_pad) <= self.cuda_graph_max_total_atoms
            )
            if can_graph:
                e_t, f_t = self.predict_energy_forces_equal_tensors(
                    pos_t,
                    z_t,
                    q_t,
                    s_t,
                    cur_b,
                    n_pad,
                    as_tensor=True,
                    fp64_energy=fp64_energy,
                    clone_output=False,
                )
            else:
                _, _, cap_bb = self._estimate_initial_caps(pos_t, cur_b, n_pad, z_t)
                ef_fn = self._build_ef_static_callable(cur_b, n_pad, cap_bb)
                pos_req = pos_t.detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    e_int, e_tot, f_zbl, ov_out = ef_fn(pos_req, z_t, q_t, s_t)
                    if int(ov_out[0].item()) != 0:
                        cap_bb = cur_b * (n_pad * (n_pad - 1) // 2)
                        ef_fn = self._build_ef_static_callable(cur_b, n_pad, cap_bb)
                        e_int, e_tot, f_zbl, _ = ef_fn(pos_req, z_t, q_t, s_t)
                    if (n_pad > 1) and e_int.requires_grad:
                        g_pos = torch.autograd.grad(e_int.sum(), pos_req, create_graph=False)[0]
                        f_t = (-g_pos.detach() + f_zbl).reshape(cur_b, n_pad, 3)
                    else:
                        f_t = torch.zeros((cur_b, n_pad, 3), device=self.device, dtype=torch.float32)
                e_t = e_tot if fp64_energy else e_tot.float()

            e_out[m0:m1] = e_t
            valid_w = (z_t.reshape(cur_b, n_pad)[:, :w_in] > 0).unsqueeze(-1)
            f_out[m0:m1] = torch.where(valid_w, f_t[:, :w_in], f_out[m0:m1])

        return e_out, f_out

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
        """Zero-copy single-backbone-pass padded `(E [B], F [B, W, 3], H [B, 3W, 3W])` (`Z = 0` dummy padding)."""
        do_proj = self.project_rigid if project_rigid is None else bool(project_rigid)
        if do_proj and self.rigid_table is None:
            raise ValueError("project_rigid=True requires rigid_table (96 positive variances, e.g. ckpt['table'])")

        pos_g, z_g, q_g, s_g, b_mols, w_in, n_pad, has_pad = self._prepare_padded_gpu_inputs(
            positions_b, numbers_b, total_charge, spin_multiplicity
        )
        if not has_pad:
            return self.predict_energy_forces_hessian_equal_tensors(
                pos_g,
                z_g,
                q_g,
                s_g,
                b_mols,
                w_in,
                as_tensor=True,
                project_rigid=do_proj,
                fp64_energy=fp64_energy,
                clone_output=clone_output,
            )

        sub_b = self._padded_subbatch_size(b_mols, n_pad)
        d_w = 3 * w_in
        e_dtype = torch.float64 if fp64_energy else torch.float32
        e_out = torch.empty((b_mols,), device=self.device, dtype=e_dtype)
        f_out = torch.zeros((b_mols, w_in, 3), device=self.device, dtype=torch.float32)
        h_out: torch.Tensor | None = None

        for m0 in range(0, b_mols, sub_b):
            m1 = min(m0 + sub_b, b_mols)
            cur_b = m1 - m0
            a0, a1 = m0 * n_pad, m1 * n_pad
            pos_t = pos_g[a0:a1]
            z_t = z_g[a0:a1]
            q_t = q_g[m0:m1]
            s_t = s_g[m0:m1]

            can_graph = (
                self.use_cuda_graphs
                and pos_t.is_cuda
                and cur_b <= self.cuda_graph_max_batch
                and (cur_b * n_pad) <= self.cuda_graph_max_total_atoms
            )
            if can_graph:
                e_t, f_t, h_t = self.predict_energy_forces_hessian_equal_tensors(
                    pos_t,
                    z_t,
                    q_t,
                    s_t,
                    cur_b,
                    n_pad,
                    as_tensor=True,
                    project_rigid=do_proj,
                    fp64_energy=fp64_energy,
                    clone_output=False,
                )
            else:
                caps = self._estimate_initial_caps(pos_t, cur_b, n_pad, z_t)
                ef_stage, head_stage = self._build_efh_static_callables(cur_b, n_pad, caps, do_proj)
                pos_req = pos_t.detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    res = ef_stage(pos_req, z_t, q_t, s_t)
                    e_int, e_tot, f_zbl, ov_ef = res[0], res[1], res[2], res[-1]
                    if int(ov_ef[0].item()) != 0:
                        p_full = cur_b * (n_pad * (n_pad - 1) // 2)
                        caps = (p_full, p_full, p_full)
                        ef_stage, head_stage = self._build_efh_static_callables(cur_b, n_pad, caps, do_proj)
                        res = ef_stage(pos_req, z_t, q_t, s_t)
                        e_int, e_tot, f_zbl = res[0], res[1], res[2]
                    if (n_pad > 1) and e_int.requires_grad:
                        g_pos = torch.autograd.grad(e_int.sum(), pos_req, create_graph=False)[0]
                        f_t = (-g_pos.detach() + f_zbl).reshape(cur_b, n_pad, 3)
                    else:
                        f_t = torch.zeros((cur_b, n_pad, 3), device=self.device, dtype=torch.float32)
                with torch.no_grad():
                    h_t, ov_h = head_stage(pos_req.detach(), z_t, q_t, s_t, f_t, *res[3:])
                    if int(ov_h[0].item()) != 0:
                        p_full = cur_b * (n_pad * (n_pad - 1) // 2)
                        _, head_stage = self._build_efh_static_callables(
                            cur_b, n_pad, (p_full, p_full, p_full), do_proj
                        )
                        h_t, _ = head_stage(pos_req.detach(), z_t, q_t, s_t, f_t, *res[3:])
                e_t = e_tot if fp64_energy else e_tot.float()

            if h_out is None:
                h_out = torch.zeros((b_mols, d_w, d_w), device=self.device, dtype=h_t.dtype)
            e_out[m0:m1] = e_t
            atom_m = z_t.reshape(cur_b, n_pad)[:, :w_in] > 0
            f_out[m0:m1] = torch.where(atom_m.unsqueeze(-1), f_t[:, :w_in], f_out[m0:m1])
            dof_m = atom_m.repeat_interleave(3, dim=1)
            dof_2d = dof_m[:, :, None] & dof_m[:, None, :]
            h_out[m0:m1] = torch.where(dof_2d, h_t[:, :d_w, :d_w], h_out[m0:m1])

        assert h_out is not None
        return e_out, f_out, h_out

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
        """Zero-copy GPU padded `(B, W, 3)` + `(B, W)` (`Z = 0` dummy padding) dense Hessians `[B, 3W, 3W]`."""
        do_proj = self.project_rigid if project_rigid is None else bool(project_rigid)
        if do_proj:
            with torch.enable_grad():
                _, _, h_proj = self.predict_energy_forces_hessian_padded_tensors(
                    positions_b,
                    numbers_b,
                    total_charge,
                    spin_multiplicity,
                    project_rigid=True,
                    clone_output=clone_output,
                )
            return h_proj

        pos_g, z_g, q_g, s_g, b_mols, w_in, n_pad, has_pad = self._prepare_padded_gpu_inputs(
            positions_b, numbers_b, total_charge, spin_multiplicity
        )
        if not has_pad:
            return self.predict_equal_tensors(
                pos_g,
                z_g,
                q_g,
                s_g,
                b_mols,
                w_in,
                as_tensor=True,
                clone_output=clone_output,
                project_rigid=False,
            )

        sub_b = self._padded_subbatch_size(b_mols, n_pad)
        d_w = 3 * w_in
        h_out: torch.Tensor | None = None

        for m0 in range(0, b_mols, sub_b):
            m1 = min(m0 + sub_b, b_mols)
            cur_b = m1 - m0
            a0, a1 = m0 * n_pad, m1 * n_pad
            pos_t = pos_g[a0:a1]
            z_t = z_g[a0:a1]
            q_t = q_g[m0:m1]
            s_t = s_g[m0:m1]

            can_graph = (
                self.use_cuda_graphs
                and pos_t.is_cuda
                and cur_b <= self.cuda_graph_max_batch
                and (cur_b * n_pad) <= self.cuda_graph_max_total_atoms
            )
            if can_graph:
                h_t = self.predict_equal_tensors(
                    pos_t, z_t, q_t, s_t, cur_b, n_pad, as_tensor=True, clone_output=False
                )
            else:
                caps = self._estimate_initial_caps(pos_t, cur_b, n_pad, z_t)
                c_fn = self._build_static_callable(cur_b, n_pad, caps)
                h_t, ov_h = c_fn(pos_t, z_t, q_t, s_t)
                if int(ov_h[0].item()) != 0:
                    p_full = cur_b * (n_pad * (n_pad - 1) // 2)
                    c_fn = self._build_static_callable(cur_b, n_pad, (p_full, p_full, p_full))
                    h_t, _ = c_fn(pos_t, z_t, q_t, s_t)

            if h_out is None:
                h_out = torch.zeros((b_mols, d_w, d_w), device=self.device, dtype=h_t.dtype)
            atom_m = z_t.reshape(cur_b, n_pad)[:, :w_in] > 0
            dof_m = atom_m.repeat_interleave(3, dim=1)
            dof_2d = dof_m[:, :, None] & dof_m[:, None, :]
            h_out[m0:m1] = torch.where(dof_2d, h_t[:, :d_w, :d_w], h_out[m0:m1])

        assert h_out is not None
        return h_out

    def predict_energy_forces(
        self,
        atoms_list: list,
        *,
        as_tensor: bool = True,
        fp64_energy: bool = True,
        clone_output: bool = False,
    ):
        """Fast end-to-end absolute energy `[B]` (eV) and conservative forces `F = -dE/dR` (eV/A)."""
        if len(atoms_list) == 0:
            raise ValueError("atoms_list must not be empty")
        staged = self._try_stage_equal_ase(atoms_list)
        if staged is not None:
            pos_g, z_g, q_g, s_g, b_mols, n0 = staged
            return self.predict_energy_forces_equal_tensors(
                pos_g,
                z_g,
                q_g,
                s_g,
                b_mols,
                n0,
                as_tensor=as_tensor,
                fp64_energy=fp64_energy,
                clone_output=clone_output,
            )

        staged_rag = self._try_stage_ragged_bucketed_ase(atoms_list)
        if staged_rag is not None:
            pos_g, z_g, q_g, s_g, b_mols, n_pad, sizes = staged_rag
            if self.use_cuda_graphs and pos_g.is_cuda:
                e_pad, f_pad = self.predict_energy_forces_equal_tensors(
                    pos_g,
                    z_g,
                    q_g,
                    s_g,
                    b_mols,
                    n_pad,
                    as_tensor=True,
                    fp64_energy=fp64_energy,
                    clone_output=clone_output,
                )
            else:
                cap_bb = b_mols * (n_pad * (n_pad - 1) // 2)
                pos_req = pos_g.detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    e_int, e_tot, f_zbl, _ = self.head_infer.forward_ef_only_static_functional(
                        self.backbone, pos_req, z_g, q_g, s_g, b_mols, n_pad, cap_bb
                    )
                    if cap_bb > 0 and e_int.requires_grad:
                        g_pos = torch.autograd.grad(e_int.sum(), pos_req, create_graph=False)[0]
                        f_pad = (-g_pos.detach() + f_zbl).reshape(b_mols, n_pad, 3)
                    else:
                        f_pad = torch.zeros((b_mols, n_pad, 3), device=self.device, dtype=torch.float32)
                e_pad = e_tot if fp64_energy else e_tot.float()
            f_list = [
                f_pad[m, :n_m].clone() if clone_output else f_pad[m, :n_m]
                for m, n_m in enumerate(sizes)
            ]
            return e_pad, f_list

        # Ragged fallback through differentiable FusedOrbBackbone
        e_out, f_list, _ = self._ragged_efh_from_ase(
            atoms_list, compute_hessian=False, project_rigid=False, fp64_energy=fp64_energy
        )
        return e_out, f_list

    def predict_energy_forces_hessian(
        self,
        atoms_list: list,
        *,
        as_tensor: bool | str = False,
        project_rigid: bool | None = None,
        fp64_energy: bool = True,
        clone_output: bool = False,
    ):
        """Single-backbone-pass `(energies, forces, hessians)` from `list[ase.Atoms]` with optional `RigidProjection`."""
        if len(atoms_list) == 0:
            raise ValueError("atoms_list must not be empty")
        do_proj = self.project_rigid if project_rigid is None else bool(project_rigid)
        if do_proj and self.rigid_table is None:
            raise ValueError("project_rigid=True requires rigid_table (96 positive variances, e.g. ckpt['table'])")

        staged = self._try_stage_equal_ase(atoms_list)
        if staged is not None:
            pos_g, z_g, q_g, s_g, b_mols, n0 = staged
            return self.predict_energy_forces_hessian_equal_tensors(
                pos_g,
                z_g,
                q_g,
                s_g,
                b_mols,
                n0,
                as_tensor=as_tensor,
                project_rigid=do_proj,
                fp64_energy=fp64_energy,
                clone_output=clone_output,
            )

        staged_rag = self._try_stage_ragged_bucketed_ase(atoms_list)
        if staged_rag is not None and as_tensor != "pair-blocks":
            pos_g, z_g, q_g, s_g, b_mols, n_pad, sizes = staged_rag
            if self.use_cuda_graphs and pos_g.is_cuda:
                e_pad, f_pad, h_pad = self.predict_energy_forces_hessian_equal_tensors(
                    pos_g,
                    z_g,
                    q_g,
                    s_g,
                    b_mols,
                    n_pad,
                    as_tensor=True,
                    project_rigid=do_proj,
                    fp64_energy=fp64_energy,
                    clone_output=clone_output,
                )
            else:
                cap_p = b_mols * (n_pad * (n_pad - 1) // 2)
                ef_stage, head_stage = self._build_efh_static_callables(
                    b_mols, n_pad, (cap_p, cap_p, cap_p), do_proj
                )
                pos_req = pos_g.detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    res = ef_stage(pos_req, z_g, q_g, s_g)
                    e_int, e_tot, f_zbl = res[0], res[1], res[2]
                    if cap_p > 0 and e_int.requires_grad:
                        g_pos = torch.autograd.grad(e_int.sum(), pos_req, create_graph=False)[0]
                        f_pad = (-g_pos.detach() + f_zbl).reshape(b_mols, n_pad, 3)
                    else:
                        f_pad = torch.zeros((b_mols, n_pad, 3), device=self.device, dtype=torch.float32)
                with torch.no_grad():
                    h_pad, _ = head_stage(
                        pos_req.detach(), z_g, q_g, s_g, f_pad, *res[3:]
                    )
                e_pad = e_tot if fp64_energy else e_tot.float()

            f_list = [
                f_pad[m, :n_m].clone() if clone_output else f_pad[m, :n_m]
                for m, n_m in enumerate(sizes)
            ]
            h_list = [
                h_pad[m, : 3 * n_m, : 3 * n_m].clone()
                if clone_output
                else h_pad[m, : 3 * n_m, : 3 * n_m]
                for m, n_m in enumerate(sizes)
            ]
            if as_tensor == "packed":
                return e_pad, f_list, torch.cat([hm.reshape(-1) for hm in h_list], dim=0)
            return e_pad, f_list, h_list

        e_out, f_list, h_list = self._ragged_efh_from_ase(
            atoms_list, compute_hessian=True, project_rigid=do_proj, fp64_energy=fp64_energy
        )
        return e_out, f_list, h_list

    def _ragged_efh_from_ase(
        self,
        atoms_list: list,
        *,
        compute_hessian: bool,
        project_rigid: bool,
        fp64_energy: bool,
    ):
        from dataclasses import dataclass as _dc
        from hip_orb.graphs import canonical_message_graph, refresh_message_vectors

        graph = refresh_message_vectors(
            canonical_message_graph(self.model.adapter.from_ase_atoms_list(atoms_list, device=self.device))
        )
        n_node = graph.n_node
        b_mols = int(n_node.numel())
        sizes = [int(v) for v in n_node.tolist()]
        sizes_gpu = n_node.to(device=self.device, dtype=torch.long)
        ind = layout(tuple(sizes), str(self.device))
        ind["sizes_gpu"] = sizes_gpu
        node_owner = ind["node_owner"]
        i_all, j_all = ind["i"], ind["j"]
        pair_mol = node_owner.index_select(0, i_all) if i_all.numel() > 0 else i_all

        pos_req = graph.node_features["positions"].detach().clone().requires_grad_(True)
        z = graph.node_features["atomic_numbers"].detach().long()
        q_tot = graph.system_features.get("total_charge")
        if q_tot is None:
            q_tot = torch.zeros(b_mols, device=self.device, dtype=torch.float32)
        s_mult = graph.system_features.get("spin_multiplicity")
        if s_mult is None:
            s_mult = torch.ones(b_mols, device=self.device, dtype=torch.float32)

        with torch.enable_grad():
            vecs = (
                pos_req.index_select(0, graph.receivers) - pos_req.index_select(0, graph.senders)
                if graph.senders.numel() > 0
                else pos_req.new_empty((0, 3))
            )
            orb_layers, edges_final, charges, per_atom_e = self.backbone.forward_core(
                z,
                graph.senders,
                graph.receivers,
                vecs,
                node_owner,
                sizes_gpu,
                q_tot,
                s_mult,
                allow_chunk=False,
            )
            e_sr = (
                per_atom_e.sum().unsqueeze(0)
                if b_mols == 1
                else torch.zeros(b_mols, device=self.device, dtype=torch.float32).index_add(0, node_owner, per_atom_e)
            )
            if self.backbone.has_charges and i_all.numel() > 0:
                delta_ij = pos_req.index_select(0, j_all) - pos_req.index_select(0, i_all)
                dist_ij = torch.sqrt((delta_ij * delta_ij).sum(dim=-1).clamp_min(1e-24))
                q_pair = charges.index_select(0, i_all) * charges.index_select(0, j_all)
                if self.backbone.coulomb_sigma is None:
                    c_pair = q_pair / dist_ij
                else:
                    inv_s = 1.0 / (float(self.backbone.coulomb_sigma) * math.sqrt(2.0))
                    c_pair = q_pair * torch.erf(dist_ij * inv_s) / dist_ij
                e_coul = (
                    (float(self.backbone.coulomb_constant) * c_pair.sum()).unsqueeze(0)
                    if b_mols == 1
                    else float(self.backbone.coulomb_constant)
                    * torch.zeros(b_mols, device=self.device, dtype=torch.float32).index_add(0, pair_mol, c_pair)
                )
                e_inter = e_sr + e_coul
            else:
                e_inter = e_sr

            if e_inter.requires_grad:
                g_pos = torch.autograd.grad(e_inter.sum(), pos_req, create_graph=False)[0]
                f_inter = -g_pos.detach()
            else:
                f_inter = torch.zeros_like(pos_req)

        with torch.no_grad():
            pos_det = pos_req.detach()
            if self.backbone.zbl_module is not None and graph.senders.numel() > 0:
                w_dir = torch.full((int(graph.senders.numel()),), 0.5, device=self.device, dtype=torch.float64)
                val_dir = torch.ones((int(graph.senders.numel()),), device=self.device, dtype=torch.bool)
                e_zbl_f64, f_zbl = self.head_infer._zbl_static_energy_forces(
                    pos_det,
                    z,
                    graph.senders,
                    graph.receivers,
                    w_dir,
                    val_dir,
                    self.backbone,
                    b_mols,
                    sizes_gpu,
                    node_owner,
                )
            else:
                e_zbl_f64 = torch.zeros(b_mols, device=self.device, dtype=torch.float64)
                f_zbl = torch.zeros_like(pos_det)

            e_ref_atom = self.backbone.e_ref_table.index_select(0, z)
            e_ref_sys = (
                e_ref_atom.sum().unsqueeze(0)
                if b_mols == 1
                else torch.zeros(b_mols, device=self.device, dtype=torch.float64).index_add(0, node_owner, e_ref_atom)
            )
            e_out = e_inter.detach().double() + e_zbl_f64 + e_ref_sys
            if not fp64_energy:
                e_out = e_out.float()
            f_flat = f_inter + f_zbl
            f_list = list(f_flat.split(sizes, dim=0))

            if not compute_hessian:
                return e_out, f_list, None

            @_dc
            class _FastEqFeatures:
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

            feats = _FastEqFeatures(
                orb_node_layers=[t.detach() for t in orb_layers],
                edges=edges_final.detach(),
                senders=graph.senders,
                receivers=graph.receivers,
                positions=pos_det,
                atomic_numbers=z,
                charges=charges.detach(),
                per_atom_energy=per_atom_e.detach(),
                sizes=sizes_gpu,
                constant=self.backbone.coulomb_constant,
                sigma=self.backbone.coulomb_sigma,
                total_charge=q_tot,
                spin_multiplicity=s_mult,
                zbl_module=self.backbone.zbl_module,
                packed_layout=ind,
            )
            h_list = self.model.head(feats, as_tensor=False)
            if project_rigid and self.rigid_table is not None:
                pos_splits = list(pos_det.split(sizes, dim=0))
                z_splits = list(z.split(sizes, dim=0))
                h_list = [
                    fast_rigid_project_equal(
                        hm,
                        pm,
                        fm,
                        zm,
                        self.rigid_table,
                        gate=self.rigid_gate,
                        steps=self.rigid_steps,
                    )
                    for hm, pm, fm, zm in zip(h_list, pos_splits, f_list, z_splits)
                ]
            return e_out, f_list, h_list

    @torch.no_grad()
    def predict_from_ase(
        self,
        atoms_list: list,
        *,
        as_tensor: bool | str = False,
        clone_output: bool = False,
        project_rigid: bool | None = None,
    ):
        """Fast end-to-end inference from `list[ase.Atoms]` (zero unused (N, 118) CPU one-hot allocation)."""
        b_mols = len(atoms_list)
        if b_mols == 0:
            raise ValueError("atoms_list must not be empty")

        do_proj = self.project_rigid if project_rigid is None else bool(project_rigid)
        if do_proj:
            _, _, h_proj = self.predict_energy_forces_hessian(
                atoms_list,
                as_tensor=as_tensor,
                project_rigid=True,
                clone_output=clone_output,
            )
            return h_proj

        staged = self._try_stage_equal_ase(atoms_list)
        if staged is not None:
            pos_g, z_g, q_g, s_g, b_mols, n0 = staged
            return self.predict_equal_tensors(
                pos_g, z_g, q_g, s_g, b_mols, n0, as_tensor=as_tensor, clone_output=clone_output
            )

        staged_rag = self._try_stage_ragged_bucketed_ase(atoms_list)
        if staged_rag is not None and as_tensor != "pair-blocks":
            pos_g, z_g, q_g, s_g, b_mols, n_pad, sizes = staged_rag
            if self.use_cuda_graphs and pos_g.is_cuda:
                h_pad = self.predict_equal_tensors(
                    pos_g, z_g, q_g, s_g, b_mols, n_pad, as_tensor=True, clone_output=clone_output
                )
            else:
                caps = self._estimate_initial_caps(pos_g, b_mols, n_pad, z_g)
                h_pad, _ = self.head_infer.forward_static_equal_functional(
                    self.backbone, pos_g, z_g, q_g, s_g, b_mols, n_pad, *caps
                )
            h_list = [
                h_pad[m, : 3 * n_m, : 3 * n_m].clone()
                if clone_output
                else h_pad[m, : 3 * n_m, : 3 * n_m]
                for m, n_m in enumerate(sizes)
            ]
            if as_tensor == "packed":
                return torch.cat([hm.reshape(-1) for hm in h_list], dim=0)
            return h_list

        from hip_orb.graphs import canonical_message_graph, refresh_message_vectors

        graph = refresh_message_vectors(
            canonical_message_graph(self.model.adapter.from_ase_atoms_list(atoms_list, device=self.device))
        )
        return self.forward_atom_graphs(graph, as_tensor=as_tensor)

    @torch.no_grad()
    def forward_atom_graphs(self, graph, *, as_tensor: bool | str = False):
        """Fast inference from an existing `AtomGraphs` object (supports equal-size & ragged molecular batches)."""
        n_node = graph.n_node
        b_mols = int(n_node.numel())
        pos = graph.node_features["positions"].detach()
        z = graph.node_features["atomic_numbers"].detach().long()
        n_total = int(pos.shape[0])
        q_tot = graph.system_features.get("total_charge")
        if q_tot is None:
            q_tot = torch.zeros(b_mols, device=pos.device, dtype=torch.float32)
        s_mult = graph.system_features.get("spin_multiplicity")
        if s_mult is None:
            s_mult = torch.ones(b_mols, device=pos.device, dtype=torch.float32)

        if b_mols >= 1 and n_total % b_mols == 0:
            n0 = n_total // b_mols
            if n0 <= 512 and (b_mols == 1 or bool((n_node == n0).all())):
                return self.predict_equal_tensors(
                    pos, z, q_tot, s_mult, b_mols, n0, as_tensor=as_tensor, clone_output=True
                )

        sizes = [int(v) for v in n_node.tolist()]
        cell = graph.system_features.get("cell")
        has_pbc = cell is not None and bool((cell.abs() > 0).any())
        if (
            self.use_ragged_bucket_graphs
            and (not has_pbc)
            and b_mols >= 2
            and as_tensor != "pair-blocks"
            and min(sizes) > 0
            and max(sizes) <= 512
        ):
            n_pad = _pick_atom_bucket(max(sizes), self.ragged_atom_buckets)
            if b_mols <= self.cuda_graph_max_batch and (b_mols * n_pad) <= self.cuda_graph_max_total_atoms:
                pos_pad = pos.new_zeros((b_mols * n_pad, 3))
                dummy_x = 1000.0 + 20.0 * torch.arange(n_pad, device=pos.device, dtype=pos.dtype)
                pos_pad[:, 0] = dummy_x.repeat(b_mols)
                z_pad = z.new_zeros((b_mols * n_pad,))
                cur = 0
                for m, n_m in enumerate(sizes):
                    st = m * n_pad
                    pos_pad[st : st + n_m] = pos[cur : cur + n_m]
                    z_pad[st : st + n_m] = z[cur : cur + n_m]
                    cur += n_m
                if self.use_cuda_graphs and pos.is_cuda:
                    h_pad = self.predict_equal_tensors(
                        pos_pad, z_pad, q_tot, s_mult, b_mols, n_pad, as_tensor=True, clone_output=True
                    )
                else:
                    caps = self._estimate_initial_caps(pos_pad, b_mols, n_pad, z_pad)
                    h_pad, _ = self.head_infer.forward_static_equal_functional(
                        self.backbone, pos_pad, z_pad, q_tot, s_mult, b_mols, n_pad, *caps
                    )
                h_list = [h_pad[m, : 3 * n_m, : 3 * n_m].contiguous() for m, n_m in enumerate(sizes)]
                if as_tensor == "packed":
                    return torch.cat([hm.reshape(-1) for hm in h_list], dim=0)
                return h_list

        from dataclasses import dataclass as _dc

        @_dc
        class _FastEqFeatures:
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

        sizes = [int(v) for v in n_node.tolist()]
        ind = layout(tuple(sizes), str(pos.device))
        sizes_gpu = n_node.to(device=pos.device, dtype=torch.long)
        ind["sizes_gpu"] = sizes_gpu
        orb_layers, edges_final, charges, per_atom_e = self.backbone.forward_core(
            z,
            graph.senders,
            graph.receivers,
            graph.edge_features["vectors"],
            ind["node_owner"],
            sizes_gpu,
            q_tot,
            s_mult,
            allow_chunk=True,
        )
        feats = _FastEqFeatures(
            orb_node_layers=orb_layers,
            edges=edges_final,
            senders=graph.senders,
            receivers=graph.receivers,
            positions=pos,
            atomic_numbers=z,
            charges=charges,
            per_atom_energy=per_atom_e,
            sizes=sizes_gpu,
            constant=self.backbone.coulomb_constant,
            sigma=self.backbone.coulomb_sigma,
            total_charge=q_tot,
            spin_multiplicity=s_mult,
            zbl_module=self.backbone.zbl_module,
            packed_layout=ind,
        )
        return self.model.head(feats, as_tensor=as_tensor)
