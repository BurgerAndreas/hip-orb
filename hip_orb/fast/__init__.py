"""Compiled Tensor-Core and CUDA-Graph fast inference stack for HIP-Orb."""

from hip_orb.fast.backbone import FusedOrbBackbone
from hip_orb.fast.head import (
    FusedCartesianHeadInference,
    FusedHIPOrbHead,
    _fast_basis_pure_tensor,
    fast_rigid_project_equal,
)
from hip_orb.fast.ops import (
    build_dst_csr_inference,
    compact_mask_static,
    compact_mask_static_functional,
    csr_mp_infer_op,
    equal_size_layout_cache,
    factored_bb_l0_silu_op,
    factored_head_gate_l0_silu_op,
    fused_assemble_equal_dense,
    undir_pair_block_v2_infer_op,
    undir_pair_cf_v2_infer_op,
    undir_pair_inv_v2_infer_op,
    undir_pair_inv_v2_norm_infer_op,
)
from hip_orb.fast.predictor import FastHIPOrbPredictor, RAGGED_ATOM_BUCKETS

__all__ = [
    "FastHIPOrbPredictor",
    "FusedCartesianHeadInference",
    "FusedHIPOrbHead",
    "FusedOrbBackbone",
    "RAGGED_ATOM_BUCKETS",
    "_fast_basis_pure_tensor",
    "build_dst_csr_inference",
    "compact_mask_static",
    "compact_mask_static_functional",
    "csr_mp_infer_op",
    "equal_size_layout_cache",
    "factored_bb_l0_silu_op",
    "factored_head_gate_l0_silu_op",
    "fast_rigid_project_equal",
    "fused_assemble_equal_dense",
    "undir_pair_block_v2_infer_op",
    "undir_pair_cf_v2_infer_op",
    "undir_pair_inv_v2_infer_op",
    "undir_pair_inv_v2_norm_infer_op",
]
