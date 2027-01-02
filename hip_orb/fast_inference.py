"""Backwards-compatibility re-export shim for `hip_orb.fast` and `hip_orb.kernels.gemm`."""

from hip_orb.fast.backbone import (  # noqa: F401
    FusedOrbBackbone,
    _apply_act,
    _eval_packed_mlp,
    _extract_mlp_and_norm,
    _norm_eps,
)
from hip_orb.fast.head import (  # noqa: F401
    FusedCartesianHeadInference,
    FusedHIPOrbHead,
    _fast_basis_pure_tensor,
    _fast_decompose_3x3_and_p,
    _fast_equiv_rms_norm,
    _fast_rigid_weights,
    _spd_inv_6x6,
    fast_rigid_project_equal,
)
from hip_orb.fast.ops import (  # noqa: F401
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
from hip_orb.fast.predictor import FastHIPOrbPredictor, RAGGED_ATOM_BUCKETS  # noqa: F401
from hip_orb.kernels.gemm import (  # noqa: F401
    _eval_packed_equiv_linear,
    _eval_tc_linear,
    _pack_equiv_linears,
    _pack_tc_linear,
    _resolve_dtype,
    _resolve_linear_modes,
    _select_gemm_tile_config,
    fused_equiv_fp8_linear_op,
    fused_equiv_linear_op,
    fused_fp8_ozaki_linear_op,
    fused_ozaki2_linear_op,
    fused_rescaled_linear_op,
    get_gpu_arch,
    row_rrms_op,
    supports_native_fp8,
)
