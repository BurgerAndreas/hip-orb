"""Custom Triton kernels for HIP-Orb message passing, undirected readout, composite loss, and Tensor-Core GEMMs."""

from hip_orb.kernels.cartesian import (
    BidirectionalCSR,
    build_bidirectional_csr,
    cartesian_undir_pair_block_v2,
    cartesian_undir_pair_block_v2_split,
    cartesian_undir_pair_cf_v2,
    cartesian_undir_pair_invariants_v2,
    csr_cartesian_mp,
    csr_cat_edge_traces,
    csr_pair_feature_gather,
    is_sm89,
    unique_index_select,
)
from hip_orb.kernels.gemm import (
    _select_gemm_tile_config,
    get_gpu_arch,
    row_rrms_op,
    supports_native_fp8,
)
from hip_orb.kernels.loss import fused_equivariant_composite_loss

__all__ = [
    "BidirectionalCSR",
    "_select_gemm_tile_config",
    "build_bidirectional_csr",
    "cartesian_undir_pair_block_v2",
    "cartesian_undir_pair_block_v2_split",
    "cartesian_undir_pair_cf_v2",
    "cartesian_undir_pair_invariants_v2",
    "csr_cartesian_mp",
    "csr_cat_edge_traces",
    "csr_pair_feature_gather",
    "fused_equivariant_composite_loss",
    "get_gpu_arch",
    "is_sm89",
    "row_rrms_op",
    "supports_native_fp8",
    "unique_index_select",
]
