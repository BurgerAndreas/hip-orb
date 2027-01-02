"""Backwards-compatibility re-export shim for `hip_orb.kernels`."""

import hip_orb.kernels.cartesian as _cartesian
from hip_orb.kernels.cartesian import *  # noqa: F401,F403
from hip_orb.kernels.loss import fused_equivariant_composite_loss  # noqa: F401

globals().update({k: v for k, v in vars(_cartesian).items() if not k.startswith("__")})
