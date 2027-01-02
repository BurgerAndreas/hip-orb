"""HIP-Orb: O(3)-equivariant Cartesian Hessian head and fast Tensor-Core / PME Krylov inference on frozen OrbMol-v2."""

from hip_orb.fast.predictor import FastHIPOrbPredictor
from hip_orb.inference import HIPOrbPredictor, vibrational_frequencies_cm1
from hip_orb.large.chunked_hvp import (
    PreparedCartesianHVP,
    evaluate_large_energy_forces,
    predict_cartesian_hvp,
    prepare_cartesian_hvp,
)
from hip_orb.large.pme import PreparedPMEState, prepare_pme_state
from hip_orb.model import (
    DEFAULT_HF_FILENAME,
    DEFAULT_HF_REPO_ID,
    CartesianPairReadout,
    CartesianTensorHIPHead,
    CartesianTensorHIPOrb,
    HIPOrb,
    HIPOrbHead,
)
from hip_orb.physics.rigid_projection import RigidProjection

ORB_VERSION = "v0.7.0"
ORB_COMMIT = "82bab14c091509f2f8f5800ed725dcc596a60953"

__all__ = [
    "CartesianPairReadout",
    "CartesianTensorHIPHead",
    "CartesianTensorHIPOrb",
    "DEFAULT_HF_FILENAME",
    "DEFAULT_HF_REPO_ID",
    "FastHIPOrbPredictor",
    "HIPOrb",
    "HIPOrbHead",
    "HIPOrbPredictor",
    "ORB_COMMIT",
    "ORB_VERSION",
    "PreparedCartesianHVP",
    "PreparedPMEState",
    "RigidProjection",
    "evaluate_large_energy_forces",
    "predict_cartesian_hvp",
    "prepare_cartesian_hvp",
    "prepare_pme_state",
    "vibrational_frequencies_cm1",
]
