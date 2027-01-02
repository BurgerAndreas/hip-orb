"""Verify canonical `HIPOrb` / `HIPOrbHead` / `HIPOrbPredictor` public API and subpackage layout."""

from __future__ import annotations

from ase import Atoms
import torch

from hip_orb import (
    CartesianTensorHIPOrb,
    FastHIPOrbPredictor,
    HIPOrb,
    HIPOrbHead,
    HIPOrbPredictor,
    PreparedCartesianHVP,
    PreparedPMEState,
    RigidProjection,
    evaluate_large_energy_forces,
    predict_cartesian_hvp,
    prepare_cartesian_hvp,
    vibrational_frequencies_cm1,
)
from orb_models.forcefield.forcefield_adapter import ForcefieldAtomsAdapter
from orb_models.forcefield.pretrained import orb_v3_conservative_architecture


def _tiny_hip_orb() -> HIPOrb:
    torch.manual_seed(7)
    base = orb_v3_conservative_architecture(
        latent_dim=32,
        base_mlp_hidden_dim=64,
        base_mlp_depth=2,
        head_mlp_hidden_dim=32,
        head_mlp_depth=1,
        num_message_passing_steps=3,
        activation="silu",
        has_charge_spin_cond=True,
        has_stress=False,
        has_electrostatics=True,
        device="cpu",
    )
    base.disable_stress()
    adapter = ForcefieldAtomsAdapter(
        radius=6.0,
        max_num_neighbors=120,
        extra_features={"graph": ["total_charge", "spin_multiplicity"]},
    )
    return HIPOrb(base, adapter, channels=32, num_layers=2, num_orb_layers=2, readout_hidden=64).eval()


def test_canonical_hip_orb_aliases_and_forward(tmp_path):
    assert HIPOrb is CartesianTensorHIPOrb
    assert all(
        cls is not None
        for cls in (
            HIPOrbHead,
            HIPOrbPredictor,
            FastHIPOrbPredictor,
            RigidProjection,
            PreparedPMEState,
            PreparedCartesianHVP,
            prepare_cartesian_hvp,
            predict_cartesian_hvp,
            evaluate_large_energy_forces,
        )
    )
    model = _tiny_hip_orb()
    assert model.head.channels == 32
    assert model.head.readout_version == 2
    assert model.head.config["head_type"] == "cartesian_tensor_o3"

    water = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    water.info["charge"] = 0
    water.info["spin"] = 1
    h = model.predict_hessians([water], as_tensor=True)[0]
    assert h.shape == (9, 9)
    assert float((h - h.T).abs().max().item()) < 1e-5
    # Symmetric ASR: sum_{i,j} H_{ij} == 0 and symmetric part of each atom's row sum == 0
    row_sum = h.reshape(3, 3, 3, 3).sum(dim=2)
    assert float(row_sum.sum(dim=0).abs().max().item()) < 1e-5
    assert float((row_sum + row_sum.transpose(-1, -2)).abs().max().item()) < 1e-5

    freqs = vibrational_frequencies_cm1(h.detach().cpu().numpy(), water)
    assert freqs.shape == (3,)
