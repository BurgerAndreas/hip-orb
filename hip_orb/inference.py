"""High-level single-structure, batched, and matrix-free HVP inference for HIP-Orb checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from ase import Atoms
from ase.data import atomic_masses

from hip_orb.chunked_hvp import predict_hvp as _predict_hvp
from hip_orb.graphs import canonical_message_graph, refresh_message_vectors
from hip_orb.rigid_projection import RigidProjection

# Conversion factor from sqrt(eV / (amu * A^2)) to cm^-1 (CODATA 2018 / ASE).
_EIG_TO_CM1 = 521.47083


def _prepare_atoms(atoms: Atoms, charge: int | None, spin: int | None) -> Atoms:
    a = atoms.copy()
    q = int(atoms.info.get("charge", 0)) if charge is None else int(charge)
    s = int(atoms.info.get("spin", atoms.info.get("mult", 1))) if spin is None else int(spin)
    a.info["charge"] = q
    a.info["spin"] = s
    return a


def vibrational_frequencies_cm1(hessian: np.ndarray, atoms: Atoms) -> np.ndarray:
    """Compute signed harmonic vibrational frequencies (cm^-1) via mass-weighted Eckart projection.

    Negative values indicate imaginary modes (negative eigenvalues of the projected Hessian).
    """
    pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    masses = np.asarray([atomic_masses[int(z)] for z in atoms.get_atomic_numbers()], dtype=np.float64)
    n = len(masses)
    h = np.asarray(hessian, dtype=np.float64).reshape(3 * n, 3 * n)
    h = 0.5 * (h + h.T)

    sqrt_m = np.sqrt(masses)
    com = (masses[:, None] * pos).sum(axis=0) / masses.sum()
    shifted = pos - com
    basis = []
    for axis in range(3):
        t = np.zeros((n, 3), dtype=np.float64)
        t[:, axis] = sqrt_m
        basis.append(t.reshape(-1))
        rot = np.cross(shifted, np.eye(3)[axis][None, :]) * sqrt_m[:, None]
        basis.append(rot.reshape(-1))
    u, s, _ = np.linalg.svd(np.stack(basis, axis=1), full_matrices=True)
    rank = int((s > 1e-8 * max(float(s[0]), 1.0)).sum())
    q = u[:, rank:]
    if q.shape[1] == 0:
        return np.zeros(0, dtype=np.float64)

    inv_sqrt_m = np.repeat(1.0 / sqrt_m, 3)
    mw = h * inv_sqrt_m[:, None] * inv_sqrt_m[None, :]
    reduced = q.T @ mw @ q
    reduced = 0.5 * (reduced + reduced.T)
    eigs = np.linalg.eigvalsh(reduced)
    return np.sign(eigs) * np.sqrt(np.abs(eigs)) * _EIG_TO_CM1


class HIPOrbPredictor:
    """Frozen-backbone HIP-Orb Hessian predictor supporting single, batched, and matrix-free HVP inference."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        orb_weights_path: str | Path | None = None,
        device: str = "cuda",
        *,
        precision: str = "float32-highest",
        apply_rigid_projection: bool = True,
        rigid_projection_steps: int = 6,
    ) -> None:
        self.device = str(device)
        self.checkpoint_path = Path(checkpoint_path)
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.state = ckpt
        hc = ckpt["head_config"]

        if hc.get("head_type") == "cartesian_tensor_o3":
            from hip_orb.cartesian_tensor_head import CartesianTensorHIPOrb as ModelCls

            extra = dict(
                readout_version=int(hc.get("readout_version", 1)),
                born_huang_basis=bool(hc.get("born_huang_basis", False)),
                charge_response_v2=bool(hc.get("charge_response_v2", False)),
                num_angular_channels=int(hc.get("num_angular_channels", 8)),
            )
        elif hc.get("head_type") == "equivariant_so2_l2":
            from hip_orb.equivariant_head import EquivariantHIPOrb as ModelCls

            extra = {}
        else:
            from hip_orb.benchmark import enable_batched_harmonics
            from hip_orb.benchmark_speed import head_options
            from hip_orb.model import HIPOrb

            enable_batched_harmonics()
            options = head_options(dict(hc))
            options["cutoff"] = hc.get("cutoff")
            if hc.get("extra_orb_initialization") == "random":
                options.setdefault("orb_initialization", "random")
            self.model = HIPOrb.pretrained(
                device=self.device,
                precision=precision,
                weights_path=orb_weights_path,
                **options,
            )
            self.model.head.load_state_dict(ckpt["head"], strict=True)
            self.model.eval().requires_grad_(False)
            self.projector = None
            return

        self.model = ModelCls.pretrained(
            device=self.device,
            precision=precision,
            weights_path=orb_weights_path,
            channels=int(hc["channels"]),
            num_layers=int(hc["num_layers"]),
            msg_cutoff=float(hc["msg_cutoff"]),
            readout_cutoff=float(hc["cutoff"]),
            decay_scale=float(hc["decay_scale"]),
            charge_flux_cutoff=float(hc["charge_flux_cutoff"]),
            use_charge_flux=bool(hc["use_charge_flux"]),
            use_zbl=bool(hc["use_zbl"]),
            num_orb_layers=int(hc["num_orb_layers"]),
            readout_hidden=int(hc["readout_hidden"]),
            use_bf16_gemms=False,
            **extra,
        )
        self.model.head.load_state_dict(ckpt["head"], strict=True)
        if ckpt.get("ema") is not None and "shadow" in ckpt["ema"]:
            with torch.no_grad():
                for name, param in self.model.head.named_parameters():
                    if name in ckpt["ema"]["shadow"]:
                        param.copy_(ckpt["ema"]["shadow"][name].to(device=self.device, dtype=param.dtype))
        if ckpt.get("base") is not None:
            self.model.base.load_state_dict(ckpt["base"], strict=True)
            if ckpt.get("base_ema") is not None and "shadow" in ckpt["base_ema"]:
                with torch.no_grad():
                    for name, param in self.model.base.named_parameters():
                        if name in ckpt["base_ema"]["shadow"]:
                            param.copy_(ckpt["base_ema"]["shadow"][name].to(device=self.device, dtype=param.dtype))
        self.model.eval().requires_grad_(False)

        self.projector: RigidProjection | None = None
        if apply_rigid_projection and ckpt.get("table") is not None:
            self.projector = RigidProjection(
                np.asarray(ckpt["table"]), steps=rigid_projection_steps
            ).to(self.device).eval()

    def _build_graph(self, atoms_list: Sequence[Atoms]):
        raw = self.model.adapter.from_ase_atoms_list(list(atoms_list), device=self.device)
        return refresh_message_vectors(canonical_message_graph(raw))

    def predict_batch(
        self,
        atoms_list: Sequence[Atoms],
        charges: Sequence[int | None] | None = None,
        spins: Sequence[int | None] | None = None,
        *,
        max_atoms: int = 1024,
        symmetrize: bool = True,
    ) -> list[np.ndarray]:
        """Predict Cartesian Hessians ``[(3N, 3N) float32]`` for a list of ASE ``Atoms``."""
        if not atoms_list:
            return []
        prepared = [
            _prepare_atoms(
                a,
                None if charges is None else charges[i],
                None if spins is None else spins[i],
            )
            for i, a in enumerate(atoms_list)
        ]

        results: list[np.ndarray] = []
        idx = 0
        while idx < len(prepared):
            end = idx
            atom_sum = 0
            while end < len(prepared) and (end == idx or atom_sum + len(prepared[end]) <= max_atoms):
                atom_sum += len(prepared[end])
                end += 1
            sub = prepared[idx:end]
            g = self._build_graph(sub)
            with torch.no_grad():
                out = self.model(g)
                if isinstance(out, dict):
                    out = out["hessian"]
                if not isinstance(out, (list, tuple)):
                    # Split packed or single tensor
                    if len(sub) == 1:
                        out = [out]
                    else:
                        widths = [9 * len(a) * len(a) for a in sub]
                        flat = out.reshape(-1)
                        offs = np.r_[0, np.cumsum(widths)]
                        out = [flat[int(offs[j]) : int(offs[j + 1])] for j in range(len(sub))]

            forces_sub = None
            if self.projector is not None:
                with torch.enable_grad():
                    ef = self.model.base(g)
                f_all = ef[self.model.base.grad_forces_name].detach().double()
                offs_a = np.r_[0, np.cumsum([len(a) for a in sub])]
                forces_sub = [f_all[int(offs_a[j]) : int(offs_a[j + 1])] for j in range(len(sub))]

            for j, a in enumerate(sub):
                n = len(a)
                h_t = out[j].reshape(3 * n, 3 * n).double()
                if self.projector is not None and forces_sub is not None:
                    with torch.no_grad():
                        pos64 = torch.as_tensor(a.get_positions(), device=self.device, dtype=torch.float64)
                        z_t = torch.as_tensor(a.get_atomic_numbers(), device=self.device, dtype=torch.long)
                        h_t = self.projector(h_t, pos64, forces_sub[j], z_t)
                h = h_t.detach().float().cpu().numpy()
                if symmetrize:
                    h = (0.5 * (h + h.T)).astype(np.float32)
                results.append(h)
            idx = end
        return results

    def predict_atoms(
        self,
        atoms: Atoms,
        charge: int | None = None,
        spin: int | None = None,
        *,
        symmetrize: bool = True,
    ) -> np.ndarray:
        """Predict the ``(3N, 3N)`` float32 Cartesian Hessian for a single ASE ``Atoms``."""
        return self.predict_batch([atoms], [charge], [spin], symmetrize=symmetrize)[0]

    @torch.no_grad()
    def predict_hvp(
        self,
        atoms: Atoms,
        vector: np.ndarray | torch.Tensor,
        charge: int | None = None,
        spin: int | None = None,
        *,
        chunk_pairs: int = 131072,
        pme_threshold: int = 4096,
    ) -> np.ndarray:
        """Streamed matrix-free Hessian-vector product ``H @ vector`` in O(N + chunk_pairs) memory."""
        a = _prepare_atoms(atoms, charge, spin)
        g = self._build_graph([a])
        hv = _predict_hvp(
            self.model,
            g,
            vector,
            chunk_pairs=chunk_pairs,
            pme_threshold=pme_threshold,
        )
        return hv.detach().float().reshape(-1).cpu().numpy()
