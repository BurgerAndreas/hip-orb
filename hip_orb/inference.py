"""High-level single-structure, batched, and matrix-free HVP inference for HIP-Orb."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from ase import Atoms
from ase.data import atomic_masses

from hip_orb.graphs import canonical_message_graph, refresh_message_vectors
from hip_orb.large.chunked_hvp import predict_cartesian_hvp
from hip_orb.model import DEFAULT_HF_FILENAME, DEFAULT_HF_REPO_ID, HIPOrb
from hip_orb.physics.rigid_projection import RigidProjection

_EIG_TO_CM1 = 521.47083


def _prepare_atoms(atoms: Atoms, charge: int | None, spin: int | None) -> Atoms:
    a = atoms.copy()
    q = int(atoms.info.get("charge", 0)) if charge is None else int(charge)
    s = int(atoms.info.get("spin", atoms.info.get("mult", 1))) if spin is None else int(spin)
    a.info["charge"] = q
    a.info["spin"] = s
    return a


def vibrational_frequencies_cm1(hessian: np.ndarray, atoms: Atoms) -> np.ndarray:
    """Compute signed harmonic vibrational frequencies (cm^-1) via mass-weighted Eckart projection."""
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
    """High-level HIP-Orb predictor supporting single, batched, fast Tensor-Core, and matrix-free HVP inference."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        orb_weights_path: str | Path | None = None,
        device: str = "cuda",
        *,
        repo_id: str = DEFAULT_HF_REPO_ID,
        filename: str = DEFAULT_HF_FILENAME,
        precision: str = "float32-highest",
        apply_rigid_projection: bool = True,
        rigid_projection_steps: int = 6,
        fast_inference: bool | None = None,
        precision_mode: str = "rescaled",
        **fast_kwargs,
    ) -> None:
        self.device = str(device)
        if checkpoint_path is None:
            from huggingface_hub import hf_hub_download

            checkpoint_path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
        self.checkpoint_path = Path(checkpoint_path)
        self.state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.model = HIPOrb.from_checkpoint(
            self.checkpoint_path,
            device=self.device,
            precision=precision,
            orb_weights_path=orb_weights_path,
            fast_inference=fast_inference,
            precision_mode=precision_mode,
            apply_rigid_projection=apply_rigid_projection,
            rigid_steps=rigid_projection_steps,
            **fast_kwargs,
        )
        self.projector: RigidProjection | None = None
        if apply_rigid_projection and self.state.get("table") is not None:
            self.projector = RigidProjection(
                np.asarray(self.state["table"]), steps=rigid_projection_steps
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
        max_atoms: int = 512,
        as_numpy: bool = True,
    ) -> list[np.ndarray] | list[torch.Tensor]:
        if not atoms_list:
            return []
        qs = [None] * len(atoms_list) if charges is None else list(charges)
        ss = [None] * len(atoms_list) if spins is None else list(spins)
        prepared = [_prepare_atoms(a, q, s) for a, q, s in zip(atoms_list, qs, ss, strict=True)]

        outputs: list[np.ndarray | torch.Tensor] = []
        chunk: list[Atoms] = []
        chunk_atoms = 0
        for a in prepared:
            if chunk and chunk_atoms + len(a) > max_atoms:
                outputs.extend(self._predict_chunk(chunk, as_numpy=as_numpy))
                chunk, chunk_atoms = [], 0
            chunk.append(a)
            chunk_atoms += len(a)
        if chunk:
            outputs.extend(self._predict_chunk(chunk, as_numpy=as_numpy))
        return outputs

    def _predict_chunk(self, chunk: list[Atoms], *, as_numpy: bool) -> list[np.ndarray | torch.Tensor]:
        fast_pred = getattr(self.model, "_fast_predictor", None)
        if fast_pred is not None:
            hs = self.model.predict_hessians(chunk, as_tensor=False, project_rigid=self.projector is not None)
            if isinstance(hs, torch.Tensor):
                hs = list(hs.unbind(0))
            return [h.detach().cpu().numpy() if as_numpy else h.detach() for h in hs]

        graph = self._build_graph(chunk)
        forces_list: list[torch.Tensor] | None = None
        if self.projector is not None:
            with torch.enable_grad():
                pred = self.model.base.predict(graph)
            f_key = getattr(self.model.base, "grad_forces_name", "grad_forces")
            raw_f = pred[f_key].detach()
            sizes = [len(a) for a in chunk]
            forces_list = list(raw_f.split(sizes, dim=0))

        with torch.no_grad():
            feats = self.model.features(graph)
            hessians = self.model.head(feats, as_tensor=False)
            if isinstance(hessians, torch.Tensor):
                hessians = [hessians[i] for i in range(hessians.shape[0])]

            results: list[np.ndarray | torch.Tensor] = []
            for idx, (h_raw, a) in enumerate(zip(hessians, chunk, strict=True)):
                h = 0.5 * (h_raw + h_raw.T)
                if self.projector is not None and forces_list is not None:
                    pos_t = torch.as_tensor(a.get_positions(), device=self.device, dtype=h.dtype)
                    z_t = torch.as_tensor(a.get_atomic_numbers(), device=self.device, dtype=torch.long)
                    h = self.projector(h, pos_t, forces_list[idx].to(h.dtype), z_t)
                    h = 0.5 * (h + h.T)
                results.append(h.detach().cpu().numpy() if as_numpy else h.detach())
            return results

    def predict_atoms(
        self,
        atoms: Atoms,
        charge: int | None = None,
        spin: int | None = None,
        *,
        as_numpy: bool = True,
    ) -> np.ndarray | torch.Tensor:
        return self.predict_batch([atoms], charges=[charge], spins=[spin], as_numpy=as_numpy)[0]

    @torch.no_grad()
    def predict_hvp(
        self,
        atoms: Atoms,
        displacement: np.ndarray | torch.Tensor,
        charge: int | None = None,
        spin: int | None = None,
        *,
        coulomb_cutoff: float | None = None,
        chunk_pairs: int = 65536,
        as_numpy: bool = True,
    ) -> np.ndarray | torch.Tensor:
        a = _prepare_atoms(atoms, charge, spin)
        graph = self._build_graph([a])
        v = torch.as_tensor(displacement, device=self.device, dtype=torch.float64).reshape(len(a), 3)
        hv = predict_cartesian_hvp(
            self.model,
            graph,
            v,
            coulomb_cutoff=coulomb_cutoff,
            chunk_pairs=chunk_pairs,
        )
        return hv.detach().cpu().numpy() if as_numpy else hv.detach()
