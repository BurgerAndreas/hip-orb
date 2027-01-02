#!/usr/bin/env python3
"""Evaluate a HIP-Orb checkpoint against reference DFT Hessians.

Supports:
  - Packed DFT validation `.npz` files (arrays: natoms, atom_ptr, atomic_numbers,
    coords, charge, spin/mult, hessian_ptr, hessian_dft or hessian; optional
    ref_ok, forces/fmax_eV_A)
  - Individual `.npz` files (arrays: numbers/atomic_numbers, positions/coords, hessian)
  - HDF5 `.h5` shard files or directories containing `.h5` / `.npz` files

By default (--filter reasonable), evaluates only structures with ``ref_ok`` (when
present) that satisfy the reasonable-chemistry / practical subset cutoffs:
  - Linear charge bound: |Q| <= 2 + N / 50
  - Flat spin multiplicity bound: 2S + 1 <= 6
  - Force bound: fmax <= 10.0 eV/A (when forces or fmax are present)

Reports the canonical mass-weighted Eckart-projected metrics:
  1. mass_weighted_eckart_eigenvalue_mae     [eV / (amu A^2)]
  2. mass_weighted_eckart_abs_cos_v1         [dimensionless]
  3. mass_weighted_eckart_relative_frobenius [dimensionless]
plus optional diagnostics (hessian_mae, hessian_rmse, low3_subspace_overlap).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import atomic_masses

from hip_orb.inference import HIPOrbPredictor


def _fmax_from_forces(forces: np.ndarray | None) -> float | None:
    if forces is None:
        return None
    f = np.asarray(forces, dtype=np.float64).reshape(-1, 3)
    if len(f) == 0:
        return None
    return float(np.linalg.norm(f, axis=1).max())


def _load_npz(path: Path) -> list[dict]:
    z = np.load(path, allow_pickle=False)
    keys = set(z.files)
    if "natoms" in keys and "atom_ptr" in keys:
        natoms = np.asarray(z["natoms"], dtype=np.int64)
        aptr = np.asarray(z["atom_ptr"], dtype=np.int64)
        nums = np.asarray(z["atomic_numbers" if "atomic_numbers" in keys else "numbers"], dtype=np.int64)
        coords = np.asarray(z["coords" if "coords" in keys else "positions"], dtype=np.float64)
        charges = np.asarray(z["charge"], dtype=np.int64) if "charge" in keys else np.zeros(len(natoms), dtype=np.int64)
        spin_key = "spin" if "spin" in keys else ("mult" if "mult" in keys else None)
        spins = np.asarray(z[spin_key], dtype=np.int64) if spin_key else np.ones(len(natoms), dtype=np.int64)
        ref_ok_arr = np.asarray(z["ref_ok"], dtype=bool) if "ref_ok" in keys else None
        fmax_key = next((k for k in ("fmax_eV_A", "fmax") if k in keys), None)
        fmax_arr = np.asarray(z[fmax_key], dtype=np.float64) if fmax_key else None
        forces_key = next((k for k in ("forces_dft", "dft_forces", "forces") if k in keys), None)
        forces_arr = np.asarray(z[forces_key], dtype=np.float64).reshape(-1, 3) if forces_key else None
        h_key = next((k for k in ("hessian_dft", "dft_hessian", "hessian") if k in keys), None)
        if h_key is None:
            raise KeyError(f"{path}: no Hessian array found in {sorted(keys)}")
        h_flat = np.asarray(z[h_key], dtype=np.float64).reshape(-1)
        hptr = np.asarray(z["hessian_ptr"], dtype=np.int64) if "hessian_ptr" in keys else np.r_[0, np.cumsum(9 * natoms * natoms)]
        ids = z["sample_id"] if "sample_id" in keys else (z["omol_index"] if "omol_index" in keys else np.arange(len(natoms)))
        items = []
        for i, n in enumerate(natoms):
            a0, a1 = int(aptr[i]), int(aptr[i + 1])
            h0, h1 = int(hptr[i]), int(hptr[i + 1])
            if fmax_arr is not None:
                fmax_val = float(fmax_arr[i])
            elif forces_arr is not None:
                fmax_val = _fmax_from_forces(forces_arr[a0:a1])
            else:
                fmax_val = None
            items.append(
                dict(
                    sample_id=str(ids[i]),
                    atoms=Atoms(numbers=nums[a0:a1], positions=coords[a0:a1]),
                    charge=int(charges[i]),
                    spin=int(spins[i]),
                    ref_ok=bool(ref_ok_arr[i]) if ref_ok_arr is not None else True,
                    fmax=fmax_val,
                    hessian=h_flat[h0:h1].reshape(3 * int(n), 3 * int(n)),
                )
            )
        return items

    nums = np.asarray(z["numbers" if "numbers" in keys else "atomic_numbers"], dtype=np.int64)
    pos = np.asarray(z["positions" if "positions" in keys else "coords"], dtype=np.float64)
    h_key = next((k for k in ("hessian", "hessian_dft", "dft_hessian") if k in keys), None)
    if h_key is None:
        raise KeyError(f"{path}: no Hessian array found in {sorted(keys)}")
    fmax_key = next((k for k in ("fmax_eV_A", "fmax") if k in keys), None)
    forces_key = next((k for k in ("forces_dft", "dft_forces", "forces") if k in keys), None)
    if fmax_key is not None:
        fmax_val = float(z[fmax_key])
    elif forces_key is not None:
        fmax_val = _fmax_from_forces(z[forces_key])
    else:
        fmax_val = None
    n = len(nums)
    return [
        dict(
            sample_id=path.stem,
            atoms=Atoms(numbers=nums, positions=pos),
            charge=int(z["charge"]) if "charge" in keys else 0,
            spin=int(z["spin"]) if "spin" in keys else (int(z["mult"]) if "mult" in keys else 1),
            ref_ok=bool(z["ref_ok"]) if "ref_ok" in keys else True,
            fmax=fmax_val,
            hessian=np.asarray(z[h_key], dtype=np.float64).reshape(3 * n, 3 * n),
        )
    ]


def _load_h5(path: Path) -> list[dict]:
    import h5py

    items = []
    with h5py.File(path, "r") as f:
        if "natoms" in f and "atom_ptr" in f:
            natoms = np.asarray(f["natoms"], dtype=np.int64)
            aptr = np.asarray(f["atom_ptr"], dtype=np.int64)
            nums = np.asarray(f["atomic_numbers"], dtype=np.int64)
            coords = np.asarray(f["coords"], dtype=np.float64)
            charges = np.asarray(f["charge"], dtype=np.int64) if "charge" in f else np.zeros(len(natoms), dtype=np.int64)
            spins = np.asarray(f["spin" if "spin" in f else "mult"], dtype=np.int64) if ("spin" in f or "mult" in f) else np.ones(len(natoms), dtype=np.int64)
            ref_ok_arr = np.asarray(f["ref_ok"], dtype=bool) if "ref_ok" in f else None
            fmax_key = next((k for k in ("fmax_eV_A", "fmax") if k in f), None)
            fmax_arr = np.asarray(f[fmax_key], dtype=np.float64) if fmax_key else None
            forces_key = next((k for k in ("forces_dft", "dft_forces", "forces") if k in f), None)
            forces_ds = f[forces_key] if forces_key else None
            h_key = next((k for k in ("hessian_dft", "dft_hessian", "hessian") if k in f), None)
            if h_key is None:
                raise KeyError(f"{path}: no Hessian dataset found")
            h_ds = f[h_key]
            hptr = np.asarray(f["hessian_ptr"], dtype=np.int64) if "hessian_ptr" in f else np.r_[0, np.cumsum(9 * natoms * natoms)]
            for i, n in enumerate(natoms):
                a0, a1 = int(aptr[i]), int(aptr[i + 1])
                h0, h1 = int(hptr[i]), int(hptr[i + 1])
                if fmax_arr is not None:
                    fmax_val = float(fmax_arr[i])
                elif forces_ds is not None:
                    fmax_val = _fmax_from_forces(np.asarray(forces_ds[a0:a1], dtype=np.float64))
                else:
                    fmax_val = None
                items.append(
                    dict(
                        sample_id=f"{path.stem}:{i}",
                        atoms=Atoms(numbers=nums[a0:a1], positions=coords[a0:a1]),
                        charge=int(charges[i]),
                        spin=int(spins[i]),
                        ref_ok=bool(ref_ok_arr[i]) if ref_ok_arr is not None else True,
                        fmax=fmax_val,
                        hessian=np.asarray(h_ds[h0:h1], dtype=np.float64).reshape(3 * int(n), 3 * int(n)),
                    )
                )
    return items


def load_reference_dataset(path: Path) -> list[dict]:
    if path.is_dir():
        items: list[dict] = []
        for p in sorted(path.iterdir()):
            if p.suffix == ".npz":
                items.extend(_load_npz(p))
            elif p.suffix in (".h5", ".hdf5"):
                items.extend(_load_h5(p))
        return items
    if path.suffix == ".npz":
        return _load_npz(path)
    if path.suffix in (".h5", ".hdf5"):
        return _load_h5(path)
    raise ValueError(f"Unsupported reference format: {path}")


def passes_reasonable_chemistry(
    item: dict,
    *,
    charge_base: float = 2.0,
    charge_slope: float = 0.02,
    max_spin: int = 6,
    max_force: float = 10.0,
) -> bool:
    if not item.get("ref_ok", True):
        return False
    n = len(item["atoms"])
    if abs(int(item["charge"])) > charge_base + charge_slope * n:
        return False
    if int(item["spin"]) > max_spin:
        return False
    fmax = item.get("fmax")
    if fmax is not None and np.isfinite(fmax) and fmax > max_force:
        return False
    return True


def evaluate_eckart_pair(h_pred: np.ndarray, h_ref: np.ndarray, atoms: Atoms) -> dict[str, float]:
    pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    masses = np.asarray([atomic_masses[int(z)] for z in atoms.get_atomic_numbers()], dtype=np.float64)
    n = len(masses)
    p = 0.5 * (np.asarray(h_pred, dtype=np.float64).reshape(3 * n, 3 * n) + np.asarray(h_pred, dtype=np.float64).reshape(3 * n, 3 * n).T)
    t = 0.5 * (np.asarray(h_ref, dtype=np.float64).reshape(3 * n, 3 * n) + np.asarray(h_ref, dtype=np.float64).reshape(3 * n, 3 * n).T)

    sqrt_m = np.sqrt(masses)
    com = (masses[:, None] * pos).sum(axis=0) / masses.sum()
    shifted = pos - com
    basis = []
    for axis in range(3):
        tr = np.zeros((n, 3), dtype=np.float64)
        tr[:, axis] = sqrt_m
        basis.append(tr.reshape(-1))
        rot = np.cross(shifted, np.eye(3)[axis][None, :]) * sqrt_m[:, None]
        basis.append(rot.reshape(-1))
    u, s, _ = np.linalg.svd(np.stack(basis, axis=1), full_matrices=True)
    rank = int((s > 1e-8 * max(float(s[0]), 1.0)).sum())
    q = u[:, rank:]
    if q.shape[1] == 0:
        return {k: float("nan") for k in (
            "mass_weighted_eckart_abs_cos_v1",
            "mass_weighted_eckart_eigenvalue_mae",
            "mass_weighted_eckart_relative_frobenius",
            "mass_weighted_eckart_hessian_mae",
            "mass_weighted_eckart_hessian_rmse",
            "low3_subspace_overlap",
        )}

    inv_sqrt_m = np.repeat(1.0 / sqrt_m, 3)
    p_mw = p * inv_sqrt_m[:, None] * inv_sqrt_m[None, :]
    t_mw = t * inv_sqrt_m[:, None] * inv_sqrt_m[None, :]
    p_red = 0.5 * (q.T @ p_mw @ q + (q.T @ p_mw @ q).T)
    t_red = 0.5 * (q.T @ t_mw @ q + (q.T @ t_mw @ q).T)
    p_eig, p_vec = np.linalg.eigh(p_red)
    t_eig, t_vec = np.linalg.eigh(t_red)

    err_full = q @ (p_red - t_red) @ q.T
    t_frob = float(np.linalg.norm(t_red))
    rel_frob = float(np.linalg.norm(p_red - t_red) / max(t_frob, 1e-12)) if t_frob > 0.0 else 0.0
    k = min(3, q.shape[1])
    overlap = float(np.square(p_vec[:, :k].T @ t_vec[:, :k]).sum() / k)
    return {
        "mass_weighted_eckart_abs_cos_v1": float(min(1.0, abs(float(np.dot(p_vec[:, 0], t_vec[:, 0]))))),
        "mass_weighted_eckart_eigenvalue_mae": float(np.abs(p_eig - t_eig).mean()),
        "mass_weighted_eckart_relative_frobenius": rel_frob,
        "mass_weighted_eckart_hessian_mae": float(np.abs(err_full).mean()),
        "mass_weighted_eckart_hessian_rmse": float(np.sqrt(np.square(err_full).mean())),
        "low3_subspace_overlap": overlap,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a HIP-Orb checkpoint on reference DFT Hessians.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to HIP-Orb checkpoint (head.pt)")
    parser.add_argument("--orb-weights", type=Path, default=None, help="Optional path to local orbmol-v2.ckpt")
    parser.add_argument("--ref", type=Path, required=True, help="Reference DFT .npz/.h5 file or directory")
    parser.add_argument(
        "--filter",
        choices=("reasonable", "ref-ok", "all"),
        default="reasonable",
        help="Subset filter: 'reasonable' (ref_ok + |Q|<=2+N/50 + spin<=6 + fmax<=10), 'ref-ok', or 'all'",
    )
    parser.add_argument("--charge-base", type=float, default=2.0)
    parser.add_argument("--charge-slope", type=float, default=0.02)
    parser.add_argument("--max-spin", type=int, default=6)
    parser.add_argument("--max-force", type=float, default=10.0)
    parser.add_argument("--no-rigid-projection", action="store_true")
    parser.add_argument("--precision", default="float32-highest", help="OrbMol backbone precision setting when --no-fast-inference is used")
    parser.add_argument("--fast-inference", dest="fast_inference", action="store_true", default=None, help="Enable fast mixed-precision inference (default on CUDA)")
    parser.add_argument("--no-fast-inference", dest="fast_inference", action="store_false", help="Disable fast mixed-precision inference (run strict FP32)")
    parser.add_argument("--precision-mode", default="rescaled", help="Fast inference precision mode (rescaled, fp16_accurate, fp16_ozaki2, bf16)")
    parser.add_argument("--apply-orca-asr", action="store_true", help="Enforce acoustic sum rule on reference Hessian diagonal blocks before comparison")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-atoms", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out-csv", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    all_items = load_reference_dataset(args.ref)
    if args.filter == "reasonable":
        items = [
            it
            for it in all_items
            if passes_reasonable_chemistry(
                it,
                charge_base=args.charge_base,
                charge_slope=args.charge_slope,
                max_spin=args.max_spin,
                max_force=args.max_force,
            )
        ]
    elif args.filter == "ref-ok":
        items = [it for it in all_items if it.get("ref_ok", True)]
    else:
        items = all_items

    if args.limit > 0:
        items = items[: args.limit]
    if not items:
        raise SystemExit(f"No structures remaining from {args.ref} after filter={args.filter!r}")

    predictor = HIPOrbPredictor(
        args.checkpoint,
        orb_weights_path=args.orb_weights,
        device=args.device,
        precision=args.precision,
        apply_rigid_projection=not args.no_rigid_projection,
        fast_inference=args.fast_inference,
        precision_mode=args.precision_mode,
    )
    preds = predictor.predict_batch(
        [it["atoms"] for it in items],
        charges=[it["charge"] for it in items],
        spins=[it["spin"] for it in items],
        max_atoms=args.max_atoms,
    )

    metric_cols = (
        "mass_weighted_eckart_abs_cos_v1",
        "mass_weighted_eckart_eigenvalue_mae",
        "mass_weighted_eckart_relative_frobenius",
        "mass_weighted_eckart_hessian_mae",
        "mass_weighted_eckart_hessian_rmse",
        "low3_subspace_overlap",
    )
    per_rows = []
    for it, h_pred in zip(items, preds, strict=True):
        h_ref = np.asarray(it["hessian"], dtype=np.float64)
        if args.apply_orca_asr:
            n_at = len(it["atoms"])
            hb = 0.5 * (h_ref + h_ref.T)
            hb = hb.reshape(n_at, 3, n_at, 3).copy()
            for a_i in range(n_at):
                hb[a_i, :, a_i, :] = 0.0
                s_blk = hb[a_i].sum(axis=1)
                hb[a_i, :, a_i, :] = -0.5 * (s_blk + s_blk.T)
            h_ref = hb.reshape(3 * n_at, 3 * n_at)
        m = evaluate_eckart_pair(h_pred, h_ref, it["atoms"])
        per_rows.append(
            {
                "sample_id": it["sample_id"],
                "natoms": len(it["atoms"]),
                "charge": it["charge"],
                "spin": it["spin"],
                "ref_ok": bool(it.get("ref_ok", True)),
                **m,
            }
        )

    summary = {
        "n_loaded": len(all_items),
        "n_structures": len(per_rows),
        "filter": args.filter,
        "checkpoint": str(args.checkpoint),
        "ref": str(args.ref),
    }
    for col in metric_cols:
        vals = np.array([r[col] for r in per_rows if np.isfinite(r[col])], dtype=np.float64)
        summary[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
        summary[f"{col}_median"] = float(np.median(vals)) if len(vals) else float("nan")

    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_rows)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
