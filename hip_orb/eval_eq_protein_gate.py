"""Evaluate EquivariantHIPOrb / CartesianTensorHIPOrb checkpoint(s) on the 5-protein OOD HVP gate (up to 13,212-atom 5CSC)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
import torch
from ase import Atoms

from hip_orb.chunked_hvp import predict_hvp
from hip_orb.equivariant_head import EquivariantHIPOrb
from hip_orb.graphs import canonical_message_graph, refresh_message_vectors


def _env_path(*names: str) -> Path | None:
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return Path(val)
    return None

GATE_PROTEINS = (
    "prot_1AMC_438",
    "prot_1D3Z_1231",
    "prot_1CFD_2262",
    "prot_1F16_2977",
    "5csc_dimer_13212",
)


def load_eq_checkpoint(ckpt_path: Path, weights_path: Path, device: str = "cuda"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hc = ckpt["head_config"]
    if hc.get("head_type") == "cartesian_tensor_o3":
        from hip_orb.cartesian_tensor_head import CartesianTensorHIPOrb as ModelCls

        extra_hc = {
            "readout_version": int(hc.get("readout_version", 1)),
            "born_huang_basis": bool(hc.get("born_huang_basis", False)),
            "charge_response_v2": bool(hc.get("charge_response_v2", False)),
            "num_angular_channels": int(hc.get("num_angular_channels", 8)),
        }
    else:
        ModelCls = EquivariantHIPOrb
        extra_hc = {}
    model = ModelCls.pretrained(
        device=device,
        precision="float32-highest",
        weights_path=weights_path,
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
        **extra_hc,
    )
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model.head.load_state_dict(ckpt["head"], strict=True)
    if ckpt.get("ema") is not None and "shadow" in ckpt["ema"]:
        with torch.no_grad():
            for name, param in model.head.named_parameters():
                if name in ckpt["ema"]["shadow"]:
                    param.copy_(ckpt["ema"]["shadow"][name].to(device=device, dtype=param.dtype))
    if ckpt.get("base") is not None:
        model.base.load_state_dict(ckpt["base"], strict=True)
        if ckpt.get("base_ema") is not None and "shadow" in ckpt["base_ema"]:
            with torch.no_grad():
                for name, param in model.base.named_parameters():
                    if name in ckpt["base_ema"]["shadow"]:
                        param.copy_(ckpt["base_ema"]["shadow"][name].to(device=device, dtype=param.dtype))
    model.eval()
    return model, int(ckpt.get("step", 0))


def hvp_metrics(hv: np.ndarray, ref: np.ndarray, v: np.ndarray) -> dict[str, float]:
    hv = hv.reshape(-1)
    ref = ref.reshape(-1)
    v = v.reshape(-1)
    rel = float(np.linalg.norm(hv - ref) / max(float(np.linalg.norm(ref)), 1e-12))
    cos = float(np.dot(hv, ref) / max(float(np.linalg.norm(hv) * np.linalg.norm(ref)), 1e-12))
    return {
        "rel_err": round(rel, 5),
        "cos": round(cos, 6),
        "curv_pred": round(float(np.dot(v, hv)), 5),
        "curv_ref": round(float(np.dot(v, ref)), 5),
    }


def main() -> None:
    default_weights = _env_path("HIP_ORB_WEIGHTS_PATH", "HIP_STEP_CHECKPOINT")
    default_suite = _env_path("HIP_PROTEIN_SUITE_NPZ")
    default_refs = _env_path("HIP_PROTEIN_REFS_NPZ")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--weights-path",
        type=Path,
        default=default_weights,
        required=(default_weights is None),
        help="Path to orbmol-v2.ckpt (or set HIP_ORB_WEIGHTS_PATH / HIP_STEP_CHECKPOINT)",
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=default_suite,
        required=(default_suite is None),
        help="Path to benchmark_suite.npz (or set HIP_PROTEIN_SUITE_NPZ)",
    )
    parser.add_argument(
        "--protein-refs",
        type=Path,
        default=default_refs,
        required=(default_refs is None),
        help="Path to protein_refs.npz (or set HIP_PROTEIN_REFS_NPZ)",
    )
    parser.add_argument("--chunk-pairs", type=int, default=65536)
    args = parser.parse_args()

    s = np.load(args.suite, allow_pickle=True)
    refs_npz = np.load(args.protein_refs, allow_pickle=True)
    meta = json.loads(str(s["meta_json"].item()))
    ptr = s["ptr"]
    suite = {}
    for idx, m in enumerate(meta):
        pid = m["id"]
        a0, a1 = int(ptr[idx]), int(ptr[idx + 1])
        suite[pid] = dict(
            z=s["z"][a0:a1],
            pos=s["pos"][a0:a1],
            charge=int(m.get("charge", 0)),
            spin=int(m.get("spin", 1)),
            v_smooth=s["v_smooth"][a0:a1],
        )

    results = {}
    for ckpt_path in args.checkpoints:
        if not ckpt_path.exists():
            print(f"[Skip] Checkpoint does not exist: {ckpt_path}", flush=True)
            continue
        label = f"{ckpt_path.parent.name}:{ckpt_path.stem}"
        model, step = load_eq_checkpoint(ckpt_path, args.weights_path, device="cuda")
        gate = {}
        for pid in GATE_PROTEINS:
            rec = suite[pid]
            pos = np.asarray(rec["pos"], dtype=np.float64)
            low = pos.min(axis=0)
            ext = pos.max(axis=0) - low
            atoms = Atoms(
                numbers=rec["z"],
                positions=pos - low + 20.0,
                cell=np.diag(ext + 40.0),
                pbc=False,
            )
            atoms.info.update(charge=rec["charge"], spin=rec["spin"])

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            graph = refresh_message_vectors(
                canonical_message_graph(model.adapter.from_ase_atoms_list([atoms], device="cuda"))
            )
            graph._hip_known_molecular = True
            with torch.no_grad():
                hv, diag = predict_hvp(
                    model,
                    graph,
                    rec["v_smooth"],
                    chunk_pairs=args.chunk_pairs,
                    return_diagnostics=True,
                )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            m = hvp_metrics(
                hv.detach().double().cpu().numpy(),
                np.asarray(refs_npz[pid], dtype=np.float64),
                rec["v_smooth"],
            )
            m.update(
                natoms=int(diag["natoms"]),
                num_pairs=int(diag["num_pairs"]),
                seconds=round(elapsed, 3),
                peak_vram_gb=round(peak_gb, 2),
            )
            gate[pid] = m
            print(f"[{label} step={step}] {pid}: {json.dumps(m)}", flush=True)
        results[label] = {"step": step, "checkpoint": str(ckpt_path), "protein_gate": gate}
        del model
        torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.output.with_suffix(".tmp")
    tmp_out.write_text(json.dumps(results, indent=2) + "\n")
    tmp_out.replace(args.output)
    print(f"Saved protein gate results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
