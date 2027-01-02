# HIP-Orb

Computing molecular Hessians from foundation interatomic potentials by automatic differentiation requires $3N$ backward passes. **HIP-Orb** attaches an $O(3)$-equivariant Cartesian Hessian head (`HIPOrb`, 22.7M parameters) to the frozen **OrbMol-v2** backbone, following [Hessian Interatomic Potentials (HIP)](https://arxiv.org/abs/2509.21624). Because the backbone stays frozen, energies and forces remain identical to OrbMol-v2, while Hessians and Hessian-vector products come from a single forward pass combining 7 Å Cartesian message passing, a 12 Å parity-split undirected readout, analytical ZBL and damped Coulomb derivatives with 6 Å charge-flux polarization, and custom Triton kernels across NVIDIA A100, L40S, and H100 GPUs.

For batched GPU geometry relaxation, transition-state search, NEB, IRC, and sparse macromolecular solvers, see [`HIPO`](https://github.com/BurgerAndreas/HIPO). For the companion spherical-harmonic model on UMA-S-1.2, see [`hip-uma`](https://github.com/BurgerAndreas/hip-uma).

## Checkpoints and Datasets

### Checkpoints ([`andreasburger/HIP-OrbMol-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-OrbMol-OMol25/tree/main/checkpoints))

| Model | Training | Hugging Face dataset path | SHA-256 |
|---|---|---|---|
| **HIP-Orb-DFT** *(Default)* | Distilled on OMol25 OrbMol-v2 Hessians, then fine-tuned on $\omega$B97M-D4/def2-TZVPD DFT Hessians with `RigidProjection` | `checkpoints/hip-orb-dft/head.pt` | `0f9d0dd009ca11360eec933e3f9b50d9a5a5d004ce013dc4e411f870745f3cf5` |
| **HIP-Orb** | Distilled on OMol25 OrbMol-v2 Hessians (no DFT fine-tuning) | `checkpoints/hip-orb/head.pt` | `26be0ebf4d212dac0132a03c3786ea40e78079a2cef1e634ee6669ea8d00a0d4` |

### Datasets on Hugging Face

| Dataset | Contents |
|---|---|
| [`andreasburger/HIP-OrbMol-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-OrbMol-OMol25) | 10.8M training and 200k validation OMol25 OrbMol-v2 autograd Hessian shards, plus released checkpoints |
| [`andreasburger/HIP-UMA-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-UMA-OMol25) | $\omega$B97M-D4/def2-TZVPD DFT fine-tuning and test Hessians, finite-difference probes, protein benchmarks, and reaction seeds |
| [`andreasburger/Hessians-LoT`](https://huggingface.co/datasets/andreasburger/Hessians-LoT) | Level-of-theory Hessian comparisons against $\omega$B97M-D4/def2-QZVPPD |

## Installation

```bash
pip install -e ".[hip]" huggingface_hub
```

Accept dataset access on [`andreasburger/HIP-OrbMol-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-OrbMol-OMol25) and authenticate once with `hf auth login` (or set `HF_TOKEN`). OrbMol-v2 backbone weights download automatically on first use.

## Quick Start

### Single-Molecule and Batched Hessians

```python
from ase.build import molecule
from hip_orb import HIPOrbPredictor, vibrational_frequencies_cm1

# Auto-downloads HIP-Orb-DFT + RigidProjection; fast_inference enables Tensor-Core + CUDA Graph execution
predictor = HIPOrbPredictor(device="cuda", fast_inference=True, precision_mode="fp16_accurate")

atoms = molecule("CH3COOH")
hessian = predictor.predict_atoms(atoms, charge=0, spin=1)  # (3N, 3N) in eV/A^2
freqs = vibrational_frequencies_cm1(hessian, atoms)         # signed cm^-1 (negative = imaginary)
```

### Fused `(E, F, H)` and Zero-Copy GPU Padded Batches

```python
from hip_orb import HIPOrb

model = HIPOrb.from_checkpoint(device="cuda", fast_inference=True, precision_mode="fp16_accurate")
energies, forces, hessians = model.predict_energy_forces_hessian([atoms], project_rigid=True)
```

### Macromolecular $O(N \log N)$ PME Krylov HVPs ($N = 1{,}000 \dots 100{,}000+$)

```python
import torch
from hip_orb import HIPOrb, prepare_cartesian_hvp, evaluate_large_energy_forces

model = HIPOrb.from_checkpoint(device="cuda", fast_inference=True, precision_mode="fp16_accurate")

# Tiled, activation-checkpointed O(N log N) energy and conservative forces
energy_eV, forces = evaluate_large_energy_forces(model, positions, atomic_numbers)

# Precompute 12 A short-range blocks + isolated Order-6 B-spline PME grid once per geometry (~1 ms/matvec at N=6,000)
hvp_op = prepare_cartesian_hvp(model, positions, atomic_numbers)
hv = hvp_op.matvec(torch.randn(len(positions), 3, device="cuda", dtype=torch.float64))
```

## Training and DFT Evaluation

- **Stage-1 distillation (1M steps on OMol25 autograd shards):** `python -m hip_orb.training.distill` using [`configs/hip_orb_omol25_distill.json`](configs/hip_orb_omol25_distill.json).
- **Stage-2 DFT fine-tuning (3,500 steps with differentiable `RigidProjection` and replay):** `python -m hip_orb.training.finetune` using [`configs/hip_orb_omol25_dft_finetune.json`](configs/hip_orb_omol25_dft_finetune.json).
- **DFT benchmark evaluation:** `python tools/eval_dft.py --checkpoint /path/to/head.pt --data /path/to/dft_validation.npz`.

## License

Apache-2.0. Vendored `orb_models` retains Orbital Materials' Apache-2.0 license (`LICENSE`, `NOTICE`).
