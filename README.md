# HIP-Orb

Computing molecular Hessians from foundation interatomic potentials by automatic differentiation is slow and memory-intensive. We attach an $O(3)$-equivariant Cartesian Hessian head (`CartesianTensorHIPOrb`) to the frozen **OrbMol-v2** backbone, following [Hessian Interatomic Potentials (HIP)](https://arxiv.org/abs/2509.21624). Because the backbone stays frozen, energies and forces remain identical to OrbMol-v2, while Hessians and Hessian-vector products come from a single forward pass combining 7 Å Cartesian message blocks, a 12 Å parity-split readout, analytical short-range ZBL and electrostatic terms, and custom Triton kernels.

## Checkpoints and Datasets

### Checkpoints ([`andreasburger/HIP-OrbMol-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-OrbMol-OMol25/tree/main/checkpoints))

| Model | Intended use | Training | Hugging Face dataset path | SHA-256 |
|---|---|---|---|---|
| **HIP-Orb-DFT** *(Default)* | General chemistry, frequencies, and DFT-grade curvature | OMol25 autograd distillation, then ωB97M-D4/def2-TZVPD fine-tuning | `checkpoints/hip-orb-dft/head.pt` | `0f9d0dd009ca11360eec933e3f9b50d9a5a5d004ce013dc4e411f870745f3cf5` |
| **HIP-Orb** | Fast surrogate matching OrbMol-v2 autograd Hessians | OMol25 autograd distillation | `checkpoints/hip-orb/head.pt` | `26be0ebf4d212dac0132a03c3786ea40e78079a2cef1e634ee6669ea8d00a0d4` |

### Datasets on Hugging Face

| Dataset | Contents |
|---|---|
| [`andreasburger/HIP-OrbMol-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-OrbMol-OMol25) | 10.8M train and 200k validation OMol25 OrbMol-v2 autograd Hessian shards |
| [`andreasburger/HIP-UMA-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-UMA-OMol25) | `dft_validation/` and `training_additions/` (ωB97M-D4/def2-TZVPD DFT Hessians) and `evaluation/` (accuracy, finite-difference, large-system, curvature, and reaction probes) |
| [`andreasburger/Hessians-LoT`](https://huggingface.co/datasets/andreasburger/Hessians-LoT) | Hessians from DFT, UMA, and xTB compared against ωB97M-D4/def2-QZVPPD |

## Installation

```bash
pip install -e ".[hip]" huggingface_hub
```

OrbMol-v2 backbone weights download automatically on first use, or you can pass `orb_weights_path="/path/to/orbmol-v2.ckpt"`. Downloading the HIP head from [`andreasburger/HIP-OrbMol-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-OrbMol-OMol25) requires dataset access and `hf auth login`.

## Usage Examples

### Hessian and Vibrational Frequencies for One Molecule

```python
from ase.build import molecule
from huggingface_hub import hf_hub_download
from hip_orb.inference import HIPOrbPredictor, vibrational_frequencies_cm1

ckpt = hf_hub_download(
    repo_id="andreasburger/HIP-OrbMol-OMol25",
    filename="checkpoints/hip-orb-dft/head.pt",
    repo_type="dataset",
)
predictor = HIPOrbPredictor(ckpt, device="cuda")

atoms = molecule("CH3COOH")
hessian = predictor.predict_atoms(atoms, charge=0, spin=1)  # (3N, 3N) eV/A^2
freqs = vibrational_frequencies_cm1(hessian, atoms)         # cm^-1
```

### Batched Inference

`predict_batch` packs multiple molecules into one frozen OrbMol-v2 and HIP head pass and splits large lists automatically by `max_atoms`.

```python
from ase.build import molecule
from hip_orb.inference import HIPOrbPredictor

predictor = HIPOrbPredictor(ckpt, device="cuda")

mols = [molecule("H2O"), molecule("CH4"), molecule("C6H6"), molecule("CH3COOH")]
charges = [0, 0, 0, 0]
spins = [1, 1, 1, 1]

hessians = predictor.predict_batch(mols, charges=charges, spins=spins, max_atoms=1024)
# hessians[i] has shape (3 * len(mols[i]), 3 * len(mols[i])) in eV/A^2
```

### Streamed Hessian-Vector Products for Large Molecules

`predict_hvp` computes $H v$ in $O(N)$ peak memory using chunked pair evaluation and switches automatically to linear-scaling B-spline PME electrostatics above `pme_threshold` atoms.

```python
import numpy as np

v = np.random.default_rng(0).standard_normal(3 * len(atoms)).astype(np.float32)
hv = predictor.predict_hvp(atoms, v, charge=0, spin=1, chunk_pairs=131072, pme_threshold=4096)
```

### Geometry Optimization and Transition-State Search

For GPU-batched geometry optimization (HIP-L-BFGS, KNM, and RFO), NEB, P-RFO saddle search, and IRC built on HIP-Orb, see the **[HIPO](https://github.com/BurgerAndreas/HIPO)** repository.

## Training and Evaluation

### Stage-1 Autograd Distillation on OMol25

Reference hyperparameters live in [`configs/hip_orb_omol25_distill.json`](configs/hip_orb_omol25_distill.json).

```bash
python -m torch.distributed.run --standalone --nproc_per_node=4 -m hip_orb.packed_eq_training \
  --train-index /path/to/omol25_train_index.npz \
  --validation-index /path/to/omol25_val200k_index.npz \
  --output /path/to/stage1_out \
  --arch cartesian --channels 256 --num-layers 3 --readout-hidden 512 --readout-version 2 \
  --msg-cutoff 7.0 --readout-cutoff 12.0 --decay-scale 3.5 --charge-flux-cutoff 6.0 \
  --clean-teacher-eckart --born-huang-basis --charge-response-v2 --num-angular-channels 8 \
  --use-bf16-gemms --compile-backbone --compile-head \
  --loss-mode composite --lambda-rot 0.5 --lambda-hvp 0.5 \
  --lr 6.5e-4 --warmup-steps 5000 --max-steps 1000000 --ema-decay 0.9995
```

### Stage-2 Fine-Tuning on DFT Hessians

Reference hyperparameters live in [`configs/hip_orb_omol25_dft_finetune.json`](configs/hip_orb_omol25_dft_finetune.json).

```bash
python -m hip_orb.dft_eq_finetune \
  --init-checkpoint /path/to/stage1_out/checkpoint_latest.pt \
  --dft-train-h5 /path/to/dft_train_shard.h5 \
  --dft-val-npz /path/to/dft_validation.npz \
  --train-index /path/to/omol25_train_index.npz \
  --output /path/to/stage2_out \
  --clean-teacher-eckart --steps 3500 --lr 2.5e-5 \
  --replay-weight 0.12 --replay-every 2 --eig-weight 1.35 \
  --selection-metric relative_frobenius
```

### Evaluation on 200k Autograd Hessians and DFT Suites

`hip_orb.eval_paper_suite` runs the unified 200k autograd validation, DFT accuracy, and thermochemistry evaluation. For standalone DFT evaluation, `tools/eval_dft.py` filters by default to `ref_ok` structures in the reasonable-chemistry subset (`|Q| <= 2 + N/50`, `2S + 1 <= 6`, and `fmax <= 10 eV/A` when forces are present) and reports mass-weighted Eckart eigenvalue MAE, lowest-eigenvector cosine similarity, and relative Frobenius error.

```bash
python -m hip_orb.eval_paper_suite \
  --model hip_orb_dft=/path/to/head.pt \
  --val200k-index /path/to/omol25_val200k_index.npz \
  --dft-val-npz /path/to/dft_validation.npz \
  --output /path/to/eval_out

python tools/eval_dft.py \
  --checkpoint /path/to/head.pt \
  --ref /path/to/dft_validation.npz \
  --out-csv results_dft.csv \
  --out-json summary_dft.json
```

## Testing

```bash
pytest tests/hip/
```

## Branch History

Development history remains available on tag [`v0.1.0`](https://github.com/BurgerAndreas/hip-orb/tree/v0.1.0) and the [`feat/pure-cartesian-v2`](https://github.com/BurgerAndreas/hip-orb/tree/feat/pure-cartesian-v2) and [`architecture-size-charge`](https://github.com/BurgerAndreas/hip-orb/tree/architecture-size-charge) branches.

## Acknowledgements and License

Built on [`orb-models`](https://github.com/orbital-materials/orb-models) by Orbital Materials and released under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.
