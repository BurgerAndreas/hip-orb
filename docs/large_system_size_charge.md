# Large-System Size & Charge Scaling Findings (`HIP-OrbMolv2`)

Branch: `architecture-size-charge`. Reference checkpoint audited: `hip-orb-cft3000000.pt` vs `OrbMol-v2` centered finite differences (`FD_0.02_A`) and autograd VJP.

## 1. Empirical Findings

- **Chunked/dense parity:** Matrix-free `chunked_hvp.predict_hvp` matches dense `HIPOrb` to `9.42e-7` (all-pair raw), `4.42e-7` (all-pair ASR), `1.20e-6` (`graph9` raw), and `3.80e-7` (`graph9` ASR), with `0.0` translation residual under ASR.
- **Two-cluster distance probe (`2.5–60 A`):**
  - Message passing (`L0`/`L1` sigmoid gates) decays `670x–1,200x` (`L0 ra: 0.270 -> 0.0004`, `L1 gated msg: 0.291 -> 0.0002`); node norm stays bounded even at `13,212` atoms all-pair (`n2_rms: 1.51 -> 2.12`).
  - Neural pair readout (`edge_head`) plateaus at a flat floor of **`0.0164 eV/A^2` from `16 A` to `60 A`** (`all_to_all=True` omits the radial cutoff envelope and feeds unbounded `log1p(r)`).
- **5CSC_AB (`13,212` atoms, `OrbMol-v2 FD_0.02` ref curv = `+0.39756 eV/A^2`, `FD_0.04` vs `0.02` `rel_err = 0.127`):**
  - `all` (raw): `asr_fro = 45.05`, `rel_err = 6.065`, `cos = +0.2639`, `curv = +22.280` (`1,797 s` MI100).
  - `all_asr`: `rel_err = 0.652`, `cos = +0.8259`, `curv = -0.0889` (sign flip from `O(N^2)` readout floor).
  - `msg9_read30` / `msg12_read30`: blows up (`rel_err = 676 / 618`) because `all_to_all` training never saw `present = 0` (`col_norm = 8.57` in `pair_adapter.0`).
  - `graph30_asr`: `rel_err = 0.141`, `cos = +0.9901`, `curv = +0.3324` (`-16.4%`, `256 s`).
  - `graph12_asr`: `rel_err = 0.123`, `cos = +0.9924`, `curv = +0.3953` (`-0.57%`, `18.3 s`).
  - `graph9_asr`: `rel_err = 0.124`, `cos = +0.9923`, `curv = +0.3949` (`-0.67%`, `8.3 s`).
  - `graph6_asr`: `rel_err = 0.126`, `cos = +0.9920`, `curv = +0.3943` (`-0.83%`, `1.6 s`).
  - Analytic Coulomb alone contributes `+0.0002 eV/A^2` (`0.05%`); truncating Coulomb at `6–12 A` changes `5CSC_AB` by `<0.01%`.
- **5CSC_AB 10-mode collective subspace (Mode 0 hinge + Modes 1–9 ANM, `0.034–0.873 eV/A^2`):**
  - `graph12` (raw): `10x10` subspace eigenvalue rel err `35.22%` (Mode 1: `-123.5%`, sign flip).
  - `graph12_asr`: `10x10` subspace eigenvalue rel err `0.95%` (Mode 1: `-0.8%`).
  - `graph9_asr`: `10x10` subspace eigenvalue rel err `0.59%` (all 10 modes within `0.2%–1.0%`).
- **Out-of-distribution global net charge (`1CFD`, `N = 2,262`, `q = -24`):**
  - `graph9_asr` gives `rel_err = 0.272`, `cos = +0.9685`, `asr_fro = 4.585`.
  - Clamping `readout_conditioner` to `|q| <= 4` (`graph9_qclamp4_asr`) reduces `asr_fro` to `1.469` and gives `rel_err = 0.219`, `cos = +0.9757`, `curv = +0.0842` vs `+0.0854` (`-1.4%`).
- **In-distribution `DFT1078` (`matched936`, clean `n = 932`, `N = 4–175`, `diam = 3.0–102.7 A`, `50.1% > 12 A`):**
  - All `932`: `all` vs `graph12` `hess_mae = 0.06915` vs `0.06918`, `freq_mae = 22.03` vs `22.10 cm^-1`; post-hoc `graph12_asr` `freq_mae = 22.95 cm^-1`.
  - `diam > 12 A` (`n = 467`): `all` vs `graph12_asr` `lam1_sign = 94.0% -> 95.1%`, `low3_ov = 0.6459 -> 0.6456`.

## 2. Implemented Changes (`architecture-size-charge`)

- **Inference (`hip_orb.chunked_hvp.predict_hvp`):** Matrix-free `O(N + chunk_pairs)` HVP defaulting to matched `cutoff=12.0` (never decoupled on `all_to_all` checkpoints), `asr=True`, `charge_clamp=4.0`, `bounded_backbone_mlps` for `N > 2000`, and exact matrix-free analytic Coulomb.
- **Retraining architecture (`configs/train_size_charge_cut12_asr.json`):**
  - `hessian_cutoff = 12.0`, `all_to_all = false`, `orb_message_graph = "hessian"` with smooth `12 A` cosine message-gate envelope.
  - `readout_envelope = true` (smooth `12 A` cosine envelope multiplying neural `edge_head` blocks; strictly `0.0` beyond `12 A`).
  - `structural_asr = true` ($H^{\text{res}}_{ii} = -\sum_{j \neq i} H^{\text{res}}_{ij}$ by construction before adding translation-invariant analytic Coulomb).
  - `readout_conditioning_mode = "intensive_bounded"` (`Q/N`, `(S-1)/N` with `tanh`-bounded gains).
