"""Streaming training runner. Short and long runs differ only in configuration."""

import argparse
import hashlib
import json
import math
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

import numpy as np
import torch
from ase import Atoms

from hip_orb import ORB_COMMIT, ORB_VERSION
from hip_orb.balanced_sampler import BalancedBatchSampler
from hip_orb.benchmark_training import training_step
from hip_orb.data import OrbMolDataset, make_loader, unpack_hessian
from hip_orb.execution import EXECUTION_MODES, configure_execution
from hip_orb.graphs import canonical_message_graph, refresh_message_vectors
from hip_orb.losses import LOSS_TYPES
from hip_orb.metrics import DEFAULT_HESSIAN_METRIC, batched_hessian_metrics, hessian_metrics, rotate_hessians
from hip_orb.model import HIPOrb
from hip_orb.packed_training import collate_packed_compact, packed_update
from hip_orb.preparation import prepare_batch
from hip_orb.schedules import learning_rate


def timed_batches(loader, timing):
    iterator = iter(loader)
    while True:
        started = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            return
        timing["loader_s"] += time.perf_counter() - started
        yield batch


def enforce_zero_regularization(model, optimizer):
    """Keep weight decay and dropout disabled, including after checkpoint loading."""
    for group in optimizer.param_groups:
        group["weight_decay"] = 0.0
    for root in (model.base, model.head):
        for module in root.modules():
            if isinstance(module, (torch.nn.Dropout, torch.nn.Dropout1d, torch.nn.Dropout2d,
                                   torch.nn.Dropout3d, torch.nn.AlphaDropout,
                                   torch.nn.FeatureAlphaDropout)):
                module.p = 0.0
    return {"weight_decay": 0.0, "dropout": 0.0}


def train_update(model, optimizer, batch, device, seed, *, scalar_loss=True, loss_type="mse",
                 translation_scale=0.0, consistency_weight=0.0, consistency_seed=1,
                 rotation_sampling="uniform", reference_views=None):
    """Use the runner's preparation, optimizer step, and scalar loss reporting."""
    with torch.profiler.record_function("hip_runner_prepare"):
        if "rotation" not in batch:
            batch = prepare_batch(batch, seed=seed, translation_scale=translation_scale,
                                  rotation_sampling=rotation_sampling,
                                  include_molecules=not getattr(model, "_tensor_graph", False))
    loss = training_step(model, optimizer, batch, device=device, loss_type=loss_type,
                         consistency_weight=consistency_weight, consistency_seed=consistency_seed,
                         translation_scale=translation_scale, rotation_sampling=rotation_sampling,
                         reference_views=reference_views)
    with torch.profiler.record_function("hip_loss_reporting"):
        # Default comparisons retain the existing per-step synchronization.
        return (float(loss) if scalar_loss else loss), len(batch["coords"])


def validate(model, loader, device, report_samples=32, *, accelerated=True):
    """Stream the separate validation set and average each metric per molecule."""
    model.eval()
    totals, counts, batch_sizes, examples = {}, {}, [], []
    with torch.no_grad():
        for batch in loader:
            molecules = [Atoms(numbers=z.numpy(), positions=x.numpy())
                         for z, x in zip(batch["atomic_numbers"], batch["coords"], strict=True)]
            for i, atoms in enumerate(molecules):
                atoms.info.update(charge=int(batch["charge"][i]), spin=int(batch["spin"][i]))
            graph = refresh_message_vectors(canonical_message_graph(
                model.adapter.from_ase_atoms_list(molecules, device=device)))
            sizes = torch.full((len(molecules),), len(molecules[0]), dtype=torch.long)
            predicted = model.head(model.features(graph, sizes=sizes))
            target = unpack_hessian(batch["hessian_upper"].to(device), len(molecules[0]))
            e_err_mev, f_err_mev = None, None
            if "energy" in batch and "forces" in batch:
                with torch.enable_grad():
                    ef_out = model.base.predict(graph, split=False)
                e_pred = ef_out[model.base.energy_name].detach().reshape(-1)
                e_targ = batch["energy"].to(device=device, dtype=torch.float64).reshape(-1)
                e_err_mev = (torch.abs(e_pred - e_targ) / len(molecules[0]) * 1000.0).tolist()
                f_pred = ef_out[model.base.grad_forces_name].detach().reshape(len(molecules), len(molecules[0]), 3)
                f_targ = batch["forces"].to(device=device, dtype=f_pred.dtype)
                f_err_mev = (torch.abs(f_pred - f_targ).mean(dim=(1, 2)) * 1000.0).tolist()
            rotated = prepare_batch(batch, seed=0)
            graph = refresh_message_vectors(canonical_message_graph(
                model.adapter.from_ase_atoms_list(rotated["molecules"], device=device)))
            rotated_predictions = model.head(model.features(graph, sizes=sizes))
            rotation = rotated["rotation"].contiguous().to(device)
            if accelerated:
                predictions = torch.stack(predicted)
                positions = batch["coords"].to(device=device, dtype=target.dtype)
                masses = torch.as_tensor(np.stack([a.get_masses() for a in molecules]),
                                         device=device, dtype=target.dtype)
                rows = batched_hessian_metrics(predictions, target, positions, masses)
                rotation_errors = (torch.stack(rotated_predictions) -
                                   rotate_hessians(predictions, rotation)).square().mean((-2, -1)).sqrt().tolist()
            else:
                rows = []
                rotation_errors = []
                for i, atoms in enumerate(molecules):
                    positions = torch.as_tensor(atoms.positions, device=device, dtype=target.dtype)
                    masses = torch.as_tensor(atoms.get_masses(), device=device, dtype=target.dtype)
                    rows.append(hessian_metrics(predicted[i], target[i], positions, masses))
                    rotation_errors.append(float((rotated_predictions[i] -
                        rotate_hessians(predicted[i], rotation)).square().mean().sqrt()))
            batch_sizes.append(len(molecules))
            for i, row in enumerate(rows):
                row["rotation_rmse"] = rotation_errors[i]
                if e_err_mev is not None:
                    row["energy_mae_per_atom_mev"] = e_err_mev[i]
                    row["forces_mae_mev_a"] = f_err_mev[i]
                for key, value in row.items():
                    if not math.isfinite(value):
                        raise ValueError(f"Nonfinite validation metric: {key}")
                    totals[key] = totals.get(key, 0.0) + value
                    counts[key] = counts.get(key, 0) + 1
                if len(examples) < report_samples:
                    examples.append(dict(row, omol_index=int(batch["omol_index"][i])))
    if not batch_sizes:
        raise ValueError("Validation loader returned no samples")
    averaged = {key: value / counts[key] for key, value in totals.items()}
    if "first_mode_overlap" in averaged:
        averaged["first_mode_abs_cosine_rms"] = math.sqrt(averaged["first_mode_overlap"])
    return {"validation": averaged,
            "validation_samples": sum(batch_sizes), "validation_batch_sizes": batch_sizes,
            "per_sample": examples}


def state_hash(model):
    digest = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():

    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path)
    initial, _ = config_parser.parse_known_args()
    parser = argparse.ArgumentParser(description=__doc__, parents=[config_parser])
    parser.add_argument("--train-index", type=Path, required=True)
    parser.add_argument("--validation-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights-path", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--init-weights", type=Path,
                        help="Load only head weights from a prior checkpoint (fresh optimizer/schedule) when --checkpoint is not set")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-hessian-elements", type=int, default=4_000_000)
    parser.add_argument("--batching", choices=("equal", "balanced"), default="equal")
    parser.add_argument("--batch-max-atoms", type=int, default=4096)
    parser.add_argument("--batch-window-shards", type=int, default=8)
    parser.add_argument("--batch-order", choices=("global", "locality"), default="locality")
    parser.add_argument("--loader-cache-mode", choices=("arrays", "chunks"), default="arrays")
    parser.add_argument("--validation-cache-mode", choices=("arrays", "chunks"), default="arrays")
    parser.add_argument("--loader-cache-mib", type=int, default=256)
    parser.add_argument("--loader-open-files", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--min-atoms", type=int, default=2)
    parser.add_argument("--max-atoms", type=int, default=350)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--session-steps", type=int)
    parser.add_argument("--max-duration-seconds", type=float,
                        help="Stop updates after this elapsed time, including periodic validation")
    parser.add_argument("--session-duration-seconds", type=float,
                        help="Save and stop this job after this duration; continue in a linked job")
    parser.add_argument("--validation-every", type=int, default=0,
                        help="Optimizer steps between validations; zero means final validation only")
    parser.add_argument("--validation-batches", type=int)
    parser.add_argument("--validation-every-seconds", type=float, default=0,
                        help="Elapsed seconds between validation starts; zero disables the timer")
    parser.add_argument("--validation-samples", type=int,
                        help="Maximum geometries per periodic and final validation")
    parser.add_argument("--validation-batch-size", type=int,
                        help="Validation batch size; defaults to training batch size")
    parser.add_argument("--validation-max-hessian-elements", type=int,
                        help="Validation memory budget; defaults to training budget")
    parser.add_argument("--report-samples", type=int, default=32,
                        help="Maximum per-molecule examples retained in the validation report")
    parser.add_argument("--validation-sampling", choices=("shard", "uniform"), default="shard")
    parser.add_argument("--selection-metric", default=DEFAULT_HESSIAN_METRIC,
                        help="Primary validation metric used for best-checkpoint selection (default: vibrational_relative_frobenius)")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--hessian-cutoff", type=float)
    parser.add_argument("--radial-features", choices=("log", "bessel", "log_gaussian"), default="log")
    parser.add_argument("--radial-log-range", type=float, default=4.0)
    parser.add_argument("--shared-geometry", action="store_true")
    parser.add_argument("--backbone-layer-mix", type=int, default=0)
    parser.add_argument("--checkpoint-context", action="store_true")
    parser.add_argument("--readout-conditioning", action="store_true")
    parser.add_argument("--readout-conditioning-mode", choices=("extensive", "intensive_bounded"), default="extensive")
    parser.add_argument("--readout-envelope", action="store_true",
                        help="Multiply neural off-diagonal blocks by a smooth cosine cutoff envelope")
    parser.add_argument("--structural-asr", action="store_true",
                        help="Enforce exact blockwise acoustic sum rule on neural diagonal blocks by construction")
    parser.add_argument("--readout-state-mode", choices=("none", "concat", "residual"), default="none")
    parser.add_argument("--pair-state-conditioning", choices=("none", "adapter", "residual"), default="none")
    parser.add_argument("--nonlinear-pair-readout", action="store_true")
    parser.add_argument("--radial-cutoff", type=float, default=12.0)
    parser.add_argument("--radial-bases", type=int, default=16)
    parser.add_argument("--pair-residual-layers", type=int, default=0)
    parser.add_argument("--neighbor-pooling", action="store_true")
    parser.add_argument("--extra-orb-round", action="store_true")
    parser.add_argument("--orb-rounds", type=int, default=1)
    parser.add_argument("--orb-combine-backbone-edges", action="store_true")
    parser.add_argument("--orb-feature-adapters", choices=("none", "atom", "edge", "both"), default="none")
    parser.add_argument("--all-to-all", action="store_true",
                        help="Use every Hessian pair, global context pooling, and independent untruncated radial features")
    parser.add_argument("--orb-initialization", choices=("pretrained", "random"), default="pretrained")
    parser.add_argument("--orb-message-graph", choices=("backbone", "hessian"), default="backbone")
    parser.add_argument("--translation-projection", action="store_true")
    parser.add_argument("--context-rounds", type=int, default=1)
    parser.add_argument("--mlp-hidden", type=int,
                        help="Internal MLP width; defaults to the readout feature width")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--loss-scale", type=float, default=1.0,
                        help="Fixed multiplier for balanced packed training loss and gradients")
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--warmup-fraction", type=float, default=0.15)
    parser.add_argument("--loss-type", choices=LOSS_TYPES, default="mse",
                        help="Hessian MSE, element MAE, atom-pair block RMSE, or mass-weighted Hessian MSE")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--execution-mode", choices=EXECUTION_MODES, default="optimized",
                        help="Use verified selective-precision kernels or the eager reference implementation")
    parser.add_argument("--packed-loss-implementation", choices=("dense", "pairs"), default="dense")
    parser.add_argument("--linear-input-alignment", type=int, choices=(1, 8, 16, 32, 64), default=1)
    parser.add_argument("--radial-only-backward", action="store_true")
    parser.add_argument("--head-input-fusion", choices=("none", "cast", "pairs", "both"), default="none")
    parser.add_argument("--fused-optimizer", action="store_true")
    parser.add_argument("--precision-policy", choices=("float32", "fp16-message-head"), default="float32")
    parser.add_argument("--precision-overrides", type=json.loads, default=None,
                        help="Map linear layer patterns to targeted LinearPolicy settings")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--translation-scale", type=float, default=0.0,
                        help="Random shifts per molecule, uniform within +/- this many angstroms")
    parser.add_argument("--consistency-weight", type=float, default=0.0,
                        help="Weight of two-view rotation consistency in the selected loss basis")
    parser.add_argument("--rotation-sampling", choices=("uniform", "legacy"), default="uniform",
                        help="Use legacy restricted rotations only for the ablation baseline")
    parser.add_argument("--reference-views", type=int, choices=(1, 2), default=None,
                        help="Reference views per update; defaults to two when consistency is enabled")
    parser.add_argument("--train-base", action="store_true",
                        help="Unfreeze Orb base model and train energy, conservative forces, and Hessian jointly")
    parser.add_argument("--base-lr", type=float, default=None,
                        help="Peak learning rate for the Orb base model when --train-base is enabled (defaults to 0.1 * lr)")
    parser.add_argument("--energy-loss-weight", type=float, default=1.0,
                        help="Weight on per-atom energy Huber loss when --train-base is enabled")
    parser.add_argument("--forces-loss-weight", type=float, default=1.0,
                        help="Weight on conservative forces Huber loss when --train-base is enabled")
    parser.add_argument("--hessian-loss-weight", type=float, default=1.0,
                        help="Weight on Hessian loss when --train-base is enabled")
    parser.add_argument("--rotational-grad-weight", type=float, default=0.0,
                        help="Weight on equigrad rotational gradient RMS when --train-base is enabled")
    parser.add_argument("--base-loss-mode", choices=("huber", "orbmol_native"), default="huber",
                        help="E/F loss formulation when --train-base is enabled (raw huber_0.01 vs OrbMol-v2 native normalized huber_0.01 + condhuber_0.01)")
    parser.add_argument("--base-init", choices=("pretrained", "random"), default="pretrained",
                        help="Initialize Orb base weights from pretrained checkpoint or random (for from-scratch ablations)")
    if initial.config:
        config = json.loads(initial.config.read_text())
        allowed = {action.dest for action in parser._actions if not action.required}
        if set(config) - allowed:
            parser.error("Configuration contains unknown settings or private path settings")
        parser.set_defaults(**config)
    args = parser.parse_args()
    if not math.isfinite(args.translation_scale) or args.translation_scale < 0:
        parser.error("Translation scale must be finite and nonnegative")
    if not math.isfinite(args.consistency_weight) or args.consistency_weight < 0:
        parser.error("Consistency weight must be finite and nonnegative")
    if args.rotation_sampling not in ("uniform", "legacy"):
        parser.error("Rotation sampling must be uniform or legacy")
    if args.reference_views is None:
        args.reference_views = 2 if args.consistency_weight else 1
    if args.reference_views not in (1, 2) or (args.consistency_weight and args.reference_views != 2):
        parser.error("Consistency requires two reference views; views must be 1 or 2")
    if args.batching not in ("equal", "balanced"):
        parser.error("Batching must be equal or balanced")
    if not math.isfinite(args.loss_scale) or args.loss_scale <= 0:
        parser.error("Loss scale must be finite and positive")
    if args.loss_scale != 1.0 and args.batching != "balanced":
        parser.error("A loss multiplier requires balanced packed training")
    if args.batching == "balanced" and (
            args.loss_type not in ("block_rmse", "mse", "mae", "mass_weighted_block_rmse")
            or args.translation_scale or args.consistency_weight
            or args.reference_views != 1 or args.rotation_sampling != "uniform"):
        parser.error("Balanced packed training requires one uniform view, no shifts or consistency, and a supported packed loss")
    if args.precision_policy != "float32" and (args.batching != "balanced" or not args.device.startswith("cuda")):
        parser.error("Mixed precision requires balanced packed training on CUDA")
    if args.precision_overrides is None:
        # Unnormalized context and readout MLPs can exceed the FP16 range.
        args.precision_overrides = {}
        if args.precision_policy != "float32":
            args.precision_overrides["head.node_head.[02]"] = {"dtype": "fp32"}
            if args.neighbor_pooling:
                args.precision_overrides["head.node_update.*"] = {"dtype": "fp32"}
                args.precision_overrides["head.pair_update.*"] = {"dtype": "fp32"}
            if args.context_rounds > 1:
                args.precision_overrides["head.extra_context_rounds.*.*.*"] = {"dtype": "fp32"}
    if not isinstance(args.precision_overrides, dict):
        parser.error("Precision overrides must be a mapping")
    if args.precision_overrides and args.precision_policy == "float32":
        parser.error("Precision overrides require mixed precision")
    if args.linear_input_alignment != 1 and args.precision_policy == "float32":
        parser.error("Input alignment requires mixed precision")
    if args.head_input_fusion != "none" and args.precision_policy == "float32":
        parser.error("Head input fusion requires mixed precision")
    if args.fused_optimizer and not args.device.startswith("cuda"):
        parser.error("Fused optimizer requires CUDA")
    if args.radial_only_backward and args.precision_policy == "float32":
        parser.error("Restricted radial backward requires mixed precision")
    if args.packed_loss_implementation == "pairs" and (args.batching != "balanced" or args.translation_projection):
        parser.error("Pair-block loss requires balanced batches without translation projection")
    if args.train_base and args.batching != "balanced":
        parser.error("--train-base requires balanced packed training")
    base_lr = (args.lr * 0.1) if args.base_lr is None else args.base_lr
    if args.train_base and (not math.isfinite(base_lr) or base_lr <= 0):
        parser.error("Base learning rate must be positive and finite")
    train_base_config = (
        {"enabled": True, "base_lr": base_lr, "base_init": args.base_init,
         "energy_loss_weight": args.energy_loss_weight,
         "forces_loss_weight": args.forces_loss_weight, "hessian_loss_weight": args.hessian_loss_weight,
         "rotational_grad_weight": args.rotational_grad_weight, "base_loss_mode": args.base_loss_mode}
        if args.train_base else None
    )
    augmentation_config = {"rotation": ("haar_so3_qr_v2" if args.rotation_sampling == "uniform"
                                        else "legacy_qr_v1"),
                           "translation_scale_angstrom": args.translation_scale,
                           "consistency_weight": args.consistency_weight,
                           "consistency_loss_type": args.loss_type,
                           "reference_views": args.reference_views}
    if args.session_steps is not None and args.session_steps < 1:
        parser.error("Session steps must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Learning rate must be positive and finite")
    try:
        learning_rate(1, args.lr, args.lr_schedule, args.max_steps, args.warmup_fraction)
    except ValueError as error:
        parser.error(str(error))
    schedule_config = {"schedule": args.lr_schedule, "peak_lr": args.lr,
                       "total_steps": args.max_steps, "warmup_fraction": args.warmup_fraction}
    if args.loss_type not in LOSS_TYPES:
        parser.error(f"Hessian loss must be one of {LOSS_TYPES}")
    loss_key = f"train_{args.loss_type}"
    mass_weighting = "ase_standard_atomic_masses_amu" if args.loss_type.startswith("mass_weighted_") else None
    if (min(args.batch_size, args.epochs, args.loader_open_files, args.prefetch_factor) < 1
            or args.workers < 0 or args.loader_cache_mib < 0
            or (args.max_hessian_elements is not None and args.max_hessian_elements < 1)):
        parser.error("Batch size, budget, and epochs must be positive; workers must be nonnegative")
    if args.batching == "equal" and args.max_hessian_elements is None:
        parser.error("Equal-size batching requires a Hessian budget")
    if args.report_samples < 0 or args.validation_every < 0 or any(value is not None and value < 1
                                      for value in (args.max_steps, args.validation_batches,
                                                    args.validation_samples, args.validation_batch_size,
                                                    args.validation_max_hessian_elements)):
        parser.error("Step and validation limits must be positive")
    if (not math.isfinite(args.validation_every_seconds) or args.validation_every_seconds < 0
            or (args.max_duration_seconds is not None and
                (not math.isfinite(args.max_duration_seconds) or args.max_duration_seconds <= 0))):
        parser.error("Duration must be positive and validation interval must be nonnegative and finite")
    if not 1 <= args.min_atoms <= args.max_atoms:
        parser.error("Invalid atom range")
    if args.session_duration_seconds is not None and (
            not math.isfinite(args.session_duration_seconds) or args.session_duration_seconds <= 0):
        parser.error("Session duration must be positive and finite")
    training = OrbMolDataset(args.train_index, training_only=not args.train_base, cache_mode=args.loader_cache_mode,
                             cache_bytes=args.loader_cache_mib << 20, max_open=args.loader_open_files)
    validation = OrbMolDataset(args.validation_index, training_only=not args.train_base, cache_mode=args.validation_cache_mode)
    if set(training.paths) & set(validation.paths) or set(training.sources) & set(validation.sources):
        parser.error("Training and validation must use separate sources and shard files")
    for dataset in (training, validation):
        selected = np.flatnonzero((dataset.natoms >= args.min_atoms) & (dataset.natoms <= args.max_atoms))
        if not len(selected):
            parser.error("The dataset has no shards in the configured atom range")
        counts = np.diff(dataset.ptr)[selected]
        dataset.paths = [dataset.paths[i] for i in selected]
        dataset.sources = [dataset.sources[i] for i in selected]
        dataset.natoms = dataset.natoms[selected]
        dataset.ptr = np.r_[0, np.cumsum(counts)]
    common = {"workers": args.workers, "batch_size": args.batch_size,
              "max_hessian_elements": args.max_hessian_elements, "seed": args.seed,
              "pin_memory": args.device.startswith("cuda")}
    common["prefetch_factor"] = args.prefetch_factor
    validation_common = dict(common,
                             batch_size=args.validation_batch_size or args.batch_size,
                             max_hessian_elements=args.validation_max_hessian_elements
                             or args.max_hessian_elements or 8_000_000)
    validation_loader = make_loader(validation, max_batches=args.validation_batches,
                                    max_samples=args.validation_samples,
                                    uniform_samples=args.validation_sampling == "uniform", **validation_common)
    train_options = {}
    batching_config = {"mode": args.batching}
    if args.batching == "balanced":
        args.output.mkdir(parents=True, exist_ok=True)
        sampler = BalancedBatchSampler(
            training, max_atoms=args.batch_max_atoms, batch_size=args.batch_size,
            max_hessian_elements=args.max_hessian_elements,
            window_shards=args.batch_window_shards, seed=args.seed,
            order=args.batch_order,
            cache_path=args.output / "batch_plan.npz")
        train_options = {"batch_sampler": sampler, "collate_fn": collate_packed_compact}
        batching_config.update(settings=sampler.settings, fingerprint=sampler.fingerprint,
                               batches_per_epoch=len(sampler))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(2)
    weights = {} if args.weights_path is None else {"weights_path": args.weights_path}
    model = HIPOrb.pretrained(args.device, hidden=args.hidden, cutoff=args.hessian_cutoff,
                              radial_features=args.radial_features,
                              radial_cutoff=args.radial_cutoff,
                              radial_bases=args.radial_bases,
                              pair_residual_layers=args.pair_residual_layers,
                              neighbor_pooling=args.neighbor_pooling,
                              extra_orb_round=args.extra_orb_round,
                              translation_projection=args.translation_projection,
                              context_rounds=args.context_rounds, mlp_hidden=args.mlp_hidden,
                              all_to_all=args.all_to_all, orb_initialization=args.orb_initialization,
                              orb_rounds=args.orb_rounds, orb_combine_backbone_edges=args.orb_combine_backbone_edges,
                              orb_feature_adapters=args.orb_feature_adapters,
                              radial_log_range=args.radial_log_range, shared_geometry=args.shared_geometry,
                              backbone_layer_mix=args.backbone_layer_mix, checkpoint_context=args.checkpoint_context,
                              readout_conditioning=args.readout_conditioning,
                              readout_conditioning_mode=args.readout_conditioning_mode,
                              readout_state_mode=args.readout_state_mode,
                              pair_state_conditioning=args.pair_state_conditioning,
                              nonlinear_pair_readout=args.nonlinear_pair_readout,
                              readout_envelope=args.readout_envelope,
                              structural_asr=args.structural_asr,
                              orb_message_graph=args.orb_message_graph, **weights)
    if args.train_base:
        if args.base_init == "random":
            from orb_models.forcefield.models.forcefield_heads import LinearReferenceEnergy
            reset_count = 0
            for module in model.base.modules():
                if isinstance(module, LinearReferenceEnergy):
                    continue
                if hasattr(module, "reset_parameters"):
                    try:
                        module.reset_parameters()
                        reset_count += 1
                    except ValueError:
                        for p in module.parameters(recurse=False):
                            if p.ndim >= 2:
                                torch.nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                            else:
                                torch.nn.init.zeros_(p)
                        reset_count += 1
            print(json.dumps({"event": "base_random_init", "modules_reset": reset_count}), flush=True)
        model.set_train_base(True)
    execution_config = configure_execution(model, args.execution_mode)
    model.head._radial_only_backward = args.radial_only_backward
    model.head._fused_pair_inputs = args.head_input_fusion in ("pairs", "both")
    model._compact_pair_loss = args.packed_loss_implementation == "pairs"
    execution_config.update(head_input_fusion=args.head_input_fusion,
                            checkpoint_context=args.checkpoint_context,
                            readout_conditioning=args.readout_conditioning,
                            readout_state_mode=args.readout_state_mode,
                            pair_state_conditioning=args.pair_state_conditioning,
                            nonlinear_pair_readout=args.nonlinear_pair_readout,
                            linear_input_alignment=args.linear_input_alignment,
                            fused_optimizer=args.fused_optimizer,
                            radial_only_backward=args.radial_only_backward,
                            packed_loss_implementation=args.packed_loss_implementation,
                            loader={"workers": args.workers, "prefetch_factor": args.prefetch_factor,
                                    "cache_mib": args.loader_cache_mib, "open_files": args.loader_open_files,
                                    "cache_mode": args.loader_cache_mode,
                                    "validation_cache_mode": args.validation_cache_mode})
    if args.train_base:
        param_groups = [
            {"params": list(model.head.parameters()), "lr": args.lr, "lr_scale": 1.0},
            {"params": [p for p in model.base.parameters() if p.requires_grad], "lr": base_lr,
             "lr_scale": base_lr / args.lr},
        ]
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=0,
                                      fused=args.fused_optimizer)
    else:
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=0,
                                      fused=args.fused_optimizer)
    scaler = None
    precision_context = nullcontext()
    if args.precision_policy != "float32":
        from hip_orb.mixed_precision import LinearPolicy, linear_precision
        overrides = {pattern: LinearPolicy(**settings)
                     for pattern, settings in args.precision_overrides.items()}
        precision_context = linear_precision(
            model, head=LinearPolicy("fp16_f32", fuse_silu=True, activation_dtype="fp16",
                                    input_alignment=args.linear_input_alignment,
                                    fused_input_cast=args.head_input_fusion in ("cast", "both")),
            backbone=LinearPolicy("fp16", include=("base.model.gnn_stacks.*._*mlp.mlp.NN-*",),
                                  activation_dtype="fp16"), overrides=overrides)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024)
        execution_config.update(head_precision="fp16-input-fp32-output-fused-silu",
                                backbone_precision="fp16-message-mlps-fp32-residuals",
                                precision_overrides=args.precision_overrides)
    skipped_updates = 0
    global_step = 0
    previous_elapsed, last_validation_elapsed = 0.0, 0.0
    best_validation_metric = float("inf")
    resume_epoch, epoch_batches = 0, 0
    history, validation_history, training_batch_sizes = [], [], []
    execution_history = []
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
        if saved["head_config"] != model.head.config or saved["orb_commit"] != ORB_COMMIT:
            raise ValueError("Checkpoint architecture or Orb base differs")
        if saved.get("loss_type", "mse") != args.loss_type:
            raise ValueError("Checkpoint Hessian loss differs from the configured loss")
        if saved.get("loss_scale", 1.0) != args.loss_scale:
            raise ValueError("Checkpoint loss multiplier differs")
        if saved.get("lr_schedule_config", schedule_config) != schedule_config:
            raise ValueError("Checkpoint learning rate schedule differs")
        if saved.get("augmentation_config", augmentation_config) != augmentation_config:
            raise ValueError("Checkpoint augmentation or consistency settings differ")
        saved_batching = saved.get("batching_config", {"mode": "equal"})
        if saved_batching != batching_config:
            s_cmp = {k: v for k, v in saved_batching.items() if k != "fingerprint"}
            c_cmp = {k: v for k, v in batching_config.items() if k != "fingerprint"}
            if s_cmp != c_cmp:
                raise ValueError("Checkpoint batch plan or batching settings differ")
        if saved.get("precision_policy", "float32") != args.precision_policy:
            raise ValueError("Checkpoint precision policy differs")
        if scaler is not None:
            scaler.load_state_dict(saved["grad_scaler"])
        skipped_updates = saved.get("skipped_updates", 0)
        model.head.load_state_dict(saved["head"])
        if args.train_base:
            if "base" not in saved:
                raise ValueError("Checkpoint missing base weights for --train-base resume")
            model.base.load_state_dict(saved["base"])
        if "optimizer" in saved:
            # Set the backend before loading, so AdamW places step counters correctly.
            for group in saved["optimizer"]["param_groups"]:
                group.update(fused=args.fused_optimizer, foreach=None)
            optimizer.load_state_dict(saved["optimizer"])
        global_step = saved.get("global_step", 0)
        previous_elapsed = saved.get("training_elapsed_s", 0.0)
        last_validation_elapsed = saved.get("last_validation_elapsed_s", 0.0)
        best_validation_metric = float(saved.get("best_validation_metric", float("inf")))
        resume_epoch = saved.get("epoch", 0)
        epoch_batches = saved.get("epoch_batches", 0)
        history = saved.get("train_loss", saved.get(loss_key, []))
        validation_history = saved.get("validation_history", [])
        training_batch_sizes = saved.get("training_batch_sizes", [])
        execution_history = saved.get("execution_history", [])
        if not execution_history and saved.get("execution_config"):
            execution_history = [{"global_step": global_step, "config": saved["execution_config"]}]
    elif args.init_weights:
        saved = torch.load(args.init_weights, map_location=args.device, weights_only=True)
        if saved["head_config"] != model.head.config or saved["orb_commit"] != ORB_COMMIT:
            raise ValueError("Init-weights architecture or Orb base differs")
        model.head.load_state_dict(saved["head"])
        if args.train_base and "base" in saved:
            model.base.load_state_dict(saved["base"])
        print(json.dumps({"event": "init_weights", "source": str(args.init_weights),
                          "source_step": int(saved.get("global_step", 0))}), flush=True)
    regularization_config = enforce_zero_regularization(model, optimizer)
    if not execution_history or execution_history[-1]["config"] != execution_config:
        execution_history.append({"global_step": global_step, "config": execution_config})
    train_loader = make_loader(training, max_batches=args.max_steps,
                               start_batch=epoch_batches, **common, **train_options)
    original_hash = state_hash(model.base)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    current_epoch = resume_epoch
    session_start_step = global_step

    def elapsed():
        return previous_elapsed + time.perf_counter() - started

    def total_limit_reached():
        return ((args.max_steps is not None and global_step >= args.max_steps)
                or (args.max_duration_seconds is not None
                    and elapsed() >= args.max_duration_seconds))

    def limit_reached():
        return (total_limit_reached() or (args.session_steps is not None
                and global_step - session_start_step >= args.session_steps)
                or (args.session_duration_seconds is not None
                and time.perf_counter() - started >= args.session_duration_seconds))

    def save_checkpoint():
        checkpoint = {"head": model.head.state_dict(), "head_config": model.head.config,
                      "regularization_config": regularization_config,
                      "batching_config": batching_config,
                      "augmentation_config": augmentation_config,
                      "optimizer": optimizer.state_dict(), "global_step": global_step,
                      "orb_commit": ORB_COMMIT, "orb_version": ORB_VERSION,
                      "precision": "float32-high" if scaler is None else "mixed-fp16-fp32",
                      "precision_policy": args.precision_policy,
                      "grad_scaler": None if scaler is None else scaler.state_dict(),
                      "skipped_updates": skipped_updates,
                      "execution_config": execution_config, "execution_history": execution_history,
                      "teacher": "orbmol_v2",
                      "lr_schedule_config": schedule_config,
                      "training_elapsed_s": elapsed(),
                      "last_validation_elapsed_s": last_validation_elapsed,
                      "selection_metric": args.selection_metric,
                      "best_validation_metric": best_validation_metric,
                      "epoch": current_epoch, "epoch_batches": epoch_batches,
                      "loss_type": args.loss_type, "loss_scale": args.loss_scale, "mass_weighting": mass_weighting,
                      "train_loss": history, loss_key: history,
                      "validation_history": validation_history,
                      "training_batch_sizes": training_batch_sizes}
        if args.train_base:
            checkpoint["base"] = model.base.state_dict()
            checkpoint["train_base"] = True
            checkpoint["train_base_config"] = train_base_config
        temporary = args.output / "head.tmp.pt"
        torch.save(checkpoint, temporary)
        temporary.replace(args.output / "head.pt")

    final = None
    precision_stack = ExitStack()
    try:
        precision_stats = precision_stack.enter_context(precision_context)
        print(json.dumps({"event": "training_started", "global_step": global_step,
                          "regularization_config": regularization_config,
                          "head_config": model.head.config,
                          "execution_config": execution_config,
                          "batching_config": batching_config,
                          "elapsed_s": previous_elapsed, "batch_size": args.batch_size,
                          "loss_type": args.loss_type,
                          "precision_policy": args.precision_policy,
                          "precision_layers": precision_stats,
                          "max_steps": args.max_steps, "lr_schedule_config": schedule_config,
                          "validation_batch_size": validation_common["batch_size"]}), flush=True)
        for epoch in range(resume_epoch, args.epochs):
            current_epoch = epoch
            if epoch != resume_epoch:
                epoch_batches = 0
            train_loader.batch_sampler.set_epoch(epoch)
            loss_sum, samples = 0.0, 0
            model.train()
            timing = {"loader_s": 0.0, "update_s": 0.0, "samples": 0, "updates": 0}
            window_started = time.perf_counter()
            for batch in timed_batches(train_loader, timing):
                if limit_reached():
                    break
                update_lr = learning_rate(global_step + 1, args.lr, args.lr_schedule,
                                          args.max_steps, args.warmup_fraction)
                for group in optimizer.param_groups:
                    group["lr"] = update_lr * group.get("lr_scale", 1.0)
                update_started = time.perf_counter()
                scale_before = None if scaler is None else scaler.get_scale()
                loss_terms = None
                if args.batching == "balanced":
                    try:
                        if args.train_base:
                            loss, size, loss_terms = packed_update(
                                model, optimizer, batch, args.device, args.seed + epoch,
                                loss_type=args.loss_type, scaler=scaler, loss_scale=args.loss_scale,
                                energy_loss_weight=args.energy_loss_weight,
                                forces_loss_weight=args.forces_loss_weight,
                                hessian_loss_weight=args.hessian_loss_weight,
                                rotational_grad_weight=args.rotational_grad_weight,
                                base_loss_mode=args.base_loss_mode,
                                return_terms=True)
                        else:
                            loss, size = packed_update(model, optimizer, batch, args.device,
                                                       args.seed + epoch, loss_type=args.loss_type, scaler=scaler,
                                                       loss_scale=args.loss_scale)
                    except FloatingPointError:
                        save_checkpoint()
                        torch.save({"batch": batch, "seed": args.seed + epoch,
                                    "global_step": global_step}, args.output / "nonfinite_batch.pt")
                        raise
                else:
                    loss, size = train_update(model, optimizer, batch, args.device, args.seed + epoch,
                                          loss_type=args.loss_type,
                                          translation_scale=args.translation_scale,
                                          consistency_weight=args.consistency_weight,
                                          consistency_seed=args.seed + 1_000_003 + global_step,
                                          rotation_sampling=args.rotation_sampling,
                                          reference_views=args.reference_views)
                timing["update_s"] += time.perf_counter() - update_started
                timing["updates"] += 1
                timing["samples"] += size
                loss_sum += loss * size
                samples += size
                epoch_batches += 1
                if scaler is not None and scaler.get_scale() < scale_before:
                    skipped_updates += 1
                    print(json.dumps({"event": "optimizer_update_skipped", "global_step": global_step,
                                      "grad_scale": scaler.get_scale(), "skipped_updates": skipped_updates}), flush=True)
                    continue
                global_step += 1
                # Keep bounded diagnostics, not a list proportional to a long run.
                if len(training_batch_sizes) < 1024:
                    training_batch_sizes.append(size)
                now = elapsed()
                if global_step == 1 or global_step % 1000 == 0:
                    # Include CUDA completion waits and loop work outside packed_update.
                    measured_s = max(time.perf_counter() - window_started, 1e-12)
                    log_row = {"global_step": global_step, "elapsed_s": now,
                               loss_key: loss, "batch_size": size, "lr": update_lr,
                               "loader_wait_percent": 100 * timing["loader_s"] / measured_s,
                               "geometries_per_second": timing["samples"] / measured_s,
                               "updates_per_second": timing["updates"] / measured_s,
                               "window_mean_batch_size": timing["samples"] / timing["updates"]}
                    if loss_terms is not None:
                        log_row.update(loss_terms)
                        log_row["base_lr"] = update_lr * (base_lr / args.lr)
                    if args.device.startswith("cuda"):
                        log_row["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                    print(json.dumps(log_row), flush=True)
                    timing.update(loader_s=0.0, update_s=0.0, samples=0, updates=0)
                    window_started = time.perf_counter()
                if not total_limit_reached() and (not limit_reached() or args.session_steps is not None) and (
                    (args.validation_every and global_step % args.validation_every == 0)
                    or (args.validation_every_seconds
                        and now - last_validation_elapsed >= args.validation_every_seconds)
                ):
                    last_validation_elapsed = now
                    save_checkpoint()
                    final = validate(model, validation_loader, args.device, args.report_samples)
                    cur_sel = final["validation"].get(args.selection_metric)
                    is_best = (cur_sel is not None and math.isfinite(cur_sel) and cur_sel < best_validation_metric)
                    if is_best:
                        best_validation_metric = float(cur_sel)
                    validation_history.append({"global_step": global_step,
                                               "elapsed_s": now,
                                               "validation_samples": final["validation_samples"],
                                               **final["validation"]})
                    print(json.dumps({"global_step": global_step, "selection_metric": args.selection_metric,
                                      "validation": final["validation"]}), flush=True)
                    model.train()
                    save_checkpoint()
                    if is_best:
                        tmp_best = args.output / "head_best.tmp.pt"
                        tmp_best.write_bytes((args.output / "head.pt").read_bytes())
                        tmp_best.replace(args.output / "head_best.pt")
                if limit_reached():
                    break
            if samples:
                history.append(loss_sum / samples)
                print(json.dumps({"epoch": epoch + 1, "global_step": global_step,
                                  loss_key: history[-1], "training_samples": samples}), flush=True)
            if limit_reached():
                break
            current_epoch, epoch_batches = epoch + 1, 0
        # Always exercise final validation, even if a periodic check just ran.
        training_elapsed_s = elapsed()
        session_paused = limit_reached() and not total_limit_reached()
        save_checkpoint()
        final = ({"validation": {}, "validation_samples": 0} if session_paused else
                 validate(model, validation_loader, args.device, args.report_samples))
        unchanged = original_hash == state_hash(model.base)
        if not args.train_base and not unchanged:
            raise RuntimeError("Frozen Orb state changed")
        saved = torch.load(args.output / "head.pt", map_location="cpu", weights_only=True)
        report = {"runner": "hip_orb.train", "loader": "OrbMolDataset",
                  "regularization_config": regularization_config,
                  "batching_config": batching_config,
                  "execution_config": execution_config,
                  "execution_history": execution_history,
                  "augmentation_config": augmentation_config,
                  "atom_range": [args.min_atoms, args.max_atoms],
                  "precision_policy": args.precision_policy, "skipped_updates": skipped_updates,
                  "global_step": global_step, "batch_size": args.batch_size,
                  "validation_batch_size": validation_common["batch_size"],
                  "validation_sample_limit": args.validation_samples,
                  "validation_sampling": args.validation_sampling,
                  "primary_metric": args.selection_metric,
                  "best_validation_metric": (best_validation_metric if math.isfinite(best_validation_metric) else None),
                  "max_duration_seconds": args.max_duration_seconds,
                  "max_steps": args.max_steps, "validation_every": args.validation_every,
                  "lr_schedule_config": schedule_config,
                  "validation_every_seconds": args.validation_every_seconds,
                  "training_elapsed_s": training_elapsed_s,
                  "training_batch_sizes": training_batch_sizes,
                  "loss_type": args.loss_type, "loss_scale": args.loss_scale, "mass_weighting": mass_weighting,
                  "train_loss": history, loss_key: history,
                  "validation_history": validation_history, **final,
                  "train_base": args.train_base, "train_base_config": train_base_config,
                  "frozen_state_unchanged": unchanged, "separate_validation_set": True,
                  "final_validation_completed": not session_paused,
                  "training_complete": not session_paused,
                  "checkpoint_readable": bool(saved["head"]),
                  "orb_commit": ORB_COMMIT, "elapsed_s": elapsed(),
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated()
                  if args.device.startswith("cuda") else None}
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({key: report[key] for key in ("global_step", "validation", "validation_samples",
                         "final_validation_completed", "checkpoint_readable")}), flush=True)
    finally:
        precision_stack.close()
        for loader, dataset in ((train_loader, training), (validation_loader, validation)):
            if getattr(loader, "_iterator", None) is not None:
                loader._iterator._shutdown_workers()
            dataset.close()


if __name__ == "__main__":
    main()
