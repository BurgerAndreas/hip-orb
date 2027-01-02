"""Packed molecular batch collation, Haar-uniform SO(3) augmentation, and Orb graph construction."""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache

import numpy as np
import torch
from ase import Atoms
from torch.nn import functional as F

from hip_orb.block_layout import layout
from hip_orb.graphs import canonical_message_graph, hessian_pair_topology, refresh_message_vectors
from hip_orb.training.data import collate_samples

def packed_indices(sizes):
    """Prepare geometry-only indices on CPU; loader workers can do this once per batch."""
    indices = {
        k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in layout(sizes, "cpu").items()
    }
    order, upper, row, col, owners, weights, dense_a, dense_b = ([] for _ in range(8))
    transpose_blocks = []
    atom_offset = dense_offset = upper_offset = 0
    for b, n in enumerate(sizes):
        d = 3 * n
        order.append(
            torch.arange(d * d).reshape(n, 3, n, 3).permute(0, 2, 1, 3).reshape(-1) + dense_offset
        )
        a, c = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        transpose_blocks.append((c * n + a).reshape(-1) + dense_offset // 9)
        row.append(a.reshape(-1) + atom_offset)
        col.append(c.reshape(-1) + atom_offset)
        owners.append(torch.full((n * n,), b, dtype=torch.long))
        weights.append(torch.full((n * n,), 1.0 / (len(sizes) * n * n)))
        xyz = torch.arange(3)
        r = (3 * a[..., None, None] + xyz[None, None, :, None]).expand(n, n, 3, 3)
        c = (3 * c[..., None, None] + xyz[None, None, None, :]).expand(n, n, 3, 3)
        lo, hi = torch.minimum(r, c), torch.maximum(r, c)
        upper.append((lo * d - lo * (lo - 1) // 2 + hi - lo + upper_offset).reshape(-1))
        ids = torch.arange(n)
        da, db = torch.meshgrid(ids, ids, indexing="ij")
        keep = da != db
        dense_a.append(da[keep] + atom_offset)
        dense_b.append(db[keep] + atom_offset)
        atom_offset += n
        dense_offset += d * d
        upper_offset += d * (d + 1) // 2
    indices.update(
        block_order=torch.cat(order),
        transpose_blocks=torch.cat(transpose_blocks),
        upper_ids=torch.cat(upper),
        block_row=torch.cat(row),
        block_col=torch.cat(col),
        block_owner=torch.cat(owners),
        block_weight=torch.cat(weights),
        dense_a=torch.cat(dense_a),
        dense_b=torch.cat(dense_b),
    )
    return indices


def collate_packed(samples, *, indices=True):
    sizes = tuple(len(s["coords"]) for s in samples)
    concat_keys = ("coords", "atomic_numbers", "hessian_upper")
    if samples and "forces" in samples[0]:
        concat_keys = concat_keys + ("forces",)
    stack_keys = ("charge", "spin", "omol_index")
    if samples and "energy" in samples[0]:
        stack_keys = stack_keys + ("energy",)
    result = {
        key: torch.from_numpy(np.concatenate([np.asarray(s[key]) for s in samples]))
        for key in concat_keys
    }
    result.update(
        {
            key: torch.from_numpy(np.stack([s[key] for s in samples]))
            for key in stack_keys
        }
    )
    result["sizes"] = torch.tensor(sizes)
    if indices:
        result["indices"] = packed_indices(sizes)
    return result


def prepare_packed(batch, seed=7):
    identity = hashlib.sha256(batch["omol_index"].numpy().tobytes() + str(seed).encode()).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(identity[:8], "little") % (2**63 - 1))
    rotation, triangular = torch.linalg.qr(torch.randn(3, 3, generator=generator))
    rotation *= torch.where(triangular.diagonal() < 0, -1.0, 1.0)[None, :]
    rotation[:, 0] *= torch.linalg.det(rotation)
    return dict(
        batch,
        rotation=rotation,
        rotated_coords=torch.from_numpy(batch["coords"].numpy() @ rotation.numpy().T),
    )


def packed_graph(batch, adapter, device):
    """Use Orb's native neighbor list with arbitrary per-geometry atom offsets."""
    from orb_models.common.atoms import graph_featurization as gf
    from orb_models.common.atoms.batch.graph_batch import AtomGraphs

    cpu_sizes = batch["sizes"]
    sizes_tuple = tuple(cpu_sizes.tolist())
    b, total = len(sizes_tuple), sum(sizes_tuple)
    if b == 1:
        from ase import Atoms

        atoms = Atoms(
            numbers=batch["atomic_numbers"].numpy(), positions=batch["rotated_coords"].numpy()
        )
        atoms.info.update(charge=int(batch["charge"][0]), spin=int(batch["spin"][0]))
        graph = adapter.from_ase_atoms_list([atoms], device=device)
        graph._hip_known_molecular = True
        return refresh_message_vectors(canonical_message_graph(graph))
    positions = batch["rotated_coords"].to(device=device, dtype=torch.float32, non_blocking=True)
    sizes = cpu_sizes.to(device=device, non_blocking=True)
    owners = torch.arange(b, device=device).repeat_interleave(sizes, output_size=total)
    cells = torch.zeros(b, 3, 3, device=device)
    pbc = torch.zeros(b, 3, dtype=torch.bool, device=device)
    pointers = F.pad(cpu_sizes.cumsum(0).int(), (1, 0)).to(device=device, non_blocking=True)
    radius = float(adapter.radius)
    matrix, counts, shifts = gf._compute_neighbor_list_with_fallback(
        positions=positions.contiguous(),
        cell=cells,
        pbc=pbc,
        cutoff=radius,
        batch_ptr=pointers,
        fill_value=-1,
    )
    maximum = int(adapter.max_num_neighbors)
    if max(sizes_tuple) - 1 > maximum:
        matrix, counts, shifts = gf.select_k_neighbors_from_alchemi_neighbor_matrix(
            positions,
            cells[owners],
            matrix,
            counts,
            shifts,
            max_number_neighbors=maximum,
            fill_value=-1,
        )
    edges, edge_ptr, unit_shifts = gf.get_neighbor_list_from_neighbor_matrix(
        matrix, num_neighbors=counts, neighbor_shift_matrix=shifts, fill_value=-1
    )
    degrees = edge_ptr[1:] - edge_ptr[:-1]
    edge_counts = torch.zeros(b, device=device, dtype=degrees.dtype).index_add_(0, owners, degrees)
    numbers = batch["atomic_numbers"].to(device=device, dtype=torch.long)
    atom_ids = torch.arange(total, device=device) - pointers.long()[owners]
    graph = AtomGraphs(
        senders=edges[0].long(),
        receivers=edges[1].long(),
        n_node=cpu_sizes,
        n_edge=edge_counts,
        node_features={
            "positions": positions,
            "atomic_numbers": numbers,
            "atomic_numbers_embedding": F.one_hot(numbers, num_classes=118).float(),
            "atom_identity": atom_ids,
        },
        edge_features={
            "vectors": positions[edges[1].long()] - positions[edges[0].long()],
            "unit_shifts": unit_shifts.to(dtype=positions.dtype),
        },
        system_features={
            "cell": cells,
            "pbc": pbc,
            "total_charge": batch["charge"].to(device=device, dtype=torch.float32, non_blocking=True),
            "spin_multiplicity": batch["spin"].to(device=device, dtype=torch.float32, non_blocking=True),
        },
        node_targets={},
        edge_targets={},
        system_targets={},
        system_id=None,
        fix_atoms=None,
        tags=torch.zeros(total, device=device),
        radius=adapter.radius,
        max_num_neighbors=torch.full_like(sizes, maximum),
    )
    graph.n_node, graph.node_batch_index = sizes, owners
    graph._hip_known_molecular = True
    return refresh_message_vectors(canonical_message_graph(graph))


def _segmented_projection(blocks, indices, sizes):
    row, col, owner = (indices[k] for k in ("block_row", "block_col", "block_owner"))
    node_owner = indices["node_owner"]
    n = sizes.to(blocks.device)
    lengths = n[node_owner]


@lru_cache(maxsize=8)
def atomic_mass_table(device):
    from ase.data import atomic_masses

    return torch.tensor(atomic_masses.copy(), dtype=torch.float32, device=device)


def collate_packed_compact(samples):
    """Transfer coordinates, labels, and small size metadata; build indices on device."""
    return collate_packed(samples, indices=False)

    pair_offsets = F.pad(counts.cumsum(0), (1, 0))
    upper_offsets = F.pad(((3 * sizes) * (3 * sizes + 1) // 2).cumsum(0), (1, 0))
    t = torch.arange(total_pairs, device=device) - pair_offsets[pair_owner]
    n = sizes[pair_owner]
    a = n - 2 - torch.floor((torch.sqrt((4 * n * (n - 1) - 8 * t - 7).double()) - 1) / 2).long()
    b = t - a * (2 * n - a - 1) // 2 + a + 1
    xyz = torch.arange(3, device=device)
    row, col = 3 * a[:, None, None] + xyz[None, :, None], 3 * b[:, None, None] + xyz[None, None, :]
    d = 3 * n[:, None, None]
    pair_upper = upper_offsets[pair_owner, None, None] + row * d - row * (row - 1) // 2 + col - row
    node = torch.arange(total_nodes, device=device) - offsets[node_owner]
    row, col = 3 * node[:, None, None] + xyz[None, :, None], 3 * node[:, None, None] + xyz[None, None, :]
    lo, hi = torch.minimum(row, col), torch.maximum(row, col)
    d = 3 * sizes[node_owner, None, None]
    diag_upper = upper_offsets[node_owner, None, None] + lo * d - lo * (lo - 1) // 2 + hi - lo
    return {
        "i": a + offsets[pair_owner],
        "j": b + offsets[pair_owner],
        "node_owner": node_owner,
        "pair_upper": pair_upper,
        "diag_upper": diag_upper,
        "pair_weight": 2.0 / (len(values) * n.float().square()),
        "diag_weight": 1.0 / (len(values) * sizes[node_owner].float().square()),
        "sizes_gpu": sizes,
    }


@lru_cache(maxsize=32)
def compact_indices(values, device):
    return build_compact_indices(values, device)


class PreppedPackedCollator:
    """DataLoader worker collator that rotates coordinates and builds compact indices off the GPU thread."""

    def __init__(self, seed: int = 7):
        self.seed = int(seed)
        self._counter = 0

    def __call__(self, samples):
        self._counter += 1
        batch = collate_packed(samples, indices=False)
        worker_info = torch.utils.data.get_worker_info()
        wid = worker_info.id if worker_info is not None else 0
        rot_seed = self.seed * 10_000_000 + wid * 1_000_003 + self._counter
        batch = prepare_packed(batch, seed=rot_seed)
        sizes_tuple = tuple(int(x) for x in batch["sizes"].tolist())
        batch["compact_indices"] = build_compact_indices(sizes_tuple, "cpu")
        return batch


def compact_loss(blocks, diagonal, upper, rotation, indices, loss_type="block_rmse", masses=None):
    """Weight symmetric off-diagonal blocks twice and diagonal blocks once."""
    def terms(prediction, ids, weights, mass_weights=None):
        target = rotate_hessians(upper[ids], rotation)
        error = prediction - target

def prepare_batch(batch, seed=0, adapter=None, translation_scale=0.0,
                  rotation_sampling="uniform", include_molecules=True):
    if rotation_sampling not in ("uniform", "legacy"):
        raise ValueError("Rotation sampling must be uniform or legacy")
    if not math.isfinite(translation_scale) or translation_scale < 0:
        raise ValueError("Translation scale must be finite and nonnegative")
    # Local RNG makes augmentation independent of worker count and scheduling.
    identities = batch["omol_index"].numpy().tobytes() if "omol_index" in batch else batch["coords"].numpy().tobytes()
    identity = hashlib.sha256(identities + str(seed).encode()).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(identity[:8], "little") % (2**63 - 1))
    rotation, triangular = torch.linalg.qr(torch.randn(3, 3, generator=generator))
    # QR chooses column signs. Correct them before restricting Haar O(3) to SO(3).
    if rotation_sampling == "uniform":
        signs = torch.where(triangular.diagonal() < 0, -1.0, 1.0)
        rotation *= signs[None, :]
    rotation[:, 0] *= torch.linalg.det(rotation)
    positions = batch["coords"].numpy() @ rotation.numpy().T
    translation = torch.zeros(len(positions), 1, 3)
    if translation_scale:
        translation.uniform_(-translation_scale, translation_scale, generator=generator)
        positions = positions + translation.numpy()
    if not include_molecules:
        if adapter is not None:
            raise ValueError("CPU graph preparation requires ASE molecules")
        result = dict(batch, rotation=rotation, translation=translation,
                      rotated_coords=torch.from_numpy(positions))
        result.pop("molecules", None)
        return result
    molecules = []
    for i, coords in enumerate(positions):
        atoms = Atoms(numbers=batch["atomic_numbers"][i].numpy(), positions=coords)
        atoms.info.update(charge=int(batch["charge"][i]), spin=int(batch["spin"][i]))
        molecules.append(atoms)
    result = dict(batch, rotation=rotation, translation=translation, molecules=molecules)
    if adapter is not None:
        graph = canonical_message_graph(adapter.from_ase_atoms_list(molecules, device="cpu", edge_method="knn_scipy"))
        result["prepared_pairs"] = hessian_pair_topology(graph.senders, graph.receivers, graph.n_node.tolist())
        result["prepared_graph"] = graph
    return result


class PreparedCollator:
    """Contains only a CPU adapter, never the model or CUDA tensors."""
    def __init__(self, seed=0, adapter=None, translation_scale=0.0,
                 rotation_sampling="uniform"):
        self.seed, self.adapter = seed, adapter
        self.translation_scale = translation_scale
        self.rotation_sampling = rotation_sampling

    def __call__(self, samples):
        return prepare_batch(collate_samples(samples), self.seed, self.adapter,
                             translation_scale=self.translation_scale,
                             rotation_sampling=self.rotation_sampling)
