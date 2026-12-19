"""Optional force-consistent projection for dense molecular HIP Hessians.

Enforce translation invariance and H (omega x x) = -omega x F using a
weighted minimum-change update. The six-dimensional dual system per atom
uses preconditioned CG, followed by an exact symmetric residual correction.
This is a fixed-geometry identity, not full rotation equivariance.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn


def _basis(x, f, z):
    mask = (z > 0).unsqueeze(-1)
    eye = torch.eye(3, device=x.device, dtype=x.dtype)

    def rot(t):
        t = (t - (t * mask).sum(1, True) / mask.sum(1, True)) * mask
        return torch.linalg.cross(eye[None, None], t[:, :, None, :]).mT

    tr = mask[..., None] * eye
    a = torch.cat((tr, rot(x)), -1).flatten(1, 2)
    b = torch.cat((torch.zeros_like(tr), -rot(f)), -1).flatten(1, 2)
    u, d, vt = torch.linalg.svd(a, full_matrices=False)
    keep = d > d[:, :1] * 1e-7
    q = u * keep[:, None]
    y = (b @ vt.mT) * (keep / d.clamp_min(1e-10))[:, None]
    t = q.mT @ y
    return q, y - q @ ((t - t.mT) * 0.5)


def _weights(x, z, table):
    g = (z == 1).long()
    d = torch.linalg.vector_norm(x[:, :, None] - x[:, None], dim=-1)
    v = (4 * d + 0.5).clamp(1, 31)
    i = v.long().clamp_max(30)
    a = v - i
    a = a.square() * (3 - 2 * a)
    ix = 32 * (g[:, :, None] + g[:, None])
    t = table.log()
    w = torch.where(d == 0, t[ix], torch.lerp(t[ix + i], t[ix + i + 1], a)).exp() / table[0]
    return w, d


def _solve(h, q, y, w, steps=6):
    B, N = w.shape[:2]
    s = (h + h.mT) * 0.5
    k = q.shape[-1]
    atom = q.reshape(B, N, 3, k)
    gram = (w @ (atom.mT @ atom).flatten(2)).reshape(B, N, k, k)
    # Zero singular directions of a linear molecule have already been masked.
    ridge = gram.diagonal(dim1=-2, dim2=-1).amax(-1, keepdim=True) * torch.finfo(q.dtype).eps
    inactive = (q.square().sum(1) < 0.5).to(q.dtype)
    inv = torch.linalg.inv_ex(gram + torch.diag_embed(inactive[:, None, :] + ridge))[0]

    def pre(r):
        return (r.reshape(B, N, 3, k) @ inv).reshape_as(r)

    def apply(p):
        c = p @ q.mT
        return ((c + c.mT).reshape(B, N, 3, N, 3) * w[:, :, None, :, None]).reshape_as(s)

    def dot(left, right):
        return (left * right).sum((1, 2), keepdim=True)

    r = y - s @ q
    p = pre(r)
    rr = dot(r, p)
    sol = torch.zeros_like(p)
    for _ in range(steps):
        v = apply(p) @ q
        den = dot(p, v)
        alpha = torch.where(den > 1e-18, rr / den.clamp_min(1e-18), 0.0)
        sol = sol + alpha * p
        r = r - alpha * v
        g = pre(r)
        nxt = dot(r, g)
        p = g + (nxt / rr.clamp_min(1e-18)) * p
        rr = nxt
    mat = s + apply(sol)
    e = y - mat @ q
    m = e @ q.mT
    out = mat + m + m.mT - q @ (q.mT @ e) @ q.mT
    return 0.5 * (out + out.mT)


class _Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h, z, f, d, w):
        B, N = z.shape

        def add(t):
            return t[:, None] + t[:, :, None]

        mag = h.reshape(B, N, 3, N, 3).square().sum((2, 4)).sqrt().log1p()
        u = z.float().log1p()
        feat = torch.stack(
            [
                d * 0.25,
                (-d).exp(),
                (d == 0).float(),
                add((z == 1).float()),
                add(u),
                (u[:, None] - u[:, :, None]).abs(),
                mag,
                add(mag.diagonal(dim1=1, dim2=2)),
                add(f.norm(dim=-1).log1p()),
                w.log() * 0.2,
            ],
            -1,
        )
        return w * torch.exp(3 * torch.tanh(self.net(feat).squeeze(-1)))


class RigidProjection(nn.Module):
    """Project a single molecule or a batch of equal-sized molecules.

    Construct once with from_files and move to the device of the inputs.
    The empirical table and learned gate are specific to the head family.
    Without a gate, the table alone sets the block variances.
    """

    def __init__(self, table, gate_state=None, *, steps=6):
        super().__init__()
        table = torch.as_tensor(table, dtype=torch.float64)
        if table.shape != (96,) or not torch.isfinite(table).all() or (table <= 0).any():
            raise ValueError("Expected 96 positive finite block variances")
        if not isinstance(steps, int) or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        self.steps = steps
        self.register_buffer("table", table.clone())
        self.gate = None
        if gate_state is not None:
            self.gate = _Gate().eval().requires_grad_(False)
            self.gate.load_state_dict(gate_state)

    @classmethod
    def from_files(cls, table_path, gate_path=None, *, steps=6):
        table = np.load(Path(table_path), allow_pickle=False)
        gate = (
            None
            if gate_path is None
            else torch.load(Path(gate_path), map_location="cpu", weights_only=True)
        )
        return cls(table, gate, steps=steps)

    def forward(self, hessian, positions, forces, atomic_numbers):
        """Return [3N,3N] or [B,3N,3N] in eV/Å², using Å and eV/Å.

        Supply the conservative force at the same positions. No periodic
        boundaries or padding. Gradients propagate through the Hessian only.
        FP64 inputs select a double precision solve, otherwise FP32 is used.
        """
        single = hessian.ndim == 2
        if single:
            hessian, positions, forces, atomic_numbers = (
                t.unsqueeze(0) for t in (hessian, positions, forces, atomic_numbers)
            )
        if positions.ndim != 3 or positions.shape[-1] != 3 or positions.shape[1] == 0:
            raise ValueError("Expected nonempty Cartesian coordinates")
        batch, n = positions.shape[:2]
        if (
            hessian.shape != (batch, 3 * n, 3 * n)
            or forces.shape != positions.shape
            or atomic_numbers.shape != (batch, n)
        ):
            raise ValueError("Incompatible molecular tensor shapes")
        dtype = torch.float64 if hessian.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=hessian.device.type, enabled=False):
            with torch.no_grad():
                x = positions.double()
                q, y = _basis(x, forces.double(), atomic_numbers)
                w, d = _weights(x, atomic_numbers, self.table.double())
                if self.gate is not None:
                    w = self.gate(
                        hessian.float(), atomic_numbers, forces.float(), d.float(), w.float()
                    )
            result = _solve(hessian.to(dtype), q.to(dtype), y.to(dtype), w.to(dtype), self.steps)
        return result[0] if single else result
