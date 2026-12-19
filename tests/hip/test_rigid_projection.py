import pytest
import torch

from hip_orb.rigid_projection import RigidProjection


@pytest.mark.parametrize("n", [1, 2, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rigid_response(n, dtype):
    rng = torch.Generator().manual_seed(7)
    x = torch.randn(2, n, 3, dtype=dtype, generator=rng)
    f = -(x - x.mean(1, keepdim=True))
    z = torch.ones(2, n, dtype=torch.long)
    h = torch.randn(2, 3 * n, 3 * n, dtype=dtype, generator=rng, requires_grad=True)
    project = RigidProjection(torch.linspace(0.01, 1, 96))
    y = project(h, x, f, z)
    tol = 2e-5 if dtype == torch.float32 else 1e-10
    assert torch.equal(y, y.mT)
    axes = torch.eye(3, dtype=dtype)[None, None]

    def rotations(v):
        return torch.linalg.cross(axes, v[:, :, None, :]).mT.flatten(1, 2)

    torch.testing.assert_close(y @ rotations(x), -rotations(f), atol=tol, rtol=tol)
    torch.testing.assert_close(
        y @ axes.expand(2, n, 3, 3).flatten(1, 2),
        torch.zeros_like(rotations(f)),
        atol=tol,
        rtol=tol,
    )
    torch.testing.assert_close(project(y[0], x[0], f[0], z[0]), y[0], atol=tol, rtol=tol)
    y.square().sum().backward()
    assert h.grad.isfinite().all()


def test_projection_covariance():
    rng = torch.Generator().manual_seed(33)
    x, f = torch.randn(2, 6, 3, dtype=torch.double, generator=rng)
    z = torch.tensor([6, 1, 1, 8, 7, 1])
    h = torch.randn(18, 18, dtype=torch.double, generator=rng)
    r = torch.linalg.qr(torch.randn(3, 3, dtype=torch.double, generator=rng)).Q.contiguous()
    transform = torch.kron(torch.eye(6, dtype=r.dtype), r)
    project = RigidProjection(torch.linspace(0.01, 1, 96))
    result = project(transform @ h @ transform.T, x @ r.T + 3, f @ r.T, z)
    torch.testing.assert_close(
        result, transform @ project(h, x, f, z) @ transform.T, atol=1e-9, rtol=1e-9
    )
