import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("n,b,contiguous", [(1, 2, True), (16, 64, False), (350, 2, True)])
def test_block_rotation_fp32_against_double(n, b, contiguous):
    from hip_orb.metrics import rotate_hessians

    h = torch.randn(b, 3 * n, 3 * n, device="cuda")
    r = torch.linalg.qr(torch.randn(3, 3, device="cuda")).Q
    if contiguous:
        r = r.contiguous()
    transform = torch.kron(
        torch.eye(n, device="cuda", dtype=torch.float64), r.double().contiguous()
    )
    reference = transform @ h.double() @ transform.T
    actual = rotate_hessians(h, r)
    torch.testing.assert_close(actual.double(), reference, rtol=2e-5, atol=2e-6)


def test_batched_metrics_match_scalar_and_strict_projections():
    from hip_orb.metrics import batched_hessian_metrics, hessian_metrics

    torch.manual_seed(62)
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for n in [2, 4, 16, 40]:
            p = torch.randn(4, 3 * n, 3 * n, device="cuda")
            p = p + p.transpose(-1, -2)
            t = torch.randn_like(p)
            t = t + t.transpose(-1, -2)
            x = torch.randn(4, n, 3, device="cuda")
            m = torch.rand(4, n, device="cuda") + 1
            actual = batched_hessian_metrics(p, t, x, m)
            torch.set_float32_matmul_precision("highest")
            for i, row in enumerate(actual):
                expected = hessian_metrics(p[i], t[i], x[i], m[i])
                for key in row:
                    assert row[key] == pytest.approx(expected[key], rel=1e-5, abs=1e-5), key
            torch.set_float32_matmul_precision("high")
    finally:
        torch.set_float32_matmul_precision(old)


@pytest.mark.parametrize("width", [3, 96])
def test_rotation_forward_and_adjoint_ignore_tf32(width):
    from hip_orb.losses import rotate_hessian

    torch.manual_seed(61)
    h = torch.randn(8, width, width, device="cuda", requires_grad=True)
    r = torch.linalg.qr(torch.randn(3, 3, device="cuda")).Q
    g = torch.randn_like(h).transpose(-1, -2)
    transform = torch.kron(torch.eye(width // 3, device="cuda").double(), r.double().contiguous())
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        out = rotate_hessian(h, r)
        grad, = torch.autograd.grad(out, h, g)
        torch.testing.assert_close(out, (transform @ h.double() @ transform.T).float(), atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(grad, (transform.T @ g.double() @ transform).float(), atol=2e-6, rtol=2e-6)
    finally:
        torch.set_float32_matmul_precision(old)
