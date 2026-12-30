"""Finite differences on the terrain-following tile grid (physics/grid_ops.py) against analytic fields."""
import torch

from wrf_pinn.config.physics import PhysicsConfig
from wrf_pinn.physics.grid_ops import TileGrid, interior_mask

ZT = 4036.45
ZSTAR = torch.tensor(PhysicsConfig().sgs_reference_z)[:51]


def _hilly(n=1):
    x = torch.arange(32, dtype=torch.float64) * PhysicsConfig().sgs_dx
    X, Y = torch.meshgrid(x, x, indexing="ij")
    return (200.0 + 30.0 * torch.sin(X / 500.0) + 20.0 * torch.cos(Y / 670.0))[None].expand(n, -1, -1), X, Y


def test_height_has_unit_vertical_and_zero_horizontal_derivative():
    """f = z (physical height): df/dz = 1 and df/dx = df/dy = 0, also over sloped ground."""
    H, _, _ = _hilly()
    g = TileGrid(H, ZSTAR, ZT)
    f = g.altitude.clone()
    assert torch.allclose(g.ddz(f), torch.ones_like(f), atol=1e-4)
    assert g.ddx(f).abs().max() < 1e-3 and g.ddy(f).abs().max() < 1e-3


def test_analytic_field_on_sloped_terrain():
    """Smooth f(x, y, z): second-order differences within 1% of the exact derivatives inside the tile."""
    H, X, Y = _hilly()
    g = TileGrid(H, ZSTAR, ZT)
    z = g.altitude[0].double()
    X, Y = X[..., None].expand_as(z), Y[..., None].expand_as(z)
    s, c, ez = torch.sin(X / 400), torch.cos(Y / 300), torch.exp(-z / 800)
    f = (s * c * ez + 1e-6 * z ** 2)[None].float()
    exact = (torch.cos(X / 400) / 400 * c * ez, -s * torch.sin(Y / 300) / 300 * ez, -s * c * ez / 800 + 2e-6 * z)
    m = interior_mask((32, 32, 51))
    for d, t in zip((g.ddx(f), g.ddy(f), g.ddz(f)), exact):
        assert ((d[0] - t)[m].abs().max() / t[m].abs().max()) < 1e-2


def test_batched_shapes_and_gradients():
    """Extra axes between the case and the grid broadcast; derivatives carry autograd gradients."""
    H, _, _ = _hilly(2)
    g = TileGrid(H, ZSTAR, ZT)
    f = torch.randn(2, 15, 6, 32, 32, 51, requires_grad=True)
    out = g.ddx(f)
    assert out.shape == f.shape and g.grad(f[:, 0]).shape == (2, 3, 6, 32, 32, 51)
    out.pow(2).sum().backward()
    assert f.grad is not None and f.grad.abs().sum() > 0


def test_interior_mask():
    m = interior_mask((32, 32, 51), edge=1, bottom=1, top=1)
    assert m.sum() == 30 * 30 * 49 and not m[0].any() and not m[..., 0].any() and not m[..., -1].any()
