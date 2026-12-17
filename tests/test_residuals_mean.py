"""physics.residuals_mean and training.mean_losses."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

from wrf_pinn.config.physics import DEFAULT_PHYSICS
from wrf_pinn.data import mean_case as mc
from wrf_pinn.models.conditional import ConditionalModel, ConditionalModelConfig
from wrf_pinn.physics.residuals_mean import mean_model_terms, mean_residuals, mean_surface_residuals
from wrf_pinn.physics.taylor import Jet
from wrf_pinn.training.losses import PDEResidualScales
from wrf_pinn.training.mean_losses import N_NODE_COLUMNS, mean_pde_loss, mean_surface_loss

PHYSICS = replace(DEFAULT_PHYSICS, q_v_to_kg_per_kg=1e-3)
ORDER = ("u", "v", "w", "theta", "p_prime", "q_v", "e_sgs", "rho_d")


def _fields(x, y, z):
    """Smooth mean fields (u, v, w, theta, p', q_v, e, rho) and their x, y, z derivatives."""
    lib = torch if isinstance(x, torch.Tensor) else np
    one = x * 0 + 1
    f = [(4.0 + 0.01 * y + 1e-4 * x * z, (1e-4 * z, 0.01 * one, 1e-4 * x)),
         (-2.0 + 0.02 * x, (0.02 * one, 0 * one, 0 * one)),
         (0.001 * x - 2e-4 * z, (0.001 * one, 0 * one, -2e-4 * one)),
         (300.0 + 0.003 * z + 0.001 * x * y, (0.001 * y, 0.001 * x, 0.003 * one)),
         (50.0 + 0.1 * x - 0.2 * z, (0.1 * one, 0 * one, -0.2 * one)),
         (5.0 - 0.001 * z, (0 * one, 0 * one, -0.001 * one)),
         (0.1 * one, (0 * one, 0 * one, 0 * one)),
         (1.2 * lib.exp(-z / 8000.0), (0 * one, 0 * one, -1.2 / 8000.0 * lib.exp(-z / 8000.0)))]
    return f


def _jet(x, y, z):
    f = _fields(x, y, z)
    v = torch.stack([a for a, _ in f], dim=1)
    d = torch.stack([torch.stack([g[i] for _, g in f], dim=1) for i in range(3)])
    return Jet(v, torch.cat([d, torch.zeros_like(d[:1])]))       # no t dependence


def test_model_terms_match_finite_differences_on_a_terrain_grid():
    n = 9
    i, j, k = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    X, Y = 2.0 * i, 2.0 * j
    h = 0.5 * X + 0.2 * Y
    Z = h + (3.0 * k + 0.1 * k ** 2) * (1.0 - h / 4000.0)
    mean = np.stack([a for a, _ in _fields(X, Y, Z)], -1)
    ratio = 1.0 / (1.0 + mean[..., mc.QV] * 1e-3)
    rho_h = np.full(X.shape, 1.15)
    fd = mc.model_terms_fd(mean, ratio, rho_h, X, Y, Z, PHYSICS)
    t = lambda a: torch.as_tensor(a.reshape(-1, 1), dtype=torch.float64)
    jet = _jet(t(X)[:, 0], t(Y)[:, 0], t(Z)[:, 0])
    exact = mean_model_terms(jet, t(ratio), t(rho_h), PHYSICS)
    inner = (slice(1, -1),) * 3
    for eq in mc.MEAN_EQUATIONS:
        want = sum(fd[eq].values())[inner]
        got = exact[eq].numpy().reshape(X.shape)[inner]
        np.testing.assert_allclose(got, want, rtol=2e-3, atol=1e-6 * np.abs(want).max(), err_msg=eq)


def test_residual_adds_source_and_surface_signs():
    x = torch.linspace(0, 10, 5, dtype=torch.float64)
    jet = _jet(x, x, x)
    ones = torch.ones(5, 1, dtype=torch.float64)
    src = torch.arange(6, dtype=torch.float64).repeat(5, 1)
    model = mean_model_terms(jet, ones, ones, PHYSICS)
    res = mean_residuals(jet, src, ones, ones, PHYSICS)
    for c, eq in enumerate(mc.MEAN_EQUATIONS):
        torch.testing.assert_close(res[eq], model[eq] + c)
    surface = torch.tensor([[2.0, 0.5, -0.5, -1.0, 2.0, 3.0, 0.01, 0.02]])
    r = mean_surface_residuals(torch.tensor([[4.0]]), torch.tensor([[-3.0]]), torch.tensor([[300.0]]), surface)
    assert torch.allclose(r["surface_stress_xz"], torch.tensor([[-(2 * 4 + 0.5) + 1.0]]))
    assert torch.allclose(r["surface_stress_yz"], torch.tensor([[-(2 * -3 - 0.5) - 2.0]]))
    assert torch.allclose(r["surface_heat_flux"], torch.tensor([[3.0 - 0.01 * 300 - 0.02]]))


def test_mean_losses_run_and_backpropagate():
    torch.manual_seed(0)
    k, per_case, z_dim = 2, 40, 3
    model = ConditionalModel(z_dim, ConditionalModelConfig(hidden_width=16, hidden_layers=2))
    nodes = torch.rand(k * per_case, N_NODE_COLUMNS)
    nodes[:, 3:9] *= 1e-3
    nodes[:, 9] = 0.995
    nodes[:, 10] = 1.1
    nodes[:, 11] = (torch.arange(k * per_case) % 3 != 0).float()
    surface = torch.cat([torch.rand(k * 10, 3), torch.rand(k * 10, 8) * 0.1], 1)
    b = SimpleNamespace(k=k, z=torch.randn(k, z_dim), mean_nodes=nodes, mean_surface=surface,
                        box_lo=torch.zeros(k, 4), box_hi=torch.ones(k, 4))
    cfg = SimpleNamespace(n_collocation=16, physics=PHYSICS, pde_residual_scales=PDEResidualScales(),
                          pde_equations=mc.MEAN_EQUATIONS, surface_stress_xz_scale=0.05,
                          surface_stress_yz_scale=0.05, surface_heat_flux_scale=0.05)
    from wrf_pinn.config.scaling import DEFAULT_RESIDUAL_SCALING as scaling
    raw = {}
    pde = mean_pde_loss(model, b, cfg, scaling, None, raw_mse=raw)
    surf = mean_surface_loss(model, b, cfg, scaling, None, raw_mse=raw)
    assert set(mc.MEAN_EQUATIONS) <= set(raw) and "no_penetration_w" in raw
    assert torch.isfinite(pde) and torch.isfinite(surf)
    (pde + surf).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
