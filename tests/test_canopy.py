"""Canopy terms: their value in the residuals, and the lookup of the fields at PDE points."""

from types import SimpleNamespace

import pytest
import torch

import wrf_pinn.training.train_conditional as tc
from test_taylor_residuals import H, PHYSICS, SCALING, _setup, _width
from wrf_pinn.config.physics import DEFAULT_PHYSICS
from wrf_pinn.physics.residuals_pde import (
    cartesian_zero_forcing_residuals, cartesian_zero_forcing_residuals_taylor)


def _residuals(model, coords, z, taylor, canopy):
    if taylor:
        return cartesian_zero_forcing_residuals_taylor(
            model.net, coords, z, physics=PHYSICS, scaling=SCALING, output_config=model.config,
            filter_width=_width(coords, True), canopy=canopy)
    c = coords.clone().requires_grad_(True)
    return cartesian_zero_forcing_residuals(
        c, model(c, z), physics=PHYSICS, scaling=SCALING, filter_width=_width(c, False), canopy=canopy)


@pytest.mark.parametrize("taylor", (True, False))
def test_residuals_gain_exactly_the_canopy_terms(taylor):
    model, coords, z = _setup()
    gen = torch.Generator().manual_seed(1)
    canopy = torch.rand(len(coords), 3, dtype=torch.float64, generator=gen) * torch.tensor([0.4, 16.0, 1e-4])
    base = _residuals(model, coords, z, taylor, None)
    full = _residuals(model, coords, z, taylor, canopy)

    out = model(coords, z)
    phys = {n: getattr(SCALING, n).offset + getattr(SCALING, n).scale * out[:, i:i + 1]
            for i, n in enumerate(PHYSICS.active_variables)}
    c, to_kg = PHYSICS.constants, PHYSICS.q_v_to_kg_per_kg
    speed = torch.sqrt(phys["u"] ** 2 + phys["v"] ** 2 + phys["w"] ** 2)
    drag = 0.15 * phys["rho_d"] * canopy[:, :1] * speed
    p = 1e5 * (c.dry_air_gas_constant * phys["rho_d"] * phys["theta"] / 1e5
               * (1 + c.water_vapor_gas_constant / c.dry_air_gas_constant * to_kg * phys["q_v"])) ** c.gamma
    expected = {"mass": 0 * drag, "x_momentum": drag * phys["u"], "y_momentum": drag * phys["v"],
                "z_momentum": drag * phys["w"],
                "potential_temperature": -canopy[:, 1:2] / (c.dry_air_specific_heat_cp * (p / 1e5) ** c.kappa),
                "water_vapor": -canopy[:, 2:3] / to_kg}
    for name, term in expected.items():
        scale = float(base[name].detach().abs().max()) + 1.0
        torch.testing.assert_close(full[name] - base[name], term, rtol=1e-6, atol=1e-11 * scale)


def test_lookup_takes_the_cell_and_interpolates_in_time():
    nt, nl, nx, ny = 3, 2, 4, 5
    zref = (2.0, 8.0, 15.0, 25.0, 40.0)
    cfg = SimpleNamespace(physics=SimpleNamespace(sgs_reference_z=zref), terrain_top_height=H)
    fields = torch.rand(2, nt, nl, nx, ny, 3, dtype=torch.float64)
    f = torch.nn.functional.pad(fields, (0,) * 7 + (1,))
    x = torch.stack([25.0 + 50 * torch.arange(nx), 1025.0 + 50 * torch.arange(nx)]).double()
    y = torch.stack([75.0 + 50 * torch.arange(ny), 975.0 + 50 * torch.arange(ny)]).double()
    b = SimpleNamespace(canopy=f, canopy_time=torch.tensor([[0.0, 60, 120], [1800, 1860, 1920]]).double(),
                        terrain_x=x, terrain_y=y)
    # (case, x cell, y cell, level, offsets inside the cell, time after the window start)
    points = [(0, 1, 2, 0, 20.0, -24.0, 2.0, 0.0), (0, 3, 4, 1, -20.0, 10.0, 11.4, 90.0),
              (1, 0, 0, 1, 24.0, 24.0, 5.1, 45.0), (1, 2, 3, 2, 0.0, 0.0, 11.6, 60.0), (1, 2, 3, 2, 0.0, 0.0, 39.0, 60.0)]
    h = 200.0
    for case, i, j, level, dx, dy, z, t in points:
        p = torch.zeros(2, 1, 4, dtype=torch.float64)
        p[..., :2] = torch.stack([x[:, :1], y[:, :1]], -1)
        p[case, 0] = torch.tensor([x[case, i] + dx, y[case, j] + dy, h + z * (1 - h / H), b.canopy_time[case, 0] + t])
        got = tc._canopy_at(b, p, torch.full((2, 1), h, dtype=torch.float64), cfg)[case]
        n, s = int(t // 60), (t % 60) / 60
        want = torch.zeros(3).double() if level == nl else (
            fields[case, n, level, i, j] * (1 - s) + (fields[case, n + 1, level, i, j] * s if s else 0))
        torch.testing.assert_close(got, want)


def test_default_drag_coefficient():
    assert DEFAULT_PHYSICS.canopy_drag_coefficient == 0.15
