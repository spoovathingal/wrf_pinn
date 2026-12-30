"""Surface layer as in FastEddy v5: coefficients limited to [0, 1], z0t for heat, skin temperature."""

from dataclasses import replace

import torch

from wrf_pinn.config.physics import DEFAULT_PHYSICS
from wrf_pinn.physics.residuals_boundary import (
    _inferred_skin_theta, _skin_theta_from_tskin, _surface_layer_transfer_coefficients)


def _inputs():
    """Open land and forest roughness, from strongly unstable to strongly stable."""
    z0m, flux = torch.meshgrid(torch.tensor([0.05, 0.65, 0.72], dtype=torch.float64),
                               torch.linspace(-0.3, 0.4, 141, dtype=torch.float64), indexing="ij")
    z0m, flux = z0m.reshape(-1, 1), flux.reshape(-1, 1)
    return z0m, flux, torch.full_like(z0m, 2.35), torch.full_like(z0m, 0.15)


def test_coefficients_are_limited_like_fasteddy():
    z0m, flux, z1, ustar = _inputs()
    theta, z0t = torch.full_like(z0m, 303.0), z0m / 5
    cd, ch = _surface_layer_transfer_coefficients(theta, z1, z0m, ustar, flux, DEFAULT_PHYSICS, z0t=z0t)
    assert bool(((cd > 0) & (cd <= 1) & (ch >= 0) & (ch <= 1)).all())
    assert bool((ch == 0).any()) and bool((cd == 1).any())     # both limits are reached in forest

    # Independent quotient formula, then FastEddy's clamp.
    zeta = (-0.4 * 9.81 * (z1 + z0m) * flux / (ustar**3 * theta)).clamp(-2.5, 2.5)
    stable = lambda a, b: -a * torch.log(zeta.clamp(min=0) + (1 + zeta.clamp(min=0) ** b) ** (1 / b))
    xi = (1 - 16 * zeta.clamp(max=0)) ** 0.25
    psi_m = torch.where(zeta < 0, torch.log(((1 + xi) / 2) ** 2 * (1 + xi**2) / 2)
                        - 2 * torch.atan(xi) + torch.pi / 2, stable(6.1, 2.5))
    psi_h = torch.where(zeta < 0, 2 * torch.log((1 + xi**2) / 2), stable(5.3, 1.1))
    log_z = torch.log((z1 + z0m) / z0m)
    log_t = torch.log((z1 + z0t) / z0t)
    torch.testing.assert_close(cd, (0.16 / (log_z - psi_m) ** 2).clamp(0, 1))
    torch.testing.assert_close(ch, (0.16 / ((log_z - psi_m) * (log_t - psi_h))).clamp(0, 1))


def test_gradients_and_skin_theta_stay_finite():
    z0m, flux, z1, ustar = _inputs()
    theta = torch.full_like(z0m, 303.0).requires_grad_(True)
    cd, ch = _surface_layer_transfer_coefficients(theta, z1, z0m, ustar, flux, DEFAULT_PHYSICS)
    (cd + ch).sum().backward()
    assert bool(torch.isfinite(theta.grad).all())
    theta_fe = theta.detach()
    skin = _inferred_skin_theta(theta_fe, flux, ch.detach(), torch.ones_like(flux))
    assert bool(torch.isfinite(skin).all())
    assert bool((skin == theta_fe)[ch == 0].all())


def test_skin_theta_uses_the_moist_pressure_of_the_first_level():
    """rho_d from p = 97 kPa, theta = 303 K, q_v = 14 g/kg must give back T_skin * (p0 / p)^kappa."""
    physics = replace(DEFAULT_PHYSICS, q_v_to_kg_per_kg=1e-3)
    c, one = physics.constants, torch.ones(1, 1, dtype=torch.float64)
    p, theta, q_v = 97000.0, 303.0, 14.0
    vapor = 1 + c.water_vapor_gas_constant / c.dry_air_gas_constant * q_v * 1e-3
    rho_d = p / (c.dry_air_gas_constant * theta * (p / 1e5) ** c.kappa * vapor)
    skin = _skin_theta_from_tskin(310.0 * one, theta * one, q_v * one, rho_d * one, physics)
    torch.testing.assert_close(skin, 310.0 * (1e5 / p) ** c.kappa * one, rtol=2e-6, atol=0.0)


def test_flux_mode_reproduces_the_file_heat_flux():
    z0m, flux, z1, ustar = _inputs()
    theta = torch.full_like(z0m, 303.0)
    _, ch = _surface_layer_transfer_coefficients(theta, z1, z0m, ustar, flux, DEFAULT_PHYSICS, z0t=z0m / 5)
    wind = torch.full_like(z0m, 1.7)
    got = ch * wind * (_inferred_skin_theta(theta, flux, ch, wind) - theta)
    torch.testing.assert_close(got, torch.where(ch > 0, flux, torch.zeros_like(flux)))
