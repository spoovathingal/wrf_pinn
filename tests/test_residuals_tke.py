"""TKE budget terms (physics/residuals_tke.py) on synthetic windows with known moments.

Fluctuations follow cos(2 pi r / 15) over the 15 minutes r, so window averages are exact: <cos> = <cos^3> = 0,
<cos^2> = 1/2. Flat ground, so the terrain correction does not enter."""
import math

import torch

from wrf_pinn.config.physics import PhysicsConfig
from wrf_pinn.physics.grid_ops import TileGrid
from wrf_pinn.physics.residuals_tke import (C_EPS, P, RHO, THETA, U, W, filter_width, pair_terms, tke_loss, tke_residual,
                                            tke_terms, window_moments)
ZSTAR = torch.tensor(PhysicsConfig().sgs_reference_z)[:51]
G = PhysicsConfig().constants.gravity
COS = torch.cos(2 * math.pi * torch.arange(15) / 15.0)[None, :, None, None, None]     # (1, 15, 1, 1, 1)


def _window(shear_rate=0.0, a=0.0, b=0.0, w_sign=-1.0):
    """u' = a cos, w' = w_sign a cos, theta' = b cos; mean u = shear_rate * z, theta 300 K, rho_d 1.1 kg/m^3."""
    H = torch.zeros(1, 32, 32)
    g = TileGrid(H, ZSTAR, 4036.45)
    fluct = torch.zeros(1, 15, 6, 32, 32, 51)
    fluct[:, :, U] = a * COS
    fluct[:, :, W] = w_sign * a * COS
    fluct[:, :, THETA] = b * COS
    mean = torch.zeros(1, 6, 32, 32, 51)
    mean[:, U] = shear_rate * g.altitude
    mean[:, THETA], mean[:, RHO] = 300.0, 1.1
    return fluct, mean, H, g


def test_moments():
    fluct, *_ = _window(a=2.0, b=0.5, w_sign=1.0)
    m = window_moments(fluct)
    assert torch.allclose(m["stress"][:, 0, 2], torch.full_like(m["e"], 2.0), atol=1e-5)     # <u'w'> = a^2 / 2
    assert torch.allclose(m["e"], torch.full_like(m["e"], 2.0), atol=1e-5)                   # (a^2/2 + a^2/2) / 2
    assert torch.allclose(m["w_theta"], torch.full_like(m["e"], 0.5), atol=1e-5)             # a b / 2
    assert m["triple"].abs().max() < 1e-5 and m["u_p"].abs().max() < 1e-6


def test_shear_production():
    """<u'w'> = -a^2/2 with dU/dz = s gives shear production a^2 s / 2; nothing else is active."""
    s, a = 0.01, 0.8
    fluct, mean, H, g = _window(shear_rate=s, a=a)
    t = tke_terms(fluct, mean, torch.zeros(1, 32, 32, 51), H, g)
    assert torch.allclose(t["shear"], torch.full_like(t["shear"], a * a * s / 2), rtol=1e-3)
    for n in ("advection", "buoyancy", "transport", "pressure", "dissipation"):
        assert t[n].abs().max() < 1e-7
    assert torch.allclose(t["residual"], -t["shear"])


def test_buoyancy_and_dissipation():
    fluct, mean, H, g = _window(a=1.0, b=0.4, w_sign=1.0)
    e32 = torch.full((1, 32, 32, 51), 0.01)
    t = tke_terms(fluct, mean, e32, H, g)
    assert torch.allclose(t["buoyancy"], torch.full_like(t["buoyancy"], G / 300.0 * 0.2), rtol=1e-4)
    delta = filter_width(g, H)
    assert torch.allclose(t["dissipation"], C_EPS * 0.01 / delta)
    assert 15.0 < delta[0, 0, 0, 1] < 30.0                                     # about (50 m x 50 m x 5 m)^(1/3)


def test_pressure_switch_and_loss():
    fluct, mean, H, g = _window(a=1.0)
    fluct[:, :, P] = 3.0 * COS * torch.linspace(0, 1, 32)[:, None, None]       # <u'p'> varies with x
    with_p = tke_terms(fluct, mean, torch.zeros(1, 32, 32, 51), H, g)
    no_p = tke_terms(fluct, mean, torch.zeros(1, 32, 32, 51), H, g, pressure=False)
    assert with_p["pressure"].abs().max() > 0
    assert torch.allclose(with_p["residual"], no_p["residual"] - with_p["pressure"])
    assert tke_loss(torch.zeros(2, 32, 32, 51)) == 0
    r = torch.ones(2, 32, 32, 51)
    assert torch.isclose(tke_loss(r, scale=torch.full((51,), 2.0)), torch.tensor(0.25))
    assert torch.isclose(tke_loss(r, level_mean=True), torch.tensor(1.0))


def test_gradients_reach_fluctuations():
    fluct, mean, H, g = _window(shear_rate=0.01, a=0.5)
    fluct.requires_grad_(True)
    tke_loss(tke_terms(fluct, mean, torch.zeros(1, 32, 32, 51), H, g)["residual"]).backward()
    assert fluct.grad.abs().sum() > 0

def test_reduced_and_full_residual():
    fluct, mean, H, g = _window(shear_rate=0.01, a=1.0, b=0.3)
    e = torch.rand(1, 32, 32, 51) * 1e-3
    full = tke_terms(fluct, mean, e, H, g, pressure=False)
    red = tke_terms(fluct, mean, e, H, g, pressure=False, equation="reduced")
    assert torch.equal(full["storage"], torch.zeros_like(full["storage"]))
    assert torch.allclose(red["residual"], full["advection"] + full["dissipation"])
    assert torch.allclose(full["residual"], full["advection"] - (full["buoyancy"] + full["shear"] + full["transport"]
                                                                  - full["dissipation"]))
    assert torch.allclose(tke_residual(full, "reduced"), red["residual"])

def test_pair_storage():
    """Window k has u' = w' = cos (e = 1/2), window k + 1 twice the amplitude (e = 2): storage = 1.5 / 900 s."""
    f1, mean, H, _ = _window(a=1.0, w_sign=1.0)
    f2, *_ = _window(a=2.0, w_sign=1.0)
    H2 = H.expand(2, -1, -1)
    g2 = TileGrid(H2, ZSTAR, 4036.45)
    e = torch.rand(2, 32, 32, 51) * 1e-3
    t = pair_terms(torch.cat([f1, f2]), mean.expand(2, -1, -1, -1, -1), e, H2, g2, equation="reduced")
    assert t["residual"].shape == (1, 32, 32, 51)
    assert torch.allclose(t["storage"], torch.full_like(t["storage"], 1.5 / 900.0), atol=1e-7)
    assert torch.allclose(t["dissipation"], 0.5 * C_EPS * (e[0] + e[1]) / filter_width(g2, H2).mean(0))
    assert torch.allclose(t["residual"], t["storage"] + t["advection"] + t["dissipation"])

def test_stress_pair_terms_match_pair_terms():
    """Normal stresses taken from the fluctuations give the same reduced terms as the fluctuations themselves."""
    from wrf_pinn.physics.residuals_tke import stress_pair_terms
    f1, mean, H, _ = _window(shear_rate=0.01, a=1.0)
    f2 = _window(shear_rate=0.01, a=1.5)[0]
    mean[:, 1] = 2.0 + 0.001 * torch.arange(32.0)[None, :, None, None]                       # v varies in x
    fluct, M = torch.cat([f1, f2]), torch.cat([mean, mean])
    H2 = torch.cat([H, H]); g = TileGrid(H2, ZSTAR, 4036.45)
    e32 = torch.rand(2, 32, 32, 51)
    ref = pair_terms(fluct, M, e32, H2, g, pressure=False, equation="reduced")
    stress = torch.stack([window_moments(fluct)["stress"][:, i, i] for i in range(3)], 1)
    got = stress_pair_terms(stress, M[:, :3], e32, H2, g)
    for k in ("storage", "advection", "dissipation", "residual"):
        assert torch.allclose(got[k], ref[k], rtol=1e-5, atol=1e-9), k
