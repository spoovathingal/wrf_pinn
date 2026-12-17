"""data.mean_case: grid derivatives, FE terms, surface-layer expansion, window lookup."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wrf_pinn.config.physics import DEFAULT_PHYSICS
from wrf_pinn.data import mean_case as mc
from wrf_pinn.physics.residuals_boundary import _surface_layer_transfer_coefficients

PHYSICS = replace(DEFAULT_PHYSICS, q_v_to_kg_per_kg=1e-3)


def _grid(nx=6, ny=5, nz=7, top=4000.0):
    """Terrain-following grid with sloping terrain and a stretched vertical."""
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    X, Y = 15.0 * i, 15.0 * j
    h = 2.0 * X + 1.0 * Y
    zeta = 10.0 * k + 0.5 * k ** 2
    return X.astype(float), Y.astype(float), h + zeta * (1.0 - h / top)


def test_fd_grad_is_exact_for_linear_fields():
    X, Y, Z = _grid()
    a = 3.0 + 0.2 * X - 0.1 * Y + 0.05 * Z
    ax, ay, az = mc.fd_grad(a[None], X, Y, Z)          # leading snapshot axis is fine
    np.testing.assert_allclose(ax, 0.2, atol=1e-12)
    np.testing.assert_allclose(ay, -0.1, atol=1e-12)
    np.testing.assert_allclose(az, 0.05, atol=1e-12)


def _snap(state, X, Y, Z):
    alt = np.linspace(0.0, 3000.0, 301)
    p_base = 1.0e5 * np.exp(-alt / 8000.0)
    return {"state": state, "X": X, "Y": Y, "Z": Z, "shape": X.shape,
            "seconds": np.arange(state.shape[0]) * 60.0,
            "completion": {"altitude_m": alt, "p_base_pa": p_base}}


def _steady_state(X, Y, Z, n=16):
    s = np.zeros((n, *X.shape, 8))
    s[..., mc.U] = 5.0 + 0.01 * Y
    s[..., mc.V] = -2.0 + 0.01 * X
    s[..., mc.W] = 0.001 * X
    s[..., mc.TH] = 300.0 + 0.003 * Z
    s[..., mc.PP] = 10.0 + 0.01 * X
    s[..., mc.QV] = 5.0
    s[..., mc.E] = 0.1
    s[..., mc.RHO] = 1.2 - 1e-4 * Z
    return s


def test_steady_window_has_no_fe_part():
    X, Y, Z = _grid()
    terms = mc.fe_terms(_snap(_steady_state(X, Y, Z), X, Y, Z), PHYSICS)
    for eq in mc.MEAN_EQUATIONS:
        for name, field in terms[eq].items():
            np.testing.assert_allclose(field, 0.0, atol=1e-12, err_msg=f"{eq} {name}")
    np.testing.assert_allclose(terms["_ratio"], 1.0 / 1.005)
    rho_h = 1.0e5 / 8000.0 * np.exp(-Z / 8000.0) / PHYSICS.constants.gravity
    np.testing.assert_allclose(terms["_rho_h"], rho_h, rtol=1e-3)


def test_storage_and_fluctuation_flux():
    X, Y, Z = _grid()
    s = _steady_state(X, Y, Z)
    t = np.arange(16, dtype=float)[:, None, None, None]
    s[..., mc.RHO] = 1.2 + 1e-4 * t                    # rho grows 1e-4 per minute
    rng = np.random.default_rng(0)
    sign = rng.choice([-1.0, 1.0], size=(16, 1, 1, 1))
    s[..., mc.U] += sign * 0.5                          # u' and theta' move together,
    s[..., mc.TH] += sign * 0.2 * (1.0 + 0.01 * X)      # with a flux growing in x
    terms = mc.fe_terms(_snap(s, X, Y, Z), PHYSICS)
    np.testing.assert_allclose(terms["mass"]["storage"], 15e-4 / 900.0, rtol=1e-10)
    lead = s[1:]
    uf = lead[..., mc.U] - lead[..., mc.U].mean(0)
    tf = lead[..., mc.TH] - lead[..., mc.TH].mean(0)
    rho = lead[..., mc.RHO].mean(0)
    expect = rho * (uf * tf).mean(0)                    # <rho><u'theta'>, the x flux
    inner = (slice(1, -1),) * 3
    got_x = mc.fd_grad(expect, X, Y, Z)[0]
    # The theta flux divergence holds that term plus smaller rho'-terms: compare its x part.
    assert np.allclose(terms["potential_temperature"]["flux"][inner], got_x[inner], rtol=0.05, atol=1e-9)


def test_model_terms_fd_continuity_of_known_flow():
    X, Y, Z = _grid()
    s = _steady_state(X, Y, Z)[0]
    s[..., mc.RHO] = 1.0
    s[..., mc.U] = 1.0 + 0.1 * X
    s[..., mc.V] = 2.0 + 0.2 * Y
    s[..., mc.W] = 0.05 * Z
    zero = np.zeros(X.shape)
    m = mc.model_terms_fd(s, zero + 1.0, zero, X, Y, Z, PHYSICS)
    np.testing.assert_allclose(m["mass"]["advection"], 0.35, atol=1e-10)


def test_surface_expansion_equals_mean_of_products():
    rng = np.random.default_rng(1)
    nx, ny, nz, n = 3, 2, 2, 16
    state = np.zeros((n, nx, ny, nz, 8))
    state[..., mc.RHO] = 1.1 + 0.05 * rng.random(state.shape[:-1])
    state[..., mc.U] = 4.0 + rng.normal(size=state.shape[:-1])
    state[..., mc.V] = -3.0 + rng.normal(size=state.shape[:-1])
    state[..., mc.TH] = 300.0 + rng.normal(size=state.shape[:-1])
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    grid_xy = np.stack([gx, gy], -1).astype(float)
    flux = np.stack([0.3 + 0.1 * rng.random((n, nx * ny)), 0.05 * rng.normal(size=(n, nx * ny))], -1)
    rows = np.concatenate([np.broadcast_to(grid_xy.reshape(1, -1, 2), (n, nx * ny, 2)),
                           np.zeros((n, nx * ny, 1)), flux], -1)
    snap = {"state": state, "shape": (nx, ny, nz), "grid_xy": grid_xy, "h": np.zeros((nx, ny)),
            "completion": {"coord_scale": np.ones(4), "coord_offset": np.zeros(4),
                           "z0m": np.full((ny, nx), 0.1)}}
    cfg = SimpleNamespace(flux_scale=(1.0, 1.0), flux_offset=(0.0, 0.0), fe_surface_reference_z=10.0,
                          terrain_top_height=4000.0, physics=PHYSICS)
    surf = mc.surface_terms(snap, {"surface": rows}, cfg)
    A, Bx, By, rx, ry, C, D, rh = surf.T
    lev = state[1:, :, :, 0].reshape(n - 1, -1, 8)
    rho, u, v, th = lev[..., mc.RHO], lev[..., mc.U], lev[..., mc.V], lev[..., mc.TH]
    U = np.sqrt(u * u + v * v)
    ustar, hflux = flux[1:, :, 0], flux[1:, :, 1]
    t = lambda a: torch.as_tensor(np.broadcast_to(a, th.shape).reshape(-1, 1).copy(), dtype=torch.float64)
    cd, ch = (x.numpy().reshape(th.shape) for x in _surface_layer_transfer_coefficients(
        t(th), t(10.0), t(0.1), t(ustar), t(hflux), PHYSICS))
    np.testing.assert_allclose(-(A * u.mean(0) + Bx), (-rho * cd * u * U).mean(0), rtol=1e-10)
    np.testing.assert_allclose(-(A * v.mean(0) + By), (-rho * cd * v * U).mean(0), rtol=1e-10)
    np.testing.assert_allclose(C - D * th.mean(0), hflux.mean(0), atol=1e-12)
    np.testing.assert_allclose(rh, hflux.mean(0))
    np.testing.assert_allclose(rx, (-rho * ustar ** 2 * u / U).mean(0))


def test_previous_window(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "test").mkdir()
    cur = tmp_path / "train" / "tile0003_win02.npz"
    prev = tmp_path / "test" / "tile0003_win01.npz"
    cur.touch()
    prev.touch()
    assert mc.previous_window(cur) == prev
    assert mc.previous_window(tmp_path / "train" / "tile0003_win00.npz") is None
    with pytest.raises(FileNotFoundError):
        mc.previous_window(tmp_path / "train" / "tile0009_win05.npz")
