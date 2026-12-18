"""Resolved TKE transport residual over one 15-minute window (slide 13 of "Governing equations for mean and fluctuation
branches"), on the fluctuation FNO's 32 x 32 x 51 tile grid.

<a> is the mean over the window's 15 one-minute snapshots, a' = a - <a>, and <e> = (<u'u'> + <v'v'> + <w'w'>) / 2 is the
resolved TKE at the 15-minute scale (not e_sgs). In kinematic form (m^2/s^3), with the storage term d<e>/dt dropped
(one <e> per disjoint window):

    <u_j> d<e>/dx_j  =  g/<theta> <w'theta'>                      buoyancy  (dry theta)
                      - <u_i'u_j'> d<u_i>/dx_j                     shear production
                      - 1/2 d<u_j' u_i'u_i'>/dx_j                  turbulent transport
                      - 1/<rho_d> d<u_j'p'>/dx_j                   pressure transport
                      - C_eps <e_sgs^(3/2)> / Delta                dissipation

residual = advection - (buoyancy + shear + transport + pressure - dissipation). The window means, <e_sgs^(3/2)> and the
ground height come from the FastEddy data; the fluctuations come from the model (or from the data, for the budget check).
On slide 13 the storage term carries rho_d and the advection term a minus sign; the form here is the standard kinematic one.

Fields are physical, in fluct_minutes.VARS order (u, v, w, theta, rho_d, p_prime):
    fluct (n, 15, 6, nx, ny, nz), mean (n, 6, nx, ny, nz), e_sgs_32 (n, nx, ny, nz)."""
import torch

from wrf_pinn.config.physics import PhysicsConfig
from wrf_pinn.physics.grid_geometry import sgs_filter_width
from wrf_pinn.physics.grid_ops import TileGrid, interior_mask

C_EPS = 0.93                                              # dissipation coefficient (slide 13)
U, V, W, THETA, RHO, P = range(6)                         # channels of fluct and mean (fluct_minutes.VARS)
TERMS = ("storage", "advection", "buoyancy", "shear", "transport", "pressure", "dissipation", "residual")

def window_moments(fluct):
    """Window averages of fluctuation products, fluct (n, 15, 6, ...):
    stress <u_i'u_j'> (n, 3, 3, ...), e (n, ...), w_theta <w'theta'> (n, ...),
    triple 1/2 <u_j' u_i'u_i'> (n, 3, ...), u_p <u_j'p'> (n, 3, ...)."""
    u = fluct[:, :, :3]                                                  # (n, 15, 3, ...)
    stress = (u[:, :, :, None] * u[:, :, None, :]).mean(1)
    q = (u * u).sum(2)                                                   # u_i'u_i' at each minute
    return {"stress": stress, "e": 0.5 * (stress[:, 0, 0] + stress[:, 1, 1] + stress[:, 2, 2]),
            "w_theta": (fluct[:, :, W] * fluct[:, :, THETA]).mean(1),
            "triple": 0.5 * (u * q[:, :, None]).mean(1),
            "u_p": (u * fluct[:, :, P:P + 1]).mean(1)}


def filter_width(grid: TileGrid, height, physics: PhysicsConfig = PhysicsConfig()):
    """SGS filter width Delta (m) at every cell, (n, nx, ny, nz), from the existing stretched-grid formula."""
    z = grid.altitude
    h = height.float()[..., None].expand_as(z)
    d = sgs_filter_width(z.reshape(-1, 1), h.reshape(-1, 1), physics, grid.zt, check_values=False)
    return d.reshape(z.shape)


def tke_terms(fluct, mean, e_sgs_32, height, grid: TileGrid, physics: PhysicsConfig = PhysicsConfig(), delta=None,
              pressure: bool = True, equation: str = "full"):
    """Every budget term and the residual, each (n, nx, ny, nz) in m^2/s^3 (keys: TERMS). Computed in float32.
    pressure=False leaves pressure transport out of the residual (it is still returned, for logging)."""
    fluct, mean, e_sgs_32 = fluct.float(), mean.float(), e_sgs_32.float()
    m = window_moments(fluct)
    d = (grid.ddx, grid.ddy, grid.ddz)
    t = {"advection": sum(mean[:, j] * d[j](m["e"]) for j in range(3)),
         "buoyancy": physics.constants.gravity / mean[:, THETA] * m["w_theta"],
         "shear": -sum(m["stress"][:, i, j] * d[j](mean[:, i]) for i in range(3) for j in range(3)),
         "transport": -sum(d[j](m["triple"][:, j]) for j in range(3)),
         "pressure": -sum(d[j](m["u_p"][:, j]) for j in range(3)) / mean[:, RHO]}
    delta = filter_width(grid, height, physics) if delta is None else delta
    t["dissipation"] = C_EPS * e_sgs_32 / delta
    t["storage"] = torch.zeros_like(t["advection"])
    t["residual"] = tke_residual(t, equation, pressure)
    return t

def tke_residual(t: dict, equation: str = "full", pressure: bool = True):
    """Residual from the terms of tke_terms / pair_terms. full: storage + advection - (buoyancy + shear + transport
    [+ pressure] - dissipation); reduced: storage + advection + dissipation."""
    r = t["storage"] + t["advection"] + t["dissipation"]
    if equation == "full":
        return r - (t["buoyancy"] + t["shear"] + t["transport"] + (t["pressure"] if pressure else 0.0))
    if equation != "reduced":
        raise ValueError(f"equation must be 'full' or 'reduced', not {equation!r}")
    return r

def pair_terms(fluct, mean, e_sgs_32, height, grid: TileGrid, physics: PhysicsConfig = PhysicsConfig(), delta=None,
               pressure: bool = True, equation: str = "full", dt: float = 900.0):
    """Terms for consecutive windows of the same tiles: the first half of the batch is window k of each tile, the second
    half window k + 1 (inputs as in tke_terms, batch 2n; grid built from the 2n heights). Every term is the average of
    the two windows, storage = (<e>_k+1 - <e>_k) / dt, so all terms sit at the boundary between the windows; (n, ...)."""
    t = tke_terms(fluct, mean, e_sgs_32, height, grid, physics, delta, pressure, equation)
    n = fluct.shape[0] // 2
    out = {k: 0.5 * (v[:n] + v[n:]) for k, v in t.items() if k not in ("storage", "residual")}
    e = window_moments(fluct.float())["e"]
    out["storage"] = (e[n:] - e[:n]) / dt
    out["residual"] = tke_residual(out, equation, pressure)
    return out

def tke_loss(residual, scale=None, mask=None, level_mean: bool = False):
    """Mean square of residual / scale over the masked cells. residual (n, nx, ny, nz); scale: per-level (nz,) tensor
    (from scripts/check_tke_budget.py) or None for raw m^2/s^3; mask: bool (nx, ny, nz), default interior_mask.
    level_mean=True averages the residual over the masked columns of each level first (the horizontally averaged
    budget), which removes most of the sampling noise of 15-snapshot averages."""
    if mask is None:
        mask = interior_mask(residual.shape[1:], device=residual.device)
    r = residual if scale is None else residual / scale.to(residual)
    if level_mean:
        m = mask.to(r)
        r = (r * m).sum((1, 2)) / m.sum((0, 1)).clamp_min(1.0)            # (n, nz)
        return r[:, mask.any((0, 1))].pow(2).mean()
    return r[:, mask].pow(2).mean()


def stress_pair_terms(stress, mean_uvw, e_sgs_32, height, grid: TileGrid, physics: PhysicsConfig = PhysicsConfig(),
                      dt: float = 900.0):
    """Reduced equation from window normal stresses (the normal-stress FNO): storage + advection + dissipation.
    stress (2n, 3, nx, ny, nz) u'u' v'v' w'w'; mean_uvw (2n, 3, ...); e_sgs_32 (2n, ...); first half window k of each
    tile, second half window k + 1 (as pair_terms). Each term (n, ...), averaged over the two windows; storage
    = (<e>_k+1 - <e>_k) / dt."""
    e = 0.5 * stress.float().sum(1)
    d = (grid.ddx, grid.ddy, grid.ddz)
    adv = sum(mean_uvw[:, j].float() * d[j](e) for j in range(3))
    diss = C_EPS * e_sgs_32.float() / filter_width(grid, height, physics)
    n = e.shape[0] // 2
    out = {"storage": (e[n:] - e[:n]) / dt, "advection": 0.5 * (adv[:n] + adv[n:]),
           "dissipation": 0.5 * (diss[:n] + diss[n:])}
    out["residual"] = tke_residual(out, "reduced")
    return out
