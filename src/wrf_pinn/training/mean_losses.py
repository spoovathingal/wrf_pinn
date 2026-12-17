"""The mean-equation PDE and surface losses (``--mean-physics``), called by
``train_conditional._batch_losses`` in place of the instantaneous ones.

``stack_mean`` packs each case's ``mean_fields`` (data.mean_case) into two CaseBatch
tensors, one row per grid node and one per first-level column:

mean_nodes   (n_nodes, 12): model x, y, z | source (6, MEAN_EQUATIONS) | ratio | rho_h | valid
mean_surface (n_cols, 11):  model x, y, z of the first level | SURFACE_COLUMNS (8)

Every case has the same grid, so each case owns n_nodes / k consecutive rows.
"""

from __future__ import annotations

import torch

from wrf_pinn.data.conditional_case import prepare_terrain, terrain_at
from wrf_pinn.data.mean_case import MEAN_EQUATIONS
from wrf_pinn.physics.residuals_mean import mean_residuals, mean_surface_residuals
from wrf_pinn.physics.taylor import taylor_forward

N_NODE_COLUMNS, N_SURFACE_COLUMNS = 12, 11


def _model_coords(coords: torch.Tensor, case, cfg) -> torch.Tensor:
    """Source-normalized (n, 4) points -> model-normalized (x, y, z) as stack_cases does."""
    def affine(scaling):
        names = ("x", "y", "z", "t")
        return (torch.tensor([getattr(scaling, n).offset for n in names]),
                torch.tensor([getattr(scaling, n).scale for n in names]))
    s_off, s_scale = affine(cfg.source_scaling)
    m_off, m_scale = affine(cfg.scaling)
    xy = torch.tensor([cfg.terrain_xy_scale, cfg.terrain_xy_scale, 1.0])
    grid = prepare_terrain(torch.as_tensor(case.terrain, dtype=torch.float32) * xy)
    physical = coords.double() * s_scale + s_off
    h = terrain_at(physical[:, 0].float(), physical[:, 1].float(), *grid)[0].double()
    physical[:, 2] = h + physical[:, 2] * (1.0 - h / cfg.terrain_top_height)
    return ((physical - m_off) / m_scale)[:, :3].float()


def empty_mean() -> dict:
    """The CaseBatch mean members when --mean-physics is off."""
    return {"mean_nodes": torch.zeros(0, N_NODE_COLUMNS),
            "mean_surface": torch.zeros(0, N_SURFACE_COLUMNS)}


def stack_mean(cases: list, cfg) -> dict:
    """The CaseBatch mean members of torch cases read by data.mean_case.read_mean_case."""
    nodes, surface = [], []
    for c in cases:
        f = c.mean_fields
        if f is None:
            raise ValueError(f"{c.name}: --mean-physics needs cases read by read_mean_case.")
        ic = torch.as_tensor(c.initial_coords)
        xyz = _model_coords(ic, c, cfg)                       # grid nodes, x slow, z fast
        n_col = f["surface"].shape[0]
        nz = ic.shape[0] // n_col
        nodes.append(torch.cat([xyz, f["source"], f["ratio"], f["rho_h"], f["valid"]], dim=1))
        surface.append(torch.cat([xyz[::nz], f["surface"]], dim=1))   # level 0 of each column
    return {"mean_nodes": torch.cat(nodes), "mean_surface": torch.cat(surface)}


def _times(b, k: int, n: int, like: torch.Tensor) -> torch.Tensor:
    """(k * n, 1) model times drawn uniformly in each case's lead span (the mean is the
    same at every time; the network still takes t as an input)."""
    lo, hi = b.box_lo[:, 3:4], b.box_hi[:, 3:4]                 # source t == model t
    u = torch.rand((k, n), device=like.device, dtype=like.dtype)
    return (lo + u * (hi - lo)).reshape(-1, 1)


def mean_pde_loss(model, b, cfg, scaling, fns, *, raw_mse: "dict | None" = None) -> torch.Tensor:
    """Mean of the cfg.pde_equations mean-residual MSEs (scaled by cfg.pde_residual_scales)
    at cfg.n_collocation random grid nodes per case, interior nodes only."""
    k, n = b.k, cfg.n_collocation
    per_case = b.mean_nodes.shape[0] // k
    first = torch.arange(k, device=b.mean_nodes.device)[:, None] * per_case
    idx = (first + torch.randint(per_case, (k, n), device=first.device)).reshape(-1)
    rows = b.mean_nodes[idx]
    coll = torch.cat([rows[:, :3], _times(b, k, n, rows)], dim=1)
    taylor = fns.taylor if fns is not None else taylor_forward
    out = taylor(model.net, coll, b.z, scaling.coordinate_scales(), second=False, sizes=n,
                 output_config=model.config)
    res = mean_residuals(out, rows[:, 3:9], rows[:, 9:10], rows[:, 10:11],
                         physics=cfg.physics, scaling=scaling)
    valid = rows[:, 11:12]
    count = valid.sum().clamp_min(1.0)
    if raw_mse is not None:
        raw_mse.update({name: (r.detach().square() * valid).sum() / count for name, r in res.items()})
    return torch.stack([((res[name] / cfg.pde_residual_scales.scale_for(name)).square() * valid).sum()
                        / count for name in cfg.pde_equations]).mean()


def mean_surface_loss(model, b, cfg, scaling, fns, *, raw_mse: "dict | None" = None) -> torch.Tensor:
    """Mean surface-layer stress and heat-flux residual MSEs at every first-level column,
    scaled by cfg.surface_stress_xz_scale, surface_stress_yz_scale and surface_heat_flux_scale."""
    k = b.k
    n = b.mean_surface.shape[0] // k
    rows = b.mean_surface
    coords = torch.cat([rows[:, :3], _times(b, k, n, rows)], dim=1)
    forward = fns.forward if fns is not None else model
    state = forward(coords, b.z, n)
    phys = lambda name, i: getattr(scaling, name).offset + getattr(scaling, name).scale * state[:, i:i + 1]
    iu, iv, ith = (cfg.physics.variable_index(name) for name in ("u", "v", "theta"))
    res = mean_surface_residuals(phys("u", iu), phys("v", iv), phys("theta", ith), rows[:, 3:])
    if raw_mse is not None:
        raw_mse.update({name: r.detach().square().mean() for name, r in res.items()})
        raw_mse["no_penetration_w"] = torch.zeros((), device=rows.device)   # no mean term for it
    scales = {"surface_stress_xz": cfg.surface_stress_xz_scale,
              "surface_stress_yz": cfg.surface_stress_yz_scale,
              "surface_heat_flux": cfg.surface_heat_flux_scale}
    return torch.stack([(r / scales[name]).square().mean() for name, r in res.items()]).mean()


__all__ = ["MEAN_EQUATIONS", "empty_mean", "stack_mean", "mean_pde_loss", "mean_surface_loss"]
