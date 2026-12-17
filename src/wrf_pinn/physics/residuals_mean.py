"""Residuals of the 15-minute mean governing equations (``--mean-physics``).

The network's outputs are read as window means. Each residual is the model part,
differentiated exactly through the network (first-order ``Jet``), plus the FE part
precomputed on the grid by ``wrf_pinn.data.mean_case`` (storage, fluctuation fluxes,
correlations, SGS). See that module for the equations and units.
"""

from __future__ import annotations

import torch

from wrf_pinn.config.physics import DEFAULT_PHYSICS, PhysicsConfig
from wrf_pinn.config.scaling import DEFAULT_RESIDUAL_SCALING, ResidualScalingConfig
from wrf_pinn.data.mean_case import MEAN_EQUATIONS
from wrf_pinn.physics.taylor import Jet

TensorDict = dict[str, torch.Tensor]


def _physical(out: Jet, name: str, physics: PhysicsConfig, scaling: ResidualScalingConfig) -> Jet:
    j = out.column(physics.variable_index(name))
    s = getattr(scaling, name)
    return Jet(s.offset + s.scale * j.v, s.scale * j.d)


def mean_model_terms(out: Jet, ratio: torch.Tensor, rho_h: torch.Tensor,
                     physics: PhysicsConfig = DEFAULT_PHYSICS,
                     scaling: ResidualScalingConfig = DEFAULT_RESIDUAL_SCALING) -> TensorDict:
    """Model part of each mean equation, (n, 1) each, from the state jet ``out`` (the
    network's normalized outputs with derivatives in physical x, y, z[, t]).
    ``ratio`` is the FE <rho_d / rho_m>, ``rho_h`` the base-state density, both (n, 1)."""
    u, v, w, theta, p_prime, q_v, rho = (
        _physical(out, name, physics, scaling)
        for name in ("u", "v", "w", "theta", "p_prime", "q_v", "rho_d"))
    g = physics.constants.gravity
    ru, rv, rw = rho * u, rho * v, rho * w
    div = lambda fx, fy, fz: fx.d[0] + fy.d[1] + fz.d[2]
    rho_m_prime = rho.v * (1.0 + q_v.v * physics.q_v_to_kg_per_kg) - rho_h
    return {
        "mass": div(ru, rv, rw),
        "x_momentum": div(ru * u, rv * u, rw * u) + ratio * p_prime.d[0],
        "y_momentum": div(ru * v, rv * v, rw * v) + ratio * p_prime.d[1],
        "z_momentum": div(ru * w, rv * w, rw * w) + ratio * (p_prime.d[2] + g * rho_m_prime),
        "potential_temperature": div(ru * theta, rv * theta, rw * theta),
        "water_vapor": div(ru * q_v, rv * q_v, rw * q_v),
    }


def mean_residuals(out: Jet, source: torch.Tensor, ratio: torch.Tensor, rho_h: torch.Tensor,
                   physics: PhysicsConfig = DEFAULT_PHYSICS,
                   scaling: ResidualScalingConfig = DEFAULT_RESIDUAL_SCALING) -> TensorDict:
    """Model part + FE part (``source`` (n, 6), MEAN_EQUATIONS order) of each equation."""
    model = mean_model_terms(out, ratio, rho_h, physics, scaling)
    return {name: model[name] + source[:, i:i + 1] for i, name in enumerate(MEAN_EQUATIONS)}


def mean_surface_residuals(u1: torch.Tensor, v1: torch.Tensor, theta1: torch.Tensor,
                           surface: torch.Tensor) -> TensorDict:
    """Mean surface-layer residuals at first-level columns from the predicted physical
    <u_1>, <v_1>, <theta_1> (n, 1) and the FE columns ``surface`` (n, 8) of
    mean_case.SURFACE_COLUMNS: <tau_i3> = -(A <u_i,1> + B_i) and <tau_theta3>/c_p =
    C - D <theta_1>, each minus FE's own mean surface flux."""
    A, Bx, By, rx, ry, C, D, rh = surface.split(1, dim=1)
    return {
        "surface_stress_xz": -(A * u1 + Bx) - rx,
        "surface_stress_yz": -(A * v1 + By) - ry,
        "surface_heat_flux": (C - D * theta1) - rh,
    }
