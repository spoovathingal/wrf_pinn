"""Physics configuration for simplified Cartesian WRF PINN residuals.

This file describes which physical terms are active. It does not implement the
residual equations; the physics package will consume this configuration later.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Literal


CoordinateSystem = Literal["local_cartesian"]
PhysicsVariable = Literal["u", "v", "w", "theta", "p_prime", "q_v", "e_sgs", "rho_d"]
ResidualName = Literal["mass", "x_momentum", "y_momentum", "z_momentum",
                       "potential_temperature","water_vapor"]

@dataclass(frozen=True)
class PhysicalConstants:
    """Standard atmospheric physical constants.

    These constants are available to future residual and diagnostic modules.
    They are not automatically active; ``PhysicsConfig`` switches decide which
    physical terms are included in a particular experiment.
    """

    gravity: float = 9.81
    dry_air_gas_constant: float = 287.04
    water_vapor_gas_constant: float = 461.6
    dry_air_specific_heat_cp: float = 1005.04
    dry_air_specific_heat_cv: float = 718.0
    reference_pressure: float = 100000.0
    earth_rotation_rate: float = 7.2921e-5
    earth_radius: float = 6370000.0
    # K_m training not active not but to be implemented in future
    eddy_viscosity_min: float = 0.0       # K_m lower bound [m^2/s]
    eddy_viscosity_max: float = 100.0     # K_m upper bound [m^2/s]
    eddy_viscosity_initial: float = 0.003853  # Initial guess only [m^2/s]
    von_karman_constant: float = 0.4 # kappa
    surface_roughness_length: float = 0.1  # z_0
    surface_reference_height: float = 7 # z_1
    # Check k_m positivity | numeric
    def __post_init__(self) -> None:
        values = {
            "eddy_viscosity_min": self.eddy_viscosity_min,
            "eddy_viscosity_max": self.eddy_viscosity_max,
            "eddy_viscosity_initial": self.eddy_viscosity_initial,
        }

        for name, value in values.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite; got {value}.")

        if self.eddy_viscosity_min < 0.0:
            raise ValueError(
                "eddy_viscosity_min must be nonnegative; "
                f"got {self.eddy_viscosity_min}."
            )

        if self.eddy_viscosity_max <= self.eddy_viscosity_min:
            raise ValueError(
                "eddy_viscosity_max must be greater than "
                "eddy_viscosity_min."
            )

        if not (
            self.eddy_viscosity_min
            < self.eddy_viscosity_initial
            < self.eddy_viscosity_max
        ):
            raise ValueError(
                "eddy_viscosity_initial must lie between "
                "eddy_viscosity_min and eddy_viscosity_max."
            )
    @property
    def gamma(self) -> float:
        """Return c_p / c_v."""

        return (self.dry_air_specific_heat_cp / self.dry_air_specific_heat_cv)

    @property
    def kappa(self) -> float:
        """Return R_d / c_p for dry air."""

        return self.dry_air_gas_constant / self.dry_air_specific_heat_cp

    @property
    def epsilon(self) -> float:
        """Return R_d / R_v for dry air and water vapor."""

        return self.dry_air_gas_constant / self.water_vapor_gas_constant


@dataclass(frozen=True)
class PhysicsConfig:
    """Configuration for reduced moist Cartesian equations with SGS closure.

    Eight fields are predicted, including positive SGS TKE. Six PDE residuals
    constrain mass, momentum, potential temperature, and water vapor.

    TKE enters the diagnostic SGS stresses and diffusivities, but has no
    separate transport-equation residual.
    """

    coordinate_system: CoordinateSystem = "local_cartesian"
    active_variables: tuple[PhysicsVariable, ...] = ("u", "v", "w", "theta",
                                                "p_prime", "q_v", "e_sgs", "rho_d")
    residuals: tuple[ResidualName, ...] = (
        "mass",
        "x_momentum",
        "y_momentum",
        "z_momentum",
        "potential_temperature",
        "water_vapor",
    )
    include_coriolis: bool = False
    include_gravity: bool = True
    include_pressure_gradient: bool = True
    include_temperature: bool = True
    include_moisture: bool = True
    include_turbulence: bool = True
    include_microphysics: bool = False
    forcing_is_zero: bool = True
    constants: PhysicalConstants = PhysicalConstants()

    # Multiplier taking the data's q_v to kg/kg for the thermodynamics
    # (1e-3 when the data is g/kg, as FastEddy writes it).
    q_v_to_kg_per_kg: float = 1.0

    # Native FE horizontal grid spacing in metres, not tile/subsample spacing.
    sgs_dx: float = 50.0
    sgs_dy: float = 50.0

    # Native reference-level centre heights in metres, before terrain
    # compression. These already include vertical stretching. from the BNF
    # 50 m parent grid (FE_ASR.1800000): 90 levels, the last one at the model top.
    sgs_reference_z: tuple[float, ...] = (
        2.503676, 7.526043, 12.593458, 17.735953, 22.983560, 28.366311,
        33.914237, 39.657371, 45.625744, 51.849389, 58.358338, 65.182622,
        72.352273, 79.897324, 87.847806, 96.233751, 105.085192, 114.432159,
        124.304686, 134.732803, 145.746544, 157.375939, 169.651021, 182.601823,
        196.258374, 210.650709, 225.808858, 241.762853, 258.542728, 276.178512,
        294.700239, 314.137941, 334.521649, 355.881395, 378.247211, 401.649129,
        426.117181, 451.681400, 478.371816, 506.218463, 535.251371, 565.500573,
        596.996101, 629.767986, 663.846261, 699.260958, 736.042109, 774.219744,
        813.823898, 854.884600, 897.431884, 941.495782, 987.106324, 1034.293544,
        1083.087473, 1133.518143, 1185.615586, 1239.409834, 1294.930918, 1352.208872,
        1411.273726, 1472.155513, 1534.884265, 1599.490014, 1666.002791, 1734.452629,
        1804.869559, 1877.283613, 1951.724824, 2028.223223, 2106.808843, 2187.511714,
        2270.361870, 2355.389342, 2442.624162, 2532.096362, 2623.835974, 2717.873030,
        2814.237561, 2912.959601, 3014.069180, 3117.596331, 3223.571085, 3332.023475,
        3442.983532, 3556.481289, 3672.546778, 3791.210029, 3912.501076, 4036.449964)

    # Record the spacing rule in checkpoints. The cropped-top rule is approximate.
    # Interior spacing: (z[k+1] - z[k-1]) / 2. Bottom: z[1] - z[0],
    # Cropped top: (3*z[-1] - 4*z[-2] + z[-3]) / 2, an approximation.
    sgs_vertical_edge_policy: Literal[
        "linear_bottom_quadratic_top"] = "linear_bottom_quadratic_top"

    # FastEddy diagnostic SGS closure.
    sgs_mixing_coefficient: float = 0.10          # c_k
    stable_mixing_length_coefficient: float = 0.76
    minimum_mixing_length: float = 0.01           # m

    # Leaf drag, rho_d * c_d * LAD * |U| * u_i (public FastEddy default).
    canopy_drag_coefficient: float = 0.15

    def __post_init__(self) -> None:
        for name in ("sgs_dx", "sgs_dy"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")

        if self.sgs_vertical_edge_policy != "linear_bottom_quadratic_top":
            raise ValueError("Unsupported sgs_vertical_edge_policy.")

        # Keep the frozen config immutable/hashable even if loaded from a list.
        reference_z = tuple(float(z) for z in self.sgs_reference_z)
        object.__setattr__(self, "sgs_reference_z", reference_z)

        if len(reference_z) < 3:
            raise ValueError("sgs_reference_z must contain at least 3 levels.")

        if any(not math.isfinite(z) or z < 0.0 for z in reference_z):
            raise ValueError(
                "sgs_reference_z must contain finite, nonnegative heights."
            )

        if any(b <= a for a, b in zip(reference_z, reference_z[1:])):
            raise ValueError("sgs_reference_z must be strictly increasing.")

        top_spacing = (3.0 * reference_z[-1] - 4.0 * reference_z[-2]
            + reference_z[-3]) / 2.0

        if not math.isfinite(top_spacing) or top_spacing <= 0.0:
            raise ValueError(
                "Estimated top reference spacing must be finite and positive."
            )

    @property
    def state_dim(self) -> int:
        """Number of predicted state variables, including SGS TKE"""
        return len(self.active_variables)

    @property
    def residual_dim(self) -> int:
        """Number of residual equations produced by this physics config."""
        return len(self.residuals)

    def variable_index(self, name: PhysicsVariable) -> int:
        """Return the active-state column index for a physics variable."""
        return self.active_variables.index(name)

    def residual_index(self, name: ResidualName) -> int:
        """Return the residual column index for a residual equation."""
        return self.residuals.index(name)


DEFAULT_PHYSICS = PhysicsConfig()
