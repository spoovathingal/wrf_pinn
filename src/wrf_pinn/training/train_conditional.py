"""Train one shared ConditionalModel across a batch of cases on the five losses."""

from __future__ import annotations

import sys
import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields, asdict, replace
from functools import partial
from functools import lru_cache
from pathlib import Path

import torch
import torch.distributed as dist
from torch.profiler import record_function
from torch import nn

from wrf_pinn.data.conditional_case import (
    ConditionalCase, COORD_NAMES, STATE_VARS, read_conditional_case,prepare_terrain, terrain_at,
)
from wrf_pinn.config.physics import DEFAULT_PHYSICS, PhysicsConfig
from wrf_pinn.config.scaling import DEFAULT_RESIDUAL_SCALING, ResidualScalingConfig
from wrf_pinn.physics.residuals_pde import (
    cartesian_zero_forcing_residuals, cartesian_zero_forcing_residuals_taylor,
)
from wrf_pinn.physics.residuals_boundary import (
    no_penetration_z_wall_residuals, _inferred_skin_theta, _skin_theta_from_tskin,
    _surface_layer_transfer_coefficients)
from wrf_pinn.training.loss_weights import METHODS, GradBalance
from wrf_pinn.physics.taylor import Jet, coordinate_jet, taylor_forward, transform_state_jet
from wrf_pinn.models.conditional import (
    ConditionalModelConfig, inverse_transform_state, transform_state_output)
from wrf_pinn.training.provenance import run_manifest, write_event
from wrf_pinn.training.losses import PDEResidualScales
from wrf_pinn.physics.grid_geometry import sgs_filter_width, terrain_height_jet
#: the losses of the conditional PINN, in order (data_gradient and spectral only when their weight is set).
LOSS_NAMES: tuple[str, ...] = ("data", "initial", "flow_boundary", "pde", "surface", "data_gradient", "spectral")
PDE_RAW_NAMES = ("mass", "x_momentum", "y_momentum", "z_momentum",
    "potential_temperature", "water_vapor")
SURFACE_RAW_NAMES = ("surface_stress_xz", "surface_stress_yz",
    "surface_heat_flux", "no_penetration_w")
RAW_RESIDUAL_NAMES = PDE_RAW_NAMES + SURFACE_RAW_NAMES

@dataclass
class ConditionalHistory:
    """Per-epoch loss history (one list per loss name)."""

    total: list[float] = field(default_factory=list)
    data: list[float] = field(default_factory=list)
    initial: list[float] = field(default_factory=list)
    flow_boundary: list[float] = field(default_factory=list)
    pde: list[float] = field(default_factory=list)
    surface: list[float] = field(default_factory=list)
    data_gradient: list[float] = field(default_factory=list)
    spectral: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class ConditionalTrainConfig:
    epochs: int = 2000
    stop_epoch: int | None = None   # end early here; the lr schedule still spans epochs
    loss_weights: str = "fixed"     # key of loss_weights.METHODS
    optimizer: str = "adam"         # adam, adamw or soap
    batch_cases: int = 4          # cases drawn per step (per process when distributed)
    #: cases per forward/backward pass; gradients accumulate over the step's
    #: passes, so the math matches one pass over batch_cases. 0 = whole batch.
    cases_per_pass: int = 0
    readers: int = 8              # threads reading cases in lazy mode
    learning_rate: float = 1e-3
    #: cosine-decay the learning rate to this value by the last epoch. None = constant.
    learning_rate_min: "float | None" = None
    weight_data: float = 1.0
    weight_initial: float = 1.0
    weight_flow_boundary: float = 1.0
    weight_pde: float = 1.0
    weight_surface: float = 1.0
    #: spatial gradient of the prediction against the simulation's (_data_gradient_loss); 0 = off.
    weight_data_gradient: float = 0.0
    #: log horizontal energy spectrum of the prediction against the simulation's (_spectral_loss); 0 = off.
    weight_spectral: float = 0.0
    n_collocation: int = 2048     # PDE collocation points per case per step
    #: where PDE points go in each case's box: 'uniform' (new draws each step),
    #: 'squared-height' (same, height draw squared: more points near the ground) or
    #: 'fixed-grid' (n_collocation simulation grid nodes, drawn once, reused every step) or
    #: 'grid' (n_collocation simulation grid nodes, drawn anew every step and case)
    collocation: str = "uniform"
    #: the PDE residuals in the loss (subset of PDE_RAW_NAMES); all six are still logged.
    pde_equations: tuple[str, ...] = PDE_RAW_NAMES
    n_wall: int = 512             # surface/wall points per case per step
    grad_clip_norm: float = 1.0   # clip grads (PINN PDE gradients can spike)
    #: affine scaling (physical = offset + scale*normalized) for the residuals,
    #: built from the pre-processor's normalization recipe.
    #: Model coordinate/state normalization, supplied explicitly for training.
    #: None is rejected when training or stacking cases.
    scaling: "ResidualScalingConfig | None" = None
    #: SOURCE normalization: saved NPZ coordinates -> source units.
    source_scaling: "ResidualScalingConfig | None" = None

    pde_residual_scales: PDEResidualScales = PDEResidualScales(
        mass=0.01055433, x_momentum=0.123516, y_momentum=0.1609373,
        z_momentum=0.1284609, potential_temperature=3.118683,
        water_vapor=0.03973627,
    )
    #: Source z is always the stretched FE reference height before compression.
    #: FE terrain-compression height in metres (BNF 50 m parent grid).
    terrain_top_height: float = 4036.45

    #: Skin theta of the surface layer: 'flux' (the value that reproduces the case's htFlux)
    #: or 'tskin' (the case's skin temperature, when it has one).
    skin_temperature: str = "flux"

    #: First FE reference-level height before terrain compression, in metres.
    fe_surface_reference_z: float = DEFAULT_PHYSICS.sgs_reference_z[0]

    #: physics for the residuals; carries the q_v unit conversion.
    physics: PhysicsConfig = DEFAULT_PHYSICS
    #: flux (fricVel, htFlux) offset/scale from the recipe, to un-normalize
    #: case.surface back to physical for the surface-layer residual.
    flux_offset: tuple[float, float] = (0.0, 0.0)
    flux_scale: tuple[float, float] = (1.0, 1.0)
    # Characteristic scales for physical boundary residuals.
    surface_stress_xz_scale: float = 0.05866764   # kg / (m s^2)
    surface_stress_yz_scale: float = 0.07587101   # kg / (m s^2)
    surface_heat_flux_scale: float = 0.06877512  # kg K / (m^2 s)
    no_penetration_scale: float = 0.3895873      # m / s

    log_every: int = 100
    device: str = "auto"
    seed: int = 0
    #: write a resumable checkpoint here every ``checkpoint_every`` epochs (plus a
    #: step-tagged copy); resume from it on start if it exists. None disables.
    checkpoint_path: "str | None" = None
    checkpoint_every: int = 100
    #: when True, time forward/backward/step per epoch (CUDA-synced) for profiling.
    profile: bool = False
    #: run the derivative-free forwards (data, initial, flow-boundary points) under
    #: bf16 autocast: their matmuls use bf16 tensor cores. The PDE and surface paths,
    #: which differentiate the network, stay in float32. Off by default.
    bf16_data: bool = False
    #: lazy mode: read and stack cases in this many DataLoader worker processes
    #: instead of threads in the training process, so case decoding does not compete
    #: with the training loop for the GIL. 0 = reader threads (``readers``).
    loader_workers: int = 0
    #: torch.compile the network forward, the first-order Taylor pass and the PDE
    #: residuals (fuses their many small elementwise kernels). The first steps pay
    #: the compile time. Off by default.
    compile: bool = False
    #: Optional JSONL optimization events; checkpoint provenance is always saved.
    events_path: "str | None" = None
    #: conditioning z read from each case: 'pod' coeffs or 'raw' fields (read_conditional_case).
    #: initial_from_targets: start each window at its first lead, all raw (no POD read).
    initial_from_targets: bool = False
    #: time_mean: train on each window's time mean (read_conditional_case); needs initial_from_targets.
    time_mean: bool = False
    latent: str = "pod"
    #: predict the change from the initial field: state = initial + (t - t0)/T * network.
    #: The initial field and its derivatives come from each case's ini_raw on the grid,
    #: so PDE points sit on grid nodes (at random times). Off: the network is the state.
    predict_change: bool = False
    #: metres per stored terrain x, y unit; must match the x, y conversion in source_scaling.
    terrain_xy_scale: float = 1.0
    #: the model's output transform (predict_change builds the initial field before it);
    #: train_conditional fills it from model.config.
    model_config: "ConditionalModelConfig | None" = None
    def __post_init__(self) -> None:
        if self.skin_temperature not in ("tskin", "flux"):
            raise ValueError("skin_temperature must be 'tskin' or 'flux'.")
        if not self.pde_equations or set(self.pde_equations) - set(PDE_RAW_NAMES):
            raise ValueError(f"pde_equations must be a non-empty subset of {PDE_RAW_NAMES}.")
        if (not math.isfinite(self.terrain_top_height) or self.terrain_top_height <= 0.0):
            raise ValueError("terrain_top_height must be finite and positive.")

        if (not math.isfinite(self.fe_surface_reference_z)
            or not 0.0 < self.fe_surface_reference_z < self.terrain_top_height
        ):
            raise ValueError(
                "fe_surface_reference_z must be finite and between zero and terrain_top_height."
            )

        if not math.isclose(self.fe_surface_reference_z, self.physics.sgs_reference_z[0],
            rel_tol=0.0, abs_tol=1.0e-6):
            raise ValueError("fe_surface_reference_z must match native FE z-index 0.")

        if self.physics.sgs_reference_z[-1] > self.terrain_top_height:
            raise ValueError(
                "SGS reference heights must not exceed terrain_top_height."
            )

def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _initial_targets(case: ConditionalCase) -> torch.Tensor:
    """Flatten the decoded initial field to (n_ic, n_state), matching initial_coords."""
    fields_ = [case.initial[v].transpose(0, 1).reshape(-1) for v in range(case.initial.shape[0])]
    return torch.stack(fields_, dim=1)


def _boundary_targets(case: ConditionalCase) -> torch.Tensor:
    """Flatten the decoded boundary field to (n_points, n_state), matching boundary_coords."""
    ns = case.boundary.shape[0]
    return torch.stack([case.boundary[v].reshape(-1) for v in range(ns)], dim=1)


@dataclass
class CaseBatch:
    """Several cases' points concatenated, so each loss is one forward pass. The
    ``*_sizes`` give each case's point count, in case order."""

    z: torch.Tensor
    interior: torch.Tensor
    targets: torch.Tensor
    target_mask: torch.Tensor
    initial_coords: torch.Tensor
    initial_targets: torch.Tensor
    boundary_coords: torch.Tensor
    boundary_targets: torch.Tensor
    surface: torch.Tensor
    surface_fe_state: torch.Tensor  # physical (N, 4): rho_d, u, v, theta
    surface_z0m: torch.Tensor       # physical (N, 1), metres
    surface_z0t: torch.Tensor       # physical (N, 1), metres; z0m where the case has no z0t
    surface_theta_skin: torch.Tensor  # physical (N, 1), K
    terrain_x: torch.Tensor
    terrain_y: torch.Tensor
    terrain_h: torch.Tensor
    surface_geometry: torch.Tensor  # physical h, dh/dx, dh/dy per surface row
    canopy: torch.Tensor          # physical (k, n_times, n_levels + 1, nx, ny, 3), top level zero; empty without canopy
    canopy_time: torch.Tensor     # (k, n_times) snapshot times, seconds
    box_lo: torch.Tensor          # (k, n_coord) interior bounding box, for collocation
    box_hi: torch.Tensor
    interior_sizes: torch.Tensor
    initial_sizes: torch.Tensor
    boundary_sizes: torch.Tensor
    surface_sizes: torch.Tensor
    # predict_change only (empty otherwise): initial field at the grid nodes, its spatial
    # first (3) and second (6, PAIRS order) derivatives, node model coords (x, y, z), each
    # point set's node index, and per case t0 and window length in model-normalized time.
    base_v: torch.Tensor
    base_d: torch.Tensor
    base_h: torch.Tensor
    node_coords: torch.Tensor
    node_sizes: torch.Tensor
    interior_node: torch.Tensor
    initial_node: torch.Tensor
    boundary_node: torch.Tensor
    surface_node: torch.Tensor
    t0: torch.Tensor
    span: torch.Tensor

    @property
    def k(self) -> int:
        return self.z.shape[0]

    def to(self, device: torch.device) -> "CaseBatch":
        return CaseBatch(**{f.name: getattr(self, f.name).to(device, non_blocking=True)
                            for f in fields(self)})

    def pin(self) -> "CaseBatch":
        return CaseBatch(**{f.name: getattr(self, f.name).pin_memory() for f in fields(self)})

    pin_memory = pin  # what DataLoader(pin_memory=True) calls on custom batch types

def _source_height_to_altitude(z_source, h, cfg):
    """Convert source height in metres to physical altitude in metres."""
    return h + z_source * (1.0 - h / cfg.terrain_top_height)

def _validate_local_sgs_bounds(case, grid, surface_h, cfg, source_off, source_scale):
    """Validate a case's SGS query domain on CPU before GPU training."""

    physical = case.interior * source_scale + source_off
    lo, hi = physical.amin(dim=0), physical.amax(dim=0)
    xs, ys, _ = grid

    # Include terrain-cell corners inside the PDE rectangle and
    # intersections with its edges. Bilinear terrain extrema occur here.
    xs = torch.unique(torch.cat((
        xs[(xs >= lo[0]) & (xs <= hi[0])],
        lo[0:1],
        hi[0:1],
    )))
    ys = torch.unique(torch.cat((
        ys[(ys >= lo[1]) & (ys <= hi[1])],
        lo[1:2],
        hi[1:2],
    )))
    xx, yy = torch.meshgrid(xs, ys, indexing="ij")
    heights = terrain_at(xx, yy, *grid)[0]

    h_bounds = torch.stack(
        (heights.min(), heights.max())
    )[:, None].expand(2, 2)

    source_z = torch.stack(
        (lo[2], hi[2])
    )[None, :].expand(2, 2)

    altitude = _source_height_to_altitude(source_z, h_bounds, cfg)

    tolerance = 16.0 * torch.finfo(altitude.dtype).eps * cfg.terrain_top_height

    if bool((altitude < h_bounds - tolerance).any()):
        raise ValueError(f"{case.name}: PDE sampling would extend below terrain.")

    try:
        sgs_filter_width(altitude.reshape(-1, 1), h_bounds.reshape(-1, 1),
            cfg.physics, cfg.terrain_top_height)

        # Surface closure extends the first cell's spacing down to Z=h.
        wall_h = surface_h.reshape(-1, 1)
        sgs_filter_width(wall_h, wall_h, cfg.physics, cfg.terrain_top_height)
    except ValueError as exc:
        raise ValueError(f"{case.name}: invalid SGS geometry: {exc}") from exc

def _validate_case_state(
    case: ConditionalCase,
    scaling: ResidualScalingConfig,
) -> None:
    """Require eight state variables and valid density observations."""
    if tuple(case.state_vars) != STATE_VARS:
        raise ValueError(f"{case.name}: expected state variables {STATE_VARS}.")

    n_state = len(STATE_VARS)

    if case.targets.shape != (case.interior.shape[0], n_state):
        raise ValueError(
            f"{case.name}: targets must have one row per interior point and {n_state} columns.")

    if case.target_mask.shape != case.targets.shape:
        raise ValueError(f"{case.name}: target_mask must match targets.")

    if case.initial.ndim != 3 or case.initial.shape[0] != n_state:
        raise ValueError(
            f"{case.name}: initial must have shape ({n_state}, nz, nx*ny).")

    if case.boundary.ndim != 4 or case.boundary.shape[0] != n_state:
        raise ValueError(
            f"{case.name}: boundary must have shape ({n_state}, n_faces, n_times, face_len).")

    i = STATE_VARS.index("rho_d")

    if not bool((case.target_mask[:, i] == 1).all()):
        raise ValueError(f"{case.name}: every interior target must include measured rho_d.")

    for name, normalized in (
        ("targets", case.targets[:, i]),
        ("initial", case.initial[i]),
        ("boundary", case.boundary[i]),
    ):
        physical = (scaling.rho_d.offset + scaling.rho_d.scale * normalized)
        if not bool((torch.isfinite(physical) & (physical > 0.0)).all()):
            raise ValueError(f"{case.name}: {name} contains non-finite or nonpositive physical rho_d.")

def _node_index(points: torch.Tensor, axes: list[torch.Tensor]) -> torch.Tensor:
    """Flat index (first axis slowest) of the grid node at each point; ``points`` are
    (n, len(axes)) source-normalized coords that must sit on the node ``axes``."""
    idx = torch.zeros(points.shape[0], dtype=torch.long)
    for a, ax in enumerate(axes):
        i = torch.searchsorted((ax[1:] + ax[:-1]) / 2, points[:, a].contiguous())
        if (ax[i] - points[:, a]).abs().max() > 1e-4 * (ax[-1] - ax[0]):
            raise ValueError("predict_change: points are not on the case grid.")
        idx = idx * len(ax) + i
    return idx


def _grid_derivatives(f: torch.Tensor, X: torch.Tensor, Y: torch.Tensor, Z: torch.Tensor
                      ) -> tuple[torch.Tensor, torch.Tensor]:
    """Spatial first (3, ...) and second (6, ..., PAIRS order) derivatives of grid fields
    f (nx, ny, nz, c) by central differences, in physical coordinates of a terrain-following
    grid: node (i, j, k) sits at X(i), Y(j), Z(i, j, k)."""
    g = lambda a, d: torch.gradient(a, dim=d)[0]
    xi, yj = g(X, 0)[..., None], g(Y, 1)[..., None]
    zi, zj, zk = (g(Z, d)[..., None] for d in range(3))

    def grad(a):
        az = g(a, 2) / zk
        return (g(a, 0) - zi * az) / xi, (g(a, 1) - zj * az) / yj, az

    fx, fy, fz = grad(f)
    (fxx, fxy, fxz), (_, fyy, fyz), (_, _, fzz) = grad(fx), grad(fy), grad(fz)
    return torch.stack([fx, fy, fz]), torch.stack([fxx, fyy, fzz, fxy, fxz, fyz])


def _with_initial(net: Jet, s: torch.Tensor, ds: torch.Tensor, v0: torch.Tensor,
                  d0: torch.Tensor, h0: "torch.Tensor | None" = None) -> Jet:
    """Jet of initial + s * net with s = (t - t0)/T: the initial field is steady, so d/dt
    is s * dnet/dt + ds/dt * net. ``s``, ``ds`` are (n, 1); v0 (n, c), d0 (3, n, c), h0 (6, n, c)."""
    d = torch.cat([d0 + s * net.d[:3], (s * net.d[3] + ds * net.v)[None]])
    return Jet(v0 + s * net.v, d, None if net.h is None else h0 + s * net.h)


def _initial_grids(cases, initial, interior, model_off, model_scale,
                   output_config: ConditionalModelConfig) -> dict:
    """The predict_change members of a CaseBatch (see CaseBatch). ``initial``/``interior``
    are the cases' model-normalized initial and interior coords. The initial field is
    taken back through the model's output transform (raw space) before differencing."""
    out = {k: [] for k in ("base_v", "base_d", "base_h", "node_coords", "interior_node",
                           "initial_node", "boundary_node", "surface_node", "t0", "span")}
    n_seen = 0
    for c, ini, inner in zip(cases, initial, interior):
        if c.initial_raw is None:
            raise ValueError(f"{c.name}: predict_change needs ini_raw (a --keep-raw case).")
        src = c.initial_coords
        axes = [torch.unique(src[:, a]) for a in range(3)]
        nx, ny, nz = (len(a) for a in axes)
        if not torch.equal(_node_index(src[:, :3], axes), torch.arange(len(src))):
            raise ValueError(f"{c.name}: initial points are not the grid in (x, y, z) order.")
        n_state = c.initial_raw.shape[0]
        f = inverse_transform_state(c.initial_raw.permute(2, 1, 0).reshape(-1, n_state),
                                    output_config).reshape(nx, ny, nz, n_state)
        phys = (ini[:, :3] * model_scale[:3] + model_off[:3]).reshape(nx, ny, nz, 3)
        d, h = _grid_derivatives(f, phys[..., 0], phys[..., 1], phys[..., 2])
        out["base_v"].append(f.reshape(-1, n_state))
        out["base_d"].append(d.reshape(3, -1, n_state))
        out["base_h"].append(h.reshape(6, -1, n_state))
        out["node_coords"].append(ini[:, :3])
        out["interior_node"].append(_node_index(c.interior[:, :3], axes) + n_seen)
        out["initial_node"].append(torch.arange(len(src)) + n_seen)
        out["boundary_node"].append(_node_index(c.boundary_coords.reshape(-1, 4)[:, :3], axes) + n_seen)
        surface_xy = c.surface.reshape(-1, c.surface.shape[-1])[:, :2]
        out["surface_node"].append(_node_index(surface_xy, axes[:2]) * nz + n_seen)
        out["t0"].append(ini[0, 3])
        out["span"].append(inner[:, 3].max() - ini[0, 3])
        n_seen += len(src)
    batch = {k: torch.cat(v, dim=1 if k in ("base_d", "base_h") else 0) for k, v in out.items()
             if k not in ("t0", "span")}
    batch["t0"], batch["span"] = torch.stack(out["t0"]), torch.stack(out["span"])
    batch["node_sizes"] = torch.tensor([len(c.initial_coords) for c in cases], dtype=torch.long)
    return batch


def _surface_q_v(c: ConditionalCase, scaling) -> torch.Tensor:
    """First-level q_v (n_times * n_surface, 1) of the case's own fields, in data units.
    Needs the interior on the full initial grid at every lead, surface points in its x, y order."""
    nt, ns = c.surface.shape[:2]
    nz = c.initial.shape[1]
    if c.interior.shape[0] != (nt - 1) * ns * nz or not torch.equal(
            c.initial_coords[::nz, :2], c.surface[0, :, :2]):
        raise ValueError(f"{c.name}: surface_tskin needs surface points on the full case grid.")
    i = STATE_VARS.index("q_v")
    if not bool((c.target_mask[::nz, i] == 1).all()):
        raise ValueError(f"{c.name}: surface_tskin needs measured q_v at the first level.")
    q = torch.cat((c.initial[i, 0], c.targets[::nz, i]))
    return (scaling.q_v.offset + scaling.q_v.scale * q)[:, None]


def stack_cases(cases: list[ConditionalCase], cfg: ConditionalTrainConfig) -> CaseBatch:
    """Concatenate torch cases (on one device) into a CaseBatch."""
    """Prepare model coordinates and terrain on CPU."""
    if cfg.source_scaling is None:
        raise ValueError("Set source_scaling from the dataset normalization recipe.")
    scaling = cfg.scaling if cfg.scaling is not None else DEFAULT_RESIDUAL_SCALING
    for case in cases:
        _validate_case_state(case, scaling)
    source_off, source_scale = _coordinate_affine(cfg.source_scaling, cases[0].interior)
    model_off, model_scale = _coordinate_affine(scaling, cases[0].interior)

    xy = torch.tensor([cfg.terrain_xy_scale, cfg.terrain_xy_scale, 1.0])
    grids = [prepare_terrain(torch.as_tensor(c.terrain, dtype=torch.float32) * xy) for c in cases]
    for case, (_, _, heights) in zip(cases, grids):
        if torch.any(heights >= cfg.terrain_top_height):
            raise ValueError(
                f"{case.name}: terrain must be below terrain_top_height."
            )
    cat = lambda values: torch.cat(values, dim=0)
    sizes = lambda values: torch.tensor([len(v) for v in values], dtype=torch.long)

    def convert(coords, grid):
        physical = coords * source_scale + source_off
        h = terrain_at(physical[:, 0], physical[:, 1], *grid)[0]
        physical[:, 2] = _source_height_to_altitude(physical[:, 2], h, cfg)

        return (physical - model_off) / model_scale

    interior, initial, boundary, surface, geometry = [], [], [], [], []
    surface_fe, surface_z0m, surface_z0t, surface_theta_skin = [], [], [], []

    for c, grid in zip(cases, grids):
        interior.append( convert(c.interior, grid) )
        initial.append( convert(c.initial_coords, grid) )
        boundary.append( convert(c.boundary_coords.reshape(-1, 4), grid) )

        nt, ns, _ = c.surface.shape

        if (c.surface_fe_state.shape != (nt, ns, 4)
            or c.surface_z0m.shape != (ns, 1) or c.surface_height.shape != (ns, 1)):
            raise ValueError(
                f"{c.name}: surface observations, roughness, and height must match surface rows.")

        rows = c.surface.reshape(-1, c.surface.shape[-1])

        # Validate prescribed fluxes in physical units before GPU training.
        flux = (rows[:, 3:] * rows.new_tensor(cfg.flux_scale) + rows.new_tensor(cfg.flux_offset))
        if (
            not torch.isfinite(flux).all() or torch.any(flux[:, 0] < 0.0)
            or torch.any((flux[:, 0] == 0.0) & (flux[:, 1] != 0.0))
        ):
            raise ValueError(f"{c.name}: invalid physical surface fluxes.")

        fe = c.surface_fe_state.reshape(-1, 4)
        roughness = c.surface_z0m.repeat(nt, 1)
        heat_roughness = roughness if c.surface_z0t is None else c.surface_z0t.reshape(-1, 1)

        physical_xyt = (rows[:, :3] * source_scale[[0, 1, 3]] + source_off[[0, 1, 3]])

        # Existing terrain interpolation supplies slopes.
        # Native elevations locate the wall and first FE cell.
        _, hx, hy = terrain_at(physical_xyt[:, 0], physical_xyt[:, 1], *grid)
        h = c.surface_height[:, 0].repeat(nt)

        _validate_local_sgs_bounds(c, grid, h, cfg, source_off, source_scale)
        # Validate the prescribed surface inputs on CPU.
        with torch.no_grad():
            if (not torch.isfinite(fe).all()
                or torch.any(fe[:, [0, 3]] <= 0.0)
                or not torch.isfinite(roughness).all()
                or torch.any(roughness <= 0.0)
            ):
                raise ValueError(f"{c.name}: invalid FE surface state or roughness.")

            z1 = (cfg.fe_surface_reference_z * (1.0 - h / cfg.terrain_top_height))[:, None]

            U_fe = torch.sqrt(fe[:, 1:2].square() + fe[:, 2:3].square())
            if not bool((torch.isfinite(U_fe) & (U_fe > 0.0)).all()):
                raise ValueError(
                    f"{c.name}: skin-theta inference requires positive finite FE wind speed.")

            try:
                _, ch_fe = _surface_layer_transfer_coefficients(
                    fe[:, 3:4], z1, roughness, flux[:, 0:1], flux[:, 1:2], cfg.physics,
                    z0t=heat_roughness, check_values=True)
            except ValueError as exc:
                raise ValueError(f"{c.name}: {exc}") from exc

            if c.surface_tskin is None or cfg.skin_temperature == "flux":
                theta_skin_fe = _inferred_skin_theta(fe[:, 3:4], flux[:, 1:2], ch_fe, U_fe)
            else:
                theta_skin_fe = _skin_theta_from_tskin(
                    c.surface_tskin.reshape(-1, 1), fe[:, 3:4], _surface_q_v(c, scaling), fe[:, 0:1], cfg.physics)

            if not bool((torch.isfinite(ch_fe) & torch.isfinite(theta_skin_fe)
                & (theta_skin_fe > 0.0)
            ).all()):
                raise ValueError(f"{c.name}: invalid heat coefficient or skin theta.")

        surface_fe.append(fe)
        surface_z0m.append(roughness)
        surface_z0t.append(heat_roughness)
        surface_theta_skin.append(theta_skin_fe)

        model_xyt = (physical_xyt - model_off[[0, 1, 3]]) / model_scale[[0, 1, 3]]

        surface.append(torch.cat((model_xyt, rows[:, 3:]), dim=1))
        geometry.append(torch.stack((h, hx, hy), dim=1))

    if cfg.predict_change:
        if cfg.model_config is None:
            raise ValueError("predict_change needs cfg.model_config (set by train_conditional).")
        change = _initial_grids(cases, initial, interior, model_off, model_scale, cfg.model_config)
    else:
        none = torch.zeros(0)
        change = dict(base_v=none, base_d=none, base_h=none, node_coords=none,
                      node_sizes=none.long(), interior_node=none.long(), initial_node=none.long(),
                      boundary_node=none.long(), surface_node=none.long(), t0=none, span=none)
    canopy, canopy_time = _stack_canopy(cases, grids, source_off, source_scale, cfg)
    return CaseBatch(
        **change, canopy=canopy, canopy_time=canopy_time,
        z=torch.stack([c.z for c in cases]),
        interior=cat(interior),
        targets=cat([c.targets for c in cases]), target_mask=cat([c.target_mask for c in cases]),
        # predict_change: the exact initial field (its prediction at t0), not the POD decode
        initial_coords=cat(initial), initial_targets=cat([_initial_targets(
            replace(c, initial=c.initial_raw) if cfg.predict_change else c) for c in cases]),
        boundary_coords=cat(boundary), boundary_targets=cat([_boundary_targets(c) for c in cases]),
        surface=cat(surface), terrain_x=torch.stack([g[0] for g in grids]),
        terrain_y=torch.stack([g[1] for g in grids]), terrain_h=torch.stack([g[2] for g in grids]),
        surface_geometry=cat(geometry), surface_fe_state=cat(surface_fe), surface_z0m=cat(surface_z0m),
        surface_z0t=cat(surface_z0t), surface_theta_skin=cat(surface_theta_skin),
        # SOURCE-normalized bounds, deliberately kept unconverted.
        box_lo=torch.stack([c.interior.amin(dim=0) for c in cases]), box_hi=torch.stack([c.interior.amax(dim=0) for c in cases]),
        interior_sizes=sizes(interior), initial_sizes=sizes(initial), boundary_sizes=sizes(boundary), surface_sizes=sizes(surface),
    )

def _stack_canopy(cases, grids, source_off, source_scale, cfg) -> tuple[torch.Tensor, torch.Tensor]:
    """The canopy and canopy_time members of a CaseBatch (empty when the cases have no canopy)."""
    if all(c.canopy is None for c in cases):
        return torch.zeros(0), torch.zeros(0)
    if any(c.canopy is None for c in cases):
        raise ValueError("Some cases of the batch have canopy fields and some do not.")
    if cases[0].canopy.shape[1] >= len(cfg.physics.sgs_reference_z):
        raise ValueError("Canopy fields must cover fewer levels than sgs_reference_z.")
    fields_ = []
    for c, (xs, ys, _) in zip(cases, grids):
        f = c.canopy.reshape(*c.canopy.shape[:2], len(xs), len(ys), 3)
        fields_.append(torch.nn.functional.pad(f, (0, 0, 0, 0, 0, 0, 0, 1)))   # zero level on top
    return torch.stack(fields_), torch.stack([c.times * source_scale[3] + source_off[3] for c in cases])


def _canopy_at(b: CaseBatch, physical: torch.Tensor, h: torch.Tensor, cfg) -> "torch.Tensor | None":
    """Canopy fields (k * n, 3) at physical points (k, n, 4) over terrain h (k, n).

    The value of the grid cell holding the point (cells jump, so no interpolation in
    space), linear in time between snapshots, and zero above the stored levels."""
    if b.canopy.numel() == 0:
        return None
    k, nt, nl = b.canopy.shape[:3]
    levels = cfg.physics.sgs_reference_z[:nl]                                  # stored levels and the next one
    edges = _device_constant(tuple((lo + hi) / 2 for lo, hi in zip(levels, levels[1:])),
                             physical.device, physical.dtype)
    reference_z = (physical[..., 2] - h) / (1.0 - h / cfg.terrain_top_height)
    level = torch.bucketize(reference_z.contiguous(), edges)
    mid = lambda ax: ((ax[:, 1:] + ax[:, :-1]) / 2).contiguous()
    ix = torch.searchsorted(mid(b.terrain_x), physical[..., 0].contiguous())
    iy = torch.searchsorted(mid(b.terrain_y), physical[..., 1].contiguous())
    case = torch.arange(k, device=physical.device)[:, None]
    t = physical[..., 3].contiguous()
    it = torch.searchsorted(b.canopy_time, t, right=True).clamp(1, nt - 1) - 1
    t0, t1 = b.canopy_time[case, it], b.canopy_time[case, it + 1]
    s = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0)[..., None]
    at = lambda i: b.canopy[case, i, level, ix, iy]
    return ((1.0 - s) * at(it) + s * at(it + 1)).reshape(-1, 3)


def _per_case_mean(values: torch.Tensor, sizes: torch.Tensor, k: int) -> torch.Tensor:
    """Mean of per-point values within each case -> (k,)."""
    seg = torch.repeat_interleave(torch.arange(k, device=values.device), sizes,
                                  output_size=values.shape[0])
    sums = torch.zeros(k, device=values.device, dtype=values.dtype).index_add_(0, seg, values)
    return sums / sizes.to(values.dtype)


@lru_cache(maxsize=32)
def _device_constant(values: tuple[float, ...], device: torch.device,
                     dtype: torch.dtype) -> torch.Tensor:
    """A small constant tensor on ``device``, built once: a per-pass host-to-device
    copy made the CPU wait for the GPU. Callers must not modify it in place."""
    return torch.tensor(values, device=device, dtype=dtype)

def _coordinate_affine(scaling, like):
    offsets = tuple(getattr(scaling, name).offset for name in COORD_NAMES)
    return (_device_constant(offsets, like.device, like.dtype), _device_constant(
            tuple(scaling.coordinate_scales()), like.device, like.dtype),
    )

@dataclass(frozen=True)
class StepFunctions:
    """The callables one training step uses, eager or compiled (``step_functions``)."""

    forward: Callable                # (coords, z_rows) -> state
    taylor: Callable                 # physics.taylor.taylor_forward
    pde_residuals: Callable          # cartesian_zero_forcing_residuals_taylor


def step_functions(model: nn.Module, compile: bool = False) -> StepFunctions:
    """Eager step functions, or torch.compile'd ones sharing the model's parameters."""
    fns = StepFunctions(model, taylor_forward, cartesian_zero_forcing_residuals_taylor)
    if not compile:
        return fns
    return StepFunctions(*(torch.compile(f) for f in (fns.forward, fns.taylor, fns.pde_residuals)))


def grid_unit_axes(case: ConditionalCase) -> list[torch.Tensor]:
    """Interior grid axes (x, y, model level, snapshot time) as [0, 1] positions in the PDE box."""
    interior = torch.as_tensor(case.interior, dtype=torch.float64)
    axes = [torch.unique(interior[:, j]) for j in range(interior.shape[1])]
    return [((a - a[0]) / (a[-1] - a[0])).float() for a in axes]


def grid_unit_points(case: ConditionalCase, n: int, seed: int) -> torch.Tensor:
    """n distinct grid nodes of a case's interior (x, y nodes, model levels, snapshot
    times) as [0, 1] positions in its PDE box: the box spans the interior's extremes, so
    the same positions are grid nodes in every case of a uniform grid. (n, 4)."""
    interior = torch.as_tensor(case.interior, dtype=torch.float64)
    axes = [torch.unique(interior[:, j]) for j in range(interior.shape[1])]
    unit = [(a - a[0]) / (a[-1] - a[0]) for a in axes]
    sizes = [len(a) for a in unit]
    total = math.prod(sizes)
    if n > total:
        raise ValueError(f"{n} fixed points but the grid has only {total} nodes.")
    flat = torch.randperm(total, generator=torch.Generator().manual_seed(seed))[:n]
    idx = []
    for size in reversed(sizes):
        idx.append(flat % size)
        flat = flat // size
    idx = idx[::-1]
    return torch.stack([u[i] for u, i in zip(unit, idx)], 1).float()


def _unit_collocation(k: int, config, n_coord: int, fixed_grid, device) -> torch.Tensor:
    """(k, n_collocation, n_coord) [0, 1) positions of the step's PDE points."""
    if isinstance(fixed_grid, list):   # 'grid': fresh nodes, each axis index drawn uniformly
        return torch.stack([a[torch.randint(len(a), (k, config.n_collocation), device=device)]
                            for a in fixed_grid], dim=-1)
    if fixed_grid is not None:
        return fixed_grid.expand(k, -1, -1)
    u = torch.rand((k, config.n_collocation, n_coord), device=device)
    if config.collocation == "squared-height":
        u[..., 2] = u[..., 2].square()
    return u


def _taylor_supported(model: nn.Module) -> bool:
    """A tanh ConditionalModel: its coordinate derivatives can be carried forward
    (``physics.taylor``) instead of taken with nested autograd."""
    config = getattr(model, "config", None)
    return (getattr(config, "activation", None) == "tanh"
            and not getattr(config, "fourier_features", 0))   # Taylor feeds model.net, skipping the features


def _surface_loss(model, b: CaseBatch, cfg, scaling, fns: StepFunctions,
                  *, raw_mse: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
    """Surface-layer residual on each case's bottom face, using its stored fluxes.

    Wall coords come from the surface rows (x,y,t normalized; z at the floor);
    fluxes are un-normalized to physical for the no-penetration-z residual."""
    surf = b.surface
    dev, dt = surf.device, surf.dtype
    h = b.surface_geometry[:, 0:1]
    z_floor = (h[:, 0] - scaling.z.offset) / scaling.z.scale
    wall = torch.stack( (surf[:, 0], surf[:, 1], z_floor, surf[:, 2]), dim=1)
    if _taylor_supported(model):  # wall gradients from one first-order forward pass
        jet = fns.taylor(model.net, wall, b.z, scaling.coordinate_scales(), second=False,
                         sizes=b.surface_sizes, output_config=model.config,
                         raw=cfg.predict_change)
        if cfg.predict_change:   # initial field at the ground: extend down from the first level
            k0 = b.surface_node
            dz = h[:, 0] - (b.node_coords[k0, 2] * scaling.z.scale + scaling.z.offset)
            s = _ramp(b, wall, b.surface_sizes)
            seg = torch.repeat_interleave(torch.arange(b.k, device=dev), b.surface_sizes,
                                          output_size=wall.shape[0])
            ds = (1.0 / (b.span[seg] * scaling.coordinate_scales()[3]))[:, None]
            jet = transform_state_jet(_with_initial(
                jet, s, ds, b.base_v[k0] + dz[:, None] * b.base_d[2, k0], b.base_d[:, k0]),
                model.config)
        wall_state, state_jacobian = jet.v, jet.d
    else:
        wall = wall.requires_grad_(True)
        wall_state, state_jacobian = model(wall, b.z, b.surface_sizes), None

    reference = wall.detach().clone()
    reference_agl = cfg.fe_surface_reference_z * (1.0 - h[:, 0] / cfg.terrain_top_height)

    reference_altitude = h[:, 0] + reference_agl
    reference[:, 2] = (reference_altitude - scaling.z.offset) / scaling.z.scale

    reference_state = fns.forward(reference, b.z, b.surface_sizes, raw=cfg.predict_change)
    if cfg.predict_change:       # the reference level is the first grid level
        k0 = b.surface_node
        if (reference[:, 2] - b.node_coords[k0, 2]).abs().max() > 1e-4:
            raise ValueError("predict_change: surface reference level is not the first grid level.")
        reference_state = transform_state_output(
            b.base_v[k0] + _ramp(b, reference, b.surface_sizes) * reference_state, model.config)

    filter_width = sgs_filter_width(h, h, cfg.physics, cfg.terrain_top_height,
        check_values=False)

    f_off = _device_constant(tuple(cfg.flux_offset), dev, dt)
    f_scale = _device_constant(tuple(cfg.flux_scale), dev, dt)
    phys = surf[:, 3:] * f_scale + f_off                             # un-normalize fluxes
    raw_fields = {} if raw_mse is not None else None
    res = no_penetration_z_wall_residuals(
        coordinates=wall, state=wall_state,
        reference_coordinates=reference, reference_state=reference_state,
        physics=cfg.physics, scaling=scaling,
        fric_vel=phys[:, 0:1], ht_flux=phys[:, 1:2],
        surface_stress_xz_scale=cfg.surface_stress_xz_scale,
        surface_stress_yz_scale=cfg.surface_stress_yz_scale,
        surface_heat_flux_scale=cfg.surface_heat_flux_scale,
        no_penetration_scale=cfg.no_penetration_scale,
        surface_fe_state=b.surface_fe_state, z0m=b.surface_z0m,
        z0t=b.surface_z0t, theta_skin=b.surface_theta_skin,
        state_jacobian=state_jacobian, check_values=False,
        terrain_height=h, terrain_slopes=b.surface_geometry[:, 1:3],
        filter_width=filter_width,
        raw_residuals=raw_fields)  # wall rows like at physical altitude Z = h
    if raw_mse is not None:
        raw_mse.update({
            name: _per_case_mean(
                r.detach().square().reshape(-1), b.surface_sizes, b.k,
            ).mean() for name, r in raw_fields.items()
        })

    per_eq = torch.stack([_per_case_mean(r.square().reshape(-1), b.surface_sizes, b.k)
                          for r in res.values()])                    # (n_eq, k)
    return per_eq.mean(dim=0).mean()


def _pde_loss(model, coll: torch.Tensor, z: torch.Tensor, cfg, scaling, fns: StepFunctions,
              out: "Jet | None" = None,
              *, terrain_batch: CaseBatch, raw_mse: dict[str, torch.Tensor] | None = None,
              ) -> torch.Tensor:
    """Mean of the cfg.pde_equations residual MSEs, using local SGS widths.

    ``z`` holds one latent row per case; each case owns ``cfg.n_collocation``
    consecutive rows of ``coll``. A tanh ConditionalModel takes the forward-Taylor
    path (derivatives carried through one forward pass); anything else falls back
    to nested autograd. ``out``: the state jet, when the caller built it (predict_change)."""
    use_taylor = _taylor_supported(model)
    if not use_taylor:
        # This must happen BEFORE rebuilding terrain and local width.
        coll = coll.requires_grad_(True)

    if (coll.shape[0] != terrain_batch.k * cfg.n_collocation
        or z.shape[0] != terrain_batch.k):
        raise ValueError("Collocation rows must be grouped by terrain case.")

    offsets, scales = _coordinate_affine(scaling, coll)
    physical = (coll * scales + offsets).reshape(
        terrain_batch.k, cfg.n_collocation, 4
    )

    h, hx, hy = terrain_at(physical[:, :, 0], physical[:, :, 1],
        terrain_batch.terrain_x, terrain_batch.terrain_y, terrain_batch.terrain_h,
    )
    altitude = physical[:, :, 2].reshape(-1, 1)
    height = h.reshape(-1, 1)

    if use_taylor:
        slopes = torch.stack((hx, hy), dim=-1).reshape(-1, 2)
        altitude = coordinate_jet(altitude, axis=2)
        height = terrain_height_jet(height, slopes)

    # stack_cases validated the query domain on CPU.
    filter_width = sgs_filter_width(altitude, height,
        cfg.physics, cfg.terrain_top_height, check_values=False)
    canopy = _canopy_at(terrain_batch, physical.detach(), h.detach(), cfg)

    if use_taylor:
        res = fns.pde_residuals(model.net, coll, z, physics=cfg.physics,
            scaling=scaling, sizes=cfg.n_collocation, out=out, output_config=model.config,
            filter_width=filter_width, canopy=canopy,
        )
    else:
        res = cartesian_zero_forcing_residuals(
            coll, model(coll, z, cfg.n_collocation),
            physics=cfg.physics, scaling=scaling,
            filter_width=filter_width, canopy=canopy,
        )
    if raw_mse is not None:
        raw_mse.update({
            name: r.detach().square().mean() for name, r in res.items()
        })

    return torch.stack([
        (res[name] / cfg.pde_residual_scales.scale_for(name)).square().mean()
        for name in cfg.pde_equations
    ]).mean()


def _forward_maybe_bf16(forward: Callable, coords: torch.Tensor, z: torch.Tensor,
                        sizes: torch.Tensor, bf16: bool) -> torch.Tensor:
    """forward(coords, z, sizes), under bf16 autocast when ``bf16``; float32 out."""
    with torch.autocast(device_type=coords.device.type, dtype=torch.bfloat16, enabled=bf16):
        out = forward(coords, z, sizes)
    return out.float()


def _ramp(b: CaseBatch, coords: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    """(t - t0) / T per point, (n, 1), in each case's window (predict_change)."""
    seg = torch.repeat_interleave(torch.arange(b.k, device=coords.device), sizes,
                                  output_size=coords.shape[0])
    return ((coords[:, 3] - b.t0[seg]) / b.span[seg])[:, None]


def _pde_loss_on_nodes(model, b: CaseBatch, u: torch.Tensor, cfg, scaling,
                       fns: StepFunctions, *,
                       raw_mse: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
    """PDE loss of initial + ramp * network (predict_change) at grid nodes, where the
    initial field's derivatives are known. ``u`` (k, n_collocation, 4) uniform draws:
    column 0 picks each point's node, column 3 its time in the window."""
    k, n = u.shape[:2]
    first = torch.cumsum(b.node_sizes, 0) - b.node_sizes
    node = (first[:, None] + (u[..., 0] * b.node_sizes[:, None]).long()
            .clamp_max(b.node_sizes[:, None] - 1)).reshape(-1)
    s = u[..., 3].reshape(-1, 1)                                  # ramp = the time draw
    t = b.t0[:, None] + u[..., 3] * b.span[:, None]
    coll = torch.cat([b.node_coords[node], t.reshape(-1, 1)], dim=1)
    scales = scaling.coordinate_scales()
    ds = (1.0 / (b.span * scales[3]))[:, None].expand(k, n).reshape(-1, 1)
    net = fns.taylor(model.net, coll, b.z, scales, sizes=cfg.n_collocation,
                     output_config=model.config, raw=True)
    out = transform_state_jet(
        _with_initial(net, s, ds, b.base_v[node], b.base_d[:, node], b.base_h[:, node]),
        model.config)
    return _pde_loss(model, coll, b.z, cfg, scaling, fns, out=out, terrain_batch=b, raw_mse=raw_mse)


def _batch_losses(model: nn.Module, b: CaseBatch, cfg: "ConditionalTrainConfig",
                  unit_coll: "torch.Tensor | None" = None,
                  fns: "StepFunctions | None" = None, *,
                  raw_mse: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    """The five losses, each averaged over the batch's cases (one forward per loss).

    ``unit_coll`` is (k, n_collocation, n_coord) uniform [0, 1) draws placing each
    case's PDE points in its box; drawn here when None. Each loss runs inside a
    ``loss/<name>`` profiler range, so a trace attributes the step's time to it.
    The latent is passed per case (``b.z`` with each point set's sizes), never
    expanded to one row per point."""
    n_obs = len(STATE_VARS)
    k = b.k
    if getattr(model, "encoder", None) is not None:   # encode once; every loss shares it
        b = replace(b, z=model.encode(b.z))
    fns = fns if fns is not None else step_functions(model)
    # derivative-free forwards, optionally in bf16; results back to float32 for the losses
    def plain(coords, sizes, raw=False):
        out = _forward_maybe_bf16(partial(fns.forward, raw=raw), coords, b.z, sizes, cfg.bf16_data)
        if out.shape != (coords.shape[0], n_obs):
            raise ValueError(
                f"Expected predictions with shape ({coords.shape[0]}, {n_obs}); "
                f"got {tuple(out.shape)}.")
        return out
    if cfg.predict_change:
        if not _taylor_supported(model):
            raise ValueError("predict_change needs a tanh model (forward-Taylor derivatives).")
        # the change is added before the output transform, so TKE and rho_d stay positive
        state = lambda coords, sizes, node: transform_state_output(
            b.base_v[node] + _ramp(b, coords, sizes) * plain(coords, sizes, raw=True), model.config)
    else:
        state = lambda coords, sizes, node: plain(coords, sizes)

    with record_function("loss/data"):
        pred = state(b.interior, b.interior_sizes, b.interior_node)
        err2 = (((pred - b.targets) * b.target_mask) ** 2).sum(dim=1)
        # output_size keeps repeat_interleave from reading the GPU sizes (a sync)
        seg = torch.repeat_interleave(torch.arange(k, device=pred.device), b.interior_sizes,
                                      output_size=b.interior.shape[0])
        sse = torch.zeros(k, device=pred.device).index_add_(0, seg, err2)
        n_meas = torch.zeros(k, device=pred.device).index_add_(0, seg, b.target_mask.sum(dim=1))
        data = (sse / n_meas.clamp_min(1.0)).mean()

    with record_function("loss/initial"):
        ic = state(b.initial_coords, b.initial_sizes, b.initial_node)
        initial = (_per_case_mean(((ic - b.initial_targets) ** 2).sum(dim=1), b.initial_sizes, k)
                   / n_obs).mean()

    with record_function("loss/flow_boundary"):
        bc = state(b.boundary_coords, b.boundary_sizes, b.boundary_node)
        flow = (_per_case_mean(((bc - b.boundary_targets) ** 2).sum(dim=1), b.boundary_sizes, k)
                / n_obs).mean()

    scaling = cfg.scaling if cfg.scaling is not None else DEFAULT_RESIDUAL_SCALING
    zero = torch.zeros((), device=pred.device, dtype=pred.dtype)

    if cfg.weight_data_gradient != 0.0:
        with record_function("loss/data_gradient"):
            data_gradient = _data_gradient_loss(pred, b, k, cfg)
    else:
        data_gradient = zero

    if cfg.weight_spectral != 0.0:
        with record_function("loss/spectral"):
            spectral = _spectral_loss(pred, b, k)
    else:
        spectral = zero

    if cfg.weight_pde != 0.0:
        with record_function("loss/pde"):
            u = unit_coll if unit_coll is not None else torch.rand(
                (k, cfg.n_collocation, b.box_lo.shape[1]), device=pred.device, dtype=pred.dtype)
            if cfg.predict_change:
                pde = _pde_loss_on_nodes(model, b, u, cfg, scaling, fns, raw_mse=raw_mse)
            else:
                source_off, source_scale = _coordinate_affine(cfg.source_scaling, u)
                model_off, model_scale = _coordinate_affine(scaling, u)

                sampled = (b.box_lo[:, None] + u * (b.box_hi - b.box_lo)[:, None])
                physical = sampled * source_scale + source_off
                h = terrain_at(physical[:, :, 0], physical[:, :, 1], b.terrain_x, b.terrain_y, b.terrain_h,)[0]

                physical[:, :, 2] = _source_height_to_altitude(physical[:, :, 2], h, cfg)
                coll = ((physical - model_off) / model_scale).reshape(-1, 4)

                pde = _pde_loss(model, coll, b.z, cfg, scaling, fns, terrain_batch=b, raw_mse=raw_mse)
    else:
        pde = zero

    if cfg.weight_surface != 0.0:
        with record_function("loss/surface"):
            surface = _surface_loss(model, b, cfg, scaling, fns, raw_mse=raw_mse)
    else:
        surface = zero

    return {"data": data, "initial": initial, "flow_boundary": flow,
            "pde": pde, "surface": surface, "data_gradient": data_gradient, "spectral": spectral}


def _data_gradient_loss(pred: torch.Tensor, b: CaseBatch, k: int, cfg: "ConditionalTrainConfig") -> torch.Tensor:
    """Squared mismatch of the spatial gradient of every field, |grad(prediction) - grad(simulation)|^2 summed over
    d/dx, d/dy, d/dz at constant altitude, times the horizontal grid spacing squared, averaged over grid points whose
    3 x 3 x 3 neighbourhood is measured, the fields and the cases.

    Both gradients use the same second-order finite differences on the case grid (one-sided at its edges), with the
    terrain-following chain rule from the points' physical coordinates (x, y, altitude):
        f_z = f_k / z_k,   f_x = (f_i - z_i f_z) / x_i,   f_y = (f_j - z_j f_z) / y_j
    where i, j, k are grid index directions. The operator is linear, so it is applied once to prediction - simulation.
    Standardized fields, gradients in 1/m. Needs each case's interior to be its full initial grid at every lead
    (initial_from_targets)."""
    ic = b.initial_coords[:int(b.initial_sizes[0])]
    nx, ny = (int(torch.unique(ic[:, a]).numel()) for a in (0, 1))
    nz = ic.shape[0] // (nx * ny)
    if nx * ny * nz != ic.shape[0] or b.interior.shape[0] % (k * ic.shape[0]):
        raise ValueError("data_gradient needs every case's interior on its full initial grid (initial_from_targets).")
    scaling = cfg.scaling if cfg.scaling is not None else DEFAULT_RESIDUAL_SCALING
    off, sc = _coordinate_affine(scaling, b.interior)
    xyz = (b.interior * sc + off).reshape(k, -1, nx, ny, nz, b.interior.shape[1])   # case, lead, i, j, k, coord
    err = (pred - b.targets).reshape(k, -1, nx, ny, nz, pred.shape[1])            # ..., field
    d = lambda a, ax: torch.gradient(a, dim=ax)[0]
    xi, yj = d(xyz[..., 0], 2)[..., None], d(xyz[..., 1], 3)[..., None]
    zi, zj, zk = (d(xyz[..., 2], ax)[..., None] for ax in (2, 3, 4))
    fz = d(err, 4) / zk
    fx = (d(err, 2) - zi * fz) / xi
    fy = (d(err, 3) - zj * fz) / yj
    g2 = (fx ** 2 + fy ** 2 + fz ** 2) * cfg.physics.sgs_dx * cfg.physics.sgs_dy
    m = b.target_mask.reshape(err.shape).movedim(-1, 2).reshape(-1, 1, nx, ny, nz)
    ok = (-torch.nn.functional.max_pool3d(-m, 3, stride=1, padding=1)).reshape(
        err.shape[0], err.shape[1], err.shape[-1], nx, ny, nz).movedim(2, -1)    # whole neighbourhood measured
    per_case = (g2 * ok).sum(dim=(1, 2, 3, 4, 5)) / ok.sum(dim=(1, 2, 3, 4, 5)).clamp_min(1.0)
    return per_case.mean()


def _spectral_loss(pred: torch.Tensor, b: CaseBatch, k: int, eps: float = 1e-6) -> torch.Tensor:
    """Spectral energy loss, sum_k w_k [log(E_model(k) + e) - log(E_simulation(k) + e)]^2 with w_k = 1 / number of
    wavenumbers, averaged over fields and cases.

    E(k) is the horizontal energy spectrum of each case: per lead, grid level and field the level mean is removed, a
    2D Hann taper applied (cases are not periodic), |FFT|^2 summed over shells of radial wavenumber k = 1 .. min(nx,
    ny) // 2, then averaged over leads and levels. e = eps times the simulation's total energy of that case and field.
    Phase-blind: rewards the right amount of variation at each scale, not where it sits. Standardized fields. Fields
    with any unmeasured point in a case are left out for that case. Needs each case's interior to be its full initial
    grid at every lead (initial_from_targets)."""
    ic = b.initial_coords[:int(b.initial_sizes[0])]
    nx, ny = (int(torch.unique(ic[:, a]).numel()) for a in (0, 1))
    nz = ic.shape[0] // (nx * ny)
    if nx * ny * nz != ic.shape[0] or b.interior.shape[0] % (k * ic.shape[0]):
        raise ValueError("spectral needs every case's interior on its full initial grid (initial_from_targets).")
    nf = pred.shape[1]
    shape = (k, -1, nx, ny, nz, nf)                                                  # case, lead, i, j, level, field
    taper = (torch.hann_window(nx, periodic=False, device=pred.device, dtype=pred.dtype)[:, None]
             * torch.hann_window(ny, periodic=False, device=pred.device, dtype=pred.dtype)[None, :])[..., None, None]
    kx = torch.fft.fftfreq(nx, 1 / nx, device=pred.device)[:, None]
    ky = torch.fft.rfftfreq(ny, 1 / ny, device=pred.device)[None, :]
    shell = torch.sqrt(kx ** 2 + ky ** 2).round().long()                              # (nx, ny // 2 + 1)
    nk = min(nx, ny) // 2
    onehot = torch.nn.functional.one_hot(shell.clamp(max=nk + 1).flatten(), nk + 2)[:, 1:nk + 1].to(pred.dtype)
    # rfft keeps half of ky: each column with 0 < ky < ny / 2 stands for two coefficients
    twice = torch.where((ky > 0) & (2 * ky != ny), 2.0, 1.0).expand(nx, -1).flatten().to(pred.dtype)[:, None]

    def spectrum(f):
        f = f.reshape(shape)
        f = (f - f.mean(dim=(2, 3), keepdim=True)) * taper
        p = torch.fft.rfft2(f, dim=(2, 3)).abs() ** 2                                # case, lead, i, ky, level, field
        p = p.mean(dim=(1, 4)).movedim(-1, 1).flatten(2)                              # case, field, i*ky
        return p @ (onehot * twice)                                                   # case, field, k

    e_sim = spectrum(b.targets)
    e_mod = spectrum(pred)
    floor = eps * e_sim.sum(dim=-1, keepdim=True)
    per = ((torch.log(e_mod + floor) - torch.log(e_sim + floor)) ** 2).mean(dim=-1)   # case, field
    ok = b.target_mask.to(pred.dtype).reshape(shape).amin(dim=(1, 2, 3, 4))            # field fully measured
    return ((per * ok).sum(dim=1) / ok.sum(dim=1).clamp_min(1.0)).mean()


def _case_losses(model: nn.Module, case: ConditionalCase,
                 cfg: "ConditionalTrainConfig") -> dict[str, torch.Tensor]:
    """The five losses for one case."""
    cfg = replace(cfg, model_config=model.config)
    return _batch_losses(model, stack_cases([case], cfg), cfg)


def _average_across_processes(params: list[nn.Parameter], losses: torch.Tensor,
                              world: int) -> torch.Tensor:
    """Average every gradient and the logged losses over processes in ONE all-reduce.

    All gradients and the losses are packed into one flat buffer, reduced once and
    unpacked: the same sum-then-divide as reducing each tensor alone, but one
    collective call per step instead of one per parameter (each a network round
    trip across nodes). Returns the averaged losses; gradients are updated in place."""
    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    flat = torch.cat([g.reshape(-1) for g in grads] + [losses.reshape(-1)])
    dist.all_reduce(flat)
    flat.div_(world)
    offset = 0
    for p, g in zip(params, grads):
        n = g.numel()
        if p.grad is None:
            p.grad = g
        p.grad.copy_(flat[offset:offset + n].view_as(g))
        offset += n
    return flat[offset:].view_as(losses)


class _CaseFiles(torch.utils.data.Dataset):
    """One case per index, read in a DataLoader worker process."""

    def __init__(self, paths: "list[str | Path]", latent: str = "pod",
                 initial_from_targets: bool = False, time_mean: bool = False, extra=None) -> None:
        self.paths, self.latent = list(paths), latent
        self.initial_from_targets, self.time_mean, self.extra = initial_from_targets, time_mean, extra

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        case = read_conditional_case(self.paths[i], self.latent, self.initial_from_targets,
                                     self.time_mean).as_torch(device="cpu")
        return case if self.extra is None else (case, self.extra(self.paths[i]))


class _StepDraws(torch.utils.data.Sampler):
    """Each step's case indices, drawn exactly as the in-process path draws them. ``skip``: steps already trained
    (resume); their draws are made and dropped, so a resumed run sees the cases the uninterrupted run would."""

    def __init__(self, n_cases: int, k: int, seed: int, n_steps: int, draw=None, skip: int = 0) -> None:
        self.n_cases, self.k, self.seed, self.n_steps, self.draw, self.skip = n_cases, k, seed, n_steps, draw, skip

    def __len__(self) -> int:
        return self.n_steps

    def __iter__(self):
        rng = torch.Generator().manual_seed(self.seed)
        for step in range(self.skip + self.n_steps):
            idx = (self.draw(self.k, rng) if self.draw is not None
                   else torch.randperm(self.n_cases, generator=rng)[:self.k].tolist())
            if step >= self.skip:
                yield idx


def _collate_passes(picked: list, per_pass: int, cfg: ConditionalTrainConfig):
    """A step's cases, stacked into its passes, and the PINO extras if any (runs in the worker)."""
    extra = None
    if isinstance(picked[0], tuple):
        picked, extra = [c for c, _ in picked], stack_extra([e for _, e in picked])
    return [stack_cases(picked[s:s + per_pass], cfg) for s in range(0, len(picked), per_pass)], extra


def stack_extra(items: list[dict]) -> dict:
    """Per-case PINO extras (training.coupled.read_extra) -> one dict of stacked tensors."""
    return {k: torch.stack([d[k] for d in items]) for k in items[0]}


def _world() -> tuple[int, int]:
    """(rank, world_size); (0, 1) when not running distributed."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def train_conditional(
    model: nn.Module,
    cases: "list[ConditionalCase] | None" = None,
    config: ConditionalTrainConfig = ConditionalTrainConfig(),
    *,
    case_paths: "list[str | Path] | None" = None,
    on_step: "Callable[[int], None] | None" = None,
    pino=None,
) -> ConditionalHistory:
    """Train the shared model and return the loss history.

    Pass resident ``cases``, or ``case_paths`` to load each batch from disk per
    step. When torch.distributed is initialized, each process trains on the cases
    it was given and gradients are averaged across processes every step.
    ``on_step(epoch)`` runs after each optimizer step, for benchmark timing and
    profiler hooks; it must not touch the model. ``pino``: a training.coupled.PinoCoupling,
    trained in the same steps on this model's mean fields (lazy mode, one GPU)."""
    if not cases and not case_paths:
        raise ValueError("train_conditional needs cases or case_paths.")

    model_config = getattr(model, "config", None)
    if model_config is None:
        raise ValueError("The conditional model must provide its configuration.")
    config = replace(config, model_config=model_config)

    if config.scaling is None or config.source_scaling is None:
        raise ValueError("Provide scaling and source_scaling from the dataset metadata.")
    scaling = config.scaling
    if model_config.state_dim != len(STATE_VARS):
        raise ValueError(f"Model must predict exactly {len(STATE_VARS)} state variables.")

    for prefix, name in (("tke", "e_sgs"), ("rho_d", "rho_d")):
        expected = getattr(scaling, name)

        if (getattr(model_config, f"{prefix}_offset") != expected.offset
            or getattr(model_config, f"{prefix}_scale") != expected.scale):
            raise ValueError(
                f"Model {name} normalization must match the training state scaling.")

    rank, world = _world()
    if pino is not None and (world > 1 or not case_paths):
        raise ValueError("PINO coupling runs on one GPU with case_paths (--lazy).")
    device = _resolve_device(config.device)
    cuda = device.type == "cuda"
    model.to(device)
    manifest = (run_manifest(model, config, case_paths=case_paths, cases=cases)
                if rank == 0 and (config.checkpoint_path or config.events_path) else None)
    if rank == 0:
        write_event(config.events_path, {"event": "run_start", "manifest": manifest,
                                        "device": str(device), "world_size": world})
    if world > 1:  # every process starts from rank 0's weights
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
    # Collapse check on log steps: share of saturated first-tanh units, and the latent's spread
    # across this step's cases relative to its size (near 0: every case looks the same).
    watch = {"on": False, "sat": [], "lat": []}

    def _saturation(module, inputs, out):
        if watch["on"]:
            watch["sat"].append((out.detach().abs() > 0.99).float().mean())

    def _latent(module, inputs, out):
        if watch["on"]:
            watch["lat"].append(out.detach())
    net = getattr(model, "net", None)
    if isinstance(net, nn.Sequential) and len(net) > 1 and isinstance(net[1], nn.Tanh):
        net[1].register_forward_hook(_saturation)
    if getattr(model, "latent_norm", None) is not None:
        model.latent_norm.register_forward_hook(_latent)
    # Resident cases live in HOST memory; only the per-step batch is moved to the GPU.
    if cases is not None:
        cases = [c.as_torch(device="cpu") for c in cases]
    n_cases = len(case_paths) if case_paths else len(cases)

    readers = ThreadPoolExecutor(max_workers=max(1, config.readers)) if case_paths else None
    per_pass = config.cases_per_pass or config.batch_cases

    def host_batch(idx: list[int]) -> list[CaseBatch]:
        """Build a step's passes on the host (runs on the prefetch thread)."""
        if case_paths is not None:
            load = lambda i: read_conditional_case(case_paths[i], config.latent, config.initial_from_targets,
                                                   config.time_mean).as_torch(device="cpu")
            picked = list(readers.map(load, idx))
        else:
            picked = [cases[i] for i in idx]
        passes = [stack_cases(picked[s:s + per_pass], config)
                  for s in range(0, len(picked), per_pass)]
        passes = [b.pin() for b in passes] if cuda else passes
        if pino is None:
            return passes, None
        extra = stack_extra(list(readers.map(lambda i: pino.read(case_paths[i]), idx)))
        return passes, ({k: v.pin_memory() for k, v in extra.items()} if cuda else extra)

    weights = {"data": config.weight_data, "initial": config.weight_initial,
               "flow_boundary": config.weight_flow_boundary,
               "pde": config.weight_pde, "surface": config.weight_surface,
               "data_gradient": config.weight_data_gradient, "spectral": config.weight_spectral}
    balancer = METHODS[config.loss_weights](weights)
    params = list(model.parameters())
    if isinstance(balancer, torch.nn.Module):
        balancer.to(device)
        params += list(balancer.parameters())
    optimizer = _optimizer(config.optimizer, params, config.learning_rate)
    fns = step_functions(model, compile=config.compile)
    rng = torch.Generator().manual_seed(config.seed + rank)
    history = ConditionalHistory()

    raw_names = (  ( PDE_RAW_NAMES if config.weight_pde != 0.0 else () )
        + ( SURFACE_RAW_NAMES if config.weight_surface != 0.0 else () ) )
    start_epoch = _maybe_resume(model, optimizer, history, config, device, balancer)
    k = min(config.batch_cases, n_cases)
    draw = ((lambda: pino.draw(k, rng)) if pino is not None
            else lambda: torch.randperm(n_cases, generator=rng)[:k].tolist())
    fixed_grid = None
    if config.collocation in ("fixed-grid", "grid"):
        first = (read_conditional_case(case_paths[0], config.latent, config.initial_from_targets,
                                       config.time_mean)
                 if case_paths is not None else cases[0])
        fixed_grid = ([a.to(device) for a in grid_unit_axes(first)] if config.collocation == "grid"
                      else grid_unit_points(first, config.n_collocation, config.seed).to(device))
        if rank == 0 and config.collocation == "grid":
            print(f"PDE points: {config.n_collocation} simulation grid nodes, new every step and case",
                  file=sys.stderr, flush=True)
        elif rank == 0:
            print(f"PDE points: {config.n_collocation} fixed grid nodes (seed {config.seed}), "
                  "the same every step and case", file=sys.stderr, flush=True)
    elif config.collocation not in ("uniform", "squared-height"):
        raise ValueError(f"Unknown collocation: {config.collocation}.")

    prof = {"fwd": 0.0, "bwd": 0.0, "step": 0.0} if config.profile else None
    t_start = t_window = time.perf_counter()
    wait_window, steps_window = 0.0, 0

    # Prefetch: the next step's batch is stacked + pinned while the GPU works, on a
    # thread, or in DataLoader worker processes (same draws, same order).
    last = min(config.stop_epoch or config.epochs, config.epochs)
    n_steps = last - start_epoch + 1
    if case_paths is not None and config.loader_workers > 0:
        loader = torch.utils.data.DataLoader(
            _CaseFiles(case_paths, config.latent, config.initial_from_targets, config.time_mean,
                       None if pino is None else pino.read),
            batch_sampler=_StepDraws(n_cases, k, config.seed + rank, n_steps, None if pino is None else pino.draw,
                                     skip=start_epoch - 1),
            num_workers=config.loader_workers, collate_fn=partial(_collate_passes, per_pass=per_pass, cfg=config),
            pin_memory=cuda, prefetch_factor=2, persistent_workers=False)
        batches = iter(loader)
        next_batch = lambda: next(batches)
        pool = None
    else:
        for _ in range(start_epoch - 1):      # resume: drop the draws of the steps already trained (see _StepDraws)
            draw()
        pool = ThreadPoolExecutor(max_workers=1)
        pending = pool.submit(host_batch, draw())
        next_batch = lambda: pending.result()

    for epoch in range(start_epoch, last + 1):
        t_wait = time.perf_counter()
        passes, extra = next_batch()
        passes = [b.to(device) for b in passes]
        if extra is not None:
            extra = {n: v.to(device, non_blocking=True) for n, v in extra.items()}
        wait_window += time.perf_counter() - t_wait
        if pool is not None and epoch < last:
            pending = pool.submit(host_batch, draw())

        if prof is not None and cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        lr = _learning_rate(epoch, config)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad()
        log_residuals = (epoch == 1
            or epoch == last
            or epoch % config.log_every == 0
        )
        watch["on"] = rank == 0 and log_residuals

        # One sum per active residual, followed by the case count.
        raw_sums = (
            torch.zeros(len(raw_names) + 1, device=device)
            if log_residuals and raw_names else None
        )
        # Gradient accumulation: each pass's loss is weighted by its share of the
        # batch, so the summed gradients equal one pass over all k cases.
        losses = torch.zeros(1 + len(weights), device=device)
        # One collocation draw per step, sliced per pass, so the PDE points do not
        # depend on cases_per_pass.
        unit_coll = (_unit_collocation(k, config, passes[0].box_lo.shape[1], fixed_grid, device)
                     if config.weight_pde != 0.0 else None)
        first = 0
        rebalance = isinstance(balancer, GradBalance) and (epoch == start_epoch or epoch % balancer.every == 0)
        for b in passes:
            share = b.k / k
            u = unit_coll[first:first + b.k] if unit_coll is not None else None
            first += b.k
            batch_raw = {} if raw_sums is not None else None
            batch = _batch_losses(model, b, config, u, fns, raw_mse=batch_raw)
            if rebalance:  # one pass's gradients are enough to set the weights
                balancer.rebalance(batch, params)
                rebalance = False
            total = balancer.total(batch)
            with record_function("step/backward"):
                (share * total).backward()
            losses += share * torch.stack([total.detach()] + [batch[n].detach() for n in weights])
            if raw_sums is not None:
                raw_sums[:-1] += b.k * torch.stack([ batch_raw[n] for n in raw_names ])
                raw_sums[-1] += b.k
            if pino is not None:
                pino.collect(model, b)
            del batch, total, b, batch_raw  # free this pass's graph before the next
        if pino is not None:  # before the PINN step, so a two-way gradient would reach the PINN in this step
            pino.backward(extra)
        if prof is not None:
            if cuda:
                torch.cuda.synchronize()
            prof["fwd"] += time.perf_counter() - t; t = time.perf_counter()
        if world > 1:  # average gradients and logged losses across processes
            with record_function("step/all_reduce"):
                losses = _average_across_processes(list(model.parameters()), losses, world)
        losses = losses.cpu().tolist()
        if not all(map(lambda x: x == x and abs(x) != float("inf"), losses)):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}.")

        # Disabled groups remain None and are reported as N/A.
        raw_rms = dict.fromkeys(RAW_RESIDUAL_NAMES) if log_residuals else None
        if raw_sums is not None:
            if world > 1:
                dist.all_reduce(raw_sums)  # SUM across all GPUs
            values = ( raw_sums[:-1] / raw_sums[-1] ).sqrt().cpu().tolist()
            if not all(math.isfinite(v) for v in values):
                raise FloatingPointError(f"Non-finite raw residual RMS at epoch {epoch}.")
            raw_rms.update(zip(raw_names, values))

        # Clip gradients: PDE residual gradients (2nd derivatives via autograd) can
        # spike and freeze training. Standard PINN safeguard.
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
        if prof is not None:
            if cuda:
                torch.cuda.synchronize()
            prof["bwd"] += time.perf_counter() - t; t = time.perf_counter()
        with record_function("step/optimizer"):
            optimizer.step()
            if pino is not None:
                pino.step(lr / config.learning_rate)
        if prof is not None:
            if cuda:
                torch.cuda.synchronize()
            prof["step"] += time.perf_counter() - t
        steps_window += 1

        balancer.update(dict(zip(weights, losses[1:])))
        history.total.append(losses[0])
        for name, value in zip(weights, losses[1:]):
            getattr(history, name).append(value)
        if on_step is not None:
            on_step(epoch)

        if rank == 0 and log_residuals:
            if config.events_path:
                norm = float(grad_norm.detach().cpu())
                write_event(config.events_path, {
                    "event": "step", "epoch": epoch,
                    "losses": dict(zip(("total", *weights), losses)),
                    "loss_weights": dict(balancer.weights),
                    "raw_residual_rms": raw_rms,
                    "gradient_norm_before_clip": norm if math.isfinite(norm) else None,
                    "gradient_norm_finite": math.isfinite(norm),
                    "gradient_clip_norm": config.grad_clip_norm,
                })
            now = time.perf_counter()
            s_step = (now - t_window) / steps_window
            eta_h = s_step * (last - epoch) / 3600
            mem = f" gpu_mem={torch.cuda.max_memory_allocated(device) / 1e9:.1f}GB" if cuda else ""
            parts = " ".join(f"{n}={v:.4e}" for n, v in zip(weights, losses[1:]))
            # stderr + flush so progress is live in the SLURM log, never buffered
            print(f"epoch {epoch}/{config.epochs} total={losses[0]:.4e} {parts} | "
                  f"lr={lr:.2e} {s_step:.2f}s/step wait={wait_window / steps_window * 1e3:.0f}ms/step "
                  f"elapsed={(now - t_start) / 3600:.2f}h eta={eta_h:.2f}h{mem}",
                  file=sys.stderr, flush=True)

            raw_parts = " ".join( f"{name}={value:.4e}"
                if value is not None else f"{name}=N/A"
                for name, value in raw_rms.items()
            )
            print(f"  raw residual RMS (physical units): {raw_parts}",
                file=sys.stderr, flush=True)
            if pino is not None:
                print(pino.report(), file=sys.stderr, flush=True)

            if watch["sat"] or watch["lat"]:
                msg = f"  collapse check: first tanh saturated {torch.stack(watch['sat']).mean():.3f}" if watch["sat"] else "  collapse check:"
                if len(watch["lat"]) > 0:
                    L = torch.cat(watch["lat"])
                    if L.shape[0] > 1:
                        msg += (f", latent spread across {L.shape[0]} cases "
                                f"{((L - L.mean(0)).norm(dim=1).mean() / L.norm(dim=1).mean()):.4f}")
                print(msg, file=sys.stderr, flush=True)
            watch["sat"].clear(); watch["lat"].clear()
            if prof is not None:
                tot = sum(prof.values()) or 1.0
                print(f"  profile/epoch(avg over {epoch}): "
                      f"fwd+bwd={prof['fwd']/epoch*1e3:.1f}ms ({prof['fwd']/tot*100:.0f}%) "
                      f"sync+clip={prof['bwd']/epoch*1e3:.1f}ms ({prof['bwd']/tot*100:.0f}%) "
                      f"step={prof['step']/epoch*1e3:.1f}ms ({prof['step']/tot*100:.0f}%)",
                      file=sys.stderr, flush=True)
            t_window, wait_window, steps_window = now, 0.0, 0

        if rank == 0 and config.checkpoint_path and (epoch % config.checkpoint_every == 0
                                                     or epoch == last):
            _save_checkpoint(model, optimizer, history, epoch, config, manifest, balancer)
            if pino is not None:
                pino.save(epoch)

    if pool is not None:
        pool.shutdown()
    if readers is not None:
        readers.shutdown()
    return history


def _optimizer(name: str, params: list, lr: float) -> torch.optim.Optimizer:
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr)
    if name == "soap":
        from pytorch_optimizer import SOAP  # optional dependency, needed only here
        return SOAP(params, lr=lr)
    return torch.optim.Adam(params, lr=lr)


def _learning_rate(epoch: int, config: ConditionalTrainConfig) -> float:
    """Constant, or cosine from learning_rate at epoch 1 to learning_rate_min at the last."""
    if config.learning_rate_min is None:
        return config.learning_rate
    frac = (epoch - 1) / max(config.epochs - 1, 1)
    lo, hi = config.learning_rate_min, config.learning_rate
    return lo + 0.5 * (hi - lo) * (1.0 + math.cos(math.pi * frac))


def _save_checkpoint(model, optimizer, history, epoch, config, manifest=None, balancer=None) -> None:
    """Atomically write a resumable checkpoint, plus a step-tagged copy kept for good."""
    if manifest is None:
        manifest = run_manifest(model, config)    
    path = Path(config.checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"schema_version": 7, "geometry_version": 2, "manifest": manifest,
                "epoch": epoch, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "history": vars(history),
                "loss_weights": balancer.state() if balancer else None}, tmp)
    tagged = path.with_name(f"{path.stem}_step{epoch:06d}{path.suffix}")
    tagged.write_bytes(tmp.read_bytes())
    tmp.replace(path)
    write_event(config.events_path, {"event": "checkpoint", "epoch": epoch, "path": str(path)})
    print(f"checkpoint @ epoch {epoch} -> {path} (+ {tagged.name})", file=sys.stderr, flush=True)

def _maybe_resume(model, optimizer, history, config, device, balancer=None) -> int:
    """Load a checkpoint if present; return the epoch to start from (1 if none)."""
    if not config.checkpoint_path or not Path(config.checkpoint_path).is_file():
        return 1
    ckpt = torch.load(config.checkpoint_path, map_location=device, weights_only=True,)

    if (ckpt.get("schema_version") != 7 or ckpt.get("geometry_version") != 2):
        raise ValueError(
            "Checkpoint uses a different formulation; use a new checkpoint path.")

    manifest = ckpt.get("manifest") or {}
    saved = manifest.get("training") or {}
    current = asdict(config)

    keys = ("scaling", "source_scaling", "terrain_top_height",
    "fe_surface_reference_z", "physics", "flux_offset", "flux_scale", "predict_change",
    "terrain_xy_scale")

    if any(saved.get(key) != current[key] for key in keys):
        raise ValueError("Checkpoint geometry, normalization, or physics differ; "
            "use a new checkpoint path.")

    saved_model = (manifest.get("model") or {}).get("config")
    if saved_model is not None:          # checkpoints from before these settings
        saved_model = {"tile_span": (), "tile_origin": (), "product_modes": 0, **saved_model}
    if saved_model != asdict(model.config):
        raise ValueError(
            "Checkpoint model configuration differs; use a new checkpoint path.")

    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if balancer is not None and ckpt.get("loss_weights"):
        balancer.load(ckpt["loss_weights"])

    for name, values in ckpt["history"].items():
        getattr(history, name).extend(values)

    print(f"resumed from {config.checkpoint_path} at epoch {ckpt['epoch']}",
        file=sys.stderr, flush=True)

    return ckpt["epoch"] + 1


def split_cases(cases: list[ConditionalCase], chi: float, seed: int = 0
                ) -> tuple[list[ConditionalCase], list[ConditionalCase]]:
    """Split a case family into a train fraction ``chi`` and a held-out remainder."""
    import numpy as np

    order = np.random.default_rng(seed).permutation(len(cases))
    n_train = max(1, round(len(cases) * chi))
    train_idx = set(order[:n_train].tolist())
    train = [c for i, c in enumerate(cases) if i in train_idx]
    held = [c for i, c in enumerate(cases) if i not in train_idx]
    return train, held
