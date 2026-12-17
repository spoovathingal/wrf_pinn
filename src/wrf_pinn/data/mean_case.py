"""One 15-minute window for the mean-equation physics loss (``--mean-physics``).

The model predicts window means <u>, <v>, <w>, <theta_d>, <p'>, <q_v>, <rho_d> (e_sgs is
still an output but no mean equation uses it). Each mean equation is split into

    model part  (from the predicted means, differentiated by the network)
  + FE part     (everything else, computed here from the FastEddy snapshots).

Averaging is the plain (Reynolds) mean over the window's 15 lead snapshots, the same
set ``--time-mean`` averages, so <a'> = 0 and every red term of Mean_FluctuationEqs.tex
drops out. With rho = rho_d, r = rho_d / rho_m = 1 / (1 + q_v) and
rho_m,prime = rho_m - rho_h (rho_h: the fixed hydrostatic base state):

continuity  model: d_j(<rho><u_j>)
            FE:    storage(rho) + d_j<rho'u_j'>
momentum i  model: d_j(<rho><u_i><u_j>) + <r> d_i<p'> + g d_i3 <r>(<rho>(1 + <q_v>) - rho_h)
            FE:    storage(rho u_i)
                   + d_j(<rho><u_i'u_j'> + <u_i><rho'u_j'> + <u_j><rho'u_i'> + <rho'u_i'u_j'>)
                   + <r' d_i p'> + g d_i3 (<r' rho_m,prime'> + <r><rho'q_v'>)
                   + d_j<u_i'u_j'>                         (SGS = L + C + R, only R is left)
scalar a    model: d_j(<rho><u_j><a>)                      (a = theta_d, or q_v in data units)
            FE:    storage(rho a)
                   + d_j(<rho><u_j'a'> + <u_j><rho'a'> + <a><rho'u_j'> + <rho'u_j'a'>)
                   + d_j<(rho u_j)'a'>                     (SGS, only R is left)

storage(X) = [X(t_end) - X(t_start)] / T, the window average of dX/dt, with t_start the
window's t0 snapshot, t_end its last lead and T the time between them (15 min).
The <rho'q_v'> buoyancy piece is <rho_m> - <rho>(1 + <q_v>), so <rho_m,prime> stays as
written in the tex while the model only predicts <rho> and <q_v>.
The SGS R term is kept as written in the tex, so it repeats the Reynolds stress already in
the flux (Marc, 16 Dec 2026). The momentum SGS stress has no rho_d (as in the tex).

Derivatives of FE fields are second-order finite differences on the FE grid at constant
altitude (terrain-following chain rule, one-sided at the edges); only interior nodes are
marked valid. Units are SI, except q_v and the water-vapour equation, which stay in the
dataset's units (g/kg) like ``residuals_pde``; rho_m uses q_v in kg/kg.

Surface layer (tex slide 6, red terms dropped), per first-level column, means over the
same 15 leads, c_d and c_h from FE per snapshot (``_surface_layer_transfer_coefficients``)
and theta_s inferred from FE as in ``stack_cases``:

<tau_i3> = -(A <u_i,1> + B_i),     <tau_theta3> / c_p = C - D <theta_1>

A, B_i, C, D hold every FE mean and correlation of the expansion; <u_i,1> and <theta_1>
come from the model. The reference is FE's own mean surface flux: -<rho_1 u*^2 u_i,1/U_1>
from fricVel, and <htFlux> (K m/s, so tau_theta3 is divided by c_p).

Model inputs: window 0 of a tile starts from its instantaneous t0 field; window k >= 1
from the mean of window k-1 (read from the same dataset's train/ or test/ folder). That
field, and its side faces held constant over the window, build the latent exactly like
``--initial-from-targets``. The loss targets stay the current window's mean.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from wrf_pinn.data.conditional_case import (
    ConditionalCase, STATE_VARS, latent_vector, read_conditional_case,
)
from wrf_pinn.data.seven_var import _completion, rho_d_from_state

#: the six mean equations, in the PDE loss order
MEAN_EQUATIONS = ("mass", "x_momentum", "y_momentum", "z_momentum",
                  "potential_temperature", "water_vapor")
#: columns of mean_fields["surface"]
SURFACE_COLUMNS = ("A", "B_x", "B_y", "ref_x", "ref_y", "C", "D", "ref_heat")

U, V, W, TH, PP, QV, E, RHO = range(8)


# ---------------------------------------------------------------------------- grid
def fd_grad(a: np.ndarray, X: np.ndarray, Y: np.ndarray, Z: np.ndarray):
    """d/dx, d/dy, d/dz at constant altitude of grid fields a (..., nx, ny, nz) on a
    terrain-following grid: node (i, j, k) at X(i, j, k), Y(i, j, k), Z(i, j, k)."""
    g = lambda f, ax: np.gradient(f, axis=ax)
    xi, yj = g(X, -3), g(Y, -2)
    zi, zj, zk = g(Z, -3), g(Z, -2), g(Z, -1)
    az = g(a, -1) / zk
    return (g(a, -3) - zi * az) / xi, (g(a, -2) - zj * az) / yj, az


def divergence(fx: np.ndarray, fy: np.ndarray, fz: np.ndarray, X, Y, Z) -> np.ndarray:
    """d_j f_j by fd_grad."""
    return fd_grad(fx, X, Y, Z)[0] + fd_grad(fy, X, Y, Z)[1] + fd_grad(fz, X, Y, Z)[2]


def _dataset_dir(path: Path) -> Path:
    return Path(path).parent.parent


def previous_window(path: str | Path) -> "Path | None":
    """The npz of window k-1 of the same tile (train/ or test/), or None for window 0."""
    path = Path(path)
    m = re.fullmatch(r"(.*_win)(\d+)", path.stem)
    if m is None:
        raise ValueError(f"{path}: name must end in _winNN.")
    k = int(m.group(2))
    if k == 0:
        return None
    name = f"{m.group(1)}{k - 1:0{len(m.group(2))}d}.npz"
    for folder in (path.parent, *(_dataset_dir(path) / s for s in ("train", "test"))):
        if (folder / name).exists():
            return folder / name
    raise FileNotFoundError(f"{path}: previous window {name} not found next to it or in train/, test/.")


# ---------------------------------------------------------------------------- snapshots
def window_snapshots(path: str | Path, blob, cfg) -> dict:
    """All 16 snapshots (t0 + 15 leads) of a window in physical units on its grid.

    Returns state (16, nx, ny, nz, 8) in STATE_VARS order (q_v in data units), the node
    coordinates X, Y, Z (metres, Z altitude), terrain height h per column (nx, ny), the
    grid shape, the snapshot times in seconds, and the completion dict."""
    c = _completion(str(_dataset_dir(path)))
    so, ss, co, cs = c["state_offset"], c["state_scale"], c["coord_offset"], c["coord_scale"]
    top = float(c["terrain_top_height"])
    ic = blob["initial_coords"].astype(np.float64) * cs + co        # x, y grid index; z source m
    axes = [np.unique(ic[:, a]) for a in range(3)]
    nx, ny, nz = (len(a) for a in axes)
    n = nx * ny * nz
    if len(ic) != n:
        raise ValueError(f"{path}: initial points are not a full grid.")
    targets = blob["targets"]
    nv = targets.shape[1]
    leads = targets.shape[0] // n
    if targets.shape[0] != leads * n:
        raise ValueError(f"{path}: targets are not whole grids.")
    interior = blob["interior"] if "interior" in blob.files else None
    if interior is not None and not np.allclose(interior[:n, :3], blob["initial_coords"][:, :3], atol=1e-6):
        raise ValueError(f"{path}: interior points are not the initial grid.")

    terrain = blob["terrain"].astype(np.float64)
    key = lambda x, y: np.rint(x).astype(np.int64) * 1_000_003 + np.rint(y).astype(np.int64)
    tk = key(terrain[:, 0], terrain[:, 1])
    order = np.argsort(tk)
    pos = np.searchsorted(tk[order], key(ic[:, 0], ic[:, 1]))
    h = terrain[order[np.minimum(pos, len(order) - 1)], 2]
    if np.any(tk[order[np.minimum(pos, len(order) - 1)]] != key(ic[:, 0], ic[:, 1])):
        raise ValueError(f"{path}: grid points off the case's terrain.")
    alt_eos = h + ic[:, 2] * (1.0 - h / top)                         # as the rho_d completion
    alt = h + ic[:, 2] * (1.0 - h / cfg.terrain_top_height)          # as stack_cases

    ini = blob["ini_raw"].astype(np.float64)                         # (nv, nz, nx*ny)
    first = ini.transpose(2, 1, 0).reshape(n, ini.shape[0])
    norm = np.concatenate([first[None], targets.astype(np.float64).reshape(leads, n, nv)])
    phys = norm * ss[:nv] + so[:nv]
    if nv == len(STATE_VARS) - 1:                                     # 7 variables: rebuild rho_d
        rho = rho_d_from_state(phys[..., TH], phys[..., PP], phys[..., QV], alt_eos, c)
        phys = np.concatenate([phys, rho[..., None]], axis=-1)
    elif nv != len(STATE_VARS):
        raise ValueError(f"{path}: targets must have 7 or 8 variables.")

    times = blob["times"].astype(np.float64)
    step_seconds = cfg.source_scaling.t.scale / cs[3]
    shape = (nx, ny, nz)
    return {
        "state": phys.reshape(leads + 1, *shape, len(STATE_VARS)),
        "X": (ic[:, 0] * cfg.terrain_xy_scale).reshape(shape),
        "Y": (ic[:, 1] * cfg.terrain_xy_scale).reshape(shape),
        "Z": alt.reshape(shape), "h": h.reshape(shape)[..., 0],
        "shape": shape, "seconds": (times - times[0]) * step_seconds,
        "completion": c, "grid_xy": ic[:, :2].reshape(*shape, 2)[:, :, 0],
    }


def normalized(state: np.ndarray, c: dict) -> np.ndarray:
    """Physical STATE_VARS fields -> dataset-normalized (the model's data units)."""
    return (state - c["state_offset"]) / c["state_scale"]


# ---------------------------------------------------------------------------- FE terms
def fe_terms(snap: dict, physics) -> dict:
    """The FE part of every mean equation, term by term, on the grid (nx, ny, nz).

    Returns {equation: {term: field}} plus "_ratio", "_rho_h", "_mean" (the FE means,
    (nx, ny, nz, 8)) for the model part. Terms: storage, flux (resolved fluctuation
    fluxes), sgs, and for momentum pressure_corr, buoyancy_corr."""
    s, X, Y, Z = snap["state"], snap["X"], snap["Y"], snap["Z"]
    c = snap["completion"]
    g = physics.constants.gravity
    qk = physics.q_v_to_kg_per_kg
    T = snap["seconds"][-1] - snap["seconds"][0]
    lead = s[1:]                                                      # the 15 averaged snapshots
    mean = lead.mean(0)
    f = lead - mean
    rho, rho_f = mean[..., RHO], f[..., RHO]
    vel = [mean[..., i] for i in (U, V, W)]
    vel_f = [f[..., i] for i in (U, V, W)]
    avg = lambda a: a.mean(0)
    div = lambda fx, fy, fz: divergence(fx, fy, fz, X, Y, Z)
    storage = lambda a: (a[-1] - a[0]) / T                           # a over all 16 snapshots

    out = {}
    rho_u_f = [avg(rho_f * uf) for uf in vel_f]                       # <rho'u_j'>
    out["mass"] = {"storage": storage(s[..., RHO]), "flux": div(*rho_u_f)}

    q_kg = lead[..., QV] * qk
    ratio_all = 1.0 / (1.0 + q_kg)
    ratio = avg(ratio_all)
    ratio_f = ratio_all - ratio
    rho_m_f = lead[..., RHO] * (1.0 + q_kg)
    rho_m_f = rho_m_f - avg(rho_m_f)
    rho_q = avg(rho_f * f[..., QV] * qk)                              # <rho'q_v'> in kg/kg
    dp = fd_grad(lead[..., PP], X, Y, Z)                              # per lead
    for i, name in enumerate(("x_momentum", "y_momentum", "z_momentum")):
        flux = [rho * avg(vel_f[i] * vel_f[j]) + vel[i] * rho_u_f[j] + vel[j] * rho_u_f[i]
                + avg(rho_f * vel_f[i] * vel_f[j]) for j in range(3)]
        terms = {
            "storage": storage(s[..., RHO] * s[..., U + i]),
            "flux": div(*flux),
            "pressure_corr": avg(ratio_f * dp[i]),
            "buoyancy_corr": (g * (avg(ratio_f * rho_m_f) + ratio * rho_q) if i == 2
                              else np.zeros_like(rho)),
            "sgs": div(*[avg(vel_f[i] * vel_f[j]) for j in range(3)]),
        }
        out[name] = terms

    rho_u_lead = [lead[..., RHO] * lead[..., i] for i in (U, V, W)]
    rho_u_lead_f = [a - avg(a) for a in rho_u_lead]                   # (rho u_j)'
    for name, a in (("potential_temperature", TH), ("water_vapor", QV)):
        am, af = mean[..., a], f[..., a]
        flux = [rho * avg(vel_f[j] * af) + vel[j] * avg(rho_f * af) + am * rho_u_f[j]
                + avg(rho_f * vel_f[j] * af) for j in range(3)]
        out[name] = {"storage": storage(s[..., RHO] * s[..., a]), "flux": div(*flux),
                     "sgs": div(*[avg(rho_u_lead_f[j] * af) for j in range(3)])}

    dp_base = np.gradient(c["p_base_pa"], c["altitude_m"])
    out["_rho_h"] = -np.interp(Z, c["altitude_m"], dp_base) / g
    out["_ratio"] = ratio
    out["_mean"] = mean
    return out


def model_terms_fd(mean: np.ndarray, ratio: np.ndarray, rho_h: np.ndarray, X, Y, Z,
                   physics) -> dict:
    """The model part of every mean equation, from given means (nx, ny, nz, 8) by finite
    differences: what the network's exact derivatives approximate (budget check, tests)."""
    g = physics.constants.gravity
    qk = physics.q_v_to_kg_per_kg
    rho = mean[..., RHO]
    vel = [mean[..., i] for i in (U, V, W)]
    div = lambda fs: divergence(*fs, X, Y, Z)
    out = {"mass": {"advection": div([rho * u for u in vel])}}
    dp = fd_grad(mean[..., PP], X, Y, Z)
    rho_m_prime = rho * (1.0 + mean[..., QV] * qk) - rho_h
    for i, name in enumerate(("x_momentum", "y_momentum", "z_momentum")):
        out[name] = {"advection": div([rho * vel[i] * u for u in vel]),
                     "pressure": ratio * dp[i],
                     "buoyancy": g * ratio * rho_m_prime if i == 2 else np.zeros_like(rho)}
    for name, a in (("potential_temperature", TH), ("water_vapor", QV)):
        out[name] = {"advection": div([rho * u * mean[..., a] for u in vel])}
    return out


def surface_terms(snap: dict, blob, cfg) -> np.ndarray:
    """SURFACE_COLUMNS per first-level column, (nx * ny, 8), column order x slow."""
    from wrf_pinn.physics.residuals_boundary import _surface_layer_transfer_coefficients
    c = snap["completion"]
    nx, ny, _ = snap["shape"]
    lev = snap["state"][1:, :, :, 0].reshape(-1, nx * ny, len(STATE_VARS))   # (15, ncol, 8)
    rho, u, v, th = lev[..., RHO], lev[..., U], lev[..., V], lev[..., TH]
    speed = np.sqrt(u * u + v * v)

    surface = blob["surface"].astype(np.float64)                       # (16, ns, 5)
    if surface.shape[0] != snap["state"].shape[0] or surface.shape[1] != nx * ny:
        raise ValueError("surface rows must be one per column at every snapshot.")
    sxy = surface[0, :, :2] * c["coord_scale"][:2] + c["coord_offset"][:2]
    key = lambda xy: np.rint(xy[:, 0]).astype(np.int64) * 1_000_003 + np.rint(xy[:, 1]).astype(np.int64)
    col_key = key(snap["grid_xy"].reshape(-1, 2))
    lookup = {k: i for i, k in enumerate(key(sxy))}
    try:
        rows = np.array([lookup[k] for k in col_key])                  # surface row per column
    except KeyError:
        raise ValueError("surface points do not match the grid columns.") from None
    flux = surface[1:, rows, 3:] * np.asarray(cfg.flux_scale) + np.asarray(cfg.flux_offset)
    ustar, hflux = flux[..., 0], flux[..., 1]

    h = snap["h"].reshape(-1)
    gx = snap["grid_xy"].reshape(-1, 2)
    z0m = c["z0m"][np.rint(gx[:, 1]).astype(np.int64), np.rint(gx[:, 0]).astype(np.int64)]
    z1 = cfg.fe_surface_reference_z * (1.0 - h / cfg.terrain_top_height)
    t = lambda a: torch.as_tensor(np.broadcast_to(a, th.shape).reshape(-1, 1).copy(), dtype=torch.float64)
    cd, ch = _surface_layer_transfer_coefficients(t(th), t(z1), t(z0m), t(ustar), t(hflux),
                                                  cfg.physics, check_values=True)
    cd, ch = cd.numpy().reshape(th.shape), ch.numpy().reshape(th.shape)
    th_s = th + hflux / (ch * speed)

    m = lambda a: a.mean(0)
    p = lambda a: a - m(a)
    rm, cm, Um = m(rho), m(cd), m(speed)
    rf, cf, Uf = p(rho), p(cd), p(speed)
    A = Um * (rm * cm + m(rf * cf)) + cm * m(rf * Uf) + rm * m(cf * Uf) + m(rf * cf * Uf)

    def B(ui):
        f = p(ui)
        return (m(rf * f) * cm * Um + m(cf * f) * rm * Um + m(f * Uf) * rm * cm
                + m(rf * cf * f) * Um + m(rf * f * Uf) * cm + m(cf * f * Uf) * rm
                + m(rf * cf * f * Uf))

    chm, chf = m(ch), p(ch)
    D = chm * Um + m(chf * Uf)
    tsm, tsf, t1f = m(th_s), p(th_s), p(th)
    C = (D * tsm + Um * m(chf * tsf) + chm * m(Uf * tsf) + m(chf * Uf * tsf)
         - (Um * m(chf * t1f) + chm * m(Uf * t1f) + m(chf * Uf * t1f)))
    ref = lambda ui: m(-rho * ustar ** 2 * ui / speed)
    return np.stack([A, B(u), B(v), ref(u), ref(v), C, D, m(hflux)], axis=1)


# ---------------------------------------------------------------------------- the case
def _faces_of(points: np.ndarray, case: ConditionalCase, n_times: int) -> np.ndarray:
    """Side faces (n_faces, n_times, face_len, n_state) of a grid field (n, n_state),
    held constant in time, in the order of case.boundary."""
    ic = np.asarray(case.initial_coords)
    axes = [np.unique(ic[:, a]) for a in range(3)]
    _, ny, nz = (len(a) for a in axes)
    xyz = np.asarray(case.boundary_coords)[:, 0, :, :3]                    # (face, face_len, 3)
    idx = [np.abs(xyz[..., a, None] - axes[a]).argmin(-1) for a in range(3)]
    node = (idx[0] * ny + idx[1]) * nz + idx[2]
    return np.repeat(points[node][:, None], n_times, axis=1)


def mean_fields(path: str | Path, cfg, blob=None) -> tuple[dict, dict]:
    """(mean_fields for the case, the window's snapshots). See the module docstring."""
    if blob is None:
        with np.load(path) as b:
            return mean_fields(path, cfg, b)
    snap = window_snapshots(path, blob, cfg)
    terms = fe_terms(snap, cfg.physics)
    n = int(np.prod(snap["shape"]))
    source = np.stack([sum(terms[e].values()).reshape(n) for e in MEAN_EQUATIONS], 1)
    valid = np.zeros(snap["shape"], dtype=bool)
    valid[1:-1, 1:-1, 1:-1] = True
    valid &= np.isfinite(source).all(1).reshape(snap["shape"])
    fields = {
        "source": source, "ratio": terms["_ratio"].reshape(n, 1),
        "rho_h": terms["_rho_h"].reshape(n, 1), "valid": valid.reshape(n, 1),
        "surface": surface_terms(snap, blob, cfg),
    }
    return {k: np.nan_to_num(v.astype(np.float32)) for k, v in fields.items()}, snap


def input_field(path: str | Path, cfg, snap: dict) -> np.ndarray:
    """Normalized (n, 8) field the model starts from: t0 for window 0, else the mean of
    the previous window."""
    prev = previous_window(path)
    if prev is None:
        state = snap["state"][0]
    else:
        with np.load(prev) as b:
            state = window_snapshots(prev, b, cfg)["state"][1:].mean(0)
    return normalized(state, snap["completion"]).reshape(-1, len(STATE_VARS))


def read_mean_case(path: str | Path, cfg) -> ConditionalCase:
    """A ``--time-mean`` case (targets, walls = the window mean) whose latent is built from
    ``input_field`` and which carries ``mean_fields`` for the mean physics loss.
    ``cfg`` is the ConditionalTrainConfig (latent, scaling, physics, geometry)."""
    if cfg.latent not in ("raw", "raw_terrain"):
        raise ValueError("--mean-physics needs --latent raw or encoder (raw fields as inputs).")
    case = read_conditional_case(path, cfg.latent, initial_from_targets=True, time_mean=True)
    with np.load(path) as blob:
        fields, snap = mean_fields(path, cfg, blob)
    start = input_field(path, cfg, snap)
    nx, ny, nz = snap["shape"]
    ini = start.reshape(nx * ny, nz, -1).transpose(2, 1, 0).astype(np.float32)   # (8, nz, nx*ny)
    n_times = np.asarray(case.boundary).shape[2]
    faces = _faces_of(start, case, n_times).astype(np.float32)
    z = latent_vector({"bnd_raw": faces, "ini_raw": ini, "terrain": np.asarray(case.terrain)},
                      cfg.latent)
    if z.shape != np.asarray(case.z).shape:
        raise ValueError(f"{path}: mean-case latent {z.shape} differs from {np.asarray(case.z).shape}.")
    return replace(case, z=z, initial_raw=ini, mean_fields=fields)
