"""One land15 case (a 15-minute window) as its window means and its minute-by-minute fluctuations on the 32x32x51 grid.

Fluctuation = snapshot minus the mean of the window's 15 one-minute snapshots, at each grid point. Dry density rho_d is not
stored in 7-variable cases; it is rebuilt per snapshot from theta, p', q_v and altitude (seven_var.rho_d_from_state)."""
import zipfile
from pathlib import Path

import numpy as np

from wrf_pinn.data.seven_var import _completion, rho_d_from_state

VARS = ("u", "v", "w", "theta", "rho_d", "p_prime")
UNITS = ("m/s", "m/s", "m/s", "K", "kg/m^3", "Pa")
GRID = (32, 32, 51)
N_STORED = 7                                       # u, v, w, theta, p_prime, q_v, e_sgs


def completion(cases_dir) -> dict:
    """Normalization offsets/scales and the base-pressure profile for rebuilding rho_d (from the dataset's metadata.json)."""
    return _completion(str(cases_dir))


def case_path(cases_dir, split: str, name: str) -> Path:
    """tile<NNNN>_win<WW> -> its .npz, in split/win<WW>/ (Jetstream2 layout) or directly in split/."""
    p = Path(cases_dir) / split / f"win{name.split('_win')[1]}" / f"{name}.npz"
    return p if p.exists() else Path(cases_dir) / split / f"{name}.npz"


def read_arrays(path, keys) -> dict:
    with zipfile.ZipFile(path) as z:
        out = {}
        for k in keys:
            with z.open(k + ".npy") as f:
                out[k] = np.lib.format.read_array(f)
    return out


def read_window(path, c: dict):
    """One case -> mean (6, 32, 32, 51), fluct (15, 6, 32, 32, 51), height (32, 32), all float32.
    Variables in VARS order, physical units (UNITS); height in metres."""
    a = read_arrays(path, ("targets", "initial_coords", "terrain"))
    ic, ter = a["initial_coords"], a["terrain"]
    n = len(ic)
    s = a["targets"].reshape(-1, n, N_STORED).astype(np.float64) * c["state_scale"][:N_STORED] + c["state_offset"][:N_STORED]
    xyz = ic[:, :3].astype(np.float64) * c["coord_scale"][:3] + c["coord_offset"][:3]   # grid x, grid y, z* (m)
    ix, iy, iz = (np.unique(xyz[:, k], return_inverse=True)[1] for k in range(3))
    tx, ty = (np.unique(ter[:, k], return_inverse=True)[1] for k in range(2))
    height = np.zeros(GRID[:2]); height[tx, ty] = ter[:, 2]
    h = height[ix, iy]
    altitude = h + xyz[:, 2] * (1.0 - h / float(c["terrain_top_height"]))
    rho = rho_d_from_state(s[..., 3], s[..., 4], s[..., 5], altitude, c)                 # (15, n)
    f = np.stack([s[..., 0], s[..., 1], s[..., 2], s[..., 3], rho, s[..., 4]], -1)        # (15, n, 6)
    m = f.mean(0)
    mean = np.zeros((6,) + GRID, np.float32); mean[:, ix, iy, iz] = m.T
    fluct = np.zeros((len(f), 6) + GRID, np.float32); fluct[:, :, ix, iy, iz] = (f - m).transpose(0, 2, 1)
    return mean, fluct, height.astype(np.float32)

def read_window_tke(path, c: dict):
    """One case -> extra fields for the TKE residual, float32:
    e_sgs_32 (32, 32, 51): window mean of e_sgs**1.5 over the 15 snapshots (m^3/s^3), raised to 1.5 per snapshot before
    averaging (<e^1.5> is not <e>^1.5); zstar (51,): terrain-following level heights z* (m), the same at every column."""
    a = read_arrays(path, ("targets", "initial_coords"))
    ic = a["initial_coords"]
    n = len(ic)
    e = a["targets"].reshape(-1, n, N_STORED)[..., 6].astype(np.float64) * c["state_scale"][6] + c["state_offset"][6]
    xyz = ic[:, :3].astype(np.float64) * c["coord_scale"][:3] + c["coord_offset"][:3]   # grid x, grid y, z* (m)
    ix, iy, iz = (np.unique(xyz[:, k], return_inverse=True)[1] for k in range(3))
    e32 = np.zeros(GRID, np.float32)
    e32[ix, iy, iz] = (np.clip(e, 0.0, None) ** 1.5).mean(0)
    return e32, np.unique(xyz[:, 2]).astype(np.float32)