"""One case (a time window) as its window means and its minute-by-minute fluctuations on the case's own grid.

Fluctuation = snapshot minus the mean of the window's lead snapshots (all but the first, t0), at each grid point.
Grid size, window length and normalization come from the dataset's metadata.json (scripts: preprocess_bnf.py); dry
density is one of the 8 stored variables."""
import json
import zipfile
from pathlib import Path

import numpy as np

from wrf_pinn.data.conditional_case import STATE_VARS

VARS = ("u", "v", "w", "theta", "rho_d", "p_prime")
UNITS = ("m/s", "m/s", "m/s", "K", "kg/m^3", "Pa")
_COLUMNS = [STATE_VARS.index(v) for v in VARS]     # stored columns, in VARS order
_E_SGS = STATE_VARS.index("e_sgs")


def completion(cases_dir) -> dict:
    """From metadata.json: normalization offsets and scales, terrain_top_height (m), grid (nx, ny, nz), and dt, the
    time between the means of consecutive windows (s; windows share their end snapshot)."""
    meta = json.loads((Path(cases_dir) / "metadata.json").read_text())
    c = {k: np.asarray(meta["normalization"][k], np.float64)
         for k in ("state_offset", "state_scale", "coord_offset", "coord_scale")}
    n, s = meta["grid"], meta["settings"]
    return {**c, "terrain_top_height": float(n["terrain_top_height"]),
            "grid": (s["tile_cells"], s["tile_cells"], s["levels"]),
            "dt": (s["snapshots_per_window"] - 1) * float(n["seconds_between_snapshots"])}


def case_names(cases_dir, split: str) -> list[str]:
    return sorted(p.stem for p in (Path(cases_dir) / split).rglob("*.npz"))


def next_window(name: str) -> str:
    """tile_y012_x034_win0 -> tile_y012_x034_win1 (the window number keeps its zero padding)."""
    tile, win = name.split("_win")
    return f"{tile}_win{int(win) + 1:0{len(win)}d}"


def case_path(cases_dir, split: str, name: str) -> Path:
    """case name -> its .npz, in split/win<WW>/ (Jetstream2 layout) or directly in split/."""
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
    """One case -> mean (6, nx, ny, nz), fluct (n_leads, 6, nx, ny, nz), height (nx, ny), all float32.
    Variables in VARS order, physical units (UNITS); height in metres."""
    a = read_arrays(path, ("targets", "initial_coords", "terrain"))
    ic, ter = a["initial_coords"], a["terrain"]
    n = len(ic)
    f = (a["targets"].reshape(-1, n, len(STATE_VARS)).astype(np.float64) * c["state_scale"] + c["state_offset"])[..., _COLUMNS]
    xyz = ic[:, :3].astype(np.float64) * c["coord_scale"][:3] + c["coord_offset"][:3]   # grid x, grid y, z* (m)
    ix, iy, iz = (np.unique(xyz[:, k], return_inverse=True)[1] for k in range(3))
    tx, ty = (np.unique(ter[:, k], return_inverse=True)[1] for k in range(2))
    GRID = c["grid"]
    height = np.zeros(GRID[:2]); height[tx, ty] = ter[:, 2]
    m = f.mean(0)
    mean = np.zeros((6,) + GRID, np.float32); mean[:, ix, iy, iz] = m.T
    fluct = np.zeros((len(f), 6) + GRID, np.float32); fluct[:, :, ix, iy, iz] = (f - m).transpose(0, 2, 1)
    return mean, fluct, height.astype(np.float32)

def read_window_tke(path, c: dict):
    """One case -> extra fields for the TKE residual, float32:
    e_sgs_32 (nx, ny, nz): window mean of e_sgs**1.5 over the lead snapshots (m^3/s^3), raised to 1.5 per snapshot before
    averaging (<e^1.5> is not <e>^1.5); zstar (nz,): terrain-following level heights z* (m), the same at every column."""
    a = read_arrays(path, ("targets", "initial_coords"))
    ic = a["initial_coords"]
    n = len(ic)
    e = a["targets"].reshape(-1, n, len(STATE_VARS))[..., _E_SGS].astype(np.float64) * c["state_scale"][_E_SGS] + c["state_offset"][_E_SGS]
    xyz = ic[:, :3].astype(np.float64) * c["coord_scale"][:3] + c["coord_offset"][:3]   # grid x, grid y, z* (m)
    ix, iy, iz = (np.unique(xyz[:, k], return_inverse=True)[1] for k in range(3))
    e32 = np.zeros(c["grid"], np.float32)
    e32[ix, iy, iz] = (np.clip(e, 0.0, None) ** 1.5).mean(0)
    return e32, np.unique(xyz[:, 2]).astype(np.float32)