"""Window means and fluctuations read from an 8-variable case on a small grid (data/fluct_minutes.py)."""
import json

import numpy as np

from wrf_pinn.data.conditional_case import STATE_VARS
from wrf_pinn.data.fluct_minutes import (
    VARS, case_names, case_path, completion, next_window, read_window, read_window_tke)
from wrf_pinn.training.coupled import read_extra

GRID, LEADS = (4, 4, 5), 15


def _dataset(root):
    rng = np.random.default_rng(0)
    off, scale = np.arange(1.0, 9.0), np.linspace(2.0, 3.0, 8)
    phys = off + scale * rng.random((LEADS,) + GRID + (8,))                    # (lead, x, y, z, variable)
    x, y, z = 100.0 + 50 * np.arange(4), 300.0 + 50 * np.arange(4), np.array([2.5, 7.5, 12.6, 17.7, 23.0])
    xyz = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1).reshape(-1, 3)
    height = 200.0 + rng.random((4, 4))
    terrain = np.stack([*np.meshgrid(x, y, indexing="ij"), height], -1).reshape(-1, 3)
    (root / "train").mkdir()
    np.savez(root / "train" / "tile_y000_x001_win0.npz", terrain=terrain.astype(np.float32),
             targets=((phys - off) / scale).reshape(-1, 8).astype(np.float32),
             initial_coords=np.c_[xyz / 1000.0, np.zeros(len(xyz))].astype(np.float32))
    (root / "metadata.json").write_text(json.dumps({
        "normalization": {"state_offset": off.tolist(), "state_scale": scale.tolist(),
                          "coord_offset": [0.0] * 4, "coord_scale": [1000.0] * 4},
        "grid": {"terrain_top_height": 4036.45, "seconds_between_snapshots": 60.0},
        "settings": {"tile_cells": 4, "levels": 5, "snapshots_per_window": LEADS + 1}}))
    return phys, height, z


def test_means_fluctuations_and_stresses(tmp_path):
    phys, height, z = _dataset(tmp_path)
    c = completion(tmp_path)
    assert c["grid"] == GRID and c["dt"] == 900.0
    assert case_names(tmp_path, "train") == ["tile_y000_x001_win0"]
    path = case_path(tmp_path, "train", "tile_y000_x001_win0")

    want = np.moveaxis(phys[..., [STATE_VARS.index(v) for v in VARS]], -1, 1)  # (lead, 6, x, y, z)
    mean, fluct, h = read_window(path, c)
    np.testing.assert_allclose(mean, want.mean(0), rtol=1e-5)
    np.testing.assert_allclose(fluct, want - want.mean(0), atol=1e-5)
    np.testing.assert_allclose(h, height, rtol=1e-6)

    e32, zstar = read_window_tke(path, c)
    np.testing.assert_allclose(e32, (phys[..., STATE_VARS.index("e_sgs")] ** 1.5).mean(0), rtol=1e-5)
    np.testing.assert_allclose(zstar, z, rtol=1e-5)

    extra = read_extra(path, c)
    np.testing.assert_allclose(extra["stress"], want[:, :3].var(0), rtol=1e-4)
    assert extra["node"].tolist() == list(range(4 * 4 * 5))


def test_next_window_keeps_the_zero_padding():
    assert next_window("tile_y012_x034_win0") == "tile_y012_x034_win1"
    assert next_window("tile0123_win09") == "tile0123_win10"
