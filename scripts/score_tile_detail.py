#!/usr/bin/env python3
"""Does the mean model get the detail inside a tile? R2 on held-out and training tiles, from any checkpoint.

  overall   all points: mostly the wind profile and the differences between tiles
  detail    after removing each tile's average at every level: 1 = perfect, 0 = no better than that average

  python score_tile_detail.py CHECKPOINT CASES [--n 200]
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from wrf_pinn.data.conditional_case import STATE_VARS, read_conditional_case
from wrf_pinn.data.fluct_minutes import completion
from wrf_pinn.models.conditional import ConditionalModel, ConditionalModelConfig, RawProjection
from wrf_pinn.training.coupled import MEAN_VARS, read_extra


def load(path, grid, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    train, conf, w = ck["manifest"]["training"], ck["manifest"]["model"]["config"], ck["model"]
    out_dim, n_in = w["encoder.weight"].shape
    ter = tuple(grid[:2]) if train["latent"] == "raw_terrain" else None
    n_in += ter[0] * ter[1] if ter else 0
    model = ConditionalModel(n_in, ConditionalModelConfig(**conf), RawProjection(n_in, out_dim, terrain_grid=ter))
    model.load_state_dict(w)
    return model.to(device).eval(), train, ck["epoch"]


@torch.no_grad()
def fields(model, train, path, norm, device):
    """(simulation, model) window means of u, v, w, theta, each (4, nx, ny, nz)."""
    grid, n = norm["grid"], int(np.prod(norm["grid"]))
    extra, case = read_extra(path, norm), read_conditional_case(path, train["latent"], True, True)
    lead = len(case.interior) // n // 2
    c = np.asarray(case.interior[lead * n:(lead + 1) * n], np.float64)
    src, own, node = train["source_scaling"], train["scaling"], extra["node"].numpy()
    x = np.stack([c[:, k] * src[a]["scale"] + src[a]["offset"] for k, a in enumerate("xyzt")], 1)
    h = extra["height"].numpy().reshape(-1)[node // grid[2]]
    x[:, 2] = h + x[:, 2] * (1 - h / train["terrain_top_height"])
    x = np.stack([(x[:, k] - own[a]["offset"]) / own[a]["scale"] for k, a in enumerate("xyzt")], 1)
    z = model.encode(torch.as_tensor(case.z, dtype=torch.float32, device=device)[None])
    pred = model(torch.as_tensor(x, dtype=torch.float32, device=device), z).cpu().numpy()
    out = np.empty((4, n))
    for k, v in enumerate(MEAN_VARS):
        out[k, node] = pred[:, v] * own[STATE_VARS[v]]["scale"] + own[STATE_VARS[v]]["offset"]
    return extra["sim_mean"].numpy().astype(float), out.reshape(4, *grid)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("cases", type=Path)
    ap.add_argument("--n", type=int, default=200, help="random cases per split")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    norm = completion(a.cases)
    model, train, step = load(a.checkpoint, norm["grid"], a.device)
    print(f"{a.checkpoint}, step {step}")
    for split, name in (("test", "held-out"), ("train", "training")):
        paths = sorted((a.cases / split).glob("*.npz"))
        paths = [paths[i] for i in np.random.default_rng(0).permutation(len(paths))[:a.n]]
        sim, mod = (np.stack(f) for f in zip(*(fields(model, train, p, norm, a.device) for p in paths)))
        err, axes = mod - sim, (0, 2, 3, 4)
        detail = lambda f: f - f.mean((2, 3), keepdims=True)
        overall = 1 - (err ** 2).mean(axes) / sim.var(axes)
        inside = 1 - (detail(err) ** 2).mean(axes) / (detail(sim) ** 2).mean(axes)
        for label, r in (("overall", overall), ("detail", inside)):
            print(f"  {name:9s}{len(paths):4d} cases  {label:8s}" + "  ".join(f"{v} {x:+.2f}" for v, x in zip(("u", "v", "w", "theta"), r)))


if __name__ == "__main__":
    main()
