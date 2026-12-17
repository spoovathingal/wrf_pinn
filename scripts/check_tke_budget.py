"""TKE budget of the FastEddy data itself (physics/residuals_tke.py with the simulation's own fluctuations), before any
training. Shows each term's size and sign by height, how far the data is from closing the budget (the residual floor
the model can't beat), and saves per-level scales for the residual loss.

Output (--out): tke_budget.npz with zstar (51,), terms (names), profile (terms, 51) = mean over windows and interior
columns, rms (terms, 51), scale (51,) per level for tke_loss = rms of the local source terms (buoyancy, shear,
dissipation) combined, windows (names used). "residual" includes pressure transport; "residual_no_p" leaves it out.
tke_budget.png with the profiles, if matplotlib is installed. Prints a table at a few heights."""
import argparse, json
from pathlib import Path

import numpy as np
import torch

from wrf_pinn.data.fluct_minutes import case_path, completion, read_window, read_window_tke
from wrf_pinn.physics.grid_ops import TileGrid, interior_mask
from wrf_pinn.physics.residuals_tke import TERMS as BUDGET, pair_terms, tke_residual, tke_terms

TERMS = BUDGET + ("residual_no_p", "residual_reduced")

ap = argparse.ArgumentParser()
ap.add_argument("--cases-dir", type=Path, required=True, help="land15 root (metadata.json, train/, test/)")
ap.add_argument("--out", type=Path, required=True, help="folder for tke_budget.npz and tke_budget.png")
ap.add_argument("--split", default="train")
ap.add_argument("--n", type=int, default=50, help="random windows, seed 0 (only those present on disk are used)")
ap.add_argument("--storage", action="store_true", help="storage from each window and the next window of its tile")
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
meta = json.load(open(args.cases_dir / "metadata.json"))
C = completion(args.cases_dir)
zt = float(C["terrain_top_height"])
nxt = lambda n: f"{n.split('_win')[0]}_win{int(n.split('_win')[1]) + 1:02d}"


def find(name):
    """Path of a window in either split, or None."""
    for split in (args.split, *(s for s in ("train", "test") if s != args.split)):
        if name in meta["cases"].get(split, ()) and case_path(args.cases_dir, split, name).exists():
            return case_path(args.cases_dir, split, name)


names = [n for n in sorted(meta["cases"][args.split]) if case_path(args.cases_dir, args.split, n).exists()
         and (not args.storage or find(nxt(n)))]
names = [names[i] for i in np.sort(np.random.default_rng(0).permutation(len(names))[:args.n])]
if not names:
    raise SystemExit(f"no {args.split} windows found under {args.cases_dir}")

mask = interior_mask((32, 32, 51))
col = mask.any(-1)                                             # interior columns
s1 = torch.zeros(len(TERMS), 51, dtype=torch.float64); s2 = torch.zeros_like(s1)
for k, name in enumerate(names):
    paths = [case_path(args.cases_dir, args.split, name)] + ([find(nxt(name))] if args.storage else [])
    win = [read_window(p, C) + read_window_tke(p, C) for p in paths]           # (mean, fluct, h, e32, zs) per window
    mean, fluct, h, e32 = (torch.from_numpy(np.stack([w[i] for w in win])) for i in range(4))
    zs = win[0][4]
    t = (pair_terms if args.storage else tke_terms)(fluct, mean, e32, h, TileGrid(h, torch.from_numpy(zs), zt))
    t["residual_no_p"] = tke_residual(t, "full", pressure=False)
    t["residual_reduced"] = tke_residual(t, "reduced")
    for i, n in enumerate(TERMS):
        v = t[n][0][col].double()                              # (interior columns, 51)
        s1[i] += v.mean(0); s2[i] += v.pow(2).mean(0)
    print(f"  {k+1}/{len(names)} {name}", flush=True)
profile, rms = (s1 / len(names)).numpy(), (s2 / len(names)).sqrt().numpy()
scale = np.sqrt(sum(rms[TERMS.index(n)] ** 2 for n in ("buoyancy", "shear", "dissipation")))
np.savez(args.out / "tke_budget.npz", zstar=zs, terms=np.array(TERMS), profile=profile, rms=rms, scale=scale,
         windows=np.array(names))

print(f"{len(names)} {args.split} windows; mean over interior columns, m^2/s^3")
print("  z* (m) " + "".join(f"{n:>14}" for n in TERMS))
for kz in (1, 3, 6, 10, 20, 30, 40, 49):
    print(f"  {zs[kz]:7.0f}" + "".join(f"{profile[i, kz]:14.3e}" for i in range(len(TERMS))))
print("rms over cells, relative to the scale (rms of buoyancy, shear and dissipation combined)")
for kz in (1, 3, 6, 10, 20, 30, 40, 49):
    print(f"  {zs[kz]:7.0f}" + "".join(f"{rms[i, kz] / max(scale[kz], 1e-30):14.2f}" for i in range(len(TERMS))))
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
    for i, n in enumerate(TERMS):
        ax[0].plot(profile[i], zs, label=n, lw=2.5 if n.startswith("residual") else 1.5, ls="--" if n.startswith("residual") else "-")
        ax[1].plot(rms[i], zs, label=n, lw=2.5 if n.startswith("residual") else 1.5, ls="--" if n.startswith("residual") else "-")
    ax[0].axvline(0, c="k", lw=0.5); ax[0].set_xlabel("mean (m$^2$/s$^3$)"); ax[1].set_xlabel("rms (m$^2$/s$^3$)")
    ax[1].set_xscale("log"); ax[0].set_ylabel("z* (m)"); ax[0].legend(fontsize=8)
    fig.suptitle(f"Resolved TKE budget from FastEddy data, {len(names)} {args.split} windows"
                 + (" (storage from the next window)" if args.storage else "")); fig.tight_layout()
    fig.savefig(args.out / "tke_budget.png", dpi=120)
except ImportError:
    pass
print(f"saved {args.out / 'tke_budget.npz'}")
