"""Budget check of the 15-minute mean equations on FastEddy data alone (no model).

Plugs the FE window means into the model part of each mean equation (finite differences
on the FE grid, where training uses the network's exact derivatives) and adds the FE part
(storage, fluctuation fluxes, correlations, SGS) from data.mean_case. With perfect data
and discretization every residual would be zero; what is left is the floor the physics
loss cannot go below.

Writes to --out:
  mean_budget.txt    rms of every term and of the residual, per equation, all interior
                     nodes and by level
  mean_budget.png    the same by level (needs matplotlib; skipped without it)
  mean_scales.json   residual scales for train_conditional_lcc.py --mean-scales: per
                     equation the rms of its largest term, and the rms of FE's mean
                     surface fluxes

It never stops a job: problems are reported, and the exit status is 0 unless no window
could be read at all.

    python scripts/check_mean_budget.py CASES_DIR --n-windows 50 --out budget/ \
        --grid-spacing 15.0115 --step-seconds 0.025 --q-v-to-kg-per-kg 1e-3
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_conditional_lcc import _scaling_from_recipe  # noqa: E402

from wrf_pinn.config.physics import DEFAULT_PHYSICS  # noqa: E402
from wrf_pinn.config.scaling import VariableScale  # noqa: E402
from wrf_pinn.data import mean_case as mc  # noqa: E402
from wrf_pinn.training.train_conditional import ConditionalTrainConfig  # noqa: E402

SURFACE_NAMES = ("surface_stress_xz", "surface_stress_yz", "surface_heat_flux")
SURFACE_SCALE_KEYS = ("surface_stress_xz_scale", "surface_stress_yz_scale", "surface_heat_flux_scale")


def window_budget(path: Path, cfg) -> tuple[dict, np.ndarray]:
    """({equation: {term: (nz,) mean square over interior columns}}, surface (3, 2) mean
    squares of [residual, reference])."""
    with np.load(path) as blob:
        snap = mc.window_snapshots(path, blob, cfg)
        terms = mc.fe_terms(snap, cfg.physics)
        surf = mc.surface_terms(snap, blob, cfg)
    model = mc.model_terms_fd(terms["_mean"], terms["_ratio"], terms["_rho_h"],
                              snap["X"], snap["Y"], snap["Z"], cfg.physics)
    out = {}
    inner = (slice(1, -1), slice(1, -1))
    for eq in mc.MEAN_EQUATIONS:
        parts = {f"model {k}": v for k, v in model[eq].items()}
        parts.update({f"FE {k}": v for k, v in terms[eq].items()})
        parts["RESIDUAL"] = sum(parts.values())
        out[eq] = {k: (v[inner] ** 2).mean(axis=(0, 1)) for k, v in parts.items()}
    mean = terms["_mean"][:, :, 0].reshape(-1, terms["_mean"].shape[-1])
    A, Bx, By, rx, ry, C, D, rh = surf.T
    res = [-(A * mean[:, mc.U] + Bx) - rx, -(A * mean[:, mc.V] + By) - ry, C - D * mean[:, mc.TH] - rh]
    sq = np.array([[(r ** 2).mean(), (ref ** 2).mean()] for r, ref in zip(res, (rx, ry, rh))])
    return out, sq


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases_dir", type=Path)
    ap.add_argument("--split", default="train", choices=("train", "test"))
    ap.add_argument("--n-windows", type=int, default=50, help="windows spread evenly through the sorted list")
    ap.add_argument("--out", type=Path, default=Path("mean_budget"))
    ap.add_argument("--grid-spacing", type=float, default=15.0115)
    ap.add_argument("--step-seconds", type=float, default=0.025)
    ap.add_argument("--q-v-to-kg-per-kg", type=float, default=1e-3)
    ap.add_argument("--terrain-top-height", type=float, default=ConditionalTrainConfig.terrain_top_height)
    args = ap.parse_args()

    meta = json.loads((args.cases_dir / "metadata.json").read_text())
    recipe = meta["normalization"]
    source = _scaling_from_recipe(recipe, args.grid_spacing, args.step_seconds)
    cfg = ConditionalTrainConfig(
        source_scaling=source, scaling=replace(source, z=VariableScale(0.0, 3000.0)),
        terrain_xy_scale=args.grid_spacing, terrain_top_height=args.terrain_top_height,
        physics=replace(DEFAULT_PHYSICS, q_v_to_kg_per_kg=args.q_v_to_kg_per_kg),
        flux_offset=tuple(recipe["flux_offset"]), flux_scale=tuple(s or 1.0 for s in recipe["flux_scale"]),
        latent="raw")

    paths = sorted((args.cases_dir / args.split).glob("*.npz"))
    paths = paths[::max(1, len(paths) // max(1, args.n_windows))][:args.n_windows]
    sums, surf, used, failed = None, np.zeros((3, 2)), 0, []
    for p in paths:
        try:
            b, s = window_budget(p, cfg)
        except Exception as exc:      # report and go on: the check never blocks training
            failed.append(f"{p.name}: {exc}")
            continue
        sums = b if sums is None else {e: {k: sums[e][k] + v for k, v in t.items()} for e, t in b.items()}
        surf += s
        used += 1
        print(f"budget: {used}/{len(paths)} {p.name}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    if not used:
        print("budget check: no window could be read:\n  " + "\n  ".join(failed), file=sys.stderr)
        return 1
    rms = {e: {k: np.sqrt(v / used) for k, v in t.items()} for e, t in sums.items()}
    whole = {e: {k: float(np.sqrt((v ** 2).mean())) for k, v in t.items()} for e, t in rms.items()}
    surf_rms = np.sqrt(surf / used)

    lines = [f"Mean-equation budget on FE data: {used} windows of {args.cases_dir / args.split}",
             "rms over interior nodes; model terms use FE means and finite differences.", ""]
    for e in mc.MEAN_EQUATIONS:
        terms = {k: v for k, v in whole[e].items() if k != "RESIDUAL"}
        big = max(terms.values()) or 1.0
        lines.append(f"{e}: residual {whole[e]['RESIDUAL']:.3e} = {whole[e]['RESIDUAL'] / big:.2f} x largest term")
        lines += [f"    {k:<20s} {v:.3e}" for k, v in sorted(terms.items(), key=lambda kv: -kv[1])]
        prof = rms[e]["RESIDUAL"]
        lines.append("    residual by level (0, 5, ..., top): " + " ".join(f"{x:.1e}" for x in prof[::5]))
        lines.append("")
    lines.append("surface layer (expansion with FE means minus FE's own mean flux):")
    for name, (r, ref) in zip(SURFACE_NAMES, surf_rms):
        lines.append(f"    {name:<20s} residual {r:.3e}   flux rms {ref:.3e}")
    if failed:
        lines += ["", f"{len(failed)} windows failed:"] + [f"    {f}" for f in failed]
    (args.out / "mean_budget.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    scales = {"pde": {e: max(v for k, v in whole[e].items() if k != "RESIDUAL") for e in mc.MEAN_EQUATIONS},
              "surface": {k: float(ref) for k, (_, ref) in zip(SURFACE_SCALE_KEYS, surf_rms)}}
    (args.out / "mean_scales.json").write_text(json.dumps(scales, indent=2) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing: no plot", file=sys.stderr)
        return 0
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    for ax, e in zip(axes.flat, mc.MEAN_EQUATIONS):
        for k, v in rms[e].items():
            style = dict(color="black", lw=2.5) if k == "RESIDUAL" else dict(lw=1.2)
            ax.semilogx(np.maximum(v, 1e-12), np.arange(len(v)), label=k, **style)
        ax.set_title(e)
        ax.set_xlabel("rms over the level")
        ax.set_ylabel("grid level")
        ax.legend(fontsize=7)
    fig.suptitle(f"Mean-equation budget on FE data ({used} windows)")
    fig.savefig(args.out / "mean_budget.png", dpi=120)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
