"""Conditional FastEddy PINN driver: one GPU or torchrun with multiple GPUs."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import timedelta

import logging
import os
from pathlib import Path
import sys
import time
import math

import numpy as np
import torch
import torch.distributed as dist

from wrf_pinn.config.physics import DEFAULT_PHYSICS
from wrf_pinn.evaluation.score import score_cases
from wrf_pinn.config.scaling import ResidualScalingConfig, VariableScale
from wrf_pinn.data.conditional_case import COORD_NAMES, STATE_VARS, ConditionalMetadata, read_conditional_case
from wrf_pinn.models.conditional import (
    RHO_D_INDEX, TKE_INDEX, ConditionalModel, ConditionalModelConfig, RawEncoder, RawProjection)
from wrf_pinn.training.train_conditional import (
    PDE_RAW_NAMES, ConditionalTrainConfig, train_conditional,
)

log = logging.getLogger("train_conditional_lcc")
# Physical-altitude normalization for the network, in metres; not a ceiling.
MODEL_Z_SCALE_METRES = 3000.0

def _scaling_from_recipe(recipe: dict, grid_spacing: float = 1.0,
                         step_seconds: float = 1.0) -> ResidualScalingConfig:
    """Recipe scaling; x, y stored as grid indices and t as solver steps are converted to
    metres and seconds by grid_spacing and step_seconds (normalized coordinates unchanged)."""
    if tuple(recipe["coord_names"]) != COORD_NAMES:
        raise ValueError(f"Normalization must use coordinates {COORD_NAMES}.")

    if tuple(recipe["state_vars"]) != STATE_VARS:
        raise ValueError(f"Normalization must include exactly {STATE_VARS}.")

    unit = {"x": grid_spacing, "y": grid_spacing, "t": step_seconds}
    values = {}
    for prefix, names in (("coord", COORD_NAMES), ("state", STATE_VARS)):
        offsets = recipe[f"{prefix}_offset"]
        scales = recipe[f"{prefix}_scale"]

        if len(offsets) != len(names) or len(scales) != len(names):
            raise ValueError(
                f"{prefix} normalization must contain {len(names)} offsets and scales.")

        for name, offset, scale in zip(names, offsets, scales, strict=True):
            if (not math.isfinite(offset) or not math.isfinite(scale) or scale <= 0.0):
                raise ValueError(
                    f"Invalid normalization for {name}: offset must be finite and scale finite and positive.")

            u = unit.get(name, 1.0) if prefix == "coord" else 1.0
            values[name] = VariableScale(offset=offset * u, scale=scale * u)

    return ResidualScalingConfig(**values)

def _raw_input_stats(paths: list[Path], read, n: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and spread per (state variable, level) of the raw initial field over n training
    cases spread evenly through the sorted list (the same on every rank). ``read`` loads a case."""
    pick = paths[::max(1, len(paths) // n)][:n]
    ini = np.stack([read(p).initial_raw.astype(np.float64) for p in pick])    # (n, nv, nz, nxy)
    mean, std = ini.mean(axis=(0, 3)), ini.std(axis=(0, 3))
    log.info("encoder input stats from %d cases: std per variable (level mean) %s",
             len(pick), np.array2string(std.mean(1), precision=4))
    return torch.as_tensor(mean, dtype=torch.float32), torch.as_tensor(std, dtype=torch.float32)


def _terrain_stats(paths: list[Path], n: int = 256) -> tuple[float, float, float]:
    """Mean and spread of subdomain-mean ground height, and spread of height about each
    subdomain's mean (m), over the same n training cases as _raw_input_stats."""
    pick = paths[::max(1, len(paths) // n)][:n]
    h = np.stack([np.load(p)["terrain"][:, 2].astype(np.float64) for p in pick])     # (n, nx*ny)
    mean = h.mean(axis=1)
    stats = float(mean.mean()), float(mean.std()), float((h - mean[:, None]).std())
    log.info("terrain stats from %d cases: subdomain mean %.0f +- %.0f m, shape spread %.1f m", len(pick), *stats)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cases_dir", type=Path)
    ap.add_argument(
        "--n-cases", type=int,
        help="Global case limit before splitting between GPUs")
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument(
        "--batch-cases", type=int, default=4,
        help="Cases per GPU per update")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--lazy", action="store_true")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument(
        "--q-v-to-kg-per-kg", type=float, default=1e-3,
        help="FastEddy g/kg: 0.001; data already in kg/kg: 1")
    ap.add_argument(
        "--local-rank", "--local_rank", type=int,
        default=int(os.environ.get("LOCAL_RANK", "0")))
    ap.add_argument(
        "--cases-per-pass", type=int, default=0,
        help="Cases per forward/backward pass per GPU; 0 uses the whole batch")
    ap.add_argument(
        "--readers", type=int, default=8,
        help="Reader threads per process in lazy mode")
    ap.add_argument(
        "--loader-workers", type=int, default=0,
        help="Worker processes per GPU in lazy mode; 0 uses reader threads")
    ap.add_argument(
        "--bf16-data", action="store_true",
        help="Use bf16 for data/initial/boundary forwards; physics stays fp32")
    ap.add_argument(
        "--compile", dest="compile_model", action="store_true",
        help="Enable torch.compile; initial steps include compilation time")
    ap.add_argument(
        "--events", default=None,
        help="Append rank-zero training events to this JSONL file")
    ap.add_argument("--terrain-top-height",type=float, default=4036.45,
        help=("FE terrain-compression height H in metres; "
            "4036.45 is the BNF value"),
    )
    ap.add_argument("--fe-surface-reference-z", type=float, default=DEFAULT_PHYSICS.sgs_reference_z[0],
        help=("First FE reference-level height before terrain compression, "
            "in metres; its local height above ground is z_ref*(1-h/H)"),
    )
    ap.add_argument(
        "--model-z-max", type=float, default=MODEL_Z_SCALE_METRES,
        help="Physical-height normalization scale (m); not a model ceiling")
    ap.add_argument("--lr", type=float, default=1e-3, help="(peak) learning rate")
    ap.add_argument(
        "--lr-min", type=float, default=None,
        help="cosine-decay the learning rate to this by the last epoch; omit for constant")
    ap.add_argument(
        "--boundary-weight", type=float, default=1.0,
        help="weight of the flow-boundary (side faces) loss")
    ap.add_argument(
        "--pde-weight", type=float, default=1.0,
        help="weight of the PDE loss (e.g. ~2e-6 with --predict-change, whose PDE starts ~3e5x its data loss)")
    ap.add_argument(
        "--latent", choices=("pod", "raw", "encoder"), default="pod",
        help="z: POD coeffs; the full raw fields through one linear layer; or through a learned conv encoder")
    ap.add_argument(
        "--predict-change", action="store_true",
        help="state = initial field + (t - t0)/T * network (needs --keep-raw cases)")
    ap.add_argument("--encoder-dim", type=int, default=256, help="encoder latent size")
    ap.add_argument("--grid-spacing", type=float, default=1.0,
                    help="metres per stored x, y unit: 1 for cases in metres (build_fe_cases.py); "
                         "15.0115 for grid-index cases (carve_encode_gpu.py)")
    ap.add_argument("--step-seconds", type=float, default=1.0,
                    help="seconds per stored t unit: 1 for cases in seconds; 0.025 for FastEddy-step cases")
    ap.add_argument("--initial-from-targets", action="store_true",
                    help="start each window at its first lead, all raw: no POD enters z or any loss "
                         "(POD-only cases such as cstldense128_5; window loses one snapshot)")
    ap.add_argument("--time-mean", action="store_true",
                    help="train on each window's time mean: every snapshot replaced by the mean over the "
                         "window before the initial field, walls and targets are taken (needs --initial-from-targets)")
    ap.add_argument("--hidden-layers", type=int, default=4)
    ap.add_argument("--hidden-width", type=int, default=128)
    ap.add_argument("--activation", choices=("tanh", "silu", "gelu", "relu", "sin", "adaptive-tanh"), default="tanh")
    ap.add_argument("--initializer", choices=("default", "xavier"), default="default")
    ap.add_argument("--collocation", choices=("uniform", "squared-height", "fixed-grid", "grid"),
                    default="uniform", help="PDE point placement (ConditionalTrainConfig.collocation)")
    ap.add_argument("--pde-equations", nargs="+", default=list(PDE_RAW_NAMES), choices=PDE_RAW_NAMES,
                    help="PDE residuals in the loss; all six are still logged")
    ap.add_argument("--n-collocation", type=int, default=2048, help="PDE points per case per step")
    ap.add_argument("--fourier-features", type=int, default=0,
                    help="random Fourier features on the coordinates (0 = off)")
    ap.add_argument("--fourier-sigma", type=float, nargs=4, default=(1.0, 1.0, 1.0, 1.0),
                    metavar=("X", "Y", "Z", "T"),
                    help="frequency spread per coordinate, cycles per model-coordinate unit")
    ap.add_argument("--tile-coordinates", action="store_true",
                    help="the network sees x, y from its own tile's corner instead of the position in the "
                         "whole domain (needs --fourier-features and tiles that are all the same size)")
    ap.add_argument("--product-modes", type=int, default=0,
                    help="product decoder: this many learned spatial patterns, each times an amount set by the "
                         "case, added to the network's output (0 = off)")
    ap.add_argument("--standardize-input", action="store_true",
                    help="--latent raw: give the encoder each variable and level minus its mean, over its spread")
    ap.add_argument("--skin-temperature", choices=("flux", "tskin"), default="flux",
                    help="surface-layer skin theta: inferred so that the FE heat flux equals the case's htFlux, "
                         "or from the case's tskin")
    ap.add_argument("--surface-weight", type=float, default=1.0)
    ap.add_argument("--data-gradient-weight", type=float, default=0.0,
                    help="weight of the data-gradient loss: d/dx, d/dy, d/dz at constant altitude of the prediction "
                         "against the simulation's (needs --initial-from-targets); 0 = off")
    ap.add_argument("--spectral-weight", type=float, default=0.0,
                    help="weight of the spectral energy loss: squared log difference of the horizontal energy "
                         "spectrum of each case, prediction against simulation (needs --initial-from-targets); 0 = off")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score-out", type=Path, default=None,
                    help="after training, score the model on the test cases into this JSON")
    ap.add_argument("--optimizer", choices=("adam", "adamw", "soap"), default="adam")
    ap.add_argument("--loss-weights", choices=("fixed", "grad-balance", "relobralo", "softadapt", "uncertainty"),
                    default="fixed")
    ap.add_argument("--stop-epoch", type=int, default=None,
                    help="end early at this step; the lr schedule still spans --epochs")
    ap.add_argument("--terrain-input", action="store_true",
                    help="the latent also reads each subdomain's ground height map (--latent raw or encoder)")
    ap.add_argument("--pino-init", type=Path, default=None,
                    help="train the normal-stress FNO (PINO) on this PINN's mean fields, starting from this "
                         "train_fluct_fno.py run folder (needs --lazy, --checkpoint, one GPU)")
    ap.add_argument("--tke-weight", type=float, default=0.1, help="weight of the PINO's reduced TKE loss")
    args = ap.parse_args()

    if min(args.epochs, args.batch_cases, args.log_every, args.checkpoint_every) < 1:
        ap.error(
            "epochs, batch-cases, log-every and checkpoint-every must be positive"
        )

    if args.n_cases is not None and args.n_cases < 1:
        ap.error("n-cases must be positive")

    physics = replace(DEFAULT_PHYSICS, q_v_to_kg_per_kg=args.q_v_to_kg_per_kg)

    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank, world = 0, 1
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if distributed:
        if args.device == "cpu" or not torch.cuda.is_available():
            ap.error("This distributed driver requires CUDA GPUs")

        torch.cuda.set_device(args.local_rank)
        device = f"cuda:{args.local_rank}"
        dist.init_process_group(
            backend="nccl",
            timeout=timedelta(hours=1),
        )
        rank, world = dist.get_rank(), dist.get_world_size()

    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format=f"%(asctime)s rank={rank}: %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        metadata = ConditionalMetadata.load(args.cases_dir / "metadata.json")
        recipe = metadata.normalization

        source_scaling = _scaling_from_recipe(recipe, args.grid_spacing, args.step_seconds)
        log.info("coordinate units: x, y x %g m, t x %g s (physics and terrain slopes in m and s)",
                 args.grid_spacing, args.step_seconds)
        scaling = replace(source_scaling, z=VariableScale(offset=0.0, scale=args.model_z_max))
        # Preprocessing preserves FastEddy qv in g/kg.
        # Convert to kg/kg inside the physics calculations.

        all_paths = sorted((args.cases_dir / "train").rglob("*.npz"))
        if args.n_cases is not None:
            all_paths = all_paths[:args.n_cases]

        if len(all_paths) < world:
            raise ValueError(
                f"Need at least {world} training cases; "
                f"found {len(all_paths)}"
            )

        # All ranks construct an identical model.
        if args.terrain_input and args.latent == "pod":
            raise ValueError("--terrain-input needs --latent raw or encoder")
        read_latent = "pod" if args.latent == "pod" else "raw_terrain" if args.terrain_input else "raw"
        read = lambda p: read_conditional_case(p, read_latent, args.initial_from_targets, args.time_mean)
        first = read(all_paths[0])
        z_dim = first.z.shape[0]
        encoder = None
        if args.latent == "encoder":
            with np.load(all_paths[0]) as blob:
                nx, ny, nz = (int(v) for v in blob["initial_grid"])
            nv = first.initial_raw.shape[0]
            bnd_shape = tuple(np.moveaxis(first.boundary, 0, -1).shape)   # (face, time, face_len, var)
            encoder = RawEncoder((nv, nz, nx, ny), bnd_shape, args.encoder_dim, terrain=args.terrain_input)
            encoder.set_input_stats(*_raw_input_stats(all_paths, read))
            if args.terrain_input:
                encoder.set_terrain_stats(*_terrain_stats(all_paths))
        elif args.latent == "raw":
            grid = None
            if args.terrain_input:
                with np.load(all_paths[0]) as blob:
                    grid = tuple(int(v) for v in blob["initial_grid"][:2])
            encoder = RawProjection(z_dim, args.encoder_dim, terrain_grid=grid)
            if args.standardize_input:
                encoder.set_input_stats(*_raw_input_stats(all_paths, read),
                                        tuple(np.moveaxis(first.boundary, 0, -1).shape))
            if args.terrain_input:
                encoder.set_terrain_stats(*_terrain_stats(all_paths))

        # Each rank loads only its own portion of the dataset.
        paths = all_paths[rank::world]
        batch_cases = min(args.batch_cases, len(all_paths) // world)

        tile = {}
        if args.tile_coordinates:
            axes = [np.unique(np.asarray(first.initial_coords)[:, k].astype(np.float64)) for k in (0, 1)]
            step = [(a[-1] - a[0]) / (len(a) - 1) for a in axes]          # x, y are scaled alike in cases and model
            tile = {"tile_span": tuple(float(d * len(a)) for d, a in zip(step, axes)),
                    "tile_origin": tuple(float(a[0] - d / 2) for d, a in zip(step, axes))}   # cell edge
            log.info("tile coordinates: x, y from each tile's corner; tile %.6g x %.6g m",
                     *(s * v.scale for s, v in zip(tile["tile_span"], (scaling.x, scaling.y))))

        torch.manual_seed(args.seed)
        model_config = ConditionalModelConfig(
            **tile, product_modes=args.product_modes,
            hidden_layers=args.hidden_layers, hidden_width=args.hidden_width,
            activation=args.activation, initializer=args.initializer,
            fourier_features=args.fourier_features, fourier_sigma=tuple(args.fourier_sigma),
            tke_offset=scaling.e_sgs.offset, tke_scale=scaling.e_sgs.scale,
            rho_d_offset=scaling.rho_d.offset, rho_d_scale=scaling.rho_d.scale,
            )

        model = ConditionalModel(z_dim, model_config, encoder)
        if args.predict_change:   # the network is a change: start TKE and rho_d at no change
            with torch.no_grad():
                model.net[-1].bias[[TKE_INDEX, RHO_D_INDEX]] = 0.0
        cfg = ConditionalTrainConfig(
            epochs=args.epochs, batch_cases=batch_cases,
            cases_per_pass=args.cases_per_pass, readers=args.readers,
            loader_workers=args.loader_workers, device=device,
            log_every=args.log_every,
            learning_rate=args.lr, learning_rate_min=args.lr_min,
            weight_flow_boundary=args.boundary_weight, weight_pde=args.pde_weight,
            weight_surface=args.surface_weight, weight_data_gradient=args.data_gradient_weight, weight_spectral=args.spectral_weight, seed=args.seed, stop_epoch=args.stop_epoch,
            loss_weights=args.loss_weights, optimizer=args.optimizer,
            source_scaling=source_scaling, scaling=scaling,
            terrain_xy_scale=args.grid_spacing, skin_temperature=args.skin_temperature,
            terrain_top_height=args.terrain_top_height, fe_surface_reference_z=args.fe_surface_reference_z,
            physics=physics,
            flux_offset=tuple(recipe["flux_offset"]),
            flux_scale=tuple(s or 1.0 for s in recipe["flux_scale"]),
            profile=args.profile, bf16_data=args.bf16_data,
            compile=args.compile_model, events_path=args.events,
            checkpoint_path=args.checkpoint, checkpoint_every=args.checkpoint_every,
            latent=read_latent, predict_change=args.predict_change,
            initial_from_targets=args.initial_from_targets,
            time_mean=args.time_mean,
            collocation=args.collocation, n_collocation=args.n_collocation,
            pde_equations=tuple(args.pde_equations),
        )

        log.info(
            "geometry: FE terrain-following; H=%.6f m;  first reference z=%.9f m; "
            "model z offset=%.6f m; model z scale=%.6f m",
            cfg.terrain_top_height, cfg.fe_surface_reference_z,
            scaling.z.offset, scaling.z.scale,
        )

        log.info(
            "device=%s; local cases=%d/%d; latent dim=%d; "
            "batch/GPU=%d; global batch=%d; q_v conversion=%g; mode=%s; "
            "lr=%g->%s; boundary weight=%g; pde weight=%g; latent=%s; params=%d",
            device, len(paths), len(all_paths), z_dim,
            batch_cases, batch_cases * world,
            args.q_v_to_kg_per_kg,
            "lazy" if args.lazy else "resident",
            args.lr, args.lr_min, args.boundary_weight, args.pde_weight,
            args.latent, sum(p.numel() for p in model.parameters()),
        )

        log.info(
            "TKE output: softplus; offset=%g; scale=%g; floor=%g; "
            "softplus scale=%g; initial value=%g [physical TKE: m^2/s^2]",
            model_config.tke_offset, model_config.tke_scale,
            model_config.tke_floor, model_config.tke_softplus_scale,
            model_config.tke_initial_value,
        )

        log.info(
            "SGS width: FE cell volume; native dx=%g m; native dy=%g m; "
            "reference levels=%d; reference z=%g..%g m; edges=%s",
            physics.sgs_dx, physics.sgs_dy, len(physics.sgs_reference_z),
            physics.sgs_reference_z[0], physics.sgs_reference_z[-1],
            physics.sgs_vertical_edge_policy,
        )

        log.info("PDE: %d residuals; TKE transport equation disabled",
            physics.residual_dim)
        log.info("surface layer: heat roughness %s, skin temperature %s",
            "z0m" if first.surface_z0t is None else "z0t from the cases",
            "inferred from htFlux" if first.surface_tskin is None or args.skin_temperature == "flux" else "tskin from the cases")
        log.info("canopy: %s", "none in the cases, terms off" if first.canopy is None else
            f"drag, heat and moisture terms on in the lowest {first.canopy.shape[1]} levels; "
            f"c_d={physics.canopy_drag_coefficient:g}")

        if args.lazy:
            pino = None
            if args.pino_init:
                from wrf_pinn.training.coupled import PinoCoupling
                if not args.checkpoint:
                    raise ValueError("--pino-init needs --checkpoint (the PINO saves next to it)")
                pino = PinoCoupling(args.pino_init, args.tke_weight, paths, args.cases_dir, scaling,
                                    args.terrain_top_height, Path(args.checkpoint).parent, device)
            hist = train_conditional(
                model, config=cfg, case_paths=paths, pino=pino,
            )
        else:
            t0 = time.time()
            cases = [read(path) for path in paths]

            if any(case.z.shape[0] != z_dim for case in cases):
                raise ValueError(
                    "Cases have inconsistent conditioning-vector sizes"
                )

            log.info(
                "loaded %d resident cases in %.0fs",
                len(cases), time.time() - t0,
            )
            hist = train_conditional(model, cases, cfg)

        if rank == 0:
            log.info(
                "done. total loss: first=%.4e last=%.4e",
                hist.total[0], hist.total[-1],
            )
        if args.score_out and rank == 0:
            test = sorted((args.cases_dir / "test").rglob("*.npz"))
            t0 = time.time()
            result = score_cases(model, test, cfg, read, device, readers=args.readers)
            result.update(step=len(hist.total), test_cases=len(test), score_seconds=time.time() - t0,
                          train_data_loss_last500=sum(hist.data[-500:]) / len(hist.data[-500:]))
            args.score_out.parent.mkdir(parents=True, exist_ok=True)
            args.score_out.write_text(json.dumps(result, indent=1))
            log.info("scored %d test cases at step %d in %.0fs -> %s",
                     len(test), len(hist.total), time.time() - t0, args.score_out)
        return 0

    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())