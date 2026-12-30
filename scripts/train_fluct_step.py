"""Train the fluctuation-branch FNO on per-minute fluctuations, from land15 cases read directly (no extracted set).

--inputs mean    : input = window means of u, v, w, theta, rho_d, p' + ground height (7 channels); one sample per snapshot,
                   target = u', v', w', theta', rho_d', p' at that minute. Evaluation compares the prediction with every minute.
--inputs previous: the stepping model below.

Input  : window means of u, v, w, theta, rho_d, p' + ground height + the six fluctuations at minute r (13 channels).
Output : u', v', w', theta', rho_d', p' at minute r + 1.
A window (15 minutes) is predicted by starting from the simulation's minute 1 and stepping 14 times. Data loss only.

Phase 1 trains single steps (14 per window per pass). Phase 2 trains --rollout-steps steps in a row, feeding predictions back.
Each pass ends with a held-out rollout: per-variable one-step error, amplitude by minute (predicted rms / simulation rms) and the
error of the level-mean variance profile per window. Saves model.pt, norm.pt, config.json, log.json, eval.npz."""
import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from wrf_pinn.data.fluct_minutes import (VARS, case_names, case_path, completion, next_window, read_window,
                                          read_window_tke)
from wrf_pinn.models.fluct_fno import build_fluct_fno, relative_l2
from wrf_pinn.physics.grid_ops import TileGrid
from wrf_pinn.physics.residuals_tke import pair_terms, tke_loss, tke_terms

ap = argparse.ArgumentParser()
ap.add_argument("--cases-dir", type=Path, required=True, help="land15_8var root (metadata.json, train/, test/)")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--inputs", choices=("previous", "mean"), default="previous",
                help="previous: means + height + fluctuations at minute r -> minute r+1; mean: means + height -> fluctuations at a minute")
ap.add_argument("--n-train", type=int, default=0, help="random training windows, seed 0 (0 = all)")
ap.add_argument("--n-test", type=int, default=200, help="random held-out windows rolled out after each pass, seed 0")
ap.add_argument("--modes", type=int, default=16)
ap.add_argument("--width", type=int, default=32)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--batch", type=int, default=16, help="training samples per step")
ap.add_argument("--lr", type=float, default=1e-3, help="peak learning rate of phase 1 (one-cycle)")
ap.add_argument("--epochs", type=int, default=2, help="phase 1 passes of single steps")
ap.add_argument("--rollout-epochs", type=int, default=1, help="phase 2 passes of multi-step rollouts")
ap.add_argument("--rollout-steps", type=int, default=3)
ap.add_argument("--rollout-lr", type=float, default=2e-4, help="phase 2 starting learning rate (cosine to zero)")
ap.add_argument("--pool", type=int, default=128, help="windows held on the GPU to draw shuffled samples from")
ap.add_argument("--workers", type=int, default=16, help="loader processes reading land15")
ap.add_argument("--stats-windows", type=int, default=200, help="training windows used for normalization statistics")
ap.add_argument("--amp", action="store_true", help="bf16 autocast")
ap.add_argument("--log-every", type=int, default=500)
ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (timing / smoke tests)")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--init", type=Path, default=None, help="start from this run folder's model.pt, norm.pt and config.json")
ap.add_argument("--tke-steps", type=int, default=0, help="phase 3 optimizer steps: 14-minute rollouts with TKE + data loss (0 = off)")
ap.add_argument("--tke-batch", type=int, default=2, help="windows per phase 3 step")
ap.add_argument("--tke-weight", type=float, default=1.0, help="weight of the TKE residual loss")
ap.add_argument("--tke-data-weight", type=float, default=1.0, help="weight of the rollout data loss in phase 3")
ap.add_argument("--tke-lr", type=float, default=1e-4, help="phase 3 learning rate (constant)")
ap.add_argument("--tke-scale", type=Path, default=None, help="tke_budget.npz from scripts/check_tke_budget.py (per-level scale)")
ap.add_argument("--tke-level-mean", action="store_true", help="residual averaged over each level before squaring")
ap.add_argument("--tke-checkpoint-every", type=int, default=200, help="phase 3 steps between model.pt saves and held-out rollouts")
ap.add_argument("--tke-grad-ckpt", action="store_true", help="activation checkpointing in the rollout (less memory, slower)")
ap.add_argument("--tke-equation", choices=("full", "reduced"), default="full",
                help="full: slide-13 budget without pressure; reduced: storage + advection = - dissipation")
ap.add_argument("--tke-storage", action="store_true",
                help="storage d<e>/dt from two consecutive predicted windows of a tile; --tke-batch counts pairs")
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
dev = args.device
CUDA = dev.startswith("cuda")
peak = lambda: torch.cuda.max_memory_allocated() / 2**30 if CUDA else 0.0
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
C = completion(args.cases_dir)
GRID, NV, NM = C["grid"], len(VARS), 15
if C["dt"] != 900.0:
    raise SystemExit("this script needs 15-minute windows of 15 one-minute leads (preprocess_bnf.py --snapshots 16)")

def pick(split, n):
    names = case_names(args.cases_dir, split)
    return [names[i] for i in np.sort(np.random.default_rng(0).permutation(len(names))[:n])] if n else names


class Windows(Dataset):
    """One item = one window: static inputs (7, *GRID) = normalized means + height, fluct (15, 6, *GRID) / fluct scale. float16."""

    def __init__(self, split, names, norm=None):
        self.split, self.names, self.norm = split, names, norm

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        mean, fluct, h = read_window(case_path(args.cases_dir, self.split, self.names[i]), C)
        static = np.concatenate([mean, np.broadcast_to(h[None, :, :, None], (1,) + GRID)], 0)
        if self.norm is None:
            return torch.from_numpy(static), torch.from_numpy(fluct)
        mu, sd, fs = self.norm
        static = (static - mu[:, None, None, None]) / sd[:, None, None, None]
        fluct = fluct / fs[None, :, None, None, None]
        return torch.from_numpy(static.astype(np.float16)), torch.from_numpy(fluct.astype(np.float16))


def loader(ds, shuffle_seed=None):
    order = None if shuffle_seed is None else torch.randperm(len(ds), generator=torch.Generator().manual_seed(shuffle_seed))
    return DataLoader(ds, batch_size=None, sampler=order.tolist() if order is not None else None, num_workers=args.workers,
                      pin_memory=CUDA, prefetch_factor=4 if args.workers else None, persistent_workers=False)


# Normalization: per-channel mean/std of the static inputs, rms of each fluctuation, from --stats-windows training windows.
train_names, test_names = pick("train", args.n_train), pick("test", args.n_test)
t0 = time.time()
if args.init:                                                    # reuse the earlier run's normalization and model size
    nz = torch.load(args.init / "norm.pt")
    norm, k, fs = (nz["mu"].numpy(), nz["sd"].numpy(), nz["fluct_scale"].numpy()), 0, nz["fluct_scale"].numpy()
    cfg0 = json.load(open(args.init / "config.json"))
    args.modes, args.width, args.layers = cfg0["modes"], cfg0["width"], cfg0["layers"]
else:
    s1 = np.zeros(7); s2 = np.zeros(7); f2 = np.zeros(NV); k = 0
    for static, fluct in loader(Windows("train", pick("train", args.stats_windows))):
        st = static.double().numpy(); fl = fluct.double().numpy()
        s1 += st.mean((1, 2, 3)); s2 += (st ** 2).mean((1, 2, 3)); f2 += (fl ** 2).mean((0, 2, 3, 4)); k += 1
    mu = s1 / k; sd = np.sqrt(np.maximum(s2 / k - mu ** 2, 0)); sd[sd == 0] = 1.0; fs = np.sqrt(f2 / k)
    norm = (mu.astype(np.float32), sd.astype(np.float32), fs.astype(np.float32))
torch.save({"mu": torch.from_numpy(norm[0]), "sd": torch.from_numpy(norm[1]), "fluct_scale": torch.from_numpy(norm[2]),
            "vars": VARS}, args.out / "norm.pt")
print(f"normalization from {k} windows in {time.time()-t0:.0f}s", flush=True)
for v, s in zip(VARS, fs):
    print(f"  {v}' rms {s:.4g}", flush=True)

PREV = args.inputs == "previous"
n_in = 7 + NV if PREV else 7
model = build_fluct_fno(n_in, NV, args.modes, args.width, args.layers).to(dev)
if args.init:
    model.load_state_dict(torch.load(args.init / "model.pt", map_location=dev, weights_only=False))
json.dump({"modes": args.modes, "width": args.width, "layers": args.layers, "in_channels": n_in, "out_channels": NV,
           "vars": VARS, "kind": "step" if PREV else "mean", "inputs": args.inputs}, open(args.out / "config.json", "w"), indent=1)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
print(f"model {sum(p.numel() for p in model.parameters()):,} parameters; {len(train_names)} train windows, "
      f"{len(test_names)} held-out windows", flush=True)


def step(x_static, x_fluct=None):
    with torch.autocast("cuda" if CUDA else "cpu", torch.bfloat16, enabled=args.amp):
        return model(torch.cat([x_static, x_fluct], 1) if PREV else x_static).float()


class Pool:
    """Windows on the GPU plus the list of training units still to draw from them; a unit is (slot, start minute)."""

    def __init__(self, ds, starts_fn, seed):
        self.S = torch.empty((args.pool, 7) + GRID, dtype=torch.float16, device=dev)
        self.F = torch.empty((args.pool, NM, NV) + GRID, dtype=torch.float16, device=dev)
        self.free, self.left, self.units = list(range(args.pool)), [0] * args.pool, []
        self.it, self.starts_fn, self.rng = iter(loader(ds, seed)), starts_fn, np.random.default_rng(seed)
        self.wait = 0.0

    def fill(self):
        while self.free:
            t = time.time()
            try:
                static, fluct = next(self.it)
            except StopIteration:
                return
            self.wait += time.time() - t
            s = self.free.pop()
            self.S[s].copy_(static, non_blocking=True); self.F[s].copy_(fluct, non_blocking=True)
            starts = self.starts_fn(self.rng)
            self.units += [(s, r) for r in starts]; self.left[s] = len(starts)

    def draw(self, n):
        if len(self.units) < args.pool * 4:
            self.fill()
        if not self.units:
            return None
        take = self.rng.choice(len(self.units), min(n, len(self.units)), replace=False)
        got = [self.units[i] for i in take]
        for i in sorted(take, reverse=True):
            self.units[i] = self.units[-1]; self.units.pop()
        for s, _ in got:
            self.left[s] -= 1
            if self.left[s] == 0:
                self.free.append(s)
        return torch.tensor([s for s, _ in got], device=dev), torch.tensor([r for _, r in got], device=dev)


@torch.no_grad()
def evaluate(tag):
    """Roll every held-out window out from the simulation's minute 1; compare in physical units."""
    model.eval()
    fsd = torch.from_numpy(norm[2]).to(dev)[None, None, :, None, None, None]
    one, amp_p, amp_s, prof_err, prof_p, prof_s, keep = [], 0, 0, [], 0, 0, []
    for static, fluct in loader(Windows("test", test_names, norm)):
        S, F = static.to(dev).float()[None], fluct.to(dev).float()[None]          # (1, 7, ...), (1, 15, 6, ...)
        if PREV:
            one.append(relative_l2(step(S.expand(NM - 1, -1, -1, -1, -1), F[0, :-1]), F[0, 1:]).mean(0))
            P = [F[:, 0]]
            for r in range(NM - 1):
                P.append(step(S, P[-1]))
            P = torch.stack(P, 1)
        else:                                                                  # same prediction for every minute
            p = step(S); one.append(relative_l2(p.expand(NM, -1, -1, -1, -1), F[0]).mean(0)); P = p[:, None].expand(-1, NM, -1, -1, -1, -1)
        P = P * fsd; T = F * fsd                                   # physical units
        amp_p = amp_p + P.pow(2).mean((3, 4, 5)); amp_s = amp_s + T.pow(2).mean((3, 4, 5))
        vp, vs = P.var(1).mean((2, 3)), T.var(1).mean((2, 3))                      # (1, 6, 51) level-mean variance
        prof_err.append(((vp - vs).norm(dim=-1) / vs.norm(dim=-1).clamp_min(1e-30))[0]); prof_p = prof_p + vp; prof_s = prof_s + vs
        if len(keep) < 8:
            keep.append(torch.stack([P[0, [1, 7, 14]], T[0, [1, 7, 14]]]).half().cpu())
    n = len(one)
    res = {"one_step": torch.stack(one).mean(0).tolist(), "profile_error": torch.stack(prof_err).mean(0).tolist(),
           "amplitude_by_minute": (amp_p / amp_s).sqrt()[0].tolist()}
    np.savez(args.out / f"eval_{tag}.npz", vars=np.array(VARS), names=np.array(test_names[:len(keep)]),
             profile_pred=(prof_p / n)[0].cpu().numpy(), profile_sim=(prof_s / n)[0].cpu().numpy(),
             amplitude_by_minute=np.array(res["amplitude_by_minute"]), fields_min_2_8_15=torch.stack(keep).numpy())
    model.train()
    print(f"  held-out [{tag}] {'one-step' if PREV else 'per-minute'} error " + " ".join(f"{v}' {e:.3f}" for v, e in zip(VARS, res["one_step"])), flush=True)
    print(f"  held-out [{tag}] variance profile error " + " ".join(f"{v}' {e:.3f}" for v, e in zip(VARS, res["profile_error"])), flush=True)
    a = np.array(res["amplitude_by_minute"])
    print(f"  held-out [{tag}] amplitude pred/sim at minutes 2, 8, 15: " + " ".join(
        f"{v}' {a[1, j]:.2f}/{a[7, j]:.2f}/{a[14, j]:.2f}" for j, v in enumerate(VARS)), flush=True)
    return res


def run_phase(name, epochs, k, starts_fn, sched_fn, log, total_steps, step0):
    ds = Windows("train", train_names, norm)
    g = step0
    for ep in range(epochs):
        pool, t0, tl, n_loss, last = Pool(ds, starts_fn, seed=1000 * (step0 + 1) + ep), time.time(), 0.0, 0, time.time()
        while True:
            got = pool.draw(args.batch)
            if got is None:
                break
            slot, r = got
            if PREV:
                x, loss = pool.F[slot, r].float(), 0.0
                for j in range(1, k + 1):
                    x = step(pool.S[slot].float(), x)
                    loss = loss + relative_l2(x, pool.F[slot, r + j].float()).mean() / k
            else:
                loss = relative_l2(step(pool.S[slot].float()), pool.F[slot, r].float()).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched_fn(g)
            tl += loss.detach(); n_loss += 1; g += 1
            if g % args.log_every == 0:
                el = time.time() - last; last = time.time()
                eta = (total_steps - g) * el / args.log_every
                print(f"{name} pass {ep+1}/{epochs} step {g}/{total_steps} loss {(tl/n_loss).item():.4f} "
                      f"{1000*el/args.log_every:.0f} ms/step data-wait {100*pool.wait/max(time.time()-t0,1e-9):.0f}% "
                      f"eta {eta/60:.0f} min peak-mem {peak():.1f} GiB", flush=True)
            if args.max_steps and g >= args.max_steps:
                print(f"max-steps reached: {1000*(time.time()-t0)/max(g-step0,1):.0f} ms/step, peak GPU memory "
                      f"{peak():.1f} GiB, data-wait {100*pool.wait/(time.time()-t0):.0f}%", flush=True)
                return g, True
        torch.save(model.state_dict(), args.out / "model.pt")
        log.append({"phase": name, "pass": ep + 1, "step": g, "train_loss": (tl / max(n_loss, 1)).item(),
                    "minutes": (time.time() - t0) / 60, **evaluate(f"{name}{ep+1}")})
        json.dump({"args": {k_: str(v) for k_, v in vars(args).items()}, "log": log}, open(args.out / "log.json", "w"), indent=1)
    return g, False

class TKEWindows(Windows):
    """Windows plus what the TKE residual needs (physical, float32): mean (6, *GRID), height (32, 32),
    window mean of e_sgs^1.5 (*GRID), z* levels (51,). Static inputs and fluctuations normalized as in Windows."""

    def __getitem__(self, i):
        path = case_path(args.cases_dir, self.split, self.names[i])
        mean, fluct, h = read_window(path, C)
        e32, zs = read_window_tke(path, C)
        mu, sd, fs = self.norm
        static = np.concatenate([mean, np.broadcast_to(h[None, :, :, None], (1,) + GRID)], 0)
        static = (static - mu[:, None, None, None]) / sd[:, None, None, None]
        fluct = fluct / fs[None, :, None, None, None]
        return tuple(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)) for a in (static, fluct, mean, h, e32, zs))

class TKEPairs(TKEWindows):
    """Windows k and k + 1 of one tile, both training windows; each item stacks the two along a new first dim."""

    def __init__(self, split, names, norm):
        have = set(names)
        super().__init__(split, [m for n in names if next_window(n) in have for m in (n, next_window(n))], norm)

    def __len__(self):
        return len(self.names) // 2

    def __getitem__(self, i):
        return tuple(torch.stack(a) for a in zip(super().__getitem__(2 * i), super().__getitem__(2 * i + 1)))

def run_tke(log):
    """Phase 3: each step rolls --tke-batch random training windows out from the simulation's minute 1 (14 steps,
    predictions fed back), then loss = data weight * rollout data loss + TKE weight * TKE residual loss (no pressure)."""
    if not PREV:
        raise SystemExit("phase 3 needs --inputs previous")
    ds = TKEPairs("train", train_names, norm) if args.tke_storage else TKEWindows("train", train_names, norm)
    print(f"phase 3: {len(ds)} training {'window pairs' if args.tke_storage else 'windows'}, {args.tke_equation} equation",
          flush=True)
    draws = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=args.tke_steps * args.tke_batch,
                                           generator=torch.Generator().manual_seed(7))
    dl = DataLoader(ds, batch_size=args.tke_batch, sampler=draws, num_workers=args.workers, pin_memory=CUDA,
                    prefetch_factor=4 if args.workers else None)
    zt = float(C["terrain_top_height"])
    fsd = torch.from_numpy(norm[2]).to(dev)[None, None, :, None, None, None]
    scale = torch.from_numpy(np.load(args.tke_scale)["scale"]).float().to(dev) if args.tke_scale else None
    for pg in opt.param_groups:
        pg["lr"] = args.tke_lr
    t0, last, sums = time.time(), time.time(), torch.zeros(2, device=dev)
    for s, (S, F, M, H, E, Z) in enumerate(dl, 1):
        if args.tke_storage:                                       # (pairs, 2, ...) -> all windows k, then all windows k + 1
            S, F, M, H, E, Z = (a.transpose(0, 1).flatten(0, 1) for a in (S, F, M, H, E, Z))
        S, F, M, H, E = (a.to(dev, non_blocking=True) for a in (S, F, M, H, E))
        x, preds, data = F[:, 0], [F[:, 0]], 0.0
        for r in range(NM - 1):                                    # free rollout: minute r prediction -> minute r + 1
            x = torch.utils.checkpoint.checkpoint(step, S, x, use_reentrant=False) if args.tke_grad_ckpt else step(S, x)
            preds.append(x)
            data = data + relative_l2(x, F[:, r + 1]).mean() / (NM - 1)
        budget = pair_terms if args.tke_storage else tke_terms
        terms = budget(torch.stack(preds, 1) * fsd, M, E, H, TileGrid(H, Z[0].to(dev), zt), pressure=False,
                       equation=args.tke_equation)
        tke = tke_loss(terms["residual"], scale, level_mean=args.tke_level_mean)
        loss = args.tke_data_weight * data + args.tke_weight * tke
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sums += torch.stack([data.detach(), tke.detach()])
        if s % args.log_every == 0:
            el = time.time() - last; last = time.time()
            print(f"tke step {s}/{args.tke_steps} data {sums[0].item()/args.log_every:.4f} tke {sums[1].item()/args.log_every:.4g} "
                  f"{1000*el/args.log_every:.0f} ms/step peak-mem {peak():.1f} GiB", flush=True)
            sums.zero_()
        if s % args.tke_checkpoint_every == 0 or s == args.tke_steps:
            torch.save(model.state_dict(), args.out / "model.pt")
            log.append({"phase": "tke", "step": s, "data_loss": data.item(), "tke_loss": tke.item(),
                        "minutes": (time.time() - t0) / 60, **evaluate(f"tke{s}")})
            json.dump({"args": {k_: str(v) for k_, v in vars(args).items()}, "log": log}, open(args.out / "log.json", "w"), indent=1)

log = []
n_tr, kr = len(train_names), args.rollout_steps
single = (lambda rng: list(range(NM - 1))) if PREV else (lambda rng: list(range(NM)))   # r -> r + 1, or every minute r
chunks = lambda rng: list(range(int(rng.integers(kr)), NM - kr, kr))              # non-overlapping k-step chunks
steps1 = args.epochs * math.ceil(n_tr * (NM - 1 if PREV else NM) / args.batch)
steps2 = args.rollout_epochs * math.ceil(n_tr * ((NM - 1) // kr) / args.batch) if PREV else 0
sched1 = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=max(steps1, 1) + 1)
g, stop = run_phase("single", args.epochs, 1, single, lambda g: sched1.step(), log, steps1 + steps2, 0)
if not stop and args.rollout_epochs and PREV:
    for pg in opt.param_groups:
        pg["lr"] = args.rollout_lr
    cos = lambda g: [pg.__setitem__("lr", args.rollout_lr * 0.5 * (1 + math.cos(math.pi * min(g - steps1, steps2) / steps2)))
                     for pg in opt.param_groups]
    run_phase(f"rollout{kr}", args.rollout_epochs, kr, chunks, cos, log, steps1 + steps2, g)
if not stop and args.tke_steps:
    run_tke(log)
print("done", flush=True)
