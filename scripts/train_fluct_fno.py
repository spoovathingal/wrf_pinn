"""Train the fluctuation-branch FNO on extracted cases: X mean u, v, w, theta, H ground height, Y u'u', v'v', w'w' (m^2/s^2).
Data is either fluct_{split}.npz (small sets, held in RAM) or {split}_X/Y/H/names.npy (full set, read from disk per batch).
Logs point and height-profile relative L2 per quantity; saves the model each epoch and test predictions at the end."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from wrf_pinn.models.fluct_fno import build_fluct_fno, inputs_from_fields, relative_l2

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True, help="folder with fluct_{train,test}.npz or {train,test}_{X,Y,H,names}.npy")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--modes", type=int, default=8, help="Fourier modes kept per axis (neuraloperator n_modes, counts +/- waves)")
ap.add_argument("--width", type=int, default=32)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--n-train", type=int, default=0, help="use n random training cases, seed 0 (0 = all)")
ap.add_argument("--n-test", type=int, default=0, help="score on n random test cases each epoch, seed 0 (0 = all)")
ap.add_argument("--loss", choices=["rel_l2", "mse"], default="rel_l2",
                help="rel_l2: relative L2 per case and quantity; mse: squared error in m^4/s^4 over all points")
ap.add_argument("--log-every", type=int, default=500, help="steps between progress lines")
ap.add_argument("--compile", action="store_true", help="torch.compile the model (slower than eager on the A100, 12-07)")
ap.add_argument("--amp", action="store_true", help="bf16 autocast on CUDA (19%% faster on the A100, output within 0.6%%)")
ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (0 = all); for timing runs")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
NAMES = ["u'u'", "v'v'", "w'w'"]


class Cases:
    """One split. Arrays stay numpy (RAM or memmap) until resident() copies the picked cases, normalized, into memory once:
    on the GPU (float32) if they fit, else in pinned CPU memory (float16, one batch copied to the GPU per step)."""

    def __init__(self, split, n_pick):
        npz = args.data / f"fluct_{split}.npz"
        if npz.exists():
            d = np.load(npz); self.X, self.Y, self.H, self.names = d["X"], d["Y"], d["H"], d["names"]
        else:
            ld = lambda k: np.load(args.data / f"{split}_{k}.npy", mmap_mode=None if k == "names" else "r")
            self.X, self.Y, self.H, self.names = ld("X"), ld("Y"), ld("H"), ld("names")
        self.idx = np.arange(len(self.X))
        if n_pick:
            self.idx = np.sort(np.random.default_rng(0).permutation(len(self.X))[:n_pick])

    def __len__(self):
        return len(self.idx)

    def raw(self, rows):
        r = self.idx[rows]
        x = inputs_from_fields(torch.from_numpy(np.ascontiguousarray(self.X[r])), torch.from_numpy(np.ascontiguousarray(self.H[r])))
        return x, torch.from_numpy(np.ascontiguousarray(self.Y[r]))

    def resident(self, mu, sd, device):
        n, shape = len(self), self.X.shape[2:]
        need = n * 8 * int(np.prod(shape)) * 4                                     # 5 input + 3 target channels, float32
        free = torch.cuda.mem_get_info()[0] if device == "cuda" else 0
        self.on_gpu = device != "cuda" or need < 0.5 * free
        dt, where = (torch.float32, device) if self.on_gpu else (torch.float16, "cpu")
        self.xr = torch.empty((n, 5) + shape, dtype=dt, device=where, pin_memory=not self.on_gpu)
        self.yr = torch.empty((n, 3) + shape, dtype=dt, device=where, pin_memory=not self.on_gpu)
        t0 = time.time()
        for i in range(0, n, 256):
            x, y = self.raw(np.arange(i, min(i + 256, n)))
            self.xr[i:i + len(x)] = ((x - mu) / sd).to(where, dt); self.yr[i:i + len(x)] = y.to(where, dt)
        if not self.on_gpu:                                                      # 3 pinned staging buffers for async copies
            self.ring = [(torch.empty((args.batch, 5) + shape, dtype=dt).pin_memory(),
                          torch.empty((args.batch, 3) + shape, dtype=dt).pin_memory(), torch.cuda.Event()) for _ in range(3)]
            self.k = 0
        print(f"  {n} cases resident on {'GPU float32' if self.on_gpu else 'pinned CPU float16'} "
              f"({need / 2**30 * (1 if self.on_gpu else 0.5):.1f} GiB) in {time.time()-t0:.0f}s", flush=True)

    def batch(self, rows):
        """rows: LongTensor of positions. Returns float32 tensors on the training device."""
        if self.on_gpu:
            rows = rows.to(self.xr.device)
            return self.xr[rows], self.yr[rows]
        bx, by, ev = self.ring[self.k]; self.k = (self.k + 1) % len(self.ring)
        ev.synchronize()                                                         # last copy out of this buffer has finished
        n = len(rows)
        torch.index_select(self.xr, 0, rows, out=bx[:n]); torch.index_select(self.yr, 0, rows, out=by[:n])
        x, y = bx[:n].to(args.device, non_blocking=True), by[:n].to(args.device, non_blocking=True)
        ev.record()
        return x.float(), y.float()


tr, te = Cases("train", args.n_train), Cases("test", args.n_test)
sample = np.sort(np.random.default_rng(1).permutation(len(tr))[:2000])           # input statistics from up to 2000 cases
xs = torch.cat([tr.raw(sample[i:i + 250])[0] for i in range(0, len(sample), 250)])
mu, sd = xs.mean((0, 2, 3, 4), keepdim=True), xs.std((0, 2, 3, 4), keepdim=True); del xs
print(f"train {len(tr)} test {len(te)} cases, device {args.device}", flush=True)
tr.resident(mu, sd, args.device); te.resident(mu, sd, args.device)
torch.save({"mu": mu.cpu(), "sd": sd.cpu()}, args.out / "input_norm.pt")
json.dump({"modes": args.modes, "width": args.width, "layers": args.layers, "inputs": ["u", "v", "w", "theta", "ground height"],
           "outputs": NAMES, "units": "inputs m/s, K, m; outputs m^2/s^2"}, open(args.out / "config.json", "w"), indent=1)

model = build_fluct_fno(5, 3, args.modes, args.width, args.layers).to(args.device)
n_par = sum(p.numel() for p in model.parameters())
net = torch.compile(model) if args.compile else model


def fwd(x):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp and args.device == "cuda"):
        return net(x).float()
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
per_epoch = (len(tr) + args.batch - 1) // args.batch; steps = args.epochs * per_epoch
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
print(f"parameters {n_par} steps {steps} ({per_epoch} per epoch)", flush=True)


def loss_fn(p, y):
    return relative_l2(p, y).mean() if args.loss == "rel_l2" else (p - y).pow(2).mean()


@torch.no_grad()
def evaluate(keep=0):
    """Relative L2 per case and quantity, point by point and of each case's height profile (level means);
    keeps predictions for the first `keep` test cases."""
    model.eval(); errs, prof, preds = [], [], []
    for i in range(0, len(te), args.batch):
        x, t = te.batch(torch.arange(i, min(i + args.batch, len(te))))
        p = fwd(x)
        errs.append(relative_l2(p, t).cpu()); prof.append(relative_l2(p.mean((2, 3)), t.mean((2, 3))).cpu())
        if i < keep: preds.append((p[:keep - i].cpu(), t[:keep - i].cpu()))
    model.train()
    return torch.cat(errs), torch.cat(prof), preds


log, t0, step = [], time.time(), 0
for ep in range(args.epochs):
    perm = torch.randperm(len(tr), generator=torch.Generator().manual_seed(100 + ep))
    tot = torch.zeros((), device=args.device)                                    # running loss stays on the GPU
    for i in range(0, len(tr), args.batch):
        x, y = tr.batch(perm[i:i + args.batch])
        loss = loss_fn(fwd(x), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        tot += loss.detach() * len(x); step += 1
        if step % args.log_every == 0:
            el = time.time() - t0
            print(f"  step {step}/{steps} loss {loss.item():.4g} {el/step*1000:.1f} ms/step "
                  f"{step*args.batch/el:.0f} cases/s eta {el/step*(steps-step):.0f}s", flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    if args.max_steps and step >= args.max_steps:
        torch.cuda.synchronize() if args.device == "cuda" else None
        el = time.time() - t0
        print(f"TIMING batch {args.batch} compile {args.compile}: {el/step*1000:.1f} ms/step, {step*args.batch/el:.0f} cases/s "
              f"(includes warm-up)", flush=True)
        raise SystemExit
    te_err, te_prof, _ = evaluate()
    row = {"epoch": ep + 1, "train_loss": tot.item() / len(tr), "test": te_err.mean().item(), "test_profile": te_prof.mean().item(),
           **{f"test_{n}": v for n, v in zip(NAMES, te_err.mean(0).tolist())},
           **{f"test_profile_{n}": v for n, v in zip(NAMES, te_prof.mean(0).tolist())}, "seconds": time.time() - t0}
    log.append(row)
    el = time.time() - t0
    print(f"epoch {ep+1}/{args.epochs} train_loss {row['train_loss']:.4g} test point {row['test']:.3f} "
          f"profile {row['test_profile']:.3f} ({' '.join(f'{n} {v:.3f}' for n, v in zip(NAMES, te_prof.mean(0).tolist()))}) "
          f"{el:.0f}s eta {el/(ep+1)*(args.epochs-ep-1):.0f}s", flush=True)
    torch.save(model.state_dict(), args.out / "model.pt")

te_err, te_prof, kept = evaluate(keep=500)
np.savez(args.out / "test_predictions.npz", pred=torch.cat([p for p, _ in kept]).numpy(),
         target=torch.cat([t for _, t in kept]).numpy(), names=te.names[te.idx][:500],
         rel_l2=te_err.numpy(), rel_l2_profile=te_prof.numpy(), y_vars=np.array(NAMES))
json.dump({"args": {k: str(v) for k, v in vars(args).items()}, "parameters": n_par, "log": log},
          open(args.out / "log.json", "w"), indent=1)
print("done", flush=True)
