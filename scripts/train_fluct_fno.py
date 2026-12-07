"""Train the fluctuation-branch FNO on extracted cases (fluct_train.npz / fluct_test.npz: X mean u, v, w, theta,
H ground height, Y u'u', v'v', w'w' in m^2/s^2). Logs relative L2 per quantity; saves the model and test predictions."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from wrf_pinn.models.fluct_fno import build_fluct_fno, inputs_from_fields, relative_l2

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True, help="folder with fluct_train.npz and fluct_test.npz")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--modes", type=int, default=8)
ap.add_argument("--width", type=int, default=32)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--n-train", type=int, default=0, help="use n random training cases, seed 0 (0 = all)")
ap.add_argument("--loss", choices=["rel_l2", "mse"], default="rel_l2",
                help="rel_l2: relative L2 per case and quantity; mse: squared error in m^4/s^4 over all points")
ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
NAMES = ["u'u'", "v'v'", "w'w'"]


def load(split):
    d = np.load(args.data / f"fluct_{split}.npz")
    x = inputs_from_fields(torch.from_numpy(d["X"]), torch.from_numpy(d["H"]))
    return x, torch.from_numpy(d["Y"]), d["names"]


xtr, ytr, _ = load("train")
xte, yte, names_te = load("test")
if args.n_train:
    keep = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(0))[:args.n_train]
    xtr, ytr = xtr[keep], ytr[keep]
mu, sd = xtr.mean((0, 2, 3, 4), keepdim=True), xtr.std((0, 2, 3, 4), keepdim=True)   # per input channel
xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
print(f"train {tuple(xtr.shape)} test {tuple(xte.shape)} device {args.device}", flush=True)

model = build_fluct_fno(xtr.shape[1], ytr.shape[1], args.modes, args.width, args.layers).to(args.device)
n_par = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
steps = args.epochs * ((len(xtr) + args.batch - 1) // args.batch)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
print(f"parameters {n_par} steps {steps}", flush=True)


def loss_fn(p, y):
    return relative_l2(p, y).mean() if args.loss == "rel_l2" else (p - y).pow(2).mean()


@torch.no_grad()
def evaluate(x, y, keep=False):
    """Relative L2 per case and quantity, point by point and of each case's height profile (level means)."""
    model.eval(); errs, prof, preds = [], [], []
    for i in range(0, len(x), args.batch):
        p, t = model(x[i:i + args.batch].to(args.device)).cpu(), y[i:i + args.batch]
        errs.append(relative_l2(p, t)); prof.append(relative_l2(p.mean((2, 3)), t.mean((2, 3))))
        preds.append(p) if keep else None
    model.train()
    return torch.cat(errs), torch.cat(prof), (torch.cat(preds) if keep else None)


log, t0 = [], time.time()
for ep in range(args.epochs):
    perm, tot = torch.randperm(len(xtr)), 0.0
    for i in range(0, len(xtr), args.batch):
        b = perm[i:i + args.batch]
        loss = loss_fn(model(xtr[b].to(args.device)), ytr[b].to(args.device))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
    te, tp, _ = evaluate(xte, yte)
    row = {"epoch": ep + 1, "train_loss": tot / len(xtr), "test": te.mean().item(), "test_profile": tp.mean().item(),
           **{f"test_{n}": v for n, v in zip(NAMES, te.mean(0).tolist())},
           **{f"test_profile_{n}": v for n, v in zip(NAMES, tp.mean(0).tolist())}, "seconds": time.time() - t0}
    log.append(row)
    el = time.time() - t0
    print(f"epoch {ep+1}/{args.epochs} train_loss {row['train_loss']:.4g} test point {row['test']:.3f} "
          f"profile {row['test_profile']:.3f} ({' '.join(f'{n} {v:.3f}' for n, v in zip(NAMES, tp.mean(0).tolist()))}) "
          f"{el:.0f}s eta {el/(ep+1)*(args.epochs-ep-1):.0f}s", flush=True)
    torch.save(model.state_dict(), args.out / "model.pt")

te, tp, pred = evaluate(xte, yte, keep=True)
np.savez(args.out / "test_predictions.npz", pred=pred.numpy(), target=yte.numpy(), names=names_te,
         rel_l2=te.numpy(), rel_l2_profile=tp.numpy(), y_vars=np.array(NAMES))
json.dump({"args": {k: str(v) for k, v in vars(args).items()}, "parameters": n_par, "log": log},
          open(args.out / "log.json", "w"), indent=1)
print("done", flush=True)
