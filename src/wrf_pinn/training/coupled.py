"""Mean PINN -> PINO coupling, trained in the PINN's loop (train_conditional(..., pino=PinoCoupling(...))).

Each step the PINN batch is pairs of consecutive windows of a tile (window k, then window k + 1). After the PINN passes,
the PINN is evaluated on every case's grid; its mean u, v, w, theta and the ground height go into the
normal-stress FNO (models/fluct_fno.py). PINO loss = relative L2 of u'u' v'v' w'w' against the simulation
+ tke_weight * reduced TKE residual (physics/residuals_tke.stress_pair_terms), with the PINN's mean velocity in the
advection and the simulation's <e_sgs^1.5> in the dissipation. The residual is divided by the batch's rms dissipation
over the interior, so the TKE loss is about 1 when the residual is the size of the dissipation.

One-way coupling: the PINN means are computed without gradient. Two-way: evaluate them with gradient (grid_means) and
add the PINO stresses to the PINN momentum equations; the PINO backward already runs before the PINN optimizer step."""
import json
import shutil
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from wrf_pinn.data.conditional_case import STATE_VARS
from wrf_pinn.data.fluct_minutes import completion, next_window, read_window, read_window_tke
from wrf_pinn.models.fluct_fno import inputs_from_fields, load_fluct_fno, relative_l2
from wrf_pinn.physics.grid_ops import TileGrid, interior_mask
from wrf_pinn.physics.residuals_tke import stress_pair_terms, tke_loss

LR = 1e-4                                    # AdamW peak; follows the PINN schedule (step lr_scale): fine-tuning a trained FNO
MEAN_VARS = [STATE_VARS.index(v) for v in ("u", "v", "w", "theta")]


def read_extra(path, C: dict) -> dict:
    """Per case, on the host: simulation normal stresses (3, *GRID) m^2/s^2, its mean u v w theta (4, *GRID), height
    (nx, ny) m, <e_sgs^1.5> (*GRID), z* (nz,), and node (nx*ny*nz,): grid cell of each initial-grid point, in the PINN's
    point order. A module function so DataLoader workers can pickle it."""
    mean, fluct, h = read_window(path, C)
    e32, zs = read_window_tke(path, C)
    with np.load(path) as blob:
        ic = blob["initial_coords"]
    ix, iy, iz = (np.unique(ic[:, k], return_inverse=True)[1].ravel() for k in range(3))
    out = {"stress": (fluct[:, :3] ** 2).mean(0), "sim_mean": mean[:4], "height": h, "e32": e32, "zstar": zs,
           "node": (ix * C["grid"][1] + iy) * C["grid"][2] + iz}
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}


class PinoCoupling:
    def __init__(self, fno_dir, tke_weight: float, case_paths, cases_dir, scaling, terrain_top_height: float,
                 out_dir, device):
        self.fno_dir, self.out_dir = Path(fno_dir), Path(out_dir) / "pino"
        self.tke_weight, self.zt = tke_weight, float(terrain_top_height)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
        c = completion(cases_dir)
        self.read = partial(read_extra, C=c)
        self.grid, self.n_node, self.dt = c["grid"], int(np.prod(c["grid"])), c["dt"]
        names = {Path(p).stem: i for i, p in enumerate(case_paths)}
        self.pairs = torch.tensor([(i, names[next_window(n)]) for n, i in names.items() if next_window(n) in names])
        if not len(self.pairs):
            raise ValueError("no consecutive training windows of one tile: the PINO needs window pairs")
        resume = (self.out_dir / "model.pt").is_file()
        self.model, self.mu, self.sd = load_fluct_fno(self.out_dir if resume else self.fno_dir, self.device)
        self.model.train()
        self.mu, self.sd = self.mu.to(self.device), self.sd.to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=LR, weight_decay=1e-4)
        if resume and (self.out_dir / "opt.pt").is_file():
            self.opt.load_state_dict(torch.load(self.out_dir / "opt.pt", map_location=self.device))
        self.scale = torch.tensor([getattr(scaling, v).scale for v in STATE_VARS], device=self.device)
        self.offset = torch.tensor([getattr(scaling, v).offset for v in STATE_VARS], device=self.device)
        self.mask = interior_mask(self.grid, device=self.device)
        self.means, self.sim_means, self.log = [], [], {}
        print(f"PINO: {'resumed from ' + str(self.out_dir) if resume else 'init ' + str(self.fno_dir)}; "
              f"{len(self.pairs)} window pairs; tke weight {tke_weight:g}; AdamW lr {LR:g}", file=sys.stderr, flush=True)

    def draw(self, k: int, rng: torch.Generator) -> list[int]:
        """k cases = k/2 random pairs: all windows k first, then their windows k + 1."""
        if k % 2:
            raise ValueError("coupled training needs an even --batch-cases (pairs of windows)")
        p = self.pairs[torch.randperm(len(self.pairs), generator=rng)[:k // 2]]
        return p[:, 0].tolist() + p[:, 1].tolist()

    def grid_means(self, model, b):
        """PINN mean u, v, w, theta (physical) on each case's grid, (k, 4, *GRID), at the window's middle lead.
        Also keeps the simulation means from the same batch rows, for the step-1 mapping check."""
        start = 0
        for i, size in enumerate(b.interior_sizes.tolist()):
            lead = size // self.n_node // 2
            rows = slice(start + lead * self.n_node, start + (lead + 1) * self.n_node)
            pred = model(b.interior[rows], model.encode(b.z[i:i + 1])) * self.scale + self.offset
            self.means.append(pred[:, MEAN_VARS].T)
            self.sim_means.append((b.targets[rows] * self.scale + self.offset)[:, MEAN_VARS].T)
            start += size

    def collect(self, model, b):
        with torch.no_grad():                # one-way coupling; two-way: drop no_grad
            self.grid_means(model, b)

    def _to_grid(self, rows, node):
        """List of (4, n_node) in point order + node (k, n_node) -> (k, 4, *grid)."""
        k = len(rows)
        g = torch.zeros(k, 4, self.n_node, device=self.device)
        g.scatter_(2, node[:, None].expand(-1, 4, -1), torch.stack(rows))
        return g.view(k, 4, *self.grid)

    def backward(self, extra: dict) -> None:
        """PINO forward, loss and backward on the collected means; call before the PINN optimizer step."""
        node = extra["node"].long()
        mean = self._to_grid(self.means, node)
        if not self.log:                     # first step: check point order and units against the simulation's own window mean
            sim = self._to_grid(self.sim_means, node)
            err = (sim - extra["sim_mean"]).abs().amax().item()
            print(f"PINO grid check: max |PINN-batch sim mean - read_window mean| = {err:.3g} (u v w m/s, theta K)",
                  file=sys.stderr, flush=True)
            if err > 1e-2:
                raise ValueError("PINN batch rows do not map onto the FNO grid")
        self.means.clear(); self.sim_means.clear()
        h = extra["height"]
        stress = self.model((inputs_from_fields(mean, h) - self.mu) / self.sd)
        data = relative_l2(stress, extra["stress"]).mean()
        t = stress_pair_terms(stress, mean[:, :3], extra["e32"], h, TileGrid(h, extra["zstar"][0], self.zt), dt=self.dt)
        rms = t["dissipation"][:, self.mask].detach().pow(2).mean().sqrt().clamp_min(1e-12)   # one scale: per level
        tke = tke_loss(t["residual"], None, self.mask) / rms ** 2              # it blows up where e_sgs ~ 0 aloft
        (data + self.tke_weight * tke).backward()
        self.grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.log = {"data": data.detach(), "tke": tke.detach(),
                    **{f"{n}_rms": t[n][:, self.mask].detach().pow(2).mean().sqrt() for n in
                       ("storage", "advection", "dissipation", "residual")}}

    def step(self, lr_scale: float = 1.0) -> None:
        """lr_scale: the PINN's current lr over its peak, so the PINO decays on the same schedule (1 when constant)."""
        self.lr = LR * lr_scale
        for g in self.opt.param_groups:
            g["lr"] = self.lr
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)

    def report(self) -> str:
        v = {k: x.item() for k, x in self.log.items()}
        return (f"  PINO data(rel L2 u'u' v'v' w'w')={v['data']:.4f} tke={v['tke']:.4g} | rms m2/s3: storage "
                f"{v['storage_rms']:.2e} advection {v['advection_rms']:.2e} dissipation {v['dissipation_rms']:.2e} "
                f"residual {v['residual_rms']:.2e} | grad {float(self.grad):.3g} | lr {getattr(self, 'lr', LR):.2e}")

    def save(self, epoch: int) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), self.out_dir / "model.pt")
        torch.save(self.opt.state_dict(), self.out_dir / "opt.pt")
        for f in ("config.json", "input_norm.pt"):
            if not (self.out_dir / f).exists():
                shutil.copy(self.fno_dir / f, self.out_dir / f)
        shutil.copy(self.out_dir / "model.pt", self.out_dir / f"model_step{epoch:06d}.pt")
        json.dump({"epoch": epoch, "fno_init": str(self.fno_dir), "tke_weight": self.tke_weight, "lr": getattr(self, "lr", LR),
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}, open(self.out_dir / "state.json", "w"))
