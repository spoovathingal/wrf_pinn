"""Training set of the normal-stress FNO (train_fluct_fno.py --data) from preprocessed cases.

Per split: {split}_X.npy (n, 4, nx, ny, nz) window means of u, v, w (m/s) and theta (K); {split}_Y.npy (n, 3, nx, ny,
nz) u'u', v'v', w'w' (m^2/s^2), means over the lead snapshots as in the coupled training (training/coupled.py);
{split}_H.npy (n, nx, ny) ground height (m); {split}_names.npy case names."""
import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np

from wrf_pinn.data.fluct_minutes import case_names, case_path, completion, read_window

ap = argparse.ArgumentParser()
ap.add_argument("--cases-dir", type=Path, required=True, help="preprocess_bnf.py output (metadata.json, train/, test/)")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--workers", type=int, default=16)


def one(path):
    mean, fluct, h = read_window(path, C)
    return mean[:4], (fluct[:, :3] ** 2).mean(0), h


if __name__ == "__main__":
    args = ap.parse_args()
    C = completion(args.cases_dir)                      # read by the forked workers
    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        names = case_names(args.cases_dir, split)
        if not names:
            raise SystemExit(f"no cases in {args.cases_dir / split}")
        new = lambda key, shape: np.lib.format.open_memmap(args.out / f"{split}_{key}.npy", "w+", np.float32,
                                                           (len(names),) + shape)
        X, Y, H = new("X", (4,) + C["grid"]), new("Y", (3,) + C["grid"]), new("H", C["grid"][:2])
        with mp.get_context("fork").Pool(args.workers) as pool:
            paths = [case_path(args.cases_dir, split, n) for n in names]
            for i, (x, y, h) in enumerate(pool.imap(one, paths, chunksize=8)):
                X[i], Y[i], H[i] = x, y, h
        for a in (X, Y, H):
            a.flush()
        np.save(args.out / f"{split}_names.npy", np.array(names))
        print(f"{split}: {len(names)} cases -> {args.out}", flush=True)
