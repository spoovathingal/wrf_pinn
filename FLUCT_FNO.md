# Fluctuation branch: Fourier neural operator

A 3-D Fourier neural operator (FNO) that maps the 15-minute mean flow on one subdomain to the velocity variances
on the same grid.

```text
15-minute mean u, v, w, theta  +  ground height   ->   u'u', v'v', w'w'
(n, 4, 32, 32, 51)                (n, 32, 32)          (n, 3, 32, 32, 51)
```

The network is the PINO architecture (Li et al., arXiv 2111.03794): an FNO that can be trained with a data loss and
a PDE loss. **The PDE loss is off.** The model is trained on data only, and the PDE term is still to be written
(see [Adding a PDE loss](#adding-a-pde-loss)).

Code:

| File | What it holds |
|---|---|
| `src/wrf_pinn/models/fluct_fno.py` | `build_fluct_fno`, `inputs_from_fields`, `relative_l2`, `load_fluct_fno`, `predict_variances` |
| `scripts/train_fluct_fno.py` | training script (data loading, training loop, evaluation, saving) |

The FNO itself comes from the [neuraloperator](https://github.com/neuraloperator/neuraloperator) library
(`pip install -e ".[fno]"`, tested with neuraloperator 2.0.0 and torch 2.14 / 2.15).

## Data

### What one case is

One **case** is one subdomain over one 15-minute window of the land15 FastEddy run:

- 32 x 32 columns, 15 m apart (480 m x 480 m), and 51 terrain-following levels.
- The level heights are z* = 10.1, 30.4, 50.7, ... 1420.6 m. Physical height is z = z* (z_t - H) / z_t + H, where
  H is the ground height and z_t is about 4027 m (FastEddy's terrain-following map).
- The window has 15 one-minute snapshots.

Per case the dataset stores

| Array | Shape | Units | Meaning |
|---|---|---|---|
| `X` | (4, 32, 32, 51) | m/s, m/s, m/s, K | mean of u, v, w, theta over the 15 snapshots |
| `Y` | (3, 32, 32, 51) | m^2/s^2 | variance of u, v, w over the 15 snapshots (divide by N - 1 = 14) |
| `H` | (32, 32) | m | ground height of each column |

Axis order is (x, y, z): x west to east, y south to north, z up.

### Where it is

On the Jetstream2 volume `genesis-data` (mounted at `/media/volume/genesis-data`, or `/media/volume/genesis-data-1` if
it was mounted twice):

```text
/media/volume/genesis-data/fluct_v1/
  train_X.npy  train_Y.npy  train_H.npy  train_names.npy     52,272 training cases (about 76 GB)
  test_X.npy   test_Y.npy   test_H.npy   test_names.npy      13,068 held-out cases (about 19 GB)
  models/full_m16/                                            the trained model (see below)
```

The `.npy` files open as memory maps (`np.load(path, mmap_mode="r")`), so nothing is read until it is indexed. Case
names are `tile<NNNN>_win<WW>` (subdomain number, window number). The train/test split is the one land15 already
uses (random by case, 20% held out).

The dataset was built from `land15_8var/{train,test}/winWW/*.npz` on the same volume (each case's `targets` holds the
15 snapshots). It takes about 15 minutes on a g3.xl with 24 worker processes.

A small set for laptop runs uses the same arrays in one file per split: `fluct_train.npz` and `fluct_test.npz`, with
keys `X`, `Y`, `H`, `names`. The training script reads either format.

## Using the trained model

The model trained on all 52,272 cases is in `fluct_v1/models/full_m16/`:

| File | Content |
|---|---|
| `model.pt` | weights (`state_dict`) |
| `config.json` | `modes`, `width`, `layers` |
| `input_norm.pt` | per-channel input mean `mu` and standard deviation `sd`, shape (1, 5, 1, 1, 1) |
| `log.json`, `train.log` | settings and per-pass errors |
| `test_predictions.npz` | predictions and targets for 500 held-out cases |

```python
import numpy as np, torch
from wrf_pinn.models.fluct_fno import load_fluct_fno, predict_variances

model, mu, sd = load_fluct_fno("/media/volume/genesis-data/fluct_v1/models/full_m16", device="cuda")
D = "/media/volume/genesis-data/fluct_v1"
X = torch.from_numpy(np.load(f"{D}/test_X.npy", mmap_mode="r")[:8].copy())    # mean u, v, w, theta
H = torch.from_numpy(np.load(f"{D}/test_H.npy", mmap_mode="r")[:8].copy())    # ground height
var = predict_variances(model, mu, sd, X, H)     # (8, 3, 32, 32, 51): u'u', v'v', w'w' in m^2/s^2
```

`predict_variances` takes physical units and returns physical units. The normalization is applied inside it.
The model can return slightly negative variances (under 1% of values); nothing clips them yet.

## Training

```bash
python scripts/train_fluct_fno.py --data /media/volume/genesis-data/fluct_v1 --out runs/my_run \
    --modes 16 --batch 16 --amp --epochs 10 --n-test 2000
```

| Flag | Default | Meaning |
|---|---|---|
| `--data` | | folder with `{split}_X/Y/H/names.npy` or `fluct_{split}.npz` |
| `--out` | | run folder: `model.pt`, `config.json`, `input_norm.pt`, `log.json`, `test_predictions.npz` |
| `--modes` | 8 | Fourier modes kept per axis. neuraloperator counts positive and negative waves, so 16 keeps waves down to about 68 m across the padded box, 8 down to about 135 m |
| `--width`, `--layers` | 32, 4 | channels inside the Fourier layers, number of Fourier layers |
| `--epochs`, `--batch`, `--lr` | 20, 8, 1e-3 | passes over the data, cases per step, peak learning rate (AdamW, one-cycle schedule) |
| `--n-train`, `--n-test` | 0 (all) | random subset of training cases; held-out cases scored after each pass (seed 0) |
| `--loss` | `rel_l2` | `rel_l2`: relative L2 error per case and variance. `mse`: squared error over all points |
| `--amp` | off | bf16 autocast on CUDA, about 19% faster on an A100, output within 0.6% |
| `--compile` | off | `torch.compile`; slower than eager here, keep it off |
| `--max-steps` | 0 | stop early and print the speed, for timing runs |
| `--device` | cuda, else mps, else cpu | |

The script loads every picked case into memory once, already normalized. Up to about 10,000 cases go on the GPU;
the full training set goes into pinned CPU memory as float16 (about 41 GB) and each batch is copied to the GPU in the
background. On a Jetstream2 g3.xl (one A100 40 GB, 120 GB RAM) the full run loads in 3 to 6 minutes and trains at
about 90 ms per step of 16 cases, so 10 passes take about 50 minutes. That speed is set by the GPU, not the data path.

Each pass logs two held-out errors per variance: `point` (relative L2 over every grid point) and `profile` (relative
L2 of each case's height profile, the mean over its 1,024 columns). Judge runs by the profile error and by height
profiles against the simulation.

### Settings and results so far (2026-12-07)

| Run | Held-out profile error |
|---|---|
| 2,000 cases, 10 passes, modes 8 | 0.41 |
| 8,000 cases, 10 passes, modes 8 | 0.27 |
| 2,000 cases, 10 passes, modes 16 | 0.37 |
| **all 52,272 cases, 10 passes, modes 16** (`full_m16`) | **0.185** (u'u' 0.19, v'v' 0.21, w'w' 0.16) |

- Training length was the biggest lever, more cases helped on top of it, and modes 16 beat modes 8.
- The `mse` loss removes the 10 to 15% low bias the small `rel_l2` runs had, but makes each case's profile worse. The
  full `rel_l2` run has no bias left (within 3% between 50 and 600 m).
- **Best possible profile error is about 0.17.** Each target is a variance from only 15 snapshots, so it carries its
  own sampling noise; computing the variance from snapshots 1 to 7 and 8 to 15 of the same window gives profiles that
  differ by about 0.34, and a 15-snapshot value has about half that noise.

## Adding a PDE loss

The training step is in `scripts/train_fluct_fno.py`:

```python
x, y = tr.batch(perm[i:i + args.batch])      # normalized inputs (n, 5, 32, 32, 51), targets (n, 3, 32, 32, 51)
loss = loss_fn(fwd(x), y)                     # fwd = model under optional bf16 autocast, output in m^2/s^2
```

`loss_fn(p, y)` is the only place the loss is formed. A PDE term would be added there, for example
`loss = data_loss + lambda_pde * pde_residual(p, x_physical)`. Things a residual needs to know:

- **Outputs** are u'u', v'v', w'w' in m^2/s^2, channels in that order.
- **Inputs** `x` are normalized. Physical values are `x * sd + mu` (from `input_norm.pt`, or the `mu`, `sd` in the
  script). Channels are mean u, v, w (m/s), theta (K), ground height (m, the same value at every level).
- **Grid**: 15 m spacing in x and y. Vertically the levels are terrain-following and stretched (about 20 m apart at
  the ground, 43 m at the top), so vertical derivatives need the z* levels above and the terrain map
  z = z* (z_t - H) / z_t + H with z_t about 4027 m.
- **Boundaries**: the subdomain is not periodic. The FNO pads it internally (`domain_padding=0.125`), so spectral
  derivatives of the output are not exact at the box edges; finite differences on the 32 x 32 x 51 output avoid that.
- **Precision**: with `--amp` the forward pass runs in bf16. Derivatives for a residual are better taken in float32
  (`fwd` already returns float32).
- Only the three normal stresses are predicted now. Terms that need shear stresses or w'theta' are not available yet.
