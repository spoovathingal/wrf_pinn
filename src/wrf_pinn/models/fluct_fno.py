"""Fluctuation branch: a Fourier neural operator (neuraloperator's FNO) from the 15-minute mean fields and the ground
height to the velocity variances u'u', v'v', w'w' on the 32x32x51 subdomain grid.

This is PINO (Li et al., arXiv 2111.03794) with the PDE loss off: same network, data loss only."""
import torch
from neuralop.models import FNO


def build_fluct_fno(in_channels: int = 5, out_channels: int = 3, modes: int = 8, width: int = 32,
                    layers: int = 4, padding: float = 0.125) -> FNO:
    """3-D FNO. modes = Fourier modes kept per axis (k_max), width = channels inside the Fourier layers, padding = domain padding fraction (the box is not periodic)."""
    return FNO(n_modes=(modes, modes, modes), in_channels=in_channels, out_channels=out_channels,
               hidden_channels=width, n_layers=layers, domain_padding=padding)


def inputs_from_fields(mean: torch.Tensor, height: torch.Tensor) -> torch.Tensor:
    """(n, 4, nx, ny, nz) mean u, v, w, theta and (n, nx, ny) ground height -> (n, 5, nx, ny, nz)."""
    h = height[:, None, :, :, None].expand(-1, 1, -1, -1, mean.shape[-1])
    return torch.cat([mean, h], 1)


def relative_l2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Relative L2 error per sample and output quantity, shape (n, c): ||pred - target|| / ||target||."""
    dims = tuple(range(2, pred.ndim))
    return (pred - target).pow(2).sum(dims).sqrt() / target.pow(2).sum(dims).sqrt().clamp_min(1e-12)


def load_fluct_fno(run_dir, device: str = "cpu"):
    """Trained model from a run folder written by scripts/train_fluct_fno.py: model.pt (weights), config.json (modes, width,
    layers), input_norm.pt (per-channel input mean and std). Returns (model in eval mode, mu, sd)."""
    import json
    from pathlib import Path
    run_dir = Path(run_dir)
    cfg = json.load(open(run_dir / "config.json"))
    model = build_fluct_fno(5, 3, cfg["modes"], cfg["width"], cfg["layers"])
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device, weights_only=False))
    norm = torch.load(run_dir / "input_norm.pt", map_location=device)
    return model.to(device).eval(), norm["mu"], norm["sd"]


@torch.no_grad()
def predict_variances(model, mu: torch.Tensor, sd: torch.Tensor, mean: torch.Tensor, height: torch.Tensor) -> torch.Tensor:
    """u'u', v'v', w'w' (m^2/s^2), shape (n, 3, nx, ny, nz), from 15-minute mean u, v, w (m/s), theta (K), shape
    (n, 4, nx, ny, nz), and ground height (m), shape (n, nx, ny), on the 32 x 32 x 51 subdomain grid."""
    dev = next(model.parameters()).device
    x = (inputs_from_fields(mean, height).to(dev) - mu.to(dev)) / sd.to(dev)
    return model(x)
