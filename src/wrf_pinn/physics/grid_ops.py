"""Finite-difference derivatives on the fluctuation FNO's 32 x 32 x 51 tile grid, in physical (x, y, z).

The grid is terrain-following: z = z* (1 - H / z_t) + H, where z* are the stretched level heights, H is each column's
ground height and z_t is the terrain top height. Derivatives are taken along the grid axes (x, y, z*) with torch.gradient
(second order inside and at the edges) and turned into derivatives at constant height:
    d/dz = (d/dz*) / (1 - H / z_t)
    d/dx = d/dx|z* - (dH/dx) (1 - z* / z_t) / (1 - H / z_t) * d/dz*        (the same for y)
Fields are (n, ..., nx, ny, nz): axis 0 is the case; the last three are x (west to east), y (south to north), z (up).
Take derivatives in float32; bf16 differences lose most of their digits."""
import torch

from wrf_pinn.config.physics import PhysicsConfig


class TileGrid:
    """Geometry of a batch of n tiles. height: (n, nx, ny) ground height (m); zstar: (nz,) level heights z* (m),
    for example from fluct_minutes.read_window_tke; terrain_top_height: z_t (m), completion(...)["terrain_top_height"]."""

    def __init__(self, height, zstar, terrain_top_height: float, physics: PhysicsConfig = PhysicsConfig()):
        self.dx, self.dy, self.zt = float(physics.sgs_dx), float(physics.sgs_dy), float(terrain_top_height)
        h = height.float()
        self.zstar = torch.as_tensor(zstar).to(h)
        hx, hy = torch.gradient(h, spacing=(self.dx, self.dy), dim=(1, 2), edge_order=2)
        comp = 1.0 - h / self.zt                                                   # (n, nx, ny) vertical compression
        tilt = (1.0 - self.zstar / self.zt) / comp[..., None]                      # (n, nx, ny, nz)
        self.inv_comp = 1.0 / comp[..., None]                                      # (n, nx, ny, 1)
        self.sx, self.sy = hx[..., None] * tilt, hy[..., None] * tilt             # slope terms for d/dx, d/dy
        self.altitude = self.zstar * comp[..., None] + h[..., None]                # (n, nx, ny, nz) cell height (m)

    @staticmethod
    def _fit(t, f):
        """(n, nx, ny, k) geometry term -> broadcastable against f (n, ..., nx, ny, nz)."""
        return t.reshape(t.shape[:1] + (1,) * (f.ndim - 4) + t.shape[1:])

    def dzstar(self, f):
        """d f / d z* along the grid levels."""
        return torch.gradient(f, spacing=(self.zstar,), dim=-1, edge_order=2)[0]

    def ddz(self, f):
        """d f / dz (physical height)."""
        return self.dzstar(f) * self._fit(self.inv_comp, f)

    def ddx(self, f):
        """d f / dx at constant height."""
        fx = torch.gradient(f, spacing=self.dx, dim=-3, edge_order=2)[0]
        return fx - self._fit(self.sx, f) * self.dzstar(f)

    def ddy(self, f):
        """d f / dy at constant height."""
        fy = torch.gradient(f, spacing=self.dy, dim=-2, edge_order=2)[0]
        return fy - self._fit(self.sy, f) * self.dzstar(f)

    def grad(self, f):
        """(d/dx, d/dy, d/dz) of f, stacked on a new axis 1: (n, 3, ..., nx, ny, nz)."""
        return torch.stack([self.ddx(f), self.ddy(f), self.ddz(f)], 1)


def interior_mask(shape, edge: int = 1, bottom: int = 1, top: int = 1, device=None):
    """Bool (nx, ny, nz): True away from the side edges (edge cells), the lowest levels (bottom) and the top levels (top),
    where one-sided differences and the surface layer make the residual least reliable."""
    m = torch.zeros(shape, dtype=torch.bool, device=device)
    nx, ny, nz = shape
    m[edge:nx - edge, edge:ny - edge, bottom:nz - top] = True
    return m