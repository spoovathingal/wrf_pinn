"""The default physics and geometry settings describe the BNF 50 m parent grid."""

import torch

from wrf_pinn.config.physics import DEFAULT_PHYSICS
from wrf_pinn.physics.grid_geometry import sgs_filter_width
from wrf_pinn.training.train_conditional import ConditionalTrainConfig


def test_default_grid_is_bnf():
    z = DEFAULT_PHYSICS.sgs_reference_z
    assert (DEFAULT_PHYSICS.sgs_dx, DEFAULT_PHYSICS.sgs_dy, len(z)) == (50.0, 50.0, 90)
    top = ConditionalTrainConfig.terrain_top_height
    assert ConditionalTrainConfig.fe_surface_reference_z == z[0] and abs(z[-1] - top) < 1e-3


def test_filter_width_of_the_first_cell():
    """Cell volume to the power 1/3 over ground 250 m high: 50 x 50 x 5.02 m, compressed by terrain."""
    top, h = ConditionalTrainConfig.terrain_top_height, torch.full((1, 1), 250.0, dtype=torch.float64)
    f = 1.0 - 250.0 / top
    width = sgs_filter_width(h + 2.503676 * f, h, DEFAULT_PHYSICS, top)
    torch.testing.assert_close(width, torch.full_like(h, (2500.0 * f * (7.526043 - 2.503676)) ** (1 / 3)))
