"""Tile coordinates: the network sees x, y from its own tile's corner; derivatives are unchanged."""
import pytest
import torch

from wrf_pinn.models.conditional import ConditionalModel, ConditionalModelConfig

SPAN, ORIGIN = (0.016, 0.016), (-0.0005, -0.0005)


def _model(**tile):
    torch.manual_seed(0)
    return ConditionalModel(3, ConditionalModelConfig(
        hidden_layers=2, hidden_width=16, activation="sin", fourier_features=8,
        fourier_sigma=(100.0, 100.0, 20.0, 30.0), **tile)).double()


def test_same_place_in_two_tiles_gives_the_same_output():
    model, z = _model(tile_span=SPAN, tile_origin=ORIGIN), torch.ones(1, 3, dtype=torch.float64)
    c = torch.tensor([[0.004, 0.011, 0.2, 0.5]], dtype=torch.float64)
    moved = c + torch.tensor([[7 * SPAN[0], 30 * SPAN[1], 0, 0]], dtype=torch.float64)
    torch.testing.assert_close(model(c, z), model(moved, z))
    assert not torch.allclose(_model()(c, z), _model()(moved, z))


def test_derivatives_match_the_plain_network_at_the_local_position():
    tile, plain = _model(tile_span=SPAN, tile_origin=ORIGIN), _model()
    z = torch.ones(1, 3, dtype=torch.float64)
    c = torch.tensor([[0.0043 + 5 * SPAN[0], 0.0112 + 2 * SPAN[1], 0.2, 0.5]], dtype=torch.float64)
    local = c - torch.tensor([[5 * SPAN[0] + ORIGIN[0], 2 * SPAN[1] + ORIGIN[1], 0, 0]], dtype=torch.float64)
    hess = lambda m, x: torch.autograd.functional.hessian(lambda q: m(q, z)[0, 0], x)
    jac = lambda m, x: torch.autograd.functional.jacobian(lambda q: m(q, z), x)
    torch.testing.assert_close(jac(tile, c), jac(plain, local))
    torch.testing.assert_close(hess(tile, c), hess(plain, local))


def test_needs_fourier_features():
    with pytest.raises(ValueError):
        ConditionalModelConfig(tile_span=SPAN, tile_origin=ORIGIN)
