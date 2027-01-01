"""Product decoder and standardized raw input of the mean branch."""
import torch

from wrf_pinn.models.conditional import ConditionalModel, ConditionalModelConfig, RawProjection


def test_all_ways_to_pass_the_case_give_the_same_output():
    torch.manual_seed(0)
    model = ConditionalModel(3, ConditionalModelConfig(
        hidden_layers=2, hidden_width=16, activation="sin", fourier_features=8, product_modes=5)).double()
    c, z = torch.rand(10, 4, dtype=torch.float64), torch.rand(2, 3, dtype=torch.float64)
    want = torch.cat([model(c[:4], z[:1]), model(c[4:], z[1:])])
    sizes = torch.tensor([4, 6])
    torch.testing.assert_close(model(c, z, sizes), want)
    torch.testing.assert_close(model(c, z.repeat_interleave(sizes, 0)), want)
    torch.testing.assert_close(model(c, z, 5), torch.cat([model(c[:5], z[:1]), model(c[5:], z[1:])]))


def test_input_statistics_follow_the_layout_of_z():
    nf, nt, nz, width, nv, nx, ny = 4, 2, 3, 5, 2, 5, 5
    mean = torch.arange(1.0, 7.0).reshape(nv, nz)
    std = mean / 10
    bnd = (mean + 2 * std).T[None, None, :, None].expand(nf, nt, nz, width, nv)
    ini = (mean + 2 * std)[..., None, None].expand(nv, nz, nx, ny)
    z = torch.cat([bnd.reshape(-1), ini.reshape(-1)])
    enc = RawProjection(len(z), 4)
    enc.set_input_stats(mean, std, (nf, nt, nz * width, nv))
    torch.testing.assert_close((z - enc.in_mean) / enc.in_std, torch.full_like(z, 2.0))


def test_old_checkpoints_load_without_statistics():
    enc = RawProjection(6, 2)
    old = {k: v for k, v in enc.state_dict().items() if not k.startswith("in_")}
    RawProjection(6, 2).load_state_dict(old)
