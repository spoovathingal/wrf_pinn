"""MWE check on synthetic cases: the conditional pipeline runs, the loss
decreases, and the latent z actually conditions the solution network.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from wrf_pinn.data.conditional_case import (  # noqa: E402
    COORD_NAMES, FACE_NAMES, STATE_VARS, ConditionalCase,
)
from wrf_pinn.models.conditional import (  # noqa: E402
    ConditionalModel, ConditionalModelConfig,
)
from wrf_pinn.training.train_conditional import (  # noqa: E402
    ConditionalTrainConfig, split_cases, train_conditional,
)
from dataclasses import replace

from wrf_pinn.config.scaling import ResidualScalingConfig, VariableScale
import wrf_pinn.training.train_conditional as tc
import wrf_pinn.models.conditional as tm
from wrf_pinn.config.physics import DEFAULT_PHYSICS
LATENT_DIM = 8
RHO_D = STATE_VARS.index("rho_d")


def _surface_members(n_times: int, n_surface: int, rng, height=0.0) -> dict:
    """Surface-layer members of a case: FE rho_d, u, v, theta at the first level; z0m;
    ground height (m) at each surface point."""
    fe = np.stack([1.1 + 0.05 * rng.random((n_times, n_surface)),
                   2.0 + rng.random((n_times, n_surface)),
                   2.0 + rng.random((n_times, n_surface)),
                   300.0 + rng.random((n_times, n_surface))], axis=-1)
    return dict(surface_fe_state=fe.astype(np.float32),
                surface_z0m=np.full((n_surface, 1), 0.1, dtype=np.float32),
                surface_height=np.broadcast_to(np.asarray(height, dtype=np.float32).reshape(-1, 1),
                                               (n_surface, 1)).copy())


def _positive_rho_d(a: np.ndarray, axis: int, rng) -> np.ndarray:
    """``a`` with its rho_d entries along ``axis`` set to physical-looking densities."""
    a = a.copy()
    idx = [slice(None)] * a.ndim
    idx[axis] = RHO_D
    a[tuple(idx)] = 1.0 + 0.1 * rng.random(a[tuple(idx)].shape)
    return a


def _make_case(name: str, seed: int) -> ConditionalCase:
    nv, nc, nf = len(STATE_VARS), len(COORD_NAMES), len(FACE_NAMES)
    nx, ny, nz = 3, 3, 4
    n_ic = nx * ny * nz
    n_times, face_len, n_pts = 3, 4, 12
    rng = np.random.default_rng(seed)
    f32 = np.float32
    surface = rng.random((n_times, 9, 5))
    surface[:, :, :2] = surface[:1, :, :2]       # surface points stay put across times
    return ConditionalCase(
        name=name,
        z=rng.standard_normal(LATENT_DIM).astype(f32),
        initial_coords=rng.random((n_ic, nc)).astype(f32),
        initial=_positive_rho_d(rng.standard_normal(
            (nv, nz, nx * ny)
        ), 0, rng).astype(f32),
        boundary=_positive_rho_d(rng.standard_normal(
            (nv, nf, n_times, face_len)
        ), 0, rng).astype(f32),
        boundary_coords=rng.random(
            (nf, n_times, face_len, nc)
        ).astype(f32),
        surface=surface.astype(f32),
        **_surface_members(n_times, 9, rng),
        terrain=np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            dtype=f32,
            ),
        interior=rng.random((n_pts, nc)).astype(f32),
        targets=_positive_rho_d(rng.standard_normal((n_pts, nv)), 1, rng).astype(f32),
        target_mask=np.ones((n_pts, nv), dtype=f32),
        times=np.arange(n_times, dtype=f32),
    )

def _geometry_fixture():
    # Source-normalized coordinates: x, y, reference z, t.
    rows = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.5, 1.0 / 3.0],
            [0.0, 1.0, 1.0, 2.0 / 3.0],
            [1.0, 1.0, 0.25, 1.0],
        ],
        dtype=np.float32,
    )

    rng = np.random.default_rng(0)
    case = ConditionalCase(
        name="geometry",
        z=np.zeros(LATENT_DIM, dtype=np.float32),
        initial_coords=rows.copy(),
        initial=_positive_rho_d(np.zeros((len(STATE_VARS), 1, 4)), 0, rng).astype(np.float32),
        boundary_coords=np.tile(rows, (len(FACE_NAMES), 1, 1, 1)),
        boundary=_positive_rho_d(np.zeros(
            (len(STATE_VARS), len(FACE_NAMES), 1, 4)), 0, rng).astype(np.float32),
        surface=np.column_stack(
            (rows[:, [0, 1, 3]], np.zeros((4, 2), dtype=np.float32))
        )[None],
        **_surface_members(1, 4, rng, height=[100.0, 300.0, 400.0, 600.0]),
        terrain=np.array(
            [
                [0.0, 0.0, 100.0],
                [100.0, 0.0, 300.0],
                [0.0, 100.0, 400.0],
                [100.0, 100.0, 600.0],
            ],
            dtype=np.float32,
        ),
        interior=rows.copy(),
        targets=_positive_rho_d(np.zeros((4, len(STATE_VARS))), 1, rng).astype(np.float32),
        target_mask=np.ones((4, len(STATE_VARS)), dtype=np.float32),
        times=np.array([0.0], dtype=np.float32),
    ).as_torch()

    source = ResidualScalingConfig(
        x=VariableScale(scale=100.0),
        y=VariableScale(scale=100.0),
        z=VariableScale(offset=10.0, scale=90.0),
        t=VariableScale(scale=60.0),
    )
    model_scaling = replace(
        source, z=VariableScale(offset=-20.0, scale=1000.0)
    )
    cfg = ConditionalTrainConfig(
        source_scaling=source,
        scaling=model_scaling,
        physics=replace(DEFAULT_PHYSICS, sgs_reference_z=(10.0, 55.0, 100.0)),
        terrain_top_height=1000.0,
        fe_surface_reference_z=10.0,
        n_collocation=4,
        weight_surface=0.0,
        device="cpu",
    )
    return case, cfg

# PDE/surface losses need physical fields; random synthetic data drives the moist
# EOS to NaN, so the data-wiring smoke tests zero those weights.
_DATA_ONLY = dict(weight_pde=0.0, weight_surface=0.0,
    source_scaling=ResidualScalingConfig(), scaling=ResidualScalingConfig())


@pytest.mark.parametrize("activation", ["tanh", "sin", "adaptive-tanh", "silu", "gelu"])
def test_pipeline_runs(activation):
    cases = [_make_case(f"c{i}", i) for i in range(10)]
    model = ConditionalModel(LATENT_DIM, ConditionalModelConfig(hidden_layers=2, hidden_width=32,
                                                                activation=activation))
    cfg = ConditionalTrainConfig(epochs=50, batch_cases=4, device="cpu", log_every=50, **_DATA_ONLY)
    hist = train_conditional(model, cases, cfg)
    assert len(hist.total) == 50
    assert np.isfinite(hist.total).all()


def test_loss_decreases():
    cases = [_make_case(f"c{i}", i) for i in range(10)]
    model = ConditionalModel(LATENT_DIM, ConditionalModelConfig(hidden_layers=2, hidden_width=32))
    cfg = ConditionalTrainConfig(epochs=300, batch_cases=4, device="cpu", log_every=300, **_DATA_ONLY)
    hist = train_conditional(model, cases, cfg)
    assert hist.total[-1] < hist.total[0], "loss did not decrease"


def test_checkpoint_save_and_resume(tmp_path):
    """Checkpointing writes a file (creating its dir) and resume continues from it."""
    cases = [_make_case(f"c{i}", i) for i in range(6)]
    # nested path that does not exist yet: exercises _save_checkpoint's mkdir.
    ckpt = tmp_path / "checkpoints" / "run.pt"

    model = ConditionalModel(LATENT_DIM, ConditionalModelConfig(hidden_layers=2, hidden_width=16))
    cfg = ConditionalTrainConfig(epochs=20, batch_cases=3, device="cpu", log_every=20,
                                 checkpoint_path=str(ckpt), checkpoint_every=10,
                                 events_path=str(tmp_path / "events.jsonl"), **_DATA_ONLY)
    hist = train_conditional(model, cases, cfg)
    assert ckpt.is_file(), "checkpoint file was not written"
    assert len(hist.total) == 20

    # the saved epoch must be the last multiple of checkpoint_every (or final epoch)
    ck = torch.load(str(ckpt), map_location="cpu")
    assert ck["epoch"] == 20
    assert ck["schema_version"] == 7
    assert ck["geometry_version"] == 2

    saved_training = ck["manifest"]["training"]
    assert saved_training["terrain_top_height"] == cfg.terrain_top_height
    assert saved_training["fe_surface_reference_z"] == cfg.fe_surface_reference_z
    assert ck["manifest"]["model"]["latent_dim"] == LATENT_DIM
    assert ck["manifest"]["model"]["config"]["hidden_width"] == 16
    assert ck["manifest"]["training"]["seed"] == cfg.seed
    import json
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert events[0]["event"] == "run_start"
    assert any(e["event"] == "step" and e["gradient_norm_finite"] for e in events)
    assert events[-1]["event"] == "checkpoint" and events[-1]["epoch"] == 20

    # Changed geometry must not silently resume an existing run.
    for changed in (
        {"terrain_top_height": cfg.terrain_top_height + 100.0},
        {"fe_surface_reference_z": cfg.fe_surface_reference_z + 1.0,
         "physics": replace(cfg.physics, sgs_reference_z=(cfg.physics.sgs_reference_z[0] + 1.0,)
                            + tuple(cfg.physics.sgs_reference_z[1:]))},
        {"physics": replace(cfg.physics, sgs_dx=cfg.physics.sgs_dx + 1.0)},
    ):
        incompatible = replace(cfg, epochs=21, **changed)
        with pytest.raises(ValueError, match="physics differ"):
            train_conditional(model, cases, incompatible)

    # Previous geometry versions must also be rejected.
    old_path = tmp_path / "old_geometry.pt"
    torch.save({**ck, "geometry_version": 1}, old_path)

    incompatible = replace(
        cfg, epochs=21, checkpoint_path=str(old_path)
    )
    with pytest.raises(ValueError, match="different formulation"):
        train_conditional(model, cases, incompatible)

    # resume into a FRESH model: weights load from the checkpoint, start epoch advances.
    fresh = ConditionalModel(LATENT_DIM, ConditionalModelConfig(hidden_layers=2, hidden_width=16))
    before = [p.clone() for p in fresh.parameters()]
    cfg2 = ConditionalTrainConfig(epochs=25, batch_cases=3, device="cpu", log_every=25,
                                  checkpoint_path=str(ckpt), checkpoint_every=10, **_DATA_ONLY)
    hist2 = train_conditional(fresh, cases, cfg2)
    # resumed at epoch 21 and continued the saved history: 20 restored + 5 new = 25.
    assert len(hist2.total) == 25, f"expected continuous history of 25, got {len(hist2.total)}"
    # the fresh model's weights changed on load (they were restored from the checkpoint)
    after = list(fresh.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after)), "weights not restored on resume"


def test_stop_epoch_then_resume(tmp_path):
    cases = [_make_case(f"c{i}", i) for i in range(6)]
    ckpt = tmp_path / "run.pt"
    cfg = ConditionalTrainConfig(epochs=20, stop_epoch=8, batch_cases=3, device="cpu", log_every=20,
                                 checkpoint_path=str(ckpt), checkpoint_every=100, **_DATA_ONLY)
    model = ConditionalModel(LATENT_DIM, ConditionalModelConfig(hidden_layers=2, hidden_width=16))
    assert len(train_conditional(model, cases, cfg).total) == 8
    assert torch.load(str(ckpt), map_location="cpu")["epoch"] == 8

    model = ConditionalModel(LATENT_DIM, ConditionalModelConfig(hidden_layers=2, hidden_width=16))
    assert len(train_conditional(model, cases, replace(cfg, stop_epoch=None)).total) == 20


@pytest.mark.parametrize("method", ["grad-balance", "relobralo", "softadapt", "uncertainty"])
def test_loss_weight_methods_train_and_resume(tmp_path, method):
    cases = [_make_case(f"c{i}", i) for i in range(6)]
    cfg = ConditionalTrainConfig(epochs=6, stop_epoch=3, batch_cases=3, device="cpu", log_every=1,
                                 loss_weights=method, checkpoint_path=str(tmp_path / "run.pt"),
                                 events_path=str(tmp_path / "events.jsonl"), **_DATA_ONLY)
    model = ConditionalModel(LATENT_DIM, ConditionalModelConfig(hidden_layers=2, hidden_width=16))
    train_conditional(model, cases, cfg)
    saved = torch.load(str(tmp_path / "run.pt"), map_location="cpu")["loss_weights"]["weights"]

    model = ConditionalModel(LATENT_DIM, ConditionalModelConfig(hidden_layers=2, hidden_width=16))
    assert len(train_conditional(model, cases, replace(cfg, stop_epoch=None)).total) == 6
    import json
    steps = [json.loads(l) for l in (tmp_path / "events.jsonl").read_text().splitlines()]
    steps = [e for e in steps if e["event"] == "step"]
    assert steps[3]["epoch"] == 4 and set(steps[3]["loss_weights"]) == set(saved)


@pytest.mark.parametrize("optimizer", ["adamw", "soap"])
def test_optimizers_train(optimizer):
    cases = [_make_case(f"c{i}", i) for i in range(6)]
    model = ConditionalModel(LATENT_DIM, ConditionalModelConfig(hidden_layers=2, hidden_width=16))
    cfg = ConditionalTrainConfig(epochs=30, batch_cases=3, device="cpu", log_every=30,
                                 optimizer=optimizer, **_DATA_ONLY)
    hist = train_conditional(model, cases, cfg)
    assert hist.total[-1] < hist.total[0]


def test_latent_conditions_output():
    """Changing z must change the prediction at fixed coordinates."""
    case = _make_case("c", 0).as_torch()
    model = ConditionalModel(LATENT_DIM, ConditionalModelConfig(hidden_layers=2, hidden_width=32))
    model.eval()
    pred1 = model(case.interior, case.z.unsqueeze(0))
    pred2 = model(case.interior, (case.z + 1.0).unsqueeze(0))
    assert not torch.allclose(pred1, pred2), "latent z ignored by solution network"


def test_split_cases():
    cases = [_make_case(f"c{i}", i) for i in range(10)]
    train, held = split_cases(cases, chi=0.8, seed=0)
    assert len(train) == 8 and len(held) == 2


def test_collocation_points_independent_of_cases_per_pass(monkeypatch):
    """The PDE points a step sees must not depend on how its cases are split into passes."""
    import wrf_pinn.training.train_conditional as tc

    cases = [_make_case(f"c{i}", i) for i in range(8)]

    def collocation(cases_per_pass: int) -> torch.Tensor:
        seen = []

        def fake_pde(model, coll, z_rows, cfg, scaling, fns=None, *, terrain_batch, raw_mse=None):  # random data NaNs the real PDE
            seen.append(coll.detach().clone())
            if raw_mse is not None:  # training logs the raw residuals on the first step
                raw_mse.update({name: coll.new_zeros(()) for name in tc.PDE_RAW_NAMES})
            return (model(coll, z_rows, cfg.n_collocation) * 0.0).sum()  # z per case

        monkeypatch.setattr(tc, "_pde_loss", fake_pde)
        torch.manual_seed(0)
        model = ConditionalModel(LATENT_DIM, ConditionalModelConfig(hidden_layers=2, hidden_width=16))
        cfg = ConditionalTrainConfig(epochs=3, batch_cases=4, cases_per_pass=cases_per_pass,
                                     n_collocation=16, device="cpu", log_every=100,
                                     source_scaling=ResidualScalingConfig(), scaling=ResidualScalingConfig(), weight_surface=0.0)
        train_conditional(model, cases, cfg)
        return torch.cat(seen)

    whole = collocation(0)
    assert torch.equal(whole, collocation(1))
    assert torch.equal(whole, collocation(2))


def test_bf16_data_forwards_stay_close_to_float32():
    """bf16 autocast on the derivative-free forwards changes losses only at bf16 rounding."""
    cases = [_make_case(f"c{i}", i) for i in range(8)]

    def history(bf16: bool):
        torch.manual_seed(0)
        model = ConditionalModel(LATENT_DIM, ConditionalModelConfig(hidden_layers=2, hidden_width=32))
        cfg = ConditionalTrainConfig(epochs=5, batch_cases=4, device="cpu", log_every=100,
                                     bf16_data=bf16, **_DATA_ONLY)
        return np.array(train_conditional(model, cases, cfg).total)

    fp32, bf16 = history(False), history(True)
    assert np.isfinite(bf16).all()
    assert not np.array_equal(fp32, bf16), "bf16 flag had no effect"
    np.testing.assert_allclose(bf16, fp32, rtol=2e-2)


def test_compiled_step_tracks_eager():
    """compile=True gives the same training (to float32 kernel-fusion rounding)."""
    cases = [_make_case(f"c{i}", i) for i in range(8)]

    def history(compile_: bool):
        torch.manual_seed(0)
        model = ConditionalModel(LATENT_DIM, ConditionalModelConfig(hidden_layers=2, hidden_width=32))
        cfg = ConditionalTrainConfig(epochs=4, batch_cases=4, device="cpu", log_every=100,
                                     compile=compile_, **_DATA_ONLY)
        return np.array(train_conditional(model, cases, cfg).total)

    np.testing.assert_allclose(history(True), history(False), rtol=1e-5)


def test_per_case_latent_matches_per_point_rows():
    """ConditionalModel(coords, z, sizes) equals feeding z repeated per point."""
    torch.manual_seed(0)
    model = ConditionalModel(LATENT_DIM, ConditionalModelConfig(hidden_layers=2, hidden_width=16)).double()
    z = torch.randn(3, LATENT_DIM, dtype=torch.float64)
    sizes = torch.tensor([4, 1, 5])
    coords = torch.randn(int(sizes.sum()), 4, dtype=torch.float64)
    rows = z.repeat_interleave(sizes, dim=0)
    torch.testing.assert_close(model(coords, z, sizes), model(coords, rows), rtol=1e-12, atol=1e-12)
    # an int size gives every case the same number of rows
    coords2 = torch.randn(6, 4, dtype=torch.float64)
    torch.testing.assert_close(model(coords2, z, 2), model(coords2, z.repeat_interleave(2, dim=0)),
                               rtol=1e-12, atol=1e-12)
    # broadcast form: one latent for all points
    torch.testing.assert_close(model(coords2, z[:1]), model(coords2, z[:1].expand(6, -1)),
                               rtol=1e-12, atol=1e-12)


def _write_case_npz(path, seed: int) -> None:
    """A synthetic case in the preprocessor's .npz layout (rank-1 POD pieces)."""
    case = _make_case(path.stem, seed)
    nv, nz, nxy = case.initial.shape
    _, nf, nt, fl = case.boundary.shape
    rng = np.random.default_rng(seed)
    f32 = np.float32
    blob = {k: getattr(case, k) for k in ("initial_coords", "boundary_coords", "surface",
                                          "surface_fe_state", "surface_z0m", "surface_height",
                                          "terrain", "interior", "targets", "times")}
    for v in STATE_VARS:
        # rho_d decodes to a positive density: mean near 1, small modes
        mean = (lambda n: 1.0 + 0.1 * rng.random(n)) if v == "rho_d" else rng.standard_normal
        amp = 0.01 if v == "rho_d" else 1.0
        blob[f"ini_mean_{v}"] = mean(nxy).astype(f32)
        blob[f"ini_modes_{v}"] = rng.standard_normal((nxy, 1)).astype(f32)
        blob[f"ini_coeffs_{v}"] = (amp * rng.standard_normal((nz, 1))).astype(f32)
        for f in range(nf):
            blob[f"bnd_mean_{v}_{f}"] = mean(fl).astype(f32)
            blob[f"bnd_modes_{v}_{f}"] = rng.standard_normal((fl, 1)).astype(f32)
            blob[f"bnd_coeffs_{v}_{f}"] = (amp * rng.standard_normal((nt, 1))).astype(f32)
    np.savez(path, **blob)


def test_loader_workers_give_identical_training(tmp_path):
    """Reading cases in DataLoader worker processes changes nothing but where they are read."""
    paths = []
    for i in range(8):
        path = tmp_path / f"c{i}.npz"
        _write_case_npz(path, i)
        paths.append(str(path))

    def history(workers: int):
        torch.manual_seed(0)
        from wrf_pinn.data.conditional_case import read_conditional_case
        latent = read_conditional_case(paths[0]).z.shape[0]
        model = ConditionalModel(latent, ConditionalModelConfig(hidden_layers=2, hidden_width=16))
        cfg = ConditionalTrainConfig(epochs=5, batch_cases=4, cases_per_pass=2, device="cpu",
                                     log_every=100, loader_workers=workers, **_DATA_ONLY)
        return train_conditional(model, config=cfg, case_paths=paths).total

    assert history(2) == history(0)


@pytest.mark.parametrize("workers", [0, 2])
def test_resumed_run_matches_uninterrupted_run(tmp_path, workers):
    """Stopping and resuming draws the same cases, so every later loss is the same."""
    paths = []
    for i in range(8):
        paths.append(str(tmp_path / f"c{i}.npz"))
        _write_case_npz(tmp_path / f"c{i}.npz", i)
    from wrf_pinn.data.conditional_case import read_conditional_case
    latent = read_conditional_case(paths[0]).z.shape[0]

    def run(name: str, stop=None):
        torch.manual_seed(0)
        model = ConditionalModel(latent, ConditionalModelConfig(hidden_layers=2, hidden_width=16))
        cfg = ConditionalTrainConfig(epochs=10, stop_epoch=stop, batch_cases=2, device="cpu", log_every=100,
                                     loader_workers=workers, checkpoint_path=str(tmp_path / name), **_DATA_ONLY)
        return train_conditional(model, config=cfg, case_paths=paths).total

    run("stopped.pt", stop=4)
    assert run("stopped.pt") == pytest.approx(run("full.pt"), rel=1e-5)


def test_larger_batch_keeps_the_same_first_cases_after_resume():
    full = list(tc._StepDraws(50, 4, 0, 10))
    assert list(tc._StepDraws(50, 4, 0, 6, skip=4)) == full[4:]
    assert [d[:4] for d in tc._StepDraws(50, 8, 0, 6, skip=4)] == full[4:]


def test_average_across_processes_matches_per_tensor_reduce(monkeypatch):
    """One packed all-reduce gives each gradient and the losses their own average."""
    import wrf_pinn.training.train_conditional as tc

    world = 3
    # stand-in all-reduce: the sum over `world` processes holding the same values
    monkeypatch.setattr(tc.dist, "all_reduce", lambda t: t.mul_(world))
    torch.manual_seed(0)
    model = ConditionalModel(LATENT_DIM, ConditionalModelConfig(hidden_layers=2, hidden_width=8))
    params = list(model.parameters())
    for p in params:
        p.grad = torch.randn_like(p)
    expected = [p.grad.clone() for p in params]     # sum of world copies / world
    losses = torch.tensor([1.0, 2.0, 3.0])
    out = tc._average_across_processes(params, losses, world)
    for p, e in zip(params, expected):
        torch.testing.assert_close(p.grad, e)
    torch.testing.assert_close(out, losses)


def test_average_across_processes_two_real_processes(tmp_path):
    """Packed all-reduce = per-tensor all-reduces, across two real gloo processes."""
    import socket
    import subprocess
    import sys
    from pathlib import Path

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    worker = Path(__file__).with_name("_dist_worker.py")
    procs = [subprocess.Popen([sys.executable, str(worker), str(r), "2", port, str(tmp_path)])
             for r in range(2)]
    assert all(p.wait(timeout=120) == 0 for p in procs)
    assert [(tmp_path / f"rank{r}.txt").read_text() for r in range(2)] == ["ok", "ok"]

def test_terrain_observation_coordinates():
    case, cfg = _geometry_fixture()
    batch = tc.stack_cases([case], cfg)

    expected = case.interior.clone()
    expected[:, 2] = torch.tensor([0.129, 0.3585, 0.480, 0.633])

    torch.testing.assert_close(batch.interior, expected)
    torch.testing.assert_close(batch.initial_coords, expected)
    torch.testing.assert_close(
        batch.boundary_coords, expected.repeat(len(FACE_NAMES), 1)
    )

    # Sampling bounds remain in source-normalized coordinates.
    torch.testing.assert_close(batch.box_lo[0], case.interior.amin(dim=0))
    torch.testing.assert_close(batch.box_hi[0], case.interior.amax(dim=0))

def test_terrain_collocation_matches_observations(monkeypatch):
    case, cfg = _geometry_fixture()
    batch = tc.stack_cases([case], cfg)
    model = ConditionalModel(
        LATENT_DIM,
        ConditionalModelConfig(hidden_layers=1, hidden_width=8),
    )
    seen = {}

    def capture_pde(model, coll, z_rows, config, scaling, fns, *, terrain_batch, raw_mse=None):
        seen["coordinates"] = coll.detach().clone()
        return coll.new_zeros(())

    monkeypatch.setattr(tc, "_pde_loss", capture_pde)

    # This fixture has source-coordinate bounds [0, 1] on every axis.
    # These samples therefore coincide with its observation locations.
    tc._batch_losses(
        model,
        batch,
        cfg,
        unit_coll=case.interior.unsqueeze(0),
    )

    torch.testing.assert_close(seen["coordinates"], batch.interior)

def test_terrain_surface_reference_height(monkeypatch):
    case, cfg = _geometry_fixture()
    batch = tc.stack_cases([case], cfg)
    model = ConditionalModel(
        LATENT_DIM,
        ConditionalModelConfig(hidden_layers=1, hidden_width=8),
    )
    seen = {}

    def capture_surface(**kwargs):
        seen["wall"] = kwargs["coordinates"].detach().clone()
        seen["reference"] = kwargs["reference_coordinates"].detach().clone()
        return {"test": kwargs["state"][:, :1] * 0.0}

    monkeypatch.setattr(
        tc, "no_penetration_z_wall_residuals", capture_surface
    )
    tc._surface_loss(
        model, batch, cfg, cfg.scaling, tc.step_functions(model)
    )

    # Physical wall heights: 100, 300, 400, 600 m.
    torch.testing.assert_close(
        seen["wall"][:, 2],
        torch.tensor([0.120, 0.320, 0.420, 0.620]),
    )

    # Physical first-level heights: 109, 307, 406, 604 m.
    torch.testing.assert_close(
        seen["reference"][:, 2],
        torch.tensor([0.129, 0.327, 0.426, 0.624]),
    )

@pytest.mark.parametrize(
    "changes",
    [
        {"terrain_top_height": 0.0},
        {"terrain_top_height": 90.0},
        {"terrain_top_height": float("nan")},
        {"terrain_top_height": float("inf")},
        {"fe_surface_reference_z": 0.0},
        {"fe_surface_reference_z": float("nan")},
        {"fe_surface_reference_z": 1000.0},
    ],
)
def test_invalid_terrain_configuration(changes):
    _, cfg = _geometry_fixture()
    with pytest.raises(ValueError):
        replace(cfg, **changes)


def test_terrain_must_be_below_compression_height():
    case, cfg = _geometry_fixture()
    terrain = case.terrain.clone()
    terrain[0, 2] = cfg.terrain_top_height

    with pytest.raises(ValueError, match="terrain must be below"):
        tc.stack_cases([replace(case, terrain=terrain)], cfg)

def _write_raw_case_npz(path, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """_write_case_npz plus the --keep-raw members, laid out as the preprocessor
    writes them: ini_raw (n_state, nz, nx*ny), bnd_raw (n_faces, n_times, face_len, n_state)."""
    _write_case_npz(path, seed)
    case = _make_case(path.stem, seed)
    rng = np.random.default_rng(seed + 100)
    nv, nz, nxy = case.initial.shape
    _, nf, nt, fl = case.boundary.shape
    ini = _positive_rho_d(rng.standard_normal((nv, nz, nxy)), 0, rng).astype(np.float32)
    bnd = _positive_rho_d(rng.standard_normal((nf, nt, fl, nv)), 3, rng).astype(np.float32)
    with np.load(path) as blob:
        members = dict(blob)
    np.savez(path, **members, ini_raw=ini, bnd_raw=bnd, initial_grid=np.array([3, 3, nz]))
    return ini, bnd


def test_raw_latent_is_the_raw_fields(tmp_path):
    from wrf_pinn.data.conditional_case import read_conditional_case
    ini, bnd = _write_raw_case_npz(tmp_path / "c0.npz", 0)
    z = read_conditional_case(tmp_path / "c0.npz", "raw").z
    np.testing.assert_array_equal(z, np.concatenate([bnd.ravel(), ini.ravel()]))
    assert read_conditional_case(tmp_path / "c0.npz").z.shape[0] < z.shape[0]   # pod default


def test_encoder_split_recovers_fields():
    """split() must hand the convs real grids: initial as (state, z, x, y), each face
    as (time*state, z, along-face), matching the preprocessor's layouts."""
    from wrf_pinn.models.conditional import RawEncoder
    nv, nz, nx, ny, nf, nt, fw = 7, 5, 4, 3, 4, 2, 6
    rng = np.random.default_rng(0)
    grid = rng.standard_normal((2, nv, nz, nx, ny)).astype(np.float32)       # per case
    faces = rng.standard_normal((2, nf, nt, nz, fw, nv)).astype(np.float32)
    ini_raw = grid.reshape(2, nv, nz, nx * ny)                                # (v, z, x*y), x slow
    bnd_raw = faces.reshape(2, nf, nt, nz * fw, nv)                           # face rows z-slow
    z = torch.from_numpy(np.concatenate([bnd_raw.reshape(2, -1), ini_raw.reshape(2, -1)], 1))
    enc = RawEncoder((nv, nz, nx, ny), (nf, nt, nz * fw, nv), out_dim=8, width=4)
    ini, bnd = enc.split(z)
    np.testing.assert_array_equal(ini.numpy(), grid)
    want = faces.transpose(0, 1, 2, 5, 3, 4).reshape(2 * nf, nt * nv, nz, fw)
    np.testing.assert_array_equal(bnd.numpy(), want)
    assert enc(z).shape == (2, 8)

    # input stats standardize every (variable, level) of both parts; old state dicts still load
    mean, std = torch.rand(nv, nz), torch.rand(nv, nz) + 0.5
    old = {k: v for k, v in enc.state_dict().items() if not k.startswith("in_")}
    enc.set_input_stats(mean, std)
    ini, bnd = enc.split(z)
    m, s = mean.numpy()[None, :, :, None, None], std.numpy()[None, :, :, None, None]
    np.testing.assert_allclose(ini.numpy(), (grid - m) / s, rtol=1e-5, atol=1e-6)
    want_std = ((faces.transpose(0, 1, 2, 5, 3, 4) - m[:, None, ..., 0]) / s[:, None, ..., 0])
    np.testing.assert_allclose(bnd.numpy(), want_std.reshape(2 * nf, nt * nv, nz, fw), rtol=1e-5, atol=1e-6)
    enc.load_state_dict(old)
    np.testing.assert_array_equal(enc.split(z)[0].numpy(), grid)


@pytest.mark.parametrize("latent", ["raw", "encoder"])
def test_raw_and_encoder_latents_train(tmp_path, latent):
    from wrf_pinn.data.conditional_case import read_conditional_case
    from wrf_pinn.models.conditional import RawEncoder
    paths = []
    for i in range(6):
        _write_raw_case_npz(tmp_path / f"c{i}.npz", i)
        paths.append(str(tmp_path / f"c{i}.npz"))
    torch.manual_seed(0)
    z_dim = read_conditional_case(paths[0], "raw").z.shape[0]
    encoder = None
    if latent == "encoder":
        with np.load(paths[0]) as b:
            encoder = RawEncoder((len(STATE_VARS), 4, 3, 3), b["bnd_raw"].shape, out_dim=8, width=4)
    model = ConditionalModel(z_dim, ConditionalModelConfig(hidden_layers=2, hidden_width=32), encoder)
    cfg = ConditionalTrainConfig(epochs=60, batch_cases=4, cases_per_pass=2, device="cpu",
                                 log_every=100, latent="raw", **_DATA_ONLY)
    before = [p.detach().clone() for p in (encoder or model).parameters()]
    hist = train_conditional(model, config=cfg, case_paths=paths)
    assert hist.total[-1] < hist.total[0]
    assert any(not torch.equal(a, p) for a, p in zip(before, (encoder or model).parameters()))


def _add_terrain_grid(path, seed: int) -> np.ndarray:
    """Replace the case's terrain with a shuffled 3 x 3 grid; returns heights (x, y)."""
    h = np.random.default_rng(seed + 200).random((3, 3)).astype(np.float32) * 300
    xs, ys = np.meshgrid(np.arange(3.0), np.arange(3.0), indexing="ij")
    rows = np.column_stack([xs.ravel(), ys.ravel(), h.ravel()]).astype(np.float32)
    with np.load(path) as blob:
        members = dict(blob)
    members["terrain"] = rows[np.random.default_rng(seed).permutation(9)]
    np.savez(path, **members)
    return h


def test_terrain_latent_and_encoder_channels(tmp_path):
    """raw_terrain z ends with the heights x slow; the encoder reads shape and mean channels."""
    from wrf_pinn.data.conditional_case import read_conditional_case
    from wrf_pinn.models.conditional import RawEncoder
    ini, bnd = _write_raw_case_npz(tmp_path / "c0.npz", 0)
    h = _add_terrain_grid(tmp_path / "c0.npz", 0)
    z = read_conditional_case(tmp_path / "c0.npz", "raw_terrain").z
    np.testing.assert_array_equal(z, np.concatenate([bnd.ravel(), ini.ravel(), h.ravel()]))
    enc = RawEncoder((len(STATE_VARS), 4, 3, 3), bnd.shape, out_dim=8, width=4, terrain=True)
    enc.set_terrain_stats(100.0, 50.0, 20.0)
    ch = enc.split_terrain(torch.from_numpy(z)[None]).numpy()[0]
    np.testing.assert_allclose(ch[0], (h - h.mean()) / 20.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ch[1], np.full((3, 3), (h.mean() - 100.0) / 50.0), rtol=1e-5)
    np.testing.assert_array_equal(enc.split(torch.from_numpy(z)[None])[0].numpy()[0], ini.reshape(len(STATE_VARS), 4, 3, 3))
    z2 = torch.from_numpy(z)[None].clone()
    z2[0, -9:] += torch.from_numpy(np.linspace(0, 200, 9, dtype=np.float32))  # a different hill
    assert not torch.equal(enc(torch.from_numpy(z)[None]), enc(z2))


def test_terrain_encoder_trains(tmp_path):
    from wrf_pinn.data.conditional_case import read_conditional_case
    from wrf_pinn.models.conditional import RawEncoder
    paths = []
    for i in range(6):
        _write_raw_case_npz(tmp_path / f"c{i}.npz", i)
        _add_terrain_grid(tmp_path / f"c{i}.npz", i)
        paths.append(str(tmp_path / f"c{i}.npz"))
    torch.manual_seed(0)
    z_dim = read_conditional_case(paths[0], "raw_terrain").z.shape[0]
    with np.load(paths[0]) as b:
        encoder = RawEncoder((len(STATE_VARS), 4, 3, 3), b["bnd_raw"].shape, out_dim=8, width=4, terrain=True)
    model = ConditionalModel(z_dim, ConditionalModelConfig(hidden_layers=2, hidden_width=32), encoder)
    cfg = ConditionalTrainConfig(epochs=60, batch_cases=4, cases_per_pass=2, device="cpu",
                                 log_every=100, latent="raw_terrain", **_DATA_ONLY)
    before = [p.detach().clone() for p in encoder.ter.parameters()]
    hist = train_conditional(model, config=cfg, case_paths=paths)
    assert hist.total[-1] < hist.total[0]
    assert any(not torch.equal(a, p) for a, p in zip(before, encoder.ter.parameters()))


def test_raw_projection_terrain(tmp_path):
    """Raw projection with terrain: same channels as the encoder, the height map changes the
    latent, it trains; without terrain the checkpoint keys stay weight and bias."""
    from wrf_pinn.data.conditional_case import read_conditional_case
    from wrf_pinn.models.conditional import RawProjection
    assert set(RawProjection(10, 4).state_dict()) == {"weight", "bias", "in_mean", "in_std"}
    paths = []
    for i in range(6):
        _write_raw_case_npz(tmp_path / f"c{i}.npz", i)
        h = _add_terrain_grid(tmp_path / f"c{i}.npz", i)
        paths.append(str(tmp_path / f"c{i}.npz"))
    z = torch.from_numpy(read_conditional_case(paths[5], "raw_terrain").z)[None]
    torch.manual_seed(0)
    proj = RawProjection(z.shape[1], 8, terrain_grid=(3, 3), width=4)
    proj.set_terrain_stats(100.0, 50.0, 20.0)
    assert proj.weight.shape[1] == z.shape[1] - 9
    ch = proj.split_terrain(z).numpy()[0]
    np.testing.assert_allclose(ch[0], (h - h.mean()) / 20.0, rtol=1e-5, atol=1e-5)
    z2 = z.clone()
    z2[0, -9:] += torch.from_numpy(np.linspace(0, 200, 9, dtype=np.float32))
    assert not torch.equal(proj(z), proj(z2))
    model = ConditionalModel(z.shape[1], ConditionalModelConfig(hidden_layers=2, hidden_width=32), proj)
    cfg = ConditionalTrainConfig(epochs=60, batch_cases=4, cases_per_pass=2, device="cpu",
                                 log_every=100, latent="raw_terrain", **_DATA_ONLY)
    before = [p.detach().clone() for p in proj.ter.parameters()]
    hist = train_conditional(model, config=cfg, case_paths=paths)
    assert hist.total[-1] < hist.total[0]
    assert any(not torch.equal(a, p) for a, p in zip(before, proj.ter.parameters()))


def test_grid_index_coordinates_converted_to_metres():
    """Cases storing x, y as grid indices: scaling x, y by the spacing (and the terrain's
    x, y with terrain_xy_scale) leaves model coordinates unchanged and gives slopes in m/m."""
    case, cfg = _geometry_fixture()
    idx = case.terrain.clone()
    idx[:, :2] /= 100.0                                     # same terrain on a 1-unit grid
    s = cfg.source_scaling
    as_index = replace(cfg, source_scaling=replace(s, x=VariableScale(scale=1.0), y=VariableScale(scale=1.0)),
                       scaling=replace(cfg.scaling, x=VariableScale(scale=1.0), y=VariableScale(scale=1.0)))
    in_metres = replace(as_index, terrain_xy_scale=100.0,
                        source_scaling=replace(as_index.source_scaling, x=VariableScale(scale=100.0),
                                               y=VariableScale(scale=100.0)),
                        scaling=replace(as_index.scaling, x=VariableScale(scale=100.0), y=VariableScale(scale=100.0)))
    raw = tc.stack_cases([replace(case, terrain=idx)], as_index)
    fixed = tc.stack_cases([replace(case, terrain=idx)], in_metres)
    want = tc.stack_cases([case], cfg)
    torch.testing.assert_close(fixed.interior, raw.interior)          # network inputs unchanged
    torch.testing.assert_close(fixed.surface_geometry, want.surface_geometry)   # slopes in m/m
    torch.testing.assert_close(raw.surface_geometry[:, 1:], 100.0 * want.surface_geometry[:, 1:])


def test_recipe_scaling_units():
    import importlib.util, sys
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("tcl", Path(__file__).parents[1] / "scripts" / "train_conditional_lcc.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["tcl"] = mod; spec.loader.exec_module(mod)
    recipe = {"coord_names": ["x", "y", "z", "t"], "coord_offset": [1440.0, 0.0, 10.0, 400800.0],
              "coord_scale": [3167.0, 3039.0, 1410.0, 393600.0],
              "state_vars": list(STATE_VARS), "state_offset": [0.0] * len(STATE_VARS),
              "state_scale": [1.0] * len(STATE_VARS)}
    sc = mod._scaling_from_recipe(recipe, 15.0, 0.025)
    assert (sc.x.offset, sc.x.scale, sc.y.scale) == (21600.0, 47505.0, 45585.0)
    assert (sc.z.offset, sc.z.scale) == (10.0, 1410.0)
    assert (sc.t.offset, sc.t.scale) == (10020.0, 9840.0)


def _positive_state(n: int, config: ConditionalModelConfig, seed: int = 0) -> torch.Tensor:
    """Normalized states with physical TKE and rho_d above their floors."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, len(STATE_VARS), generator=g, dtype=torch.float64)
    for index, prefix, lo in ((tm.TKE_INDEX, "tke", 1e-4), (tm.RHO_D_INDEX, "rho_d", 0.9)):
        physical = lo + torch.rand(n, generator=g, dtype=torch.float64)
        x[:, index] = (physical - getattr(config, f"{prefix}_offset")) / getattr(config, f"{prefix}_scale")
    return x


def test_inverse_transform_round_trips():
    """predict_change takes the initial field back through the output transform; forward again is the identity."""
    config = ConditionalModelConfig(tke_offset=0.1, tke_scale=0.5, rho_d_offset=1.0, rho_d_scale=0.1)
    x = _positive_state(64, config)
    back = tm.transform_state_output(tm.inverse_transform_state(x, config), config)
    torch.testing.assert_close(back, x, rtol=1e-9, atol=1e-9)


def test_predict_change_keeps_tke_and_rho_d_positive():
    """A large negative change, added before the transform, still leaves TKE and rho_d above their floors."""
    config = ConditionalModelConfig(tke_offset=0.1, tke_scale=0.5, rho_d_offset=1.0, rho_d_scale=0.1)
    base = tm.inverse_transform_state(_positive_state(64, config), config)
    state = tm.transform_state_output(base - 100.0, config)
    for index, prefix in ((tm.TKE_INDEX, "tke"), (tm.RHO_D_INDEX, "rho_d")):
        physical = getattr(config, f"{prefix}_offset") + getattr(config, f"{prefix}_scale") * state[:, index]
        # at the floor up to the offset/scale rounding
        assert bool((physical > 0.0).all())
        torch.testing.assert_close(physical.min(), torch.tensor(getattr(config, f"{prefix}_floor"),
                                   dtype=physical.dtype), rtol=0.0, atol=1e-9)


def test_raw_only_case_reads_raw_fields(tmp_path):
    """A case written without POD (carver --no-pod) takes initial and boundary from ini_raw, bnd_raw."""
    from wrf_pinn.data.conditional_case import read_conditional_case
    path = tmp_path / "c0.npz"
    ini, bnd = _write_raw_case_npz(path, 0)
    with np.load(path) as blob:
        members = {k: v for k, v in blob.items() if not k.startswith(("ini_m", "ini_c", "bnd_m", "bnd_c"))}
    np.savez(path, **members)
    case = read_conditional_case(path, "raw")
    np.testing.assert_array_equal(case.initial, ini)
    np.testing.assert_array_equal(case.boundary, np.moveaxis(bnd, -1, 0))
    with pytest.raises(ValueError, match="no POD"):
        read_conditional_case(path, "pod")


def _write_grid_case_npz(path, seed: int, nx=3, ny=3, nz=4, nt=3):
    """A POD-only case laid out like build_fe_cases.py + conditional_cases.py: interior is the
    initial grid at every lead (lead-major), targets are the raw normalized state there."""
    rng = np.random.default_rng(seed)
    f32 = np.float32
    nv = len(STATE_VARS)
    gx, gy, gz = (a.reshape(-1) for a in np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz),
                                                     indexing="ij"))
    xyz = np.stack([gx, gy, gz], 1).astype(f32) / 4
    times = np.arange(nt, dtype=f32) / nt
    rows = lambda t: np.column_stack([xyz, np.full(len(xyz), t, dtype=f32)])
    targets = _positive_rho_d(rng.standard_normal(((nt - 1) * len(xyz), nv)), 1, rng).astype(f32)
    faces = [xyz[gx == 0], xyz[gx == nx - 1], xyz[gy == 0], xyz[gy == ny - 1]]
    bcoords = np.stack([np.stack([np.column_stack([f, np.full(len(f), t, dtype=f32)]) for t in times])
                        for f in faces]).astype(f32)                   # (face, time, face_len, 4)
    surface = rng.random((nt, nx * ny, 5)).astype(f32)
    surface[:, :, :2] = surface[:1, :, :2]
    blob = dict(initial_coords=rows(times[0]), interior=np.concatenate([rows(t) for t in times[1:]]),
                targets=targets, times=times, boundary_coords=bcoords, surface=surface,
                terrain=np.column_stack([gx[gz == 0], gy[gz == 0], np.zeros(nx * ny)]).astype(f32),
                initial_grid=np.array([nx, ny, nz]), **_surface_members(nt, nx * ny, rng))
    for v in STATE_VARS:                                               # POD pieces the option must ignore
        blob[f"ini_mean_{v}"] = np.zeros(nx * ny, f32)
        blob[f"ini_modes_{v}"] = np.zeros((nx * ny, 1), f32)
        blob[f"ini_coeffs_{v}"] = np.zeros((nz, 1), f32)
        for f in range(4):
            blob[f"bnd_mean_{v}_{f}"] = np.zeros(len(faces[f]), f32)
            blob[f"bnd_modes_{v}_{f}"] = np.zeros((len(faces[f]), 1), f32)
            blob[f"bnd_coeffs_{v}_{f}"] = np.zeros((nt, 1), f32)
    np.savez(path, **blob)
    return blob


def test_initial_from_targets_uses_only_raw_leads(tmp_path):
    """The window restarts at its first lead: initial and boundary come from the raw targets."""
    from wrf_pinn.data.conditional_case import read_conditional_case
    path = tmp_path / "g.npz"
    blob = _write_grid_case_npz(path, 0)
    n = len(blob["initial_coords"])
    case = read_conditional_case(path, "raw", initial_from_targets=True)
    lead1 = blob["targets"][:n]                                         # (x, y slow; z fast) rows
    np.testing.assert_array_equal(case.initial, lead1.reshape(9, 4, -1).transpose(2, 1, 0))
    np.testing.assert_array_equal(case.initial_coords, blob["interior"][:n])
    np.testing.assert_array_equal(case.targets, blob["targets"][n:])
    np.testing.assert_array_equal(case.times, blob["times"][1:])
    assert case.surface.shape[0] == case.surface_fe_state.shape[0] == len(case.times)
    # every boundary value is the raw lead value at that face node and time
    lead = blob["targets"].reshape(2, n, -1)
    for f in range(4):
        for k in range(2):
            for j, p in enumerate(case.boundary_coords[f, k]):
                i = int(np.flatnonzero((np.abs(blob["initial_coords"][:, :3] - p[:3]) < 1e-6).all(1))[0])
                np.testing.assert_array_equal(case.boundary[:, f, k, j], lead[k, i])
    assert case.z.shape[0] == case.boundary.size + case.initial.size
    with pytest.raises(ValueError, match="no POD"):
        read_conditional_case(path, "pod", initial_from_targets=True)


def test_initial_from_targets_needs_grid_interior(tmp_path):
    from wrf_pinn.data.conditional_case import read_conditional_case
    path = tmp_path / "g.npz"
    blob = _write_grid_case_npz(path, 1)
    blob["interior"] = blob["interior"][::-1].copy()
    np.savez(path, **blob)
    with pytest.raises(ValueError, match="initial grid at each lead"):
        read_conditional_case(path, "raw", initial_from_targets=True)


def test_pino_lr_follows_the_pinn_schedule():
    """The PINO's AdamW lr is LR times the PINN's lr over its peak."""
    from wrf_pinn.training.coupled import LR, PinoCoupling
    pino = PinoCoupling.__new__(PinoCoupling)
    w = torch.nn.Parameter(torch.ones(3))
    pino.opt = torch.optim.AdamW([w], lr=LR)
    w.grad = torch.ones(3)
    pino.step(0.1)
    assert pino.opt.param_groups[0]["lr"] == pytest.approx(LR * 0.1)
    w.grad = torch.ones(3)
    pino.step()
    assert pino.opt.param_groups[0]["lr"] == pytest.approx(LR)
