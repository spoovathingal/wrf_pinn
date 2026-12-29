"""Cases must carry dry-air density; it is never rebuilt from the other fields."""

import numpy as np
import pytest

from test_train_conditional import _write_grid_case_npz
from wrf_pinn.data.conditional_case import read_conditional_case


@pytest.mark.parametrize("initial_from_targets", (False, True))
def test_case_without_density_is_rejected(tmp_path, initial_from_targets):
    path = tmp_path / "c.npz"
    blob = _write_grid_case_npz(path, 0)
    np.savez(path, **{**blob, "targets": blob["targets"][:, :7]})
    with pytest.raises(ValueError, match="must have 8 columns"):
        read_conditional_case(path, "raw", initial_from_targets)
