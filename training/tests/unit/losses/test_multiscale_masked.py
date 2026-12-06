# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Masked (normalised-convolution) smoothing, matrix chains and per-scale losses in MultiscaleLossWrapper."""

from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import DictConfig
from scipy.sparse import csr_matrix
from scipy.sparse import save_npz

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.training.losses import CRPS
from anemoi.training.losses import MSELoss
from anemoi.training.losses.loss import get_loss_function
from anemoi.training.losses.multiscale import MultiscaleLossWrapper
from anemoi.training.schemas.training import MultiScaleLossSchema
from anemoi.training.train.methods.base import _has_disallowed_variable_scaler
from anemoi.training.utils.enums import TensorDim
from anemoi.training.utils.index_space import IndexSpace

MASK_DIMS = (TensorDim.BATCH_SIZE, TensorDim.GRID, TensorDim.VARIABLE)
N_GRID = 6


def _ring_smoother(n: int) -> np.ndarray:
    """Row-normalised average of each point and its two ring neighbours."""
    s = np.zeros((n, n))
    for i in range(n):
        for j in (i - 1, i, i + 1):
            s[i, j % n] = 1.0 / 3.0
    return s


@pytest.fixture
def smoother_file(tmp_path: Path) -> Path:
    save_npz(tmp_path / "ring.npz", csr_matrix(_ring_smoother(N_GRID)))
    return tmp_path


def _mask(n_vars: int = 2, land: tuple[int, ...] = (2,)) -> torch.Tensor:
    """(batch=1, grid, vars) mask; ``land`` points masked for every variable."""
    m = torch.ones(1, N_GRID, n_vars)
    m[:, list(land), :] = 0.0
    return m


def _wrapper(smoother_dir: Path, per_scale_loss=None, masked: bool = True, n_vars: int = 2, land=(2,)):
    loss = MultiscaleLossWrapper(
        per_scale_loss=per_scale_loss if per_scale_loss is not None else MSELoss(),
        weights=[1.0, 1.0],
        multiscale_config={"loss_matrices_path": str(smoother_dir), "loss_matrices": ["ring.npz", None]},
        masked_smoothing=masked,
    )
    loss.add_scaler(tuple(int(d) for d in MASK_DIMS), _mask(n_vars, land), name="nan_mask_weights")
    return loss


def test_masked_points_do_not_affect_loss_or_receive_gradient(smoother_file: Path) -> None:
    torch.manual_seed(0)
    loss_fn = _wrapper(smoother_file)
    pred = torch.randn(1, 1, 1, N_GRID, 2, requires_grad=True)
    target = torch.randn(1, 1, 1, N_GRID, 2)

    loss = loss_fn(pred, target)
    loss.backward()
    assert torch.all(pred.grad[..., 2, :] == 0), "masked (land) outputs must get no gradient"
    assert torch.any(pred.grad[..., 3, :] != 0)

    # Changing masked values, even to NaN, must not change the loss.
    pred2 = pred.detach().clone()
    target2 = target.clone()
    pred2[..., 2, :] = 1.0e6
    target2[..., 2, :] = float("nan")
    torch.testing.assert_close(loss_fn(pred2, target2), loss.detach())


def test_plain_smoothing_leaks_masked_values(smoother_file: Path) -> None:
    """Sanity check that the test above is meaningful: without masking, land values matter."""
    torch.manual_seed(0)
    loss_fn = _wrapper(smoother_file, masked=False)
    pred = torch.randn(1, 1, 1, N_GRID, 2)
    target = torch.randn(1, 1, 1, N_GRID, 2)
    pred2 = pred.clone()
    pred2[..., 2, :] = 100.0
    assert not torch.allclose(loss_fn(pred, target), loss_fn(pred2, target))


def test_normalised_convolution_preserves_constant_ocean_field(smoother_file: Path) -> None:
    """A constant field on unmasked points stays constant there (no coastal dilution)."""
    loss_fn = _wrapper(smoother_file)
    x = torch.full((1, 1, 1, N_GRID, 2), 5.0)
    x[..., 2, :] = -50.0  # land value, e.g. an imputed constant
    mask = _mask()[:, None, None]
    smoothed = loss_fn._masked_project(x * mask, mask, loss_fn.smoothing_matrices[0])
    ocean = [0, 1, 3, 4, 5]
    torch.testing.assert_close(smoothed[..., ocean, :], torch.full_like(smoothed[..., ocean, :], 5.0))
    assert torch.all(smoothed[..., 2, :] == 0)


def test_isolated_point_with_no_unmasked_neighbours_is_zero(smoother_file: Path) -> None:
    loss_fn = _wrapper(smoother_file, land=(0, 1, 2, 3, 4, 5))
    pred = torch.randn(1, 1, 1, N_GRID, 2)
    out = loss_fn(pred, torch.randn(1, 1, 1, N_GRID, 2))
    assert torch.isfinite(out)
    torch.testing.assert_close(out, torch.tensor(0.0))


def test_masked_smoothing_requires_mask_scaler(smoother_file: Path) -> None:
    loss_fn = MultiscaleLossWrapper(
        per_scale_loss=MSELoss(),
        weights=[1.0, 1.0],
        multiscale_config={"loss_matrices_path": str(smoother_file), "loss_matrices": ["ring.npz", None]},
        masked_smoothing=True,
    )
    with pytest.raises(ValueError, match="nan_mask_weights"):
        loss_fn(torch.zeros(1, 1, 1, N_GRID, 2), torch.zeros(1, 1, 1, N_GRID, 2))


def test_broadcast_initial_mask_equals_plain_smoothing(smoother_file: Path) -> None:
    """Before the imputer runs, the mask scaler is ones of shape (1, 1, 1)."""
    torch.manual_seed(1)
    masked = _wrapper(smoother_file, per_scale_loss=CRPS())
    masked.update_scaler("nan_mask_weights", torch.ones(1, 1, 1), override=True)
    plain = _wrapper(smoother_file, per_scale_loss=CRPS(), masked=False)
    plain.update_scaler("nan_mask_weights", torch.ones(1, 1, 1), override=True)
    pred = torch.randn(1, 1, 3, N_GRID, 2)
    target = torch.randn(1, 1, 1, N_GRID, 2)
    torch.testing.assert_close(masked(pred, target), plain(pred, target))


def test_mask_aligned_to_pred_and_target_layouts(smoother_file: Path) -> None:
    """Prediction (MODEL_OUTPUT) and target (DATA_FULL) have different variables; the mask follows each."""
    # Data variables: a, f (forcing), b. Model output: a, b.
    data_indices = IndexCollection(DictConfig({"forcing": ["f"], "diagnostic": []}), {"a": 0, "f": 1, "b": 2})
    loss_fn = get_loss_function(
        DictConfig(
            {
                "_target_": "anemoi.training.losses.MultiscaleLossWrapper",
                "weights": [1.0, 1.0],
                "masked_smoothing": True,
                "multiscale_config": {"loss_matrices_path": str(smoother_file), "loss_matrices": ["ring.npz", None]},
                "per_scale_loss": {"_target_": "anemoi.training.losses.MSELoss", "scalers": ["nan_mask_weights"]},
            },
        ),
        scalers={"nan_mask_weights": (tuple(int(d) for d in MASK_DIMS), torch.ones(1, 1, 1))},
        data_indices=data_indices,
    )
    # Only variable "b" is masked at point 2 (e.g. a deep level); "a" is not masked.
    mask = torch.ones(1, N_GRID, 2)
    mask[:, 2, 1] = 0.0
    loss_fn.update_scaler("nan_mask_weights", mask)

    torch.manual_seed(2)
    pred = torch.randn(1, 1, 1, N_GRID, 2, requires_grad=True)
    target = torch.randn(1, 1, 1, N_GRID, 3)
    kwargs = {"pred_layout": IndexSpace.MODEL_OUTPUT, "target_layout": IndexSpace.DATA_FULL}
    loss_fn(pred, target, **kwargs).backward()
    assert pred.grad[..., 2, 1].abs().sum() == 0, "masked variable b at point 2 gets no gradient"
    assert pred.grad[..., 2, 0].abs().sum() > 0, "unmasked variable a at point 2 still trains"

    # Target value of b at the masked point does not matter; that of a does.
    base = loss_fn(pred.detach(), target, **kwargs)
    t_b = target.clone()
    t_b[..., 2, 2] = 1.0e3
    torch.testing.assert_close(loss_fn(pred.detach(), t_b, **kwargs), base)
    t_a = target.clone()
    t_a[..., 2, 0] = 1.0e3
    assert not torch.allclose(loss_fn(pred.detach(), t_a, **kwargs), base)


def test_last_scale_losses_are_unweighted_band_losses(smoother_file: Path) -> None:
    loss_fn = MultiscaleLossWrapper(
        per_scale_loss=MSELoss(),
        weights=[2.0, 3.0],
        multiscale_config={"loss_matrices_path": str(smoother_file), "loss_matrices": ["ring.npz", None]},
    )
    pred = torch.randn(1, 1, 1, N_GRID, 2)
    target = torch.randn(1, 1, 1, N_GRID, 2)
    total = loss_fn(pred, target)
    assert len(loss_fn.last_scale_losses) == 2
    torch.testing.assert_close(total, 2.0 * loss_fn.last_scale_losses[0] + 3.0 * loss_fn.last_scale_losses[1])


def test_matrix_chain_equals_product(tmp_path: Path) -> None:
    """fine -> coarse -> fine chain gives the same result as the product of its matrices."""
    rng = np.random.default_rng(0)
    restrict = rng.random((3, N_GRID))
    restrict /= restrict.sum(1, keepdims=True)
    prolong = rng.random((N_GRID, 3))
    prolong /= prolong.sum(1, keepdims=True)
    ring = _ring_smoother(N_GRID)
    for name, m in {"ring.npz": ring, "restrict.npz": restrict, "prolong.npz": prolong}.items():
        save_npz(tmp_path / name, csr_matrix(m))

    loss_fn = MultiscaleLossWrapper(
        per_scale_loss=MSELoss(),
        weights=[1.0, 1.0],
        multiscale_config={
            "loss_matrices_path": str(tmp_path),
            "loss_matrices": [["ring.npz", "restrict.npz", "prolong.npz"], None],
        },
    )
    x = torch.randn(1, 1, 1, N_GRID, 2)
    expected = torch.einsum("ij,btejv->bteiv", torch.tensor(prolong @ restrict @ ring).float(), x)
    torch.testing.assert_close(loss_fn._project(x, loss_fn.smoothing_matrices[0]), expected, rtol=1e-5, atol=1e-6)


def test_matrix_chain_shape_mismatch_raises(tmp_path: Path) -> None:
    save_npz(tmp_path / "restrict.npz", csr_matrix(np.full((3, N_GRID), 1.0 / N_GRID)))
    save_npz(tmp_path / "ring.npz", csr_matrix(_ring_smoother(N_GRID)))
    with pytest.raises(ValueError, match="back onto itself"):
        MultiscaleLossWrapper(
            per_scale_loss=MSELoss(),
            weights=[1.0, 1.0],
            multiscale_config={"loss_matrices_path": str(tmp_path), "loss_matrices": [["ring.npz", "restrict.npz"], None]},
        )
    with pytest.raises(ValueError, match="input nodes"):
        MultiscaleLossWrapper(
            per_scale_loss=MSELoss(),
            weights=[1.0, 1.0],
            multiscale_config={
                "loss_matrices_path": str(tmp_path),
                "loss_matrices": [["restrict.npz", "ring.npz"], None],
            },
        )


def test_schema_accepts_chain_and_masked_options() -> None:
    schema = MultiScaleLossSchema(
        **{
            "_target_": "anemoi.training.losses.MultiscaleLossWrapper",
            "weights": [1.0, 1.0, 1.0],
            "masked_smoothing": True,
            "multiscale_config": {
                "loss_matrices_path": "/tmp",
                "loss_matrices": [["a.npz", "b.npz", "c.npz", "d.npz"], "e.npz", None],
            },
            "per_scale_loss": {"_target_": "anemoi.training.losses.CRPS", "scalers": ["nan_mask_weights"]},
        },
    )
    assert schema.masked_smoothing is True
    assert schema.multiscale_config.loss_matrices[0] == ["a.npz", "b.npz", "c.npz", "d.npz"]


def test_validation_allows_nan_mask_but_not_variable_weights() -> None:
    metric = CRPS()
    metric.add_scaler(tuple(int(d) for d in MASK_DIMS), torch.ones(1, N_GRID, 2), name="nan_mask_weights")
    metric.add_scaler(int(TensorDim.GRID), torch.ones(N_GRID), name="node_weights")
    assert not _has_disallowed_variable_scaler(metric)

    metric.add_scaler(int(TensorDim.VARIABLE), torch.ones(2), name="general_variable")
    assert _has_disallowed_variable_scaler(metric)
