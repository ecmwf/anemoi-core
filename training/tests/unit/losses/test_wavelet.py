# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from collections.abc import Callable
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any
from typing import Literal

import pytest
import torch
from omegaconf import OmegaConf
from pydantic import TypeAdapter
from pydantic import ValidationError
from torch_geometric.data import HeteroData

from anemoi.models.data.sources import GriddedSource
from anemoi.training.losses import DTCWT2DLoss
from anemoi.training.losses.loss import get_loss_function
from anemoi.training.losses.wavelet import DTCWT_LAYOUT
from anemoi.training.schemas.training import DTCWT2DLossSchema
from anemoi.training.schemas.training import ImplementedLossesUsingBaseLossSchema
from anemoi.training.schemas.training import LossSchemas
from anemoi.training.utils.enums import TensorDim

pytest.importorskip("pytorch_wavelets")


@pytest.fixture(autouse=True, scope="module")
def single_thread() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def isolated_compile_cache() -> Iterator[None]:
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _data(
    shape: tuple[int, int] = (8, 10),
    batch: int = 1,
    time: int = 1,
    ensemble: int = 1,
    variables: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(29)
    dims = (batch, time, ensemble, shape[0] * shape[1], variables)
    return torch.randn(dims, generator=generator), torch.randn(dims, generator=generator)


def _view(data: torch.Tensor) -> GriddedSource:
    return GriddedSource(
        name="data",
        values=data,
        variables=[f"v{i}" for i in range(data.shape[-1])],
        statistics={},
        coordinates=torch.zeros(data.shape[-2], 2),
        layout=DTCWT_LAYOUT,
    )


def _score(loss: DTCWT2DLoss, pred: torch.Tensor, target: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    return loss(_view(pred), _view(target), **kwargs)


def test_public_dtcwt_2d_name_and_factory_target() -> None:
    from anemoi.training import losses

    target = "anemoi.training.losses.DTCWT2DLoss"
    config = {"_target_": target, "grid_shape": [8, 10], "J": 2}
    validated = TypeAdapter(LossSchemas).validate_python(config)
    assert isinstance(validated, DTCWT2DLossSchema)
    assert validated.target_ == target
    assert ImplementedLossesUsingBaseLossSchema.dtcwt_2d.value == target
    assert losses.DTCWT2DLoss is DTCWT2DLoss
    assert "DTCWT2DLoss" in losses.__all__
    loss = get_loss_function(OmegaConf.create(config))
    assert isinstance(loss, DTCWT2DLoss)
    assert loss.name == "dtcwt_2d"


def test_combined_transform_detaches_target_without_changing_prediction_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pred, target = _data(variables=1)
    combined_pred = pred.clone().requires_grad_()
    separate_pred = pred.clone().requires_grad_()
    combined_loss = DTCWT2DLoss([8, 10], J=2, transform_prediction_and_target_separately=False)
    separate_loss = DTCWT2DLoss([8, 10], J=2, transform_prediction_and_target_separately=True)
    original_score_pyramid = combined_loss._score_pyramid

    def check_detached_target(
        pred_pyramid: Any,
        target_pyramid: Any,
        coefficient_validity: Any,
        valid_grid: torch.Tensor | None,
    ) -> torch.Tensor:
        assert not target_pyramid.lowpass.requires_grad
        assert all(not level.requires_grad for level in target_pyramid.highpasses)
        return original_score_pyramid(pred_pyramid, target_pyramid, coefficient_validity, valid_grid)

    monkeypatch.setattr(combined_loss, "_score_pyramid", check_detached_target)
    combined_score = _score(combined_loss, combined_pred, target, squash=False)
    separate_score = _score(separate_loss, separate_pred, target, squash=False)
    combined_gradient = torch.autograd.grad(combined_score.sum(), combined_pred)[0]
    separate_gradient = torch.autograd.grad(separate_score.sum(), separate_pred)[0]

    torch.testing.assert_close(combined_score, separate_score)
    torch.testing.assert_close(combined_gradient, separate_gradient)


def test_variable_selection_precedes_transform_and_preserves_weighted_gradients() -> None:
    pred, target = _data(batch=2, time=2, ensemble=2, variables=4)
    pred.requires_grad_()
    loss = DTCWT2DLoss([8, 10], J=2)
    loss.add_scaler(TensorDim.VARIABLE, torch.tensor([1.0, 2.0, 3.0, 4.0]), name="variable")
    loss.add_scaler(TensorDim.TIME, torch.tensor([0.25, 0.75]), name="time")
    selected_variables = torch.tensor([3, 1])
    expected_scores = _score(loss, pred, target, squash=False)[..., selected_variables]
    expected = expected_scores.mean()
    transformed_fields = []

    def record_transform(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        transformed_fields.append(inputs[0].shape[0])

    with loss.wavelet_transform.register_forward_pre_hook(record_transform):
        actual = _score(loss, pred, target, scaler_indices=(..., selected_variables))

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, pred)[0], torch.autograd.grad(expected, pred)[0])
    n_fields = pred.shape[0] * pred.shape[1] * pred.shape[2] * selected_variables.numel()
    assert transformed_fields == [2 * n_fields]


def test_batch_selection_preserves_scaler_alignment() -> None:
    pred, target = _data(batch=3, time=2)
    pred.requires_grad_()
    loss = DTCWT2DLoss([8, 10], J=2)
    loss.add_scaler(
        (TensorDim.BATCH_SIZE, TensorDim.VARIABLE), torch.arange(1, 7).reshape(3, 2).float(), name="batch_variable"
    )
    selected_batches = torch.tensor([2, 0])
    scores = loss._scale_scores(loss._compute_fields(pred, target), None)
    expected = loss.reduce(scores.index_select(0, selected_batches), layout=DTCWT_LAYOUT)
    actual = _score(loss, pred, target, scaler_indices=(selected_batches,))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, pred)[0], torch.autograd.grad(expected, pred)[0])
    assert loss.scaler.tensors["batch_variable"][1].shape == (3, 2)


def test_field_gathering_and_fp32_casting_are_chunk_local(monkeypatch: pytest.MonkeyPatch) -> None:
    pred, target = _data((10, 9), batch=2, time=2, ensemble=2, variables=3)
    pred = pred.bfloat16().transpose(-1, -2).contiguous().transpose(-1, -2).requires_grad_()
    target = target[:, :, :1].bfloat16()
    loss = DTCWT2DLoss([7, 9], J=2, subgrid=(5, 68), transform_field_chunk_size=5)
    chunk_inputs = loss._chunk_inputs
    chunk_sizes = []

    def record(
        values: torch.Tensor,
        indices: tuple[torch.Tensor, ...],
        projection_matrix: torch.Tensor | None,
    ) -> torch.Tensor:
        assert values.dtype == torch.bfloat16
        assert values.shape[3] == 63
        result = chunk_inputs(values, indices, projection_matrix)
        assert result.dtype == torch.float32
        assert result.shape[1:] == (1, 7, 9)
        chunk_sizes.append(result.shape[0])
        return result

    monkeypatch.setattr(loss, "_chunk_inputs", record)
    actual = _score(loss, pred, target)
    expected = _score(DTCWT2DLoss([7, 9], J=2), pred[:, :, :, 5:68].float(), target[:, :, :, 5:68].float())
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, pred)[0], torch.autograd.grad(expected, pred)[0])
    assert chunk_sizes == [5, 5, 5, 5, 5, 5, 5, 5, 4, 4]


def test_ignore_nans_masks_affected_coefficients_and_preserves_gradients() -> None:
    pred, target = _data(variables=1)
    ordinary_loss = DTCWT2DLoss([8, 10], J=2)
    nan_aware_loss = DTCWT2DLoss([8, 10], J=2, ignore_nans=True)
    torch.testing.assert_close(_score(nan_aware_loss, pred, target), _score(ordinary_loss, pred, target))

    missing_location = (0, 0, 0, 35, 0)
    pred[missing_location] = float("nan")
    pred.requires_grad_()
    score = _score(nan_aware_loss, pred, target)
    assert torch.isfinite(score)
    pred_gradient = torch.autograd.grad(score, pred)[0]
    assert torch.isfinite(pred_gradient).all()
    assert pred_gradient[missing_location] == 0


def test_ignore_nans_masks_target_and_all_missing_fields() -> None:
    pred, target = _data(variables=1)
    target[..., 0, :] = float("nan")
    loss = DTCWT2DLoss([8, 10], J=2, ignore_nans=True)
    assert torch.isfinite(_score(loss, pred, target))
    all_missing_score = _score(loss, torch.full_like(pred, float("nan")), torch.full_like(target, float("nan")))
    torch.testing.assert_close(all_missing_score, torch.zeros_like(all_missing_score))


def test_pooled_nan_handling_uses_fractional_support_and_preserves_gradients() -> None:
    complete_pred, complete_target = _data(variables=1)
    pooled_loss = DTCWT2DLoss([8, 10], J=2, nan_handling="pooled")
    ordinary_loss = DTCWT2DLoss([8, 10], J=2)
    torch.testing.assert_close(
        _score(pooled_loss, complete_pred, complete_target),
        _score(ordinary_loss, complete_pred, complete_target),
    )

    pred, target = _data(variables=1)
    pred[0, 0, 0, 0, 0] = 0.0
    missing_location = (0, 0, 0, 35, 0)
    pred[missing_location] = float("nan")
    pred.requires_grad_()

    loss = DTCWT2DLoss([8, 10], J=2, nan_handling="pooled")
    assert loss.ignore_nans
    assert loss.nan_handling == "pooled"

    field_indices = tuple(torch.tensor([0]) for _ in range(4))
    pred_chunk, _, valid_grid = loss._chunk_inputs_with_validity(pred, target, field_indices, None)
    assert valid_grid[0, 0, 0, 0]
    assert not valid_grid[0, 0, 3, 5]

    pyramid = loss.wavelet_transform(pred_chunk)
    support = loss._pooled_coefficient_support(valid_grid, pyramid)
    assert any(torch.any((level > 0) & (level < 1)) for level in (*support.highpasses, support.lowpass))

    score = _score(loss, pred, target)
    assert torch.isfinite(score)
    gradient = torch.autograd.grad(score, pred)[0]
    assert torch.isfinite(gradient).all()
    assert gradient[missing_location] == 0


@pytest.mark.parametrize("field", ["pred", "target"])
def test_ignore_nans_does_not_mask_infinities(field: str) -> None:
    pred, target = _data()
    (pred if field == "pred" else target)[..., 1, 0] = float("inf")
    loss = DTCWT2DLoss([8, 10], J=2, ignore_nans=True)
    assert not torch.isfinite(_score(loss, pred, target))


def test_nan_inputs_propagate_without_nan_handling() -> None:
    pred, target = _data()
    pred[..., 1, 0] = float("nan")
    loss = DTCWT2DLoss([8, 10], J=2)
    assert not torch.isfinite(_score(loss, pred, target))


def test_subgrid_matches_explicitly_sliced_input() -> None:
    pred, target = _data((9, 10), time=2, ensemble=2, variables=3)
    loss = DTCWT2DLoss([8, 10], J=2, subgrid=(5, 85))
    reference = DTCWT2DLoss([8, 10], J=2)
    expected = _score(reference, pred[:, :, :, 5:85], target[:, :, :, 5:85], squash=False)
    actual = _score(loss, pred, target, squash=False)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("subgrid", [None, (5, 84), (5, 86)])
def test_selected_grid_size_must_match_grid_shape_without_projection(
    subgrid: tuple[int, int | None] | None,
) -> None:
    pred, target = _data((9, 10))
    loss = DTCWT2DLoss([8, 10], J=2, subgrid=subgrid)
    with pytest.raises(ValueError, match="Selected input grid size") as error:
        _score(loss, pred, target)
    assert f"({pred[:, :, :, loss.subgrid].shape[3]})" in str(error.value)
    assert "(80) for grid_shape=(8, 10)" in str(error.value)


@pytest.mark.parametrize("value", [0.0, 1.0, 1e-5])
def test_identical_and_zero_fields_have_stable_gradients(value: float) -> None:
    pred = torch.full((1, 1, 1, 80, 1), value, requires_grad=True)
    target = pred.detach().clone()
    loss = DTCWT2DLoss([8, 10], J=2)
    out = _score(loss, pred, target)
    assert torch.isfinite(out) and out >= -1e-6
    assert torch.isfinite(torch.autograd.grad(out, pred)[0]).all()
    assert out < 1e-5


def test_anemoi_compile_configuration_selects_the_scoring_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    from anemoi.models.utils.compile import mark_for_compilation

    calls = []

    def compile_kernel(kernel: Callable[..., torch.Tensor], **options: Any) -> Callable[..., torch.Tensor]:
        calls.append((kernel, options))
        return kernel

    monkeypatch.setattr("anemoi.models.utils.compile._meets_library_versions_for_compile", lambda: True)
    monkeypatch.setattr(torch, "compile", compile_kernel)
    model = torch.nn.Module()
    loss = DTCWT2DLoss([8, 10], J=2)
    model.add_module("loss", loss)
    config = OmegaConf.create(
        [{"module": "anemoi.training.losses.DTCWT2DLoss", "options": {"fullgraph": True, "dynamic": False}}],
    )
    mark_for_compilation(model, config)
    assert calls == [(loss._score_pyramid, {"fullgraph": True, "dynamic": False})]


@pytest.mark.parametrize(
    "options",
    [
        {"grid_shape": [1, 8]},
        {"J": 0},
        {"eps": 0},
        {"scale_weights": [1, -1]},
        {"subgrid": (5, 2)},
        {"transform_field_chunk_size": 0},
    ],
)
def test_invalid_configuration_is_rejected_by_schema(options: dict[str, Any]) -> None:
    config = {"_target_": "anemoi.training.losses.DTCWT2DLoss", "grid_shape": [8, 10], "J": 2, **options}
    with pytest.raises(ValidationError):
        TypeAdapter(LossSchemas).validate_python(config)


@pytest.mark.parametrize(
    ("grid_shape", "max_levels", "recommended_levels"),
    [((8, 10), 3, 1), ((9, 11), 4, 1), ((192, 256), 8, 4)],
)
def test_schema_limits_wavelet_levels_to_grid_shape(
    grid_shape: tuple[int, int],
    max_levels: int,
    recommended_levels: int,
) -> None:
    config = {"_target_": "anemoi.training.losses.DTCWT2DLoss", "grid_shape": grid_shape, "J": max_levels}
    assert max_levels == TypeAdapter(LossSchemas).validate_python(config).J
    with pytest.raises(ValidationError, match=f"J must not exceed {max_levels}") as error:
        TypeAdapter(LossSchemas).validate_python({**config, "J": max_levels + 1})
    assert f"The recommended default is J={recommended_levels}" in str(error.value)


def test_scale_weight_count_matches_wavelet_levels() -> None:
    with pytest.raises(ValueError, match="one weight per wavelet level"):
        DTCWT2DLoss([8, 10], J=2, scale_weights=[1])


@pytest.mark.parametrize(
    "dimension",
    [
        TensorDim.GRID,
        (TensorDim.TIME, TensorDim.GRID),
        (TensorDim.BATCH_SIZE, TensorDim.ENSEMBLE_DIM, TensorDim.GRID, TensorDim.VARIABLE),
    ],
)
def test_area_scalers_are_rejected_on_add_and_update(dimension: str | tuple[str, ...]) -> None:
    loss = DTCWT2DLoss([8, 10], J=2)
    with pytest.raises(ValueError, match=r"Scaler 'area'.*does not support area weights"):
        loss.add_scaler(dimension, torch.ones(80), name="area")

    with pytest.raises(ValueError, match=r"Scaler 'area'.*does not support area weights"):
        get_loss_function(
            OmegaConf.create(
                {
                    "_target_": "anemoi.training.losses.DTCWT2DLoss",
                    "grid_shape": [8, 10],
                    "J": 2,
                    "scalers": ["area"],
                },
            ),
            {"area": (dimension, torch.ones(80))},
        )

    loss.scaler.add_scaler(dimension=TensorDim.GRID, scaler=torch.ones(80), name="legacy_area")
    with pytest.raises(ValueError, match=r"Scaler 'legacy_area'.*does not support area weights"):
        loss.update_scaler("legacy_area", torch.ones(80))
    with pytest.raises(ValueError, match=r"Scaler 'legacy_area'.*does not support area weights"):
        _score(loss, *_data(), without_scalers=["legacy_area"])

    with pytest.raises(TypeError, match="target_grid_weights"):
        DTCWT2DLoss([8, 10], J=2, target_grid_weights=[1.0] * 80)
    with pytest.raises(ValidationError, match="target_grid_weights"):
        TypeAdapter(LossSchemas).validate_python(
            {
                "_target_": "anemoi.training.losses.DTCWT2DLoss",
                "grid_shape": [8, 10],
                "target_grid_weights": [1.0] * 80,
            },
        )


@pytest.mark.parametrize(
    ("name", "hint"),
    [
        ("spatial_weights", "Remove 'spatial_weights' from this loss's configured scalers list."),
        (None, "Remove this scaler from the loss configuration."),
    ],
)
def test_grid_scaler_errors_include_removal_guidance(name: str | None, hint: str) -> None:
    loss = DTCWT2DLoss([8, 10], J=2)
    with pytest.raises(ValueError, match="does not support area weights") as error:
        loss.add_scaler(TensorDim.GRID, torch.ones(80), name=name)
    assert hint in str(error.value)


@pytest.mark.parametrize(
    ("dimension", "message"),
    [
        (4, "TensorDim names"),
        ("bogus", "TensorDim names"),
        ((TensorDim.TIME, TensorDim.VARIABLE), "incompatible"),
    ],
)
def test_invalid_scaler_dimensions_include_name(dimension: str | tuple[str, ...], message: str) -> None:
    loss = DTCWT2DLoss([8, 10], J=2)
    with pytest.raises(ValueError, match=rf"Scaler 'invalid'.*{message}"):
        loss.add_scaler(dimension, torch.ones(2), name="invalid")


def _projection_matrix() -> torch.Tensor:
    """Return a known constant-preserving 13-source to 48-target interpolation."""
    matrix = torch.zeros(48, 13)
    rows = torch.arange(48)
    matrix[rows, rows % 13] = 0.25
    matrix[rows, (rows + 4) % 13] = 0.75
    return matrix


def _projection_graph(matrix: torch.Tensor) -> tuple[HeteroData, dict[str, Any]]:
    """Encode a small dense reference matrix as weighted source-to-target edges."""
    graph = HeteroData()
    graph["source"].num_nodes = matrix.shape[1]
    graph["wavelet_grid"].num_nodes = matrix.shape[0]
    rows, columns = matrix.nonzero(as_tuple=True)
    graph["source", "to", "wavelet_grid"].edge_index = torch.stack((columns, rows))
    graph["source", "to", "wavelet_grid"].weight = matrix[rows, columns]
    return graph, {
        "edges_name": ("source", "to", "wavelet_grid"),
        "edge_weight_attribute": "weight",
    }


@pytest.mark.parametrize("nan_handling", [None, "strict", "pooled"])
def test_variable_selection_precedes_projection(
    nan_handling: Literal["strict", "pooled"] | None,
) -> None:
    graph, config = _projection_graph(_projection_matrix())
    pred, target = _data((1, 13), batch=2, time=2, ensemble=2, variables=4)
    target = target[:, :, :1]
    if nan_handling is not None:
        target[..., 3, 0] = float("nan")
    pred.requires_grad_()
    loss = DTCWT2DLoss(
        [6, 8],
        J=2,
        projection_config=config,
        graph_data=graph,
        nan_handling=nan_handling,
        transform_field_chunk_size=3,
    )
    weights = torch.arange(1, 17).reshape(2, 2, 4).float()
    loss.add_scaler((TensorDim.BATCH_SIZE, TensorDim.TIME, TensorDim.VARIABLE), weights, name="batch_time_variable")
    loss.add_scaler(TensorDim.VARIABLE, torch.tensor([0.5]), name="shared")
    selected_variables = torch.tensor([3, 0, 3])
    expected = _score(loss, pred, target, squash=False)[selected_variables].mean()
    projected_fields = []

    def record_projection(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        projected_fields.append(inputs[0].shape[0])

    with loss.projector.register_forward_pre_hook(record_projection):
        actual = _score(loss, pred, target, scaler_indices=(..., selected_variables))

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, pred)[0], torch.autograd.grad(expected, pred)[0])
    n_fields = pred.shape[0] * pred.shape[1] * pred.shape[2] * selected_variables.numel()
    assert sum(projected_fields) == (2 if nan_handling is None else 3) * n_fields
    assert max(projected_fields) <= 3
    torch.testing.assert_close(loss.scaler.tensors["batch_time_variable"][1], weights)


def test_projection_uses_the_selected_subgrid_source_nodes() -> None:
    graph, config = _projection_graph(_projection_matrix())
    pred, target = _data((1, 17), variables=1)
    pred.requires_grad_()
    options = {"grid_shape": [6, 8], "J": 2, "projection_config": config, "graph_data": graph}
    validated = TypeAdapter(LossSchemas).validate_python(
        {
            "_target_": "anemoi.training.losses.DTCWT2DLoss",
            "grid_shape": [6, 8],
            "J": 2,
            "subgrid": [2, 15],
            "projection_config": config,
        },
    )
    assert validated.subgrid == (2, 15)
    subgrid_loss = DTCWT2DLoss(**options, subgrid=(2, 15))
    reference_loss = DTCWT2DLoss(**options)

    actual = _score(subgrid_loss, pred, target, squash=False)
    expected = _score(reference_loss, pred[:, :, :, 2:15], target[:, :, :, 2:15], squash=False)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), pred, retain_graph=True)[0],
        torch.autograd.grad(expected.sum(), pred)[0],
    )

    with pytest.raises(ValueError, match="selected input grid size"):
        _score(DTCWT2DLoss(**options, subgrid=(2, 14)), pred, target, squash=False)


@pytest.mark.parametrize("nan_handling", ["strict", "pooled"])
def test_projection_nan_handling_propagates_source_validity(nan_handling: str) -> None:
    matrix = _projection_matrix()
    graph, config = _projection_graph(matrix)
    pred, target = _data((1, 13), variables=1)
    pred[..., 0, 0] = float("nan")
    pred.requires_grad_()
    loss = DTCWT2DLoss(
        [6, 8],
        J=2,
        projection_config=config,
        graph_data=graph,
        nan_handling=nan_handling,
        transform_field_chunk_size=2,
    )

    score = _score(loss, pred, target, squash=False)
    assert torch.isfinite(score).all()
    pred_gradient = torch.autograd.grad(score.sum(), pred)[0]
    assert torch.isfinite(pred_gradient).all()
    assert pred_gradient[..., 0, 0].eq(0).all()


@pytest.mark.parametrize("permuted", [False, True])
@pytest.mark.parametrize("row_normalize", [False, True])
def test_projection_identity_and_permutation_preserve_target_order(permuted: bool, row_normalize: bool) -> None:
    matrix = torch.eye(48)
    if permuted:
        matrix = matrix.flip(0)
    graph, config = _projection_graph(matrix)
    loss = DTCWT2DLoss(
        [6, 8],
        J=2,
        projection_config={**config, "row_normalize": row_normalize},
        graph_data=graph,
    )
    pred, target = _data((6, 8))
    pred.requires_grad_()
    actual = _score(loss, pred, target)
    expected = _score(
        DTCWT2DLoss([6, 8], J=2),
        pred.flip(3) if permuted else pred,
        target.flip(3) if permuted else target,
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, pred)[0], torch.autograd.grad(expected, pred)[0])


def test_projection_knn_target_builder_schema_and_factory() -> None:
    graph = HeteroData()
    graph["source"].x = torch.deg2rad(torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]))
    graph["source"].num_nodes = 4
    config = {
        "_target_": "anemoi.training.losses.DTCWT2DLoss",
        "grid_shape": [2, 3],
        "J": 1,
        "projection_config": {
            "target_node_name": "wavelet_grid",
            "num_nearest_neighbours": 2,
            "sigma": 0.02,
            "node_builder": {
                "_target_": "anemoi.graphs.nodes.LatLonNodes",
                "latitudes": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                "longitudes": [0.25, 0.5, 0.75, 0.25, 0.5, 0.75],
            },
        },
    }
    validated = TypeAdapter(LossSchemas).validate_python(config)
    loss = get_loss_function(
        OmegaConf.create(validated.model_dump(by_alias=True)),
        graph_data=graph,
        data_node_name="source",
    )
    pred, target = _data((1, 4), variables=1)
    assert torch.isfinite(_score(loss, pred, target))


def test_projection_gathering_and_projection_stay_chunk_local(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, config = _projection_graph(_projection_matrix())
    loss = DTCWT2DLoss(
        [6, 8],
        J=2,
        projection_config=config,
        graph_data=graph,
        transform_field_chunk_size=5,
    )
    pred, target = (t.bfloat16() for t in _data((1, 13), batch=2, time=2, ensemble=2, variables=3))
    project = loss.projector.forward
    gather = loss._flat_fields
    chunks = []

    def checked_gather(values: torch.Tensor, indices: tuple[torch.Tensor, ...]) -> torch.Tensor:
        assert indices[0].numel() <= 5
        fields = gather(values, indices)
        assert fields.shape == (indices[0].numel(), values.shape[3])
        assert fields.dtype == torch.float32
        return fields

    def checked_project(fields: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
        assert fields.shape[0] <= 5
        assert fields.shape[1:] == (13, 1)
        assert fields.dtype == matrix.dtype == torch.float32
        assert matrix.layout == torch.sparse_csr
        chunks.append(fields.shape[0])
        return project(fields, matrix)

    def no_dense(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Projection must not densify its sparse matrix")

    monkeypatch.setattr(loss.projector, "forward", checked_project)
    monkeypatch.setattr(loss, "_flat_fields", checked_gather)
    monkeypatch.setattr(torch.Tensor, "to_dense", no_dense)
    assert torch.isfinite(_score(loss, pred, target))
    assert chunks == [5, 5] * 4 + [4, 4]


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("negative", "finite and nonnegative"),
        ("empty_row", "positive support"),
        ("destination_shape", "destination point count"),
        ("unnormalized", "rows summing to one"),
    ],
)
def test_projection_invalid_matrices(kind: str, message: str) -> None:
    matrix = _projection_matrix()
    options = {}
    if kind == "negative":
        matrix = -matrix
    elif kind == "empty_row":
        matrix[0] = 0
    elif kind == "destination_shape":
        matrix = matrix[:-1]
    elif kind == "unnormalized":
        matrix = 2 * matrix
        options["row_normalize"] = False
    graph, config = _projection_graph(matrix)
    with pytest.raises(ValueError, match=message):
        DTCWT2DLoss([6, 8], J=2, projection_config={**config, **options}, graph_data=graph)


@pytest.mark.parametrize(
    "options",
    [
        {"projection_config": {}},
        {"projection_config": {"num_nearest_neighbours": 0, "sigma": 1, "grid": "O16"}},
        {"projection_config": {"num_nearest_neighbours": 1, "sigma": 0, "grid": "O16"}},
    ],
)
def test_projection_schema_rejects_invalid_options(options: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(LossSchemas).validate_python(
            {"_target_": "anemoi.training.losses.DTCWT2DLoss", "grid_shape": [6, 8], **options},
        )


def test_nan_handling_options_are_accepted_by_constructor_and_factory() -> None:
    strict_config = {
        "_target_": "anemoi.training.losses.DTCWT2DLoss",
        "grid_shape": [6, 8],
        "ignore_nans": True,
    }
    assert DTCWT2DLoss([6, 8], ignore_nans=True).ignore_nans
    validated = TypeAdapter(LossSchemas).validate_python(strict_config)
    assert isinstance(validated, DTCWT2DLossSchema)
    assert validated.ignore_nans

    pooled_config = {
        "_target_": "anemoi.training.losses.DTCWT2DLoss",
        "grid_shape": [6, 8],
        "nan_handling": "pooled",
    }
    validated = TypeAdapter(LossSchemas).validate_python(pooled_config)
    assert isinstance(validated, DTCWT2DLossSchema)
    assert validated.nan_handling == "pooled"

    loss = get_loss_function(OmegaConf.create(pooled_config))
    assert isinstance(loss, DTCWT2DLoss)
    assert loss.ignore_nans
    assert loss.nan_handling == "pooled"

    with pytest.raises(ValidationError):
        TypeAdapter(LossSchemas).validate_python({**pooled_config, "nan_handling": "fractional"})


def _distributed_projection_worker(
    rank: int,
    rendezvous: str,
    variables: int,
    nonfinite: bool,
    selected_variables: tuple[int, ...] | None,
) -> None:
    """Compare sharded projection scoring, including nonfinite inputs on one rank."""
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=f"file://{rendezvous}",
        timeout=timedelta(seconds=60),
    )
    try:
        matrix = _projection_matrix()
        graph, config = _projection_graph(matrix)
        loss = DTCWT2DLoss(
            [6, 8],
            J=2,
            projection_config=config,
            graph_data=graph,
            transform_field_chunk_size=1,
        )
        loss.add_scaler(TensorDim.VARIABLE, torch.arange(1, variables + 1).float(), name="variable")
        pred, target = _data((1, 13), variables=variables, ensemble=2)
        sizes = [5, 8]
        start = sum(sizes[:rank])
        shard_slice = slice(start, start + sizes[rank])
        local_pred = pred[:, :, :, shard_slice].clone().requires_grad_()
        local_target = target[:, :, :, shard_slice].clone()
        if nonfinite and rank == 0:
            local_target[..., 0, -1] = float("nan")
        kwargs = {
            "grid_shard_slice": shard_slice,
            "grid_shard_sizes": sizes,
            "group": torch.distributed.group.WORLD,
            "scaler_indices": None if selected_variables is None else (..., selected_variables),
        }
        if nonfinite:
            actual = _score(loss, local_pred, local_target, **kwargs)
            assert not torch.isfinite(actual).all()
            torch.distributed.barrier()
        else:
            full_pred = pred.clone().requires_grad_()
            full_scores = _score(loss, full_pred, target, squash=False)
            expected = (
                full_scores.mean() if selected_variables is None else full_scores[list(selected_variables)].mean()
            )
            expected.backward()
            transformed_fields = []

            def record_transform(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                transformed_fields.append(inputs[0].shape[0])

            with loss.wavelet_transform.register_forward_pre_hook(record_transform):
                actual = _score(loss, local_pred, local_target, **kwargs)

            field_count = torch.tensor(sum(transformed_fields))
            torch.distributed.all_reduce(field_count)
            selected_count = variables if selected_variables is None else len(selected_variables)
            assert field_count.item() == 2 * pred.shape[0] * pred.shape[1] * pred.shape[2] * selected_count
            torch.testing.assert_close(actual, expected)
            actual.backward()
            torch.testing.assert_close(local_pred.grad, full_pred.grad[:, :, :, shard_slice], atol=2e-6, rtol=2e-5)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo is unavailable")
@pytest.mark.parametrize(
    ("variables", "nonfinite", "selected_variables"),
    [(3, False, None), (1, True, None), (3, False, (2, 0, 2)), (3, False, (2,))],
)
def test_projection_multiprocess_unequal_grids_with_nonfinite_inputs(
    tmp_path: Path,
    variables: int,
    nonfinite: bool,
    selected_variables: tuple[int, ...] | None,
) -> None:
    torch.multiprocessing.spawn(
        _distributed_projection_worker,
        args=(str(tmp_path / "projection-rendezvous"), variables, nonfinite, selected_variables),
        nprocs=2,
        join=True,
    )
