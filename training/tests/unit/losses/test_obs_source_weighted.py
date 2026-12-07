# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from types import SimpleNamespace

import pytest
import torch
from omegaconf import DictConfig

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.training.losses import CRPS
from anemoi.training.losses import MSELoss
from anemoi.training.losses import ObsSourceWeightedLoss
from anemoi.training.losses import ObsSourceWeightedMSELoss
from anemoi.training.losses import get_loss_function
from anemoi.training.losses.variable_mapper import LossVariableMapper
from anemoi.training.utils.enums import TensorDim
from anemoi.training.utils.index_space import IndexSpace

NAMES = ["lsm", "z_500", "t_500", "u_500", "v_500", "z_850", "t_850", "u_850", "v_850", "10u"]
N2I = {n: i for i, n in enumerate(reversed(NAMES))}  # scrambled data order
NAN = float("nan")
GRID = 4


def _indices() -> IndexCollection:
    return IndexCollection(DictConfig({"forcing": ["lsm"], "diagnostic": []}), N2I)


def _loss(di: IndexCollection, **kwargs) -> ObsSourceWeightedMSELoss:
    loss = ObsSourceWeightedMSELoss(data_indices=di, **kwargs)
    loss.add_scaler(TensorDim.GRID, torch.full((GRID,), 1.0 / GRID), name="node_weights")
    return loss


def _target(di: IndexCollection, columns: dict[str, list[float]]) -> torch.Tensor:
    """DATA_FULL target (1, 1, 1, GRID, n); unspecified variables are NaN (lsm is 0)."""
    full = torch.full((1, 1, 1, GRID, len(N2I)), NAN)
    full[..., di.name_to_index["lsm"]] = 0.0
    for name, values in columns.items():
        full[0, 0, 0, :, di.name_to_index[name]] = torch.tensor(values)
    return full


# Cell 0: sonde (z, t, u, v); cell 1: aircraft (t, u, v); cells 2-3: AMV (u, v only). Level 850 only.
SOURCES_850 = {
    "z_850": [0.0, NAN, NAN, NAN],
    "t_850": [0.0, 0.0, NAN, NAN],
    "u_850": [0.0, 0.0, 0.0, 0.0],
    "v_850": [0.0, 0.0, 0.0, 0.0],
}


def _pred(di: IndexCollection, offset: float = 1.0) -> torch.Tensor:
    return torch.full((1, 1, 1, GRID, len(di.model.output.full)), offset)


def test_sources_classified_from_companion_presence() -> None:
    di = _indices()
    loss = _loss(di)
    masks = loss.source_masks(_target(di, SOURCES_850))
    col = loss.weighted_names.index("u_850")
    assert masks["sonde"][0, 0, 0, :, col].tolist() == [True, False, False, False]
    assert masks["aircraft"][0, 0, 0, :, col].tolist() == [False, True, False, False]
    assert masks["amv"][0, 0, 0, :, col].tolist() == [False, False, True, True]
    # No target at 500 hPa: nothing classified there.
    col500 = loss.weighted_names.index("u_500")
    assert not any(masks[s][..., col500].any() for s in masks)


def test_unit_weights_equal_plain_mse() -> None:
    di = _indices()
    target = _target(di, SOURCES_850)
    pred = _pred(di, 0.5)
    weighted = _loss(di, weights={"amv": 1.0, "aircraft": 1.0, "sonde": 1.0})
    plain = MSELoss(ignore_nans=True)
    plain.add_scaler(TensorDim.GRID, torch.full((GRID,), 1.0 / GRID), name="node_weights")
    expected = plain(pred, target[..., di.model_output_positions_in_data_full], squash=False)
    got = weighted(pred, target, squash=False, pred_layout=IndexSpace.MODEL_OUTPUT, target_layout=IndexSpace.DATA_FULL)
    torch.testing.assert_close(got, expected)


def test_source_weights_without_share_preservation() -> None:
    di = _indices()
    loss = _loss(di, weights={"amv": 0.25, "sonde": 3.0}, preserve_variable_share=False)
    per_var = loss(_pred(di), _target(di, SOURCES_850), squash=False)
    pos = di.model.output.name_to_position
    # Error 1 everywhere; node weight 1/4; weights sonde 3, aircraft 1, amv 0.25 x2.
    assert per_var[pos["u_850"]].item() == pytest.approx((3.0 + 1.0 + 0.25 + 0.25) / 4)
    assert per_var[pos["v_850"]].item() == pytest.approx((3.0 + 1.0 + 0.25 + 0.25) / 4)
    # t and z are not weighted by default; t_850 has two valid targets, z_850 one.
    assert per_var[pos["t_850"]].item() == pytest.approx(2.0 / 4)
    assert per_var[pos["z_850"]].item() == pytest.approx(1.0 / 4)
    assert loss.last_source_fractions == pytest.approx({"amv": 0.5, "aircraft": 0.25, "sonde": 0.25})


def test_share_preservation_keeps_variable_total_and_shifts_mix() -> None:
    di = _indices()
    target = _target(di, SOURCES_850)
    plain = _loss(di, weights={})(_pred(di), target, squash=False)
    loss = _loss(di, weights={"amv": 0.25, "sonde": 3.0}, preserve_variable_share=True)
    weighted = loss(_pred(di), target, squash=False)
    pos = di.model.output.name_to_position["u_850"]
    # Uniform error: the renormalised weights average to one, so the variable total is unchanged.
    assert weighted[pos].item() == pytest.approx(plain[pos].item())
    weights = loss.element_weights(target)[0, 0, 0, :, loss.weighted_names.index("u_850")]
    mean = (3.0 + 1.0 + 0.25 + 0.25) / 4
    torch.testing.assert_close(weights, torch.tensor([3.0, 1.0, 0.25, 0.25]) / mean)


def test_t_family_splits_sonde_and_aircraft() -> None:
    di = _indices()
    loss = _loss(di, variables=["t"], weights={"aircraft": 0.5, "sonde": 2.0}, preserve_variable_share=False)
    per_var = loss(_pred(di), _target(di, SOURCES_850), squash=False)
    pos = di.model.output.name_to_position
    assert per_var[pos["t_850"]].item() == pytest.approx((2.0 + 0.5) / 4)
    assert per_var[pos["u_850"]].item() == pytest.approx(1.0)  # winds unweighted when not listed


def test_built_by_factory_without_variable_mapper() -> None:
    di = _indices()
    config = DictConfig(
        {
            "_target_": "anemoi.training.losses.ObsSourceWeightedMSELoss",
            "scalers": ["node_weights"],
            "weights": {"amv": 0.3},
        },
    )
    scalers = {"node_weights": ((TensorDim.GRID.value,), torch.full((GRID,), 1.0 / GRID))}
    loss = get_loss_function(config, scalers=scalers, data_indices=di)
    assert isinstance(loss, ObsSourceWeightedMSELoss)
    value = loss(_pred(di), _target(di, SOURCES_850), pred_layout="model_output", target_layout="data_full")
    assert torch.isfinite(value)


def test_data_output_target_matches_data_full() -> None:
    """DASingleTraining slices targets to DATA_OUTPUT before the loss."""
    di = _indices()
    loss = _loss(di, weights={"amv": 0.25, "sonde": 3.0})
    full = _target(di, SOURCES_850)
    data_output = full[..., di.data.output.full]
    expected = loss(_pred(di), full, squash=False, target_layout="data_full")
    got = loss(_pred(di), data_output, squash=False, target_layout=IndexSpace.DATA_OUTPUT)
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(loss(_pred(di), data_output, squash=False), expected)  # layout inferred


def test_rejects_wrong_layout_and_bad_config() -> None:
    di = _indices()
    loss = _loss(di)
    with pytest.raises(ValueError, match="not supported"):
        loss(_pred(di), _target(di, SOURCES_850)[..., :5], target_layout="data_output")
    with pytest.raises(ValueError, match="unknown sources"):
        _loss(di, weights={"satob": 0.1})
    with pytest.raises(ValueError, match="no model output matches"):
        _loss(di, variables=["q"])
    no_z = IndexCollection(DictConfig({"forcing": [], "diagnostic": []}), {"t_850": 0, "u_850": 1, "v_850": 2})
    with pytest.raises(ValueError, match="z_850"):
        ObsSourceWeightedMSELoss(data_indices=no_z)


RPT_NAMES = [*NAMES, "sonde_reportype"]
RPT_N2I = {n: i for i, n in enumerate(reversed(RPT_NAMES))}


def _rpt_indices() -> IndexCollection:
    return IndexCollection(DictConfig({"forcing": ["lsm"], "diagnostic": [], "target": ["sonde_reportype"]}), RPT_N2I)


def _raw_normalizer(scale_rpt: float = 1.0) -> SimpleNamespace:
    mul = torch.ones(len(RPT_N2I))
    mul[RPT_N2I["sonde_reportype"]] = scale_rpt
    return SimpleNamespace(_norm_mul=mul, _norm_add=torch.zeros(len(RPT_N2I)))


def _rpt_target(di: IndexCollection, codes: list[float]) -> torch.Tensor:
    # Cell 0 sonde with z; cell 1 wind-only sonde (PILOT, code 3); cell 2 AMV; cell 3 no code, aircraft pattern.
    columns = {
        "z_850": [0.0, NAN, NAN, NAN],
        "t_850": [0.0, NAN, NAN, 0.0],
        "u_850": [0.0, 0.0, 0.0, 0.0],
        "v_850": [0.0, 0.0, 0.0, 0.0],
        "sonde_reportype": codes,
    }
    full = torch.full((1, 1, 1, GRID, len(RPT_N2I)), NAN)
    full[..., di.name_to_index["lsm"]] = 0.0
    for name, values in columns.items():
        full[0, 0, 0, :, di.name_to_index[name]] = torch.tensor(values)
    return full


def test_reportype_codes_override_pattern_and_fall_back() -> None:
    di = _rpt_indices()
    loss = ObsSourceWeightedMSELoss(data_indices=di, reportype_variable="sonde_reportype", normalizer=_raw_normalizer())
    masks = loss.source_masks(_rpt_target(di, [3.0, 3.0, 1.5, NAN]))
    col = loss.weighted_names.index("u_850")
    # The wind-only sonde (cell 1) stays a sonde; cell 3 has no code and falls back to the pattern.
    assert masks["sonde"][0, 0, 0, :, col].tolist() == [True, True, False, False]
    assert masks["amv"][0, 0, 0, :, col].tolist() == [False, False, True, False]
    assert masks["aircraft"][0, 0, 0, :, col].tolist() == [False, False, False, True]


def test_pattern_inference_uses_any_z_in_the_column() -> None:
    di = _indices()
    loss = _loss(di)
    target = _target(di, {"z_500": [0.0, NAN, NAN, NAN], "u_850": [0.0, 0.0, 0.0, 0.0]})
    masks = loss.source_masks(target)
    col = loss.weighted_names.index("u_850")
    # Cell 0 has z at 500 hPa only: still a sonde at 850 hPa.
    assert masks["sonde"][0, 0, 0, :, col].tolist() == [True, False, False, False]
    assert masks["amv"][0, 0, 0, :, col].tolist() == [False, True, True, True]


def test_data_output_scalers_restricted_to_model_outputs() -> None:
    di = _rpt_indices()
    assert len(di.data.output.full) == len(di.model.output.full) + 1  # the loss-only target variable
    loss = ObsSourceWeightedMSELoss(
        data_indices=di,
        reportype_variable="sonde_reportype",
        weights={"amv": 0.5},
        preserve_variable_share=False,
        normalizer=_raw_normalizer(),
    )
    loss.add_scaler(TensorDim.GRID, torch.full((GRID,), 1.0 / GRID), name="node_weights")
    out_pos = di.data.output.name_to_position
    general = torch.ones(len(di.data.output.full))
    general[out_pos["u_850"]] = 10.0
    loss.add_scaler(TensorDim.VARIABLE, general, name="general_variable")
    pred = torch.ones((1, 1, 1, GRID, len(di.model.output.full)))
    per_var = loss(pred, _rpt_target(di, [3.0, 3.0, 1.5, NAN]), squash=False)
    pos = di.model.output.name_to_position
    # u_850: weights sonde 1, sonde 1, amv 0.5, aircraft 1 -> 3.5 / 4, times the general weight 10.
    assert per_var[pos["u_850"]].item() == pytest.approx(10.0 * 3.5 / 4)
    loss.update_scaler("general_variable", 2.0 * general)
    per_var = loss(pred, _rpt_target(di, [3.0, 3.0, 1.5, NAN]), squash=False)
    assert per_var[pos["u_850"]].item() == pytest.approx(20.0 * 3.5 / 4)


def test_reportype_must_be_raw_and_present() -> None:
    di = _rpt_indices()
    with pytest.raises(ValueError, match="normaliser to 'none'"):
        ObsSourceWeightedMSELoss(data_indices=di, reportype_variable="sonde_reportype", normalizer=_raw_normalizer(0.5))
    with pytest.raises(ValueError, match="not in the data"):
        ObsSourceWeightedMSELoss(data_indices=_indices(), reportype_variable="sonde_reportype")


def test_reportype_target_in_data_output_layout() -> None:
    di = _rpt_indices()
    loss = ObsSourceWeightedMSELoss(
        data_indices=di,
        reportype_variable="sonde_reportype",
        weights={"amv": 0.5, "sonde": 2.0},
        normalizer=_raw_normalizer(),
    )
    loss.add_scaler(TensorDim.GRID, torch.full((GRID,), 1.0 / GRID), name="node_weights")
    full = _rpt_target(di, [3.0, 3.0, 1.5, NAN])
    data_output = full[..., di.data.output.full]
    pred = torch.ones((1, 1, 1, GRID, len(di.model.output.full)))
    expected = loss(pred, full, squash=False, target_layout="data_full")
    got = loss(pred, data_output, squash=False, target_layout="data_output")
    torch.testing.assert_close(got, expected)
    masks = loss.source_masks(data_output, "data_output")
    assert masks["sonde"][0, 0, 0, :, loss.weighted_names.index("u_850")].tolist() == [True, True, False, False]


# ---- ObsSourceWeightedLoss: the same source weighting around any inner loss (ensemble CRPS)


def _crps_wrapper(di: IndexCollection, **kwargs) -> ObsSourceWeightedLoss:
    """Built by the factory: wrapper outermost, the CRPS inside its variable mapper."""
    config = DictConfig(
        {
            "_target_": "anemoi.training.losses.ObsSourceWeightedLoss",
            "reportype_variable": "sonde_reportype",
            **kwargs,
            "loss_fn": {
                "_target_": "anemoi.training.losses.CRPS",
                "scalers": ["node_weights"],
                "ignore_nans": True,
                "alpha": 1.0,
            },
        },
    )
    scalers = {"node_weights": ((TensorDim.GRID.value,), torch.full((GRID,), 1.0 / GRID))}
    return get_loss_function(config, scalers=scalers, data_indices=di, normalizer=_raw_normalizer())


def _ens_pred(di: IndexCollection, offset: float = 1.0, members: int = 3) -> torch.Tensor:
    """Identical members: the CRPS is then |pred - target| at every element."""
    return torch.full((1, 1, members, GRID, len(di.model.output.full)), offset)


def test_wrapper_built_outside_the_variable_mapper() -> None:
    loss = _crps_wrapper(_rpt_indices())
    assert isinstance(loss, ObsSourceWeightedLoss)
    assert isinstance(loss.loss, LossVariableMapper)
    assert [type(leaf).__name__ for leaf in loss.iter_leaf_losses()] == ["CRPS"]


@pytest.mark.parametrize("layout", ["data_full", "data_output"])
def test_wrapper_matches_source_weighted_mse_for_identical_members(layout: str) -> None:
    """With identical members the CRPS is the absolute error, so the wrapper must apply the MSE loss's weights."""
    di = _rpt_indices()
    weights = {"amv": 0.0, "aircraft": 1.0, "sonde": 2.0}
    wrapper = _crps_wrapper(di, weights=weights, preserve_variable_share=True)
    reference = ObsSourceWeightedMSELoss(
        data_indices=di,
        reportype_variable="sonde_reportype",
        weights=weights,
        preserve_variable_share=True,
        normalizer=_raw_normalizer(),
    )
    full = _rpt_target(di, [3.0, 3.0, 1.5, NAN])  # sonde, sonde, AMV, aircraft pattern
    target = full if layout == "data_full" else full[..., di.data.output.full]
    got = wrapper(_ens_pred(di), target, squash=False, pred_layout="model_output", target_layout=layout)
    # |pred - target| = 1 on every valid element, so each variable's loss is the mean of its element weights
    w = reference.element_weights(target, layout=layout)[0, 0, 0]  # (GRID, n_weighted)
    pos = di.model.output.name_to_index
    for name in ("u_850", "v_850"):
        col = reference.weighted_names.index(name)
        assert got[pos[name]].item() == pytest.approx(w[:, col].sum().item() / GRID)
    # weights 2, 2, 0, 1 (sonde, sonde, AMV, aircraft), renormalised to mean 1 over the 4 valid cells (/1.25)
    assert w[:, reference.weighted_names.index("u_850")].tolist() == pytest.approx([1.6, 1.6, 0.0, 0.8])
    # unweighted variables are a plain CRPS (= MAE here): z_850 / t_850 observed in cells 0 / 0 and 3
    assert got[pos["z_850"]].item() == pytest.approx(1 / GRID)
    assert got[pos["t_850"]].item() == pytest.approx(2 / GRID)


def test_wrapper_masks_zero_weight_sources_in_the_target() -> None:
    """AMV targets (weight 0) reach the inner loss as NaN; element_weights are filtered like the prediction."""
    di = _rpt_indices()
    wrapper = _crps_wrapper(di, weights={"amv": 0.0}, preserve_variable_share=False)
    mapper = wrapper.loss
    seen = {}

    def spy(_module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
        seen["target"], seen["weights"] = args[1].clone(), kwargs["element_weights"].clone()

    handle = mapper.loss.register_forward_pre_hook(spy, with_kwargs=True)
    wrapper(_ens_pred(di), _rpt_target(di, [3.0, 3.0, 1.5, NAN]), pred_layout="model_output", target_layout="data_full")
    handle.remove()
    col = list(mapper.predicted_variables).index("u_850")
    u = seen["target"][0, 0, 0, :, col]
    assert torch.isfinite(u[[0, 1, 3]]).all()
    assert torch.isnan(u[2])  # the AMV cell
    assert seen["weights"].shape == seen["target"].shape
    assert seen["weights"][0, 0, 0, :, col].tolist() == [1.0, 1.0, 0.0, 1.0]


def test_crps_element_weights_scale_the_pointwise_score() -> None:
    loss = CRPS(alpha=1.0, ignore_nans=True)
    loss.add_scaler(TensorDim.GRID, torch.full((GRID,), 1.0 / GRID), name="node_weights")
    pred = torch.randn(1, 1, 3, GRID, 2)
    target = torch.randn(1, 1, 1, GRID, 2)
    weights = torch.rand(1, 1, 1, GRID, 2)
    plain = loss(pred, target, squash=False)
    weighted = loss(pred, target, squash=False, element_weights=weights)
    unit = loss(pred, target, squash=False, element_weights=torch.ones_like(weights))
    torch.testing.assert_close(unit, plain)
    pointwise = loss._kernel_crps(pred.permute(0, 1, 4, 3, 2), target.permute(0, 1, 4, 3, 2))  # (1, 1, v, grid)
    expected = (pointwise.permute(0, 1, 3, 2)[0, 0] * weights[0, 0, 0]).sum(0) / GRID
    torch.testing.assert_close(weighted, expected)


def test_wrapper_around_combined_loss() -> None:
    """The ensemble config wraps a CombinedLoss, which has no scaler of its own."""
    di = _rpt_indices()
    config = DictConfig(
        {
            "_target_": "anemoi.training.losses.ObsSourceWeightedLoss",
            "reportype_variable": "sonde_reportype",
            "weights": {"amv": 0.0, "aircraft": 1.0, "sonde": 2.0},
            "loss_fn": {
                "_target_": "anemoi.training.losses.CombinedLoss",
                "scalers": ["node_weights"],
                "ignore_nans": True,
                "losses": [
                    {"_target_": "anemoi.training.losses.CRPS", "ignore_nans": True, "alpha": 1.0},
                    {"_target_": "anemoi.training.losses.MSELoss", "ignore_nans": True},
                ],
                "loss_weights": [1.0, 0.5],
            },
        },
    )
    scalers = {"node_weights": ((TensorDim.GRID.value,), torch.full((GRID,), 1.0 / GRID))}
    loss = get_loss_function(config, scalers=scalers, data_indices=di, normalizer=_raw_normalizer())
    assert not hasattr(loss, "scaler")
    assert loss.has_scaler_for_dim(TensorDim.GRID)
    full = _rpt_target(di, [3.0, 3.0, 1.5, NAN])
    value = loss(_ens_pred(di), full, pred_layout="model_output", target_layout="data_full")
    assert torch.isfinite(value)
    data_output = full[..., di.data.output.full]
    torch.testing.assert_close(
        loss(_ens_pred(di), data_output, pred_layout="model_output", target_layout="data_output"),
        value,
    )


def test_wrapper_weights_a_functional_loss_like_the_mse_loss() -> None:
    """Around a plain MAE (deterministic pre-training) the wrapper applies the same element weights."""
    di = _rpt_indices()
    weights = {"amv": 0.0, "aircraft": 1.0, "sonde": 2.0}
    config = DictConfig(
        {
            "_target_": "anemoi.training.losses.ObsSourceWeightedLoss",
            "reportype_variable": "sonde_reportype",
            "weights": weights,
            "loss_fn": {"_target_": "anemoi.training.losses.MAELoss", "scalers": ["node_weights"], "ignore_nans": True},
        },
    )
    scalers = {"node_weights": ((TensorDim.GRID.value,), torch.full((GRID,), 1.0 / GRID))}
    wrapper = get_loss_function(config, scalers=scalers, data_indices=di, normalizer=_raw_normalizer())
    reference = ObsSourceWeightedMSELoss(
        data_indices=di, reportype_variable="sonde_reportype", weights=weights, normalizer=_raw_normalizer(),
    )
    full = _rpt_target(di, [3.0, 3.0, 1.5, NAN])
    pred = torch.ones((1, 1, 1, GRID, len(di.model.output.full)))  # |pred - target| = 1 where observed
    got = wrapper(pred, full, squash=False, pred_layout="model_output", target_layout="data_full")
    w = reference.element_weights(full)[0, 0, 0]
    pos = di.model.output.name_to_index
    col = reference.weighted_names.index("u_850")
    assert got[pos["u_850"]].item() == pytest.approx(w[:, col].sum().item() / GRID)
    assert got[pos["z_850"]].item() == pytest.approx(1 / GRID)
