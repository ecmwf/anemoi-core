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
from hydra.errors import InstantiationException
from omegaconf import DictConfig
from pydantic import TypeAdapter
from pydantic import ValidationError

from anemoi.models.data import TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data.sources import TabularSource
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.training.losses import CRPS
from anemoi.training.losses import MSELoss
from anemoi.training.losses import ObsSourceWeightedLoss
from anemoi.training.losses import ObsSourceWeightedMSELoss
from anemoi.training.losses import get_loss_function
from anemoi.training.losses.variable_mapper import LossVariableMapper
from anemoi.training.schemas.training import LossSchemas
from anemoi.training.schemas.training import ObsSourceWeightedLossSchema
from anemoi.training.schemas.training import ObsSourceWeightedMSELossSchema
from anemoi.training.utils.enums import TensorDim
from anemoi.training.utils.index_space import IndexSpace

NAMES = ["lsm", "z_500", "t_500", "u_500", "v_500", "z_850", "t_850", "u_850", "v_850", "10u"]
N2I = {n: i for i, n in enumerate(reversed(NAMES))}  # scrambled data order
NAN = float("nan")
GRID = 4
GRIDDED = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)


def _indices() -> IndexCollection:
    return IndexCollection(DictConfig({"forcing": ["lsm"], "diagnostic": []}), N2I)


def _gridded(data: torch.Tensor, variables: list[str]) -> GriddedSource:
    return GriddedSource(
        name="data",
        values=data,
        variables=list(variables),
        statistics={},
        coordinates=torch.zeros(data.shape[3], 2),
        layout=GRIDDED,
    )


def _loss(di: IndexCollection, **kwargs) -> ObsSourceWeightedMSELoss:
    loss = ObsSourceWeightedMSELoss(data_indices=di, **kwargs)
    loss.add_scaler(TensorDim.GRID, torch.full((GRID,), 1.0 / GRID), name="node_weights")
    return loss


def _target_tensor(di: IndexCollection, columns: dict[str, list[float]]) -> torch.Tensor:
    """DATA_FULL target (1, 1, 1, GRID, n); unspecified variables are NaN (lsm is 0)."""
    full = torch.full((1, 1, 1, GRID, len(di.name_to_index)), NAN)
    full[..., di.name_to_index["lsm"]] = 0.0
    for name, values in columns.items():
        full[0, 0, 0, :, di.name_to_index[name]] = torch.tensor(values)
    return full


def _target(di: IndexCollection, columns: dict[str, list[float]]) -> GriddedSource:
    return _gridded(_target_tensor(di, columns), di.data_full_ordered_names)


def _data_output(di: IndexCollection, target: GriddedSource) -> GriddedSource:
    return target.select_variables(di.data_output_positions_in_data_full)


# Cell 0: sonde (z, t, u, v); cell 1: aircraft (t, u, v); cells 2-3: AMV (u, v only). Level 850 only.
SOURCES_850 = {
    "z_850": [0.0, NAN, NAN, NAN],
    "t_850": [0.0, 0.0, NAN, NAN],
    "u_850": [0.0, 0.0, 0.0, 0.0],
    "v_850": [0.0, 0.0, 0.0, 0.0],
}


def _pred(di: IndexCollection, offset: float = 1.0) -> GriddedSource:
    return _gridded(torch.full((1, 1, 1, GRID, len(di.model.output.full)), offset), di.model.output.ordered_names)


def test_sources_classified_from_companion_presence() -> None:
    di = _indices()
    loss = _loss(di)
    masks = loss.source_masks(_target_tensor(di, SOURCES_850))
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
    expected = plain(pred, target.select_variables(di.model_output_positions_in_data_full), squash=False)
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
    weights = loss.element_weights(target.values)[0, 0, 0, :, loss.weighted_names.index("u_850")]
    mean = (3.0 + 1.0 + 0.25 + 0.25) / 4
    torch.testing.assert_close(weights, torch.tensor([3.0, 1.0, 0.25, 0.25]) / mean)


def test_t_family_splits_sonde_and_aircraft() -> None:
    di = _indices()
    loss = _loss(di, variables=["t"], weights={"aircraft": 0.5, "sonde": 2.0}, preserve_variable_share=False)
    per_var = loss(_pred(di), _target(di, SOURCES_850), squash=False)
    pos = di.model.output.name_to_position
    assert per_var[pos["t_850"]].item() == pytest.approx((2.0 + 0.5) / 4)
    assert per_var[pos["u_850"]].item() == pytest.approx(1.0)  # winds unweighted when not listed


def test_ensemble_prediction_broadcasts_target_weights() -> None:
    di = _indices()
    loss = _loss(di, weights={"amv": 0.25, "sonde": 3.0}, preserve_variable_share=False)
    pred = _gridded(torch.ones((1, 1, 3, GRID, len(di.model.output.full))), di.model.output.ordered_names)
    per_var = loss(pred, _target(di, SOURCES_850), squash=False)
    assert per_var[di.model.output.name_to_position["u_850"]].item() == pytest.approx((3.0 + 1.0 + 0.5) / 4)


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


def test_normalizer_reaches_loss_inside_combined_loss() -> None:
    di = _rpt_indices()
    config = DictConfig(
        {
            "_target_": "anemoi.training.losses.combined.CombinedLoss",
            "losses": [
                {
                    "_target_": "anemoi.training.losses.ObsSourceWeightedMSELoss",
                    "scalers": [],
                    "reportype_variable": "sonde_reportype",
                },
            ],
        },
    )
    # Hydra wraps the loss's ValueError raised while instantiating the CombinedLoss children.
    with pytest.raises(InstantiationException, match="must keep its raw codes"):
        get_loss_function(config, scalers={}, data_indices=di, normalizer=_normalizer("mean-std"))
    loss = get_loss_function(config, scalers={}, data_indices=di, normalizer=_normalizer("none"))
    assert isinstance(loss.losses[0], ObsSourceWeightedMSELoss)


def test_data_output_target_matches_data_full() -> None:
    di = _indices()
    loss = _loss(di, weights={"amv": 0.25, "sonde": 3.0})
    full = _target(di, SOURCES_850)
    data_output = _data_output(di, full)
    expected = loss(_pred(di), full, squash=False, target_layout="data_full")
    got = loss(_pred(di), data_output, squash=False, target_layout=IndexSpace.DATA_OUTPUT)
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(loss(_pred(di), data_output, squash=False), expected)  # layout inferred


def test_rejects_wrong_layout_and_bad_config() -> None:
    di = _indices()
    loss = _loss(di)
    with pytest.raises(ValueError, match="not supported"):
        loss(_pred(di), _target(di, SOURCES_850).select_variables(list(range(5))), target_layout="data_output")
    with pytest.raises(ValueError, match="unknown sources"):
        _loss(di, weights={"satob": 0.1})
    with pytest.raises(ValueError, match="no model output matches"):
        _loss(di, variables=["q"])
    with pytest.raises(ValueError, match="exactly one source"):
        _loss(di, sources={"sonde": {"requires": ["z"]}, "aircraft": {"requires": ["t"]}})
    with pytest.raises(ValueError, match="one source each"):
        _loss(di, sources={"sonde": {"reportype_codes": [2.0], "requires": ["z"]}, "amv": {"reportype_codes": [2.0]}})
    no_z = IndexCollection(DictConfig({"forcing": [], "diagnostic": []}), {"t_850": 0, "u_850": 1, "v_850": 2})
    with pytest.raises(ValueError, match="z_850"):
        ObsSourceWeightedMSELoss(data_indices=no_z)


def test_custom_sources_follow_configured_priority() -> None:
    """A two-source split on ``t`` alone: no ``z`` companions are needed."""
    names = ["t_850", "u_850", "v_850"]
    di = IndexCollection(DictConfig({"forcing": [], "diagnostic": []}), {n: i for i, n in enumerate(names)})
    loss = _loss(
        di,
        sources={"insitu": {"weight": 2.0, "requires": ["t"]}, "satellite": {"weight": 0.5}},
        preserve_variable_share=False,
    )
    target = torch.full((1, 1, 1, GRID, 3), NAN)
    target[0, 0, 0, :, 0] = torch.tensor([0.0, 0.0, NAN, NAN])  # t_850
    target[0, 0, 0, :, 1:] = 0.0  # u_850, v_850 everywhere
    masks = loss.source_masks(target)
    col = loss.weighted_names.index("u_850")
    assert masks["insitu"][0, 0, 0, :, col].tolist() == [True, True, False, False]
    assert masks["satellite"][0, 0, 0, :, col].tolist() == [False, False, True, True]
    per_var = loss(_gridded(torch.ones(1, 1, 1, GRID, 3), names), _gridded(target, names), squash=False)
    assert per_var[1].item() == pytest.approx((2.0 + 2.0 + 0.5 + 0.5) / 4)
    assert loss.last_source_fractions == pytest.approx({"insitu": 0.5, "satellite": 0.5})


def test_column_scope_reads_any_level_of_the_column() -> None:
    di = _indices()
    loss = _loss(di)
    target = _target_tensor(di, {"z_500": [0.0, NAN, NAN, NAN], "u_850": [0.0, 0.0, 0.0, 0.0]})
    masks = loss.source_masks(target)
    col = loss.weighted_names.index("u_850")
    # Cell 0 has z at 500 hPa only: still a sonde at 850 hPa.
    assert masks["sonde"][0, 0, 0, :, col].tolist() == [True, False, False, False]
    assert masks["amv"][0, 0, 0, :, col].tolist() == [False, True, True, True]
    # With a level scope the sonde needs z at 850 hPa itself.
    level = _loss(
        di,
        sources={
            "sonde": {"requires": ["z"], "requires_scope": "level"},
            "aircraft": {"requires": ["t"]},
            "amv": {},
        },
    )
    assert not level.source_masks(target)["sonde"][..., col].any()


def _tabular(samples: list[torch.Tensor], variables: list[str]) -> TabularSource:
    return TabularSource(
        name="obs",
        values=samples,
        variables=list(variables),
        statistics={},
        coordinates=[torch.zeros(sample.shape[0], 2) for sample in samples],
        layout=TensorLayout(grid=0, variables=1),
        boundaries=[(slice(0, sample.shape[0]),) for sample in samples],
        timedeltas=[torch.zeros(sample.shape[0]) for sample in samples],
    )


def test_tabular_target_normalises_shares_over_all_samples() -> None:
    di = _indices()
    loss = ObsSourceWeightedMSELoss(data_indices=di, weights={"amv": 0.25, "sonde": 3.0})
    full = _target_tensor(di, SOURCES_850)[0, 0, 0]  # (GRID, n): sonde, aircraft, amv, amv
    targets = _tabular([full[:1], full[1:]], di.data_full_ordered_names)
    preds = _tabular(
        [torch.ones(1, len(di.model.output.full)), torch.ones(3, len(di.model.output.full))],
        di.model.output.ordered_names,
    )
    per_var = loss(preds, targets, squash=False)
    mean = (3.0 + 1.0 + 0.25 + 0.25) / 4
    # Tabular losses average over the observations of each sample, then over the samples.
    expected = (3.0 / mean + (1.0 + 0.25 + 0.25) / mean / 3) / 2
    assert per_var[di.model.output.name_to_position["u_850"]].item() == pytest.approx(expected)
    assert loss.last_source_fractions == pytest.approx({"amv": 0.5, "aircraft": 0.25, "sonde": 0.25})


RPT_NAMES = [*NAMES, "sonde_reportype"]
RPT_N2I = {n: i for i, n in enumerate(reversed(RPT_NAMES))}


def _rpt_indices() -> IndexCollection:
    return IndexCollection(DictConfig({"forcing": ["lsm"], "diagnostic": [], "target": ["sonde_reportype"]}), RPT_N2I)


def _normalizer(rpt_method: str = "none") -> SimpleNamespace:
    return SimpleNamespace(methods={"sonde_reportype": rpt_method}, default="mean-std")


def _rpt_target(di: IndexCollection, codes: list[float]) -> GriddedSource:
    # Cell 0 sonde with z; cell 1 wind-only sonde (PILOT, code 3); cell 2 AMV; cell 3 no code, aircraft pattern.
    columns = {
        "z_850": [0.0, NAN, NAN, NAN],
        "t_850": [0.0, NAN, NAN, 0.0],
        "u_850": [0.0, 0.0, 0.0, 0.0],
        "v_850": [0.0, 0.0, 0.0, 0.0],
        "sonde_reportype": codes,
    }
    return _target(di, columns)


def test_reportype_codes_override_pattern_and_fall_back() -> None:
    di = _rpt_indices()
    loss = ObsSourceWeightedMSELoss(data_indices=di, reportype_variable="sonde_reportype", normalizer=_normalizer())
    masks = loss.source_masks(_rpt_target(di, [3.0, 3.0, 1.5, NAN]).values)
    col = loss.weighted_names.index("u_850")
    # The wind-only sonde (cell 1) stays a sonde; cell 3 has no code and falls back to the pattern.
    assert masks["sonde"][0, 0, 0, :, col].tolist() == [True, True, False, False]
    assert masks["amv"][0, 0, 0, :, col].tolist() == [False, False, True, False]
    assert masks["aircraft"][0, 0, 0, :, col].tolist() == [False, False, False, True]


def test_variable_scalers_apply_to_model_outputs() -> None:
    di = _rpt_indices()
    assert len(di.data.output.full) == len(di.model.output.full) + 1  # the loss-only target variable
    loss = _loss(
        di,
        reportype_variable="sonde_reportype",
        weights={"amv": 0.5},
        preserve_variable_share=False,
        normalizer=_normalizer(),
    )
    pos = di.model.output.name_to_position
    general = torch.ones(len(di.model.output.full))
    general[pos["u_850"]] = 10.0
    loss.add_scaler(TensorDim.VARIABLE, general, name="general_variable")
    pred = _gridded(torch.ones((1, 1, 1, GRID, len(di.model.output.full))), di.model.output.ordered_names)
    per_var = loss(pred, _rpt_target(di, [3.0, 3.0, 1.5, NAN]), squash=False)
    # u_850: weights sonde 1, sonde 1, amv 0.5, aircraft 1 -> 3.5 / 4, times the general weight 10.
    assert per_var[pos["u_850"]].item() == pytest.approx(10.0 * 3.5 / 4)


def test_reportype_must_be_raw_and_present() -> None:
    di = _rpt_indices()
    with pytest.raises(ValueError, match="normaliser to 'none'"):
        ObsSourceWeightedMSELoss(
            data_indices=di,
            reportype_variable="sonde_reportype",
            normalizer=_normalizer("mean-std"),
        )
    with pytest.raises(ValueError, match="not in the data"):
        ObsSourceWeightedMSELoss(data_indices=_indices(), reportype_variable="sonde_reportype")


def test_reportype_target_in_data_output_layout() -> None:
    di = _rpt_indices()
    loss = _loss(
        di,
        reportype_variable="sonde_reportype",
        weights={"amv": 0.5, "sonde": 2.0},
        normalizer=_normalizer(),
    )
    full = _rpt_target(di, [3.0, 3.0, 1.5, NAN])
    data_output = _data_output(di, full)
    pred = _gridded(torch.ones((1, 1, 1, GRID, len(di.model.output.full))), di.model.output.ordered_names)
    expected = loss(pred, full, squash=False, target_layout="data_full")
    got = loss(pred, data_output, squash=False, target_layout="data_output")
    torch.testing.assert_close(got, expected)
    masks = loss.source_masks(data_output.values, "data_output")
    assert masks["sonde"][0, 0, 0, :, loss.weighted_names.index("u_850")].tolist() == [True, True, False, False]


def test_schema_validates_sources() -> None:
    adapter = TypeAdapter(LossSchemas)
    config = {
        "_target_": "anemoi.training.losses.ObsSourceWeightedMSELoss",
        "scalers": ["node_weights"],
        "sources": {
            "sonde": {"weight": 2.0, "reportype_codes": [2.5, 3.0], "requires": ["z"], "requires_scope": "column"},
            "amv": {"weight": 0.3, "reportype_codes": [1.0, 1.5]},
        },
    }
    assert isinstance(adapter.validate_python(config), ObsSourceWeightedMSELossSchema)
    with pytest.raises(ValidationError, match="Exactly one source"):
        adapter.validate_python({**config, "sources": {"sonde": {"requires": ["z"]}}})
    with pytest.raises(ValidationError, match="unknown sources"):
        adapter.validate_python({**config, "weights": {"aircraft": 1.0}})
    defaults = adapter.validate_python({"_target_": config["_target_"], "scalers": [], "weights": {"amv": 0.3}})
    assert defaults.ignore_nans is True


# ---- ObsSourceWeightedLoss: the same source weighting around any inner loss (ensemble CRPS)

NODE_WEIGHTS = {"node_weights": ((TensorDim.GRID.value,), torch.full((GRID,), 1.0 / GRID))}


def _wrapper(di: IndexCollection, loss_fn: dict, **kwargs) -> ObsSourceWeightedLoss:
    """Built by the factory: wrapper outermost, the inner loss inside its variable mapper."""
    config = DictConfig(
        {
            "_target_": "anemoi.training.losses.ObsSourceWeightedLoss",
            "reportype_variable": "sonde_reportype",
            **kwargs,
            "loss_fn": loss_fn,
        },
    )
    return get_loss_function(config, scalers=NODE_WEIGHTS, data_indices=di, normalizer=_normalizer())


CRPS_CONFIG = {
    "_target_": "anemoi.training.losses.CRPS",
    "scalers": ["node_weights"],
    "ignore_nans": True,
    "alpha": 1.0,
}


def _ens_pred(di: IndexCollection, offset: float = 1.0, members: int = 3) -> GriddedSource:
    """Identical members: the CRPS is then |pred - target| at every element."""
    data = torch.full((1, 1, members, GRID, len(di.model.output.full)), offset)
    return _gridded(data, di.model.output.ordered_names)


def test_wrapper_built_outside_the_variable_mapper() -> None:
    loss = _wrapper(_rpt_indices(), CRPS_CONFIG)
    assert isinstance(loss, ObsSourceWeightedLoss)
    assert isinstance(loss.loss, LossVariableMapper)
    assert [type(leaf).__name__ for leaf in loss.iter_leaf_losses()] == ["CRPS"]


@pytest.mark.parametrize("layout", ["data_full", "data_output"])
def test_wrapper_matches_source_weighted_mse_for_identical_members(layout: str) -> None:
    """With identical members the CRPS is the absolute error, so the wrapper must apply the MSE loss's weights."""
    di = _rpt_indices()
    weights = {"amv": 0.0, "aircraft": 1.0, "sonde": 2.0}
    wrapper = _wrapper(di, CRPS_CONFIG, weights=weights, preserve_variable_share=True)
    reference = ObsSourceWeightedMSELoss(
        data_indices=di,
        reportype_variable="sonde_reportype",
        weights=weights,
        preserve_variable_share=True,
        normalizer=_normalizer(),
    )
    full = _rpt_target(di, [3.0, 3.0, 1.5, NAN])  # sonde, sonde, AMV, aircraft pattern
    target = full if layout == "data_full" else _data_output(di, full)
    got = wrapper(_ens_pred(di), target, squash=False, pred_layout="model_output", target_layout=layout)
    # |pred - target| = 1 on every valid element, so each variable's loss is the mean of its element weights
    w = reference.element_weights(target.values, layout=layout)[0, 0, 0]  # (GRID, n_weighted)
    pos = di.model.output.name_to_position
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
    wrapper = _wrapper(di, CRPS_CONFIG, weights={"amv": 0.0}, preserve_variable_share=False)
    mapper = wrapper.loss
    seen = {}

    def spy(_module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
        seen["target"], seen["weights"] = args[1].values.clone(), kwargs["element_weights"].clone()

    handle = mapper.loss.register_forward_pre_hook(spy, with_kwargs=True)
    full = _rpt_target(di, [3.0, 3.0, 1.5, NAN])
    wrapper(_ens_pred(di), full, pred_layout="model_output", target_layout="data_full")
    handle.remove()
    col = list(mapper.predicted_variables).index("u_850")
    u = seen["target"][0, 0, 0, :, col]
    assert torch.isfinite(u[[0, 1, 3]]).all()
    assert torch.isnan(u[2])  # the AMV cell
    assert seen["weights"].shape == seen["target"].shape
    assert seen["weights"][0, 0, 0, :, col].tolist() == [1.0, 1.0, 0.0, 1.0]
    assert not torch.isnan(full.values[0, 0, 0, 2, di.name_to_index["u_850"]])  # the caller's target is untouched


def test_crps_element_weights_scale_the_pointwise_score() -> None:
    loss = CRPS(alpha=1.0, ignore_nans=True)
    loss.add_scaler(TensorDim.GRID, torch.full((GRID,), 1.0 / GRID), name="node_weights")
    names = ["a", "b"]
    pred = _gridded(torch.randn(1, 1, 3, GRID, 2), names)
    target = _gridded(torch.randn(1, 1, 1, GRID, 2), names)
    weights = torch.rand(1, 1, 1, GRID, 2)
    plain = loss(pred, target, squash=False)
    weighted = loss(pred, target, squash=False, element_weights=weights)
    unit = loss(pred, target, squash=False, element_weights=torch.ones_like(weights))
    torch.testing.assert_close(unit, plain)
    pointwise = loss._kernel_crps(pred.values.permute(0, 1, 4, 3, 2), target.values.permute(0, 1, 4, 3, 2))
    expected = (pointwise.permute(0, 1, 3, 2)[0, 0] * weights[0, 0, 0]).sum(0) / GRID
    torch.testing.assert_close(weighted, expected)


@pytest.mark.parametrize("tabular", [False, True])
def test_wrapper_around_mse_equals_source_weighted_mse(tabular: bool) -> None:
    """The functional losses honour the element weights, so wrapping MSE reproduces ObsSourceWeightedMSELoss."""
    di = _rpt_indices()
    weights = {"amv": 0.5, "aircraft": 1.0, "sonde": 2.0}
    # no node weights: they are per grid cell, which a tabular target does not have
    mse = {"_target_": "anemoi.training.losses.MSELoss", "scalers": [], "ignore_nans": True}
    wrapper = _wrapper(di, mse, weights=weights)
    # the reference without the wrapper, built through the factory for the same scalers
    reference = get_loss_function(
        DictConfig(
            {
                "_target_": "anemoi.training.losses.ObsSourceWeightedMSELoss",
                "scalers": [],
                "reportype_variable": "sonde_reportype",
                "weights": weights,
            },
        ),
        scalers=NODE_WEIGHTS,
        data_indices=di,
        normalizer=_normalizer(),
    )
    full = _rpt_target(di, [3.0, 3.0, 1.5, NAN])
    pred = _pred(di)
    if tabular:
        rows = full.values[0, 0, 0]
        full = _tabular([rows[:1], rows[1:]], di.data_full_ordered_names)
        width = len(di.model.output.full)
        pred = _tabular([torch.ones(1, width), torch.ones(3, width)], di.model.output.ordered_names)
    kwargs = {"squash": False, "pred_layout": "model_output", "target_layout": "data_full"}
    torch.testing.assert_close(wrapper(pred, full, **kwargs), reference(pred, full, **kwargs))


def test_wrapper_around_combined_loss() -> None:
    """The ensemble config wraps a CombinedLoss, which has no scaler of its own."""
    di = _rpt_indices()
    combined = {
        "_target_": "anemoi.training.losses.combined.CombinedLoss",
        "scalers": ["node_weights"],
        "losses": [
            {"_target_": "anemoi.training.losses.CRPS", "ignore_nans": True, "alpha": 1.0},
            {"_target_": "anemoi.training.losses.MSELoss", "ignore_nans": True},
        ],
        "loss_weights": [1.0, 0.5],
    }
    loss = _wrapper(di, combined, weights={"amv": 0.0, "aircraft": 1.0, "sonde": 2.0})
    assert not hasattr(loss, "scaler")
    full = _rpt_target(di, [3.0, 3.0, 1.5, NAN])
    value = loss(_ens_pred(di), full, pred_layout="model_output", target_layout="data_full")
    assert torch.isfinite(value)
    torch.testing.assert_close(
        loss(_ens_pred(di), _data_output(di, full), pred_layout="model_output", target_layout="data_output"),
        value,
    )


def test_wrapper_needs_nan_aware_inner_losses() -> None:
    with pytest.raises(InstantiationException, match=r"ignore_nans on its inner losses \['CRPS'\]"):
        _wrapper(_rpt_indices(), {**CRPS_CONFIG, "ignore_nans": False})


def test_schema_validates_the_wrapper() -> None:
    adapter = TypeAdapter(LossSchemas)
    config = {
        "_target_": "anemoi.training.losses.ObsSourceWeightedLoss",
        "reportype_variable": "sonde_reportype",
        "weights": {"amv": 0.0},
        "loss_fn": {
            "_target_": "anemoi.training.losses.combined.CombinedLoss",
            "scalers": ["node_weights"],
            "losses": [{"_target_": "anemoi.training.losses.CRPS", "ignore_nans": True, "alpha": 1.0}],
        },
    }
    assert isinstance(adapter.validate_python(config), ObsSourceWeightedLossSchema)
    with pytest.raises(ValidationError, match="unknown sources"):
        adapter.validate_python({**config, "weights": {"pilot": 1.0}})
