# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import numpy as np
import pytest
import torch
from omegaconf import DictConfig
from pydantic import TypeAdapter

from anemoi.models.data import TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data.sources import TabularSource
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.preprocessing.normalizer import InputNormalizer
from anemoi.training.losses import CombinedLoss
from anemoi.training.losses import TargetIdentityLoss
from anemoi.training.losses import get_loss_function
from anemoi.training.losses.utils import check_loss_tree_variable_units
from anemoi.training.schemas.training import LossSchemas
from anemoi.training.schemas.training import TargetIdentityLossSchema
from anemoi.training.utils.enums import TensorDim
from anemoi.training.utils.index_space import IndexSpace

NAMES = ["lsm", "z_500", "t_500", "u_500", "era_z_500", "era_t_500"]
N2I = {n: i for i, n in enumerate(reversed(NAMES))}  # scrambled data order
GRIDDED = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)
# mean-std statistics: z -> (z - 50000) / 10000, t -> (t - 250) / 10, u -> u / 12.5
MEAN = {"z_500": 50000.0, "t_500": 250.0, "u_500": 0.0}
STDEV = {"z_500": 10000.0, "t_500": 10.0, "u_500": 12.5}


def _indices() -> IndexCollection:
    return IndexCollection(
        DictConfig({"forcing": ["lsm"], "diagnostic": [], "target": ["era_z_500", "era_t_500"]}),
        N2I,
    )


def _normalizer(**methods: list[str]) -> InputNormalizer:
    return InputNormalizer(
        config=DictConfig({"default": "mean-std", "none": ["lsm", "era_z_500", "era_t_500"], **methods}),
    )


def _statistics(names: list[str]) -> dict[str, np.ndarray]:
    return {
        "mean": np.array([MEAN.get(n, 0.0) for n in names]),
        "stdev": np.array([STDEV.get(n, 1.0) for n in names]),
    }


def _gridded(values: torch.Tensor, names: list[str]) -> GriddedSource:
    return GriddedSource(
        name="data",
        values=values,
        variables=list(names),
        statistics=_statistics(names),
        coordinates=torch.zeros(values.shape[3], 2),
        layout=GRIDDED,
    )


def _loss(di: IndexCollection, norm: InputNormalizer | None = None, **kwargs) -> TargetIdentityLoss:
    pairs = [{"target": "era_z_500", "model": "z_500", "weight": 2.0}, {"target": "era_t_500", "model": "t_500"}]
    defaults = {"pairs": pairs}
    defaults.update(kwargs)
    loss = TargetIdentityLoss(data_indices=di, normalizer=norm or _normalizer(), **defaults)
    loss.add_scaler(TensorDim.GRID, torch.full((4,), 0.25), name="node_weights")
    return loss


def _sources(
    di: IndexCollection,
    z_phys: torch.Tensor,
    t_phys: torch.Tensor,
    dz: float,
    dt: float,
) -> tuple[GriddedSource, GriddedSource]:
    """Prediction = truth + offset (normalised units); target holds the physical truth (DATA_FULL)."""
    grid = z_phys.shape[0]
    full = torch.zeros(1, 1, 1, grid, len(N2I))
    for name, phys in (("z_500", z_phys), ("t_500", t_phys)):
        full[..., di.name_to_index[name]] = (phys - MEAN[name]) / STDEV[name]
    full[..., di.name_to_index["era_z_500"]] = z_phys
    full[..., di.name_to_index["era_t_500"]] = t_phys
    pred = full[..., di.model_output_positions_in_data_full].clone()
    pos = di.model.output.name_to_position
    pred[..., pos["z_500"]] += dz
    pred[..., pos["t_500"]] += dt
    return _gridded(pred, di.model.output.ordered_names), _gridded(full, di.data_full_ordered_names)


def test_residual_is_in_model_normalised_units_and_weighted() -> None:
    di = _indices()
    loss = _loss(di)
    z = torch.tensor([50000.0, 55000.0, 56000.0, 58000.0])
    t = torch.tensor([250.0, 255.0, 260.0, 265.0])
    pred, full = _sources(di, z, t, dz=0.3, dt=-0.5)
    value = loss(pred, full, pred_layout=IndexSpace.MODEL_OUTPUT, target_layout=IndexSpace.DATA_FULL)
    # sonde reduction with unit-sum node weights: mean squared normalised offset per pair, weighted 2 and 1
    torch.testing.assert_close(value, torch.tensor(2.0 * 0.3**2 + 1.0 * 0.5**2), rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(loss.last_pair_bias, torch.tensor([0.3, -0.5]), rtol=1e-4, atol=1e-6)
    assert loss.last_pair_counts.tolist() == [4, 4]


def test_sigma_mode_uses_physical_units() -> None:
    di = _indices()
    pairs = [
        {"target": "era_z_500", "model": "z_500", "sigma": 100.0},
        {"target": "era_t_500", "model": "t_500", "sigma": 1.0},
    ]
    loss = _loss(di, pairs=pairs)
    # dz = 0.01 normalised = 100 physical = 1 sigma; dt = 0.2 normalised = 2 K = 2 sigma
    pred, full = _sources(di, torch.full((4,), 55000.0), torch.full((4,), 250.0), dz=0.01, dt=0.2)
    value = loss(pred, full, target_layout="data_full")
    torch.testing.assert_close(value, torch.tensor(1.0 + 4.0), rtol=1e-3, atol=1e-4)


def test_model_normalisation_follows_the_normaliser() -> None:
    """A min-max model variable: the target is normalised with min-max too."""
    di = _indices()
    loss = _loss(di, _normalizer(**{"min-max": ["z_500"]}))
    z = torch.tensor([50000.0, 55000.0, 56000.0, 58000.0])
    pred, full = _sources(di, z, torch.full((4,), 250.0), dz=0.0, dt=0.0)
    stats = {**full.statistics, "minimum": np.full(len(N2I), 40000.0), "maximum": np.full(len(N2I), 60000.0)}
    full = full.clone(statistics=stats)
    pos = di.model.output.name_to_position
    pred.values[..., pos["z_500"]] = ((z - 40000.0) / 20000.0).view(1, 1, 1, -1)  # exact in min-max units
    torch.testing.assert_close(
        loss(pred, full, target_layout="data_full", squash=False)[pos["z_500"]],
        torch.tensor(0.0),
    )


def test_masking_sonde_vs_per_obs() -> None:
    di = _indices()
    pred, full = _sources(di, torch.full((4,), 55000.0), torch.full((4,), 250.0), dz=0.2, dt=0.0)
    full.values[..., 1:, di.name_to_index["era_z_500"]] = float("nan")  # only node 0 observed
    sonde = _loss(di)(pred, full, target_layout="data_full")
    per_obs = _loss(di, reduction="per_obs")(pred, full, target_layout="data_full")
    torch.testing.assert_close(sonde, torch.tensor(2.0 * 0.2**2 * 0.25), rtol=1e-4, atol=1e-7)  # one of four nodes
    torch.testing.assert_close(per_obs, torch.tensor(2.0 * 0.2**2), rtol=1e-4, atol=1e-7)


def test_layouts_gradients_and_squash_false() -> None:
    di = _indices()
    loss = _loss(di, huber_delta=1.0)
    pred, full = _sources(di, torch.full((4,), 55000.0), torch.full((4,), 250.0), dz=0.1, dt=3.0)
    out = full.select_variables(di.data_output_positions_in_data_full)
    pred.values.requires_grad_(True)
    v_full = loss(pred, full, target_layout="data_full")
    v_out = loss(pred, out, target_layout="data_output")
    torch.testing.assert_close(v_full, v_out)
    torch.testing.assert_close(v_full, torch.tensor(2.0 * 0.1**2 + (2 * 1.0 * 3.0 - 1.0)), rtol=1e-4, atol=1e-6)
    v_full.backward()
    grad = pred.values.grad
    pos = di.model.output.name_to_position
    assert grad[..., pos["z_500"]].abs().sum() > 0 and grad[..., pos["t_500"]].abs().sum() > 0
    assert grad[..., pos["u_500"]].abs().sum() == 0
    vec = loss(pred.clone(values=pred.values.detach()), full, target_layout="data_full", squash=False)
    assert vec.shape == (len(pos),) and vec[pos["u_500"]] == 0
    torch.testing.assert_close(vec.sum(), v_full.detach())


def test_all_nan_targets_give_zero_finite_loss() -> None:
    di = _indices()
    loss = _loss(di, reduction="per_obs")
    pred, full = _sources(di, torch.full((4,), 55000.0), torch.full((4,), 250.0), dz=0.1, dt=0.1)
    full.values[..., di.name_to_index["era_z_500"]] = float("nan")
    full.values[..., di.name_to_index["era_t_500"]] = float("nan")
    pred.values.requires_grad_(True)
    value = loss(pred, full, target_layout="data_full")
    assert value.item() == 0.0
    value.backward()
    assert torch.isfinite(pred.values.grad).all()


def test_tabular_target_per_obs() -> None:
    """Tabular samples are scored separately and averaged."""
    di = _indices()
    loss = TargetIdentityLoss(
        data_indices=di,
        normalizer=_normalizer(),
        reduction="per_obs",
        pairs=[{"target": "era_t_500", "model": "t_500"}],
    )
    layout = TensorLayout(grid=0, variables=1)
    pred_g, full_g = _sources(di, torch.full((4,), 55000.0), torch.full((4,), 250.0), dz=0.0, dt=0.5)
    preds = [pred_g.values[0, 0, 0, :1], pred_g.values[0, 0, 0, 1:]]
    fulls = [full_g.values[0, 0, 0, :1], full_g.values[0, 0, 0, 1:]]

    def tabular(samples: list[torch.Tensor], names: list[str]) -> TabularSource:
        return TabularSource(
            name="obs",
            values=samples,
            variables=list(names),
            statistics=_statistics(names),
            coordinates=[torch.zeros(s.shape[0], 2) for s in samples],
            layout=layout,
            boundaries=[(slice(0, s.shape[0]),) for s in samples],
            timedeltas=[torch.zeros(s.shape[0]) for s in samples],
        )

    value = loss(tabular(preds, di.model.output.ordered_names), tabular(fulls, di.data_full_ordered_names))
    torch.testing.assert_close(value, torch.tensor(0.25), rtol=1e-4, atol=1e-6)


def test_construction_errors_and_factory() -> None:
    di = _indices()
    with pytest.raises(ValueError, match="model output"):
        _loss(di, pairs=[{"target": "era_z_500", "model": "z_999"}])
    with pytest.raises(ValueError, match=r"data\.output"):
        _loss(di, pairs=[{"target": "nope", "model": "z_500"}])
    with pytest.raises(ValueError, match="physical units"):
        _loss(di, InputNormalizer(config=DictConfig({"default": "mean-std", "none": ["lsm", "era_t_500"]})))
    with pytest.raises(ValueError, match="normaliser"):
        TargetIdentityLoss(data_indices=di, normalizer=None, pairs=[{"target": "era_z_500", "model": "z_500"}])
    with pytest.raises(ValueError, match="sigma"):
        _loss(
            di,
            pairs=[{"target": "era_z_500", "model": "z_500", "sigma": 1.0}, {"target": "era_t_500", "model": "t_500"}],
        )
    cfg = DictConfig(
        {
            "_target_": "anemoi.training.losses.CombinedLoss",
            "losses": [
                {"_target_": "anemoi.training.losses.MSELoss", "scalers": [], "ignore_nans": True},
                {
                    "_target_": "anemoi.training.losses.TargetIdentityLoss",
                    "scalers": [],
                    "pairs": [{"target": "era_z_500", "model": "z_500"}],
                },
            ],
            "loss_weights": [1.0, 0.5],
        },
    )
    loss = get_loss_function(cfg, scalers={}, data_indices=di, normalizer=_normalizer())
    assert isinstance(loss, CombinedLoss) and isinstance(loss.losses[1], TargetIdentityLoss)
    assert not hasattr(loss.losses[1], "predicted_variables")
    check_loss_tree_variable_units(loss, None)
    pred, full = _sources(di, torch.full((4,), 55000.0), torch.full((4,), 250.0), dz=0.1, dt=0.0)
    assert torch.isfinite(loss(pred, full, pred_layout="model_output", target_layout="data_full"))


def test_schema() -> None:
    config = {
        "_target_": "anemoi.training.losses.TargetIdentityLoss",
        "scalers": ["node_weights"],
        "pairs": [{"target": "era_z_500", "model": "z_500", "weight": 800}],
        "reduction": "per_obs",
    }
    assert isinstance(TypeAdapter(LossSchemas).validate_python(config), TargetIdentityLossSchema)
