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
from pydantic import ValidationError
from pydantic_core import PydanticCustomError

from anemoi.training.schemas.base_schema import check_temporal_modifier_steps
from anemoi.training.schemas.training import (
    BaseDDPStrategySchema,
    BaseTrainingSchema,
    CheckpointPipelineSchema,
    CombinedLossSchema,
    LossGradientScalingSchema,
    MultiscaleConfigDiskSchema,
    MultiscaleConfigOnTheFlySchema,
    MultiScaleLossSchema,
    OptimizerSchema,
    TemporalModifierSchema,
    TimeAggregateLossWrapperSchema,
)

_TIME_AGG_CFG = {
    "_target_": "anemoi.training.losses.aggregate.TimeAggregateLossWrapper",
    "time_aggregation_types": ["mean", "diff"],
    "loss_fn": {
        "_target_": "anemoi.training.losses.MSELoss",
        "scalers": ["node_weights"],
    },
}


def test_ddp_strategy_schema_accepts_local_synchronization() -> None:
    schema = BaseDDPStrategySchema(
        _target_="anemoi.training.distributed.strategy.DDPGroupStrategy",
        num_gpus_per_model=4,
        read_group_size=2,
        use_local_synchronization=True,
    )

    assert schema.use_local_synchronization is True


def test_ddp_strategy_schema_defaults_to_local_synchronization() -> None:
    schema = BaseDDPStrategySchema(
        _target_="anemoi.training.distributed.strategy.DDPGroupStrategy",
        num_gpus_per_model=4,
        read_group_size=2,
    )

    assert schema.use_local_synchronization is True


def _ddp_strategy(**kwargs: bool) -> BaseDDPStrategySchema:
    return BaseDDPStrategySchema(
        _target_="anemoi.training.distributed.strategy.DDPGroupStrategy",
        num_gpus_per_model=1,
        read_group_size=1,
        **kwargs,
    )


def test_ddp_strategy_schema_defaults_to_reproducible() -> None:
    schema = _ddp_strategy()

    assert schema.static_graph is False
    assert schema.find_unused_parameters is True


def test_static_graph_rejected_with_gradient_accumulation() -> None:
    training = BaseTrainingSchema.model_construct(accum_grad_batches=2, strategy=_ddp_strategy(static_graph=True))

    with pytest.raises(ValueError, match="static_graph must be false"):
        training.check_static_graph_without_accumulation()


def test_gradient_accumulation_allowed_without_static_graph() -> None:
    training = BaseTrainingSchema.model_construct(accum_grad_batches=2, strategy=_ddp_strategy(static_graph=False))

    assert training.check_static_graph_without_accumulation() is training


def test_time_aggregate_loss_config_valid() -> None:
    """TimeAggregateLossWrapperSchema accepts a valid config."""
    schema = TimeAggregateLossWrapperSchema(**_TIME_AGG_CFG)
    assert schema.time_aggregation_types == ["mean", "diff"]


def test_time_aggregate_loss_config_invalid_agg_type() -> None:
    """Unknown aggregation type is rejected."""
    cfg = {**_TIME_AGG_CFG, "time_aggregation_types": ["sum"]}
    with pytest.raises(ValidationError):
        TimeAggregateLossWrapperSchema(**cfg)


def test_time_aggregate_loss_config_empty_agg_types() -> None:
    """Empty aggregation list is rejected (min_length=1)."""
    cfg = {**_TIME_AGG_CFG, "time_aggregation_types": []}
    with pytest.raises(ValidationError):
        TimeAggregateLossWrapperSchema(**cfg)


def test_optimizer_schema_allows_extra_keys() -> None:
    """Test that the OptimizerSchema allows extra keys."""
    # Explicitly test for the issue present in (anemoi-core/#885)[https://github.com/ecmwf/anemoi-core/pull/885]
    optimizer_config = {
        "_target_": "torch.optim.AdamW",
        "lr": 0.001,
        "weight_decay": 0.01,
        "extra_key": "extra_value",  # This key is not defined in the schema
    }
    optimizer_schema = OptimizerSchema(**optimizer_config)
    assert optimizer_schema.target_ == "torch.optim.AdamW"
    assert optimizer_schema.lr == 0.001
    assert optimizer_schema.weight_decay == 0.01
    assert optimizer_schema.extra_key == "extra_value"

    model_dump = optimizer_schema.model_dump(by_alias=True)
    assert model_dump["_target_"] == "torch.optim.AdamW"
    assert model_dump["lr"] == 0.001
    assert model_dump["weight_decay"] == 0.01
    assert model_dump["extra_key"] == "extra_value"


_MULTISCALE_BASE = {
    "_target_": "anemoi.training.losses.MultiscaleLossWrapper",
    "per_scale_loss": {"_target_": "anemoi.training.losses.MSELoss", "scalers": []},
    "weights": [0.5, 0.5],
}

_ON_THE_FLY_MULTISCALE_CONFIG = {
    "num_scales": 4,
    "base_num_nearest_neighbours": 16,
    "base_sigma": 0.01570,
}


def test_multiscale_config_disk_valid() -> None:
    MultiscaleConfigDiskSchema(loss_matrices=["filter.npz", None])


def test_multiscale_config_disk_requires_loss_matrices() -> None:
    with pytest.raises(ValidationError):
        MultiscaleConfigDiskSchema()


def test_multiscale_config_on_the_fly_valid() -> None:
    MultiscaleConfigOnTheFlySchema(**_ON_THE_FLY_MULTISCALE_CONFIG)


def test_multiscale_config_on_the_fly_smoothers_valid() -> None:
    MultiscaleConfigOnTheFlySchema(smoothers={"smooth_2x": {"num_nearest_neighbours": 16, "sigma": 0.01570}})


def test_multiscale_config_on_the_fly_requires_num_scales_or_smoothers() -> None:
    with pytest.raises(ValidationError):
        MultiscaleConfigOnTheFlySchema()


def test_multiscale_config_on_the_fly_requires_base_parameters_with_num_scales() -> None:
    with pytest.raises(ValidationError, match=r"base_num_nearest_neighbours.*base_sigma"):
        MultiscaleConfigOnTheFlySchema(num_scales=4)


def test_multiscale_loss_disk_mode_valid() -> None:
    MultiScaleLossSchema(
        **{
            **_MULTISCALE_BASE,
            "multiscale_config": {"loss_matrices": ["filter.npz", None]},
        },
    )


def test_multiscale_loss_on_the_fly_valid() -> None:
    MultiScaleLossSchema(**{**_MULTISCALE_BASE, "multiscale_config": _ON_THE_FLY_MULTISCALE_CONFIG})


def test_multiscale_loss_sparse_projector_num_chunks_defaults_to_one() -> None:
    schema = MultiScaleLossSchema(**_MULTISCALE_BASE)
    assert schema.sparse_projector_num_chunks == 1

    schema = MultiScaleLossSchema(**{**_MULTISCALE_BASE, "sparse_projector_num_chunks": 2})
    assert schema.sparse_projector_num_chunks == 2

    with pytest.raises(ValidationError):
        MultiScaleLossSchema(**{**_MULTISCALE_BASE, "sparse_projector_num_chunks": 0})


def test_multiscale_loss_mixed_mode_rejected() -> None:
    """loss_matrices (disk) and num_scales (on-the-fly) must not coexist in multiscale_config."""
    with pytest.raises(ValidationError):
        MultiScaleLossSchema(
            **{
                **_MULTISCALE_BASE,
                "multiscale_config": {"loss_matrices": [None], "num_scales": 4},
            },
        )


def test_multiscale_loss_deprecated_loss_matrices_with_on_the_fly_config_rejected() -> None:
    """Deprecated top-level loss_matrices must not be combined with on-the-fly multiscale_config."""
    with pytest.raises(ValidationError):
        MultiScaleLossSchema(
            **{
                **_MULTISCALE_BASE,
                "loss_matrices": [None],
                "multiscale_config": _ON_THE_FLY_MULTISCALE_CONFIG,
            },
        )


def test_multiscale_loss_deprecated_loss_matrices_path_with_on_the_fly_config_rejected() -> None:
    """Deprecated top-level loss_matrices_path must not be combined with on-the-fly multiscale_config."""
    with pytest.raises(ValidationError):
        MultiScaleLossSchema(
            **{
                **_MULTISCALE_BASE,
                "loss_matrices_path": "/some/path",
                "multiscale_config": _ON_THE_FLY_MULTISCALE_CONFIG,
            },
        )


_COMBINED_LOSS_BASE = {
    "_target_": "anemoi.training.losses.combined.CombinedLoss",
}


def test_combined_loss_with_scalers_valid() -> None:
    CombinedLossSchema(
        **{
            **_COMBINED_LOSS_BASE,
            "losses": [
                {
                    "_target_": "anemoi.training.losses.MSELoss",
                    "scalers": ["node_weights"],
                },
                {
                    "_target_": "anemoi.training.losses.MAELoss",
                    "scalers": ["node_weights"],
                },
            ],
            "loss_weights": [1.0, 1.0],
        },
    )


def test_combined_loss_with_multiscale_valid() -> None:
    CombinedLossSchema(
        **{
            **_COMBINED_LOSS_BASE,
            "losses": [
                {
                    **_MULTISCALE_BASE,
                    "multiscale_config": _ON_THE_FLY_MULTISCALE_CONFIG,
                },
            ],
        },
    )


def test_combined_loss_with_multiscale_mixed_mode_rejected() -> None:
    """MultiscaleLossWrapper nested in CombinedLoss must still reject mixed mode."""
    with pytest.raises(ValidationError):
        CombinedLossSchema(
            **{
                **_COMBINED_LOSS_BASE,
                "losses": [
                    {
                        **_MULTISCALE_BASE,
                        "multiscale_config": {"loss_matrices": [None], "num_scales": 4},
                    },
                ],
            },
        )


# (schema, base config, key of the inner loss) for the loss wrappers that accept ``ignore_nans``.
_LOSS_WRAPPERS = [
    pytest.param(TimeAggregateLossWrapperSchema, _TIME_AGG_CFG, "loss_fn", id="time_aggregate"),
    pytest.param(MultiScaleLossSchema, _MULTISCALE_BASE, "per_scale_loss", id="multiscale"),
]


@pytest.mark.parametrize(("schema", "base", "inner"), _LOSS_WRAPPERS)
def test_loss_wrapper_accepts_ignore_nans(schema: type, base: dict, inner: str) -> None:
    """The wrapper classes take ``ignore_nans``, so their schemas must too (the packaged ensemble losses set it)."""
    cfg = {**base, "ignore_nans": True, inner: {**base[inner], "ignore_nans": True}}
    assert schema(**cfg).ignore_nans is True


@pytest.mark.parametrize(("schema", "base", "inner"), _LOSS_WRAPPERS)
def test_loss_wrapper_ignore_nans_defaults_to_the_inner_loss(schema: type, base: dict, inner: str) -> None:
    """Leaving the wrapper's flag unset is valid whatever the inner loss says."""
    cfg = {**base, inner: {**base[inner], "ignore_nans": True}}
    assert schema(**cfg).ignore_nans is False


@pytest.mark.parametrize(("schema", "base", "inner"), _LOSS_WRAPPERS)
def test_loss_wrapper_ignore_nans_requires_it_on_the_inner_loss(schema: type, base: dict, inner: str) -> None:
    """A wrapper ignoring NaNs around an inner loss that does not fails validation, as ``BaseLossWrapper`` would."""
    with pytest.raises(ValidationError, match="inner loss does not"):
        schema(**{**base, "ignore_nans": True, inner: {**base[inner], "ignore_nans": False}})


def test_checkpoint_pipeline_schema_valid() -> None:
    """source/loading/modifiers validate and expose the _target_ alias + extra kwargs."""
    schema = CheckpointPipelineSchema(
        source={"_target_": "anemoi.training.checkpoint.sources.local.LocalSource", "path": "/ckpt.pt"},
        loading={"_target_": "anemoi.training.checkpoint.loading.strategies.WeightsOnlyLoader", "strict": False},
        modifiers=[{"_target_": "anemoi.training.checkpoint.modifiers.freezing.FreezingModifierStage"}],
    )
    assert schema.source.target_.endswith("LocalSource")
    assert schema.loading.strict is False
    assert schema.modifiers[0].target_.endswith("FreezingModifierStage")


def test_checkpoint_pipeline_schema_all_none() -> None:
    """An empty checkpoint block is valid (a fresh run with no pipeline)."""
    schema = CheckpointPipelineSchema()
    assert schema.source is None
    assert schema.loading is None
    assert schema.modifiers is None


def test_checkpoint_pipeline_schema_source_requires_target() -> None:
    """A source block without _target_ is rejected."""
    with pytest.raises(ValidationError):
        CheckpointPipelineSchema(source={"path": "/ckpt.pt"})


def test_checkpoint_pipeline_schema_loading_requires_target() -> None:
    """A loading block without _target_ is rejected."""
    with pytest.raises(ValidationError):
        CheckpointPipelineSchema(loading={"strict": True})


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (False, {"enabled": False, "power": 1.0, "max_gain": None}),
        (True, {"enabled": True, "power": 1.0, "max_gain": None}),
        ({"enabled": True, "power": 0.5, "max_gain": 10.0}, {"enabled": True, "power": 0.5, "max_gain": 10.0}),
    ],
)
def test_loss_gradient_scaling_accepts_bool_and_mapping(value: object, expected: dict) -> None:
    """The legacy bool form of training.loss_gradient_scaling maps onto `enabled`."""
    coerced = BaseTrainingSchema.coerce_loss_gradient_scaling(value)
    assert LossGradientScalingSchema(**coerced).model_dump() == expected


def test_loss_gradient_scaling_defaults_to_disabled() -> None:
    assert BaseTrainingSchema.model_fields["loss_gradient_scaling"].get_default(call_default_factory=True) == (
        LossGradientScalingSchema(enabled=False)
    )


@pytest.mark.parametrize("bad", [{"power": -1.0}, {"max_gain": 0.5}])
def test_loss_gradient_scaling_rejects_invalid_options(bad: dict) -> None:
    with pytest.raises(ValidationError):
        LossGradientScalingSchema(enabled=True, **bad)


_TEMPORAL = "anemoi.training.checkpoint.modifiers.temporal.TemporalModifier"


def _temporal_pipeline(**kwargs: object) -> CheckpointPipelineSchema:
    return CheckpointPipelineSchema(modifiers=[{"_target_": _TEMPORAL, **kwargs}])


def test_temporal_modifier_schema_valid() -> None:
    schema = TemporalModifierSchema(
        _target_=_TEMPORAL,
        input_times=["a", "keep", "K"],
        output_times=["keep", "add"],
        init="interpolate",
    )
    assert schema.steps() == (3, 2)
    assert schema.strict is True
    assert schema.datasets is None


@pytest.mark.parametrize("init", ["zero", "interpolate", "nearest", "random"])
def test_temporal_modifier_schema_accepts_every_init_mode(init: str) -> None:
    assert TemporalModifierSchema(_target_=_TEMPORAL, input_times=["a", "k"], init=init).init == init


def test_temporal_modifier_schema_steps_count_the_kept_and_added_slots() -> None:
    assert TemporalModifierSchema(_target_=_TEMPORAL, input_times=["d", "k", "k"]).steps() == (2, None)
    assert TemporalModifierSchema(_target_=_TEMPORAL, output_times=["k", "a", "a"]).steps() == (None, 3)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "input_times or output_times"),
        ({"input_times": ["x"]}, "unknown token"),
        ({"input_times": ["a", "d"]}, "keeps no slot"),
        ({"output_times": []}, "must not be empty"),
        ({"input_times": ["k"], "init": "ones"}, "init"),
        ({"input_times": ["k"], "step": 2}, "step"),
    ],
)
def test_temporal_modifier_in_the_pipeline_schema_is_type_checked(kwargs: dict, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        _temporal_pipeline(**kwargs)


def test_pipeline_schema_leaves_other_modifiers_and_short_target_alone() -> None:
    schema = CheckpointPipelineSchema(
        modifiers=[
            {"_target_": "anemoi.training.checkpoint.modifiers.freezing.FreezingModifierStage", "anything": 1},
            {"_target_": "anemoi.training.checkpoint.modifiers.TemporalModifier", "input_times": ["k", "a"]},
        ],
    )
    assert [m.steps() for m in schema.temporal_modifiers()] == [(2, None)]
    with pytest.raises(ValidationError, match="unknown token"):
        CheckpointPipelineSchema(
            modifiers=[{"_target_": "anemoi.training.checkpoint.modifiers.TemporalModifier", "input_times": ["z"]}],
        )


@pytest.mark.parametrize(
    "task",
    [
        SimpleNamespace(multistep_input=3, multistep_output=2),
        SimpleNamespace(input_offsets=["-12H", "-6H", "0H"], output_offsets=["6H", "12H"]),
        SimpleNamespace(),
    ],
    ids=["forecaster", "offset_forecaster", "task_without_steps"],
)
def test_temporal_modifier_steps_agree_with_the_task(task: SimpleNamespace) -> None:
    pipeline = _temporal_pipeline(input_times=["a", "k", "k"], output_times=["k", "a"])
    check_temporal_modifier_steps(pipeline, task)


def test_temporal_modifier_steps_that_differ_from_the_task_are_rejected() -> None:
    task = SimpleNamespace(multistep_input=2, multistep_output=2)
    with pytest.raises(PydanticCustomError, match=r"leaves 3 input step.* the task has 2"):
        check_temporal_modifier_steps(_temporal_pipeline(input_times=["a", "k", "k"]), task)
    with pytest.raises(PydanticCustomError, match=r"leaves 3 output step.* the task has 2"):
        check_temporal_modifier_steps(_temporal_pipeline(output_times=["k", "a", "a"]), task)
    # an unchanged axis, no modifier and no checkpoint block are all fine
    check_temporal_modifier_steps(_temporal_pipeline(input_times=["a", "k"]), task)
    check_temporal_modifier_steps(CheckpointPipelineSchema(), task)
    check_temporal_modifier_steps(None, task)
