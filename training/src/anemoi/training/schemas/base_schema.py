# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#


import logging
import sys
from pathlib import Path
from typing import Any, Self, Union

from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel as PydanticBaseModel
from pydantic import model_validator
from pydantic_core import PydanticCustomError, ValidationError

from anemoi.graphs.projection_helpers import DEFAULT_DATASET_NAME
from anemoi.graphs.schemas.base_graph import BaseGraphSchema
from anemoi.models.schemas.decoder import GraphTransformerDecoderSchema
from anemoi.models.schemas.models import ModelSchema
from anemoi.utils.schemas import BaseModel
from anemoi.utils.schemas.errors import CUSTOM_MESSAGES, convert_errors

# to make these available at runtime for pydantic, bug should be resolved in
# future versions (see https://github.com/astral-sh/ruff/issues/7866)
from .data import DataSchema
from .dataloader import DataLoaderSchema
from .diagnostics import DiagnosticsSchema
from .system import SystemSchema
from .tasks import TaskSchema
from .training import TrainingSchema

LOGGER = logging.getLogger(__name__)


def expand_paths(config_system: Union[SystemSchema, DictConfig]) -> Union[SystemSchema, DictConfig]:
    output_config = config_system.output
    root_output_path = Path(output_config.root) if output_config.root else Path()
    # OutputSchema
    if output_config.plots:
        config_system.output.plots = root_output_path / output_config.plots
    if output_config.profiler:
        config_system.output.profiler = root_output_path / output_config.profiler

    # LogsSchema
    config_system.output.logs.root = (
        root_output_path / output_config.logs.root if output_config.logs.root else root_output_path
    )
    base = config_system.output.logs.root

    # LogsSchema
    output_config.logs.wandb = base / "wandb" if output_config.logs.wandb is None else base / output_config.logs.wandb
    output_config.logs.mlflow = (
        base / "mlflow" if output_config.logs.mlflow is None else base / output_config.logs.mlflow
    )
    # CheckPointSchema
    output_config.checkpoints.root = (
        root_output_path / output_config.checkpoints.root if output_config.checkpoints.root else root_output_path
    )

    return config_system


_DEPRECATED_TARGETS: dict[str, str] = {
    "anemoi.training.losses.kcrps.KernelCRPS": (
        "This loss has been deprecated and removed. Use 'anemoi.training.losses.CRPS' instead "
        "with 'backend: stable' (default). The 'alpha' parameter controls the fair/standard CRPS blend "
        "(alpha=1.0 gives fully fair CRPS)."
    ),
    "anemoi.training.losses.kcrps.AlmostFairKernelCRPS": (
        "This loss has been deprecated and removed. Use 'anemoi.training.losses.CRPS' instead "
        "with 'backend: stable' and set 'alpha' to control the fair/standard CRPS blend "
        "(0 < alpha < 1 gives the almost fair formulation, alpha=1.0 gives fully fair CRPS)."
    ),
    "anemoi.training.diagnostics.callbacks.plot.LongRolloutPlots": (
        "This callback has been deprecated and removed, update your config to remove any references to it. "
    ),
    "anemoi.training.diagnostics.callbacks.plot_ens.PlotEnsSample": (
        "This callback has been deprecated and removed, use "
        "'anemoi.training.diagnostics.callbacks.plot.BatchOutputPlot' "
        "with 'plot_fn._target_: anemoi.training.diagnostics.evaluation.plotting.batch_output.ensemble_plot_fn' "
        "instead and update your config accordingly."
    ),
    "anemoi.training.diagnostics.callbacks.plot_ens.PlotHistogram": (
        "This callback has been deprecated and removed, use "
        "'anemoi.training.diagnostics.callbacks.plot.BatchOutputPlot' "
        "with 'plot_fn._target_: anemoi.training.diagnostics.evaluation.plotting.batch_output.histogram_plot_fn' "
        "instead and update your config accordingly."
    ),
    "anemoi.training.diagnostics.callbacks.plot_ens.PlotLoss": (
        "This callback has been deprecated and removed, use "
        "'anemoi.training.diagnostics.callbacks.plot.LossCurvePlot' "
        "instead and update your config accordingly."
    ),
    "anemoi.training.diagnostics.callbacks.plot_ens.PlotSpectrum": (
        "This callback has been deprecated and removed, use "
        "'anemoi.training.diagnostics.callbacks.plot.BatchOutputPlot' "
        "with 'plot_fn._target_: anemoi.training.diagnostics.evaluation.plotting.batch_output.spectrum_plot_fn' "
        "instead and update your config accordingly."
    ),
    "anemoi.training.diagnostics.callbacks.plot_ens.PlotSample": (
        "This callback has been deprecated and removed, use "
        "'anemoi.training.diagnostics.callbacks.plot.BatchOutputPlot' "
        "with 'plot_fn._target_: anemoi.training.diagnostics.evaluation.plotting.batch_output.sample_plot_fn' "
        "instead and update your config accordingly."
    ),
    "anemoi.training.diagnostics.callbacks.plot_ens.GraphTrainableFeaturesPlot": (
        "This callback has been deprecated and removed, use "
        "'anemoi.training.diagnostics.callbacks.plot.GraphFeaturePlot' "
        "instead and update your config accordingly."
    ),
    "anemoi.training.diagnostics.callbacks.plot.PlotLoss": (
        "This callback has been renamed, use "
        "'anemoi.training.diagnostics.callbacks.plot.LossCurvePlot' "
        "instead and update your config accordingly."
    ),
    "anemoi.training.diagnostics.callbacks.plot.GraphTrainableFeaturesPlot": (
        "This callback has been renamed, use "
        "'anemoi.training.diagnostics.callbacks.plot.GraphFeaturePlot' "
        "instead and update your config accordingly."
    ),
    "anemoi.training.diagnostics.callbacks.plot.PlotSample": (
        "This callback has been removed, use "
        "'anemoi.training.diagnostics.callbacks.plot.BatchOutputPlot' "
        "with 'plot_fn._target_: anemoi.training.diagnostics.evaluation.plotting.batch_output.sample_plot_fn' "
        "instead and update your config accordingly."
    ),
    "anemoi.training.diagnostics.callbacks.plot.PlotHistogram": (
        "This callback has been removed, use "
        "'anemoi.training.diagnostics.callbacks.plot.BatchOutputPlot' "
        "with 'plot_fn._target_: anemoi.training.diagnostics.evaluation.plotting.batch_output.histogram_plot_fn' "
        "instead and update your config accordingly."
    ),
    "anemoi.training.diagnostics.callbacks.plot.PlotSpectrum": (
        "This callback has been removed, use "
        "'anemoi.training.diagnostics.callbacks.plot.BatchOutputPlot' "
        "with 'plot_fn._target_: anemoi.training.diagnostics.evaluation.plotting.batch_output.spectrum_plot_fn' "
        "instead and update your config accordingly."
    ),
    "anemoi.training.diagnostics.callbacks.plot.PlotEnsSample": (
        "This callback has been removed, use "
        "'anemoi.training.diagnostics.callbacks.plot.BatchOutputPlot' "
        "with 'plot_fn._target_: anemoi.training.diagnostics.evaluation.plotting.batch_output.ensemble_plot_fn' "
        "instead and update your config accordingly."
    ),
    "anemoi.training.diagnostics.callbacks.plot.SpatialMapPlot": (
        "This callback has been renamed, use "
        "'anemoi.training.diagnostics.callbacks.plot.BatchOutputPlot' "
        "instead and update your config accordingly."
    ),
    "anemoi.models.layers.activations.GLU": (
        "This activation has been deprecated and removed. Use 'mlp_implementation: glu' "
        "in your model component config instead."
    ),
    "anemoi.models.layers.activations.SwiGLU": (
        "This activation has been deprecated and removed. Use 'mlp_implementation: swiglu' "
        "in your model component config instead."
    ),
    "anemoi.models.layers.activations.GEGLU": (
        "This activation has been deprecated and removed. Use 'mlp_implementation: geglu' "
        "in your model component config instead."
    ),
    "anemoi.models.layers.activations.ReGLU": (
        "This activation has been deprecated and removed. Use 'mlp_implementation: reglu' "
        "in your model component config instead."
    ),
}


def _find_deprecated_target(data: Any, deprecated: dict[str, str]) -> tuple[str, str] | None:
    """Recursively search for deprecated _target_ values anywhere in a config."""
    if isinstance(data, str):
        return None
    if hasattr(data, "keys"):  # dict / DictConfig (not ListConfig)
        target = data.get("_target_")
        if target in deprecated:
            return target, deprecated[target]
        for v in data.values():
            result = _find_deprecated_target(v, deprecated)
            if result:
                return result
    elif hasattr(data, "__iter__"):  # list / ListConfig
        for item in data:
            result = _find_deprecated_target(item, deprecated)
            if result:
                return result
    return None


# Removed config KEYS (by dotted path). Unlike _DEPRECATED_TARGETS (which keys on
# _target_ values), these fire on the PRESENCE of the key — even when set to null —
# because the field is gone from the schema and a leftover entry is a migration signal.
_DEPRECATED_KEYS: dict[str, str] = {
    "training.run_id": (
        "training.run_id has been removed. To resume a run, set training.checkpoint.source to "
        "{_target_: anemoi.training.checkpoint.sources.run.RunIdSource, run_id: <id>, fork: false} "
        "(config group: training/checkpoint/source=run +training.checkpoint.source.run_id=<id>)."
    ),
    "training.fork_run_id": (
        "training.fork_run_id has been removed. To fork a new run from an existing run, set "
        "training.checkpoint.source to {_target_: anemoi.training.checkpoint.sources.run.RunIdSource, "
        "run_id: <id>, fork: true}."
    ),
    "system.input.warm_start": (
        "system.input.warm_start has been removed. To load an explicit checkpoint file, set "
        "training.checkpoint.source to {_target_: anemoi.training.checkpoint.sources.local.LocalSource, "
        "path: <path>}."
    ),
    "training.load_weights_only": (
        "training.load_weights_only has been removed. Set training.checkpoint.source to the run or file to "
        "load ({_target_: anemoi.training.checkpoint.sources.run.RunIdSource, run_id: <id>} or "
        "{_target_: anemoi.training.checkpoint.sources.local.LocalSource, path: <path>}) and "
        "training.checkpoint.loading to "
        "{_target_: anemoi.training.checkpoint.loading.strategies.WeightsOnlyLoader}."
    ),
    "training.transfer_learning": (
        "training.transfer_learning has been removed. Set training.checkpoint.source to the checkpoint to "
        "load and training.checkpoint.loading to "
        "{_target_: anemoi.training.checkpoint.loading.strategies.TransferLearningLoader, skip_mismatched: true}."
    ),
    "training.submodules_to_freeze": (
        "training.submodules_to_freeze has been removed. Set training.checkpoint.modifiers to a list of "
        "modifier stages, e.g. [{_target_: anemoi.training.checkpoint.modifiers.freezing.FreezingModifierStage, "
        "submodules_to_freeze: [model.model.<submodule>, ...]}]. Paths start at the LightningModule, so "
        "prefix the old names with model.model. to reach the same modules the removed key addressed: the "
        "graph model that owns encoder/processor/decoder, two attribute hops below the LightningModule."
    ),
}


def _find_deprecated_key(data: Any, deprecated: dict[str, str]) -> tuple[str, str] | None:
    """Find a removed config key by dotted path; fires on key PRESENCE (any value)."""
    for path, hint in deprecated.items():
        node = data
        for part in path.split("."):
            if hasattr(node, "keys") and part in node:
                node = node[part]
            else:
                node = None
                break
        else:
            return path, hint
    return None


def _task_steps(task: Any) -> tuple[int, int] | None:
    """Number of input and output steps of the task, or None when the task does not define them."""
    if hasattr(task, "multistep_input") and hasattr(task, "multistep_output"):
        return task.multistep_input, task.multistep_output
    if hasattr(task, "input_offsets") and hasattr(task, "output_offsets"):
        return len(task.input_offsets), len(task.output_offsets)
    return None


def check_temporal_modifier_steps(checkpoint: Any, task: Any) -> None:
    """Raise if a TemporalModifier leaves another number of time steps than the task has.

    The tokens that keep or add give the steps of the new model, which are the task's.
    """
    modifiers = checkpoint.temporal_modifiers() if checkpoint is not None else []
    task_steps = _task_steps(task)
    if not modifiers or task_steps is None:
        return
    for number, modifier in enumerate(modifiers, start=1):
        for axis, tokens_steps, expected in zip(("input", "output"), modifier.steps(), task_steps, strict=True):
            if tokens_steps is not None and tokens_steps != expected:
                error = "temporal_modifier_steps_mismatch"
                msg = (
                    f"TemporalModifier number {number} in training.checkpoint.modifiers leaves {tokens_steps} "
                    f"{axis} step(s) with {axis}_times, but the task has {expected}. The tokens that keep or add "
                    f"must equal the task's {axis} steps."
                )
                raise PydanticCustomError(error, msg)


class SchemaCommonMixin:
    """Shared logic for schema objects."""

    def model_dump(self, by_alias: bool = False) -> dict:
        dumped_model = super().model_dump(by_alias=by_alias)
        return DictConfig(dumped_model)

    @model_validator(mode="before")
    @classmethod
    def _check_deprecated_targets(cls, values: Any) -> Any:
        """Raise before validation if any _target_ in the config is deprecated."""
        result = _find_deprecated_target(values, _DEPRECATED_TARGETS)
        if result:
            target, hint = result
            msg = f"'{target}' is deprecated and has been removed. {hint}"
            raise ValueError(msg)
        return values

    @model_validator(mode="before")
    @classmethod
    def _check_deprecated_keys(cls, values: Any) -> Any:
        """Raise before validation if a removed config key is present (any value)."""
        result = _find_deprecated_key(values, _DEPRECATED_KEYS)
        if result:
            _, hint = result
            raise ValueError(hint)
        return values

    def model_post_init(self, _: Any) -> None:
        expand_paths(self.system)
        if self.diagnostics.log.mlflow.enabled and (
            self.system.output.logs.mlflow != self.diagnostics.log.mlflow.save_dir
        ):
            LOGGER.info("adjusting save_dir path to match output mlflow logs")
            self.diagnostics.log.mlflow.save_dir = str(self.system.output.logs.mlflow)


class BaseSchema(SchemaCommonMixin, BaseModel):
    """Top-level schema for the training configuration."""

    data: DataSchema
    """Data configuration."""
    dataloader: DataLoaderSchema
    """Dataloader configuration."""
    diagnostics: DiagnosticsSchema
    """Diagnostics configuration such as logging, plots and metrics."""
    system: SystemSchema
    """System configuration, including filesystem and hardware specification."""
    graph: BaseGraphSchema
    """Graph configuration."""
    model: ModelSchema
    """Model configuration."""
    task: TaskSchema
    """Task configuration."""
    training: TrainingSchema
    """Training configuration."""
    config_validation: bool = True
    """Flag to disable validation of the configuration"""

    @model_validator(mode="after")
    def check_frequency_null_for_trajectory_datasets(self) -> Self:
        """Assert data.frequency is null when any trajectory (forecast) dataset is configured."""
        from anemoi.training.schemas.dataloader import TrajectoryDataReaderSchema

        all_splits = [
            self.dataloader.training,
            self.dataloader.validation,
            self.dataloader.test,
        ]
        uses_trajectory = any(
            isinstance(dataset, TrajectoryDataReaderSchema) and dataset.trajectory is not None
            for split in all_splits
            for dataset in split.values()
        )
        if uses_trajectory and self.data.frequency is not None:
            msg = (
                "data.frequency must be null when using trajectory (forecast) datasets. "
                "The step frequency is read directly from the dataset. "
                f"Got data.frequency={self.data.frequency!r}."
            )
            error = "trajectory_frequency_conflict"
            raise PydanticCustomError(error, msg)
        return self

    @model_validator(mode="after")
    def set_read_group_size_if_not_provided(self) -> Self:
        if not self.dataloader.read_group_size:
            self.dataloader.read_group_size = self.system.hardware.num_gpus_per_model
        return self

    @model_validator(mode="after")
    def check_training_condition_matches_transport_objective(self) -> Self:
        """Check that the training distribution of the noise level or time suits the model's objective.

        The objective is set in the model config and the distribution in the training config, so a model of one
        objective can be combined with the training config of the other; this catches it before anything is built.
        """
        transport = getattr(self.training, "transport", None)
        model_transport = getattr(self.model.model, "transport", None)
        if transport is None or model_transport is None:
            return self
        # Imported here: the distribution registries live with the model code.
        from anemoi.models.transport.schedules import SIGMA_TRAINING_DISTRIBUTIONS, TIME_TRAINING_DISTRIBUTIONS

        registries = {"edm_diffusion": SIGMA_TRAINING_DISTRIBUTIONS, "flow_matching": TIME_TRAINING_DISTRIBUTIONS}
        objective = model_transport.objective
        distribution = transport.training_condition.get("distribution")
        allowed = registries.get(objective, {})
        if distribution not in allowed:
            # The entry configs set the objective and the training distribution together.
            msg = (
                f"model.model.transport.objective is {objective!r}, but training.transport.training_condition."
                f"distribution is {distribution!r}, which is not one of its distributions "
                f"({', '.join(sorted(allowed))}). Set both as the entry configs do: transport.yaml and "
                "multi_transport.yaml for edm_diffusion, transport_flow_matching.yaml for flow_matching."
            )
            error = "transport_training_condition_mismatch"
            raise PydanticCustomError(error, msg)
        return self

    @model_validator(mode="after")
    def check_tendency_reference(self) -> Self:
        """Check model.tendency_reference against the training datasets of the dataloader."""
        tendency_reference = getattr(self.model, "tendency_reference", None)
        if not tendency_reference:
            return self
        from anemoi.training.data.tendency_statistics import check_tendency_reference
        from anemoi.training.utils.inference_support import check_inference_support

        datasets = self.data.datasets or {}
        training = self.dataloader.training
        readers = training["datasets"] if isinstance(training, dict) else {DEFAULT_DATASET_NAME: training}
        try:
            check_tendency_reference(
                tendency_reference,
                {name: reader.tendency_statistics_file for name, reader in readers.items()},
            )
            # Such a dataset has no prognostics (the model rejects them), so its forcings are its only inputs.
            check_inference_support(tendency_reference, {name: dataset.forcing for name, dataset in datasets.items()})
        except (ValueError, NotImplementedError) as error:
            # The message goes in the context: braces in a message template would be read as placeholders.
            error_type, template = "invalid_tendency_reference", "{message}"
            raise PydanticCustomError(error_type, template, {"message": str(error)}) from error
        return self

    @model_validator(mode="after")
    def check_temporal_modifier_matches_task_steps(self) -> Self:
        """Check that the steps a TemporalModifier leaves match the multistep of the task."""
        check_temporal_modifier_steps(self.training.checkpoint, self.task)
        return self

    @model_validator(mode="after")
    def check_bounding_not_used_with_data_extractor_zero(self) -> Self:
        """Check that bounding is not used with zero data extractor."""
        bounding = self.model.bounding
        # A plain list of boundings belongs to the default dataset, as in the model.
        if isinstance(bounding, dict) and "datasets" in bounding:
            boundings = bounding["datasets"]
        else:
            boundings = {DEFAULT_DATASET_NAME: bounding}
        for decoder_name, decoder in self.model.decoders.items():
            mapper = decoder.mapper
            dataset_names = decoder.target_datasets
            if isinstance(mapper, GraphTransformerDecoderSchema) and mapper.initialise_data_extractor_zero:
                for dataset_name in dataset_names:
                    if boundings.get(dataset_name):
                        error = "bounding_conflict_with_data_extractor_zero"
                        msg = (
                            f"Boundings for dataset '{dataset_name}' cannot be used with zero initialized weights"
                            f" in decoder `'{decoder_name}`'. Set initalise_data_extractor_zero to False."
                        )
                        raise PydanticCustomError(error, msg)
        return self


class UnvalidatedBaseSchema(SchemaCommonMixin, PydanticBaseModel):
    data: Any
    """Data configuration."""
    dataloader: Any
    """Dataloader configuration."""
    diagnostics: Any
    """Diagnostics configuration such as logging, plots and metrics."""
    system: Any
    """Hardware configuration."""
    graph: Any
    """Graph configuration."""
    model: Any
    """Model configuration."""
    task: Any
    """Task configuration."""
    training: Any
    """Training configuration."""
    config_validation: bool = False
    """Flag to disable validation of the configuration"""


def convert_to_omegaconf(config: BaseSchema) -> DictConfig:
    config = config.model_dump(by_alias=True)
    return OmegaConf.create(config)


def validate_schema(config: DictConfig) -> BaseSchema:
    try:
        config = BaseSchema(**config)
    except ValidationError as e:
        errors = convert_errors(e, CUSTOM_MESSAGES)
        LOGGER.error(errors)  # noqa: TRY400
        sys.exit(0)
    else:
        return config
