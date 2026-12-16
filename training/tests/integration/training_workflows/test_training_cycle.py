# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, open_dict
from pytorch_lightning.utilities.types import STEP_OUTPUT

from anemoi.models.layers.processor import PointWiseMLPProcessor
from anemoi.training.train.train import AnemoiTrainer
from anemoi.utils.checkpoints import load_metadata
from anemoi.utils.testing import GetTestArchive, GetTestData, skip_if_offline
from tests.integration.helpers import assert_keys_exist


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_global(
    global_config: tuple[DictConfig, str, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, url, _ = global_config
    get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_without_config_validation(
    gnn_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
) -> None:
    cfg, url = gnn_config
    get_test_archive(url)

    cfg.config_validation = False
    cfg.system.input.graph = "dummpy.pt"  # Mandatory input when running without config validation
    AnemoiTrainer(cfg).train()


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_stretched(
    stretched_config: tuple[DictConfig, list[str]],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, urls = stretched_config
    for url in urls:
        get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_multidatasets(
    multidatasets_config: tuple[DictConfig, list[str]],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, urls = multidatasets_config
    for url in urls:
        get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_multidomain(
    multidomain_config: tuple[DictConfig, list[str]],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, urls = multidomain_config
    for url in urls:
        get_test_archive(url)

    trainer = AnemoiTrainer(cfg)
    trainer.train()

    model = trainer.model.model.model
    assert len(model.encoder) == 1
    assert len(model.decoder) == 1
    assert model.dataset2hidden == {
        "data": "hidden",
        "data_2": "hidden_2",
    }
    num_nodes = model.graph_geometry.num_nodes
    assert num_nodes["data"] != num_nodes["data_2"]
    assert num_nodes["hidden"] != num_nodes["hidden_2"]
    assert trainer.model.trainer.global_step == 4

    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_lam(
    lam_config: tuple[DictConfig, list[str]],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, urls = lam_config
    for url in urls:
        get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_lam_with_existing_graph(
    lam_config_with_graph: tuple[DictConfig, list[str]],
    get_test_archive: GetTestArchive,
) -> None:
    cfg, urls = lam_config_with_graph
    for url in urls:
        get_test_archive(url)
    AnemoiTrainer(cfg).train()


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_ensemble(
    ensemble_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, url = ensemble_config
    get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_hierarchical(
    hierarchical_config: tuple[DictConfig, list[str]],
    get_test_archive: GetTestArchive,
) -> None:
    cfg, urls = hierarchical_config
    for url in urls:
        get_test_archive(url)
    AnemoiTrainer(cfg).train()


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_point_wise(
    point_wise_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    """Training cycle of the point-wise model, which encodes, processes and decodes each grid point independently."""
    cfg, url = point_wise_config
    get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()

    assert isinstance(trainer.model.model.model.processor, PointWiseMLPProcessor)
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_autoencoder(
    autoencoder_config: tuple[DictConfig, list[str]],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, urls = autoencoder_config
    for url in urls:
        get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_temporal_downscaler(
    temporal_downscaler_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    """Full training-cycle smoke-test for the temporal downscaler task."""
    cfg, url = temporal_downscaler_config
    get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_edm_transport(
    edm_transport_config: tuple[DictConfig, str],
    get_test_archive: callable,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, url = edm_transport_config
    get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_flow_matching(
    flow_matching_config: tuple[DictConfig, str],
    get_test_archive: callable,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, url = flow_matching_config
    get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_flow_matching_with_residual(
    flow_matching_config: tuple[DictConfig, str],
    get_test_archive: callable,
) -> None:
    """The state transport model adds a configured residual connection to its prognostic outputs."""
    cfg, url = flow_matching_config
    with open_dict(cfg):
        cfg.model.residual = {
            "datasets": {"data": {"_target_": "anemoi.models.layers.residual.SkipConnection", "step": -1}},
        }
    get_test_archive(url)
    AnemoiTrainer(cfg).train()


@skip_if_offline
@pytest.mark.slow
@pytest.mark.mlflow
def test_training_cycle_mlflow_dry_run(
    mlflow_dry_run_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
) -> None:
    from anemoi.training.commands.mlflow import prepare_mlflow_run_id

    cfg, url = mlflow_dry_run_config

    # Generate a dry run ID and attach the run to it. `training.run_id` was removed;
    # a prepared run is now named by a resume RunIdSource. The prepared run has no
    # checkpoint directory yet, so this also exercises the dry-run gate: the trainer
    # must clear `start_from_checkpoint` and start fresh rather than looking for a
    # checkpoint that was never written.
    run_id, _ = prepare_mlflow_run_id(
        config=cfg,
    )
    with open_dict(cfg):
        cfg.training.checkpoint = {
            "source": {
                "_target_": "anemoi.training.checkpoint.sources.run.RunIdSource",
                "run_id": run_id,
                "fork": False,
            },
        }

    # Get training data
    get_test_archive(url)

    # Run training
    AnemoiTrainer(cfg).train()


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_imerg_target(
    imerg_target_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
) -> None:
    cfg, url = imerg_target_config
    get_test_archive(url)
    AnemoiTrainer(cfg).train()


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_multidatasets_transport(
    multidatasets_transport_config: tuple[DictConfig, list[str]],
    get_test_archive: callable,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, urls = multidatasets_transport_config
    for url in urls:
        get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_spatial_downscaler(
    spatial_downscaler_config: tuple[DictConfig, list[str], list[str]],
    get_test_archive: GetTestArchive,
    get_test_data: GetTestData,
    partial_metadata_schema: dict[str, Any],
) -> None:
    """Training cycle of the spatial downscaler (O48 to O96, two snapshots)."""
    cfg, urls, test_data_paths = spatial_downscaler_config
    for url in urls:
        get_test_archive(url)
    for path in test_data_paths:
        get_test_data(path)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_temporal_downscaler_ensemble(
    temporal_downscaler_ensemble_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, url = temporal_downscaler_ensemble_config
    get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_offset_forecaster(
    offset_forecaster_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, url = offset_forecaster_config
    get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_offset_forecaster_tendency_transport(
    offset_forecaster_tendency_transport_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    """Train the tendency transport path with irregular inputs and two forecast lead times."""
    cfg, url = offset_forecaster_tendency_transport_config
    get_test_archive(url)

    trainer = AnemoiTrainer(cfg)
    trainer.train()

    assert trainer.task.name == "offset-forecaster"
    assert trainer.datamodule.statistics_tendencies["data"]["lead_times"] == ["6h", "12h"]
    assert trainer.model.model.statistics_tendencies["data"]["lead_times"] == ["6h", "12h"]
    assert trainer.metadata["metadata_inference"]["data"]["timesteps"]["input_offsets"] == ["-12h", "0h"]
    assert trainer.metadata["metadata_inference"]["data"]["timesteps"]["output_offsets"] == ["6h", "12h"]
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


# --- PEFT adapters through real training runs ----------------------------------------------

PEFT_STAGE = "anemoi.training.checkpoint.modifiers.peft.PeftModifierStage"
LOCAL_SOURCE = "anemoi.training.checkpoint.sources.local.LocalSource"
RUN_SOURCE = "anemoi.training.checkpoint.sources.run.RunIdSource"
WEIGHTS_ONLY = "anemoi.training.checkpoint.loading.strategies.WeightsOnlyLoader"

# Every linear layer of the graph model, then all but the processor's excluded: the same
# target names for both architectures. PEFT matches each pattern against the whole name.
PROCESSOR_ONLY = {"target_modules": "all-linear", "exclude_modules": r"(?!processor\.).*"}


def peft_stage(method: str = "peft.LoraConfig", **options: object) -> dict:
    """Return a PeftModifierStage config; with no options, LoRA rank 4 on the processor."""
    options = options or {"r": 4, "lora_alpha": 8, **PROCESSOR_ONLY}
    return {"_target_": PEFT_STAGE, "peft_config": {"_target_": method, **options}}


class _Record(pl.Callback):
    """Record the step a run starts at and its training losses."""

    def __init__(self) -> None:
        self.start_step: int | None = None
        self.losses: list[float] = []

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        self.start_step = trainer.global_step

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: STEP_OUTPUT,
        batch: object,
        batch_idx: int,
    ) -> None:
        del trainer, pl_module, batch, batch_idx
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs
        self.losses.append(float(loss.detach().cpu()))


def _train(cfg: DictConfig, checkpoint: dict, max_epochs: int = 1) -> tuple[AnemoiTrainer, _Record]:
    """Train a copy of ``cfg`` with the given ``training.checkpoint`` block."""
    cfg = deepcopy(cfg)
    with open_dict(cfg):
        cfg.training.checkpoint = checkpoint
        cfg.training.max_epochs = max_epochs
    trainer = AnemoiTrainer(cfg)
    record = _Record()
    trainer.callbacks.append(record)
    trainer.train()
    return trainer, record


def _run_dir(cfg: DictConfig, trainer: AnemoiTrainer) -> Path:
    """Return the checkpoint directory of the trainer's run."""
    return Path(cfg.system.output.root + "/" + cfg.system.output.checkpoints.root) / trainer.run_id


def _load(path: Path) -> dict:
    """Load a checkpoint file onto the CPU."""
    return torch.load(path, map_location="cpu", weights_only=False)


def _prepare_peft(cfg: DictConfig) -> tuple[DictConfig, Path, dict]:
    """Short runs, and the staged pretrained checkpoint the fixture wrote."""
    pretrained_path = Path(cfg.system.output.root + "/" + cfg.system.output.checkpoints.root) / "dummy_id" / "last.ckpt"
    pretrained = _load(pretrained_path)["state_dict"]
    with open_dict(cfg):
        cfg.training.seed = 42
        cfg.dataloader.limit_batches.training = 4
        cfg.dataloader.limit_batches.validation = 1
        cfg.diagnostics.plot.callbacks = []
    return cfg, pretrained_path, pretrained


def _base_changes(state_dict: dict, pretrained: dict) -> list[str]:
    """Graph-model weights that differ from the pretrained checkpoint (adapter weights have no original)."""
    changed = []
    for key, value in state_dict.items():
        original = key.replace(".base_layer.", ".")
        in_base = key.startswith("model.model.") and original in pretrained
        if in_base and not torch.equal(value, pretrained[original]):
            changed.append(key)
    return changed


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_lora_fine_tune_resume_reload_continue_and_stack(
    global_config_with_checkpoint: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
) -> None:
    pytest.importorskip("peft")
    cfg, url = global_config_with_checkpoint
    get_test_archive(url)
    cfg, pretrained_path, pretrained = _prepare_peft(cfg)

    # Fine-tune: pretrained weights, LoRA on the processor.
    fine_tune, _ = _train(
        cfg,
        {
            "source": {"_target_": LOCAL_SOURCE, "path": str(pretrained_path)},
            "loading": {"_target_": WEIGHTS_ONLY},
            "modifiers": [peft_stage()],
        },
    )
    run_dir = _run_dir(cfg, fine_tune)
    l_ckpt = _load(run_dir / "last.ckpt")
    record = l_ckpt["hyper_parameters"]["metadata"]["peft"]
    lora_keys = [key for key in l_ckpt["state_dict"] if ".lora_" in key]
    assert record["adapters"]["default"]["peft_type"] == "LORA"
    assert lora_keys
    assert all(key.startswith("model.model.processor.") for key in lora_keys)
    assert _base_changes(l_ckpt["state_dict"], pretrained) == []
    assert any(l_ckpt["state_dict"][key].abs().sum() > 0 for key in lora_keys if ".lora_B." in key)

    # The inference checkpoint holds merged weights and says so.
    inference_path = run_dir / "inference-last.ckpt"
    inference = _load(inference_path)
    assert not any(type(m).__module__.startswith("peft") for m in inference.modules())
    assert load_metadata(inference_path)["peft"]["merged"] is True

    # Resume the run through Lightning: the run's own stage rebuilds the adapters.
    _, resumed = _train(
        cfg,
        {"source": {"_target_": RUN_SOURCE, "run_id": run_dir.name, "fork": False}, "modifiers": [peft_stage()]},
        max_epochs=2,
    )
    assert resumed.start_step == l_ckpt["global_step"]
    assert _base_changes(_load(run_dir / "last.ckpt")["state_dict"], pretrained) == []

    # Someone else loads L with no PEFT config and keeps training its adapters.
    l_path = run_dir / "last.ckpt"
    continued, _ = _train(
        cfg,
        {"source": {"_target_": LOCAL_SOURCE, "path": str(l_path)}, "loading": {"_target_": WEIGHTS_ONLY}},
    )
    continued_ckpt = _load(_run_dir(cfg, continued) / "last.ckpt")
    assert continued_ckpt["hyper_parameters"]["metadata"]["peft"]["adapters"] == record["adapters"]

    # And stacks new adapters on top: L's are merged, one adapter level remains.
    stacked, _ = _train(
        cfg,
        {
            "source": {"_target_": LOCAL_SOURCE, "path": str(l_path)},
            "loading": {"_target_": WEIGHTS_ONLY},
            "modifiers": [peft_stage(r=4, lora_alpha=8, target_modules="all-linear")],
        },
    )
    stacked_ckpt = _load(_run_dir(cfg, stacked) / "last.ckpt")
    assert stacked_ckpt["hyper_parameters"]["metadata"]["peft"]["lineage"] == [record["adapters"]]
    assert not any(".base_layer.base_layer." in key for key in stacked_ckpt["state_dict"])


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_miss_fine_tune_trains_only_the_adapters(
    global_config_with_checkpoint: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
) -> None:
    """A method other than LoRA, chosen by its config class, on the integration model.

    PEFT sets the trainable parameters of the graph model only. Nothing outside it may
    train either, or the fine-tune would update weights no adapter config names.
    """
    pytest.importorskip("peft")
    cfg, url = global_config_with_checkpoint
    get_test_archive(url)
    cfg, pretrained_path, pretrained = _prepare_peft(cfg)

    trainer, record = _train(
        cfg,
        {
            "source": {"_target_": LOCAL_SOURCE, "path": str(pretrained_path)},
            "loading": {"_target_": WEIGHTS_ONLY},
            "modifiers": [peft_stage("peft.MissConfig", r=4, **PROCESSOR_ONLY)],
        },
    )

    trainable = [name for name, p in trainer.model.named_parameters() if p.requires_grad]
    assert trainable
    assert all(name.startswith("model.model.processor.") and ".miss_block." in name for name in trainable)
    assert all(torch.isfinite(torch.tensor(record.losses)))
    ckpt = _load(_run_dir(cfg, trainer) / "last.ckpt")
    assert ckpt["hyper_parameters"]["metadata"]["peft"]["adapters"]["default"]["peft_type"] == "MISS"
    assert _base_changes(ckpt["state_dict"], pretrained) == []
