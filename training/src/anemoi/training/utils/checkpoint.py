# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import copy
import io
import logging
import pickle
from pathlib import Path
from typing import Any

import torch
from omegaconf import open_dict
from pytorch_lightning import Callback, LightningModule, Trainer

from anemoi.models.migrations import Migrator
from anemoi.models.preprocessing.imputer import BaseImputer
from anemoi.utils.checkpoints import save_metadata

LOGGER = logging.getLogger(__name__)


def clear_imputer_runtime_state(model: torch.nn.Module) -> None:
    """Clear imputer state before serialising a model."""
    for module in model.modules():
        if isinstance(module, BaseImputer):
            module.nan_locations = None
            module.loss_mask_training = None


def load_and_prepare_model(
    lightning_checkpoint_path: str,
    graph_path: Path | str | None = None,
) -> tuple[torch.nn.Module, dict]:
    """Load the lightning checkpoint and extract the pytorch model and its metadata.

    Parameters
    ----------
    lightning_checkpoint_path : str
        path to lightning checkpoint.
    graph_path : Path | str | None, optional
        path to a graph file. The model builds its graph from the training config; if given, it loads
        this graph instead (``system.input.graph`` is set to it and ``graph.nodes`` cleared), e.g. when
        the datasets the config builds the graph from are not available. Gridded datasets only. The
        graph is not checked against the checkpoint beyond the presence of the required nodes.

    Returns
    -------
    tuple[torch.nn.Module, dict]
        pytorch model, metadata.

    """
    from hydra.utils import get_class, instantiate

    # memory-mapped: only the hyperparameters are needed here, not the weights
    hyper_parameters = torch.load(
        lightning_checkpoint_path,
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )["hyper_parameters"]

    config = hyper_parameters["config"]
    overrides = {}
    if graph_path is not None:
        # Existing-graph mode: with no nodes in the graph config, the model loads system.input.graph
        config = copy.deepcopy(config)
        with open_dict(config):
            config.system.input.graph = str(graph_path)
            config.graph.nodes = None
        overrides["config"] = config
    # The task is not stored with the hyperparameters (it holds runtime objects): build it from the
    # config, as the trainer does.
    overrides["task"] = instantiate(config.task)

    training_method_cls = get_class(config.training.method._target_)

    module = training_method_cls.load_from_checkpoint(lightning_checkpoint_path, weights_only=False, **overrides)
    model = module.model

    metadata = dict(**model.metadata)
    model.metadata = None
    model.config = None

    return model, metadata


def save_inference_checkpoint(
    model: torch.nn.Module,
    metadata: dict,
    save_path: Path | str,
    supporting_arrays: dict | None = None,
) -> Path:
    """Save a pytorch checkpoint for inference with the model metadata.

    Parameters
    ----------
    model : torch.nn.Module
        Pytorch model.
    metadata : dict
        Anemoi Metadata to inject into checkpoint.
    save_path : Path | str
        File path of the anemoi inference checkpoint to write.
    supporting_arrays : dict | None, optional
        Supporting arrays to inject into checkpoint.

    Returns
    -------
    Path
        Path to saved checkpoint.
    """
    inference_filepath = Path(save_path)

    from anemoi.training.checkpoint.modifiers.peft import has_adapters

    if has_adapters(model):
        # Inference checkpoints carry merged weights, so loading them needs no peft.
        from anemoi.training.checkpoint.modifiers.peft import merged_copy_on_cpu

        model = merged_copy_on_cpu(model)
        if "peft" in metadata:
            metadata = {**metadata, "peft": {**metadata["peft"], "merged": True}}
    torch.save(model, inference_filepath)
    save_metadata(inference_filepath, metadata, supporting_arrays=supporting_arrays)
    return inference_filepath


class LoggingUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> str:
        if "anemoi.training" in module:
            msg = (
                f"anemoi-training Pydantic schemas found in model's metadata: "
                f"({module}, {name}) Please review Pydantic schemas to avoid this."
            )
            raise ValueError(msg)
        return super().find_class(module, name)


def check_classes(model: torch.nn.Module) -> None:
    buffer = io.BytesIO()
    pickle.dump(model, buffer)
    buffer.seek(0)
    _ = LoggingUnpickler(buffer).load()


def _checkpoint_node_coordinates(graph_data: Any) -> dict[str, torch.Tensor]:
    """Return the node coordinates of the graph stored in a checkpoint, by node set.

    Checkpoints saved before anemoi-training 0.18.1 store the graph as the ``graph_data``
    hyperparameter. It is one fused ``HeteroData``, or one ``HeteroData`` for each dataset.
    In a graph for one dataset, the node set ``data`` is the grid of that dataset.
    """
    from torch_geometric.data import HeteroData

    if isinstance(graph_data, HeteroData):
        graphs = {None: graph_data}
    elif isinstance(graph_data, dict) and graph_data and all(isinstance(g, HeteroData) for g in graph_data.values()):
        graphs = graph_data
    else:
        return {}

    coordinates = {}
    for dataset_name, graph in graphs.items():
        for node_name in graph.node_types:
            x = getattr(graph[node_name], "x", None)
            if not isinstance(x, torch.Tensor):
                continue
            name = dataset_name if dataset_name is not None and node_name == "data" else node_name
            coordinates.setdefault(name, x)
    return coordinates


def check_node_coordinates_match_checkpoint(model: torch.nn.Module, checkpoint: dict[str, Any]) -> None:
    """Raise if the model's graph has its nodes in a different order from the checkpoint's graph.

    The trainable node and edge tensors load from the checkpoint, but the model builds
    its graph again from the config. If the new graph has the same nodes in a different
    order, the tensors load without an error and the model is incorrect. For example,
    graphs built before anemoi-graphs used a stable sort have a different order of
    icosahedral nodes.

    Only checkpoints that store the graph (the ``graph_data`` hyperparameter, before
    anemoi-training 0.18.1) can be checked. For other checkpoints, this function does
    nothing.

    A node set with a different number of nodes is a different mesh, not a different
    order. This function ignores it. The load skips or rejects the tensors with a
    different shape.

    Parameters
    ----------
    model : torch.nn.Module
        The training module, built from the current graph.
    checkpoint : dict[str, Any]
        The checkpoint that loads into the model.

    Raises
    ------
    CheckpointIncompatibleError
        If the node coordinates of one or more node sets are different.
    """
    stored_coordinates = _checkpoint_node_coordinates(checkpoint.get("hyper_parameters", {}).get("graph_data"))
    if not stored_coordinates:
        return

    geometry = next(
        (m.static_graph_geometry for m in model.modules() if hasattr(m, "static_graph_geometry")),
        None,
    )
    if geometry is None:
        return

    mismatched = []
    for name, stored in stored_coordinates.items():
        try:
            current = geometry.coordinates(name)
        except KeyError:
            continue
        if stored.shape != current.shape:
            continue
        stored_f64 = stored.detach().cpu().to(torch.float64)
        current_f64 = current.detach().cpu().to(torch.float64)
        n_rows = int((~torch.isclose(stored_f64, current_f64, atol=1e-6).all(dim=-1)).sum())
        if n_rows:
            mismatched.append(f"{name}: {n_rows}/{current.shape[0]} nodes differ")

    if mismatched:
        from anemoi.training.checkpoint.exceptions import CheckpointIncompatibleError

        msg = (
            "The nodes of the graph are different from the nodes of the graph stored in the checkpoint:\n  "
            + "\n  ".join(mismatched)
            + "\nThe graph was probably built again with a different node order. Set `system.input.graph` to "
            "the graph file that the checkpoint was trained with, and do not set `graph.overwrite`. To get "
            "the graph file from the checkpoint, do this:\n"
            "    ckpt = torch.load(<checkpoint>, weights_only=False, map_location='cpu')\n"
            "    torch.save(ckpt['hyper_parameters']['graph_data'], <graph file>)"
        )
        raise CheckpointIncompatibleError(msg, details={"mismatched_node_coordinates": mismatched})


class RegisterMigrations(Callback):
    """Callback that register all existing migrations to a checkpoint before storing it."""

    def __init__(self):
        self.migrator = Migrator()

    def on_save_checkpoint(
        self,
        trainer: Trainer,  # noqa: ARG002
        pl_module: LightningModule,  # noqa: ARG002
        checkpoint: dict[str, Any],
    ) -> None:
        self.migrator.register_migrations(checkpoint)
