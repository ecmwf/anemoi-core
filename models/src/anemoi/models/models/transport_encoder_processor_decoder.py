# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import functools
import logging
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import Optional

import einops
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torch.distributed.distributed_c10d import ProcessGroup
from torch_geometric.data import HeteroData

from anemoi.models.data import Batch
from anemoi.models.data.flat import FlatSource
from anemoi.models.distributed.graph import gather_tensor
from anemoi.models.distributed.graph import shard_tensor
from anemoi.models.distributed.shapes import DatasetShardSizes
from anemoi.models.distributed.shapes import GraphShardInfo
from anemoi.models.distributed.shapes import ShardSizes
from anemoi.models.distributed.shapes import get_shard_sizes
from anemoi.models.models.encoder_processor_decoder import AnemoiModelEncProcDec
from anemoi.models.models.encoder_processor_decoder import gathered_batch_sizes
from anemoi.models.models.encoder_processor_decoder import latlons_to_sincos
from anemoi.models.transport import EdmSettings
from anemoi.models.transport import NoiseConditioningSettings
from anemoi.models.transport import get_transport_model_objective
from anemoi.models.transport.objectives import condition_batch_shape
from anemoi.utils.config import DotDict

if TYPE_CHECKING:
    from anemoi.models.data.sources import BaseTemplate
    from anemoi.models.data.sources.base import Source

LOGGER = logging.getLogger(__name__)


def _join_blocks(
    first: torch.Tensor,
    first_sizes: Sequence[int],
    second: torch.Tensor,
    second_sizes: Sequence[int],
) -> torch.Tensor:
    """Join two sets of rows block by block: each ``(sample, member)`` block's rows of ``first``, then of ``second``."""
    blocks = []
    for first_block, second_block in zip(first.split(list(first_sizes)), second.split(list(second_sizes)), strict=True):
        blocks.extend((first_block, second_block))
    return torch.cat(blocks, dim=0)


def _template_to(template: "BaseTemplate", device: torch.device) -> "BaseTemplate":
    """Return ``template`` with its node tensors (coordinates, timedeltas) on ``device``."""

    def move(value):
        if isinstance(value, list):
            return [item.to(device) for item in value]
        return value.to(device)

    fields = {name: move(getattr(template, name)) for name in ("coordinates", "timedeltas") if hasattr(template, name)}
    return replace(template, **fields)


def _second_blocks(joined: torch.Tensor, first_sizes: Sequence[int], second_sizes: Sequence[int]) -> torch.Tensor:
    """Return the rows of ``second`` from rows joined by :func:`_join_blocks`."""
    sizes = [size for pair in zip(first_sizes, second_sizes, strict=True) for size in pair]
    return torch.cat(joined.split(sizes)[1::2], dim=0)


def _same_points(first: torch.Tensor, second: torch.Tensor, atol: float = 1e-5) -> bool:
    """Whether two ``(num_nodes, 2)`` sets of (latitude, longitude) radians are the same points, node by node.

    The points are compared as unit vectors, so longitudes that differ by a full turn, and any longitude
    at a pole, are the same point.
    """
    if first.shape != second.shape:
        return False

    def unit_vectors(coordinates: torch.Tensor) -> torch.Tensor:
        latitudes, longitudes = coordinates.double().unbind(-1)
        return torch.stack(
            [latitudes.cos() * longitudes.cos(), latitudes.cos() * longitudes.sin(), latitudes.sin()], dim=-1
        )

    return torch.allclose(unit_vectors(first), unit_vectors(second), rtol=0, atol=atol)


class AnemoiTransportModelEncProcDec(AnemoiModelEncProcDec):
    """Encoder-processor-decoder model conditioned on diffusion noise level or flow-matching time."""

    # What the model learns, which sets how training prepares its targets: the future state itself.
    prediction_mode: ClassVar[str] = "state"

    def __init__(
        self,
        *,
        model_config: DictConfig,
        static_graph_data: HeteroData,
        dynamic_graph_config: DotDict,
        data_indices: dict,
        statistics: dict,
        n_step_input: dict[str, int],
        n_step_output: dict[str, int],
    ) -> None:

        model_config = DotDict(model_config)

        transport_params = model_config.model.transport
        self.noise_conditioning = NoiseConditioningSettings.from_config(transport_params)
        self.edm = EdmSettings.from_config(transport_params)
        self.noise_channels = self.noise_conditioning.channels
        self.noise_cond_dim = self.noise_conditioning.cond_dim
        self.inference_defaults = transport_params.get("inference_defaults", {})
        self.transport_model_objective = get_transport_model_objective(transport_params.objective, self.edm)

        super().__init__(
            model_config=model_config,
            static_graph_data=static_graph_data,
            dynamic_graph_config=dynamic_graph_config,
            data_indices=data_indices,
            statistics=statistics,
            n_step_input=n_step_input,
            n_step_output=n_step_output,
        )

        self._assert_no_boundings()

        self.noise_embedder = instantiate(transport_params.noise_embedder)
        self.noise_cond_mlp = self._create_noise_conditioning_mlp()

    def _assert_no_boundings(self) -> None:
        """Reject configured output bounds.

        The network outputs EDM's pre-combination field or the flow-matching velocity. Bounds belong on
        the predicted state, which is built from that output afterwards.
        """
        bounded = [name for name, bounding in self.boundings.items() if len(bounding) > 0]
        if bounded:
            raise ValueError(f"Bounding is not supported for transport models, but it is configured for {bounded}.")

    def _calculate_input_dim(self, dataset_name: str) -> int:
        input_dim = super()._calculate_input_dim(dataset_name)
        if dataset_name not in self.dataset2decoder:
            # A dataset the model only reads is encoded from its input history alone.
            return input_dim
        input_dim += super()._calculate_output_dim(dataset_name)  # noisy target
        if not self.is_dataset_static.get(dataset_name, True):
            input_dim += 1  # flag: 1 on a noisy-target row, 0 on a history row
        return input_dim

    def _calculate_target_dim(self, dataset_name: str) -> int:
        target_dim = super()._calculate_target_dim(dataset_name)
        if dataset_name not in self.dataset2decoder:
            return target_dim
        if "encoded_data" not in self._decoder_target_feature_names(dataset_name):
            # In addition to the deterministic decoder inputs (output-time
            # target features), the transport decoder
            # consumes the noisy target values at the target locations.
            target_dim += super()._calculate_output_dim(dataset_name)
        return target_dim

    def _decoder_target_feature_names(self, dataset_name: str) -> set[str]:
        decoder_name = self.dataset2decoder[dataset_name]
        return {feature.name for feature in self.decoders_target_input[decoder_name].features}

    def _create_noise_conditioning_mlp(self) -> nn.Sequential:
        mlp = nn.Sequential()
        mlp.add_module("linear1_no_gradscaling", nn.Linear(self.noise_channels, self.noise_channels))
        mlp.add_module("activation", nn.SiLU())
        mlp.add_module("linear2_no_gradscaling", nn.Linear(self.noise_channels, self.noise_cond_dim))
        return mlp

    def _assemble_transport_input(
        self,
        x: "Source",
        noisy_target: "Source",
        batch_size: int,
        model_comm_group: ProcessGroup | None = None,
        dataset_name: str | None = None,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor | None, ShardSizes, tuple[int, ...] | None, torch.Tensor | None
    ]:
        """Build the encoder rows of one dataset from its history ``x`` and its noisy target ``noisy_target``.

        A gridded dataset has the same nodes at input and target time, so each row holds both:
        ``[history | noisy target | coordinates | ...]``. A tabular dataset has different nodes, so
        each ``(sample, member)`` block holds its history rows, ``[history | 0 | ... | flag 0]``,
        followed by its noisy-target rows, ``[0 | noisy target | ... | flag 1]``. The coordinates are
        left out for a dataset that a 'concat_channels' encoder concatenates to the rows of an earlier source dataset.
        """
        assert dataset_name is not None, "dataset_name must be provided when using multiple datasets."

        x_flat = x.flatten()
        noisy_target_flat = noisy_target.flatten()
        if x.is_tabular:
            nodes, values, flag = self._history_and_noisy_target_rows(x_flat, noisy_target_flat)
        else:
            if not torch.equal(x_flat.coordinates, noisy_target_flat.coordinates):
                raise AssertionError("Input and noisy target coordinates must match for gridded transport data.")
            nodes = x_flat
            values = torch.cat([x_flat.values.to(noisy_target_flat.values.dtype), noisy_target_flat.values], dim=-1)
            flag = None

        grid_shard_sizes = nodes.shard_sizes
        inputs = [values]
        if self._with_coordinates(dataset_name):
            inputs.append(latlons_to_sincos(nodes.coordinates))
        dynamic_node_attributes = self._encode_dynamic_node_attributes(dataset_name, nodes)
        if dynamic_node_attributes is not None:
            inputs.append(dynamic_node_attributes.to(device=values.device, dtype=values.dtype))

        if dataset_name in self.node_attributes:
            node_attributes_data = self.node_attributes(dataset_name, batch_size=batch_size).to(values.device)
            # The attributes cover every node; a sharded dataset holds only this rank's share.
            num_nodes = sum(grid_shard_sizes) if grid_shard_sizes is not None else values.shape[0]
            if node_attributes_data.shape[0] != num_nodes:
                msg = (
                    "Trainable node attributes are not implemented for dynamic sparse transport nodes. "
                    f"Dataset '{dataset_name}' has {num_nodes} encoder nodes, "
                    f"but static node attributes provide {node_attributes_data.shape[0]} rows."
                )
                raise NotImplementedError(msg)
            if grid_shard_sizes is not None:
                node_attributes_data = shard_tensor(node_attributes_data, 0, grid_shard_sizes, model_comm_group)
            inputs.append(node_attributes_data)

        if flag is not None:
            inputs.append(flag)
        x_data_latent = torch.cat(inputs, dim=-1)

        x_skip = None
        if self._residual_with_input(dataset_name):
            x_skip = self.residual[dataset_name](
                x.values,
                grid_shard_sizes=grid_shard_sizes,
                model_comm_group=model_comm_group,
                n_step_output=self.n_step_output[dataset_name],
            )

        # Gather the coordinates so the encoder graph is built on all nodes, as in the base model.
        batch_sizes = gathered_batch_sizes(nodes.batch_sizes, grid_shard_sizes)
        data_coords = nodes.coordinates
        timedeltas = nodes.timedeltas
        if grid_shard_sizes is not None:
            data_coords = gather_tensor(data_coords, dim=0, sizes=grid_shard_sizes, mgroup=model_comm_group)
            if timedeltas is not None:
                timedeltas = gather_tensor(timedeltas, dim=0, sizes=grid_shard_sizes, mgroup=model_comm_group)

        return (
            data_coords,
            x_data_latent,
            x_skip,
            grid_shard_sizes,
            batch_sizes,
            timedeltas,
        )

    @staticmethod
    def _history_and_noisy_target_rows(
        x_flat: FlatSource, noisy_target_flat: FlatSource
    ) -> tuple[FlatSource, torch.Tensor, torch.Tensor]:
        """Stack a tabular dataset's history nodes and noisy-target nodes, block by block.

        Returns the stacked nodes, their values ``[history | noisy target]`` with zeros in the
        part a row does not have, and the flag column (1 on noisy-target rows).
        """
        history = x_flat.values.to(noisy_target_flat.values.dtype)
        noisy_target = noisy_target_flat.values
        n_history, n_target = history.shape[0], noisy_target.shape[0]
        history_rows = torch.cat([history, history.new_zeros(n_history, noisy_target.shape[-1])], dim=-1)
        target_rows = torch.cat([noisy_target.new_zeros(n_target, history.shape[-1]), noisy_target], dim=-1)

        history_sizes, target_sizes = x_flat.batch_sizes, noisy_target_flat.batch_sizes
        values = _join_blocks(history_rows, history_sizes, target_rows, target_sizes)
        flag = _join_blocks(history.new_zeros(n_history, 1), history_sizes, history.new_ones(n_target, 1), target_sizes)

        if (x_flat.shard_sizes is None) != (noisy_target_flat.shard_sizes is None):
            raise ValueError("The history and the noisy target of a tabular dataset must be sharded alike.")
        shard_sizes = None
        if x_flat.shard_sizes is not None:
            shard_sizes = [a + b for a, b in zip(x_flat.shard_sizes, noisy_target_flat.shard_sizes, strict=True)]

        nodes = FlatSource(
            values=None,
            coordinates=_join_blocks(x_flat.coordinates, history_sizes, noisy_target_flat.coordinates, target_sizes),
            device=noisy_target_flat.device,
            shard_sizes=shard_sizes,
            batch_sizes=tuple(a + b for a, b in zip(history_sizes, target_sizes, strict=True)),
            timedeltas=_join_blocks(x_flat.timedeltas, history_sizes, noisy_target_flat.timedeltas, target_sizes),
        )
        return nodes, values, flag

    def _residual_with_input(self, dataset_name: str) -> bool:
        """Whether the residual connection of ``dataset_name`` is computed with its encoder input.

        It is, when the dataset has one: it is added to the dataset's prognostic outputs.
        """
        return dataset_name in self.residual

    def _assemble_output(self, x_out: torch.Tensor, x_skip, target: "Source", dtype: torch.dtype, dataset_name: str):
        # The transport network predicts the noisy target itself, so the output takes its shape and variables.
        # A configured residual connection is added to its prognostic variables, as in the base model.
        pred = target.template().unflatten(x_out.to(dtype=torch.promote_types(dtype, torch.float32)))
        return self._add_residual(pred, x_skip, dataset_name)

    def _embed_noise_conditioning(self, sigma: torch.Tensor) -> torch.Tensor:
        """Embed the noise level or time, and pass it through the conditioning MLP.

        Both run in float32 also under mixed precision: bfloat16 keeps a noise level or time only
        to about 0.4 %, too coarse for the higher embedding frequencies. The result is handed on
        in the autocast dtype, the dtype the layers reading it compute in. Assumes the embedder
        and the MLP keep float32 weights, as they do under mixed precision.
        """
        device_type = sigma.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            sigma = sigma.to(torch.promote_types(sigma.dtype, torch.float32))
            embedding = self.noise_cond_mlp(self.noise_embedder(sigma))
        if torch.is_autocast_enabled(device_type):
            embedding = embedding.to(torch.get_autocast_dtype(device_type))
        return embedding

    def _embed_condition_per_member(self, condition: dict[str, torch.Tensor]) -> torch.Tensor:
        """Embed the noise level or time once, as one row per ``(sample, member)``.

        Transport uses one noise level or time per sample and ensemble member, shared across datasets and
        output steps. The training objectives build the condition that way, so it is read from the first
        dataset. The rows run sample by sample and, within a sample, member by member: the order in which
        the sources flatten their nodes.
        """
        condition_batch_shape(condition)
        condition_base = next(iter(condition.values()))[:, 0, :, 0]
        embedding = self._embed_noise_conditioning(condition_base)
        return embedding.reshape(-1, embedding.shape[-1])

    @staticmethod
    def _repeat_rows(rows: torch.Tensor, block_sizes: Sequence[int]) -> torch.Tensor:
        """Repeat row ``i`` ``block_sizes[i]`` times, giving one conditioning vector per node or edge."""
        if len(block_sizes) != rows.shape[0]:
            msg = (
                f"Expected one block size per (sample, member) row, got {len(block_sizes)} block sizes "
                f"for {rows.shape[0]} rows."
            )
            raise ValueError(msg)
        counts = torch.as_tensor(list(block_sizes), device=rows.device)
        return torch.repeat_interleave(rows, counts, dim=0)

    def _node_conditioning(
        self,
        rows: torch.Tensor,
        view: "Source",
        model_comm_group: Optional[ProcessGroup],
    ) -> torch.Tensor:
        """Conditioning over the nodes of ``view``, split across the model group like them."""
        shard_sizes, batch_sizes = view.template().flat_sizes()
        if shard_sizes is not None and len(shard_sizes) > 1:
            # Model sharding permits one sample and member, so the nodes of all ranks form one block.
            block_sizes = [sum(shard_sizes)] * rows.shape[0]
        elif view.is_tabular:
            block_sizes = batch_sizes
        else:
            grid_size = view.values.shape[view.layout.axis("grid", ndim=view.values.ndim)]
            block_sizes = [grid_size] * rows.shape[0]
        conditioning = self._repeat_rows(rows, block_sizes)
        if shard_sizes is not None:
            conditioning = shard_tensor(conditioning, 0, shard_sizes, model_comm_group)
        return conditioning

    def _hidden_conditioning(
        self,
        rows: torch.Tensor,
        hidden_name: str,
        model_comm_group: Optional[ProcessGroup],
    ) -> torch.Tensor:
        """Conditioning over all nodes of the hidden mesh ``hidden_name``, split evenly across the model group."""
        conditioning = self._repeat_rows(rows, [self.graph_geometry.num_nodes[hidden_name]] * rows.shape[0])
        shard_sizes = get_shard_sizes(conditioning, 0, model_comm_group=model_comm_group)
        return shard_tensor(conditioning, 0, shard_sizes, model_comm_group)

    def _edge_conditioning(
        self,
        rows: torch.Tensor,
        dataset_name: str,
        hidden_name: str,
    ) -> dict[tuple[str, str, str], torch.Tensor]:
        """Conditioning over the encoder, decoder and processor edges of ``dataset_name``.

        The current mappers and processor condition their nodes only; this serves layers that condition
        their edges.
        """
        edge_sets = (
            (dataset_name, "to", hidden_name),
            (hidden_name, "to", dataset_name),
            (hidden_name, "to", hidden_name),
        )
        return {
            edges: self._repeat_rows(rows, [self.graph_geometry.num_edges[edges]] * rows.shape[0])
            for edges in edge_sets
        }

    def _build_conditioning_kwargs(
        self,
        x: Batch,
        noisy_target: Batch,
        condition: dict[str, torch.Tensor],
        model_comm_group: Optional[ProcessGroup] = None,
    ) -> tuple[dict[str, dict], dict[str, torch.Tensor], dict[str, dict]]:
        rows = self._embed_condition_per_member(condition)

        # The hidden-node conditioning is built once per hidden mesh and shared by the datasets using it.
        hidden_conditioning: dict[str, torch.Tensor] = {}

        def conditioning_of_hidden(hidden_name: str) -> torch.Tensor:
            if hidden_name not in hidden_conditioning:
                hidden_conditioning[hidden_name] = self._hidden_conditioning(rows, hidden_name, model_comm_group)
            return hidden_conditioning[hidden_name]

        fwd_mapper_kwargs, bwd_mapper_kwargs = {}, {}
        for dataset_name, target_view in noisy_target.items():
            c_target = self._node_conditioning(rows, target_view, model_comm_group)
            c_hidden = conditioning_of_hidden(self.dataset2hidden[dataset_name])

            # Conditioning enters each mapper with the same node layout as its features: the encoder
            # of a tabular dataset sees its history nodes and its noisy-target nodes, block by block.
            c_encoder = c_target
            if dataset_name in x and x[dataset_name].is_tabular:
                history_view = x[dataset_name]
                c_history = self._node_conditioning(rows, history_view, model_comm_group)
                c_encoder = _join_blocks(
                    c_history,
                    history_view.template().flat_sizes()[1],
                    c_target,
                    target_view.template().flat_sizes()[1],
                )

            fwd_mapper_kwargs[dataset_name] = {"cond": (c_encoder, c_hidden)}
            bwd_mapper_kwargs[dataset_name] = {"cond": (c_hidden, c_target)}

        # A dataset the model only reads has no noisy target: its encoder sees its history nodes alone.
        for dataset_name, history_view in x.items():
            if dataset_name in noisy_target:
                continue
            c_history = self._node_conditioning(rows, history_view, model_comm_group)
            fwd_mapper_kwargs[dataset_name] = {
                "cond": (c_history, conditioning_of_hidden(self.dataset2hidden[dataset_name])),
            }

        dataset_names = list(dict.fromkeys([*x.keys(), *noisy_target.keys()]))
        processor_kwargs = {"cond": conditioning_of_hidden(self._get_active_hidden_name(dataset_names))}
        return fwd_mapper_kwargs, processor_kwargs, bwd_mapper_kwargs

    def forward(
        self,
        x: Batch,
        noisy_target: Batch,
        condition: dict[str, torch.Tensor],
        model_comm_group: Optional[ProcessGroup] = None,
        target_forcings: Optional[Batch] = None,
        **kwargs,
    ) -> Batch:
        network = functools.partial(
            self._forward_transport_network,
            model_comm_group=model_comm_group,
            target_forcings=target_forcings,
            **kwargs,
        )
        return self.transport_model_objective.forward(network, x, noisy_target, condition)

    def _forward_transport_network(
        self,
        batch: Batch,
        noisy_target: Batch,
        condition: dict[str, torch.Tensor],
        model_comm_group: Optional[ProcessGroup] = None,
        target_forcings: Optional[Batch] = None,
        **kwargs,
    ) -> Batch:
        # Multi-dataset case
        dataset_names = list(batch.keys())

        # Extract and validate batch & ensemble sizes across datasets
        batch_size = batch.batch_size
        ensemble_size = batch.ensemble_size

        bse = batch_size * ensemble_size  # batch and ensemble dimensions are merged
        in_out_sharded = self._resolve_in_out_sharded(batch)
        for dataset_name in dataset_names:
            self._assert_valid_sharding(batch_size, ensemble_size, in_out_sharded[dataset_name], model_comm_group)

        # Embed the current noise level or time and pass it to the conditional layers.
        fwd_mapper_kwargs, processor_kwargs, bwd_mapper_kwargs = self._build_conditioning_kwargs(
            batch, noisy_target, condition, model_comm_group=model_comm_group
        )

        # Process each dataset through its corresponding encoder
        hidden_name = self._get_active_hidden_name(dataset_names)
        dataset_latents = {}
        x_skip_dict: dict[str, torch.Tensor | None] = {}
        x_data_latent_dict = {}

        hidden_coordinates = self._hidden_coordinates(hidden_name).to(batch.device)
        hidden_coordinates_batched = einops.repeat(hidden_coordinates, "n f -> (repeat n) f", repeat=bse)
        hidden_batch_sizes = (hidden_coordinates.shape[0],) * bse
        x_hidden_latent = latlons_to_sincos(hidden_coordinates)
        x_hidden_latent = einops.repeat(x_hidden_latent, "n f -> (repeat n) f", repeat=bse)
        hidden_trainable_parameters = self.node_attributes(hidden_name, batch_size=bse)
        if hidden_trainable_parameters is not None:
            x_hidden_latent = torch.cat([x_hidden_latent, hidden_trainable_parameters], dim=-1)
        shard_sizes_hidden = get_shard_sizes(x_hidden_latent, 0, model_comm_group=model_comm_group)
        x_hidden_latent = shard_tensor(x_hidden_latent, 0, shard_sizes_hidden, model_comm_group)

        # Encoders run as in the deterministic model: in config order, each over its source
        # datasets, with the noisy target as part of the rows of each predicted dataset.
        for encoder_name, source_datasets in self.encoder2datasets.items():
            sources = []
            for dataset_name in source_datasets:
                if dataset_name not in batch:
                    continue

                if dataset_name in noisy_target:
                    assembled = self._assemble_transport_input(
                        batch[dataset_name],
                        noisy_target[dataset_name],
                        batch_size=bse,
                        model_comm_group=model_comm_group,
                        dataset_name=dataset_name,
                    )
                else:
                    # A dataset the model only reads is encoded from its input history alone.
                    assembled = self._assemble_input(
                        batch[dataset_name],
                        batch_size=bse,
                        model_comm_group=model_comm_group,
                        dataset_name=dataset_name,
                    )
                source = self._encoder_source_from_rows(
                    dataset_name,
                    assembled,
                    batch_size=bse,
                    hidden_coordinates=hidden_coordinates,
                    hidden_coordinates_batched=hidden_coordinates_batched,
                    hidden_batch_sizes=hidden_batch_sizes,
                    shard_sizes_hidden=shard_sizes_hidden,
                    model_comm_group=model_comm_group,
                )
                x_skip_dict[dataset_name] = source.x_skip
                sources.append(source)

            if not sources:
                continue

            dataset_latents.update(
                self._encode_sources(
                    encoder_name,
                    sources,
                    x_hidden_latent=x_hidden_latent,
                    x_data_latent_dict=x_data_latent_dict,
                    batch_size=bse,
                    model_comm_group=model_comm_group,
                    mapper_kwargs=fwd_mapper_kwargs,
                )
            )

        # Decoder features read the encoded rows of a tabular dataset at its target nodes only.
        for dataset_name, encoded in x_data_latent_dict.items():
            if batch[dataset_name].is_tabular and dataset_name in noisy_target:
                x_data_latent_dict[dataset_name] = _second_blocks(
                    encoded,
                    batch[dataset_name].template().flat_sizes()[1],
                    noisy_target[dataset_name].template().flat_sizes()[1],
                )

        # Combine all dataset latents
        x_latent = self.latent_aggregator(x_hidden_latent, dataset_latents)

        # Processor
        (
            processor_edge_attr,
            processor_edge_index,
            proc_edge_shard_sizes,
        ) = self.processor_graph_provider[hidden_name].get_edges(
            src_coords=hidden_coordinates,
            dst_coords=hidden_coordinates,
            batch_size=bse,
            model_comm_group=model_comm_group,
        )
        processor_edge_attr = processor_edge_attr.to(device=x_latent.device, dtype=x_latent.dtype)
        processor_edge_index = processor_edge_index.to(x_latent.device)

        x_latent_proc = self.processor(
            x=x_latent,
            batch_size=bse,
            shard_info=GraphShardInfo(nodes=shard_sizes_hidden, edges=proc_edge_shard_sizes),
            edge_attr=processor_edge_attr,
            edge_index=processor_edge_index,
            model_comm_group=model_comm_group,
            **processor_kwargs,
        )

        if self.latent_skip:
            # Processor skip connection
            x_latent_proc = x_latent_proc + x_latent

        # Decoder
        out_batch = noisy_target
        for dataset_name in self.target_datasets:
            target_feature_names = self._decoder_target_feature_names(dataset_name)
            decoder_target_view = noisy_target[dataset_name]
            if "target_forcings" in target_feature_names:
                if target_forcings is None or dataset_name not in target_forcings:
                    msg = (
                        f"Dataset '{dataset_name}' configures the 'target_forcings' decoder feature; "
                        "a 'target_forcings' batch with the output-time forcings is required."
                    )
                    raise ValueError(msg)
                decoder_target_view = target_forcings[dataset_name]

            target_coords, target_data_latent, shard_sizes_target, target_batch_sizes, target_timedeltas = (
                self._assemble_target(
                    batch[dataset_name],
                    x_data_latent_dict.get(dataset_name),
                    decoder_target_view,
                    # Only the layout of the target nodes is read here (coordinates, sizes, time offsets).
                    noisy_target[dataset_name].template(),
                    batch_size=bse,
                    model_comm_group=model_comm_group,
                    dataset_name=dataset_name,
                )
            )
            if "encoded_data" not in target_feature_names:
                # The transport decoder also takes the noisy target at the target nodes.
                conditioned_target_data = noisy_target[dataset_name].flatten().values
                conditioned_target_data = conditioned_target_data.to(
                    device=target_data_latent.device,
                    dtype=target_data_latent.dtype,
                )
                target_data_latent = torch.cat([conditioned_target_data, target_data_latent], dim=-1)

            x_out = self._decode_rows(
                dataset_name,
                x_latent_proc,
                (target_coords, target_data_latent, shard_sizes_target, target_batch_sizes, target_timedeltas),
                batch_size=bse,
                hidden_coordinates=hidden_coordinates,
                hidden_coordinates_batched=hidden_coordinates_batched,
                hidden_batch_sizes=hidden_batch_sizes,
                shard_sizes_hidden=shard_sizes_hidden,
                edge_dtype=x_latent.dtype,
                keep_x_dst_sharded=in_out_sharded[dataset_name],
                model_comm_group=model_comm_group,
                mapper_kwargs=bwd_mapper_kwargs[dataset_name],
            )

            target_view = noisy_target[dataset_name]
            out_view = self._assemble_output(
                x_out,
                x_skip_dict.get(dataset_name),
                target_view,
                target_view.dtype,
                dataset_name,
            )
            out_batch = out_batch.replace(dataset_name, out_view)

        return out_batch

    def _sampled_to_physical(
        self,
        sampled: Batch,
        x: Batch,
        post_processors: nn.ModuleDict,
        model_comm_group: Optional[ProcessGroup] = None,
        **kwargs,
    ) -> Batch:
        """Turn the sampled field into the prediction in physical units.

        Parameters
        ----------
        sampled : Batch
            Normalised sample in model-output variables.
        x : Batch
            Normalised inputs the sample was drawn from.
        post_processors : nn.ModuleDict
            Post-processing module.
        model_comm_group : Optional[ProcessGroup]
            Process group for distributed training.
        **kwargs
            Additional parameters for subclasses.

        Returns
        -------
        Batch
            The prediction, still split across ``model_comm_group`` like the sample.
        """
        del x, model_comm_group, kwargs
        return sampled.with_sources(
            {name: post_processors[name](source, in_place=False) for name, source in sampled.items()},
        )

    def _sampling_variables(self, dataset_name: str) -> list[str]:
        """The variables the model predicts for ``dataset_name``, in its output order."""
        return list(self.data_indices[dataset_name].model.output.ordered_names)

    def _sampling_statistics(self, dataset_name: str) -> dict:
        """The statistics of the predicted variables of ``dataset_name``, in its output order."""
        variables = self._sampling_variables(dataset_name)
        name_to_index = self.data_indices[dataset_name].name_to_index
        positions = [name_to_index[name] for name in variables]
        return {key: values[positions] for key, values in self.statistics[dataset_name].items()}

    def _sampling_templates(self, target_template: dict[str, "BaseTemplate"], x: Batch) -> dict[str, "BaseTemplate"]:
        """Describe the sampled fields: the templates' nodes, layout and sizes, with the model's output variables.

        Only decoded datasets are sampled. The templates' nodes are moved to the device of the matching input.
        """
        templates = {}
        for name, template in target_template.items():
            if name not in self.target_datasets:
                continue
            template = _template_to(
                template.with_variables(self._sampling_variables(name), self._sampling_statistics(name)),
                x[name].device,
            )
            # A gridded node carries every output step; a tabular node carries one.
            steps = template.time_size if template.coordinates_are_static else 1
            if steps * template.n_variables != self._calculate_output_dim(name):
                msg = (
                    f"The target template of {name!r} describes {steps} step(s) of {template.n_variables} "
                    f"variable(s) per node, but the model outputs {self._calculate_output_dim(name)} values per node."
                )
                raise ValueError(msg)
            templates[name] = template
        return templates

    def draw_sampling_noise(
        self,
        x: Batch,
        *,
        target_template: dict[str, "BaseTemplate"],
        model_comm_group: Optional[ProcessGroup] = None,
    ) -> Batch:
        """Draw the Gaussian noise sampling starts from, in model-output space and in the dtype of the inputs."""
        templates = self._sampling_templates(target_template, x)
        return Batch({name: template.randn(x[name].dtype, model_comm_group) for name, template in templates.items()})

    def predict_step(
        self,
        x: Batch,
        target_template: dict[str, "BaseTemplate"],
        pre_processors: nn.ModuleDict,
        post_processors: nn.ModuleDict,
        target_forcing: Optional[Batch] = None,
        model_comm_group: Optional[ProcessGroup] = None,
        gather_out: bool = True,
        spatial_pre_processors: Optional[nn.ModuleDict] = None,
        schedule_params: Optional[dict] = None,
        sampler_params: Optional[dict] = None,
        statistics_tendencies: Optional[dict[str, Mapping]] = None,
        **kwargs,
    ) -> Batch:
        """Run inference by sampling from the selected transport objective.

        Parameters
        ----------
        x : Batch
            Input batched data (before pre-processing), holding the input time steps.
        target_template : dict[str, BaseTemplate]
            What to sample, one template per decoded dataset: the output nodes, layout and time steps.
        pre_processors : nn.ModuleDict
            Pre-processing module.
        post_processors : nn.ModuleDict
            Post-processing module.
        target_forcing : Optional[Batch]
            Decoder conditioning (before pre-processing): the forcing variables at the output valid times.
        model_comm_group : Optional[ProcessGroup]
            Process group for distributed training.
        gather_out : bool
            Whether to gather the output across the model group.
        spatial_pre_processors : Optional[nn.ModuleDict]
            Spatial preprocessors keyed by dataset name (e.g. CrossGridProjector).
            Applied after grid sharding and before normalisation, as in training.
        schedule_params : Optional[dict]
            Sampling schedule parameters (schedule_type, num_steps, ...), overriding inference_defaults.
        sampler_params : Optional[dict]
            Sampler parameters (sampler, S_churn, S_min, S_max, S_noise, ...), overriding inference_defaults.
        statistics_tendencies : Optional[dict[str, Mapping]]
            Per-dataset tendency statistics, used by tendency models to convert
            the sampled tendencies into states.
        **kwargs
            Further keyword arguments from the inference runner (e.g. ``fcstep``, ``step``, ``date``), which the
            transport models do not use. Sampler and schedule settings go in ``sampler_params`` and
            ``schedule_params``.

        Returns
        -------
        Batch
            Sampled prediction (after post-processing), on the nodes of ``target_template``.
        """
        with torch.no_grad():
            target_template = self._shard_target_template(target_template, model_comm_group)
            x, target_forcing = self._prepare_prediction_inputs(
                x,
                target_forcing,
                pre_processors,
                model_comm_group=model_comm_group,
                spatial_pre_processors=spatial_pre_processors,
            )

            sampled = self.sample(
                x,
                target_template=target_template,
                model_comm_group=model_comm_group,
                schedule_params=schedule_params,
                sampler_params=sampler_params,
                target_forcings=target_forcing,
            )
            y_hat = self._sampled_to_physical(
                sampled,
                x,
                post_processors,
                model_comm_group=model_comm_group,
                statistics_tendencies=statistics_tendencies,
                pre_processors=pre_processors,
            )

            if gather_out:
                y_hat = y_hat.with_sources(
                    {name: source.allgather(model_comm_group) for name, source in y_hat.items()},
                )

        return y_hat

    def sample(
        self,
        x: Batch,
        *,
        target_template: dict[str, "BaseTemplate"],
        model_comm_group: Optional[ProcessGroup] = None,
        schedule_params: Optional[dict] = None,
        sampler_params: Optional[dict] = None,
        target_forcings: Optional[Batch] = None,
    ) -> Batch:
        """Run the sampler selected by the transport objective, from freshly drawn noise."""
        noise = self.draw_sampling_noise(x, target_template=target_template, model_comm_group=model_comm_group)
        network = functools.partial(
            self._forward_transport_network,
            model_comm_group=model_comm_group,
            target_forcings=target_forcings,
        )
        return self.transport_model_objective.sample(
            network,
            x,
            noise,
            self.inference_defaults,
            model_comm_group=model_comm_group,
            schedule_params=schedule_params,
            sampler_params=sampler_params,
        )

    def fill_metadata(self, md_dict) -> None:
        pass


class AnemoiTransportTendModelEncProcDec(AnemoiTransportModelEncProcDec):
    """Transport model that predicts tendencies and converts them back to state fields.

    A tendency is the change of a predicted dataset against a reference state. By default the
    reference is the dataset's own latest input. ``model.tendency_reference`` can name another
    dataset for it (``{<predicted dataset>: <reference dataset>}``), such as a low-resolution
    dataset projected onto the predicted dataset's grid by a spatial preprocessor. The reference
    is built from that dataset's input by its own residual connection (``model.residual``), and
    the predicted dataset's outputs that the reference dataset has as inputs under the same name
    are learned as tendencies (:meth:`tendency_variables`). The other outputs are learned as states.

    ``model.state_variables`` (``{<predicted dataset>: [<variable>, ...]}``) lists outputs that would
    otherwise be tendencies but are learned as states, such as precipitation. A dataset that is its
    own reference may only list prognostic variables (its diagnostics are states anyway). A dataset
    with a reference from another dataset has no prognostic variables, and each of its outputs is
    either an input of the reference dataset or listed in ``model.state_variables``.
    """

    prediction_mode: ClassVar[str] = "tendency"

    def __init__(
        self,
        *,
        model_config: DictConfig,
        static_graph_data: HeteroData,
        dynamic_graph_config: DotDict,
        data_indices: dict,
        statistics: dict,
        n_step_input: dict[str, int],
        n_step_output: dict[str, int],
    ) -> None:
        model_config = DotDict(model_config)

        self.condition_on_residual = model_config.condition_on_residual
        configured_references = dict(model_config.get("tendency_reference") or {})
        self._configured_references = configured_references
        other_references = {target: ref for target, ref in configured_references.items() if ref != target}
        configured_states = dict(model_config.get("state_variables") or {})
        if self.condition_on_residual and other_references:
            msg = (
                "condition_on_residual reads a dataset's own residual connection, so it cannot be combined with "
                f"tendency references from other datasets ({other_references})."
            )
            raise ValueError(msg)
        objective = model_config.model.transport.objective
        if objective == "flow_matching" and other_references:
            msg = (
                "model.model.transport.objective 'flow_matching' is not supported with tendency references from "
                f"other datasets ({other_references}) until it is tested; use 'edm_diffusion'."
            )
            raise ValueError(msg)

        super().__init__(
            model_config=model_config,
            static_graph_data=static_graph_data,
            dynamic_graph_config=dynamic_graph_config,
            data_indices=data_indices,
            statistics=statistics,
            n_step_input=n_step_input,
            n_step_output=n_step_output,
        )

        self._check_predicted_datasets("model.tendency_reference", configured_references)
        self.state_variables = self._resolve_state_variables(configured_states, configured_references)
        self.tendency_reference = self._resolve_tendency_reference(configured_references)
        for target, reference in self.tendency_reference.items():
            tendencies = self.tendency_variables(target)
            states = [name for name in self.data_indices[target].model.output.ordered_names if name not in tendencies]
            LOGGER.info(
                "Dataset '%s' learns %s as tendencies against '%s' and %s as states.",
                target,
                tendencies,
                reference,
                states,
            )

    def _uses_residual(self, dataset_name: str) -> bool:
        """Whether the model uses the residual connection of ``dataset_name``.

        The residual connection of a dataset builds, from the dataset's input, the tendency reference of
        the predicted datasets that take it from this dataset: by default each predicted dataset itself
        (``model.tendency_reference``). A reference dataset needs no encoder, since the reference is built
        from the batch.
        """
        return dataset_name in {self._configured_references.get(target, target) for target in self.target_datasets}

    def _residual_with_input(self, dataset_name: str) -> bool:
        """Whether the residual connection of ``dataset_name`` is computed with its encoder input.

        Only with ``condition_on_residual``, to condition the encoder on it. The tendency reference is built
        separately, in :meth:`reference_state`.
        """
        return self.condition_on_residual and dataset_name in self.residual

    def _check_predicted_datasets(self, option: str, configured: Mapping) -> None:
        """Check that the keys of the per-dataset ``option`` are datasets the model predicts."""
        unknown_targets = sorted(set(configured) - set(self.target_datasets))
        if unknown_targets:
            raise ValueError(
                f"{option} names datasets the model does not predict: {unknown_targets}. "
                f"Predicted datasets: {self.target_datasets}."
            )

    def _resolve_state_variables(
        self, configured_states: Mapping[str, list[str]], configured_references: Mapping[str, str]
    ) -> dict[str, list[str]]:
        """Outputs of every predicted dataset learned as states instead of tendencies.

        A dataset that is its own reference may only list prognostic variables: those are the ones it
        would otherwise learn as tendencies.
        """
        self._check_predicted_datasets("model.state_variables", configured_states)
        states = {}
        for target in self.target_datasets:
            listed = list(configured_states.get(target) or [])
            outputs = list(self.data_indices[target].model.output.ordered_names)
            not_outputs = [name for name in listed if name not in outputs]
            if not_outputs:
                raise ValueError(
                    f"model.state_variables.{target} lists {not_outputs}, which are not outputs of '{target}' "
                    f"({outputs})."
                )
            if configured_references.get(target, target) == target:
                not_prognostic = [name for name in listed if name not in self.data_indices[target].prognostic]
                if not_prognostic:
                    raise ValueError(
                        f"model.state_variables.{target} lists {not_prognostic}, which '{target}' does not learn as "
                        "tendencies: a dataset that is its own reference learns only its prognostic variables as "
                        "tendencies, and its other outputs as states anyway."
                    )
            states[target] = [name for name in outputs if name in listed]
        return states

    def _resolve_tendency_reference(self, configured_references: Mapping[str, str]) -> dict[str, str]:
        """Return the reference dataset of every predicted dataset, checking the configured ones.

        Needs :attr:`state_variables`. The keys of ``configured_references`` are checked in ``__init__``.
        """
        references = {target: configured_references.get(target, target) for target in self.target_datasets}
        for target, reference in references.items():
            if reference not in self.data_indices:
                raise ValueError(
                    f"Dataset '{target}' takes its tendency reference from '{reference}', which is not a dataset "
                    f"of the model ({list(self.data_indices)})."
                )
            if reference not in self.residual:
                raise ValueError(
                    f"Dataset '{target}' takes its tendency reference from '{reference}', which needs a residual "
                    f"connection: add model.residual.datasets.{reference}, e.g. "
                    "anemoi.models.layers.residual.SkipConnection to build it from the latest input state."
                )
            if reference == target:
                continue
            prognostic = list(self.data_indices[target].prognostic)
            if prognostic:
                raise ValueError(
                    f"Dataset '{target}' takes its tendency reference from '{reference}', so it cannot have "
                    f"prognostic variables {prognostic}: they would feed the target into the model as an input. "
                    f"Declare the inputs of '{target}' as forcings and its outputs as diagnostics (a variable that "
                    "is in neither list is prognostic by default)."
                )
            reference_inputs = set(self.data_indices[reference].model.input.ordered_names)
            unassigned = [
                name
                for name in self.data_indices[target].model.output.ordered_names
                if name not in reference_inputs and name not in self.state_variables[target]
            ]
            if unassigned:
                raise ValueError(
                    f"Dataset '{target}' takes its tendency reference from '{reference}', but the outputs "
                    f"{unassigned} of '{target}' are not inputs of '{reference}', so they cannot be learned as "
                    f"tendencies: list them in model.state_variables.{target} to learn them as states."
                )
            if not self.tendency_variables(target, reference):
                raise ValueError(
                    f"Dataset '{target}' takes its tendency reference from '{reference}', but none of its outputs "
                    f"is learned as a tendency against '{reference}'."
                )
            self._check_reference_steps(target, reference)
            self._check_reference_grid(target, reference)
        return references

    def _check_reference_grid(self, target: str, reference: str) -> None:
        """Check that the graph nodes of ``target`` and its reference ``reference`` are the same points.

        The tendency is taken node by node, so the reference must sit on the target grid, e.g. on the
        output grid of its spatial processor. Checked for every encoder fusing strategy.
        """
        if not (self.is_dataset_static.get(target, True) and self.is_dataset_static.get(reference, True)):
            return
        target_coordinates = self.graph_geometry.coordinates(target)
        reference_coordinates = self.graph_geometry.coordinates(reference)
        prefix = f"Dataset '{target}' takes its tendency reference from '{reference}'"
        if reference_coordinates.shape[0] != target_coordinates.shape[0]:
            raise ValueError(
                f"{prefix}, but the graph has {reference_coordinates.shape[0]} nodes for '{reference}' and "
                f"{target_coordinates.shape[0]} nodes for '{target}'. Build the '{reference}' node set on the "
                f"grid of '{target}', e.g. on the output grid of its spatial processor."
            )
        if not _same_points(reference_coordinates, target_coordinates):
            raise ValueError(
                f"{prefix}, but the graph nodes of '{reference}' and '{target}' are not the same points. Build "
                f"the '{reference}' node set on the grid of '{target}', in the same order, e.g. on the output "
                "grid of its spatial processor."
            )

    def check_reference_alignment(self, dataset_name: str, state: "Source", reference: "Source") -> None:
        """Check that ``reference`` lines up with ``state`` node by node before one is taken from the other.

        Equal shard sizes matter most: a projector and a reader splitting the same grid differently across
        ranks would misalign the grid points without any shape error.
        """
        if state.is_tabular or reference.is_tabular:
            return
        prefix = f"The tendency reference of dataset '{dataset_name}' (from '{self.tendency_reference[dataset_name]}')"
        if reference.grid_size != state.grid_size:
            raise ValueError(f"{prefix} has {reference.grid_size} grid points, but the target has {state.grid_size}.")
        reference_shards = None if reference.shard_sizes is None else list(reference.shard_sizes)
        state_shards = None if state.shard_sizes is None else list(state.shard_sizes)
        if reference_shards != state_shards:
            raise ValueError(
                f"{prefix} is split across ranks with shard sizes {reference_shards}, but the target with "
                f"{state_shards}, so their grid points do not line up."
            )

    def _check_reference_steps(self, target: str, reference: str) -> None:
        """Check that each output step of ``target`` has a step of the reference from another dataset.

        The two datasets describe the same times, so output step i is taken against input step i of the
        reference dataset. With several output steps this needs a residual connection that pairs the steps
        (``SkipConnection`` with ``step: matching``) and as many reference input steps as output steps.
        """
        n_step_output = self.n_step_output[target]
        n_step_reference = self.n_step_input[reference]
        if self.residual[reference].pairs_output_steps:
            if n_step_reference != n_step_output:
                raise ValueError(
                    f"Dataset '{target}' takes output step i against input step i of '{reference}', but has "
                    f"{n_step_output} output steps and '{reference}' has {n_step_reference} input steps."
                )
        elif n_step_output > 1:
            raise ValueError(
                f"Dataset '{target}' has {n_step_output} output steps and takes its tendency reference from "
                f"'{reference}', so output step i is taken against input step i of '{reference}': set "
                f"model.residual.datasets.{reference} to a SkipConnection with step: matching."
            )

    def tendency_variables(self, dataset_name: str, reference_name: str | None = None) -> list[str]:
        """Output variables of ``dataset_name`` learned as tendencies, in model output order.

        These are the outputs that the reference dataset has as model inputs under the same name,
        except those listed in :attr:`state_variables`. For a dataset that is its own reference, they
        are its prognostic variables, except those listed in :attr:`state_variables`.

        Parameters
        ----------
        dataset_name : str
            Predicted dataset.
        reference_name : str, optional
            Its reference dataset; by default the one in :attr:`tendency_reference`.
        """
        if reference_name is None:
            reference_name = self.tendency_reference[dataset_name]
        reference_inputs = set(self.data_indices[reference_name].model.input.ordered_names)
        states = set(self.state_variables.get(dataset_name, ()))
        return [
            name
            for name in self.data_indices[dataset_name].model.output.ordered_names
            if name in reference_inputs and name not in states
        ]

    def _calculate_input_dim(self, dataset_name: str) -> int:
        input_dim = super()._calculate_input_dim(dataset_name)
        if self.condition_on_residual and dataset_name in self.dataset2decoder:
            input_dim += len(self.data_indices[dataset_name].model.input.prognostic) * self.n_step_output[dataset_name]
        return input_dim

    def _assemble_transport_input(
        self,
        x: "Source",
        noisy_target: "Source",
        batch_size: int,
        model_comm_group: ProcessGroup | None = None,
        dataset_name: str | None = None,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor | None, ShardSizes, tuple[int, ...] | None, torch.Tensor | None
    ]:
        assert dataset_name is not None, "dataset_name must be provided when using multiple datasets."

        if x.is_tabular or noisy_target.is_tabular:
            raise NotImplementedError("Tendency transport is not implemented for sparse observation datasets.")

        (
            data_coords,
            x_data_latent,
            residual,
            shard_sizes_data,
            batch_sizes,
            timedeltas,
        ) = super()._assemble_transport_input(
            x,
            noisy_target,
            batch_size,
            model_comm_group=model_comm_group,
            dataset_name=dataset_name,
        )

        x_skip = None
        if self.condition_on_residual:
            x_skip = residual[..., self._internal_input_idx[dataset_name]]
            assert x_skip.ndim == 5, "Residual must be (batch, time, ensemble, grid, vars)."
            x_skip = einops.rearrange(x_skip, "batch time ensemble grid vars -> (batch ensemble) grid (time vars)")
            x_data_latent = torch.cat(
                (x_data_latent, einops.rearrange(x_skip, "bse grid vars -> (bse grid) vars")), dim=-1
            )

        return data_coords, x_data_latent, x_skip, shard_sizes_data, batch_sizes, timedeltas

    def _assemble_output(self, x_out: torch.Tensor, x_skip, target: "Source", dtype: torch.dtype, dataset_name: str):
        # The network predicts the tendency. The residual connection conditions the encoder and gives the
        # reference state the tendency is added to, so it is left out of the output.
        return super()._assemble_output(x_out, None, target, dtype, dataset_name)

    def tendency_statistics(self, dataset_name: str, statistics_tendencies: Optional[Mapping]) -> list[Mapping]:
        """Return the tendency statistics of each output step of ``dataset_name``, in lead-time order.

        ``statistics_tendencies`` holds one statistics mapping per lead time, listed in order under
        ``"lead_times"``. Each mapping has per-variable arrays over the dataset's full variable set.
        The values of the variables learned as tendencies (:meth:`tendency_variables`) must be finite;
        the other variables are learned as states and their values are not read.
        """
        n_step_output = self.n_step_output[dataset_name]
        if statistics_tendencies is None:
            raise ValueError(f"Tendency statistics are required for dataset '{dataset_name}'.")
        if "lead_times" not in statistics_tendencies:
            raise ValueError(
                f"Tendency statistics of dataset '{dataset_name}' must be listed per lead time ('lead_times')."
            )

        lead_times = list(statistics_tendencies["lead_times"])
        if len(lead_times) != n_step_output:
            raise ValueError(
                f"Expected {n_step_output} tendency statistics entries for dataset '{dataset_name}', "
                f"got {len(lead_times)} ({lead_times})."
            )
        missing = [lead_time for lead_time in lead_times if statistics_tendencies.get(lead_time) is None]
        if missing:
            raise ValueError(f"Missing tendency statistics for dataset '{dataset_name}', lead times {missing}.")

        name_to_index = self.data_indices[dataset_name].name_to_index
        tendency_variables = self.tendency_variables(dataset_name)
        positions = [name_to_index[name] for name in tendency_variables]
        for lead_time in lead_times:
            for key, values in statistics_tendencies[lead_time].items():
                finite = np.isfinite(np.asarray(values, dtype=np.float64)[positions])
                if not finite.all():
                    bad = [name for name, ok in zip(tendency_variables, finite, strict=True) if not ok]
                    raise ValueError(
                        f"Tendency statistics '{key}' of dataset '{dataset_name}' at lead time {lead_time} are "
                        f"missing or not finite for variables {bad}."
                    )
        return [statistics_tendencies[lead_time] for lead_time in lead_times]

    def _as_tendency(self, dataset_name: str, source: "Source", tendency_statistics: Mapping) -> "Source":
        """Return ``source`` with the tendency statistics on the variables learned as tendencies.

        The other variables keep their state statistics: the model predicts them as states.
        Statistic keys without a tendency counterpart are dropped, so a processor that needs them fails
        instead of normalising a tendency with state statistics.
        """
        data_indices = self.data_indices[dataset_name]
        tendency_set = set(self.tendency_variables(dataset_name))
        positions = [position for position, name in enumerate(source.variables) if name in tendency_set]
        full_positions = [data_indices.name_to_index[source.variables[position]] for position in positions]

        statistics = {}
        for key, values in source.statistics.items():
            if key not in tendency_statistics:
                continue
            mixed = np.array(values, copy=True)
            mixed[positions] = np.asarray(tendency_statistics[key])[full_positions]
            statistics[key] = mixed
        return source.clone(statistics=statistics)

    def _tendency_positions(self, dataset_name: str, state: "Source", reference: "Source") -> tuple[list, list]:
        """Positions of the variables of ``state`` learned as tendencies, in ``state`` and in ``reference``."""
        tendency_set = set(self.tendency_variables(dataset_name))
        names = [name for name in state.variables if name in tendency_set]
        missing = [name for name in names if name not in reference.name_to_index]
        if missing:
            raise ValueError(f"The tendency reference of dataset '{dataset_name}' lacks variables {missing}.")
        return [state.name_to_index[name] for name in names], [reference.name_to_index[name] for name in names]

    @staticmethod
    def _reference_steps(
        dataset_name: str, reference: "Source", positions: list[int], n_steps: int
    ) -> list[torch.Tensor]:
        """The reference values of the variables at ``positions`` for each of the ``n_steps`` output steps.

        Each entry is ``(batch, 1, ensemble, grid, variables)``. A reference with one time step serves
        every output step; otherwise it has one step per output step.
        """
        if reference.time_size not in (1, n_steps):
            raise ValueError(
                f"The tendency reference of dataset '{dataset_name}' has {reference.time_size} time steps; "
                f"expected 1 or one per output step ({n_steps})."
            )
        data = reference.select_variables(positions).values
        if reference.time_size == 1:
            return [data] * n_steps
        return [data[:, step : step + 1] for step in range(n_steps)]

    def reference_state(
        self,
        x: Batch,
        grid_shard_sizes: DatasetShardSizes | None,
        model_comm_group: Optional[ProcessGroup],
        post_processors: nn.ModuleDict,
    ) -> Batch:
        """Return the tendency reference of every predicted dataset, in physical units.

        ``x`` holds the normalised model inputs. The reference of a predicted dataset is built from
        the input of its reference dataset (:attr:`tendency_reference`) by that dataset's residual
        connection, and converted to physical units with that dataset's post-processors, which match
        its normalisation. It holds the variables learned as tendencies (:meth:`tendency_variables`),
        as ``(batch, time, ensemble, grid, variables)``. ``time`` is 1 when every output step is taken
        against the same reference (by default the latest input step), and the number of output steps
        when the residual connection pairs output step i with input step i (``pairs_output_steps``).
        Missing values stay missing, and the processors that apply to predicted states only (output
        constraints) are not applied. Datasets the model only reads have no tendency and get no
        reference.
        """
        references = {}
        for target in self.target_datasets:
            reference_name = self.tendency_reference[target]
            source = x[reference_name]
            shard_sizes = grid_shard_sizes[reference_name] if grid_shard_sizes is not None else None
            connection = self.residual[reference_name]
            connected = connection(
                source.values, shard_sizes, model_comm_group, n_step_output=self.n_step_output[target]
            )
            assert connected.ndim == 5, "Residual must be (batch, time, ensemble, grid, vars)."
            positions = [source.name_to_index[name] for name in self.tendency_variables(target)]
            reference_data = connected[..., positions]
            if not connection.pairs_output_steps:
                # Every output step is taken against the same reference, so one step is enough.
                reference_data = reference_data[:, -1:]
            reference = source.clone(values=reference_data, **source._select_variable_metadata(positions))
            references[target] = post_processors[reference_name](
                reference, in_place=False, skip_imputation=True, skip_output_constraints=True
            )
        return x.with_sources(references)

    def compute_tendency(
        self,
        dataset_name: str,
        state: "Source",
        reference: "Source",
        tendency_statistics: list[Mapping],
        pre_processors: nn.Module,
        post_processors: nn.Module,
    ) -> "Source":
        """Turn normalised output states into normalised tendencies.

        The variables learned as tendencies (:meth:`tendency_variables`) of each output step are
        un-normalised, the reference is subtracted, and the result is normalised again as a source
        carrying that step's tendency statistics (:meth:`_as_tendency`). The other variables stay
        normalised states. The processors leave
        missing values missing, so a gap in a state stays a gap in its tendency. The tendency is the
        raw change of the data, matching its statistics: the processors that apply to states only
        (output constraints such as ReLU bounds, and remappings such as ``sqrt``) are not applied to it,
        see ``Processors(..., tendency=True)``.

        Parameters
        ----------
        dataset_name : str
            Dataset of ``state``.
        state : Source
            Normalised states, ``(batch, time, ensemble, grid, variables)`` with one time step per output step.
        reference : Source
            Reference state in physical units, ``(batch, time, ensemble, grid, variables)`` with one
            time step for all output steps or one per output step, see :meth:`reference_state`.
        tendency_statistics : list[Mapping]
            Tendency statistics of each output step, see :meth:`tendency_statistics`.
        pre_processors, post_processors : nn.Module
            The dataset's state processors.

        Returns
        -------
        Source
            Normalised tendencies with the variables of ``state``. Its statistics are the state
            statistics, because each step is normalised with its own tendency statistics; convert back
            with :meth:`add_tendency_to_state`, not with the post-processors.
        """
        if state.time_size != len(tendency_statistics):
            raise ValueError(
                f"Dataset '{dataset_name}' has {state.time_size} output steps but "
                f"{len(tendency_statistics)} tendency statistics."
            )
        state_positions, reference_positions = self._tendency_positions(dataset_name, state, reference)
        tendency_index = torch.as_tensor(state_positions, dtype=torch.long, device=state.device)

        # Only the variables learned as tendencies change; the others are copied from ``state``.
        state_physical = post_processors(
            state.select_variables(state_positions), in_place=False, skip_imputation=True, skip_output_constraints=True
        )
        reference_physical = self._reference_steps(dataset_name, reference, reference_positions, state.time_size)

        steps = []
        for step, statistics in enumerate(tendency_statistics):
            step_state = state_physical.select(time=[step])
            step_reference = reference_physical[step].to(step_state.values.dtype)
            tendency = step_state.clone(values=step_state.values - step_reference)
            normalised = pre_processors(
                self._as_tendency(dataset_name, tendency, statistics),
                in_place=True,
                skip_imputation=True,
                tendency=True,
            ).values
            step_output = state.select(time=[step]).values
            steps.append(step_output.index_copy(-1, tendency_index, normalised.to(step_output.dtype)))
        return state.clone(values=torch.cat(steps, dim=1))

    def add_tendency_to_state(
        self,
        dataset_name: str,
        reference: "Source",
        tendency: "Source",
        tendency_statistics: list[Mapping],
        post_processors: nn.Module,
        pre_processors: Optional[nn.Module] = None,
    ) -> "Source":
        """Turn normalised tendencies back into states; the inverse of :meth:`compute_tendency`.

        The processors leave missing values missing, as in :meth:`compute_tendency`. As there, the
        tendencies are converted without the processors that apply to states only
        (``Processors(..., tendency=True)``), and the variables learned as states are converted as states. Output
        constraints (post-processors such as ReLU bounds) are not applied to the rebuilt states either:
        they constrain predicted states, so apply them by post-processing the normalised states (pass
        ``pre_processors``) like any state prediction, as :meth:`_sampled_to_physical` does.

        Parameters
        ----------
        dataset_name : str
            Dataset of ``tendency``.
        reference : Source
            Reference state in physical units, ``(batch, time, ensemble, grid, variables)`` with one
            time step for all output steps or one per output step, see :meth:`reference_state`.
        tendency : Source
            Normalised tendencies, one time step per output step, carrying the state statistics of its variables.
        tendency_statistics : list[Mapping]
            Tendency statistics of each output step, see :meth:`tendency_statistics`.
        post_processors : nn.Module
            The dataset's state post-processors.
        pre_processors : nn.Module, optional
            The dataset's state pre-processors. When given, the states are normalised again, first
            clipped to the domains of the remappings (``clip_to_domain``): a state rebuilt from a
            tendency can leave them, unlike a state predicted in remapped space. Otherwise the states
            are returned un-normalised and unclipped.

        Returns
        -------
        Source
            States with the variables and statistics of ``tendency``.
        """
        if tendency.time_size != len(tendency_statistics):
            raise ValueError(
                f"Dataset '{dataset_name}' has {tendency.time_size} output steps but "
                f"{len(tendency_statistics)} tendency statistics."
            )
        tendency_positions, reference_positions = self._tendency_positions(dataset_name, tendency, reference)
        tendency_set = set(tendency_positions)
        state_positions = [i for i in range(tendency.n_variables) if i not in tendency_set]
        tendency_index = torch.as_tensor(tendency_positions, dtype=torch.long, device=tendency.device)
        as_state = torch.as_tensor(state_positions, dtype=torch.long, device=tendency.device)
        reference_physical = self._reference_steps(dataset_name, reference, reference_positions, tendency.time_size)

        steps = []
        for step, statistics in enumerate(tendency_statistics):
            step_view = tendency.select(time=[step])
            step_tendency = self._as_tendency(dataset_name, step_view.select_variables(tendency_positions), statistics)
            tendency_state = post_processors(step_tendency, in_place=False, skip_imputation=True, tendency=True).values
            tendency_state = tendency_state + reference_physical[step].to(tendency_state.dtype)
            physical = tendency_state.new_empty(step_view.values.shape)
            physical.index_copy_(-1, tendency_index, tendency_state)
            if state_positions:
                predicted_state = post_processors(
                    step_view.select_variables(state_positions),
                    in_place=False,
                    skip_imputation=True,
                    skip_output_constraints=True,
                ).values
                physical.index_copy_(-1, as_state, predicted_state.to(physical.dtype))
            steps.append(physical)

        state = tendency.clone(values=torch.cat(steps, dim=1))
        if pre_processors is not None:
            state = pre_processors(
                state, in_place=True, skip_imputation=True, skip_output_constraints=True, clip_to_domain=True
            )
        return state

    def _sampled_to_physical(
        self,
        sampled: Batch,
        x: Batch,
        post_processors: nn.ModuleDict,
        model_comm_group: Optional[ProcessGroup] = None,
        statistics_tendencies: Optional[dict[str, Mapping]] = None,
        pre_processors: Optional[nn.ModuleDict] = None,
        **kwargs,
    ) -> Batch:
        """Turn sampled tendencies into states in physical units, added to the tendency reference.

        The processors that apply to states only (output constraints such as ReLU bounds, and
        remappings, whose domains bound the states) apply to the states, not to the tendencies: when
        the post-processors include any, the states are rebuilt normalised (clipped to the remapping
        domains) and then post-processed like a state prediction, which needs ``pre_processors``.
        Otherwise the states are rebuilt directly in physical units.
        """
        del kwargs
        if statistics_tendencies is None:
            raise ValueError("Tendency statistics must be provided to convert sampled tendencies into states.")

        references = self.reference_state(
            x,
            {name: source.grid_shard_sizes for name, source in x.items()},
            model_comm_group,
            post_processors,
        )

        def to_physical(dataset_name: str, tendency: "Source") -> "Source":
            self.check_reference_alignment(dataset_name, tendency, references[dataset_name])
            post = post_processors[dataset_name]
            add_kwargs = {
                "dataset_name": dataset_name,
                "reference": references[dataset_name],
                "tendency": tendency,
                "tendency_statistics": self.tendency_statistics(dataset_name, statistics_tendencies.get(dataset_name)),
                "post_processors": post,
            }
            if not getattr(post, "has_state_only_processors", False):
                return self.add_tendency_to_state(**add_kwargs)
            if pre_processors is None:
                msg = (
                    f"Dataset '{dataset_name}' has post-processors that apply to states only (output "
                    "constraints, remappings); applying them to the states rebuilt from tendencies needs "
                    "the pre-processors."
                )
                raise ValueError(msg)
            normalised = self.add_tendency_to_state(**add_kwargs, pre_processors=pre_processors[dataset_name])
            return post(normalised, in_place=True)

        return sampled.with_sources(
            {dataset_name: to_physical(dataset_name, tendency) for dataset_name, tendency in sampled.items()},
        )
