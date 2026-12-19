# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from typing import TYPE_CHECKING, Optional

import einops
import torch
from hydra.utils import instantiate
from torch import Tensor
from torch.distributed.distributed_c10d import ProcessGroup
from torch_geometric.data import HeteroData

from anemoi.models.data.batch import Batch
from anemoi.models.data.sources import BaseTemplate
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.distributed.graph import shard_tensor
from anemoi.models.distributed.shapes import BipartiteGraphShardInfo, GraphShardInfo, ShardSizes, get_shard_sizes
from anemoi.models.distributed.utils import model_is_distributed
from anemoi.models.layers.graph import NodeTrainableParameters
from anemoi.models.layers.graph_provider import ProjectionGraphProvider, create_graph_provider
from anemoi.models.layers.sparse_projector import SparseProjector
from anemoi.models.layers.utils import _uses_dropout
from anemoi.models.models.encoder_processor_decoder import EncoderSource, latlons_to_sincos
from anemoi.models.models.ens_encoder_processor_decoder import AnemoiEnsModelEncProcDec, ProcessedLatent
from anemoi.models.models.target_features import EncodedDataFeature, create_decoding_target_features
from anemoi.models.utils.config import COORDS_DIM
from anemoi.utils.config import DotDict

if TYPE_CHECKING:
    from anemoi.models.data.sources.base import Source

LOGGER = logging.getLogger(__name__)

# Also listed in CoarseToFineSchema.source (anemoi.models.schemas.models): add a new source to both.
COARSE_TO_FINE_SOURCES = ("latent", "decoded", "latent_shuffled")


class AnemoiEnsModelEncProcDecNested(AnemoiEnsModelEncProcDec):
    """Ensemble model with a one-way fine stream over a regional dataset.

    The global path is the parent's, unchanged. The regional dataset (``fine_level.dataset``) is
    encoded onto a regional hidden mesh (``fine_level.hidden_nodes_name``). That fine latent receives
    the detached global state through a coarse-to-fine mapper, runs through its own processor,
    conditioned on the global noise projected onto the fine mesh, and is decoded onto the regional
    dataset. Nothing flows back to the global path, and no random numbers are drawn, so the global
    output and the RNG stream are those of the parent.

    ``fine_level.coarse_to_fine.source`` sets what the coarse-to-fine mapper reads:

    * ``latent`` (default): the global latent after the processor and the latent skip, on the hidden
      mesh, through ``hidden -> <fine mesh>`` edges.
    * ``decoded``: the same member's global forecast, normalised, on the nodes of a global dataset
      (``source_dataset``, by default the only one the model decodes), through
      ``<source_dataset> -> <fine mesh>`` edges. With several output steps, all of them are read, as
      channels.
    * ``latent_shuffled``: the global latent of another sample, a control for ``latent``. At the first
      forecast step (``fcstep`` 0), each sample reads the latent of the previous sample in the batch,
      and the first sample the latent of the last sample of the previous fcstep-0 call (zeros on the
      first call of the process); the later steps of the forecast read the same latents. Those latents
      are kept between calls, are not in the state dict, and are not pickled.

    The ``latent_shuffled`` donor therefore depends on the order of the calls:

    * Training: the previous sample of the rank, a random date (the sampler shuffles), at every rollout
      step.
    * Validation: the sampler does not shuffle, so after the first validation batch of a rank the donor
      is the previous validation sample of that rank, a nearby date (the number of ranks times the
      sample frequency earlier). With one validation batch per rank it is the last training sample.
    * Any other forward in between (a callback, a plot, a weight-averaged copy) becomes the next donor;
      one that reruns the current batch before its training step hands the step its own latent.
    * Inference: the previous fcstep-0 call of the process. Members run in lockstep on one model read
      each other's latent of the same date, and a process per forecast reads zeros. Evaluation must
      therefore choose the donor itself, with :meth:`set_shuffled_latent` before every call.

    The fine modules are top-level attributes (``fine_*`` and ``coarse_to_fine*``), so the parent's
    parameter names are unchanged and a pretrained global checkpoint loads into it as is. Trainable
    node parameters of the fine dataset and mesh are therefore set in ``fine_level.node_trainable_parameters``
    and live in ``fine_node_attributes``, not in the parent's ``node_attributes``.

    With ``fine_level.enabled: false``, or without the regional dataset in a batch, the forward is the
    parent's, but the fine graph and modules are still built and their parameters get no gradient
    (DDP then needs ``find_unused_parameters``, or the fine level frozen).

    The forecast step reaches the fine stream as the input column the parent appends for it, read by
    the fine encoder's source embedding and, through ``encoded_data``, by the fine decoder's target
    embedding. Those two weight columns start at zero. At rollout 1 the column is always 0, so its
    weights get no gradient and stay at zero: a fine stream trained single-step ignores the forecast
    step instead of adding an untrained offset from the second step on. Rollout training (step 1)
    gives them a gradient and learns them. The parent's columns are left as built or loaded.
    """

    # Class-level defaults: a model pickled before the source switch reads the latent.
    fine_source = "latent"
    fine_source_dataset = None
    # latent_shuffled: the latents read by the current forecast, the one the next call reads first, and
    # the one set for the next call only (set_shuffled_latent).
    _fine_shuffled_latent: Optional[Tensor] = None
    _fine_previous_latent: Optional[Tensor] = None
    _fine_set_latent: Optional[Tensor] = None

    def __init__(
        self,
        *,
        model_config: DotDict,
        static_graph_data: HeteroData,
        dynamic_graph_config: DotDict,
        data_indices: dict[str, IndexCollection],
        statistics: dict[str, dict],
        n_step_input: dict[str, int],
        n_step_output: dict[str, int],
    ) -> None:
        # Read before super().__init__, which keeps the coordinates of the fine mesh (see
        # _static_coordinate_node_names) and builds the fine modules.
        fine_level = DotDict(model_config).get("fine_level")
        assert fine_level is not None, f"{type(self).__name__} needs a model.fine_level block."
        self.fine_enabled = fine_level.get("enabled", True)
        self.fine_dataset = fine_level.dataset
        self.fine_hidden_name = fine_level.hidden_nodes_name
        self.fine_source = fine_level.coarse_to_fine.get("source", "latent")
        self.fine_source_dataset = fine_level.coarse_to_fine.get("source_dataset")
        self.fine_node_trainable_parameters = dict(fine_level.get("node_trainable_parameters") or {})
        assert self.fine_source in COARSE_TO_FINE_SOURCES, (
            f"fine_level.coarse_to_fine.source must be one of {COARSE_TO_FINE_SOURCES}, got '{self.fine_source}'."
        )
        assert self.fine_source_dataset is None or self.fine_source == "decoded", (
            "fine_level.coarse_to_fine.source_dataset is only read with source: decoded."
        )
        super().__init__(
            model_config=model_config,
            static_graph_data=static_graph_data,
            dynamic_graph_config=dynamic_graph_config,
            data_indices=data_indices,
            statistics=statistics,
            n_step_input=n_step_input,
            n_step_output=n_step_output,
        )

    def _calculate_target_dim(self, dataset_name: str) -> int:
        # The fine level decodes its dataset with its own target features; the parent sees no decoder for it.
        if dataset_name == self.fine_dataset:
            return 0
        return super()._calculate_target_dim(dataset_name)

    def _calculate_input_dim(self, dataset_name: str) -> int:
        input_dim = super()._calculate_input_dim(dataset_name)
        if dataset_name == self.fine_dataset:
            input_dim += self.fine_node_trainable_parameters.get(dataset_name, 0)
        return input_dim

    def _uses_residual(self, dataset_name: str) -> bool:
        # The fine level encodes and decodes its dataset; the parent's routing does not name it.
        return dataset_name == self.fine_dataset or super()._uses_residual(dataset_name)

    def _conditions_on_residual(self, dataset_name: str) -> bool:
        if dataset_name == self.fine_dataset:
            return self.condition_on_residual and dataset_name in self._datasets_with_residual
        return super()._conditions_on_residual(dataset_name)

    def encoded_input_dim(self, dataset_name: str) -> int:
        # The fine encoder is not in the parent's encoder routing; it reads the dataset's own input.
        if dataset_name == self.fine_dataset:
            return self.input_dim[dataset_name]
        return super().encoded_input_dim(dataset_name)

    def _static_coordinate_node_names(self) -> list[str]:
        return [*super()._static_coordinate_node_names(), self.fine_hidden_name]

    def _check_fine_routing(self, static_graph: HeteroData) -> None:
        """The fine dataset and mesh must stay out of the parent's routing, and exist in the graph."""
        name, fine_hidden = self.fine_dataset, self.fine_hidden_name
        assert name in self.dataset_names, (
            f"fine_level.dataset '{name}' is not one of the datasets {self.dataset_names}."
        )
        assert name not in self.input_datasets and name not in self.target_datasets, (
            f"Dataset '{name}' is encoded or decoded by model.encoders/decoders; the fine level encodes and decodes "
            "it, so remove it from those."
        )
        assert len(self.hidden_names) == 1 and fine_hidden not in self.hidden_names, (
            f"The fine level needs one global hidden mesh and its own fine mesh, got global meshes {self.hidden_names} "
            f"and fine mesh '{fine_hidden}'. Route every dataset (including '{name}') to the global mesh in "
            "model.model.hidden_nodes_name."
        )
        assert self.is_dataset_static[name], f"The fine-level dataset '{name}' must be gridded."
        trainables = {n: self.node_attributes.num_trainable_parameters[n] for n in (name, fine_hidden)}
        assert not any(trainables.values()), (
            f"node_trainable_parameters must be 0 for the fine level's node sets, got {trainables}: they would add keys "
            "to the parent's node_attributes, which must stay as pretrained. Set them in "
            "fine_level.node_trainable_parameters instead."
        )
        unknown = set(self.fine_node_trainable_parameters) - {name, fine_hidden}
        assert not unknown, (
            f"fine_level.node_trainable_parameters only takes '{name}' and '{fine_hidden}', got {unknown}."
        )
        if self.fine_source == "decoded":
            source = self.fine_source_dataset
            assert source in self.target_datasets and source != name, (
                f"fine_level.coarse_to_fine.source_dataset '{source}' must be a dataset the global model decodes, "
                f"one of {sorted(self.target_datasets)}."
            )
            assert self.is_dataset_static[source], f"The decoded source dataset '{source}' must be gridded."
        for edge_type in self._fine_edge_types().values():
            assert edge_type in static_graph.edge_types, f"The graph has no '{edge_type}' edges for the fine level."

    def _fine_edge_types(self) -> dict[str, tuple[str, str, str]]:
        name, fine_hidden, hidden = self.fine_dataset, self.fine_hidden_name, self.hidden_names[0]
        coarse = self.fine_source_dataset if self.fine_source == "decoded" else hidden
        return {
            "encoder": (name, "to", fine_hidden),
            "coarse_to_fine": (coarse, "to", fine_hidden),
            "noise": (hidden, "to", fine_hidden),
            "processor": (fine_hidden, "to", fine_hidden),
            "decoder": (fine_hidden, "to", name),
        }

    def _build_networks(
        self,
        model_config: DotDict,
        static_graph: HeteroData,
        dynamic_graph_config: DotDict,
    ) -> None:
        super()._build_networks(model_config, static_graph, dynamic_graph_config)
        if self.fine_source == "decoded" and self.fine_source_dataset is None:
            decoded = sorted(set(self.target_datasets) - {self.fine_dataset})
            assert len(decoded) == 1, (
                f"The global model decodes {decoded}: name one in fine_level.coarse_to_fine.source_dataset."
            )
            self.fine_source_dataset = decoded[0]
        self._check_fine_routing(static_graph)
        LOGGER.info(
            "Dataset %s is encoded and decoded by the fine level, on %s, which reads the global %s%s.",
            self.fine_dataset,
            self.fine_hidden_name,
            self.fine_source,
            f" forecast of {self.fine_source_dataset}" if self.fine_source == "decoded" else "",
        )

        fine_level = model_config.fine_level
        num_channels = fine_level.num_channels
        edge_types = self._fine_edge_types()

        self.fine_node_attributes = NodeTrainableParameters(
            self.fine_node_trainable_parameters,
            HeteroData(
                {n: {"num_nodes": static_graph[n].num_nodes} for n in (self.fine_dataset, self.fine_hidden_name)}
            ),
        )

        def graph_provider(component: str, mapper_config: DotDict):
            src, _, dst = edge_types[component]
            return create_graph_provider(
                graph=static_graph[edge_types[component]],
                edge_attribute_names=mapper_config.get("sub_graph_edge_attributes"),
                src_size=static_graph[src].num_nodes,
                dst_size=static_graph[dst].num_nodes,
                trainable_size=mapper_config.get("trainable_size", 0),
            )

        self.fine_encoder_graph_provider = graph_provider("encoder", fine_level.encoder)
        self.fine_encoder = instantiate(
            fine_level.encoder,
            _recursive_=False,  # Avoids instantiation of layer_kernels here
            in_channels_src=self.input_dim[self.fine_dataset],
            in_channels_dst=COORDS_DIM + self.fine_node_attributes.num_trainable_parameters[self.fine_hidden_name],
            edge_dim=self.fine_encoder_graph_provider.edge_dim,
        )

        # source and source_dataset are read in __init__; the rest configures the mapper.
        coarse_to_fine = DotDict(
            {key: value for key, value in fine_level.coarse_to_fine.items() if key not in ("source", "source_dataset")}
        )
        if self.fine_source == "decoded":
            coarse_channels = self.output_dim[self.fine_source_dataset]
        else:
            coarse_channels = self.latent_aggregator.hidden_dim
        self.coarse_to_fine_graph_provider = graph_provider("coarse_to_fine", coarse_to_fine)
        self.coarse_to_fine = instantiate(
            coarse_to_fine,
            _recursive_=False,
            in_channels_src=coarse_channels,
            in_channels_dst=num_channels,
            out_channels_dst=num_channels,
            edge_dim=self.coarse_to_fine_graph_provider.edge_dim,
        )

        self.fine_processor_graph_provider = graph_provider("processor", fine_level.processor)
        self.fine_processor = instantiate(
            fine_level.processor,
            _recursive_=False,
            edge_dim=self.fine_processor_graph_provider.edge_dim,
        )

        # The global noise conditioning, projected onto the fine mesh: no second draw from the RNG.
        self.fine_noise_projection = ProjectionGraphProvider(
            graph=static_graph,
            edges_name=edge_types["noise"],
            edge_weight_attribute=fine_level.get("noise_edge_weight_attribute"),
            row_normalize=True,
        )
        self.fine_noise_projector = SparseProjector(
            num_chunks=model_config.get("sparse_projector", {}).get("num_chunks", 1)
        )

        self.fine_target_features = create_decoding_target_features(
            fine_level.decoder.get("target_node_features", ["encoded_data"]), [self.fine_dataset], self
        )
        for feature in self.fine_target_features.features:
            if not isinstance(feature, EncodedDataFeature):  # it checks the parent's encoders; the fine one exists
                feature.validate()
        self.fine_decoder_graph_provider = graph_provider("decoder", fine_level.decoder.mapper)
        self.fine_decoder = instantiate(
            fine_level.decoder.mapper,
            _recursive_=False,
            in_channels_src=num_channels,
            in_channels_dst=self.fine_target_features.dim,
            out_channels_dst=self.output_dim[self.fine_dataset],
            edge_dim=self.fine_decoder_graph_provider.edge_dim,
        )

        assert self.fine_encoder.hidden_dim == num_channels and self.fine_processor.num_channels == num_channels, (
            f"fine_level.encoder and fine_level.processor must have fine_level.num_channels ({num_channels}) channels, "
            f"got {self.fine_encoder.hidden_dim} and {self.fine_processor.num_channels}."
        )
        # A random draw in the fine stream would shift the global noise of the next step.
        fine_modules = (self.fine_encoder, self.coarse_to_fine, self.fine_processor, self.fine_decoder)
        assert not any(_uses_dropout(module) for module in fine_modules), "The fine level must not use dropout."
        self._zero_fine_fcstep_weights()

    def _zero_fine_fcstep_weights(self) -> None:
        """Zero the fine weights that read the forecast-step column (see the class docstring)."""
        name = self.fine_dataset
        # _condition_source appends the forecast step after the input, then the residual conditioning.
        column = self.input_dim[name] - 1
        if self._conditions_on_residual(name):
            column -= self.num_input_channels_prognostic[name]
        with torch.no_grad():
            self.fine_encoder.emb_nodes_src.weight[:, column] = 0.0
            offset = 0  # the target features are concatenated in order
            for feature in self.fine_target_features.features:
                if isinstance(feature, EncodedDataFeature):
                    assert feature.dim == self.input_dim[name], "encoded_data must be the fine encoder's input."
                    self.fine_decoder.emb_nodes_dst.weight[:, offset + column] = 0.0
                offset += feature.dim

    def forward(
        self,
        batch: Batch,
        target_forcings: Batch,
        target_template: dict[str, BaseTemplate],
        *,
        fcstep: int = 0,
        model_comm_group: Optional[ProcessGroup] = None,
        **kwargs,
    ) -> Batch:
        """Forward pass: the parent's, plus the fine-level output when the regional dataset is predicted.

        With the fine level off, or without the regional dataset in the batch or the template, this is
        the parent's forward.
        """
        name = self.fine_dataset
        if not self.fine_enabled or name not in batch or name not in target_template:
            return super().forward(
                batch,
                target_forcings,
                target_template,
                fcstep=fcstep,
                model_comm_group=model_comm_group,
                **kwargs,
            )
        if model_is_distributed(model_comm_group):
            raise NotImplementedError("The fine level does not support model sharding; use one GPU per model.")

        latent = self._process_latent(batch, fcstep=fcstep, model_comm_group=model_comm_group)
        x_out_dict = self._decode_latent(latent, batch, target_forcings, target_template, model_comm_group)
        x_out_dict[name] = self._forward_fine(
            latent,
            batch,
            target_forcings,
            target_template[name],
            model_comm_group=model_comm_group,
            global_forecast=x_out_dict,
        )
        return Batch(x_out_dict)

    def _forward_fine(
        self,
        latent: ProcessedLatent,
        batch: Batch,
        target_forcings: Batch,
        target_template: BaseTemplate,
        model_comm_group: Optional[ProcessGroup] = None,
        global_forecast: Optional[dict[str, "Source"]] = None,
    ) -> "Source":
        """Encode the regional dataset on the fine mesh, add the global state, process and decode it.

        ``global_forecast`` holds the parent's output per dataset; only ``source: decoded`` reads it.
        """
        name = self.fine_dataset
        batch_size = latent.batch_ens_size

        fine_coordinates = self._hidden_coordinates(self.fine_hidden_name).to(batch.device)
        x_fine = einops.repeat(latlons_to_sincos(fine_coordinates), "n f -> (repeat n) f", repeat=batch_size)
        fine_trainable = self._fine_node_trainable(self.fine_hidden_name, batch_size)
        if fine_trainable is not None:
            x_fine = torch.cat([x_fine, fine_trainable.to(x_fine)], dim=-1)
        shard_sizes_fine = get_shard_sizes(x_fine, 0, model_comm_group)
        x_fine = shard_tensor(x_fine, 0, shard_sizes_fine, model_comm_group)

        # Encoder
        data_coords, x_data, _, shard_sizes_data, _, _ = self._assemble_input(
            batch[name], batch_size=batch_size, model_comm_group=model_comm_group, dataset_name=name
        )
        data_trainable = self._fine_node_trainable(name, batch_size)
        if data_trainable is not None:
            if shard_sizes_data is not None:
                data_trainable = shard_tensor(data_trainable, 0, shard_sizes_data, model_comm_group)
            x_data = torch.cat([x_data, data_trainable.to(x_data.dtype)], dim=-1)
        # _assemble_input builds a residual only for datasets the parent decodes; the fine level decodes this one.
        x_skip = None
        if name in self.residual:
            x_skip = self.residual[name](
                batch[name].values,
                grid_shard_sizes=shard_sizes_data,
                model_comm_group=model_comm_group,
                n_step_output=self.n_step_output[name],
            )
        edge_attr, edge_index, edge_shard_sizes = self.fine_encoder_graph_provider.get_edges(
            batch_size=batch_size,
            src_coords=data_coords,
            dst_coords=fine_coordinates,
            model_comm_group=model_comm_group,
        )
        source = EncoderSource(
            dataset_name=name,
            x_data_latent=x_data,
            x_skip=x_skip,
            edge_attr=edge_attr.to(dtype=x_data.dtype),
            edge_index=edge_index,
            shard_info=BipartiteGraphShardInfo(
                src_nodes=shard_sizes_data, dst_nodes=shard_sizes_fine, edges=edge_shard_sizes
            ),
        )
        source = self._condition_source(source, latent.fcstep)
        x_data_latent, x_fine = self.fine_encoder(
            (source.x_data_latent, x_fine),
            batch_size=batch_size,
            shard_info=source.shard_info,
            edge_attr=source.edge_attr,
            edge_index=source.edge_index,
            model_comm_group=model_comm_group,
            keep_x_dst_sharded=True,
        )

        # Coarse to fine: the fine nodes attend to the global state, detached so that the regional
        # loss does not train the global model.
        x_coarse, coarse_coordinates, shard_sizes_coarse, edge_dtype = self._coarse_source(
            latent, global_forecast, num_samples=batch.batch_size, model_comm_group=model_comm_group
        )
        edge_attr, edge_index, edge_shard_sizes = self.coarse_to_fine_graph_provider.get_edges(
            batch_size=batch_size,
            src_coords=coarse_coordinates,
            dst_coords=fine_coordinates,
            model_comm_group=model_comm_group,
        )
        x_fine = x_fine + self.coarse_to_fine(
            (x_coarse, x_fine),
            batch_size=batch_size,
            shard_info=BipartiteGraphShardInfo(
                src_nodes=shard_sizes_coarse, dst_nodes=shard_sizes_fine, edges=edge_shard_sizes
            ),
            edge_attr=edge_attr.to(dtype=edge_dtype),
            edge_index=edge_index,
            model_comm_group=model_comm_group,
            keep_x_dst_sharded=True,
        )

        # Processor
        noise_kwargs = {}
        if latent.latent_noise is not None:
            noise_kwargs["cond"] = self._fine_noise(latent.latent_noise.detach(), batch_size)
        edge_attr, edge_index, edge_shard_sizes = self.fine_processor_graph_provider.get_edges(
            src_coords=fine_coordinates,
            dst_coords=fine_coordinates,
            batch_size=batch_size,
            model_comm_group=model_comm_group,
        )
        x_fine_proc = self.fine_processor(
            x=x_fine,
            batch_size=batch_size,
            shard_info=GraphShardInfo(nodes=shard_sizes_fine, edges=edge_shard_sizes),
            edge_attr=edge_attr.to(device=x_fine.device, dtype=x_fine.dtype),
            edge_index=edge_index.to(x_fine.device),
            model_comm_group=model_comm_group,
            **noise_kwargs,
        )
        if self.latent_skip:
            x_fine_proc = x_fine_proc + x_fine

        # Decoder
        flat_template = target_template.flatten()
        x_target = self.fine_target_features.tensor(
            batch[name],
            x_data_latent,
            target_forcings.get(name, None),
            flat_template,
            batch_size=batch_size,
            model_comm_group=model_comm_group,
            dataset_name=name,
        )
        edge_attr, edge_index, edge_shard_sizes = self.fine_decoder_graph_provider.get_edges(
            batch_size=batch_size,
            src_coords=fine_coordinates,
            dst_coords=flat_template.coordinates,
            model_comm_group=model_comm_group,
        )
        x_out = self.fine_decoder(
            (x_fine_proc, x_target),
            batch_size=batch_size,
            shard_info=BipartiteGraphShardInfo(
                src_nodes=shard_sizes_fine, dst_nodes=flat_template.shard_sizes, edges=edge_shard_sizes
            ),
            edge_attr=edge_attr.to(dtype=x_fine_proc.dtype),
            edge_index=edge_index,
            model_comm_group=model_comm_group,
            keep_x_dst_sharded=latent.in_out_sharded[name],
        )
        return self._assemble_output(
            x_out,
            source.x_skip,
            target_template,
            dtype=x_out.dtype,
            dataset_name=name,
            target_forcings=target_forcings.get(name, None),
        )

    def _fine_node_trainable(self, name: str, batch_size: int) -> Optional[Tensor]:
        """The fine trainable node parameters of ``name``, repeated per sample, or None."""
        # Absent in models pickled before fine_level.node_trainable_parameters existed.
        fine_node_attributes = getattr(self, "fine_node_attributes", None)
        return None if fine_node_attributes is None else fine_node_attributes(name, batch_size=batch_size)

    def _coarse_source(
        self,
        latent: ProcessedLatent,
        global_forecast: Optional[dict[str, "Source"]],
        num_samples: int,
        model_comm_group: Optional[ProcessGroup] = None,
    ) -> tuple[Tensor, Tensor, ShardSizes, torch.dtype]:
        """What the coarse-to-fine mapper reads (see the class docstring), detached.

        Returns the source rows, ``(batch ensemble grid, channels)``, their coordinates and shard sizes,
        and the dtype of the edge attributes.
        """
        if self.fine_source == "decoded":
            name = self.fine_source_dataset
            if global_forecast is None or name not in global_forecast:
                raise ValueError(f"The fine level reads the global forecast of '{name}': predict it in the same call.")
            forecast = global_forecast[name]
            x_coarse = forecast.flatten().values.detach()
            return x_coarse, forecast.coordinates, get_shard_sizes(x_coarse, 0, model_comm_group), x_coarse.dtype

        x_coarse = latent.x_latent.detach()
        if self.fine_source == "latent_shuffled":
            x_coarse = self._shuffled_latent(x_coarse, num_samples, first_step=latent.fcstep == 0)
        return x_coarse, latent.hidden_coordinates, latent.shard_sizes_hidden, latent.edge_dtype

    def set_shuffled_latent(self, latent: Tensor) -> None:
        """Make the next call of a ``latent_shuffled`` model read ``latent``, whatever its forecast step.

        ``latent`` has the rows of that call's global latent, ``(batch ensemble grid, channels)``. The
        call still keeps its own first-step latent for the next one. Evaluation sets the donor this way
        before every call (see the class docstring).
        """
        assert self.fine_source == "latent_shuffled", (
            f"The fine level reads the {self.fine_source}, not a shuffled one."
        )
        self._fine_set_latent = latent.detach()

    def _shuffled_latent(self, x_latent: Tensor, num_samples: int, first_step: bool) -> Tensor:
        """The global latent of the previous sample at its first step, member by member."""
        if self._fine_set_latent is not None:
            latent, self._fine_set_latent = self._fine_set_latent, None
            if latent.shape != x_latent.shape:
                raise ValueError(
                    f"The latent set to read has shape {tuple(latent.shape)}, the call's {tuple(x_latent.shape)}."
                )
            if first_step:
                self._fine_previous_latent = x_latent.reshape(num_samples, -1, x_latent.shape[-1])[-1:].clone()
            return latent.to(x_latent)
        x_latent = x_latent.reshape(num_samples, -1, x_latent.shape[-1])
        if first_step:
            previous = self._fine_previous_latent
            if previous is None or previous.shape[1:] != x_latent.shape[1:]:
                LOGGER.warning("No global latent of a previous sample of this shape: the fine stream reads zeros.")
                previous = torch.zeros_like(x_latent[:1])
            # torch.cat makes new tensors, also from latents kept under torch.inference_mode.
            self._fine_shuffled_latent = torch.cat([previous.to(x_latent), x_latent[:-1]])
            self._fine_previous_latent = x_latent[-1:].clone()
        shuffled = self._fine_shuffled_latent
        if shuffled is None or shuffled.shape != x_latent.shape:
            raise RuntimeError("source latent_shuffled: a forecast must start at fcstep 0.")
        return shuffled.reshape(-1, x_latent.shape[-1])

    def __getstate__(self) -> dict:
        # The latents kept for latent_shuffled belong to this process's run, not to the model.
        state = super().__getstate__()
        state.pop("_fine_shuffled_latent", None)
        state.pop("_fine_previous_latent", None)
        state.pop("_fine_set_latent", None)
        return state

    def _fine_noise(self, latent_noise: Tensor, batch_size: int) -> Tensor:
        """The global noise conditioning, one row per global node, averaged onto the fine nodes."""
        noise = einops.rearrange(latent_noise, "(batch grid) vars -> batch grid vars", batch=batch_size)
        # In float32: get_edges(dtype=...) would replace the stored matrix with the cast copy, and sparse
        # products have no bfloat16 kernel on CPU.
        matrix = self.fine_noise_projection.get_edges(device=noise.device)
        noise = self.fine_noise_projector(noise.float(), matrix).to(latent_noise.dtype)
        return einops.rearrange(noise, "batch grid vars -> (batch grid) vars")
