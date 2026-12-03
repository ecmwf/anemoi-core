# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from dataclasses import replace
from typing import Optional

import einops
import torch
from hydra.utils import instantiate
from torch import Tensor
from torch.distributed.distributed_c10d import ProcessGroup
from torch_geometric.data import HeteroData

from anemoi.models.data.batch import Batch
from anemoi.models.data.sources import BaseTemplate
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.distributed.shapes import GraphShardInfo
from anemoi.models.distributed.shapes import balanced_shard_sizes
from anemoi.models.layers.ensemble import NoiseConditioning
from anemoi.models.models import AnemoiModelEncProcDec
from anemoi.models.models.encoder_processor_decoder import EncoderSource
from anemoi.utils.config import DotDict

LOGGER = logging.getLogger(__name__)


class AnemoiEnsModelEncProcDec(AnemoiModelEncProcDec):
    """Message passing graph neural network with ensemble functionality."""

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
        # Read before super().__init__, which calls _calculate_input_dim.
        self.condition_on_residual = DotDict(model_config).condition_on_residual
        super().__init__(
            model_config=model_config,
            static_graph_data=static_graph_data,
            dynamic_graph_config=dynamic_graph_config,
            data_indices=data_indices,
            statistics=statistics,
            n_step_input=n_step_input,
            n_step_output=n_step_output,
        )

    def _build_networks(
        self,
        model_config: DotDict,
        static_graph: HeteroData,
        dynamic_graph_config: DotDict,
    ) -> None:
        super()._build_networks(model_config, static_graph, dynamic_graph_config)

        self.noise_injector = instantiate(
            model_config.noise_injector,
            _recursive_=False,
            graph_data=static_graph,
            sparse_projector_num_chunks=model_config.get("sparse_projector", {}).get("num_chunks", 1),
        )

        # With decoder noise enabled, each decoder gets the main processor's noise on the hidden mesh and a
        # separate draw for each target row.
        self.decoder_noise_injector = None
        decoder_noise_config = model_config.get("decoder_noise_injector")
        if decoder_noise_config is not None:
            if not isinstance(self.noise_injector, NoiseConditioning):
                raise ValueError(
                    "decoder_noise_injector conditions the decoders on the processor noise as well, so the "
                    f"noise_injector must be a NoiseConditioning (got {type(self.noise_injector).__name__})."
                )
            if decoder_noise_config.noise_channels_dim != model_config.noise_injector.noise_channels_dim:
                raise ValueError(
                    "The decoder and processor noise must have the same number of channels, as the decoder layer "
                    f"norms take both (got {decoder_noise_config.noise_channels_dim} and "
                    f"{model_config.noise_injector.noise_channels_dim})."
                )
            if decoder_noise_config.get("noise_matrix") is not None or decoder_noise_config.get("noise_edges_name"):
                raise ValueError(
                    "decoder_noise_injector draws independent noise for each target row; it takes no "
                    "noise_matrix or noise_edges_name."
                )
            self.decoder_noise_injector = instantiate(decoder_noise_config, _recursive_=False)
        # Decoders that take the decoder noise (decoder_noise: false keeps e.g. a frozen pretrained decoder as is)
        self.noise_conditioned_decoders = {
            name for name, config in model_config.decoders.items() if config.get("decoder_noise", True)
        }

    def __setstate__(self, state: dict) -> None:
        """To ensure compatibility with older checkpoints, we set ``decoder_noise_injector`` to ``None``."""
        super().__setstate__(state)
        if "decoder_noise_injector" not in self.__dict__ and "decoder_noise_injector" not in self._modules:
            self.decoder_noise_injector = None

    def _calculate_input_dim(self, dataset_name: str) -> int:
        base_input_dim = super()._calculate_input_dim(dataset_name)
        base_input_dim += 1  # for forecast step (fcstep)
        if self.condition_on_residual:
            base_input_dim += self.num_input_channels_prognostic[dataset_name]
        return base_input_dim

    def _condition_source(self, source: EncoderSource, fcstep: int) -> EncoderSource:
        """Append the ensemble conditioning channels to an assembled encoder source.

        We concat first the forecast step, then the residual's prognostic channels if
        `condition_on_residual` is set.
        """
        x_data_latent = source.x_data_latent

        extra = [
            torch.full(
                (x_data_latent.shape[0], 1),
                float(fcstep),
                device=x_data_latent.device,
                dtype=x_data_latent.dtype,
            )
        ]

        if self.condition_on_residual:
            extra.append(self._residual_conditioning(source.x_skip, source.dataset_name, x_data_latent))

        return replace(source, x_data_latent=torch.cat([x_data_latent, *extra], dim=-1))

    def _residual_conditioning(self, x_skip: Tensor | None, dataset_name: str, x_data_latent: Tensor) -> Tensor:
        """The residual's prognostic channels, one row per node, for input conditioning."""
        assert x_skip is not None, (
            f"condition_on_residual is set but dataset {dataset_name!r} has no residual; "
            "add one under model.residual.datasets, or turn the conditioning off."
        )
        assert x_skip.ndim == 5, (
            f"Residual conditioning needs a (batch, time, ensemble, grid, variables) residual "
            f"for dataset {dataset_name!r}, got shape {tuple(x_skip.shape)}."
        )
        prognostic = x_skip[:, 0][..., self._internal_input_idx[dataset_name]]
        rows = einops.rearrange(prognostic, "batch ensemble grid vars -> (batch ensemble grid) vars")
        assert rows.shape[0] == x_data_latent.shape[0], (
            f"Residual conditioning for dataset {dataset_name!r} has {rows.shape[0]} rows but the "
            f"input latent has {x_data_latent.shape[0]}; the residual is not on the same nodes."
        )
        return rows

    def forward(
        self,
        batch: Batch,
        target_forcings: Batch,
        target_template: dict[str, BaseTemplate],
        *,
        fcstep: int = 0,
        model_comm_group: Optional[ProcessGroup] = None,
        **_kwargs,
    ) -> Batch:
        """Forward pass of the ensemble model.

        Parameters
        ----------
        batch : Batch
            Batch envelope, one source view per dataset.
        target_forcings : Batch
            Decoder conditioning: the forcing variables at the output valid times.
        target_template : dict[str, BaseTemplate]
            What to predict for each decoded dataset: its nodes (coordinates, timedeltas,
            sizes) and variables, e.g. from :meth:`Source.template`.
        fcstep : int, optional
            Forecast step to condition on, clamped to `min(1, fcstep)`.
        model_comm_group : Optional[ProcessGroup], optional
            Model communication group.

        Returns
        -------
        Batch
            Model output, one source per decoded dataset.
        """
        dataset_names = list(batch.keys())

        batch_size = batch.batch_size
        ensemble_size = batch.ensemble_size

        batch_ens_size = batch_size * ensemble_size  # batch and ensemble dimensions are merged

        in_out_sharded = self._resolve_in_out_sharded(batch)
        for dataset_name in dataset_names:
            self._assert_valid_sharding(batch_size, ensemble_size, in_out_sharded[dataset_name], model_comm_group)

        fcstep = min(1, fcstep)
        # Process each dataset through its corresponding encoder
        hidden_name = self._get_active_hidden_name(dataset_names)
        dataset_latents = {}
        x_skip_dict = {}
        x_data_latent_dict = {}

        # TODO: revisit this (should not need an explicit move to device here)
        hidden_coordinates = self._hidden_coordinates(hidden_name).to(batch.device)
        hidden_coordinates_batched = einops.repeat(hidden_coordinates, "n f -> (repeat n) f", repeat=batch_ens_size)
        hidden_batch_sizes = (hidden_coordinates.shape[0],) * batch_ens_size
        x_hidden_latent, shard_sizes_hidden = self._static_node_features(
            hidden_name, batch_ens_size, batch.device, model_comm_group
        )

        # Encoders, in config order, over their source datasets in listed order
        for encoder_name, source_datasets in self.encoder2datasets.items():
            sources = []
            for dataset_name in source_datasets:
                if dataset_name not in batch:
                    continue

                source = self._prepare_encoder_source(
                    batch[dataset_name],
                    dataset_name=dataset_name,
                    batch_size=batch_ens_size,
                    hidden_coordinates=hidden_coordinates,
                    hidden_coordinates_batched=hidden_coordinates_batched,
                    hidden_batch_sizes=hidden_batch_sizes,
                    shard_sizes_hidden=shard_sizes_hidden,
                    model_comm_group=model_comm_group,
                )
                source = self._condition_source(source, fcstep)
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
                    batch_size=batch_ens_size,
                    model_comm_group=model_comm_group,
                )
            )

        x_latent = self.latent_aggregator(x_hidden_latent, dataset_latents)

        x_latent_noised, latent_noise = self.noise_injector(
            x=x_latent,
            batch_size=batch_size,
            ensemble_size=ensemble_size,
            grid_size=self.graph_geometry.num_nodes[hidden_name],
            grid_shard_sizes=shard_sizes_hidden,
            model_comm_group=model_comm_group,
        )
        noise_kwargs = {"cond": latent_noise} if latent_noise is not None else {}

        processor_edge_attr, processor_edge_index, proc_edge_shard_sizes = self.processor_graph_provider[
            hidden_name
        ].get_edges(
            src_coords=hidden_coordinates,
            dst_coords=hidden_coordinates,
            batch_size=batch_ens_size,
            model_comm_group=model_comm_group,
        )
        processor_edge_attr = processor_edge_attr.to(device=x_latent.device, dtype=x_latent.dtype)
        processor_edge_index = processor_edge_index.to(x_latent.device)

        x_latent_proc = self.processor(
            x=x_latent_noised,
            batch_size=batch_ens_size,
            shard_info=GraphShardInfo(nodes=shard_sizes_hidden, edges=proc_edge_shard_sizes),
            edge_attr=processor_edge_attr,
            edge_index=processor_edge_index,
            model_comm_group=model_comm_group,
            **noise_kwargs,
        )

        # Latent skip connection
        if self.latent_skip:
            x_latent_proc = x_latent_proc + x_latent

        # Decoder
        x_out_dict = {}
        for dataset_name, target_dataset_template in target_template.items():
            if dataset_name not in self.target_datasets:
                continue

            target_coords, target_data_latent, shard_sizes_data, data_batch_sizes, data_timedeltas = (
                self._assemble_target(
                    batch[dataset_name],
                    x_data_latent_dict.get(dataset_name, None),
                    target_forcings.get(dataset_name, None),
                    target_dataset_template,
                    batch_size=batch_ens_size,
                    model_comm_group=model_comm_group,
                    dataset_name=dataset_name,
                )
            )

            mapper_kwargs, node_cond = None, None
            if (
                self.decoder_noise_injector is not None
                and self.dataset2decoder[dataset_name] in self.noise_conditioned_decoders
            ):
                device = target_data_latent.device
                num_target_rows = sum(shard_sizes_data) if shard_sizes_data is not None else target_data_latent.shape[0]
                target_noise = self.decoder_noise_injector.noise_for_rows(
                    num_target_rows, shard_sizes_data, device=device, model_comm_group=model_comm_group
                )
                mapper_kwargs = {"cond": (latent_noise, target_noise)}

                def node_cond(name: str, device: torch.device = device) -> Tensor:
                    # The processor noise on the hidden mesh; a separate draw per node elsewhere, split across the
                    # group like the node features.
                    if name == hidden_name:
                        return latent_noise
                    num_rows = self.graph_geometry.num_nodes[name] * batch_ens_size
                    return self.decoder_noise_injector.noise_for_rows(
                        num_rows,
                        balanced_shard_sizes(num_rows, model_comm_group),
                        device=device,
                        model_comm_group=model_comm_group,
                    )

            x_out = self._decode_rows(
                dataset_name,
                x_latent_proc,
                (target_coords, target_data_latent, shard_sizes_data, data_batch_sizes, data_timedeltas),
                batch_size=batch_ens_size,
                shard_sizes_hidden=shard_sizes_hidden,
                edge_dtype=x_latent.dtype,
                keep_x_dst_sharded=in_out_sharded[dataset_name],  # keep x_out sharded iff in_out_sharded
                model_comm_group=model_comm_group,
                mapper_kwargs=mapper_kwargs,
                node_cond=node_cond,
            )

            x_out_dict[dataset_name] = self._assemble_output(
                x_out,
                x_skip_dict.get(dataset_name, None),
                target_dataset_template,
                dtype=x_out.dtype,
                dataset_name=dataset_name,
            )

        return Batch(x_out_dict)
