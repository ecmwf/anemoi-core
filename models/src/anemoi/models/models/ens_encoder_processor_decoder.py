# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from dataclasses import dataclass, replace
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
from anemoi.models.distributed.graph import shard_tensor
from anemoi.models.distributed.shapes import GraphShardInfo, ShardSizes, get_shard_sizes
from anemoi.models.models import AnemoiModelEncProcDec
from anemoi.models.models.encoder_processor_decoder import EncoderSource, latlons_to_sincos
from anemoi.models.utils.config import get_multiple_datasets_config
from anemoi.utils.config import DotDict

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProcessedLatent:
    """The processed hidden latent of one ensemble forward pass, with what decoding it needs."""

    x_latent: Tensor  # after the latent skip connection
    latent_noise: Tensor | None  # the processor's noise conditioning
    edge_dtype: torch.dtype
    fcstep: int
    batch_ens_size: int
    hidden_coordinates: Tensor
    hidden_coordinates_batched: Tensor
    hidden_batch_sizes: tuple[int, ...]
    shard_sizes_hidden: ShardSizes
    in_out_sharded: dict[str, bool]
    x_skip_dict: dict[str, Tensor | None]
    x_data_latent_dict: dict[str, Tensor]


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
        residual_configs = get_multiple_datasets_config(DotDict(model_config).residual)
        self._datasets_with_residual = {name for name, config in residual_configs.items() if config is not None}
        super().__init__(
            model_config=model_config,
            static_graph_data=static_graph_data,
            dynamic_graph_config=dynamic_graph_config,
            data_indices=data_indices,
            statistics=statistics,
            n_step_input=n_step_input,
            n_step_output=n_step_output,
        )

    def __setstate__(self, state: dict) -> None:
        """Fill in what ensemble models pickled by older anemoi-models versions lack.

        Parameters
        ----------
        state : dict
            The pickled ``__dict__`` of the model.
        """
        super().__setstate__(state)
        # Every dataset had a residual connection in these models.
        if "_datasets_with_residual" not in self.__dict__:
            self._datasets_with_residual = set(self.dataset_names)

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

    def _calculate_input_dim(self, dataset_name: str) -> int:
        base_input_dim = super()._calculate_input_dim(dataset_name)
        base_input_dim += 1  # for forecast step (fcstep)
        if self._conditions_on_residual(dataset_name):
            base_input_dim += self.num_input_channels_prognostic[dataset_name]
        return base_input_dim

    def _conditions_on_residual(self, dataset_name: str) -> bool:
        """Whether the encoder input of ``dataset_name`` carries the prognostic channels of its residual.

        With ``condition_on_residual``, each encoded dataset that is also decoded and has a residual
        connection is conditioned on it.
        """
        return (
            self.condition_on_residual
            and dataset_name in self.dataset2decoder
            and dataset_name in self._datasets_with_residual
        )

    def _condition_source(self, source: EncoderSource, fcstep: int) -> EncoderSource:
        """Append the ensemble conditioning channels to an assembled encoder source.

        We concat first the forecast step, then the residual's prognostic channels if the dataset is
        conditioned on its residual (see :meth:`_conditions_on_residual`).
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

        if self._conditions_on_residual(source.dataset_name):
            extra.append(self._residual_conditioning(source.x_skip, source.dataset_name, x_data_latent))

        return replace(source, x_data_latent=torch.cat([x_data_latent, *extra], dim=-1))

    def _residual_conditioning(self, x_skip: Tensor, dataset_name: str, x_data_latent: Tensor) -> Tensor:
        """The residual's prognostic channels, one row per node, for input conditioning."""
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
        latent = self._process_latent(batch, fcstep=fcstep, model_comm_group=model_comm_group)
        return Batch(self._decode_latent(latent, batch, target_forcings, target_template, model_comm_group))

    def _process_latent(
        self,
        batch: Batch,
        *,
        fcstep: int,
        model_comm_group: Optional[ProcessGroup] = None,
    ) -> ProcessedLatent:
        """Encode the batch onto the hidden mesh, draw the noise and run the processor."""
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
        x_hidden_latent = latlons_to_sincos(hidden_coordinates)
        x_hidden_latent = einops.repeat(x_hidden_latent, "n f -> (repeat n) f", repeat=batch_ens_size)

        hidden_trainable_parameters = self.node_attributes(hidden_name, batch_size=batch_ens_size)
        if hidden_trainable_parameters is not None:
            x_hidden_latent = torch.cat([x_hidden_latent, hidden_trainable_parameters], dim=-1)

        shard_sizes_hidden = get_shard_sizes(x_hidden_latent, 0, model_comm_group)
        x_hidden_latent = shard_tensor(x_hidden_latent, 0, shard_sizes_hidden, model_comm_group)

        # Hidden rows each dataset's encoder edges reach, for an aggregator that masks the rest
        coverage = self._new_coverage()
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
                    coverage=coverage,
                )
            )

        x_latent = self.latent_aggregator(x_hidden_latent, dataset_latents, coverage=coverage)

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

        return ProcessedLatent(
            x_latent=x_latent_proc,
            latent_noise=latent_noise,
            edge_dtype=x_latent.dtype,
            fcstep=fcstep,
            batch_ens_size=batch_ens_size,
            hidden_coordinates=hidden_coordinates,
            hidden_coordinates_batched=hidden_coordinates_batched,
            hidden_batch_sizes=hidden_batch_sizes,
            shard_sizes_hidden=shard_sizes_hidden,
            in_out_sharded=in_out_sharded,
            x_skip_dict=x_skip_dict,
            x_data_latent_dict=x_data_latent_dict,
        )

    def _decode_latent(
        self,
        latent: ProcessedLatent,
        batch: Batch,
        target_forcings: Batch,
        target_template: dict[str, BaseTemplate],
        model_comm_group: Optional[ProcessGroup] = None,
    ) -> dict:
        """Decode the processed latent onto every dataset in the template that has a decoder."""
        x_out_dict = {}
        for dataset_name, target_dataset_template in target_template.items():
            if dataset_name not in self.target_datasets:
                continue

            target_coords, target_data_latent, shard_sizes_data, data_batch_sizes, data_timedeltas = (
                self._assemble_target(
                    batch[dataset_name],
                    latent.x_data_latent_dict.get(dataset_name, None),
                    target_forcings.get(dataset_name, None),
                    target_dataset_template,
                    batch_size=latent.batch_ens_size,
                    model_comm_group=model_comm_group,
                    dataset_name=dataset_name,
                )
            )

            x_out = self._decode_rows(
                dataset_name,
                latent.x_latent,
                (target_coords, target_data_latent, shard_sizes_data, data_batch_sizes, data_timedeltas),
                batch_size=latent.batch_ens_size,
                hidden_coordinates=latent.hidden_coordinates,
                hidden_coordinates_batched=latent.hidden_coordinates_batched,
                hidden_batch_sizes=latent.hidden_batch_sizes,
                shard_sizes_hidden=latent.shard_sizes_hidden,
                edge_dtype=latent.edge_dtype,
                keep_x_dst_sharded=latent.in_out_sharded[dataset_name],  # keep x_out sharded iff in_out_sharded
                model_comm_group=model_comm_group,
            )

            x_out_dict[dataset_name] = self._assemble_output(
                x_out,
                latent.x_skip_dict.get(dataset_name, None),
                target_dataset_template,
                dtype=x_out.dtype,
                dataset_name=dataset_name,
                target_forcings=target_forcings.get(dataset_name, None) if target_forcings is not None else None,
            )

        return x_out_dict
