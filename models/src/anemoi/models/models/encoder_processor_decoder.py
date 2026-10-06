# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from typing import Optional

import einops
import torch
from hydra.utils import instantiate
from torch import Tensor
from torch.distributed.distributed_c10d import ProcessGroup

from anemoi.models.distributed.graph import shard_tensor
from anemoi.models.distributed.shapes import BipartiteGraphShardInfo
from anemoi.models.distributed.shapes import DatasetShardSizes
from anemoi.models.distributed.shapes import GraphShardInfo
from anemoi.models.distributed.shapes import ShardSizes
from anemoi.models.distributed.shapes import get_shard_sizes
from anemoi.models.layers.graph_provider import create_graph_provider
from anemoi.models.layers.processor import NoOpProcessor
from anemoi.models.models import BaseGraphModel
from anemoi.utils.config import DotDict

LOGGER = logging.getLogger(__name__)


class AnemoiModelEncProcDec(BaseGraphModel):
    """Message passing graph neural network."""

    supports_skip_input: bool = True
    supports_categorical_embeddings: bool = True

    def __init_subclass__(cls, **kwargs) -> None:
        """Default subclasses that override ``forward`` to not supporting ``skip_input``.

        ``forward`` threads ``skip_input`` to ``_assemble_input``; a subclass that
        replaces it drops the tensor on the floor via ``**kwargs`` unless it threads
        it too. Inheriting the parent's ``True`` would therefore advertise support
        that is not there, and callers checking the flag would be misled rather than
        protected. A subclass that does honour ``skip_input`` opts back in by setting
        ``supports_skip_input = True`` in its own body.
        """
        super().__init_subclass__(**kwargs)
        if "supports_skip_input" not in cls.__dict__ and cls.forward is not AnemoiModelEncProcDec.forward:
            cls.supports_skip_input = False
        # Same reasoning for categorical embeddings: a subclass that rebuilds the encoder
        # input or its width would otherwise feed raw codes into a mis-sized encoder.
        if "supports_categorical_embeddings" not in cls.__dict__ and (
            cls._assemble_input is not AnemoiModelEncProcDec._assemble_input
            or cls._calculate_input_dim is not AnemoiModelEncProcDec._calculate_input_dim
        ):
            cls.supports_categorical_embeddings = False

    def _build_networks(self, model_config: DotDict) -> None:
        """Builds the model components."""
        # Encoder data -> hidden
        self.encoder_graph_provider = torch.nn.ModuleDict()
        for dataset_name in self.dataset_names:
            if dataset_name not in self.input_datasets:
                LOGGER.info(
                    f"Dataset {dataset_name} is not part of the input as it doesn't have a corresponding encoder."
                )
                continue

            encoder_config = model_config.encoders[self.dataset2encoder[dataset_name]]
            hidden_name = self.dataset2hidden[dataset_name]

            # Create graph providers
            self.encoder_graph_provider[dataset_name] = create_graph_provider(
                graph=self._graph_data[(dataset_name, "to", hidden_name)],
                edge_attributes=encoder_config.mapper.get("sub_graph_edge_attributes"),
                src_size=self.node_attributes.num_nodes[dataset_name],
                dst_size=self.node_attributes.num_nodes[hidden_name],
                trainable_size=encoder_config.mapper.get("trainable_size", 0),
            )

        self.encoder = torch.nn.ModuleDict()
        for encoder_name, encoder_config in model_config.encoders.items():
            encoder_in_channels_src = [self.input_dim[d] for d in self.encoder2datasets[encoder_name]]
            assert all(ch == encoder_in_channels_src[0] for ch in encoder_in_channels_src), (
                f"All datasets for encoder {encoder_name} must have the same input dimension, "
                f"but got {encoder_in_channels_src}."
            )
            encoder_edge_dims = [self.encoder_graph_provider[d].edge_dim for d in encoder_config.source_datasets]
            assert all(dim == encoder_edge_dims[0] for dim in encoder_edge_dims), (
                f"All datasets for encoder {encoder_name} must have the same edge dimension, "
                f"but got {encoder_edge_dims}."
            )

            self.encoder[encoder_name] = instantiate(
                encoder_config.mapper,
                _recursive_=False,  # Avoids instantiation of layer_kernels here
                in_channels_src=encoder_in_channels_src[0],
                in_channels_dst=self.input_dim_latent,
                edge_dim=encoder_edge_dims[0],
                **self._node_coords(
                    encoder_config.mapper,
                    src_node_coords=list(encoder_config.source_datasets),
                    dst_node_coords=[self.dataset2hidden[d] for d in encoder_config.source_datasets],
                ),
            )

        # Latent aggregator: combines encoder outputs before the processor
        self._build_latent_aggregator(model_config.latent_aggregator)

        # Processor hidden -> hidden
        self.processor_graph_provider = torch.nn.ModuleDict()
        for hidden_name in self.hidden_names:
            self.processor_graph_provider[hidden_name] = create_graph_provider(
                graph=self._graph_data[(hidden_name, "to", hidden_name)],
                edge_attributes=model_config.processor.get("sub_graph_edge_attributes"),
                src_size=self.node_attributes.num_nodes[hidden_name],
                dst_size=self.node_attributes.num_nodes[hidden_name],
                trainable_size=model_config.processor.get("trainable_size", 0),
            )
        processor_edge_dims = [provider.edge_dim for provider in self.processor_graph_provider.values()]
        assert all(dim == processor_edge_dims[0] for dim in processor_edge_dims), (
            f"All hidden meshes must have the same processor edge dimension, got {processor_edge_dims}."
        )
        processor_edge_dim = processor_edge_dims[0]

        self.processor = instantiate(
            model_config.processor,
            _recursive_=False,  # Avoids instantiation of layer_kernels here
            edge_dim=processor_edge_dim,
            **self._node_coords(model_config.processor, node_coords=list(self.hidden_names)),
        )

        assert (
            isinstance(self.processor, NoOpProcessor)
            or self.processor.num_channels == self.latent_aggregator.hidden_dim
        ), (
            f"Processor number of channels ({self.processor.num_channels}) must match latent aggregator output channels"
            f" ({self.latent_aggregator.hidden_dim})."
        )

        # Decoder hidden -> data
        self.decoder_graph_provider = torch.nn.ModuleDict()
        for dataset_name in self.dataset_names:
            if dataset_name not in self.target_datasets:
                LOGGER.info(
                    f"Dataset {dataset_name} is not part of the output as it doesn't have a corresponding decoder."
                )
                continue

            decoder_config = model_config.decoders[self.dataset2decoder[dataset_name]]
            hidden_name = self.dataset2hidden[dataset_name]
            self.decoder_graph_provider[dataset_name] = create_graph_provider(
                graph=self._graph_data[(hidden_name, "to", dataset_name)],
                edge_attributes=decoder_config.mapper.get("sub_graph_edge_attributes"),
                src_size=self.node_attributes.num_nodes[hidden_name],
                dst_size=self.node_attributes.num_nodes[dataset_name],
                trainable_size=decoder_config.mapper.get("trainable_size", 0),
            )

        self.decoder = torch.nn.ModuleDict()
        for decoder_name, decoder_config in model_config.decoders.items():
            decoder_in_channels_dst = [self.target_dim[d] for d in self.decoder2datasets[decoder_name]]
            assert all(ch == decoder_in_channels_dst[0] for ch in decoder_in_channels_dst), (
                f"All datasets for decoder {decoder_name} must have the same target dimension, "
                f"but got {decoder_in_channels_dst}."
            )
            decoder_output_channels_dst = [self.output_dim[d] for d in self.decoder2datasets[decoder_name]]
            assert all(ch == decoder_output_channels_dst[0] for ch in decoder_output_channels_dst), (
                f"All datasets for decoder {decoder_name} must have the same output dimension, "
                f"but got {decoder_output_channels_dst}."
            )
            decoder_edge_dims = [self.decoder_graph_provider[d].edge_dim for d in decoder_config.target_datasets]
            assert all(dim == decoder_edge_dims[0] for dim in decoder_edge_dims), (
                f"All datasets for decoder {decoder_name} must have the same edge dimension, "
                f"but got {decoder_edge_dims}."
            )

            self.decoder[decoder_name] = instantiate(
                decoder_config.mapper,
                _recursive_=False,  # Avoids instantiation of layer_kernels here
                in_channels_src=self.latent_aggregator.hidden_dim,
                in_channels_dst=decoder_in_channels_dst[0],
                out_channels_dst=decoder_output_channels_dst[0],
                edge_dim=decoder_edge_dims[0],
                **self._node_coords(
                    decoder_config.mapper,
                    src_node_coords=[self.dataset2hidden[d] for d in decoder_config.target_datasets],
                    dst_node_coords=list(decoder_config.target_datasets),
                ),
            )

    def _node_coords(self, component_config: DotDict, **node_names: list[str]) -> dict[str, Tensor]:
        """Node coordinates for a model component, which neighbourhood attention and rotary embeddings need.

        Each keyword names the graph nodes whose coordinates the component receives under that
        keyword. Several names, for datasets sharing an encoder or decoder, must share one grid.
        """
        uses_positions = (
            component_config.get("attention_implementation") == "neighbourhood"
            or component_config.get("rotary_embeddings") is not None
        )
        if not uses_positions:
            return {}
        node_coords = {}
        for keyword, names in node_names.items():
            coords = self._graph_data[names[0]].x
            for name in names[1:]:
                other = self._graph_data[name].x
                if other.shape != coords.shape or not torch.equal(other, coords):
                    raise ValueError(
                        f"Nodes {list(names)} share a model component that uses node positions, so they must be the same nodes."
                    )
            node_coords[keyword] = coords
        return node_coords

    def _assemble_input(
        self,
        x: torch.Tensor,
        batch_size: int,
        grid_shard_sizes: DatasetShardSizes | None,
        model_comm_group: ProcessGroup | None = None,
        dataset_name: str | None = None,
        skip_input: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, ShardSizes]:
        """Assemble the encoder source features and the residual skip for a single dataset.

        Flattens the raw input over ``(batch, ensemble, grid)`` and ``(time, vars)``, concatenates
        the per-node attributes on the feature dimension, and computes the residual skip tensor.

        Parameters
        ----------
        x : Tensor
            Raw input for this dataset, shaped ``(batch, time, ensemble, grid, vars)``.
        batch_size : int
            Number of samples in the batch, used to repeat the node attributes.
        grid_shard_sizes : DatasetShardSizes or None
            Grid shard sizes for every dataset. ``None`` means no dataset is sharded.
        model_comm_group : ProcessGroup or None, optional
            Group of devices that share the model when the grid is sharded.
        dataset_name : str or None, optional
            Name of the dataset to assemble. Required.
        skip_input : Tensor or None, optional
            Replaces ``x`` as the source of the residual skip; the encoder still reads ``x``.

        Returns
        -------
        tuple[Tensor, Tensor, ShardSizes]
            ``(x_data_latent, x_skip, grid_shard_sizes)`` where ``x_data_latent`` is the encoder
            source input, and ``x_skip`` is the residual to add to the decoder output.
        """
        assert dataset_name is not None, "dataset_name must be provided when using multiple datasets."
        node_attributes_data = self.node_attributes(dataset_name, batch_size=batch_size)
        grid_shard_sizes = grid_shard_sizes[dataset_name] if grid_shard_sizes is not None else None

        # The encoder always sees ``x``. ``skip_input``, when given, replaces it as
        # the source of the additive skip connection only.
        x_skip = self.residual[dataset_name](
            x if skip_input is None else skip_input,
            grid_shard_sizes=grid_shard_sizes,
            model_comm_group=model_comm_group,
            n_step_output=self.n_step_output,
        )

        if grid_shard_sizes is not None:
            node_attributes_data = shard_tensor(node_attributes_data, 0, grid_shard_sizes, model_comm_group)

        # After the residual, which reads the raw columns: swap raw categorical codes for embeddings.
        # getattr: models pickled before categorical embeddings existed lack the attribute.
        if dataset_name in getattr(self, "categorical_embeddings", {}):
            x = self._embed_categorical_inputs(x, dataset_name)

        # normalize and add data positional info (lat/lon)
        x_data_latent = torch.cat(
            (
                einops.rearrange(x, "batch time ensemble grid vars -> (batch ensemble grid) (time vars)"),
                node_attributes_data,
            ),
            dim=-1,  # feature dimension
        )

        return x_data_latent, x_skip, grid_shard_sizes

    def _assemble_targets(
        self,
        x_input_data: Tensor,
        x_encoded_data: Tensor | None,
        batch_size: int,
        grid_shard_sizes: DatasetShardSizes | None = None,
        model_comm_group: ProcessGroup | None = None,
        dataset_name: str | None = None,
    ) -> tuple[Tensor, ShardSizes]:
        """Assemble the decoder destination features for a single dataset.

        Concatenates the feature blocks listed in ``decoders_target_input`` for this dataset's
        decoder into the per-node vector fed to the decoder as ``x_dst``.

        Parameters
        ----------
        x_input_data : Tensor
            Raw input for this dataset, shaped ``(batch, time, ensemble, grid, vars)``.
        x_encoded_data : Tensor or None
            Data-node output of this dataset's encoder, or ``None`` when the dataset has
            no encoder.
        batch_size : int
            Number of samples in the batch.
        grid_shard_sizes : DatasetShardSizes or None, optional
            Grid shard sizes for every dataset. ``None`` means no dataset is sharded.
        model_comm_group : ProcessGroup or None, optional
            Group of devices that share the model when the grid is sharded.
        dataset_name : str or None, optional
            Name of the dataset to assemble. Required.

        Returns
        -------
        tuple[Tensor, ShardSizes]
            ``(x_target_latent, grid_shard_sizes)`` where ``x_target_latent`` has width
            ``target_dim[dataset_name]``.
        """
        assert dataset_name is not None, "dataset_name must be provided when using multiple datasets."

        grid_shard_sizes = grid_shard_sizes[dataset_name] if grid_shard_sizes is not None else None

        x_target_latent = self.decoders_target_input[self.dataset2decoder[dataset_name]].tensor(
            x_input_data,
            x_encoded_data,
            batch_size=batch_size,
            grid_shard_sizes=grid_shard_sizes,
            model_comm_group=model_comm_group,
            dataset_name=dataset_name,
        )

        return x_target_latent, grid_shard_sizes

    def _assemble_output(
        self,
        x_out: torch.Tensor,
        x_skip: torch.Tensor | None,
        batch_size: int,
        ensemble_size: int,
        dtype: torch.dtype,
        dataset_name: str,
        decoder_forcing: Optional[torch.Tensor] = None,
    ):
        """Reshape decoder output, add the prognostic residual and apply output boundings.

        Rearranges the flat decoder output back to ``(batch, time, ensemble, grid, vars)``, adds
        ``x_skip`` on the prognostic channels, and applies the per-dataset ``boundings`` in
        config order.
        """
        x_out = (
            einops.rearrange(
                x_out,
                "(batch ensemble grid) (time vars) -> batch time ensemble grid vars",
                batch=batch_size,
                ensemble=ensemble_size,
                time=self.n_step_output,
            )
            .to(dtype=dtype)
            .clone()
        )

        # residual connection (just for the prognostic variables)
        assert dataset_name is not None, "dataset_name must be provided for multi-dataset case"
        if x_skip is not None:
            assert x_skip.ndim == 5, "Residual must be (batch, time, ensemble, grid, vars)."
            assert x_skip.shape[1] == x_out.shape[1], (
                f"Residual time dimension ({x_skip.shape[1]}) must match output time dimension ({x_out.shape[1]})."
            )
            x_out[..., self._internal_output_idx[dataset_name]] += x_skip[..., self._internal_input_idx[dataset_name]]

        for bounding in self.boundings[dataset_name]:
            # bounding performed in the order specified in the config file
            if getattr(bounding, "requires_decoder_forcing", False):
                # (batch, time, ensemble, grid, channels), aligned with x_out
                x_out = bounding(x_out, decoder_forcing=decoder_forcing)
            else:
                x_out = bounding(x_out)
        return x_out

    def _assert_valid_sharding(
        self,
        batch_size: int,
        ensemble_size: int,
        in_out_sharded: bool,
        model_comm_group: Optional[ProcessGroup] = None,
    ) -> None:
        assert not (in_out_sharded and model_comm_group is None), (
            "If input is sharded, model_comm_group must be provided."
        )

        if model_comm_group is not None:
            assert model_comm_group.size() == 1 or batch_size == 1, (
                "Only batch size of 1 is supported when model is sharded across GPUs"
            )

            assert model_comm_group.size() == 1 or ensemble_size == 1, (
                "Ensemble size per device must be 1 when model is sharded across GPUs"
            )

    def forward(
        self,
        x: dict[str, Tensor],
        *,
        model_comm_group: Optional[ProcessGroup] = None,
        grid_shard_sizes: DatasetShardSizes | None = None,
        decoder_forcings: Optional[dict[str, Tensor]] = None,
        skip_input: Optional[dict[str, Tensor]] = None,
        **kwargs,
    ) -> dict[str, Tensor]:
        """Forward pass of the model.

        Parameters
        ----------
        x : dict[str, Tensor]
            Input data.
        model_comm_group : Optional[ProcessGroup], optional
            Model communication group, by default None.
        grid_shard_sizes : DatasetShardSizes, optional
            Per-dataset shard sizes for the grid dimension. ``None`` means the
            corresponding dataset is replicated, not sharded.
        decoder_forcings : Optional[dict[str, Tensor]], optional
            Per-dataset decoder-forcing tensors of shape
            ``(batch, n_step_output, ensemble, grid, num_decoder_forcing_channels)``
            concatenated onto the decoder destination features. Already normalized
            and, under grid sharding, sharded consistently with ``x``.
        skip_input : Optional[dict[str, Tensor]], optional
            Per-dataset tensors, same shape as ``x``, replacing ``x`` as the source
            of the additive skip connection. The encoder still sees ``x``, so this
            decouples what informs the prediction from what is added back to it.
            Already normalized and, under grid sharding, sharded consistently with
            ``x``. ``None`` (the default) leaves the residual reading ``x``.
        **kwargs
            Additional model-specific arguments.

        Returns
        -------
        dict[str, Tensor]
            Output of the model, with the same shape as the input (sharded if input is sharded).
        """
        dataset_names = list(x.keys())

        # Extract and validate batch & ensemble sizes across datasets
        batch_size = self._get_consistent_dim(x, 0)
        ensemble_size = self._get_consistent_dim(x, 2)

        in_out_sharded = self._resolve_in_out_sharded(
            dataset_names=dataset_names,
            grid_shard_sizes=grid_shard_sizes,
        )
        for dataset_name in dataset_names:
            self._assert_valid_sharding(batch_size, ensemble_size, in_out_sharded[dataset_name], model_comm_group)

        # Process each dataset through its corresponding encoder
        hidden_name = self._get_active_hidden_name(dataset_names)
        dataset_latents = {}
        x_skip_dict = {}
        x_data_latent_dict = {}
        shard_sizes_data_dict = {}

        x_hidden_latent = self.node_attributes(hidden_name, batch_size=batch_size)
        shard_sizes_hidden = get_shard_sizes(x_hidden_latent, 0, model_comm_group)
        x_hidden_latent = shard_tensor(x_hidden_latent, 0, shard_sizes_hidden, model_comm_group)

        for dataset_name in x.keys():
            if dataset_name not in self.input_datasets:
                continue

            # Indexed strictly, unlike the tolerant `dataset_name in decoder_forcings`
            # lookup below: a missing decoder forcing is normal, but a missing
            # skip_input key means the caller believes it supplied a residual base and
            # did not. Falling back to x would silently restore the very tensor the
            # override exists to replace, so a KeyError is the safer failure.
            dataset_skip_input = None if skip_input is None else skip_input[dataset_name]
            assert dataset_skip_input is None or dataset_skip_input.shape == x[dataset_name].shape, (
                f"skip_input['{dataset_name}'] shape {tuple(dataset_skip_input.shape)} must match "
                f"x shape {tuple(x[dataset_name].shape)}."
            )
            x_data_latent, x_skip, shard_sizes_data = self._assemble_input(
                x[dataset_name],
                batch_size=batch_size,
                grid_shard_sizes=grid_shard_sizes,
                model_comm_group=model_comm_group,
                dataset_name=dataset_name,
                **({} if dataset_skip_input is None else {"skip_input": dataset_skip_input}),
            )
            x_skip_dict[dataset_name] = x_skip
            shard_sizes_data_dict[dataset_name] = shard_sizes_data

            (
                encoder_edge_attr,
                encoder_edge_index,
                enc_edge_shard_sizes,
            ) = self.encoder_graph_provider[dataset_name].get_edges(
                batch_size=batch_size,
                model_comm_group=model_comm_group,
            )

            enc_shard_info = BipartiteGraphShardInfo(
                src_nodes=shard_sizes_data,  # None if not sharded (in_out_sharded=False)
                dst_nodes=shard_sizes_hidden,
                edges=enc_edge_shard_sizes,
            )

            # Encoder for this dataset
            encoder_name = self.dataset2encoder[dataset_name]
            x_data_latent, x_latent = self.encoder[encoder_name](
                (x_data_latent, x_hidden_latent),
                batch_size=batch_size,
                shard_info=enc_shard_info,
                edge_attr=encoder_edge_attr,
                edge_index=encoder_edge_index,
                model_comm_group=model_comm_group,
                keep_x_dst_sharded=True,  # always keep x_latent sharded for the processor
            )
            x_data_latent_dict[dataset_name] = x_data_latent
            dataset_latents[dataset_name] = x_latent

        # Combine all dataset latents
        x_latent = self.latent_aggregator(x_hidden_latent, dataset_latents)

        # Processor
        (
            processor_edge_attr,
            processor_edge_index,
            proc_edge_shard_sizes,
        ) = self.processor_graph_provider[hidden_name].get_edges(
            batch_size=batch_size,
            model_comm_group=model_comm_group,
        )

        x_latent_proc = self.processor(
            x=x_latent,
            batch_size=batch_size,
            shard_info=GraphShardInfo(nodes=shard_sizes_hidden, edges=proc_edge_shard_sizes),
            edge_attr=processor_edge_attr,
            edge_index=processor_edge_index,
            model_comm_group=model_comm_group,
        )

        # Latent skip connection
        if self.latent_skip:
            x_latent_proc = x_latent_proc + x_latent

        # Decoder
        x_out_dict = {}
        for dataset_name in dataset_names:
            if dataset_name not in self.target_datasets:
                continue
            x_target_latent, shard_sizes_target = self._assemble_targets(
                x[dataset_name],
                x_data_latent_dict.get(dataset_name, None),
                batch_size,
                grid_shard_sizes,
                model_comm_group,
                dataset_name,
            )

            # Compute decoder edges using updated latent representation
            (
                decoder_edge_attr,
                decoder_edge_index,
                dec_edge_shard_sizes,
            ) = self.decoder_graph_provider[dataset_name].get_edges(
                batch_size=batch_size, model_comm_group=model_comm_group
            )

            dec_shard_info = BipartiteGraphShardInfo(
                src_nodes=shard_sizes_hidden,
                dst_nodes=shard_sizes_target,  # None if not sharded
                edges=dec_edge_shard_sizes,
            )

            # The bounding reads the raw (unflattened) forcings, e.g. the sp anchor's orography.
            dataset_decoder_forcing = None if decoder_forcings is None else decoder_forcings.get(dataset_name)
            x_dst = self._append_decoder_forcings(
                x_target_latent,
                decoder_forcings,
                dataset_name,
                ensemble_size,
            )

            decoder_name = self.dataset2decoder[dataset_name]
            x_out = self.decoder[decoder_name](
                (x_latent_proc, x_dst),
                batch_size=batch_size,
                shard_info=dec_shard_info,
                edge_attr=decoder_edge_attr,
                edge_index=decoder_edge_index,
                model_comm_group=model_comm_group,
                keep_x_dst_sharded=in_out_sharded[dataset_name],  # keep x_out sharded iff in_out_sharded
            )

            x_out_dict[dataset_name] = self._assemble_output(
                x_out,
                x_skip_dict.get(dataset_name, None),
                batch_size=batch_size,
                ensemble_size=ensemble_size,
                dtype=x[dataset_name].dtype,
                dataset_name=dataset_name,
                decoder_forcing=dataset_decoder_forcing,
            )

        return x_out_dict

    def fill_metadata(self, md_dict) -> None:
        for dataset in self.input_dim.keys():
            shapes = {
                "variables": self.input_dim[dataset],
                "input_timesteps": self.n_step_input,
                "ensemble": 1,
                "grid": None,  # grid size is dynamic
            }
            md_dict["metadata_inference"][dataset]["shapes"] = shapes
