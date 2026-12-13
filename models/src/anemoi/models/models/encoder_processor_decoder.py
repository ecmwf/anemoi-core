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
from anemoi.models.models import BaseGraphModel
from anemoi.utils.config import DotDict

LOGGER = logging.getLogger(__name__)


class AnemoiModelEncProcDec(BaseGraphModel):
    """Message passing graph neural network."""

    supports_skip_input: bool = True
    supports_categorical_embeddings: bool = True
    supports_input_groups: bool = True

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
        if "supports_input_groups" not in cls.__dict__ and (
            cls._assemble_input is not AnemoiModelEncProcDec._assemble_input
            or cls._calculate_input_dim is not AnemoiModelEncProcDec._calculate_input_dim
        ):
            cls.supports_input_groups = False

    def _build_networks(self, model_config: DotDict) -> None:
        """Builds the model components."""
        # Encoder data -> hidden
        self.encoder_graph_provider = torch.nn.ModuleDict()
        self.encoder = torch.nn.ModuleDict()
        for dataset_name in self.dataset_names:
            # Create graph providers
            self.encoder_graph_provider[dataset_name] = create_graph_provider(
                graph=self._graph_data[(dataset_name, "to", self._graph_name_hidden)],
                edge_attributes=model_config.model.encoder.get("sub_graph_edge_attributes"),
                src_size=self.node_attributes.num_nodes[dataset_name],
                dst_size=self.node_attributes.num_nodes[self._graph_name_hidden],
                trainable_size=model_config.model.encoder.get("trainable_size", 0),
            )

            self.encoder[dataset_name] = instantiate(
                model_config.model.encoder,
                _recursive_=False,  # Avoids instantiation of layer_kernels here
                in_channels_src=self.input_dim[dataset_name],
                in_channels_dst=self.input_dim_latent,
                hidden_dim=self.num_channels,
                edge_dim=self.encoder_graph_provider[dataset_name].edge_dim,
                **self._node_coords(
                    model_config.model.encoder,
                    src_node_coords=[dataset_name],
                    dst_node_coords=[self._graph_name_hidden],
                ),
            )

        # Processor hidden -> hidden
        self.processor_graph_provider = create_graph_provider(
            graph=self._graph_data[(self._graph_name_hidden, "to", self._graph_name_hidden)],
            edge_attributes=model_config.model.processor.get("sub_graph_edge_attributes"),
            src_size=self.node_attributes.num_nodes[self._graph_name_hidden],
            dst_size=self.node_attributes.num_nodes[self._graph_name_hidden],
            trainable_size=model_config.model.processor.get("trainable_size", 0),
        )

        self.processor = instantiate(
            model_config.model.processor,
            _recursive_=False,  # Avoids instantiation of layer_kernels here
            num_channels=self.num_channels,
            edge_dim=self.processor_graph_provider.edge_dim,
            **self._node_coords(model_config.model.processor, node_coords=[self._graph_name_hidden]),
        )

        # Decoder hidden -> data
        self.decoder_graph_provider = torch.nn.ModuleDict()
        self.decoder = torch.nn.ModuleDict()
        for dataset_name in self.dataset_names:
            self.decoder_graph_provider[dataset_name] = create_graph_provider(
                graph=self._graph_data[(self._graph_name_hidden, "to", dataset_name)],
                edge_attributes=model_config.model.decoder.get("sub_graph_edge_attributes"),
                src_size=self.node_attributes.num_nodes[self._graph_name_hidden],
                dst_size=self.node_attributes.num_nodes[dataset_name],
                trainable_size=model_config.model.decoder.get("trainable_size", 0),
            )

            self.decoder[dataset_name] = instantiate(
                model_config.model.decoder,
                _recursive_=False,  # Avoids instantiation of layer_kernels here
                in_channels_src=self.num_channels,
                in_channels_dst=self.target_dim[dataset_name],
                hidden_dim=self.num_channels,
                out_channels_dst=self.output_dim[dataset_name],
                edge_dim=self.decoder_graph_provider[dataset_name].edge_dim,
                **self._node_coords(
                    model_config.model.decoder,
                    src_node_coords=[self._graph_name_hidden],
                    dst_node_coords=[dataset_name],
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

        # After the residual, which reads the raw columns: categorical and grouped embeddings.
        # normalize and add data positional info (lat/lon)
        x_data_latent = torch.cat(
            (
                self._flatten_encoder_input(x, dataset_name),
                node_attributes_data,
            ),
            dim=-1,  # feature dimension
        )

        return x_data_latent, x_skip, grid_shard_sizes

    def _assemble_output(
        self,
        x_out: torch.Tensor,
        x_skip: torch.Tensor,
        batch_size: int,
        ensemble_size: int,
        dtype: torch.dtype,
        dataset_name: str,
        decoder_forcing: Optional[torch.Tensor] = None,
    ):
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
        assert x_skip.ndim == 5, "Residual must be (batch, time, ensemble, grid, vars)."
        assert (
            x_skip.shape[1] == x_out.shape[1]
        ), f"Residual time dimension ({x_skip.shape[1]}) must match output time dimension ({x_out.shape[1]})."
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
        assert not (
            in_out_sharded and model_comm_group is None
        ), "If input is sharded, model_comm_group must be provided."

        if model_comm_group is not None:
            assert (
                model_comm_group.size() == 1 or batch_size == 1
            ), "Only batch size of 1 is supported when model is sharded across GPUs"

            assert (
                model_comm_group.size() == 1 or ensemble_size == 1
            ), "Ensemble size per device must be 1 when model is sharded across GPUs"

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
            Additional keyword arguments (unused).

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
        dataset_latents = {}
        x_skip_dict = {}
        x_data_latent_dict = {}
        shard_sizes_data_dict = {}

        x_hidden_latent = self.node_attributes(self._graph_name_hidden, batch_size=batch_size)
        shard_sizes_hidden = get_shard_sizes(x_hidden_latent, 0, model_comm_group)
        x_hidden_latent = shard_tensor(x_hidden_latent, 0, shard_sizes_hidden, model_comm_group)

        for dataset_name in dataset_names:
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
                skip_input=dataset_skip_input,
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
            x_data_latent, x_latent = self.encoder[dataset_name](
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
        x_latent = sum(dataset_latents.values())

        # Processor
        (
            processor_edge_attr,
            processor_edge_index,
            proc_edge_shard_sizes,
        ) = self.processor_graph_provider.get_edges(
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
            # Compute decoder edges using updated latent representation
            (
                decoder_edge_attr,
                decoder_edge_index,
                dec_edge_shard_sizes,
            ) = self.decoder_graph_provider[
                dataset_name
            ].get_edges(batch_size=batch_size, model_comm_group=model_comm_group)

            dec_shard_info = BipartiteGraphShardInfo(
                src_nodes=shard_sizes_hidden,
                dst_nodes=shard_sizes_data_dict[dataset_name],  # None if not sharded
                edges=dec_edge_shard_sizes,
            )

            # The bounding reads the raw (unflattened) forcings, e.g. the sp anchor's orography.
            dataset_decoder_forcing = None if decoder_forcings is None else decoder_forcings.get(dataset_name)
            x_dst = self._append_decoder_forcings(
                x_data_latent_dict[dataset_name],
                decoder_forcings,
                dataset_name,
                ensemble_size,
            )

            x_out = self.decoder[dataset_name](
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
                x_skip_dict[dataset_name],
                batch_size,
                ensemble_size,
                x[dataset_name].dtype,
                dataset_name,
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
