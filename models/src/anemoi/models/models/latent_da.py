# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Latent data-assimilation model: the state is a latent ``z`` on the hidden mesh.

One cycle step is::

    z_b(t)   = step(z_a(t - dt), x(t))        # F: forcings(t) projected to hidden, processor, post-LN
    z_a(t)   = assimilate(z_b(t), x(t))       # U: grouped embeddings -> encoder -> residual update, post-LN
    y(t)     = decode(z(t), x(t), heads)      # per-head hidden -> data mappers + residual base + boundings

Observations never enter the state directly, only through ``assimilate``. ``decode`` uses
the destination features each head declares (static forcings for conventional variables,
scan geometry and satellite id for a satellite group), read from ``x(t)`` at the
target time, never the encoder's data-side output, so a decode cannot copy observations.

The residual base is the configured residual applied to an all-zero input: a
``ClimatologySkipConnection(fill_missing_only=True)`` group yields climatology and a
``SkipConnection`` group yields zero (full-field decode).

The training loop lives in :class:`anemoi.training.train.methods.latent_da.LatentDATraining`;
``forward`` is not defined (there is no single-call state update).

Grid sharding across GPUs (``num_gpus_per_model > 1``) is not supported yet.
"""

from __future__ import annotations

import logging
from typing import Optional

import einops
import torch
from hydra.utils import instantiate
from torch import Tensor
from torch import nn
from torch.distributed.distributed_c10d import ProcessGroup
from torch.utils.checkpoint import checkpoint
from torch_geometric.utils import scatter

from anemoi.models.distributed.shapes import BipartiteGraphShardInfo
from anemoi.models.distributed.shapes import GraphShardInfo
from anemoi.models.distributed.shapes import get_shard_sizes
from anemoi.models.layers.graph_provider import create_graph_provider
from anemoi.models.layers.grouped_embedding import resolve_group_variables
from anemoi.models.models.encoder_processor_decoder import AnemoiModelEncProcDec
from anemoi.utils.config import DotDict

LOGGER = logging.getLogger(__name__)


class ForcingProjector(nn.Module):
    """Pointwise MLP on the data grid, then mean over data->hidden edges onto hidden nodes."""

    def __init__(self, in_features: int, out_features: int, edge_index: Tensor, num_hidden: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_features, out_features), nn.GELU(), nn.Linear(out_features, out_features))
        self.register_buffer("edge_index", edge_index.long(), persistent=False)
        self.num_hidden = num_hidden

    def forward(self, forcings: Tensor) -> Tensor:
        """``forcings`` ``(batch, grid, features)`` -> ``(batch * num_hidden, out_features)``."""
        h = self.mlp(forcings)  # (batch, grid, out)
        src, dst = self.edge_index
        out = scatter(h[:, src], dst, dim=1, dim_size=self.num_hidden, reduce="mean")
        return einops.rearrange(out, "batch hidden dim -> (batch hidden) dim")


def _clear_residual_base_cache(module: nn.Module, _incompatible_keys) -> None:
    """load_state_dict post-hook (module level so models stay picklable)."""
    module.__dict__.pop("_residual_base_cache", None)


class DecoderHead(nn.Module):
    """One hidden->data mapper predicting a subset of the output variables."""

    def __init__(
        self,
        mapper: nn.Module,
        latent_dim: int,
        hidden_dim: int,
        output_columns: list[int],
        dst_columns: list[int],
        dst_in_dim: int,
    ) -> None:
        super().__init__()
        self.mapper = mapper
        self.src_proj = nn.Identity() if hidden_dim == latent_dim else nn.Linear(latent_dim, hidden_dim)
        # Embed the destination features here: GNN mappers expect hidden_dim destination
        # features, graph-transformer mappers re-embed them (a cheap extra Linear).
        self.dst_proj = nn.Linear(dst_in_dim, hidden_dim)
        self.register_buffer("output_columns", torch.tensor(output_columns, dtype=torch.long), persistent=False)
        self.register_buffer("dst_columns", torch.tensor(dst_columns, dtype=torch.long), persistent=False)


class AnemoiLatentDAModel(AnemoiModelEncProcDec):
    """Encoder / latent processor / multi-head decoder with a persistent latent state.

    Config (``model.latent_da``)::

        noise_std: 0.02            # training-only Gaussian noise on z after each step (post-LN units)
        checkpoint: []             # recompute these calls in backward: any of decode, assimilate, step.
                                   # Avoid with torch.compile'd mapper/processor blocks (recompute can
                                   # mismatch the compiled forward); prefer the mappers' own
                                   # gradient_checkpointing in model.encoder / model.decoder.
        update_mlp_ratio: 2        # hidden width of the update MLP, in units of num_channels
        update_processor: null     # optional processor config (e.g. 2-layer GraphTransformerProcessor) run
                                   # inside U on the hidden->hidden graph; null keeps U pointwise
        heads:
          <dataset>:
            <head>:
              variables: [patterns]       # output variables this head predicts (heads partition the outputs)
              dst_variables: [patterns]   # model-input variables at the target time used as dst features
              hidden_dim: 128             # optional, defaults to num_channels
              num_heads: 4                # optional, overrides model.decoder.num_heads
    """

    supports_skip_input: bool = False
    supports_categorical_embeddings: bool = True
    supports_input_groups: bool = True

    def __init__(
        self,
        *,
        model_config: DotDict,
        data_indices: dict,
        statistics: dict,
        n_step_input: int,
        n_step_output: int,
        graph_data,
    ) -> None:
        if n_step_output != 1:
            msg = f"AnemoiLatentDAModel needs multistep_output == 1, got {n_step_output}."
            raise ValueError(msg)
        # The task's input window is assimilated one time at a time.
        self.n_step_input_window = n_step_input
        self._latent_config = model_config.model.get("latent_da") or {}
        super().__init__(
            model_config=model_config,
            data_indices=data_indices,
            statistics=statistics,
            n_step_input=1,
            n_step_output=n_step_output,
            graph_data=graph_data,
        )
        self.noise_std = float(self._latent_config.get("noise_std", 0.0))
        self.checkpoint_calls = set(self._latent_config.get("checkpoint") or [])
        unknown = self.checkpoint_calls - {"decode", "assimilate", "step"}
        if unknown:
            msg = f"model.latent_da.checkpoint: unknown calls {sorted(unknown)}; use decode, assimilate, step."
            raise ValueError(msg)
        # The cached residual base depends on residual buffers (e.g. climatology): drop it on load.
        self.register_load_state_dict_post_hook(_clear_residual_base_cache)

    def __getstate__(self) -> dict:
        # The residual-base cache is runtime-only device state: never pickle it into checkpoints.
        state = self.__dict__.copy()
        state.pop("_residual_base_cache", None)
        return state

    # ------------------------------------------------------------------ build

    def _build_networks(self, model_config: DotDict) -> None:
        latent_dim = self.num_channels
        hidden = self._graph_name_hidden
        num_hidden = self.node_attributes.num_nodes[hidden]

        self.encoder_graph_provider = nn.ModuleDict()
        self.encoder = nn.ModuleDict()
        self.decoder_graph_provider = nn.ModuleDict()
        self.forcing_projector = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        for dataset_name in self.dataset_names:
            self.encoder_graph_provider[dataset_name] = create_graph_provider(
                graph=self._graph_data[(dataset_name, "to", hidden)],
                edge_attributes=model_config.model.encoder.get("sub_graph_edge_attributes"),
                src_size=self.node_attributes.num_nodes[dataset_name],
                dst_size=num_hidden,
                trainable_size=model_config.model.encoder.get("trainable_size", 0),
            )
            self.encoder[dataset_name] = instantiate(
                model_config.model.encoder,
                _recursive_=False,
                in_channels_src=self.input_dim[dataset_name],
                in_channels_dst=self.input_dim_latent,
                hidden_dim=latent_dim,
                edge_dim=self.encoder_graph_provider[dataset_name].edge_dim,
            )
            self.decoder_graph_provider[dataset_name] = create_graph_provider(
                graph=self._graph_data[(hidden, "to", dataset_name)],
                edge_attributes=model_config.model.decoder.get("sub_graph_edge_attributes"),
                src_size=num_hidden,
                dst_size=self.node_attributes.num_nodes[dataset_name],
                trainable_size=model_config.model.decoder.get("trainable_size", 0),
            )
            forcing_idx = self.data_indices[dataset_name].model.input.forcing
            self.register_buffer(f"_forcing_idx_{dataset_name}", forcing_idx.clone().long(), persistent=False)
            self.forcing_projector[dataset_name] = ForcingProjector(
                len(forcing_idx),
                latent_dim,
                self._graph_data[(dataset_name, "to", hidden)].edge_index,
                num_hidden,
            )
            self.heads[dataset_name] = self._build_heads(model_config, dataset_name)

        self.processor_graph_provider = create_graph_provider(
            graph=self._graph_data[(hidden, "to", hidden)],
            edge_attributes=model_config.model.processor.get("sub_graph_edge_attributes"),
            src_size=num_hidden,
            dst_size=num_hidden,
            trainable_size=model_config.model.processor.get("trainable_size", 0),
        )
        self.processor = instantiate(
            model_config.model.processor,
            _recursive_=False,
            num_channels=latent_dim,
            edge_dim=self.processor_graph_provider.edge_dim,
            **self._node_coords(model_config.model.processor, node_coords=[hidden]),
        )

        # Cold start: a learned field from the hidden-node attributes.
        self.init_state_proj = nn.Linear(self.input_dim_latent, latent_dim)
        # Residual update z_a = LN(z_b + G([LN(z_b), e])), last layer zero-init so U starts as identity.
        # Optional spatial update: G = MLP(LN(P(Linear([LN(z_b), e])))) with P a shallow processor on
        # the hidden->hidden graph, so increments spread to hidden nodes the encoder footprint misses.
        ratio = int(self._latent_config.get("update_mlp_ratio", 2))
        self.update_norm = nn.LayerNorm(latent_dim)
        update_in_dim = 2 * latent_dim
        update_processor_config = self._latent_config.get("update_processor")
        if update_processor_config:
            if not self._graph_data[(hidden, "to", hidden)]:  # empty store: no hidden->hidden edges
                msg = "model.latent_da.update_processor needs hidden->hidden edges in the graph."
                raise ValueError(msg)
            self.update_graph_provider = create_graph_provider(
                graph=self._graph_data[(hidden, "to", hidden)],
                edge_attributes=update_processor_config.get("sub_graph_edge_attributes"),
                src_size=num_hidden,
                dst_size=num_hidden,
                trainable_size=update_processor_config.get("trainable_size", 0),
            )
            self.update_in = nn.Linear(2 * latent_dim, latent_dim)
            self.update_processor = instantiate(
                update_processor_config,
                _recursive_=False,
                num_channels=latent_dim,
                edge_dim=self.update_graph_provider.edge_dim,
                **self._node_coords(update_processor_config, node_coords=[hidden]),
            )
            self.update_spread_norm = nn.LayerNorm(latent_dim)
            update_in_dim = latent_dim
        self.update_mlp = nn.Sequential(
            nn.Linear(update_in_dim, ratio * latent_dim),
            nn.GELU(),
            nn.Linear(ratio * latent_dim, latent_dim),
        )
        nn.init.zeros_(self.update_mlp[-1].weight)
        nn.init.zeros_(self.update_mlp[-1].bias)
        self.analysis_norm = nn.LayerNorm(latent_dim)
        self.step_norm = nn.LayerNorm(latent_dim)

    def _build_heads(self, model_config: DotDict, dataset_name: str) -> nn.ModuleDict:
        heads_config = (self._latent_config.get("heads") or {}).get(dataset_name)
        if not heads_config:
            msg = f"model.latent_da.heads.{dataset_name} must define at least one decoder head."
            raise ValueError(msg)
        indices = self.data_indices[dataset_name]
        out_n2i = indices.model.output.name_to_index
        out_vars = sorted(out_n2i, key=out_n2i.get)
        in_n2i = indices.model.input.name_to_index
        in_vars = sorted(in_n2i, key=in_n2i.get)
        outputs = resolve_group_variables({h: list(c["variables"]) for h, c in heads_config.items()}, out_vars)
        uncovered = set(out_vars) - {v for names in outputs.values() for v in names}
        if uncovered:
            msg = f"model.latent_da.heads.{dataset_name}: outputs {sorted(uncovered)} are not predicted by any head."
            raise ValueError(msg)
        columns = self._encoder_input_columns(dataset_name)
        attr_dim = self.node_attributes.attr_ndims[dataset_name]

        heads = nn.ModuleDict()
        for name, config in heads_config.items():
            dst_patterns = list(config.get("dst_variables") or [])
            dst_vars = resolve_group_variables({name: dst_patterns}, in_vars)[name] if dst_patterns else []
            dst_columns = [c for v in dst_vars for c in columns[v]]
            hidden_dim = int(config.get("hidden_dim") or self.num_channels)
            overrides = {"num_heads": int(config["num_heads"])} if config.get("num_heads") else {}
            mapper = instantiate(
                model_config.model.decoder,
                _recursive_=False,
                in_channels_src=hidden_dim,
                in_channels_dst=hidden_dim,
                hidden_dim=hidden_dim,
                out_channels_dst=len(outputs[name]),
                edge_dim=self.decoder_graph_provider[dataset_name].edge_dim,
                **overrides,
            )
            heads[name] = DecoderHead(
                mapper,
                latent_dim=self.num_channels,
                hidden_dim=hidden_dim,
                output_columns=[out_n2i[v] for v in outputs[name]],
                dst_columns=dst_columns,
                dst_in_dim=attr_dim + len(dst_columns),
            )
            LOGGER.info(
                "Latent decoder head '%s' (%s): %d outputs, %d dst features, hidden_dim %d",
                name,
                dataset_name,
                len(outputs[name]),
                len(dst_columns),
                hidden_dim,
            )
        # When the heads partition the outputs exactly, a full decode concatenates the head
        # outputs and applies this inverse permutation (one gather) instead of filling a NaN
        # buffer column block by column block. None falls back to the NaN buffer.
        concat = [c for name in heads for c in heads[name].output_columns.tolist()]
        inverse = None
        if sorted(concat) == list(range(len(out_vars))):
            inverse = torch.empty(len(concat), dtype=torch.long)
            inverse[torch.tensor(concat, dtype=torch.long)] = torch.arange(len(concat))
        self.register_buffer(f"_head_inverse_perm_{dataset_name}", inverse, persistent=False)
        return heads

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _check_not_sharded(model_comm_group: Optional[ProcessGroup], grid_shard_sizes) -> None:
        sharded = grid_shard_sizes is not None and any(v is not None for v in grid_shard_sizes.values())
        if sharded or (model_comm_group is not None and model_comm_group.size() > 1):
            msg = "AnemoiLatentDAModel does not support grid sharding (num_gpus_per_model > 1) yet."
            raise NotImplementedError(msg)

    def _normalise_and_noise(self, norm: nn.Module, z: Tensor) -> Tensor:
        z = norm(z)
        if self.training and self.noise_std > 0:
            z = z + self.noise_std * torch.randn_like(z)
        return z

    def _maybe_checkpoint(self, name: str, fn, *args, **kwargs):
        """Run ``fn`` under activation checkpointing when ``name`` is configured and grads are tracked."""
        if name in getattr(self, "checkpoint_calls", ()) and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False, **kwargs)
        return fn(*args, **kwargs)

    def _batch_ensemble(self, x: dict[str, Tensor]) -> tuple[int, int]:
        return self._get_consistent_dim(x, 0), self._get_consistent_dim(x, 2)

    def _hidden_shard_sizes(self, bse: int, model_comm_group: Optional[ProcessGroup]):
        hidden = self.node_attributes(self._graph_name_hidden, batch_size=bse)
        return hidden, get_shard_sizes(hidden, 0, model_comm_group)

    # ------------------------------------------------------------------ API

    def init_state(self, batch_size: int, ensemble_size: int = 1) -> Tensor:
        """Cold-start latent ``(batch*ensemble*hidden, num_channels)``."""
        attrs = self.node_attributes(self._graph_name_hidden, batch_size=batch_size * ensemble_size)
        return self.analysis_norm(self.init_state_proj(attrs))

    def encode(
        self,
        x: dict[str, Tensor],
        model_comm_group: Optional[ProcessGroup] = None,
        grid_shard_sizes=None,
    ) -> Tensor:
        """Encode one time ``x[name]`` ``(batch, 1, ensemble, grid, vars)`` onto hidden nodes, summed over datasets."""
        self._check_not_sharded(model_comm_group, grid_shard_sizes)
        batch_size, ensemble_size = self._batch_ensemble(x)
        bse = batch_size * ensemble_size
        x_hidden, hidden_sizes = self._hidden_shard_sizes(bse, model_comm_group)
        latent = None
        for dataset_name, x_ds in x.items():
            if x_ds.shape[1] != 1:
                msg = f"encode expects a single time step, got {x_ds.shape[1]} for '{dataset_name}'."
                raise ValueError(msg)
            # With variable_mask the group embedding is told which values were observed, before
            # the fill; the input pre-processors must leave missing values as NaN (no imputer).
            valid = ~torch.isnan(x_ds) if self._uses_variable_mask(dataset_name) else None
            x_data = torch.cat(
                (
                    self._flatten_encoder_input(torch.nan_to_num(x_ds, nan=0.0), dataset_name, valid=valid),
                    self.node_attributes(dataset_name, batch_size=bse),
                ),
                dim=-1,
            )
            edge_attr, edge_index, edge_shard_sizes = self.encoder_graph_provider[dataset_name].get_edges(
                batch_size=bse,
                model_comm_group=model_comm_group,
            )
            _, x_latent = self.encoder[dataset_name](
                (x_data, x_hidden),
                batch_size=bse,
                shard_info=BipartiteGraphShardInfo(src_nodes=None, dst_nodes=hidden_sizes, edges=edge_shard_sizes),
                edge_attr=edge_attr,
                edge_index=edge_index,
                model_comm_group=model_comm_group,
                keep_x_dst_sharded=True,
            )
            latent = x_latent if latent is None else latent + x_latent
        return latent

    def assimilate(
        self,
        z_b: Tensor,
        x: dict[str, Tensor],
        model_comm_group: Optional[ProcessGroup] = None,
        grid_shard_sizes=None,
    ) -> Tensor:
        """Update the background ``z_b`` with the observations in ``x`` (one time)."""
        return self._maybe_checkpoint(
            "assimilate", self._assimilate, z_b, x, model_comm_group=model_comm_group, grid_shard_sizes=grid_shard_sizes
        )

    def _assimilate(self, z_b: Tensor, x: dict[str, Tensor], model_comm_group=None, grid_shard_sizes=None) -> Tensor:
        e = self.encode(x, model_comm_group=model_comm_group, grid_shard_sizes=grid_shard_sizes)
        u = torch.cat((self.update_norm(z_b), e.to(z_b.dtype)), dim=-1)
        # getattr: models pickled before update_processor existed have no such attribute.
        if getattr(self, "update_processor", None) is not None:
            u = self._spread_update(self.update_in(u), x, model_comm_group, grid_shard_sizes)
        delta = self.update_mlp(u)
        return self._normalise_and_noise(self.analysis_norm, z_b + delta)

    def _spread_update(self, h: Tensor, x: dict[str, Tensor], model_comm_group=None, grid_shard_sizes=None) -> Tensor:
        """Shallow hidden->hidden processor on the fused update features, then LayerNorm."""
        self._check_not_sharded(model_comm_group, grid_shard_sizes)
        batch_size, ensemble_size = self._batch_ensemble(x)
        bse = batch_size * ensemble_size
        edge_attr, edge_index, edge_shard_sizes = self.update_graph_provider.get_edges(
            batch_size=bse,
            model_comm_group=model_comm_group,
        )
        h = self.update_processor(
            x=h,
            batch_size=bse,
            shard_info=GraphShardInfo(nodes=self._hidden_shard_sizes(bse, model_comm_group)[1], edges=edge_shard_sizes),
            edge_attr=edge_attr,
            edge_index=edge_index,
            model_comm_group=model_comm_group,
        )
        return self.update_spread_norm(h)

    def step(
        self,
        z: Tensor,
        x: dict[str, Tensor],
        model_comm_group: Optional[ProcessGroup] = None,
        grid_shard_sizes=None,
    ) -> Tensor:
        """Advance ``z`` one model step, conditioned on the forcings in ``x`` at the new time."""
        return self._maybe_checkpoint(
            "step", self._step, z, x, model_comm_group=model_comm_group, grid_shard_sizes=grid_shard_sizes
        )

    def _step(self, z: Tensor, x: dict[str, Tensor], model_comm_group=None, grid_shard_sizes=None) -> Tensor:
        self._check_not_sharded(model_comm_group, grid_shard_sizes)
        batch_size, ensemble_size = self._batch_ensemble(x)
        bse = batch_size * ensemble_size
        forcing = None
        for dataset_name, x_ds in x.items():
            f_ds = x_ds[:, -1].index_select(-1, getattr(self, f"_forcing_idx_{dataset_name}"))
            f_ds = einops.rearrange(
                torch.nan_to_num(f_ds, nan=0.0), "batch ensemble grid vars -> (batch ensemble) grid vars"
            )
            f_ds = self.forcing_projector[dataset_name](f_ds)
            forcing = f_ds if forcing is None else forcing + f_ds
        z_in = z + forcing.to(z.dtype)
        edge_attr, edge_index, edge_shard_sizes = self.processor_graph_provider.get_edges(
            batch_size=bse,
            model_comm_group=model_comm_group,
        )
        z_proc = self.processor(
            x=z_in,
            batch_size=bse,
            shard_info=GraphShardInfo(nodes=self._hidden_shard_sizes(bse, model_comm_group)[1], edges=edge_shard_sizes),
            edge_attr=edge_attr,
            edge_index=edge_index,
            model_comm_group=model_comm_group,
        )
        return self._normalise_and_noise(self.step_norm, z_in + z_proc)

    def decode(
        self,
        z: Tensor,
        x: dict[str, Tensor],
        heads: Optional[dict[str, list[str]]] = None,
        model_comm_group: Optional[ProcessGroup] = None,
        grid_shard_sizes=None,
    ) -> dict[str, Tensor]:
        """Decode ``z`` at the time of ``x`` (destination features) into model-output space.

        ``heads`` restricts decoding to ``{dataset: [head names]}`` (e.g. conventional only at
        inference); outputs of skipped heads are NaN.
        """
        self._check_not_sharded(model_comm_group, grid_shard_sizes)
        batch_size, ensemble_size = self._batch_ensemble(x)
        bse = batch_size * ensemble_size
        _, hidden_sizes = self._hidden_shard_sizes(bse, model_comm_group)
        out = {}
        for dataset_name, x_ds in x.items():
            x_ds = torch.nan_to_num(x_ds[:, -1:], nan=0.0)
            if dataset_name in getattr(self, "categorical_embeddings", {}):
                x_cat = self._embed_categorical_inputs(x_ds, dataset_name)
            else:
                x_cat = x_ds
            x_cat = einops.rearrange(x_cat, "batch time ensemble grid vars -> (batch ensemble grid) (time vars)")
            attrs = self.node_attributes(dataset_name, batch_size=bse)
            edge_attr, edge_index, edge_shard_sizes = self.decoder_graph_provider[dataset_name].get_edges(
                batch_size=bse,
                model_comm_group=model_comm_group,
            )
            selected = None if heads is None else set(heads.get(dataset_name, []))
            inverse = getattr(self, f"_head_inverse_perm_{dataset_name}", None)
            concat = selected is None and inverse is not None
            head_outputs = []
            if not concat:
                x_out = torch.full(
                    (x_cat.shape[0], self.num_output_channels[dataset_name]),
                    float("nan"),
                    dtype=x_ds.dtype,
                    device=x_ds.device,
                )
            for name, head in self.heads[dataset_name].items():
                if selected is not None and name not in selected:
                    continue
                x_dst = torch.cat((attrs, x_cat.index_select(-1, head.dst_columns).to(attrs.dtype)), dim=-1)
                y = self._maybe_checkpoint(
                    "decode",
                    self._run_head,
                    head,
                    z,
                    x_dst,
                    bse,
                    BipartiteGraphShardInfo(src_nodes=hidden_sizes, dst_nodes=None, edges=edge_shard_sizes),
                    edge_attr,
                    edge_index,
                    model_comm_group,
                )
                if concat:
                    head_outputs.append(y.to(x_ds.dtype))
                else:
                    x_out[:, head.output_columns] = y.to(x_out.dtype)
            if concat:
                x_out = torch.cat(head_outputs, dim=-1).index_select(-1, inverse)
            x_skip = self._residual_base(dataset_name, x_ds, model_comm_group)
            out[dataset_name] = self._assemble_output(
                x_out, x_skip, batch_size, ensemble_size, x_ds.dtype, dataset_name
            )
        return out

    def _residual_base(
        self, dataset_name: str, x_ds: Tensor, model_comm_group: Optional[ProcessGroup] = None
    ) -> Tensor:
        """Residual base from an all-zero input (climatology / zero per residual group).

        It depends only on the input's shape, so it is cached per shape, dtype and device when
        the residual has no trainable parameters; the cache is cleared on ``load_state_dict``.
        """
        residual = self.residual[dataset_name]

        def compute() -> Tensor:
            return residual(
                torch.zeros_like(x_ds),
                grid_shard_sizes=None,
                model_comm_group=model_comm_group,
                n_step_output=self.n_step_output,
            )

        if any(p.requires_grad for p in residual.parameters()):
            return compute()
        cache = self.__dict__.setdefault("_residual_base_cache", {})
        key = (dataset_name, tuple(x_ds.shape), x_ds.dtype, x_ds.device)
        base = cache.get(key)
        if base is None:
            with torch.no_grad():
                base = compute()
            cache[key] = base
        return base

    @staticmethod
    def _run_head(
        head: DecoderHead,
        z: Tensor,
        x_dst: Tensor,
        bse: int,
        shard_info: BipartiteGraphShardInfo,
        edge_attr: Tensor,
        edge_index: Tensor,
        model_comm_group: Optional[ProcessGroup],
    ) -> Tensor:
        return head.mapper(
            (head.src_proj(z), head.dst_proj(x_dst)),
            batch_size=bse,
            shard_info=shard_info,
            edge_attr=edge_attr,
            edge_index=edge_index,
            model_comm_group=model_comm_group,
            keep_x_dst_sharded=False,
        )

    def forward(self, *_args, **_kwargs):  # noqa: D102
        msg = (
            "AnemoiLatentDAModel has no single-call forward; use init_state / assimilate / step / decode "
            "(LatentDATraining drives them)."
        )
        raise NotImplementedError(msg)
