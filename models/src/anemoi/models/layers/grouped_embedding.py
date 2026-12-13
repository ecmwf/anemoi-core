# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Per-group pointwise input embeddings (e.g. one per observing system).

Each group's columns (all input time steps), plus a per-time-step presence flag, go
through the group's own MLP at every grid point. The group outputs are summed and
scaled by ``1/sqrt(n_groups)``, so the encoder sees one fixed-width vector however many
groups are configured. A group with no data at a point (all its continuous columns
are zero, the imputer fill) contributes exactly zero there.

Columns are positions in the encoder-input layout *after* categorical embedding, so a
group may include a categorical variable (its embedding columns enter the MLP but do
not count towards presence: the MISSING embedding is a learned, non-zero vector).

With ``variable_mask`` each continuous column also gets a validity flag (1 observed,
0 missing) next to the group flags, so a filled value and a real one can be told apart.
Validity comes from the caller (``valid``, e.g. ``~isnan`` before the fill) or, without
it, from ``x != 0``; it then also defines presence.
"""

from __future__ import annotations

import fnmatch
import logging
import math
from collections.abc import Mapping
from collections.abc import Sequence
from typing import Any

import einops
import torch
from torch import Tensor
from torch import nn
from torch.utils.checkpoint import checkpoint

LOGGER = logging.getLogger(__name__)


def resolve_group_variables(
    groups: Mapping[str, Sequence[str]],
    variables: Sequence[str],
) -> dict[str, list[str]]:
    """Expand each group's glob patterns over ``variables``, keeping ``variables`` order.

    Raises if a pattern matches nothing, a variable falls in two groups, or a group is empty.
    """
    resolved: dict[str, list[str]] = {}
    owner: dict[str, str] = {}
    for group, patterns in groups.items():
        names: list[str] = []
        for pattern in patterns:
            matched = [v for v in variables if fnmatch.fnmatchcase(v, pattern)]
            if not matched:
                msg = f"input group '{group}': pattern '{pattern}' matches no model input variable."
                raise ValueError(msg)
            names.extend(m for m in matched if m not in names)
        for name in names:
            if name in owner:
                msg = f"variable '{name}' is in input groups '{owner[name]}' and '{group}'; groups must not overlap."
                raise ValueError(msg)
            owner[name] = group
        resolved[group] = [v for v in variables if v in names]
    return resolved


class GroupedInputEmbedding(nn.Module):
    """Embed column groups of the encoder input with one MLP per group, computed fused.

    Mathematically, for each group ``g`` with features ``f_g`` (its columns at every input
    step, plus a per-step presence flag) and ``p_g`` = "has data at any input step"::

        out = (1 / sqrt(S)) * sum_g p_g * (W2_g GELU(W1_g f_g + b1_g) + b2_g)

    It is evaluated as two large matmuls instead of ``2 * S`` small ones: the first layer is
    one dense matmul with a block-diagonal weight mask (block ``g`` sees only ``f_g``), the
    gated hidden units of all groups are concatenated, and one matmul with ``[W2_1 ... W2_S]``
    performs the sum. Each group's output bias ``b2_g`` is added only where ``p_g`` is set
    (``p @ B2``), so a group without data contributes exactly zero. Every block is
    initialised like the ``nn.Linear`` it replaces (fan-in of that group, not the full width).

    Parameters
    ----------
    group_columns : Mapping[str, Sequence[int]]
        Encoder-input columns (post-categorical layout) of each group. Groups must not share columns.
    presence_columns : Mapping[str, Sequence[int]]
        Subset of each group's columns used for the presence flag (the continuous ones).
        A group without any is treated as always present.
    n_step_input : int
        Number of input time steps.
    embed_dim : int
        Width of the fused output.
    hidden_dim : int, optional
        Hidden width of each group's MLP, by default ``embed_dim``.
    use_checkpoint : bool, optional
        Recompute in backward instead of storing activations. Saves memory on small GPUs at
        ~45% extra time; prefer False together with ``torch.compile``. By default True.
    variable_mask : bool, optional
        Give each group's MLP a validity flag per presence column and time step, by default
        False. Widens ``w1``, so checkpoints with and without it are not interchangeable.
    """

    # Models pickled before the option existed lack the attribute.
    variable_mask: bool = False

    def __init__(
        self,
        group_columns: Mapping[str, Sequence[int]],
        presence_columns: Mapping[str, Sequence[int]],
        n_step_input: int,
        embed_dim: int,
        hidden_dim: int | None = None,
        use_checkpoint: bool = True,
        variable_mask: bool = False,
    ) -> None:
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.variable_mask = bool(variable_mask)
        if not group_columns:
            raise ValueError("GroupedInputEmbedding needs at least one group.")
        if embed_dim < 1:
            raise ValueError(f"embed_dim must be positive, got {embed_dim}.")
        hidden_dim = hidden_dim or embed_dim
        self.group_names = list(group_columns)
        self.n_groups = n_groups = len(self.group_names)
        self.n_step_input = n_step_input
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.scale = 1.0 / math.sqrt(n_groups)

        columns, sizes, presence_member = [], [], []
        seen: set[int] = set()
        for group in self.group_names:
            cols = list(group_columns[group])
            pres = list(presence_columns.get(group, []))
            if not cols:
                raise ValueError(f"input group '{group}' has no columns.")
            if not set(pres) <= set(cols):
                raise ValueError(f"input group '{group}': presence columns must be a subset of its columns.")
            if seen & set(cols):
                raise ValueError(f"input group '{group}' shares columns with an earlier group.")
            seen |= set(cols)
            columns.extend(cols)
            sizes.append(len(cols))
            presence_member.append(pres)
        n_cols = len(columns)
        self.register_buffer("columns", torch.tensor(columns, dtype=torch.long), persistent=False)
        self.register_buffer("grouped_columns", torch.tensor(sorted(columns), dtype=torch.long), persistent=False)

        # Presence: columns used per group -> (n_presence_cols, n_groups) membership matrix.
        pres_cols = [c for pres in presence_member for c in pres]
        member = torch.zeros(len(pres_cols), n_groups)
        row = 0
        for g, pres in enumerate(presence_member):
            member[row : row + len(pres), g] = 1.0
            row += len(pres)
        always = torch.tensor([float(len(pres) == 0) for pres in presence_member])
        self.register_buffer("presence_cols", torch.tensor(pres_cols, dtype=torch.long), persistent=False)
        self.register_buffer("presence_member", member, persistent=False)
        self.register_buffer("always_present", always, persistent=False)

        # Feature layout per time step:
        # [group columns in group order | validity of the presence columns (variable_mask) | S group flags].
        n_valid = len(pres_cols) if self.variable_mask else 0
        step_width = n_cols + n_valid + n_groups
        in_features = n_step_input * step_width
        mask = torch.zeros(n_groups * hidden_dim, in_features)
        offsets = [0]
        for size in sizes:
            offsets.append(offsets[-1] + size)
        valid_offsets = [0]
        for pres in presence_member:
            valid_offsets.append(valid_offsets[-1] + (len(pres) if self.variable_mask else 0))
        for g in range(n_groups):
            rows = slice(g * hidden_dim, (g + 1) * hidden_dim)
            for t in range(n_step_input):
                base = t * step_width
                mask[rows, base + offsets[g] : base + offsets[g + 1]] = 1.0
                mask[rows, base + n_cols + valid_offsets[g] : base + n_cols + valid_offsets[g + 1]] = 1.0
                mask[rows, base + n_cols + n_valid + g] = 1.0
        self.register_buffer("w1_mask", mask, persistent=False)
        self.register_buffer("group_offsets", torch.tensor(offsets, dtype=torch.long), persistent=False)
        self.register_buffer("valid_offsets", torch.tensor(valid_offsets, dtype=torch.long), persistent=False)

        self.w1 = nn.Parameter(torch.empty(n_groups * hidden_dim, in_features))
        self.b1 = nn.Parameter(torch.empty(n_groups * hidden_dim))
        self.w2 = nn.Parameter(torch.empty(embed_dim, n_groups * hidden_dim))
        self.b2 = nn.Parameter(torch.empty(n_groups, embed_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialise each group block as its own ``nn.Linear`` would be (kaiming-uniform, fan-in of the group)."""
        sizes = (self.group_offsets[1:] - self.group_offsets[:-1]).tolist()
        n_valid = (self.valid_offsets[1:] - self.valid_offsets[:-1]).tolist()
        h = self.hidden_dim
        with torch.no_grad():
            self.w1.zero_()
            for g, size in enumerate(sizes):
                fan_in = self.n_step_input * (size + n_valid[g] + 1)
                bound = 1.0 / math.sqrt(fan_in)
                rows = slice(g * h, (g + 1) * h)
                block = self.w1_mask[rows].bool()
                self.w1[rows][block] = torch.empty(int(block.sum())).uniform_(-bound, bound)
                self.b1[rows].uniform_(-bound, bound)
            bound = 1.0 / math.sqrt(h)
            self.w2.uniform_(-bound, bound)
            self.b2.uniform_(-bound, bound)

    @property
    def num_grouped_columns(self) -> int:
        return self.grouped_columns.numel()

    def extra_repr(self) -> str:
        return (
            f"groups={self.group_names}, embed_dim={self.embed_dim}, hidden_dim={self.hidden_dim}, "
            f"n_step_input={self.n_step_input}, use_checkpoint={self.use_checkpoint}, "
            f"variable_mask={self.variable_mask}"
        )

    def presence(self, x: Tensor, observed: Tensor | None = None) -> Tensor:
        """Per-time-step presence flags ``(..., n_groups)`` of ``x`` ``(..., vars)``.

        ``observed`` ``(..., n_presence_cols)``, if given, flags the observed presence columns;
        otherwise a column is observed where it is non-zero.
        """
        if self.presence_cols.numel() == 0:
            return self.always_present.to(x.dtype).expand(*x.shape[:-1], self.n_groups)
        if observed is None:
            observed = x.index_select(-1, self.presence_cols) != 0
        present = (observed.to(self.presence_member.dtype) @ self.presence_member > 0).to(x.dtype)
        return torch.maximum(present, self.always_present.to(x.dtype))

    def forward(self, x: Tensor, valid: Tensor | None = None) -> Tensor:
        """Fuse the groups of ``x`` ``(batch, time, ensemble, grid, vars)`` into ``(batch, ensemble, grid, embed_dim)``.

        ``valid`` (boolean, shaped like ``x``) marks observed values; it is used only with
        ``variable_mask``, which otherwise falls back to ``x != 0``.
        """
        if x.shape[1] != self.n_step_input:
            raise ValueError(f"expected {self.n_step_input} input time steps, got {x.shape[1]}.")
        if not self.variable_mask:
            valid = None
        elif valid is not None and valid.shape != x.shape:
            raise ValueError(f"valid must have the shape of x {tuple(x.shape)}, got {tuple(valid.shape)}.")
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(self._fuse, x, valid, use_reentrant=False)
        return self._fuse(x, valid)

    def _fuse(self, x: Tensor, valid: Tensor | None = None) -> Tensor:
        if self.variable_mask:
            observed = (valid if valid is not None else x != 0).index_select(-1, self.presence_cols)
            present = self.presence(x, observed)  # (batch, time, ensemble, grid, S)
            parts = (x.index_select(-1, self.columns), observed.to(x.dtype), present)
        else:
            present = self.presence(x)
            parts = (x.index_select(-1, self.columns), present)
        feats = torch.cat(parts, dim=-1)
        feats = einops.rearrange(feats, "batch time ensemble grid vars -> batch ensemble grid (time vars)")
        hidden = nn.functional.gelu(nn.functional.linear(feats, self.w1 * self.w1_mask, self.b1))
        any_present = present.amax(dim=1)  # (batch, ensemble, grid, S): data at any input step
        hidden = (hidden.unflatten(-1, (self.n_groups, self.hidden_dim)) * any_present.unsqueeze(-1)).flatten(-2)
        out = nn.functional.linear(hidden, self.w2) + any_present @ self.b2.to(any_present.dtype)
        return out * self.scale


def build_grouped_input_embedding(
    config: Mapping[str, Any],
    *,
    variables: Sequence[str],
    variable_columns: Mapping[str, Sequence[int]],
    continuous_variables: set[str],
    n_step_input: int,
) -> GroupedInputEmbedding:
    """Build a :class:`GroupedInputEmbedding` for one dataset.

    Parameters
    ----------
    config : Mapping
        ``{embed_dim: int, hidden_dim: int | None, checkpoint: bool, variable_mask: bool,
        groups: {name: [patterns]}}``.
    variables : Sequence[str]
        Model-input variable names, in model-input order.
    variable_columns : Mapping[str, Sequence[int]]
        Post-categorical encoder-input columns of each variable.
    continuous_variables : set[str]
        Variables that are not categorical (count towards presence).
    n_step_input : int
        Number of input time steps.

    Returns
    -------
    GroupedInputEmbedding
        The dataset's group embedding.
    """
    groups = resolve_group_variables(dict(config["groups"]), variables)
    group_columns = {g: [c for v in names for c in variable_columns[v]] for g, names in groups.items()}
    presence_columns = {
        g: [c for v in names if v in continuous_variables for c in variable_columns[v]] for g, names in groups.items()
    }
    for group, names in groups.items():
        LOGGER.info("Input group '%s': %d variables (%s ... )", group, len(names), ", ".join(names[:4]))
    return GroupedInputEmbedding(
        group_columns,
        presence_columns,
        n_step_input=n_step_input,
        embed_dim=int(config["embed_dim"]),
        hidden_dim=config.get("hidden_dim"),
        use_checkpoint=bool(config.get("checkpoint", True)),
        variable_mask=bool(config.get("variable_mask", False)),
    )
