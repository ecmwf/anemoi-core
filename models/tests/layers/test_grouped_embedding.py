# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import math

import pytest
import torch
from torch import nn

from anemoi.models.layers.grouped_embedding import GroupedInputEmbedding
from anemoi.models.layers.grouped_embedding import resolve_group_variables

_VARS = ["t_850", "t_500", "amsua_1", "amsua_cos_vza", "amsua_satellite_id", "insolation"]

# Columns: 0,1 conv; 2,3 amsua continuous; 4,5 amsua categorical embedding; 6,7 static (no presence
# columns: always present); 8 ungrouped.
_GROUPS = {"conv": [0, 1], "amsua": [2, 3, 4, 5], "static": [6, 7]}
_PRESENCE = {"conv": [0, 1], "amsua": [2, 3], "static": []}
_NVARS = 9


class ReferenceGroupedEmbedding(nn.Module):
    """The original per-group formulation: one 2-layer MLP per group, gated, summed, scaled."""

    def __init__(self, group_columns, presence_columns, n_step_input, embed_dim, hidden_dim) -> None:
        super().__init__()
        self.groups = list(group_columns)
        self.cols = {g: list(c) for g, c in group_columns.items()}
        self.pres = {g: list(presence_columns.get(g, [])) for g in group_columns}
        self.n_step = n_step_input
        self.mlps = nn.ModuleDict(
            {
                g: nn.Sequential(
                    nn.Linear(n_step_input * (len(c) + 1), hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, embed_dim),
                )
                for g, c in group_columns.items()
            }
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = 0
        for g in self.groups:
            cols = x[..., self.cols[g]]
            if self.pres[g]:
                present = (x[..., self.pres[g]] != 0).any(-1, keepdim=True).to(x.dtype)
            else:
                present = torch.ones_like(x[..., :1])
            feats = torch.cat((cols, present), -1).permute(0, 2, 3, 1, 4).flatten(-2)  # (b, e, g, t*(n+1))
            out = out + self.mlps[g](feats) * present.amax(1)
        return out / math.sqrt(len(self.groups))


def _copy_to_reference(fused: GroupedInputEmbedding, ref: ReferenceGroupedEmbedding) -> None:
    """Load the fused parameters into the per-group reference (exact correspondence)."""
    h, n_cols, n_groups = fused.hidden_dim, fused.columns.numel(), fused.n_groups
    step = n_cols + n_groups
    offsets = fused.group_offsets.tolist()
    with torch.no_grad():
        for g, name in enumerate(fused.group_names):
            rows = slice(g * h, (g + 1) * h)
            n = offsets[g + 1] - offsets[g]
            w1 = ref.mlps[name][0].weight
            for t in range(fused.n_step_input):
                w1[:, t * (n + 1) : t * (n + 1) + n] = fused.w1[rows, t * step + offsets[g] : t * step + offsets[g + 1]]
                w1[:, t * (n + 1) + n] = fused.w1[rows, t * step + n_cols + g]
            ref.mlps[name][0].bias.copy_(fused.b1[rows])
            ref.mlps[name][2].weight.copy_(fused.w2[:, rows])
            ref.mlps[name][2].bias.copy_(fused.b2[g])


def _pair(n_step: int = 2, embed: int = 8, hidden: int = 6) -> tuple[GroupedInputEmbedding, ReferenceGroupedEmbedding]:
    torch.manual_seed(0)
    fused = GroupedInputEmbedding(_GROUPS, _PRESENCE, n_step, embed, hidden, use_checkpoint=False)
    ref = ReferenceGroupedEmbedding(_GROUPS, _PRESENCE, n_step, embed, hidden)
    _copy_to_reference(fused, ref)
    return fused, ref


def _input(n_step: int = 2, grid: int = 7) -> torch.Tensor:
    torch.manual_seed(1)
    x = torch.randn(3, n_step, 1, grid, _NVARS)
    x[0, :, :, :3, 0:2] = 0.0  # conv absent at every step on some cells of sample 0
    x[1, 0, :, :, 2:4] = 0.0  # amsua absent at the first step only (partly present)
    x[2, :, :, :, 2:4] = 0.0  # amsua absent at every step (categorical columns still non-zero)
    return x


def test_resolve_keeps_variable_order_and_leaves_rest_ungrouped() -> None:
    groups = resolve_group_variables({"conv": ["t_*"], "amsua": ["amsua_*"]}, _VARS)
    assert groups == {"conv": ["t_850", "t_500"], "amsua": ["amsua_1", "amsua_cos_vza", "amsua_satellite_id"]}


@pytest.mark.parametrize(
    ("groups", "match"),
    [
        ({"a": ["nope_*"]}, "matches no"),
        ({"a": ["t_*"], "b": ["t_850"]}, "must not overlap"),
    ],
)
def test_resolve_rejects_bad_groups(groups: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        resolve_group_variables(groups, _VARS)


@pytest.mark.parametrize("n_step", [1, 2])
def test_fused_matches_per_group_reference_outputs_and_gradients(n_step: int) -> None:
    fused, ref = _pair(n_step)
    x = _input(n_step)
    out_f, out_r = fused(x), ref(x)
    assert out_f.shape == (3, 1, 7, 8)
    torch.testing.assert_close(out_f, out_r)

    weights = torch.randn_like(out_f)
    (out_f * weights).sum().backward()
    (out_r * weights).sum().backward()
    h, n_cols, n_groups = fused.hidden_dim, fused.columns.numel(), fused.n_groups
    step = n_cols + n_groups
    offsets = fused.group_offsets.tolist()
    for g, name in enumerate(fused.group_names):
        rows = slice(g * h, (g + 1) * h)
        n = offsets[g + 1] - offsets[g]
        torch.testing.assert_close(fused.b1.grad[rows], ref.mlps[name][0].bias.grad)
        torch.testing.assert_close(fused.w2.grad[:, rows], ref.mlps[name][2].weight.grad)
        torch.testing.assert_close(fused.b2.grad[g], ref.mlps[name][2].bias.grad)
        w1_ref = ref.mlps[name][0].weight.grad
        for t in range(n_step):
            torch.testing.assert_close(
                fused.w1.grad[rows, t * step + offsets[g] : t * step + offsets[g + 1]],
                w1_ref[:, t * (n + 1) : t * (n + 1) + n],
            )
            torch.testing.assert_close(fused.w1.grad[rows, t * step + n_cols + g], w1_ref[:, t * (n + 1) + n])
    # Off-block (masked) first-layer weights get no gradient.
    assert (fused.w1.grad * (1 - fused.w1_mask)).abs().max() == 0


def test_output_bias_only_where_group_present() -> None:
    fused, _ = _pair()
    with torch.no_grad():
        fused.w2.zero_()  # output is then only the gated biases
        fused.b2.copy_(torch.arange(1.0, 4.0).unsqueeze(-1).expand(-1, 8))  # conv=1, amsua=2, static=3
    x = _input()
    out = fused(x) * math.sqrt(fused.n_groups)
    # sample 2: amsua absent everywhere -> conv + static
    torch.testing.assert_close(out[2], torch.full_like(out[2], 1.0 + 3.0))
    # sample 1: amsua present at the second step -> all three
    torch.testing.assert_close(out[1], torch.full_like(out[1], 1.0 + 2.0 + 3.0))
    # sample 0: conv absent on cells 0-2 only
    torch.testing.assert_close(out[0, :, :3], torch.full_like(out[0, :, :3], 2.0 + 3.0))
    torch.testing.assert_close(out[0, :, 3:], torch.full_like(out[0, :, 3:], 1.0 + 2.0 + 3.0))


def test_absent_group_contributes_exactly_zero() -> None:
    fused, _ = _pair()
    x = _input()
    x_other = x.clone()
    x_other[2, :, :, :, 4:6] = 5.0  # change amsua's categorical columns where amsua has no data
    torch.testing.assert_close(fused(x)[2], fused(x_other)[2])


def test_init_matches_per_group_linear_bounds() -> None:
    torch.manual_seed(0)
    layer = GroupedInputEmbedding({"a": list(range(50)), "b": [50]}, {"a": [0], "b": [50]}, 2, 64, 512)
    rows_a, rows_b = slice(0, 512), slice(512, 1024)
    bound_a, bound_b = 1 / math.sqrt(2 * 51), 1 / math.sqrt(2 * 2)
    w_a = layer.w1[rows_a][layer.w1_mask[rows_a].bool()]
    w_b = layer.w1[rows_b][layer.w1_mask[rows_b].bool()]
    assert w_a.abs().max() <= bound_a and w_a.abs().max() > 0.9 * bound_a
    assert w_b.abs().max() <= bound_b and w_b.abs().max() > 0.9 * bound_b
    assert (layer.w1 * (1 - layer.w1_mask)).abs().max() == 0
    assert layer.w2.abs().max() <= 1 / math.sqrt(512)


def test_checkpoint_matches_plain_forward_and_grads() -> None:
    x = _input()
    plain, _ = _pair()
    ckpt, _ = _pair()
    ckpt.use_checkpoint = True
    torch.testing.assert_close(plain(x), ckpt(x))
    plain(x).sum().backward()
    ckpt(x).sum().backward()
    for p, c in zip(plain.parameters(), ckpt.parameters()):
        torch.testing.assert_close(p.grad, c.grad)


def test_shared_columns_rejected() -> None:
    with pytest.raises(ValueError, match="shares columns"):
        GroupedInputEmbedding({"a": [0, 1], "b": [1, 2]}, {}, 1, 4)


def _masked(n_step: int = 2, embed: int = 8, hidden: int = 6) -> GroupedInputEmbedding:
    torch.manual_seed(0)
    return GroupedInputEmbedding(_GROUPS, _PRESENCE, n_step, embed, hidden, use_checkpoint=False, variable_mask=True)


def test_variable_mask_off_is_bit_identical_and_ignores_valid() -> None:
    fused, ref = _pair()
    x = _input()
    valid = torch.rand(x.shape) > 0.5
    assert fused.w1.shape[1] == 2 * (len(fused.columns) + fused.n_groups)
    assert torch.equal(fused(x), fused(x, valid))
    torch.testing.assert_close(fused(x), ref(x))


def test_variable_mask_layout_and_init() -> None:
    """Each group sees its own columns, the validity of its own presence columns and its own flag."""
    emb = _masked()
    n_cols, n_valid, n_groups = 8, 4, 3
    step = n_cols + n_valid + n_groups
    assert emb.w1.shape[1] == 2 * step
    own_valid = {"conv": [0, 1], "amsua": [2, 3], "static": []}
    for g, name in enumerate(emb.group_names):
        rows = emb.w1_mask[g * emb.hidden_dim]
        cols = emb.group_offsets[g].item(), emb.group_offsets[g + 1].item()
        expected = []
        for t in range(2):
            expected += [t * step + c for c in range(*cols)]
            expected += [t * step + n_cols + v for v in own_valid[name]]
            expected += [t * step + n_cols + n_valid + g]
        assert rows.nonzero().flatten().tolist() == sorted(expected)
        fan_in = 2 * (len(_GROUPS[name]) + len(_PRESENCE[name]) + 1)
        block = emb.w1[g * emb.hidden_dim : (g + 1) * emb.hidden_dim][
            emb.w1_mask[g * emb.hidden_dim :][: emb.hidden_dim].bool()
        ]
        assert block.abs().max() <= 1 / math.sqrt(fan_in)


def test_variable_mask_tells_filled_from_observed() -> None:
    """Inputs that differ only in validity give different outputs with the mask, identical without."""
    emb = _masked()
    fused, _ = _pair()
    x = _input()
    valid = x != 0
    valid_b = valid.clone()
    valid_b[:, :, :, 3:, 0] = False  # same values, conv variable 0 now flagged missing on some cells
    assert not torch.allclose(emb(x, valid), emb(x, valid_b))
    assert torch.equal(fused(x, valid), fused(x, valid_b))
    # Without valid the mask falls back to x != 0.
    assert torch.equal(emb(x), emb(x, valid))


def test_variable_mask_real_zero_counts_as_observed() -> None:
    """With valid given, an observed exact zero (e.g. no rain) still makes its group present."""
    emb = _masked()
    x = _input()
    valid = torch.ones_like(x, dtype=torch.bool)
    present = emb.presence(x, valid.index_select(-1, emb.presence_cols))
    assert present.all()  # sample 2 has amsua all zero but observed


def test_variable_mask_group_without_valid_variable_contributes_zero() -> None:
    emb = _masked()
    x = _input()
    valid = torch.ones_like(x, dtype=torch.bool)
    valid[0, :, :, :3, 0:2] = False  # conv missing at every step on cells 0-2 of sample 0
    x2 = x.clone()
    x2[0, :, :, :3, 0:2] = 5.0  # whatever the filled values are
    out, out2 = emb(x, valid), emb(x2, valid)
    assert torch.equal(out, out2)
    # ... and equals the output with conv's whole block switched off.
    with torch.no_grad():
        emb.w2[:, : emb.hidden_dim] = 0.0
        emb.b2[0] = 0.0
    torch.testing.assert_close(emb(x, valid)[0, :, :3], out[0, :, :3])


def test_variable_mask_checkpoint_matches_plain() -> None:
    emb = _masked()
    x = _input()
    valid = torch.rand(x.shape) > 0.3
    emb.train()
    out_plain = emb(x, valid)
    emb.use_checkpoint = True
    torch.testing.assert_close(emb(x, valid), out_plain)


def test_variable_mask_rejects_misshaped_valid() -> None:
    emb = _masked()
    x = _input()
    with pytest.raises(ValueError, match="valid must have the shape"):
        emb(x, torch.ones(x.shape[:-1], dtype=torch.bool))
