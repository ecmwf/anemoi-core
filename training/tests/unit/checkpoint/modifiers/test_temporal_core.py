# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tests of the tensor core of the temporal modifier (no model, no pipeline)."""

import pytest
import torch

from anemoi.training.checkpoint.exceptions import CheckpointConfigError, CheckpointValidationError
from anemoi.training.checkpoint.modifiers.temporal import ColumnBlock, parse_tokens, transplant_columns, transplant_rows

ROWS = 4
V = 3


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def _slots(w: torch.Tensor, n: int, width: int) -> torch.Tensor:
    """Columns ``(rows, n * width)`` as slots ``(n, rows, width)``."""
    return w.reshape(w.shape[0], n, width).transpose(0, 1)


# --------------------------------------------------------------------------- parse_tokens


def test_parse_tokens_letters_words_and_case() -> None:
    assert parse_tokens(["a", "k", "k"]).tokens == ("add", "keep", "keep")
    assert parse_tokens(["Add", "KEEP", " keep "]).tokens == ("add", "keep", "keep")
    assert parse_tokens(["D", "drop", "k"]).tokens == ("drop", "drop", "keep")


@pytest.mark.parametrize(
    ("tokens", "new_to_old", "n_old", "added", "dropped"),
    [
        (["k"], (0,), 1, 0, 0),
        (["a", "k", "k"], (None, 0, 1), 2, 1, 0),
        (["k", "k", "a"], (0, 1, None), 2, 1, 0),
        (["k", "a", "k"], (0, None, 1), 2, 1, 0),
        (["d", "k"], (1,), 2, 0, 1),
        (["k", "d"], (0,), 2, 0, 1),
        (["d", "k", "a", "k"], (1, None, 2), 3, 1, 1),
    ],
)
def test_parse_tokens_plan(
    tokens: list[str],
    new_to_old: tuple[int | None, ...],
    n_old: int,
    added: int,
    dropped: int,
) -> None:
    plan = parse_tokens(tokens)
    assert plan.new_to_old == new_to_old
    assert plan.n_old == n_old
    assert plan.n_new == len(new_to_old)
    assert plan.added == added
    assert plan.dropped == dropped
    assert plan.kept == plan.n_new - added


@pytest.mark.parametrize("tokens", ["kak", [], ["x"], [1], ["a", "d"], ["add", "add"], None])
def test_parse_tokens_rejects_bad_input(tokens: object) -> None:
    with pytest.raises(CheckpointConfigError):
        parse_tokens(tokens)


# --------------------------------------------------------------------------- transplant_columns


def _remap_inputs(x_old: torch.Tensor, blocks: list[ColumnBlock], plans: dict) -> torch.Tensor:
    """Build the new input from the old one: kept slots moved, added slots random, dropped slots gone."""
    parts = []
    at = 0
    for block in blocks:
        if block.axis is None:
            parts.append(x_old[:, at : at + block.width])
            at += block.width
            continue
        plan = plans[block.axis]
        old = x_old[:, at : at + block.width * plan.n_old].reshape(x_old.shape[0], plan.n_old, block.width)
        at += block.width * plan.n_old
        new = torch.randn(x_old.shape[0], plan.n_new, block.width)
        for i, o in enumerate(plan.new_to_old):
            if o is not None:
                new[:, i] = old[:, o]
        parts.append(new.reshape(x_old.shape[0], -1))
    return torch.cat(parts, dim=1)


def _zero_dropped(x_old: torch.Tensor, blocks: list[ColumnBlock], plans: dict) -> torch.Tensor:
    """Copy of the old input with the dropped slots set to zero."""
    x = x_old.clone()
    at = 0
    for block in blocks:
        if block.axis is None:
            at += block.width
            continue
        plan = plans[block.axis]
        kept = {o for o in plan.new_to_old if o is not None}
        for o in range(plan.n_old):
            if o not in kept:
                x[:, at + o * block.width : at + (o + 1) * block.width] = 0.0
        at += block.width * plan.n_old
    return x


def _widths(blocks: list[ColumnBlock], plans: dict) -> tuple[int, int]:
    old = sum(b.width if b.axis is None else b.width * plans[b.axis].n_old for b in blocks)
    new = sum(b.width if b.axis is None else b.width * plans[b.axis].n_new for b in blocks)
    return old, new


def test_transplant_columns_noop_is_exact_copy() -> None:
    blocks = [ColumnBlock(V, "input"), ColumnBlock(2)]
    plans = {"input": parse_tokens(["k", "k"])}
    old_w = torch.randn(ROWS, 2 * V + 2)
    new_w = torch.randn(ROWS, 2 * V + 2)
    out = transplant_columns(new_w, old_w, blocks, plans)
    assert torch.equal(out, old_w)


@pytest.mark.parametrize(
    "tokens",
    [["a", "k", "k"], ["k", "k", "a"], ["k", "a", "k"], ["a", "k", "a", "k", "a"]],
)
def test_transplant_columns_zero_added_slots_keep_the_output(tokens: list[str]) -> None:
    blocks = [ColumnBlock(V, "input"), ColumnBlock(2)]
    plans = {"input": parse_tokens(tokens)}
    old_w = torch.randn(ROWS, 2 * V + 2)
    old_width, new_width = _widths(blocks, plans)
    new_w = torch.randn(ROWS, new_width)
    out = transplant_columns(new_w, old_w, blocks, plans, init="zero")

    x_old = torch.randn(5, old_width)
    assert torch.allclose(_remap_inputs(x_old, blocks, plans) @ out.T, x_old @ old_w.T, atol=1e-6)


@pytest.mark.parametrize("tokens", [["d", "k", "k"], ["k", "d", "k"], ["k", "k", "d"], ["d", "k", "a", "k"]])
def test_transplant_columns_drop_matches_old_with_zeroed_dropped_inputs(tokens: list[str]) -> None:
    blocks = [ColumnBlock(V, "input"), ColumnBlock(2)]
    plans = {"input": parse_tokens(tokens)}
    old_width, new_width = _widths(blocks, plans)
    old_w = torch.randn(ROWS, old_width)
    out = transplant_columns(torch.randn(ROWS, new_width), old_w, blocks, plans, init="zero")

    x_old = torch.randn(5, old_width)
    expected = _zero_dropped(x_old, blocks, plans) @ old_w.T
    assert torch.allclose(_remap_inputs(x_old, blocks, plans) @ out.T, expected, atol=1e-6)


def test_transplant_columns_two_time_axes_and_fixed_blocks() -> None:
    blocks = [ColumnBlock(2, "input"), ColumnBlock(1), ColumnBlock(2, "output"), ColumnBlock(3)]
    plans = {"input": parse_tokens(["a", "k"]), "output": parse_tokens(["k", "a", "a"])}
    old_width, new_width = _widths(blocks, plans)
    assert (old_width, new_width) == (2 + 1 + 2 + 3, 4 + 1 + 6 + 3)
    old_w = torch.randn(ROWS, old_width)
    out = transplant_columns(torch.randn(ROWS, new_width), old_w, blocks, plans, init="zero")

    x_old = torch.randn(5, old_width)
    assert torch.allclose(_remap_inputs(x_old, blocks, plans) @ out.T, x_old @ old_w.T, atol=1e-6)
    # the fixed blocks are copied untouched
    assert torch.equal(out[:, 4:5], old_w[:, 2:3])
    assert torch.equal(out[:, 11:], old_w[:, 5:])


def test_transplant_columns_does_not_modify_its_inputs() -> None:
    blocks = [ColumnBlock(V, "input")]
    plans = {"input": parse_tokens(["a", "k"])}
    old_w = torch.randn(ROWS, V)
    new_w = torch.randn(ROWS, 2 * V)
    old_copy, new_copy = old_w.clone(), new_w.clone()
    transplant_columns(new_w, old_w, blocks, plans)
    assert torch.equal(old_w, old_copy)
    assert torch.equal(new_w, new_copy)


def test_transplant_columns_interpolate_inner_slot_and_rescale() -> None:
    blocks = [ColumnBlock(V, "input"), ColumnBlock(2)]
    plans = {"input": parse_tokens(["k", "a", "k"])}
    old_w = torch.randn(ROWS, 2 * V + 2)
    out = transplant_columns(torch.randn(ROWS, 3 * V + 2), old_w, blocks, plans, init="interpolate")

    old = _slots(old_w[:, : 2 * V], 2, V)
    new = _slots(out[:, : 3 * V], 3, V)
    scale = 2 / 3
    assert torch.allclose(new[0], old[0] * scale)
    assert torch.allclose(new[1], 0.5 * (old[0] + old[1]) * scale)
    assert torch.allclose(new[2], old[1] * scale)
    # the fixed block (coordinates, attributes) is not rescaled
    assert torch.equal(out[:, 3 * V :], old_w[:, 2 * V :])


def test_transplant_columns_interpolate_weights_follow_the_slot_distance() -> None:
    blocks = [ColumnBlock(V, "input")]
    plans = {"input": parse_tokens(["k", "a", "a", "k"])}
    old_w = torch.randn(ROWS, 2 * V)
    out = transplant_columns(torch.randn(ROWS, 4 * V), old_w, blocks, plans, init="interpolate")

    old = _slots(old_w, 2, V)
    new = _slots(out, 4, V)
    scale = 2 / 4
    assert torch.allclose(new[1], (2 / 3 * old[0] + 1 / 3 * old[1]) * scale)
    assert torch.allclose(new[2], (1 / 3 * old[0] + 2 / 3 * old[1]) * scale)


@pytest.mark.parametrize(("tokens", "nearest_old"), [(["a", "k", "k"], 0), (["k", "k", "a"], 1)])
def test_transplant_columns_interpolate_boundary_copies_the_nearest(tokens: list[str], nearest_old: int) -> None:
    blocks = [ColumnBlock(V, "input")]
    plans = {"input": parse_tokens(tokens)}
    old_w = torch.randn(ROWS, 2 * V)
    out = transplant_columns(torch.randn(ROWS, 3 * V), old_w, blocks, plans, init="interpolate")

    old = _slots(old_w, 2, V)
    new = _slots(out, 3, V)
    added = plans["input"].new_to_old.index(None)
    assert torch.allclose(new[added], old[nearest_old] * (2 / 3))


@pytest.mark.parametrize(
    ("tokens", "expected_old"),
    [
        (["k", "a", "k"], [0, 0, 1]),  # a tie goes to the older slot
        (["k", "a", "a", "k"], [0, 0, 1, 1]),
        (["a", "k", "k"], [0, 0, 1]),
        (["k", "k", "a", "a"], [0, 1, 1, 1]),
    ],
)
def test_transplant_columns_nearest_copies_the_closest_kept_slot(tokens: list[str], expected_old: list[int]) -> None:
    blocks = [ColumnBlock(V, "input"), ColumnBlock(2)]
    plans = {"input": parse_tokens(tokens)}
    n_new = len(tokens)
    old_w = torch.randn(ROWS, 2 * V + 2)
    out = transplant_columns(torch.randn(ROWS, n_new * V + 2), old_w, blocks, plans, init="nearest")

    old = _slots(old_w[:, : 2 * V], 2, V)
    new = _slots(out[:, : n_new * V], n_new, V)
    for slot, old_slot in enumerate(expected_old):
        assert torch.allclose(new[slot], old[old_slot] * (2 / n_new))
    assert torch.equal(out[:, n_new * V :], old_w[:, 2 * V :])


def test_transplant_columns_interpolate_rescales_when_dropping() -> None:
    blocks = [ColumnBlock(V, "input")]
    plans = {"input": parse_tokens(["d", "k", "k"])}
    old_w = torch.randn(ROWS, 3 * V)
    out = transplant_columns(torch.randn(ROWS, 2 * V), old_w, blocks, plans, init="interpolate")

    old = _slots(old_w, 3, V)
    new = _slots(out, 2, V)
    assert torch.allclose(new[0], old[1] * (3 / 2))
    assert torch.allclose(new[1], old[2] * (3 / 2))


def test_transplant_columns_random_keeps_the_fresh_values_in_added_slots() -> None:
    blocks = [ColumnBlock(V, "input"), ColumnBlock(2)]
    plans = {"input": parse_tokens(["a", "k"])}
    old_w = torch.randn(ROWS, V + 2)
    new_w = torch.randn(ROWS, 2 * V + 2)
    out = transplant_columns(new_w, old_w, blocks, plans, init="random")

    assert torch.equal(out[:, :V], new_w[:, :V])
    assert torch.equal(out[:, V : 2 * V], old_w[:, :V])
    assert torch.equal(out[:, 2 * V :], old_w[:, V:])


def test_transplant_columns_rejects_shapes_that_do_not_match_the_plan() -> None:
    blocks = [ColumnBlock(V, "input")]
    plans = {"input": parse_tokens(["a", "k"])}
    new_w = torch.randn(ROWS, 2 * V)
    # an old weight of two slots, where the plan says the old model had one
    with pytest.raises(CheckpointValidationError, match="plan implies"):
        transplant_columns(new_w, torch.randn(ROWS, 2 * V), blocks, plans)
    # a new weight of the wrong width
    with pytest.raises(CheckpointValidationError, match="plan implies"):
        transplant_columns(torch.randn(ROWS, V), torch.randn(ROWS, V), blocks, plans)
    # different output features
    with pytest.raises(CheckpointValidationError, match="output features"):
        transplant_columns(new_w, torch.randn(ROWS + 1, V), blocks, plans)


def test_transplant_columns_rejects_missing_plan_and_unknown_init() -> None:
    blocks = [ColumnBlock(V, "output")]
    plans = {"input": parse_tokens(["k"])}
    with pytest.raises(CheckpointConfigError, match="output"):
        transplant_columns(torch.randn(ROWS, V), torch.randn(ROWS, V), blocks, plans)
    with pytest.raises(CheckpointConfigError, match="init"):
        transplant_columns(torch.randn(ROWS, V), torch.randn(ROWS, V), [ColumnBlock(V)], plans, init="ones")


# --------------------------------------------------------------------------- transplant_rows

C = 2
IN = 5


def test_transplant_rows_noop_is_exact_copy() -> None:
    plan = parse_tokens(["k", "k"])
    old_w, old_b = torch.randn(2 * C, IN), torch.randn(2 * C)
    w, b = transplant_rows(torch.randn(2 * C, IN), torch.randn(2 * C), old_w, old_b, plan, C)
    assert torch.equal(w, old_w)
    assert torch.equal(b, old_b)


def test_transplant_rows_zero_added_steps_start_at_zero_and_kept_steps_are_unchanged() -> None:
    plan = parse_tokens(["a", "k", "a"])
    old_w, old_b = torch.randn(C, IN), torch.randn(C)
    w, b = transplant_rows(torch.randn(3 * C, IN), torch.randn(3 * C), old_w, old_b, plan, C, init="zero")

    x = torch.randn(7, IN)
    y_old = x @ old_w.T + old_b
    y_new = (x @ w.T + b).reshape(7, 3, C)
    assert torch.allclose(y_new[:, 1], y_old, atol=1e-6)
    assert torch.count_nonzero(y_new[:, 0]) == 0
    assert torch.count_nonzero(y_new[:, 2]) == 0


def test_transplant_rows_drop_keeps_the_kept_steps() -> None:
    plan = parse_tokens(["d", "k"])
    old_w, old_b = torch.randn(2 * C, IN), torch.randn(2 * C)
    w, b = transplant_rows(torch.randn(C, IN), torch.randn(C), old_w, old_b, plan, C)
    assert torch.equal(w, old_w[C:])
    assert torch.equal(b, old_b[C:])


def test_transplant_rows_interpolate_inner_and_boundary() -> None:
    old_w, old_b = torch.randn(2 * C, IN), torch.randn(2 * C)

    w, b = transplant_rows(
        torch.randn(3 * C, IN),
        torch.randn(3 * C),
        old_w,
        old_b,
        parse_tokens(["k", "a", "k"]),
        C,
        init="interpolate",
    )
    assert torch.allclose(w[C : 2 * C], 0.5 * (old_w[:C] + old_w[C:]))
    assert torch.allclose(b[C : 2 * C], 0.5 * (old_b[:C] + old_b[C:]))
    assert torch.equal(w[:C], old_w[:C])
    assert torch.equal(w[2 * C :], old_w[C:])

    w, b = transplant_rows(
        torch.randn(3 * C, IN),
        torch.randn(3 * C),
        old_w,
        old_b,
        parse_tokens(["k", "k", "a"]),
        C,
        init="interpolate",
    )
    assert torch.equal(w[2 * C :], old_w[C:])
    assert torch.equal(b[2 * C :], old_b[C:])


def test_transplant_rows_nearest_copies_the_closest_kept_step_without_rescaling() -> None:
    old_w, old_b = torch.randn(2 * C, IN), torch.randn(2 * C)

    w, b = transplant_rows(
        torch.randn(4 * C, IN),
        torch.randn(4 * C),
        old_w,
        old_b,
        parse_tokens(["a", "k", "a", "k"]),
        C,
        init="nearest",
    )
    old_steps = [0, 0, 0, 1]  # the added step in between is equally close to both: the older one
    for step, old_step in enumerate(old_steps):
        assert torch.equal(w[step * C : (step + 1) * C], old_w[old_step * C : (old_step + 1) * C])
        assert torch.equal(b[step * C : (step + 1) * C], old_b[old_step * C : (old_step + 1) * C])


def test_transplant_rows_random_keeps_the_fresh_values_in_added_steps() -> None:
    plan = parse_tokens(["a", "k"])
    old_w, old_b = torch.randn(C, IN), torch.randn(C)
    new_w, new_b = torch.randn(2 * C, IN), torch.randn(2 * C)
    w, b = transplant_rows(new_w, new_b, old_w, old_b, plan, C, init="random")
    assert torch.equal(w[:C], new_w[:C])
    assert torch.equal(b[:C], new_b[:C])
    assert torch.equal(w[C:], old_w)
    assert torch.equal(b[C:], old_b)


def test_transplant_rows_without_bias() -> None:
    plan = parse_tokens(["a", "k"])
    old_w = torch.randn(C, IN)
    w, b = transplant_rows(torch.randn(2 * C, IN), None, old_w, None, plan, C)
    assert b is None
    assert torch.equal(w[C:], old_w)


def test_transplant_rows_rejects_bad_shapes_and_bias_mismatch() -> None:
    plan = parse_tokens(["a", "k"])
    old_w, old_b = torch.randn(C, IN), torch.randn(C)
    with pytest.raises(CheckpointValidationError, match="plan implies"):
        transplant_rows(torch.randn(2 * C, IN), torch.randn(2 * C), torch.randn(2 * C, IN), old_b, plan, C)
    with pytest.raises(CheckpointValidationError, match="plan implies"):
        transplant_rows(torch.randn(C, IN), torch.randn(C), old_w, old_b, plan, C)
    with pytest.raises(CheckpointValidationError, match="input features"):
        transplant_rows(torch.randn(2 * C, IN + 1), torch.randn(2 * C), old_w, old_b, plan, C)
    with pytest.raises(CheckpointValidationError, match="bias"):
        transplant_rows(torch.randn(2 * C, IN), torch.randn(2 * C), old_w, None, plan, C)
    with pytest.raises(CheckpointConfigError, match="init"):
        transplant_rows(torch.randn(2 * C, IN), None, old_w, None, plan, C, init="ones")
