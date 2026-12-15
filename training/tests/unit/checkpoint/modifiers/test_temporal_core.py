# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tests of the tensor core of the temporal modifier (no model, no pipeline)."""

import datetime

import pytest
import torch

from anemoi.training.checkpoint.exceptions import CheckpointConfigError, CheckpointValidationError
from anemoi.training.checkpoint.modifiers.temporal import (
    ColumnBlock,
    TemporalPlan,
    plan_from_offsets,
    transplant_columns,
    transplant_rows,
)

ROWS = 4
V = 3


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def _slots(w: torch.Tensor, n: int, width: int) -> torch.Tensor:
    """Columns ``(rows, n * width)`` as slots ``(n, rows, width)``."""
    return w.reshape(w.shape[0], n, width).transpose(0, 1)


# --------------------------------------------------------------------------- plan_from_offsets


def hours(*values: int) -> list[datetime.timedelta]:
    return [datetime.timedelta(hours=v) for v in values]


def tokens_plan(tokens: list[str]) -> TemporalPlan:
    """Plan of a compact notation: one letter per slot of an hourly timeline.

    ``k`` is a slot of both models, ``a`` one only of the new model and ``d`` one only of the old model.
    """
    old = [datetime.timedelta(hours=i) for i, mark in enumerate(tokens) if mark in "kd"]
    new = [datetime.timedelta(hours=i) for i, mark in enumerate(tokens) if mark in "ka"]
    return plan_from_offsets(old, new)


def test_plan_from_offsets_compares_the_offsets_in_time() -> None:
    plan = plan_from_offsets(["-6H", "0H"], ["-12H", "-6H", "0H"])
    assert plan.new_to_old == (None, 0, 1)
    assert (plan.n_old, plan.n_new, plan.kept, plan.added, plan.dropped) == (2, 3, 2, 1, 0)


def test_plan_from_offsets_accepts_strings_timedeltas_and_any_order() -> None:
    assert plan_from_offsets(["0H", "-6H"], hours(-6, 0)).new_to_old == (0, 1)
    assert plan_from_offsets(["60M", "2H"], ["1H", "3H"]).new_to_old == (0, None)


def test_plan_from_offsets_matches_by_time_not_by_position() -> None:
    # the model that predicted +3h and +6h, and the hourly one: the common steps are not in the same position
    plan = plan_from_offsets(["3H", "6H"], ["1H", "2H", "3H", "4H", "5H", "6H"])
    assert plan.new_to_old == (None, None, 0, None, None, 1)
    assert plan_from_offsets(["6H", "12H", "18H"], ["6H", "12H"]).dropped == 1
    assert plan_from_offsets(["-6H", "0H"], ["0H"]).new_to_old == (1,)


def test_plan_from_offsets_with_nothing_in_common() -> None:
    plan = plan_from_offsets(["6H"], ["1H"])
    assert plan.new_to_old == (None,)
    assert (plan.kept, plan.added, plan.dropped) == (0, 1, 1)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("-6H", ["0H"]),
        ([], ["0H"]),
        (["0H"], []),
        (["6H", "6H"], ["6H"]),
        (["6H"], ["x"]),
        (["6H"], [1]),
        (None, ["0H"]),
    ],
)
def test_plan_from_offsets_rejects_bad_input(old: object, new: object) -> None:
    with pytest.raises(CheckpointConfigError):
        plan_from_offsets(old, new)


@pytest.mark.parametrize(
    ("tokens", "new_to_old", "n_old", "added", "dropped"),
    [
        ("k", (0,), 1, 0, 0),
        ("akk", (None, 0, 1), 2, 1, 0),
        ("kka", (0, 1, None), 2, 1, 0),
        ("kak", (0, None, 1), 2, 1, 0),
        ("dk", (1,), 2, 0, 1),
        ("kd", (0,), 2, 0, 1),
        ("dkak", (1, None, 2), 3, 1, 1),
    ],
)
def test_tokens_plan_notation_of_these_tests(
    tokens: str,
    new_to_old: tuple[int | None, ...],
    n_old: int,
    added: int,
    dropped: int,
) -> None:
    plan = tokens_plan(list(tokens))
    assert plan.new_to_old == new_to_old
    assert plan.n_old == n_old
    assert plan.n_new == len(new_to_old)
    assert plan.added == added
    assert plan.dropped == dropped
    assert plan.kept == plan.n_new - added


def test_interpolation_follows_the_time_not_the_index() -> None:
    # +3h and +6h to +1h .. +6h: the added +4h is a third of the way from +3h to +6h
    old_w = torch.randn(ROWS, 2 * V)
    plan = plan_from_offsets(["3H", "6H"], ["1H", "2H", "3H", "4H", "5H", "6H"])
    out = transplant_columns(torch.randn(ROWS, 6 * V), old_w, [ColumnBlock(V, "input")], {"input": plan}, "interpolate")

    old = _slots(old_w, 2, V)
    new = _slots(out, 6, V)
    scale = 2 / 6
    assert torch.allclose(new[2], old[0] * scale)
    assert torch.allclose(new[3], (2 / 3 * old[0] + 1 / 3 * old[1]) * scale)
    assert torch.allclose(new[4], (1 / 3 * old[0] + 2 / 3 * old[1]) * scale)
    assert torch.allclose(new[0], old[0] * scale)  # before the first old step: the nearest one


def test_added_steps_start_from_dropped_old_steps_too() -> None:
    # nothing in common: the new +1h step is the nearest in time to the old +6h one
    old_w = torch.randn(ROWS, V)
    plan = plan_from_offsets(["6H"], ["1H"])
    out = transplant_columns(torch.randn(ROWS, V), old_w, [ColumnBlock(V, "input")], {"input": plan}, "nearest")
    assert torch.equal(out, old_w)
    # a dropped old step is a source as well: +9h lies midway between +6h (kept) and +12h (dropped)
    plan = plan_from_offsets(["0H", "6H", "12H"], ["6H", "9H"])
    old_w = torch.randn(ROWS, 3 * V)
    blocks = [ColumnBlock(V, "input")]
    out = transplant_columns(torch.randn(ROWS, 2 * V), old_w, blocks, {"input": plan}, "interpolate")
    old, new = _slots(old_w, 3, V), _slots(out, 2, V)
    assert torch.allclose(new[0], old[1] * (3 / 2))
    assert torch.allclose(new[1], 0.5 * (old[1] + old[2]) * (3 / 2))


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
    plans = {"input": tokens_plan(["k", "k"])}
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
    plans = {"input": tokens_plan(tokens)}
    old_w = torch.randn(ROWS, 2 * V + 2)
    old_width, new_width = _widths(blocks, plans)
    new_w = torch.randn(ROWS, new_width)
    out = transplant_columns(new_w, old_w, blocks, plans, init="zero")

    x_old = torch.randn(5, old_width)
    assert torch.allclose(_remap_inputs(x_old, blocks, plans) @ out.T, x_old @ old_w.T, atol=1e-6)


@pytest.mark.parametrize("tokens", [["d", "k", "k"], ["k", "d", "k"], ["k", "k", "d"], ["d", "k", "a", "k"]])
def test_transplant_columns_drop_matches_old_with_zeroed_dropped_inputs(tokens: list[str]) -> None:
    blocks = [ColumnBlock(V, "input"), ColumnBlock(2)]
    plans = {"input": tokens_plan(tokens)}
    old_width, new_width = _widths(blocks, plans)
    old_w = torch.randn(ROWS, old_width)
    out = transplant_columns(torch.randn(ROWS, new_width), old_w, blocks, plans, init="zero")

    x_old = torch.randn(5, old_width)
    expected = _zero_dropped(x_old, blocks, plans) @ old_w.T
    assert torch.allclose(_remap_inputs(x_old, blocks, plans) @ out.T, expected, atol=1e-6)


def test_transplant_columns_two_time_axes_and_fixed_blocks() -> None:
    blocks = [ColumnBlock(2, "input"), ColumnBlock(1), ColumnBlock(2, "output"), ColumnBlock(3)]
    plans = {"input": tokens_plan(["a", "k"]), "output": tokens_plan(["k", "a", "a"])}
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
    plans = {"input": tokens_plan(["a", "k"])}
    old_w = torch.randn(ROWS, V)
    new_w = torch.randn(ROWS, 2 * V)
    old_copy, new_copy = old_w.clone(), new_w.clone()
    transplant_columns(new_w, old_w, blocks, plans)
    assert torch.equal(old_w, old_copy)
    assert torch.equal(new_w, new_copy)


def test_transplant_columns_interpolate_inner_slot_and_rescale() -> None:
    blocks = [ColumnBlock(V, "input"), ColumnBlock(2)]
    plans = {"input": tokens_plan(["k", "a", "k"])}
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
    plans = {"input": tokens_plan(["k", "a", "a", "k"])}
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
    plans = {"input": tokens_plan(tokens)}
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
    plans = {"input": tokens_plan(tokens)}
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
    plans = {"input": tokens_plan(["d", "k", "k"])}
    old_w = torch.randn(ROWS, 3 * V)
    out = transplant_columns(torch.randn(ROWS, 2 * V), old_w, blocks, plans, init="interpolate")

    old = _slots(old_w, 3, V)
    new = _slots(out, 2, V)
    assert torch.allclose(new[0], old[1] * (3 / 2))
    assert torch.allclose(new[1], old[2] * (3 / 2))


def test_transplant_columns_random_keeps_the_fresh_values_in_added_slots() -> None:
    blocks = [ColumnBlock(V, "input"), ColumnBlock(2)]
    plans = {"input": tokens_plan(["a", "k"])}
    old_w = torch.randn(ROWS, V + 2)
    new_w = torch.randn(ROWS, 2 * V + 2)
    out = transplant_columns(new_w, old_w, blocks, plans, init="random")

    assert torch.equal(out[:, :V], new_w[:, :V])
    assert torch.equal(out[:, V : 2 * V], old_w[:, :V])
    assert torch.equal(out[:, 2 * V :], old_w[:, V:])


def test_transplant_columns_rejects_shapes_that_do_not_match_the_plan() -> None:
    blocks = [ColumnBlock(V, "input")]
    plans = {"input": tokens_plan(["a", "k"])}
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
    plans = {"input": tokens_plan(["k"])}
    with pytest.raises(CheckpointConfigError, match="output"):
        transplant_columns(torch.randn(ROWS, V), torch.randn(ROWS, V), blocks, plans)
    with pytest.raises(CheckpointConfigError, match="init"):
        transplant_columns(torch.randn(ROWS, V), torch.randn(ROWS, V), [ColumnBlock(V)], plans, init="ones")


# --------------------------------------------------------------------------- transplant_rows

C = 2
IN = 5


def test_transplant_rows_noop_is_exact_copy() -> None:
    plan = tokens_plan(["k", "k"])
    old_w, old_b = torch.randn(2 * C, IN), torch.randn(2 * C)
    w, b = transplant_rows(torch.randn(2 * C, IN), torch.randn(2 * C), old_w, old_b, plan, C)
    assert torch.equal(w, old_w)
    assert torch.equal(b, old_b)


def test_transplant_rows_zero_added_steps_start_at_zero_and_kept_steps_are_unchanged() -> None:
    plan = tokens_plan(["a", "k", "a"])
    old_w, old_b = torch.randn(C, IN), torch.randn(C)
    w, b = transplant_rows(torch.randn(3 * C, IN), torch.randn(3 * C), old_w, old_b, plan, C, init="zero")

    x = torch.randn(7, IN)
    y_old = x @ old_w.T + old_b
    y_new = (x @ w.T + b).reshape(7, 3, C)
    assert torch.allclose(y_new[:, 1], y_old, atol=1e-6)
    assert torch.count_nonzero(y_new[:, 0]) == 0
    assert torch.count_nonzero(y_new[:, 2]) == 0


def test_transplant_rows_drop_keeps_the_kept_steps() -> None:
    plan = tokens_plan(["d", "k"])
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
        tokens_plan(["k", "a", "k"]),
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
        tokens_plan(["k", "k", "a"]),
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
        tokens_plan(["a", "k", "a", "k"]),
        C,
        init="nearest",
    )
    old_steps = [0, 0, 0, 1]  # the added step in between is equally close to both: the older one
    for step, old_step in enumerate(old_steps):
        assert torch.equal(w[step * C : (step + 1) * C], old_w[old_step * C : (old_step + 1) * C])
        assert torch.equal(b[step * C : (step + 1) * C], old_b[old_step * C : (old_step + 1) * C])


def test_transplant_rows_random_keeps_the_fresh_values_in_added_steps() -> None:
    plan = tokens_plan(["a", "k"])
    old_w, old_b = torch.randn(C, IN), torch.randn(C)
    new_w, new_b = torch.randn(2 * C, IN), torch.randn(2 * C)
    w, b = transplant_rows(new_w, new_b, old_w, old_b, plan, C, init="random")
    assert torch.equal(w[:C], new_w[:C])
    assert torch.equal(b[:C], new_b[:C])
    assert torch.equal(w[C:], old_w)
    assert torch.equal(b[C:], old_b)


def test_transplant_rows_without_bias() -> None:
    plan = tokens_plan(["a", "k"])
    old_w = torch.randn(C, IN)
    w, b = transplant_rows(torch.randn(2 * C, IN), None, old_w, None, plan, C)
    assert b is None
    assert torch.equal(w[C:], old_w)


def test_transplant_rows_rejects_bad_shapes_and_bias_mismatch() -> None:
    plan = tokens_plan(["a", "k"])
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
