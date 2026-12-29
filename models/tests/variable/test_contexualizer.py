import copy

import numpy as np
import pytest
import torch
from torch import Tensor

from anemoi.models.variable.strategy import BaseStrategy
from anemoi.models.variable.contextualizer import HierarchicalContextualizer
from anemoi.utils.config import DotDict


@pytest.mark.parametrize(
    "contex_kwargs, error_msg",
    [
        [
            {"input_dim": 10, "output_dim": 9, "num_heads": 2},
            "Self-attention requires equal input and output dimensions",
        ],
        [
            {"input_dim": 10, "output_dim": 10, "num_heads": -1},
            "Self-attention requires num_head to be postive or non-zero",
        ],
        [
            {"input_dim": 10, "output_dim": 10, "num_heads": 0},
            "Self-attention requires num_head to be postive or non-zero",
        ],
    ],
)
def test_hierarchical_contexualizer_validate_constructor(
    contex_kwargs,
    layer_kernels,
    error_msg,
) -> None:
    with pytest.raises(AssertionError, match=error_msg):
        HierarchicalContextualizer(layer_kernels=layer_kernels, **contex_kwargs)


@pytest.mark.parametrize(
    "groups",
    [
        {("global",): [0, 1, 2, 3, 4, 5, 6]},
        {("pressure",): [0, 1, 2], ("surface",): [3, 5], ("forcing",): [4, 6]},
    ],
)
def test_hierarchical_contextualizer_shape(
    groups: BaseStrategy,
    layer_kernels: DotDict,
):
    INPUT_DIM = 10
    contextualizer = HierarchicalContextualizer(
        input_dim=INPUT_DIM,
        output_dim=INPUT_DIM,
        num_heads=2,
        layer_kernels=layer_kernels,
    )

    num_variables = sum(len(indices) for indices in groups.values())
    B, T, E, G, EMB_DIM = 1, 2, 1, 10, INPUT_DIM

    tokens = torch.rand(B, T, E, G, num_variables, EMB_DIM)

    output = contextualizer(
        tokens=tokens,
        groups=groups,
    )

    assert output.shape == tokens.shape


@pytest.mark.parametrize(
    "groups, input_dim, emb_dim, num_variables, error_message",
    [
        (
            {("global",): [0, 1, 1, 3, 4, 4, 6]},
            16,
            16,
            7,
            "Groups must form a complete, non-overlapping partition",
        ),
        (
            {("pressure",): [0, 1, 2, 4], ("surface",): [4, 5], ("forcing",): [4, 6]},
            16,
            16,
            8,
            "Groups must form a complete, non-overlapping partition",
        ),
        (
            {("global",): [0, 1, 2, 3, 4, 5, 6]},
            16,
            15,
            7,
            "Expected embedding dimension to be equal input_dim",
        ),
        (
            {("pressure",): [0, 1, 2], ("surface",): [3, 5], ("forcing",): [4, 6]},
            16,
            15,
            7,
            "Expected embedding dimension to be equal input_dim",
        ),
        (
            {("pressure",): [0, 1], ("surface",): []},
            16,
            16,
            2,
            "Variable groups must not be empty",
        ),
        (
            {("pressure",): [0, 1, 2], ("surface",): [3, 5], ("forcing",): [4, 6]},
            16,
            16,
            0,
            "At least one variable token is required.",
        ),
    ],
)
def test_hierarchical_contextualizer_validate_forward(
    groups: BaseStrategy,
    input_dim: int,
    emb_dim: int,
    num_variables: int,
    error_message: str,
    layer_kernels: DotDict,
):

    contextualizer = HierarchicalContextualizer(
        input_dim=input_dim,
        output_dim=input_dim,
        num_heads=2,
        layer_kernels=layer_kernels,
    )

    B, T, E, G, EMB_DIM = 1, 2, 1, 10, emb_dim
    # num_variables = sum(len(indices) for indices in groups.values())
    tokens = torch.rand(B, T, E, G, num_variables, EMB_DIM)

    with pytest.raises(AssertionError, match=error_message):
        output = contextualizer(
            tokens=tokens,
            groups=groups,
        )


def test_hierarchical_contextualizer_permute_group(
    emb_dim: int,
    layer_kernels: DotDict,
):
    input_dim = emb_dim
    num_variables = 7

    groups = {("pressure",): [0, 1, 2], ("surface",): [3, 5], ("forcing",): [4, 6]}
    modified_groups = copy.deepcopy(groups)

    modified_groups[next(iter(modified_groups))] = modified_groups[
        next(iter(modified_groups))
    ][::-1]

    contextualizer = HierarchicalContextualizer(
        input_dim=input_dim,
        output_dim=input_dim,
        num_heads=2,
        layer_kernels=layer_kernels,
    )

    B, T, E, G, EMB_DIM = 1, 2, 1, 10, emb_dim

    tokens = torch.rand(B, T, E, G, num_variables, EMB_DIM)

    modified_output = contextualizer(
        tokens=tokens,
        groups=modified_groups,
    )

    output = contextualizer(
        tokens=tokens,
        groups=groups,
    )

    torch.testing.assert_close(modified_output, output)


@pytest.mark.parametrize(
    "groups",
    [
        {("surface",): [0, 4], ("pressure",): [1, 2, 3], ("forcing",): [5, 6]},
        {("global",): [0, 1, 2, 3, 4, 5, 6]},
    ],
)
def test_hierarchical_contextualizer_gradient_propagation(
    emb_dim: int,
    layer_kernels: DotDict,
    groups: dict[str, list[int]],
):
    INPUT_DIM = emb_dim

    num_variables = sum(len(curr_indices) for curr_indices in groups.values())
    B, T, E, G, EMB_DIM = 1, 2, 1, 10, emb_dim

    tokens = torch.rand(B, T, E, G, num_variables, EMB_DIM, requires_grad=True)

    contextualizer = HierarchicalContextualizer(
        input_dim=INPUT_DIM,
        output_dim=INPUT_DIM,
        num_heads=2,
        layer_kernels=layer_kernels,
    )

    output = contextualizer(tokens=tokens, groups=groups)

    loss = output.square().mean()
    loss.backward()

    for name, parameter in contextualizer.named_parameters():
        if parameter.requires_grad:
            assert torch.isfinite(parameter.grad).all(), (
                f"parameter {name} does not have a finite gradient",
            )
            assert parameter.grad is not None, (
                f"Parameter {name} has missing gradient",
            )

    assert torch.isfinite(tokens.grad).all(), "Does not have a finite gradient"
    assert tokens.grad is not None, "tokens has missing gradient"
    assert (
        tokens.grad.shape == tokens.shape
    ), "tokens gradient shape is not consistent with the token dimension"
    assert (tokens.grad != 0).any()


def test_hierarchical_contextualizer_group_independence(
    emb_dim: int,
    layer_kernels: DotDict,
) -> None:
    """Verify that modifying variables in one group does not affect other groups."""
    groups = {("surface",): [0, 4], ("pressure",): [1, 2, 3], ("forcing",): [5, 6]}

    # modify surface group by dropping index 4

    INPUT_DIM = emb_dim

    num_variables = sum(len(curr_indices) for curr_indices in groups.values())
    B, T, E, G, EMB_DIM = 1, 2, 1, 10, emb_dim

    tokens = torch.rand(B, T, E, G, num_variables, EMB_DIM, requires_grad=True)

    altered_tokens = tokens.clone()
    altered_tokens[..., groups[("surface",)], :] = 0.0

    contextualizer = HierarchicalContextualizer(
        input_dim=INPUT_DIM,
        output_dim=INPUT_DIM,
        num_heads=2,
        layer_kernels=layer_kernels,
    )

    output = contextualizer(
        tokens=tokens,
        groups=groups,
    )

    altered_output = contextualizer(
        tokens=altered_tokens,
        groups=groups,
    )

    # check whether the change in the altered tokens is
    # the same for tokens for group pressure and forcing
    for group in [("pressure",), ("forcing",)]:
        group_indices = groups[group]
        torch.testing.assert_close(
            output[..., group_indices, :],
            altered_output[..., group_indices, :],
        )


@pytest.mark.parametrize(
    "groups",
    [
        {("surface",): [0, 4], ("pressure",): [1, 2, 3], ("forcing",): [5, 6]},
        {("global",): [0, 1, 2, 3, 4, 5, 6]},
    ],
)
def test_hierarchical_contextualizer_group_reconstruction(
    groups: dict[tuple[str], list[int]],
    emb_dim: int,
    layer_kernels: DotDict,
) -> None:
    """Verify that contextualized group tokens are restored to their original variable positions."""

    INPUT_DIM = emb_dim
    OUTPUT_DIM = INPUT_DIM

    num_variables = sum(len(curr_indices) for curr_indices in groups.values())
    B, T, E, G, EMB_DIM = 1, 2, 1, 10, emb_dim

    tokens = torch.rand(B, T, E, G, num_variables, EMB_DIM)

    batch_size = B * T * E * G

    contextualizer = HierarchicalContextualizer(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        num_heads=2,
        layer_kernels=layer_kernels,
    )

    output = contextualizer(
        tokens=tokens,
        groups=groups,
    )

    for indices in groups.values():
        group_token = tokens[..., indices, :]

        expected = contextualizer.contextualize_group(
            group_token=group_token.reshape(-1, emb_dim),
            batch_size=batch_size,
        )

        expected = expected.reshape_as(group_token)

        result = output[..., indices, :]

        torch.testing.assert_close(result, expected)


@pytest.mark.parametrize(
    "groups",
    [
        {("surface",): [0, 4], ("pressure",): [1, 2, 3], ("forcing",): [5, 6]},
        {("global",): [0, 1, 2, 3, 4, 5, 6]},
    ],
)
def test_hierarchical_contextualizer_variable_permutation(
    groups: dict[tuple[str], list[int]],
    emb_dim: int,
    layer_kernels: DotDict,
) -> None:
    """Verify permutation equivariance with respect to the input variable ordering."""

    INPUT_DIM = emb_dim
    OUTPUT_DIM = INPUT_DIM

    num_variables = sum(len(curr_indices) for curr_indices in groups.values())
    B, T, E, G, EMB_DIM = 1, 2, 1, 10, emb_dim

    tokens = torch.rand(B, T, E, G, num_variables, EMB_DIM)
    permutation = torch.arange(num_variables - 1, -1, -1)
    permuted_tokens = tokens[..., permutation, :]

    inverse_permutation = torch.argsort(permutation)

    permuted_groups = {
        group: inverse_permutation[indices].tolist()
        for group, indices in groups.items()
    }

    contextualizer = HierarchicalContextualizer(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        num_heads=2,
        layer_kernels=layer_kernels,
    )

    output = contextualizer(tokens=tokens, groups=groups)
    permuted_output = contextualizer(tokens=permuted_tokens, groups=permuted_groups)

    torch.testing.assert_close(
        output[..., permutation, :],
        permuted_output,
    )


@pytest.mark.parametrize(
    "groups",
    [
        {("surface",): [0, 4], ("pressure",): [1, 2, 3], ("forcing",): [5, 6]},
        {("global",): [0, 1, 2, 3, 4, 5, 6]},
    ],
)
def test_hierarchical_contextualizer_variable_count(
    groups: dict[tuple[str], list[int]],
    emb_dim: int,
    layer_kernels: DotDict,
) -> None:
    """Verify that the same contextualizer supports different numbers of input variables."""
    INPUT_DIM = emb_dim
    OUTPUT_DIM = INPUT_DIM

    B, T, E, G, EMB_DIM = 1, 2, 1, 10, emb_dim

    contextualizer = HierarchicalContextualizer(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        num_heads=2,
        layer_kernels=layer_kernels,
    )

    index_to_be_dropped = 3
    num_variables = sum(len(curr_indices) for curr_indices in groups.values())

    retained_indices = [
        index for index in range(num_variables) if index != index_to_be_dropped
    ]

    index_mapping = {
        old_idx: new_idx for new_idx, old_idx in enumerate(retained_indices)
    }

    small_groups = {
        group: [index_mapping[idx] for idx in indices if idx in index_mapping]
        for group, indices in groups.items()
    }
    small_groups = {
        group: indices for group, indices in small_groups.items() if indices
    }

    tokens = torch.rand(B, T, E, G, num_variables, EMB_DIM)
    small_tokens = tokens[..., retained_indices, :]

    output = contextualizer(tokens=tokens, groups=groups)
    output_less = contextualizer(tokens=small_tokens, groups=small_groups)

    assert output.shape == tokens.shape
    assert output_less.shape == small_tokens.shape


def test_hierarchical_contextualizer_group_ordering(
    emb_dim: int,
    layer_kernels: DotDict,
) -> None:
    """Verify that group insertion order does not affect contextualized embeddings."""

    groups = {("surface",): [0, 4], ("pressure",): [1, 2, 3], ("forcing",): [5, 6]}
    reversed_order_groups = {grp: groups[grp] for grp in reversed(groups)}

    INPUT_DIM = emb_dim
    OUTPUT_DIM = INPUT_DIM

    B, T, E, G, EMB_DIM = 1, 2, 1, 10, emb_dim
    num_variables = sum(len(curr_indices) for curr_indices in groups.values())

    tokens = torch.rand(B, T, E, G, num_variables, EMB_DIM)

    contextualizer = HierarchicalContextualizer(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        num_heads=2,
        layer_kernels=layer_kernels,
    )
    contextualizer.eval()
    original_order = contextualizer(
        tokens=tokens,
        groups=groups,
    )

    reversed_order = contextualizer(
        tokens=tokens,
        groups=reversed_order_groups,
    )

    torch.testing.assert_close(
        reversed_order,
        original_order,
    )


def test_hierarchical_contextualizer_spatial_independence(
    emb_dim: int,
    layer_kernels: DotDict,
) -> None:
    pass
    """Verify that modifying one grid point does not affect other grid points."""

    INPUT_DIM = emb_dim
    OUTPUT_DIM = INPUT_DIM

    groups = {("surface",): [0, 4], ("pressure",): [1, 2, 3], ("forcing",): [5, 6]}

    B, T, E, G, EMB_DIM = 1, 2, 1, 10, emb_dim
    num_variables = sum(len(curr_indices) for curr_indices in groups.values())

    contextualizer = HierarchicalContextualizer(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        num_heads=2,
        layer_kernels=layer_kernels,
    )

    tokens = torch.rand(B, T, E, G, num_variables, EMB_DIM)
    tokens_modified_grid = tokens.clone()

    mask = torch.ones(G, dtype=torch.bool)
    mask[3:4] = False
    # modifying dimension G where index 3 and 4 are set to zero
    tokens_modified_grid[..., ~mask, :, :] = 0.0

    output = contextualizer(tokens=tokens, groups=groups)
    output_modifed_grid = contextualizer(tokens=tokens_modified_grid, groups=groups)

    torch.testing.assert_close(
        output[..., mask, :, :], output_modifed_grid[..., mask, :, :]
    )


# in this we have 3 different groups, two hierarchical
# and one global. We have singleton (first hierarchical and third global)
# and a group containing singleton
@pytest.mark.parametrize(
    "groups",
    [
        {("surface",): [0]},
        {("surface",): [0], ("pressure",): [1, 2, 3, 4], ("forcing",): [5, 6]},
        {("global",): [0]},
    ],
)
def test_hierarchical_contextualizer_singleton_groups(
    groups: dict[tuple[str], list[int]],
    emb_dim: int,
    layer_kernels: DotDict,
) -> None:
    """Verify that groups containing a single variable are supported."""

    INPUT_DIM = emb_dim
    OUTPUT_DIM = INPUT_DIM

    # single
    B, T, E, G, EMB_DIM = 1, 2, 1, 10, emb_dim
    num_variables = sum(len(curr_indices) for curr_indices in groups.values())

    tokens = torch.rand(B, T, E, G, num_variables, EMB_DIM)

    contextualizer = HierarchicalContextualizer(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        num_heads=2,
        layer_kernels=layer_kernels,
    )

    output = contextualizer(
        tokens=tokens,
        groups=groups,
    )

    assert output.shape == tokens.shape
    assert torch.isfinite(output).all()
