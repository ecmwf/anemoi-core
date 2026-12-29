import pytest
import torch
from torch import nn

from anemoi.utils.config import DotDict
from anemoi.models.variable.aggregators import PerceiverAggregator
from anemoi.models.variable.aggregators import PerceiverDisAggregator


@pytest.mark.parametrize(
    "input_dim, output_dim, num_heads, error_msg",
    [
        [-4, 8, 2, "Input dimension must be a positive integer"],
        [0, 8, 2, "Input dimension must be a positive integer"],
        [4, -8, 2, "Output dimension must be None or a positive integer"],
        [4, 0, 2, "Output dimension must be None or a positive integer"],
        [4, 8, 0, "Number of attention heads must be a positive integer"],
        [4, 8, -2, "Number of attention heads must be a positive integer"],
        [4, 8, 0.5, "Number of attention heads must be a positive integer"],
        [6, 8, 2, "Output dimension must be divisible by input dimension"],
        [16, 8, 2, "Output dimension must be divisible by input dimension"],
        [16, None, 4, "Aggregation requires a fixed output dimension"],
    ],
)
def test_validate_perceiver_aggregator_constructor(
    input_dim: int,
    output_dim: int | None,
    num_heads: int | float,
    error_msg: str,
    layer_kernels: DotDict,
) -> None:
    """Verify that invalid aggregator dimensions and head counts are rejected."""

    with pytest.raises(AssertionError, match=error_msg):
        PerceiverAggregator(
            input_dim=input_dim,
            output_dim=output_dim,
            num_heads=num_heads,
            layer_kernels=layer_kernels,
        )


@pytest.mark.parametrize(
    "emb_dim, num_variables, error_msg",
    [
        [
            32,
            4,
            "Expected embedding dimension 16, got 32",
        ],  # Token embedding dimension differs from input_dim.
        [
            16,
            0,
            "At least one variable token is required.",
        ],  # No input variable tokens.
    ],
)
def test_validate_perceiver_aggregator_forward(
    emb_dim: int,
    num_variables: int,
    error_msg: str,
    layer_kernels: DotDict,
) -> None:
    """Reject empty variable sets and incompatible input embedding dimensions."""
    INPUT_DIM = 16
    OUTPUT_DIM = 32
    NUM_HEADS = 2

    aggregator = PerceiverAggregator(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        num_heads=NUM_HEADS,
        layer_kernels=layer_kernels,
    )

    B, T, E, G, EMB_DIM = 1, 2, 1, 10, emb_dim
    tokens = torch.rand(B, T, E, G, num_variables, EMB_DIM)
    with pytest.raises(
        AssertionError,
        match=error_msg,
    ):
        aggregator(tokens=tokens)


@pytest.mark.parametrize(
    "input_dim, output_dim, num_variables",
    [
        (16, 32, 4),
        (16, 64, 7),
        (32, 64, 4),
        (16, 16, 4),  # Single latent query
        (16, 32, 1),  # Single input variable
        (16, 16, 1),  # Single variable and latent query
    ],
)
def test_perceiver_aggregator_shape(
    attention_config: tuple[str, torch.device, torch.dtype],
    input_dim: int,
    output_dim: int,
    num_variables: int,
    layer_kernels: DotDict,
) -> None:
    """Verify fixed latent output dimensions, including singleton cases."""
    attention_backend, device, dtype = attention_config
    INPUT_DIM = input_dim
    OUTPUT_DIM = output_dim
    NUM_HEADS = 2

    num_latent_queries = OUTPUT_DIM // INPUT_DIM

    aggregator = PerceiverAggregator(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        num_heads=NUM_HEADS,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    ).to(device=device, dtype=dtype)

    B, T, E, G, V, EMB_DIM = 1, 2, 1, 10, num_variables, INPUT_DIM
    tokens = torch.rand(B, T, E, G, V, EMB_DIM, device=device, dtype=dtype)

    output = aggregator(tokens=tokens)

    expected_shape = (B, T, E, G, num_latent_queries, EMB_DIM)

    assert output.shape == expected_shape
    assert torch.isfinite(output).all()


def test_perceiver_aggregator_spatial_independence(
    attention_config: tuple[str, torch.device, torch.dtype],
    layer_kernels: DotDict,
) -> None:
    """Verify that changing one grid point does not affect other grid points."""
    attention_backend, device, dtype = attention_config

    INPUT_DIM = 16
    OUTPUT_DIM = 32
    NUM_HEADS = 2

    aggregator = PerceiverAggregator(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        num_heads=NUM_HEADS,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    ).to(device=device, dtype=dtype)

    B, T, E, G, V, EMB_DIM = 1, 2, 1, 10, 4, INPUT_DIM
    tokens = torch.rand(B, T, E, G, V, EMB_DIM, device=device, dtype=dtype)

    mask = torch.ones(G, dtype=torch.bool, device=device)
    mask[3:4] = False

    modified_tokens = tokens.clone()
    # Modify only the fourth grid point (zero-based index 3).
    modified_tokens[..., ~mask, :, :] = 0.0

    aggregator.eval()

    output = aggregator(tokens=tokens)
    output_modified_grid = aggregator(tokens=modified_tokens)

    torch.testing.assert_close(
        output[..., mask, :, :],
        output_modified_grid[..., mask, :, :],
    )


def test_perceiver_aggregator_gradient_propagation(
    attention_config: tuple[str, torch.device, torch.dtype],
    layer_kernels: DotDict,
) -> None:
    """Verify finite gradients for input tokens, latent queries and trainable parameters."""
    attention_backend, device, dtype = attention_config
    INPUT_DIM = 16
    OUTPUT_DIM = 32
    NUM_HEADS = 2

    aggregator = PerceiverAggregator(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        num_heads=NUM_HEADS,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    ).to(device=device, dtype=dtype)

    B, T, E, G, V, EMB_DIM = 1, 2, 1, 10, 4, INPUT_DIM
    tokens = torch.rand(
        B, T, E, G, V, EMB_DIM, requires_grad=True, device=device, dtype=dtype
    )

    output = aggregator(tokens=tokens)

    loss = output.square().mean()
    loss.backward()

    for name, parameter in aggregator.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, f"Parameter {name} has missing gradient"
            assert torch.isfinite(parameter.grad).all(), (
                f"parameter {name} does not have a finite gradient",
            )

    assert tokens.grad is not None, "Missing gradient in output tensor"
    assert torch.isfinite(tokens.grad).all(), "Output has not finite gradients"
    assert (
        tokens.grad.shape == tokens.shape
    ), "tokens gradient shape is not consistent with the token dimension"
    assert (tokens.grad != 0).any()

    assert aggregator.latent_queries.grad is not None
    assert torch.isfinite(aggregator.latent_queries.grad).all()
    assert aggregator.latent_queries.grad.shape == aggregator.latent_queries.shape
    assert (aggregator.latent_queries.grad != 0).any()


def test_perceiver_aggregator_variable_permutation(
    attention_config: tuple[str, torch.device, torch.dtype],
    layer_kernels: DotDict,
) -> None:
    """Verify invariance to permutations of the input variable axis."""
    attention_backend, device, dtype = attention_config

    INPUT_DIM = 16
    OUTPUT_DIM = 32
    NUM_HEADS = 2

    aggregator = PerceiverAggregator(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        num_heads=NUM_HEADS,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    ).to(device=device, dtype=dtype)

    aggregator.eval()

    B, T, E, G, V, EMB_DIM = 1, 2, 1, 10, 4, INPUT_DIM
    tokens = torch.rand(
        B,
        T,
        E,
        G,
        V,
        EMB_DIM,
        device=device,
        dtype=dtype,
    )

    permutation = torch.arange(V - 1, -1, -1, device=device, dtype=torch.long)
    tokens_permuted = tokens[..., permutation, :]

    output = aggregator(tokens=tokens)
    output_permuted = aggregator(tokens=tokens_permuted)

    # The fixed latent output must not depend on source variable ordering.
    torch.testing.assert_close(
        output,
        output_permuted,
    )


def test_perceiver_aggregator_variable_count(
    attention_config: tuple[str, torch.device, torch.dtype],
    layer_kernels: DotDict,
) -> None:
    """Verify that a single aggregator supports different input variable counts."""
    attention_backend, device, dtype = attention_config

    INPUT_DIM = 16
    OUTPUT_DIM = 32
    NUM_HEADS = 2

    aggregator = PerceiverAggregator(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        num_heads=NUM_HEADS,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    ).to(device=device, dtype=dtype)

    B, T, E, G, V, EMB_DIM = 1, 2, 1, 10, 4, INPUT_DIM
    tokens = torch.rand(
        B,
        T,
        E,
        G,
        V,
        EMB_DIM,
        device=device,
        dtype=dtype,
    )

    # Exclude the third and fourth variables (zero-based indices 2 and 3).
    mask = torch.ones(V, dtype=torch.bool, device=device)
    mask[2:4] = False
    tokens_reduced = tokens[..., mask, :]

    output = aggregator(tokens=tokens)
    output_reduced_variable = aggregator(tokens=tokens_reduced)

    assert output.shape == output_reduced_variable.shape


def test_perceiver_aggregator_latent_queries(
    layer_kernels: DotDict,
) -> None:
    """Verify the shape and trainability of the configured latent queries."""

    INPUT_DIM = 16
    OUTPUT_DIM = 32
    NUM_HEADS = 2

    num_latent_queries = OUTPUT_DIM // INPUT_DIM

    aggregator = PerceiverAggregator(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        num_heads=NUM_HEADS,
        layer_kernels=layer_kernels,
    )

    assert aggregator.num_latents == num_latent_queries
    assert aggregator.latent_queries.shape == (num_latent_queries, INPUT_DIM)
    assert aggregator.latent_queries.requires_grad
    assert isinstance(aggregator.latent_queries, nn.Parameter)


@pytest.mark.parametrize(
    "B,T,E",
    [
        [2, 1, 1],  # batch independence
        [1, 2, 1],  # time independence
        [1, 1, 2],  # ensemble independence
        [2, 2, 1],  # batch and time independence
        [2, 1, 2],  # Batch and ensemble independence
        [1, 2, 2],  # time and ensemble independence
        [2, 3, 2],  # B,T, E independence
    ],
)
def test_perceiver_aggregator_effective_batch_independence(
    attention_config: tuple[str, torch.device, torch.dtype],
    B: int,
    T: int,
    E: int,
    layer_kernels: DotDict,
) -> None:
    """Verify independence across the batch, time and ensemble axes."""
    attention_backend, device, dtype = attention_config
    G = 10
    V = 4
    num_heads = 4
    EMB_DIM = 64

    tokens = torch.rand(B, T, E, G, V, EMB_DIM // 2, device=device, dtype=dtype)
    tokens_reference = tokens[:1, :1, :1, ...]

    # recall num_latent_queries = output_dim // input_dim
    aggregator = PerceiverAggregator(
        input_dim=EMB_DIM // 2,
        output_dim=EMB_DIM,
        num_heads=num_heads,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    ).to(device=device, dtype=dtype)

    # set the aggregator to evaluation mode
    # disables stochastic behavior such as dropout
    aggregator.eval()

    output_reference = aggregator(
        tokens=tokens_reference,
    )

    output = aggregator(
        tokens=tokens,
    )

    torch.testing.assert_close(
        output_reference,
        output[:1, :1, :1, ...],
    )


def test_perceiver_aggregator_input_sensitivity(
    attention_config: tuple[str, torch.device, torch.dtype],
    layer_kernels: DotDict,
) -> None:
    """Verify that latent representations depend on the input token values."""
    attention_backend, device, dtype = attention_config
    INPUT_DIM = 16
    OUTPUT_DIM = 32
    NUM_HEADS = 2

    aggregator = PerceiverAggregator(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        num_heads=NUM_HEADS,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    ).to(device=device, dtype=dtype)

    aggregator.eval()

    B, T, E, G, V, EMB_DIM = 1, 2, 1, 10, 4, INPUT_DIM
    tokens_a = torch.rand(
        B,
        T,
        E,
        G,
        V,
        EMB_DIM,
        device=device,
        dtype=dtype,
    )
    tokens_b = torch.rand(
        B,
        T,
        E,
        G,
        V,
        EMB_DIM,
        device=device,
        dtype=dtype,
    )

    output_A = aggregator(
        tokens=tokens_a,
    )

    output_B = aggregator(
        tokens=tokens_b,
    )

    # Change token values while keeping all dimensions and model weights fixed.
    assert torch.isfinite(output_A).all()
    assert torch.isfinite(output_B).all()
    assert not torch.allclose(output_A, output_B)


@pytest.mark.parametrize(
    "input_dim, num_heads, error_msg",
    [
        (
            16,
            0,
            "Number of attention heads must be a positive integer",
        ),  # Valid dimensions; invalid number of heads.
        (
            16,
            -1,
            "Number of attention heads must be a positive integer",
        ),  # Valid dimensions; invalid number of heads.
        (
            16,
            0.5,
            "Number of attention heads must be a positive integer",
        ),  # Valid dimensions; invalid number of heads.
        (
            -32,
            4,
            "Input dimension must be a positive integer",
        ),  # Negative embedding dimension.
        (
            0,
            4,
            "Input dimension must be a positive integer",
        ),
    ],
)
def test_validate_perceiver_disaggregator_constructor(
    input_dim: int,
    num_heads: int | float,
    error_msg: str,
    layer_kernels: DotDict,
) -> None:
    """Verify that invalid disaggregator dimensions and head counts are rejected."""

    with pytest.raises(
        AssertionError,
        match=error_msg,
    ):
        PerceiverDisAggregator(
            input_dim=input_dim,
            num_heads=num_heads,
            layer_kernels=layer_kernels,
        )


@pytest.mark.parametrize(
    "source_shape, query_shape, input_dim, num_heads, error_msg",
    [
        (
            (10, 4, 64),
            (8, 32),
            32,
            2,
            "Expected embedding dimension of source tensor 32, got 64",
        ),
        (
            (10, 4, 32),
            (8, 64),
            32,
            2,
            "Expected embedding dimension of query tensor 32, got 64",
        ),
        (
            (10, 0, 32),
            (8, 32),
            32,
            2,
            "At least one source latent is required.",
        ),  # Empty source latent dimension.
        (
            (10, 4, 32),
            (0, 32),
            32,
            2,
            "At least one output variable query is required.",
        ),  # Empty query dimension.
    ],
)
def test_validate_perceiver_disaggregator_forward(
    source_shape: tuple[int, ...],
    query_shape: tuple[int, ...],
    input_dim: int,
    num_heads: int,
    error_msg: str,
    layer_kernels: DotDict,
) -> None:
    """Reject incompatible embeddings and empty source or query dimensions."""

    source = torch.rand(*source_shape)
    queries = torch.rand(*query_shape)
    disaggregator = PerceiverDisAggregator(
        input_dim=input_dim,
        num_heads=num_heads,
        layer_kernels=layer_kernels,
    )

    with pytest.raises(
        AssertionError,
        match=error_msg,
    ):
        disaggregator(
            source=source,
            queries=queries,
        )


@pytest.mark.parametrize(
    "num_variables, num_latents",
    [
        (4, 32),
        (100, 32),
        (1, 32),  # Single output query.
        (10, 1),  # Single source latent.
        (1, 1),  # Both dimensions are singleton.
    ],
)
def test_perceiver_disaggregator_output_shape(
    attention_config: tuple[str, torch.device, torch.dtype],
    num_variables: int,
    num_latents: int,
    layer_kernels: DotDict,
) -> None:
    """Verify one scalar per output query and grid item, including singleton cases."""
    attention_backend, device, dtype = attention_config
    N, EMB_DIM = 10, 32
    INPUT_DIM = EMB_DIM

    source = torch.rand(N, num_latents, EMB_DIM, device=device, dtype=dtype)
    queries = torch.rand(num_variables, EMB_DIM, device=device, dtype=dtype)

    disaggregator = PerceiverDisAggregator(
        input_dim=INPUT_DIM,
        num_heads=4,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    ).to(device=device, dtype=dtype)

    output = disaggregator(
        source=source,
        queries=queries,
    )
    expected_shape = (N, num_variables)

    assert output.shape == expected_shape
    assert torch.isfinite(output).all()


def test_perceiver_disaggregator_queries_equivariance(
    attention_config: tuple[str, torch.device, torch.dtype],
    layer_kernels: DotDict,
) -> None:
    """Verify that reordering metadata queries reorders the output variables."""
    attention_backend, device, dtype = attention_config
    N, K, V, EMB_DIM = 10, 4, 8, 32
    INPUT_DIM = EMB_DIM

    source = torch.rand(N, K, EMB_DIM, device=device, dtype=dtype)
    queries = torch.rand(V, EMB_DIM, device=device, dtype=dtype)

    permutation = torch.arange(V - 1, -1, -1, dtype=torch.long, device=device)
    queries_permuted = queries[permutation, :]

    disaggregator = PerceiverDisAggregator(
        input_dim=INPUT_DIM,
        num_heads=4,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    ).to(device=device, dtype=dtype)

    disaggregator.eval()

    output = disaggregator(
        source=source,
        queries=queries,
    )

    output_permuted = disaggregator(
        source=source,
        queries=queries_permuted,
    )

    torch.testing.assert_close(output[:, permutation], output_permuted)


def test_perceiver_disaggregator_source_invariance(
    attention_config: tuple[str, torch.device, torch.dtype],
    layer_kernels: DotDict,
) -> None:
    """Verify invariance to permutations of the source latent axis."""
    attention_backend, device, dtype = attention_config

    N, K, V, EMB_DIM = 10, 4, 8, 32
    INPUT_DIM = EMB_DIM

    source = torch.rand(N, K, EMB_DIM, device=device, dtype=dtype)
    queries = torch.rand(V, EMB_DIM, device=device, dtype=dtype)

    permutation = torch.arange(K - 1, -1, -1, dtype=torch.long, device=device)

    source_permuted = source[..., permutation, :]

    disaggregator = PerceiverDisAggregator(
        input_dim=INPUT_DIM,
        num_heads=4,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    ).to(device=device, dtype=dtype)

    disaggregator.eval()

    output = disaggregator(
        source=source,
        queries=queries,
    )

    output_permuted = disaggregator(
        source=source_permuted,
        queries=queries,
    )

    torch.testing.assert_close(output, output_permuted)


def test_perceiver_disaggregator_source_grid_equivariance(
    attention_config: tuple[str, torch.device, torch.dtype],
    layer_kernels: DotDict,
) -> None:
    """Verify that reordering effective batch items reorders their predictions."""
    attention_backend, device, dtype = attention_config

    N, K, V, EMB_DIM = 10, 4, 8, 32
    INPUT_DIM = EMB_DIM

    source = torch.rand(N, K, EMB_DIM, device=device, dtype=dtype)
    queries = torch.rand(V, EMB_DIM, device=device, dtype=dtype)

    permutation = torch.arange(
        N - 1,
        -1,
        -1,
        dtype=torch.long,
        device=device,
    )

    disaggregator = PerceiverDisAggregator(
        input_dim=INPUT_DIM,
        num_heads=4,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    ).to(device=device, dtype=dtype)
    modified_grid_source = source[permutation, ...]

    disaggregator.eval()

    output = disaggregator(
        source=source,
        queries=queries,
    )

    modified_grid_output = disaggregator(
        source=modified_grid_source,
        queries=queries,
    )

    torch.testing.assert_close(
        output[permutation, ...],
        modified_grid_output,
    )


def test_perceiver_disaggregator_query_sensitivity(
    attention_config: tuple[str, torch.device, torch.dtype],
    layer_kernels: DotDict,
) -> None:
    """Verify that predictions depend on metadata queries for a fixed source."""
    attention_backend, device, dtype = attention_config

    N, K, V, EMB_DIM = 10, 4, 8, 32
    INPUT_DIM = EMB_DIM

    source = torch.rand(N, K, EMB_DIM, device=device, dtype=dtype)

    queries_a = torch.rand(V, EMB_DIM, device=device, dtype=dtype)
    queries_b = torch.rand(V, EMB_DIM, device=device, dtype=dtype)

    disaggregator = PerceiverDisAggregator(
        input_dim=INPUT_DIM,
        num_heads=4,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    ).to(device=device, dtype=dtype)

    disaggregator.eval()

    output_a = disaggregator(
        source=source,
        queries=queries_a,
    )
    output_b = disaggregator(
        source=source,
        queries=queries_b,
    )

    assert torch.isfinite(output_a).all()
    assert torch.isfinite(output_b).all()
    assert not torch.allclose(output_a, output_b)


def test_perceiver_disaggregator_source_input_sensitivity(
    attention_config: tuple[str, torch.device, torch.dtype],
    layer_kernels: DotDict,
) -> None:
    """Verify that predictions depend on source latents for fixed queries."""
    attention_backend, device, dtype = attention_config

    N, K, V, EMB_DIM = 10, 4, 8, 32
    INPUT_DIM = EMB_DIM

    source_a = torch.rand(N, K, EMB_DIM, device=device, dtype=dtype)
    source_b = torch.rand(N, K, EMB_DIM, device=device, dtype=dtype)

    queries = torch.rand(V, EMB_DIM, device=device, dtype=dtype)

    disaggregator = PerceiverDisAggregator(
        input_dim=INPUT_DIM,
        num_heads=4,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    ).to(device=device, dtype=dtype)

    disaggregator.eval()

    output_a = disaggregator(
        source=source_a,
        queries=queries,
    )
    output_b = disaggregator(
        source=source_b,
        queries=queries,
    )

    assert torch.isfinite(output_a).all()
    assert torch.isfinite(output_b).all()
    assert not torch.allclose(output_a, output_b)


def test_perceiver_disaggregator_gradient_propagation(
    attention_config: tuple[str, torch.device, torch.dtype],
    layer_kernels: DotDict,
) -> None:
    """Verify finite gradients for source latents, queries and trainable parameters."""
    attention_backend, device, dtype = attention_config

    N, K, V, EMB_DIM = 10, 4, 8, 32
    INPUT_DIM = EMB_DIM

    source = torch.rand(N, K, EMB_DIM, device=device, dtype=dtype, requires_grad=True)
    queries = torch.rand(V, EMB_DIM, device=device, dtype=dtype, requires_grad=True)

    disaggregator = PerceiverDisAggregator(
        input_dim=INPUT_DIM,
        num_heads=4,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    ).to(device=device, dtype=dtype)

    output = disaggregator(
        source=source,
        queries=queries,
    )

    loss = output.square().mean()
    loss.backward()

    for name, parameter in disaggregator.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, f"Parameter {name} has missing gradient"
            assert torch.isfinite(parameter.grad).all(), (
                f"parameter {name} does not have a finite gradient",
            )

    assert source.grad is not None, "Missing gradient in source latents."

    assert torch.isfinite(
        source.grad
    ).all(), "Source latents contain non-finite gradients."
    assert (
        source.grad.shape == source.shape
    ), "tokens gradient shape is not consistent with the token dimension"
    assert (source.grad != 0).any()

    assert queries.grad is not None
    assert torch.isfinite(queries.grad).all()
    assert queries.grad.shape == queries.shape
    assert (queries.grad != 0).any()


def test_perceiver_disaggregator_query_subset(
    attention_config: tuple[str, torch.device, torch.dtype],
    layer_kernels: DotDict,
) -> None:
    """Verify that selecting metadata queries commutes with decoding."""
    attention_backend, device, dtype = attention_config

    N, K, V, EMB_DIM = 10, 4, 8, 32
    INPUT_DIM = EMB_DIM

    source = torch.rand(N, K, EMB_DIM, device=device, dtype=dtype)

    mask = torch.ones(V, dtype=torch.bool, device=device)
    mask[3:5] = False
    queries = torch.rand(V, EMB_DIM, device=device, dtype=dtype)
    queries_subset = queries[mask, :]

    disaggregator = PerceiverDisAggregator(
        input_dim=INPUT_DIM,
        num_heads=4,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    ).to(device=device, dtype=dtype)

    disaggregator.eval()

    output = disaggregator(
        source=source,
        queries=queries,
    )

    output_subset = disaggregator(
        source=source,
        queries=queries_subset,
    )
    # Selecting queries before decoding must agree with selecting output columns.
    torch.testing.assert_close(output[:, mask], output_subset)


def test_perceiver_disaggregator_effective_batch_independence(
    attention_config: tuple[str, torch.device, torch.dtype],
    layer_kernels: DotDict,
) -> None:
    """Verify that decoding selected grid items is independent of other items."""
    attention_backend, device, dtype = attention_config
    N, K, V, EMB_DIM = 10, 4, 8, 32

    source = torch.rand(N, K, EMB_DIM, device=device, dtype=dtype)
    queries = torch.rand(V, EMB_DIM, device=device, dtype=dtype)
    indices = torch.tensor([0, 3, 7], device=device, dtype=torch.long)

    disaggregator = PerceiverDisAggregator(
        input_dim=EMB_DIM,
        num_heads=4,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    ).to(device=device, dtype=dtype)
    disaggregator.eval()

    output = disaggregator(source=source, queries=queries)
    output_subset = disaggregator(source=source[indices], queries=queries)

    # Selecting effective batch items before decoding must give the same result
    # as selecting their predictions after decoding the full effective batch.
    torch.testing.assert_close(output[indices], output_subset)
