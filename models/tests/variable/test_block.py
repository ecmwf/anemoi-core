from typing import Any

import pytest
import torch
from torch import nn

from anemoi.models.layers.attention import MultiHeadCrossAttention
from anemoi.models.layers.attention import MultiHeadSelfAttention
from anemoi.models.variable.block import VariableTransformerBlock
from anemoi.utils.config import DotDict


@pytest.fixture
def layer_kernels() -> DotDict:
    """Provide the linear-layer constructor used by the attention modules."""
    return DotDict({"Linear": nn.Linear})


@pytest.fixture
def self_attention(
    num_heads: int,
    emb_dim: int,
    layer_kernels: DotDict,
) -> MultiHeadSelfAttention:
    """Provide CPU SDPA self-attention for validation tests."""
    return MultiHeadSelfAttention(
        num_heads=num_heads,
        embed_dim=emb_dim,
        layer_kernels=layer_kernels,
        attention_implementation="scaled_dot_product_attention",
    )


@pytest.fixture
def cross_attention(
    num_heads: int,
    emb_dim: int,
    layer_kernels: DotDict,
) -> MultiHeadCrossAttention:
    """Provide CPU SDPA cross-attention for validation tests."""
    return MultiHeadCrossAttention(
        num_heads=num_heads,
        embed_dim=emb_dim,
        layer_kernels=layer_kernels,
        attention_implementation="scaled_dot_product_attention",
    )


@pytest.fixture
def self_attention_transformer(
    emb_dim: int,
    num_heads: int,
    mlp_ratio: int,
    layer_kernels: DotDict,
    attention_config: tuple[str, torch.device, torch.dtype],
) -> VariableTransformerBlock:
    """Provide a self-attention block on the selected backend, device and dtype."""
    attention_backend, device, dtype = attention_config

    attention_method = MultiHeadSelfAttention(
        num_heads=num_heads,
        embed_dim=emb_dim,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    )
    return VariableTransformerBlock(
        emb_dim=emb_dim,
        attention_method=attention_method,
        mlp_ratio=mlp_ratio,
    ).to(device=device, dtype=dtype)


@pytest.fixture
def cross_attention_transformer(
    emb_dim: int,
    num_heads: int,
    mlp_ratio: int,
    layer_kernels: DotDict,
    attention_config: tuple[str, torch.device, torch.dtype],
) -> VariableTransformerBlock:
    """Provide a cross-attention block on the selected backend, device and dtype."""
    attention_backend, device, dtype = attention_config

    attention_method = MultiHeadCrossAttention(
        num_heads=num_heads,
        embed_dim=emb_dim,
        layer_kernels=layer_kernels,
        attention_implementation=attention_backend,
    )
    return VariableTransformerBlock(
        emb_dim=emb_dim,
        attention_method=attention_method,
        mlp_ratio=mlp_ratio,
    ).to(device=device, dtype=dtype)


def test_self_attention_transformer_shape(
    self_attention_transformer: VariableTransformerBlock,
    num_bs: int,
    multistep: int,
    ens_dim: int,
    num_grid: int,
    num_variables: int,
    emb_dim: int,
    attention_config: tuple[str, torch.device, torch.dtype],
) -> None:
    """Verify that self-attention preserves the input token shape."""
    _, device, dtype = attention_config

    batch_size = num_bs * multistep * ens_dim * num_grid
    token = torch.rand(batch_size * num_variables, emb_dim, device=device, dtype=dtype)
    result = self_attention_transformer(
        queries=token,
        batch_size=batch_size,
        source=None,
    )

    assert token.shape == result.shape
    assert torch.isfinite(result).all()


def test_cross_attention_transformer_shape(
    cross_attention_transformer: VariableTransformerBlock,
    num_bs: int,
    multistep: int,
    ens_dim: int,
    num_grid: int,
    num_variables: int,
    emb_dim: int,
    attention_config: tuple[str, torch.device, torch.dtype],
) -> None:
    """Verify that cross-attention preserves the query shape with unequal token counts."""
    _, device, dtype = attention_config

    batch_size = num_bs * multistep * ens_dim * num_grid
    num_queries = num_variables + 5
    token = torch.rand(batch_size * num_variables, emb_dim, device=device, dtype=dtype)

    queries = torch.rand(batch_size * num_queries, emb_dim, device=device, dtype=dtype)
    result = cross_attention_transformer(
        queries=queries,
        batch_size=batch_size,
        source=token,
    )

    assert queries.shape == result.shape
    assert torch.isfinite(result).all()


def test_self_attn_residual_connections(
    self_attention_transformer: VariableTransformerBlock,
    num_bs: int,
    multistep: int,
    ens_dim: int,
    num_grid: int,
    num_variables: int,
    emb_dim: int,
    attention_config: tuple[str, torch.device, torch.dtype],
) -> None:
    """Verify that zeroed self-attention and MLP branches preserve the input."""
    _, device, dtype = attention_config

    batch_size = num_bs * multistep * ens_dim * num_grid
    token = torch.rand(batch_size * num_variables, emb_dim, device=device, dtype=dtype)

    with torch.no_grad():
        for parameter in self_attention_transformer.parameters():
            nn.init.zeros_(parameter)

    output = self_attention_transformer(
        queries=token,
        batch_size=batch_size,
        source=None,
    )

    torch.testing.assert_close(output, token)


def test_cross_attn_residual_connections(
    cross_attention_transformer: VariableTransformerBlock,
    num_bs: int,
    multistep: int,
    ens_dim: int,
    num_grid: int,
    num_variables: int,
    emb_dim: int,
    attention_config: tuple[str, torch.device, torch.dtype],
) -> None:
    """Verify that zeroed cross-attention and MLP branches preserve the queries."""
    _, device, dtype = attention_config

    batch_size = num_bs * multistep * ens_dim * num_grid
    num_queries = num_variables + 5

    token = torch.rand(batch_size * num_variables, emb_dim, device=device, dtype=dtype)
    queries = torch.rand(batch_size * num_queries, emb_dim, device=device, dtype=dtype)

    with torch.no_grad():
        for parameter in cross_attention_transformer.parameters():
            nn.init.zeros_(parameter)

    output = cross_attention_transformer(
        queries=queries,
        batch_size=batch_size,
        source=token,
    )

    torch.testing.assert_close(output, queries)


def test_gradient_flow_self_attn_transformer(
    self_attention_transformer: VariableTransformerBlock,
    num_bs: int,
    multistep: int,
    ens_dim: int,
    num_grid: int,
    num_variables: int,
    emb_dim: int,
    attention_config: tuple[str, torch.device, torch.dtype],
) -> None:
    """Verify finite gradients for the input tokens and all trainable self-attention block parameters."""
    _, device, dtype = attention_config

    batch_size = num_bs * multistep * ens_dim * num_grid
    token = torch.rand(
        batch_size * num_variables,
        emb_dim,
        device=device,
        dtype=dtype,
        requires_grad=True,
    )

    output = self_attention_transformer(
        queries=token,
        batch_size=batch_size,
        source=None,
    )

    loss = output.float().square().mean()
    loss.backward()

    for name, parameter in self_attention_transformer.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, f"Missing gradient for {name}."
            assert torch.isfinite(
                parameter.grad
            ).all(), f"Non-finite gradient for {name}."

    assert token.grad is not None
    assert token.grad.shape == token.shape
    assert torch.isfinite(token.grad).all()
    assert (token.grad != 0).any()


def test_gradient_flow_cross_attn_transformer(
    cross_attention_transformer: VariableTransformerBlock,
    num_bs: int,
    multistep: int,
    ens_dim: int,
    num_grid: int,
    num_variables: int,
    emb_dim: int,
    attention_config: tuple[str, torch.device, torch.dtype],
) -> None:
    """Verify finite gradients for query tokens, source tokens and cross-attention block parameters."""
    _, device, dtype = attention_config

    batch_size = num_bs * multistep * ens_dim * num_grid
    num_queries = num_variables + 5

    token = torch.rand(
        batch_size * num_variables,
        emb_dim,
        device=device,
        dtype=dtype,
        requires_grad=True,
    )
    queries = torch.rand(
        batch_size * num_queries,
        emb_dim,
        device=device,
        dtype=dtype,
        requires_grad=True,
    )

    output = cross_attention_transformer(
        queries=queries,
        batch_size=batch_size,
        source=token,
    )

    loss = output.float().square().mean()
    loss.backward()

    for name, parameter in cross_attention_transformer.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, f"Missing gradient for {name}."
            assert torch.isfinite(
                parameter.grad
            ).all(), f"Non-finite gradient for {name}."

    for tensor in (token, queries):
        assert tensor.grad is not None
        assert tensor.grad.shape == tensor.shape
        assert torch.isfinite(tensor.grad).all()
        assert (tensor.grad != 0).any()


def test_source_arg_none_cross_attn_transformer(
    cross_attention: MultiHeadCrossAttention,
    num_bs: int,
    multistep: int,
    ens_dim: int,
    num_grid: int,
    num_variables: int,
    emb_dim: int,
    mlp_ratio: int,
) -> None:
    """Verify that cross-attention rejects missing source tokens."""
    cross_attention_transformer = VariableTransformerBlock(
        emb_dim=emb_dim,
        attention_method=cross_attention,
        mlp_ratio=mlp_ratio,
    )

    batch_size = num_bs * multistep * ens_dim * num_grid
    num_queries = num_variables + 5

    queries = torch.rand(batch_size * num_queries, emb_dim)
    source = None

    with pytest.raises(
        AssertionError,
        match="Cross-attention requires source tokens to construct keys and values.",
    ):
        cross_attention_transformer(
            queries=queries, batch_size=batch_size, source=source
        )


def test_source_arg_not_none_self_attn_transformer(
    self_attention: MultiHeadSelfAttention,
    num_bs: int,
    multistep: int,
    ens_dim: int,
    num_grid: int,
    num_variables: int,
    emb_dim: int,
    mlp_ratio: int,
) -> None:
    """Verify that self-attention rejects a separate source tensor."""
    self_attention_transformer = VariableTransformerBlock(
        emb_dim=emb_dim,
        attention_method=self_attention,
        mlp_ratio=mlp_ratio,
    )

    batch_size = num_bs * multistep * ens_dim * num_grid
    num_queries = num_variables + 5

    queries = torch.rand(batch_size * num_queries, emb_dim)
    source = torch.rand(batch_size * num_variables, emb_dim)

    with pytest.raises(
        AssertionError,
        match="Self-attention does not accept separate source tokens",
    ):
        self_attention_transformer(
            queries=queries, batch_size=batch_size, source=source
        )


def test_self_attention_equivariance(
    self_attention_transformer: VariableTransformerBlock,
    num_bs: int,
    multistep: int,
    ens_dim: int,
    num_grid: int,
    num_variables: int,
    emb_dim: int,
    attention_config: tuple[str, torch.device, torch.dtype],
) -> None:
    """Verify that permuting input tokens permutes the self-attention outputs accordingly."""
    _, device, dtype = attention_config

    batch_size = num_bs * multistep * ens_dim * num_grid
    self_attention_transformer.eval()

    tokens = torch.rand(batch_size, num_variables, emb_dim, device=device, dtype=dtype)

    permutation = torch.arange(
        num_variables - 1, -1, -1, device=device, dtype=torch.long
    )
    permuted_tokens = tokens[:, permutation, :]

    # Flatten the effective batch and variable axes for the attention block.
    output = self_attention_transformer(
        queries=tokens.flatten(0, 1), batch_size=batch_size, source=None
    )

    output_perm = self_attention_transformer(
        queries=permuted_tokens.flatten(0, 1), batch_size=batch_size, source=None
    )

    torch.testing.assert_close(
        output_perm.reshape(batch_size, num_variables, emb_dim),
        output.reshape(batch_size, num_variables, emb_dim)[:, permutation, :],
    )


def test_cross_attention_source_invariance(
    cross_attention_transformer: VariableTransformerBlock,
    num_bs: int,
    multistep: int,
    ens_dim: int,
    num_grid: int,
    num_variables: int,
    emb_dim: int,
    attention_config: tuple[str, torch.device, torch.dtype],
) -> None:
    """Verify that permuting source tokens leaves the cross-attention outputs unchanged."""
    _, device, dtype = attention_config

    batch_size = num_bs * multistep * ens_dim * num_grid
    cross_attention_transformer.eval()

    queries = torch.rand(batch_size, num_variables, emb_dim, device=device, dtype=dtype)
    source = torch.rand(batch_size, num_variables, emb_dim, device=device, dtype=dtype)

    permutation = torch.arange(
        num_variables - 1, -1, -1, device=device, dtype=torch.long
    )
    permuted_source = source[:, permutation, :]

    output = cross_attention_transformer(
        queries=queries.flatten(0, 1),
        batch_size=batch_size,
        source=source.flatten(0, 1),
    )

    output_permuted = cross_attention_transformer(
        queries=queries.flatten(0, 1),
        batch_size=batch_size,
        source=permuted_source.flatten(0, 1),
    )

    torch.testing.assert_close(
        output.reshape(batch_size, num_variables, emb_dim),
        output_permuted.reshape(batch_size, num_variables, emb_dim),
    )


def test_cross_attention_query_equivariance(
    cross_attention_transformer: VariableTransformerBlock,
    num_bs: int,
    multistep: int,
    ens_dim: int,
    num_grid: int,
    num_variables: int,
    emb_dim: int,
    attention_config: tuple[str, torch.device, torch.dtype],
) -> None:
    """Verify that permuting queries permutes the cross-attention outputs accordingly."""
    _, device, dtype = attention_config

    batch_size = num_bs * multistep * ens_dim * num_grid
    cross_attention_transformer.eval()

    queries = torch.rand(batch_size, num_variables, emb_dim, device=device, dtype=dtype)
    source = torch.rand(batch_size, num_variables, emb_dim, device=device, dtype=dtype)

    permutation = torch.arange(
        num_variables - 1, -1, -1, device=device, dtype=torch.long
    )
    permuted_query = queries[:, permutation, :]

    output = cross_attention_transformer(
        queries=queries.flatten(0, 1),
        batch_size=batch_size,
        source=source.flatten(0, 1),
    )

    output_permuted = cross_attention_transformer(
        queries=permuted_query.flatten(0, 1),
        batch_size=batch_size,
        source=source.flatten(0, 1),
    )

    torch.testing.assert_close(
        output.reshape(batch_size, num_variables, emb_dim)[:, permutation, :],
        output_permuted.reshape(batch_size, num_variables, emb_dim),
    )


def test_self_attention_batch_independence(
    self_attention_transformer: VariableTransformerBlock,
    num_bs: int,
    multistep: int,
    ens_dim: int,
    num_grid: int,
    num_variables: int,
    emb_dim: int,
    attention_config: tuple[str, torch.device, torch.dtype],
) -> None:
    """Verify that modifying one effective batch item does not affect other self-attention outputs."""
    _, device, dtype = attention_config

    batch_size = num_bs * multistep * ens_dim * num_grid
    self_attention_transformer.eval()

    tokens = torch.rand(batch_size, num_variables, emb_dim, device=device, dtype=dtype)

    modified_token = tokens.clone()
    modified_token[0] = torch.zeros_like(tokens[0])

    output = self_attention_transformer(
        queries=tokens.flatten(0, 1),
        batch_size=batch_size,
        source=None,
    )
    output_modified = self_attention_transformer(
        queries=modified_token.flatten(0, 1),
        batch_size=batch_size,
        source=None,
    )

    torch.testing.assert_close(
        output.reshape(batch_size, num_variables, emb_dim)[1:],
        output_modified.reshape(batch_size, num_variables, emb_dim)[1:],
    )


def test_cross_attention_batch_independence_source(
    cross_attention_transformer: VariableTransformerBlock,
    num_bs: int,
    multistep: int,
    ens_dim: int,
    num_grid: int,
    num_variables: int,
    emb_dim: int,
    attention_config: tuple[str, torch.device, torch.dtype],
) -> None:
    """Verify that modifying one source batch item does not affect other cross-attention outputs."""
    _, device, dtype = attention_config

    batch_size = num_bs * multistep * ens_dim * num_grid
    cross_attention_transformer.eval()

    queries = torch.rand(batch_size, num_variables, emb_dim, device=device, dtype=dtype)
    source = torch.rand(batch_size, num_variables, emb_dim, device=device, dtype=dtype)

    modified_source = source.clone()
    modified_source[0] = torch.zeros_like(source[0])

    output = cross_attention_transformer(
        queries=queries.flatten(0, 1),
        batch_size=batch_size,
        source=source.flatten(0, 1),
    )

    output_modified = cross_attention_transformer(
        queries=queries.flatten(0, 1),
        batch_size=batch_size,
        source=modified_source.flatten(0, 1),
    )

    torch.testing.assert_close(
        output.reshape(batch_size, num_variables, emb_dim)[1:],
        output_modified.reshape(batch_size, num_variables, emb_dim)[1:],
    )


@pytest.mark.parametrize(
    "transformer_kwargs, attention_kwargs, error_message",
    [
        [
            {"emb_dim": -16, "mlp_ratio": 2},
            {"embed_dim": 16, "num_heads": 4},
            "Embedding dimension must be a positive integer",
        ],
        [
            {"emb_dim": 16, "mlp_ratio": -2},
            {"embed_dim": 16, "num_heads": 4},
            "MLP expansion ratio must be a positive integer",
        ],
        [
            {"emb_dim": 16, "mlp_ratio": 2},
            {"embed_dim": 16, "num_heads": 4, "window_size": 4},
            "Sliding-window attention is not supported for variable-level attention",
        ],
        [
            {"emb_dim": 16, "mlp_ratio": 2},
            {"embed_dim": 16, "num_heads": 4, "is_causal": True},
            (
                "Causal attention is not supported for variable-level attention, "
                "as variable tokens do not follow an autoregressive ordering."
            ),
        ],
    ],
)
def test_variable_transformer_constructor_validation(
    transformer_kwargs: dict[str, Any],
    attention_kwargs: dict[str, Any],
    error_message: str,
    layer_kernels: DotDict,
) -> None:
    """Verify that invalid dimensions and unsupported attention settings are rejected."""
    attention_method = MultiHeadSelfAttention(
        layer_kernels=layer_kernels,
        attention_implementation="scaled_dot_product_attention",
        **attention_kwargs,
    )
    with pytest.raises(AssertionError, match=error_message):
        VariableTransformerBlock(
            attention_method=attention_method,
            **transformer_kwargs,
        )


@pytest.mark.parametrize(
    "attribute, value, error_message",
    [
        (
            "rotary",
            nn.Identity(),
            "Rotary positional embeddings are not supported",
        ),
        (
            "neighbourhood",
            nn.Identity(),
            "Neighbourhood attention is not supported",
        ),
        (
            "attention_implementation",
            "unsupported_backend",
            "Unsupported attention backend",
        ),
    ],
)
def test_unsupported_attention_configuration(
    self_attention: MultiHeadSelfAttention,
    emb_dim: int,
    mlp_ratio: int,
    monkeypatch: pytest.MonkeyPatch,
    attribute: str,
    value: nn.Module | str,
    error_message: str,
) -> None:
    """Verify that unsupported position-aware attention settings and backends are rejected."""
    monkeypatch.setattr(self_attention, attribute, value)

    with pytest.raises(AssertionError, match=error_message):
        VariableTransformerBlock(
            emb_dim=emb_dim,
            attention_method=self_attention,
            mlp_ratio=mlp_ratio,
        )


def test_attention_embedding_dimension_mismatch(
    self_attention: MultiHeadSelfAttention,
    emb_dim: int,
    mlp_ratio: int,
) -> None:
    """Verify that the block rejects an attention module with a different embedding dimension."""
    with pytest.raises(
        AssertionError,
        match="Attention input dimension must match",
    ):
        VariableTransformerBlock(
            emb_dim=emb_dim + 1,
            attention_method=self_attention,
            mlp_ratio=mlp_ratio,
        )
