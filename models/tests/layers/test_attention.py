# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import math
import sys
import types

import hypothesis.strategies as st
import psutil
import pytest
import torch
import torch.nn as nn
from hypothesis import given, settings

from anemoi.models.distributed.shapes import BipartiteGraphShardInfo, GraphShardInfo
from anemoi.models.layers.attention import (
    FlashAttentionWrapper,
    MultiHeadCrossAttention,
    MultiHeadSelfAttention,
    PointwiseMultiHeadCrossAttention,
    SDPAAttentionWrapper,
)
from anemoi.models.layers.utils import load_layer_kernels
from anemoi.models.triton.utils import is_triton_available


@pytest.fixture(scope="session")
def layer_kernels():
    return load_layer_kernels()


def test_pointwise_cross_attention_weights_sources_and_disables_dropout_in_eval(layer_kernels):
    attention = PointwiseMultiHeadCrossAttention(num_heads=1, embed_dim=2, layer_kernels=layer_kernels, dropout_p=1.0)
    with torch.no_grad():
        for linear in (attention.lin_q, attention.lin_k, attention.lin_v, attention.projection):
            linear.weight.copy_(torch.eye(2))
        attention.projection.bias.zero_()

    query = torch.tensor([[math.sqrt(2) * math.log(3), 0.0], [0.0, 0.0]])
    key = torch.eye(2).expand(2, -1, -1)
    value = torch.tensor([[[2.0, 0.0], [0.0, 4.0]], [[6.0, 0.0], [0.0, 8.0]]])

    torch.testing.assert_close(attention(query, key, value), torch.zeros(2, 2))
    attention.eval()
    # The first node has source weights (3/4, 1/4); the second has (1/2, 1/2).
    torch.testing.assert_close(attention(query, key, value), torch.tensor([[1.5, 1.0], [3.0, 4.0]]))


@given(
    num_heads=st.sampled_from([1, 2, 4, 8, 16]),
    embed_dim_multiplier=st.sampled_from([16, 32, 64]),
    dropout_p=st.floats(min_value=0.0, max_value=1.0),
    attention_module=st.sampled_from([MultiHeadSelfAttention, MultiHeadCrossAttention]),
    attention_implementation=st.sampled_from(["scaled_dot_product_attention"]),
)
def test_multi_head_self_attention_init(
    num_heads, embed_dim_multiplier, dropout_p, attention_module, attention_implementation, layer_kernels
):
    embed_dim = num_heads * embed_dim_multiplier

    mhsa = attention_module(
        num_heads,
        embed_dim,
        layer_kernels,
        qk_norm=True,
        dropout_p=dropout_p,
        attention_implementation=attention_implementation,
    )

    assert isinstance(mhsa, nn.Module)
    assert mhsa.num_heads == num_heads
    assert mhsa.head_dim == embed_dim // num_heads
    assert mhsa.lin_q.in_features == embed_dim
    assert mhsa.projection.out_features == embed_dim
    assert dropout_p == mhsa.dropout_p
    assert mhsa.q_norm.bias is None
    assert mhsa.k_norm.bias is None


@pytest.mark.parametrize("attention_module", [MultiHeadSelfAttention, MultiHeadCrossAttention])
def test_attention_raises_when_embed_dim_not_divisible_by_num_heads(attention_module, layer_kernels):
    with pytest.raises(ValueError, match="must be divisible by number of heads"):
        attention_module(
            num_heads=3,
            embed_dim=10,
            layer_kernels=layer_kernels,
            attention_implementation="scaled_dot_product_attention",
        )


requires_triton = pytest.mark.skipif(not is_triton_available(), reason="Triton and a GPU are needed")


@pytest.mark.parametrize(
    "attention_implementation,option",
    [
        pytest.param("triton_attention", {"dropout_p": 0.1}, marks=requires_triton),
    ],
)
@pytest.mark.parametrize("attention_module", [MultiHeadSelfAttention, MultiHeadCrossAttention])
def test_attention_rejects_unsupported_options_when_built(
    attention_module, attention_implementation, option, layer_kernels
):
    (name,) = option
    with pytest.raises(NotImplementedError, match=f"does not support: {name}"):
        attention_module(
            num_heads=4,
            embed_dim=64,
            layer_kernels=layer_kernels,
            attention_implementation=attention_implementation,
            **option,
        )


@pytest.mark.gpu
@given(
    batch_size=st.integers(min_value=1, max_value=64),
    num_heads=st.integers(min_value=1, max_value=20),
    embed_dim_multiplier=st.integers(min_value=1, max_value=10),
    dropout_p=st.floats(min_value=0.0, max_value=1.0),
)
@settings(deadline=None)
def test_multi_head_self_attention_forward_sdpa(batch_size, num_heads, embed_dim_multiplier, dropout_p, layer_kernels):
    embed_dim = num_heads * embed_dim_multiplier

    mhsa = MultiHeadSelfAttention(
        num_heads,
        embed_dim,
        layer_kernels,
        dropout_p=dropout_p,
        attention_implementation="scaled_dot_product_attention",
    )

    x = torch.randn(batch_size * 2, embed_dim)
    shard_info = GraphShardInfo(nodes=[2])
    output = mhsa.forward(x, shard_info, batch_size)

    assert output.shape == x.shape


@pytest.mark.gpu
@given(
    batch_size=st.integers(min_value=1, max_value=64),
    num_heads=st.integers(min_value=1, max_value=20),
    embed_dim_multiplier=st.integers(min_value=1, max_value=10),
    dropout_p=st.floats(min_value=0.0, max_value=1.0),
)
@settings(deadline=None)
def test_multi_head_self_attention_backward_sdpa(batch_size, num_heads, embed_dim_multiplier, dropout_p, layer_kernels):
    embed_dim = num_heads * embed_dim_multiplier

    mhsa = MultiHeadSelfAttention(
        num_heads,
        embed_dim,
        layer_kernels,
        dropout_p=dropout_p,
        attention_implementation="scaled_dot_product_attention",
    )

    x = torch.randn(batch_size * 2, embed_dim, requires_grad=True)
    shard_info = GraphShardInfo(nodes=[2])
    output = mhsa.forward(x, shard_info, batch_size)

    # Dummy loss
    loss = output.sum()
    loss.backward()

    assert x.grad is not None
    assert x.grad.shape == x.shape


@pytest.mark.gpu
@given(
    batch_size=st.integers(min_value=1, max_value=64),
    num_heads=st.integers(min_value=1, max_value=20),
    embed_dim_multiplier=st.integers(min_value=1, max_value=10),
    dropout_p=st.floats(min_value=0.0, max_value=1.0),
)
@settings(deadline=None)
def test_multi_head_cross_attention_forward_sdpa(batch_size, num_heads, embed_dim_multiplier, dropout_p):
    embed_dim = num_heads * embed_dim_multiplier

    layer_kernels = load_layer_kernels(kernel_config={})
    mhsa = MultiHeadCrossAttention(
        num_heads,
        embed_dim,
        layer_kernels,
        dropout_p=dropout_p,
        attention_implementation="scaled_dot_product_attention",
    )

    x = torch.randn(batch_size * 2, embed_dim)
    shard_info = BipartiteGraphShardInfo(src_nodes=[2], dst_nodes=[2])
    output = mhsa.forward((x, x), shard_info, batch_size)

    assert output.shape == x.shape


def test_sdpa_cross_attention_refuses_a_window_between_sequences_of_different_lengths(layer_kernels):
    attention = MultiHeadCrossAttention(
        num_heads=2,
        embed_dim=8,
        layer_kernels=layer_kernels,
        window_size=4,
        attention_implementation="scaled_dot_product_attention",
    )
    keys, queries = torch.randn(12, 8), torch.randn(6, 8)
    shard_info = BipartiteGraphShardInfo(src_nodes=[12], dst_nodes=[6])
    with pytest.raises(ValueError, match="needs queries and keys of the same length"):
        attention((keys, queries), shard_info, batch_size=1)


@requires_triton
def test_triton_cross_attention_between_sequences_of_different_lengths_matches_sdpa(layer_kernels):
    torch.manual_seed(0)
    layers = [
        MultiHeadCrossAttention(
            num_heads=4, embed_dim=128, layer_kernels=layer_kernels, attention_implementation=implementation
        ).cuda()
        for implementation in ("scaled_dot_product_attention", "triton_attention")
    ]
    layers[1].load_state_dict(layers[0].state_dict())
    keys, queries = torch.randn(2 * 500, 128, device="cuda"), torch.randn(2 * 130, 128, device="cuda")
    shard_info = BipartiteGraphShardInfo(src_nodes=[2 * 500], dst_nodes=[2 * 130])
    expected, got = (layer((keys, queries), shard_info, batch_size=2) for layer in layers)
    assert got.shape == (2 * 130, 128)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)


@requires_triton
def test_triton_cross_attention_refuses_a_window_between_sequences_of_different_lengths(layer_kernels):
    attention = MultiHeadCrossAttention(
        num_heads=2,
        embed_dim=32,
        layer_kernels=layer_kernels,
        window_size=4,
        attention_implementation="triton_attention",
    ).cuda()
    keys, queries = torch.randn(12, 32, device="cuda"), torch.randn(6, 32, device="cuda")
    shard_info = BipartiteGraphShardInfo(src_nodes=[12], dst_nodes=[6])
    with pytest.raises(ValueError, match="needs queries and keys of the same length"):
        attention((keys, queries), shard_info, batch_size=1)


def _flash_attn_available() -> bool:
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available()


requires_flash_attn = pytest.mark.skipif(not _flash_attn_available(), reason="flash-attn and a GPU are needed")


@requires_flash_attn
@pytest.mark.parametrize("window_size", [None, 8])
def test_flash_attention_matches_sdpa(window_size, layer_kernels):
    torch.manual_seed(0)
    layers = [
        MultiHeadSelfAttention(
            num_heads=4,
            embed_dim=256,
            layer_kernels=layer_kernels,
            window_size=window_size,
            attention_implementation=implementation,
        ).cuda()
        for implementation in ("scaled_dot_product_attention", "flash_attention")
    ]
    layers[1].load_state_dict(layers[0].state_dict())
    x = torch.randn(2 * 100, 256, device="cuda")
    shard_info = GraphShardInfo(nodes=[2 * 100])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected, got = (layer(x, shard_info, batch_size=2).float() for layer in layers)
    torch.testing.assert_close(got, expected, rtol=2e-2, atol=2e-2)


@requires_flash_attn
def test_flash_cross_attention_between_sequences_of_different_lengths_matches_sdpa(layer_kernels):
    torch.manual_seed(0)
    layers = [
        MultiHeadCrossAttention(
            num_heads=4, embed_dim=128, layer_kernels=layer_kernels, attention_implementation=implementation
        ).cuda()
        for implementation in ("scaled_dot_product_attention", "flash_attention")
    ]
    layers[1].load_state_dict(layers[0].state_dict())
    keys, queries = torch.randn(2 * 500, 128, device="cuda"), torch.randn(2 * 130, 128, device="cuda")
    shard_info = BipartiteGraphShardInfo(src_nodes=[2 * 500], dst_nodes=[2 * 130])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected, got = (layer((keys, queries), shard_info, batch_size=2).float() for layer in layers)
    assert got.shape == (2 * 130, 128)
    torch.testing.assert_close(got, expected, rtol=2e-2, atol=2e-2)


@requires_flash_attn
def test_flash_attention_rejects_unsupported_head_sizes_when_built(layer_kernels):
    with pytest.raises(ValueError, match="multiple of 8"):
        MultiHeadSelfAttention(
            num_heads=2, embed_dim=24, layer_kernels=layer_kernels, attention_implementation="flash_attention"
        )


def test_sdpa_sliding_window_mask_marks_the_keys_within_the_window():
    mask = SDPAAttentionWrapper.create_sliding_window_mask(6, 6, window_size=2)
    expected = torch.tensor([[abs(i - j) <= 2 for j in range(6)] for i in range(6)])
    assert torch.equal(mask, expected)


@pytest.mark.parametrize("window_size", [0, 4])
def test_sdpa_sliding_window_matches_a_mask_over_all_pairs_when_the_length_changes(window_size):
    torch.manual_seed(0)
    wrapper = SDPAAttentionWrapper()
    # A window of 0 stays on the short path. A window of 4 splits sequences longer than 16 into blocks;
    # 17 and 18 have the same number of them.
    for length in (10, 16, 17, 18, 20, 5):
        query, key, value = torch.randn(3, 2, 3, length, 8, dtype=torch.float64, requires_grad=True)
        mask = SDPAAttentionWrapper.create_sliding_window_mask(length, length, window_size)
        expected = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        got = wrapper(query, key, value, batch_size=2, window_size=window_size)
        torch.testing.assert_close(got, expected)
        weights = torch.randn_like(expected)
        got_grads = torch.autograd.grad((got * weights).sum(), (query, key, value))
        expected_grads = torch.autograd.grad((expected * weights).sum(), (query, key, value))
        for got_grad, expected_grad in zip(got_grads, expected_grads):
            torch.testing.assert_close(got_grad, expected_grad)


def _fake_flash_attn(version: int) -> types.ModuleType:
    """A stand-in flash-attn module whose function remembers the options it was called with."""
    module = types.ModuleType(f"fake_flash_attn_{version}")

    def flash_attn_func(query, key, value, **options):
        module.options = options
        out = torch.zeros_like(query)
        return (out, None) if version == 4 else out

    module.flash_attn_func = flash_attn_func
    return module


@pytest.fixture
def install_flash_attn(monkeypatch):
    """Makes fake flash-attn modules of the given versions importable and hides the other versions."""

    def install(*versions: int) -> dict[int, types.ModuleType]:
        modules = {}
        for version, name in FlashAttentionWrapper.VERSIONS:
            modules[version] = _fake_flash_attn(version) if version in versions else None
            monkeypatch.setitem(sys.modules, name, modules[version])
        return modules

    return install


@pytest.mark.parametrize(("installed", "expected"), [((2, 3, 4), 4), ((2, 3), 3), ((2,), 2)])
def test_flash_attention_uses_the_newest_installed_version(install_flash_attn, installed, expected):
    install_flash_attn(*installed)
    assert FlashAttentionWrapper().version == expected


def test_flash_attention_names_every_version_when_none_is_installed(install_flash_attn):
    install_flash_attn()
    with pytest.raises(ImportError, match="needs flash-attn 4, 3 or 2") as error:
        FlashAttentionWrapper()
    for name in ("flash_attn.cute", "flash_attn_interface", "flash_attn"):
        assert f"({name})" in str(error.value)


@pytest.mark.parametrize("version", [2, 3, 4])
def test_flash_attention_rejects_dropout_when_built(install_flash_attn, version, layer_kernels):
    install_flash_attn(version)
    with pytest.raises(NotImplementedError, match=f"flash-attn {version} does not support: dropout_p"):
        MultiHeadSelfAttention(
            num_heads=2,
            embed_dim=32,
            layer_kernels=layer_kernels,
            dropout_p=0.1,
            attention_implementation="flash_attention",
        )


@pytest.mark.parametrize("version", [2, 3, 4])
def test_flash_attention_passes_the_window_to_every_version(install_flash_attn, version):
    module = install_flash_attn(version)[version]
    query = torch.randn(1, 2, 8, 16, dtype=torch.bfloat16)
    out = FlashAttentionWrapper()(query, query, query, batch_size=1, window_size=4)
    assert out.shape == query.shape
    assert module.options == {"causal": False, "window_size": (4, 4)}


@pytest.mark.gpu
@given(
    batch_size=st.integers(min_value=1, max_value=64),
    num_heads=st.integers(min_value=1, max_value=20),
    embed_dim_multiplier=st.integers(min_value=1, max_value=10),
    dropout_p=st.floats(min_value=0.0, max_value=1.0),
)
@settings(deadline=None)
def test_multi_head_cross_attention_backward_sdpa(batch_size, num_heads, embed_dim_multiplier, dropout_p):
    embed_dim = num_heads * embed_dim_multiplier

    layer_kernels = load_layer_kernels(kernel_config={})
    mhsa = MultiHeadCrossAttention(
        num_heads,
        embed_dim,
        layer_kernels,
        dropout_p=dropout_p,
        attention_implementation="scaled_dot_product_attention",
    )

    x = torch.randn(batch_size * 2, embed_dim, requires_grad=True)
    shard_info = BipartiteGraphShardInfo(src_nodes=[2], dst_nodes=[2])
    output = mhsa.forward((x, x), shard_info, batch_size)

    # Dummy loss
    loss = output.sum()
    loss.backward()

    assert x.grad is not None
    assert x.grad.shape == x.shape


@pytest.fixture
def default_device():
    """The GPU if there is one, as torch's default device while the test runs."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.device(device):
        yield device


def test_multi_head_self_attention_forward_sdpa_sliding_window(layer_kernels, default_device):
    """Test that SDPA with window_size produces valid output and attends only within the window."""
    num_heads = 4
    embed_dim = 32
    batch_size = 1
    grid = 16
    window_size = 4

    device = default_device

    mhsa = MultiHeadSelfAttention(
        num_heads,
        embed_dim,
        layer_kernels,
        attention_implementation="scaled_dot_product_attention",
        window_size=window_size,
    )

    x = torch.randn(batch_size * grid, embed_dim, device=device)
    shard_info = GraphShardInfo(nodes=[grid])
    output = mhsa.forward(x, shard_info, batch_size)
    if device == "cuda":
        peak_alloc_memory_after_sliding_window_mb = torch.cuda.max_memory_allocated() / (1024**2)
    else:
        peak_alloc_memory_after_sliding_window_mb = psutil.Process().memory_info().rss / (1024**2)  # RSS size in MB
    print(f"Peak memory allocated during sliding window attention: {peak_alloc_memory_after_sliding_window_mb:.2f} MB")

    # Output shape must match input shape
    assert output.shape == x.shape

    # Compare against global attention (no window) to verify the window changes the result
    mhsa_global = MultiHeadSelfAttention(
        num_heads,
        embed_dim,
        layer_kernels,
        attention_implementation="scaled_dot_product_attention",
        window_size=None,
    )
    # Copy weights so the only difference is the window mask
    mhsa_global.load_state_dict(mhsa.state_dict())
    output_global = mhsa_global.forward(x, shard_info, batch_size)

    if device == "cuda":
        peak_alloc_memory_after_global_mb = torch.cuda.max_memory_allocated() / (1024**2)
    else:
        peak_alloc_memory_after_global_mb = psutil.Process().memory_info().rss / (1024**2)  # RSS size in MB
    print(f"Peak memory allocated during global attention: {peak_alloc_memory_after_global_mb:.2f} MB")

    # With a small window on a 16-token sequence, outputs should differ
    assert not torch.allclose(output, output_global, atol=1e-5), (
        "Sliding window output should differ from global attention output"
    )

    # Memory usage using sliding window should not be greater then using global attention
    assert peak_alloc_memory_after_sliding_window_mb <= peak_alloc_memory_after_global_mb, (
        "Sliding window attention should not use more memory than global attention"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The fused attention kernels need a GPU.")
def test_sdpa_wrapper_runs_one_head_with_any_head_stride() -> None:
    """One head per rank leaves the head axis with stride 1, which the fused kernel rejects unless the wrapper fixes it."""

    def heads(seq: int, head_stride: int) -> torch.Tensor:
        base = torch.randn(1, 1, seq, 4, device="cuda")
        return base.as_strided((1, 1, seq, 4), (seq * 4, head_stride, 4, 1)).requires_grad_()

    torch.manual_seed(0)
    query, key, value = heads(7, 1), heads(5, 1), heads(5, 1)
    wrapper = SDPAAttentionWrapper()

    out = wrapper(query, key, value, batch_size=1)
    out.sum().backward()

    # Fresh tensors have the usual strides.
    expected = torch.nn.functional.scaled_dot_product_attention(
        *(torch.empty(t.shape, device="cuda").copy_(t.detach()) for t in (query, key, value)),
    )
    torch.testing.assert_close(out.detach(), expected)
    assert query.grad is not None
