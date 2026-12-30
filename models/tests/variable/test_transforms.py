# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from typing import Any

import pytest
import torch
from torch import nn
from torch import Tensor

import anemoi.models.variable.transforms as transforms_module
from anemoi.models.triton.utils import is_triton_available
from anemoi.models.variable.aggregators import PerceiverAggregator
from anemoi.models.variable.aggregators import PerceiverDisAggregator
from anemoi.models.variable.contextualizer import HierarchicalContextualizer
from anemoi.models.variable.strategy import BaseStrategy
from anemoi.models.variable.strategy import GlobalStrategy
from anemoi.models.variable.strategy import GroupWiseStrategy
from anemoi.models.variable.tokenizer import AdditiveFusion
from anemoi.models.variable.tokenizer import BaseContinuousTokenizer
from anemoi.models.variable.tokenizer import BaseFusion
from anemoi.models.variable.tokenizer import CategoricalTokenizer
from anemoi.models.variable.tokenizer import ConcatFusion
from anemoi.models.variable.tokenizer import MLPFusion
from anemoi.models.variable.tokenizer import PhysicalTokenizer
from anemoi.models.variable.tokenizer import TemporalTokenizer
from anemoi.models.variable.tokenizer import VerticalTokenizer
from anemoi.models.variable.transforms import BaseTransform
from anemoi.models.variable.transforms import DefaultInputTransform
from anemoi.models.variable.transforms import DefaultOutputTransform
from anemoi.models.variable.transforms import VariableAgnosticInputTransform
from anemoi.models.variable.transforms import VariableAgnosticOutputTransform
from anemoi.models.variable.variable_vocabular import VariableVocabulary
from anemoi.utils.config import DotDict

EMB_DIM = 32
OUTPUT_DIM = 64
NUM_HEADS = 4
NUM_NODE_ATTRIBUTES = 12  # Four coordinate features and eight trainable features.
DEFAULT_VARIABLES = ("2t", "cos_latitude", "t_850", "tp")
BACKENDS = ("sdpa_cpu", "sdpa_cuda", "flash_attention", "triton_attention")
FUSIONS = (AdditiveFusion, MLPFusion, ConcatFusion)
FUSION_IDS = ("additive", "mlp", "concat")
STRATEGIES = ("group_wise", "group_wise_by_parameter", "global")

AttentionConfig = tuple[str, torch.device, torch.dtype]
InputShape = tuple[int, int, int, int]
ParameterGradients = dict[str, Tensor | None]


# Fixtures default to a single CPU configuration. Individual tests opt into
# additional combinations with indirect parametrization.


@pytest.fixture
def strategy(request: pytest.FixtureRequest) -> BaseStrategy:
    """Provide a fresh grouping strategy for the selected test case."""
    strategy_name = getattr(request, "param", "group_wise")

    if strategy_name == "global":
        return GlobalStrategy()

    assert strategy_name in ("group_wise", "group_wise_by_parameter")
    return GroupWiseStrategy(
        group_pressure_by_parameter=strategy_name == "group_wise_by_parameter",
    )


@pytest.fixture
def layer_kernels() -> DotDict:
    """Provide the linear-layer constructor used by attention modules."""
    return DotDict({"Linear": nn.Linear})


@pytest.fixture
def attention_config(request: pytest.FixtureRequest) -> AttentionConfig:
    """Select CPU FP32 or an explicitly requested CUDA backend."""
    configuration = getattr(request, "param", "sdpa_cpu")

    if configuration == "sdpa_cpu":
        return "scaled_dot_product_attention", torch.device("cpu"), torch.float32

    assert configuration in ("sdpa_cuda", "flash_attention", "triton_attention")
    if not torch.cuda.is_available():
        pytest.skip(f"{configuration} requires CUDA")

    device = torch.device("cuda")

    if configuration == "sdpa_cuda":
        return "scaled_dot_product_attention", device, torch.float32

    if not torch.cuda.is_bf16_supported():
        pytest.skip(f"{configuration} requires BF16 support")
    if configuration == "triton_attention" and not is_triton_available():
        pytest.skip("Triton attention is not available")

    # Preserve the project's existing Flash Attention availability contract.
    # Do not silently hide a backend initialization error.
    return configuration, device, torch.bfloat16


@pytest.fixture
def contextualizer(
    layer_kernels: DotDict,
    attention_config: AttentionConfig,
) -> HierarchicalContextualizer:
    """Provide the selected variable-level contextualizer."""
    backend, _, _ = attention_config
    return HierarchicalContextualizer(
        input_dim=EMB_DIM,
        output_dim=EMB_DIM,
        num_heads=NUM_HEADS,
        layer_kernels=layer_kernels,
        attention_implementation=backend,
    )


@pytest.fixture
def aggregator(
    layer_kernels: DotDict,
    attention_config: AttentionConfig,
) -> PerceiverAggregator:
    """Provide a fixed-width Perceiver aggregator."""
    backend, _, _ = attention_config
    return PerceiverAggregator(
        input_dim=EMB_DIM,
        output_dim=OUTPUT_DIM,
        num_heads=NUM_HEADS,
        layer_kernels=layer_kernels,
        attention_implementation=backend,
    )


@pytest.fixture
def categorical_tokenizer(
    vocabulary: VariableVocabulary,
) -> CategoricalTokenizer:
    """Provide the categorical metadata tokenizer."""
    return CategoricalTokenizer(vocabulary=vocabulary, emb_dim=EMB_DIM)


@pytest.fixture
def temporal_tokenizer(vocabulary: VariableVocabulary) -> TemporalTokenizer:
    """Provide the temporal metadata tokenizer."""
    return TemporalTokenizer(emb_dim=EMB_DIM, vocabulary=vocabulary)


@pytest.fixture
def vertical_tokenizer(vocabulary: VariableVocabulary) -> VerticalTokenizer:
    """Provide the vertical-coordinate metadata tokenizer."""
    return VerticalTokenizer(emb_dim=EMB_DIM, vocabulary=vocabulary)


@pytest.fixture
def metadata_fusion(request: pytest.FixtureRequest) -> BaseFusion:
    """Fuse categorical, vertical and temporal embeddings."""
    fusion_cls = getattr(request, "param", AdditiveFusion)
    if fusion_cls is AdditiveFusion:
        return AdditiveFusion()
    return fusion_cls(emb_dim=EMB_DIM, num_components=3)


@pytest.fixture
def token_fusion(request: pytest.FixtureRequest) -> BaseFusion:
    """Fuse the metadata and physical-value embeddings."""
    fusion_cls = getattr(request, "param", AdditiveFusion)
    if fusion_cls is AdditiveFusion:
        return AdditiveFusion()
    return fusion_cls(emb_dim=EMB_DIM, num_components=2)


@pytest.fixture
def tokenizer(
    vocabulary: VariableVocabulary,
    categorical_tokenizer: CategoricalTokenizer,
    temporal_tokenizer: BaseContinuousTokenizer,
    vertical_tokenizer: BaseContinuousTokenizer,
    metadata_fusion: BaseFusion,
    token_fusion: BaseFusion,
) -> PhysicalTokenizer:
    """Provide the physical tokenizer with the selected fusion mechanisms."""
    return PhysicalTokenizer(
        vocabulary=vocabulary,
        emb_dim=EMB_DIM,
        categorical_tokenizer=categorical_tokenizer,
        vertical_tokenizer=vertical_tokenizer,
        temporal_tokenizer=temporal_tokenizer,
        metadata_fusion=metadata_fusion,
        token_fusion=token_fusion,
    )


@pytest.fixture
def input_transform(
    vocabulary: VariableVocabulary,
    tokenizer: PhysicalTokenizer,
    strategy: BaseStrategy,
    contextualizer: HierarchicalContextualizer,
    aggregator: PerceiverAggregator,
    attention_config: AttentionConfig,
) -> VariableAgnosticInputTransform:
    """Build a fresh input transform using the actual model components."""
    _, device, dtype = attention_config
    return VariableAgnosticInputTransform(
        variable_vocabulary=vocabulary,
        tokenizer=tokenizer,
        grouping_strategy=strategy,
        contextualizer=contextualizer,
        aggregator=aggregator,
        variable_dropout=False,
        num_chunks=1,
        activation_checkpointing=False,
    ).to(device=device, dtype=dtype)


@pytest.fixture
def transform_variables() -> list[str]:
    """Provide the variable names used in the physical input tensor."""
    return list(DEFAULT_VARIABLES)


@pytest.fixture
def tensor_input_dimension() -> InputShape:
    """Exercise non-singleton batch, time and ensemble dimensions."""
    return 2, 2, 3, 10


@pytest.fixture
def physical_input(
    transform_variables: list[str],
    tensor_input_dimension: InputShape,
    attention_config: AttentionConfig,
) -> Tensor:
    """Provide physical values with dimensions (B, T, E, G, V)."""
    _, device, dtype = attention_config
    return torch.rand(
        *tensor_input_dimension,
        len(transform_variables),
        device=device,
        dtype=dtype,
    )


@pytest.fixture
def node_attributes_data(
    attention_config: AttentionConfig,
    tensor_input_dimension: InputShape,
) -> Tensor:
    """Provide synthetic node features in flattened (B E G, A) order."""
    _, device, dtype = attention_config
    B, _, E, G = tensor_input_dimension
    return torch.rand(B * E * G, NUM_NODE_ATTRIBUTES, device=device, dtype=dtype)


# Helpers used by the integration tests.


def _assert_output_contract(output: Tensor, x: Tensor, node_attributes: Tensor) -> None:
    """Check the complete encoder input shape, dtype, device and finiteness."""
    B, T, E, G, _ = x.shape
    assert output.shape == (B * E * G, T * OUTPUT_DIM + node_attributes.shape[-1])
    assert output.device == x.device
    assert output.dtype == x.dtype
    assert torch.isfinite(output).all()


def _forward(
    transform: VariableAgnosticInputTransform,
    x: Tensor,
    node_attributes: Tensor,
    variables: list[str],
) -> Tensor:
    """Invoke the transform with its public forward contract."""
    return transform(x=x, node_attributes_data=node_attributes, variables=variables)


def _assert_module_gradients(module: nn.Module) -> None:
    """Check every trainable parameter and require a nonzero module gradient."""
    gradients = []
    for name, parameter in module.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, f"Missing gradient for {name}"
            assert (
                parameter.grad.shape == parameter.shape
            ), f"Wrong gradient shape for {name}"
            assert torch.isfinite(
                parameter.grad
            ).all(), f"Non-finite gradient for {name}"
            gradients.append(parameter.grad)

    if gradients:
        assert any(
            torch.count_nonzero(grad).item() for grad in gradients
        ), "All trainable parameter gradients are zero."


def _forward_backward(
    transform: VariableAgnosticInputTransform,
    x: Tensor,
    node_attributes: Tensor,
    variables: list[str],
) -> tuple[Tensor, Tensor, ParameterGradients]:
    """Capture a forward output and independent input and parameter gradients."""
    transform.zero_grad(set_to_none=True)
    x = x.detach().clone().requires_grad_(True)

    output = _forward(transform, x, node_attributes, variables)
    # Exclude directly appended static attributes from the physical-feature loss.
    output[:, : -node_attributes.shape[-1]].float().square().mean().backward()

    assert x.grad is not None
    assert x.grad.shape == x.shape
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad).item() > 0
    gradients = {
        name: parameter.grad.detach().clone() if parameter.grad is not None else None
        for name, parameter in transform.named_parameters()
        if parameter.requires_grad
    }
    return output.detach(), x.grad.detach().clone(), gradients


def _assert_close(actual: Tensor, expected: Tensor, *, gradient: bool = False) -> None:
    """Compare equivalent computations with precision-aware tolerances."""
    assert torch.isfinite(actual).all()
    assert torch.isfinite(expected).all()

    if expected.dtype == torch.bfloat16:
        # Chunking can alter the order of BF16 parameter-gradient accumulation.
        # Scale the absolute gradient tolerance to the reference magnitude;
        # do not use a large fixed tolerance that masks small gradients.
        if gradient:
            scale = expected.detach().abs().max().float().item()
            torch.testing.assert_close(
                actual, expected, rtol=3e-2, atol=max(1e-8, 0.02 * scale)
            )
        else:
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=5e-3)
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-6)


def _assert_backward_equivalence(
    actual: tuple[Tensor, Tensor, ParameterGradients],
    expected: tuple[Tensor, Tensor, ParameterGradients],
) -> None:
    """Compare outputs, input gradients and all parameter gradients."""
    actual_output, actual_input_grad, actual_grads = actual
    expected_output, expected_input_grad, expected_grads = expected

    _assert_close(actual_output, expected_output)
    _assert_close(actual_input_grad, expected_input_grad, gradient=True)

    assert actual_grads.keys() == expected_grads.keys()
    for name in expected_grads:
        actual_grad = actual_grads[name]
        expected_grad = expected_grads[name]
        if expected_grad is None:
            assert actual_grad is None, f"Unexpected gradient for {name}"
        else:
            assert actual_grad is not None, f"Missing gradient for {name}"
            _assert_close(actual_grad, expected_grad, gradient=True)


# Variable-agnostic transform: constructor and forward contracts.


@pytest.mark.parametrize(
    "invalid_case, exception, error_message",
    [
        pytest.param(
            "tokenizer_dimension",
            ValueError,
            "Tokenizer and contextualizer dimensions must match",
            id="tokenizer-dimension-mismatch",
        ),
        pytest.param(
            "aggregator_dimension",
            ValueError,
            "Contextualizer and aggregator dimensions must match",
            id="aggregator-dimension-mismatch",
        ),
        pytest.param(
            "zero_chunks",
            AssertionError,
            "num_chunks must be a positive integer",
            id="zero-chunks",
        ),
        pytest.param(
            "boolean_chunks",
            AssertionError,
            "num_chunks must be a positive integer",
            id="boolean-chunks",
        ),
        pytest.param(
            "float_chunks",
            AssertionError,
            "num_chunks must be a positive integer",
            id="non-integer-chunks",
        ),
        pytest.param(
            "invalid_checkpointing",
            AssertionError,
            "activation_checkpointing must be a boolean",
            id="non-boolean-checkpointing",
        ),
        pytest.param(
            "invalid_dropout",
            AssertionError,
            "variable_dropout must be a boolean",
            id="invalid-dropout",
        ),
        pytest.param(
            "enabled_dropout",
            NotImplementedError,
            "Variable dropout is not implemented",
            id="unimplemented-dropout",
        ),
    ],
)
def test_variable_agnostic_input_transform_validate_constructor(
    vocabulary: VariableVocabulary,
    tokenizer: PhysicalTokenizer,
    strategy: BaseStrategy,
    contextualizer: HierarchicalContextualizer,
    aggregator: PerceiverAggregator,
    layer_kernels: DotDict,
    invalid_case: str,
    exception: type[Exception],
    error_message: str | None,
) -> None:
    """Reject incompatible component dimensions and invalid configuration values."""
    kwargs: dict[str, Any] = {
        "variable_vocabulary": vocabulary,
        "tokenizer": tokenizer,
        "grouping_strategy": strategy,
        "contextualizer": contextualizer,
        "aggregator": aggregator,
        "num_chunks": 1,
        "activation_checkpointing": False,
    }

    if invalid_case == "tokenizer_dimension":
        kwargs["contextualizer"] = HierarchicalContextualizer(
            input_dim=16,
            output_dim=16,
            num_heads=NUM_HEADS,
            layer_kernels=layer_kernels,
        )
    elif invalid_case == "aggregator_dimension":
        kwargs["aggregator"] = PerceiverAggregator(
            input_dim=16,
            output_dim=OUTPUT_DIM,
            num_heads=NUM_HEADS,
            layer_kernels=layer_kernels,
        )
    elif invalid_case == "zero_chunks":
        kwargs["num_chunks"] = 0
    elif invalid_case == "boolean_chunks":
        kwargs["num_chunks"] = True
    elif invalid_case == "float_chunks":
        kwargs["num_chunks"] = 1.5
    elif invalid_case == "invalid_checkpointing":
        kwargs["activation_checkpointing"] = "True"
    elif invalid_case == "invalid_dropout":
        kwargs["variable_dropout"] = "False"
    elif invalid_case == "enabled_dropout":
        kwargs["variable_dropout"] = True

    with pytest.raises(exception, match=error_message):
        VariableAgnosticInputTransform(**kwargs)


def test_variable_agnostic_input_transform_validate_forward(
    input_transform: VariableAgnosticInputTransform,
    physical_input: Tensor,
    node_attributes_data: Tensor,
    transform_variables: list[str],
) -> None:
    """Reject more chunks than local grid points before performing tokenization."""
    input_transform.num_chunks = physical_input.shape[3] + 1
    with pytest.raises(
        AssertionError, match="The number of chunks must not exceed the local grid size"
    ):
        _forward(
            input_transform, physical_input, node_attributes_data, transform_variables
        )


@pytest.mark.parametrize(
    "invalid_case, error_message",
    [
        ("input_rank", "Expected physical input shaped"),
        ("empty_grid", "Batch, time, ensemble and grid dimensions must be positive"),
        ("empty_variables", "At least one input variable is required"),
        ("variable_count", "Expected 4 input variables, got 1"),
        ("attribute_rank", "Expected node attributes shaped"),
        ("attribute_rows", "node attribute rows"),
        ("attribute_device", "must be on the same device"),
    ],
)
def test_variable_agnostic_input_transform_reject_invalid_inputs(
    input_transform: VariableAgnosticInputTransform,
    physical_input: Tensor,
    node_attributes_data: Tensor,
    transform_variables: list[str],
    invalid_case: str,
    error_message: str,
) -> None:
    """Reject malformed or misaligned inputs before expensive tokenization."""
    if invalid_case == "input_rank":
        physical_input = physical_input.unsqueeze(0)
    elif invalid_case == "empty_grid":
        physical_input = physical_input[:, :, :, :0, :]
    elif invalid_case == "empty_variables":
        transform_variables = []
    elif invalid_case == "variable_count":
        physical_input = physical_input[..., :1]
    elif invalid_case == "attribute_rank":
        node_attributes_data = node_attributes_data.unsqueeze(0)
    elif invalid_case == "attribute_rows":
        node_attributes_data = node_attributes_data[:-1]
    elif invalid_case == "attribute_device":
        node_attributes_data = torch.empty_like(node_attributes_data, device="meta")

    with pytest.raises(AssertionError, match=error_message):
        _forward(
            input_transform, physical_input, node_attributes_data, transform_variables
        )


@pytest.mark.parametrize(
    "attention_config, transform_variables",
    [
        pytest.param("sdpa_cpu", list(DEFAULT_VARIABLES), id="sdpa-cpu-full"),
        pytest.param("sdpa_cpu", ["cos_latitude", "t_850", "tp"], id="sdpa-cpu-subset"),
        pytest.param("sdpa_cpu", ["t_850"], id="sdpa-cpu-singleton"),
        pytest.param("sdpa_cuda", list(DEFAULT_VARIABLES), id="sdpa-cuda"),
        pytest.param("flash_attention", list(DEFAULT_VARIABLES), id="flash-bf16"),
        pytest.param("triton_attention", list(DEFAULT_VARIABLES), id="triton-bf16"),
    ],
    indirect=["attention_config"],
)
def test_variable_agnostic_input_transform_output_shape(
    input_transform: VariableAgnosticInputTransform,
    physical_input: Tensor,
    node_attributes_data: Tensor,
    transform_variables: list[str],
    attention_config: AttentionConfig,
) -> None:
    """Check a fixed-width encoder input across variable sets and supported backends."""
    input_transform.eval()

    assert input_transform.output_dim == OUTPUT_DIM
    assert input_transform.input_dim is None
    assert input_transform.num_chunks == 1
    assert input_transform.activation_checkpointing is False
    with torch.no_grad():
        output = _forward(
            input_transform, physical_input, node_attributes_data, transform_variables
        )
    _assert_output_contract(output, physical_input, node_attributes_data)


@pytest.mark.parametrize("metadata_fusion", FUSIONS, ids=FUSION_IDS, indirect=True)
@pytest.mark.parametrize("token_fusion", FUSIONS, ids=FUSION_IDS, indirect=True)
def test_variable_agnostic_input_transform_fusion_compatibility(
    input_transform: VariableAgnosticInputTransform,
    metadata_fusion: BaseFusion,
    token_fusion: BaseFusion,
    physical_input: Tensor,
    node_attributes_data: Tensor,
    transform_variables: list[str],
) -> None:
    """Verify all nine fusion pairs and their trainable gradient paths on CPU."""
    input_transform.train()
    output = _forward(
        input_transform, physical_input, node_attributes_data, transform_variables
    )
    _assert_output_contract(output, physical_input, node_attributes_data)
    output[:, : -node_attributes_data.shape[-1]].square().mean().backward()

    _assert_module_gradients(metadata_fusion)
    _assert_module_gradients(token_fusion)


@pytest.mark.parametrize("attention_config", BACKENDS, indirect=True)
def test_variable_agnostic_input_transform_gradient_propagation(
    input_transform: VariableAgnosticInputTransform,
    physical_input: Tensor,
    node_attributes_data: Tensor,
    transform_variables: list[str],
    attention_config: AttentionConfig,
) -> None:
    """Verify gradient propagation through the physical inputs and every VA stage."""
    input_transform.train()
    _forward_backward(
        input_transform, physical_input, node_attributes_data, transform_variables
    )

    _assert_module_gradients(input_transform.tokenizer)
    _assert_module_gradients(input_transform.contextualizer)
    _assert_module_gradients(input_transform.aggregator)


# Execution modes: compare the actual forward and backward computations.


@pytest.mark.parametrize(
    "attention_config, num_chunks",
    [
        pytest.param("sdpa_cpu", 2, id="even-chunks"),
        pytest.param("sdpa_cpu", 3, id="uneven-chunks"),
        pytest.param("sdpa_cpu", 10, id="singleton-chunks"),
        pytest.param("sdpa_cuda", 3, id="sdpa-cuda"),
        pytest.param("flash_attention", 3, id="flash-bf16"),
        pytest.param("triton_attention", 3, id="triton-bf16"),
    ],
    indirect=["attention_config"],
)
def test_variable_agnostic_input_transform_chunking_equivalence(
    input_transform: VariableAgnosticInputTransform,
    physical_input: Tensor,
    node_attributes_data: Tensor,
    transform_variables: list[str],
    attention_config: AttentionConfig,
    num_chunks: int,
) -> None:
    """Verify chunk boundaries, forward equivalence and gradient equivalence."""
    input_transform.train()
    input_transform.activation_checkpointing = False
    reference = _forward_backward(
        input_transform,
        physical_input,
        node_attributes_data,
        transform_variables,
    )

    input_transform.num_chunks = num_chunks
    observed_chunk_sizes: list[int] = []

    def record_chunk_size(
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        """Record the grid length supplied to the tokenizer."""
        observed_chunk_sizes.append(kwargs["x"].shape[3])

    hook = input_transform.tokenizer.register_forward_pre_hook(
        record_chunk_size, with_kwargs=True
    )
    try:
        actual = _forward_backward(
            input_transform,
            physical_input,
            node_attributes_data,
            transform_variables,
        )
    finally:
        hook.remove()

    grid_size = physical_input.shape[3]
    quotient, remainder = divmod(grid_size, num_chunks)
    expected_sizes = [quotient + int(i < remainder) for i in range(num_chunks)]
    assert observed_chunk_sizes == expected_sizes
    _assert_backward_equivalence(actual, reference)


@pytest.mark.parametrize(
    "attention_config, num_chunks",
    [
        pytest.param("sdpa_cpu", 1, id="cpu-unchunked"),
        pytest.param("sdpa_cpu", 3, id="cpu-chunked"),
        pytest.param("sdpa_cuda", 3, id="sdpa-cuda"),
        pytest.param("flash_attention", 3, id="flash-bf16"),
        pytest.param("triton_attention", 3, id="triton-bf16"),
    ],
    indirect=["attention_config"],
)
def test_variable_agnostic_input_transform_checkpointing_equivalence(
    input_transform: VariableAgnosticInputTransform,
    physical_input: Tensor,
    node_attributes_data: Tensor,
    transform_variables: list[str],
    attention_config: AttentionConfig,
    num_chunks: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify checkpoint dispatch, forward/backward equivalence and evaluation bypass."""
    input_transform.train()
    input_transform.num_chunks = num_chunks
    checkpoint_calls: list[bool | None] = []
    original_checkpoint = transforms_module.checkpoint

    def track_checkpoint(*args: Any, **kwargs: Any) -> Tensor:
        """Record non-reentrant checkpoint dispatch while preserving execution."""
        checkpoint_calls.append(kwargs.get("use_reentrant"))
        return original_checkpoint(*args, **kwargs)

    # Spy on the real checkpoint function without replacing its behaviour.
    monkeypatch.setattr(transforms_module, "checkpoint", track_checkpoint)

    input_transform.activation_checkpointing = False
    reference = _forward_backward(
        input_transform,
        physical_input,
        node_attributes_data,
        transform_variables,
    )
    assert not checkpoint_calls

    input_transform.activation_checkpointing = True
    actual = _forward_backward(
        input_transform,
        physical_input,
        node_attributes_data,
        transform_variables,
    )

    assert checkpoint_calls == [False] * num_chunks
    _assert_backward_equivalence(actual, reference)

    checkpoint_calls.clear()
    with torch.no_grad():
        no_grad_training_output = _forward(
            input_transform, physical_input, node_attributes_data, transform_variables
        )
    assert not checkpoint_calls
    _assert_close(no_grad_training_output, actual[0])

    input_transform.eval()
    with torch.no_grad():
        output_enabled = _forward(
            input_transform,
            physical_input,
            node_attributes_data,
            transform_variables,
        )
        input_transform.activation_checkpointing = False
        output_disabled = _forward(
            input_transform,
            physical_input,
            node_attributes_data,
            transform_variables,
        )

    assert not checkpoint_calls
    _assert_close(output_enabled, output_disabled)


def test_variable_agnostic_input_transform_checkpointing_without_input_gradients(
    input_transform: VariableAgnosticInputTransform,
    physical_input: Tensor,
    node_attributes_data: Tensor,
    transform_variables: list[str],
) -> None:
    """Preserve parameter gradients when raw training data does not require gradients."""
    input_transform.train()
    input_transform.activation_checkpointing = True
    input_transform.num_chunks = 3
    assert not physical_input.requires_grad
    assert not node_attributes_data.requires_grad

    output = _forward(
        input_transform, physical_input, node_attributes_data, transform_variables
    )
    output[:, : -node_attributes_data.shape[-1]].square().mean().backward()

    _assert_module_gradients(input_transform.tokenizer)
    _assert_module_gradients(input_transform.contextualizer)
    _assert_module_gradients(input_transform.aggregator)


# Data semantics: variable metadata, node attributes and flattened ordering.


def test_variable_agnostic_input_transform_node_attribute_preservation(
    input_transform: VariableAgnosticInputTransform,
    physical_input: Tensor,
    node_attributes_data: Tensor,
    transform_variables: list[str],
) -> None:
    """Preserve node feature values and the gradient path to learnable node attributes."""
    node_attributes = node_attributes_data.detach().clone().requires_grad_(True)
    output = _forward(
        input_transform, physical_input, node_attributes, transform_variables
    )
    output_attrs = output[:, -node_attributes.shape[-1] :]

    torch.testing.assert_close(output_attrs, node_attributes, rtol=0, atol=0)
    output_attrs.sum().backward()

    assert node_attributes.grad is not None
    torch.testing.assert_close(
        node_attributes.grad,
        torch.ones_like(node_attributes),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("strategy", STRATEGIES, indirect=True)
def test_variable_agnostic_input_transform_variable_permutation(
    input_transform: VariableAgnosticInputTransform,
    physical_input: Tensor,
    node_attributes_data: Tensor,
    transform_variables: list[str],
    strategy: BaseStrategy,
) -> None:
    """Verify invariance to joint permutation of variable names and values."""
    input_transform.eval()
    permutation = torch.arange(
        len(transform_variables) - 1,
        -1,
        -1,
        device=physical_input.device,
    )
    permuted_variables = [transform_variables[i] for i in permutation.tolist()]

    with torch.no_grad():
        reference = _forward(
            input_transform, physical_input, node_attributes_data, transform_variables
        )
        actual = _forward(
            input_transform,
            physical_input[..., permutation],
            node_attributes_data,
            permuted_variables,
        )

    _assert_output_contract(actual, physical_input, node_attributes_data)
    _assert_close(actual, reference)


@pytest.mark.parametrize("strategy", ["group_wise", "global"], indirect=True)
def test_variable_agnostic_input_transform_variable_count(
    input_transform: VariableAgnosticInputTransform,
    physical_input: Tensor,
    node_attributes_data: Tensor,
    transform_variables: list[str],
    strategy: BaseStrategy,
) -> None:
    """Reuse one model across changing variable sets, including a singleton."""
    input_transform.eval()
    with torch.no_grad():
        reference = _forward(
            input_transform, physical_input, node_attributes_data, transform_variables
        )

        # Drop surface/forcing variables and eventually an entire group.
        # The singleton is a pressure-level variable.
        for indices in ([1, 2, 3], [2, 3], [2]):
            reduced_input = physical_input[..., indices]
            reduced_variables = [transform_variables[i] for i in indices]
            output = _forward(
                input_transform,
                reduced_input,
                node_attributes_data,
                reduced_variables,
            )
            _assert_output_contract(output, reduced_input, node_attributes_data)
            assert output.shape == reference.shape

        # Returning to the initial variable set must not depend on earlier calls.
        repeated = _forward(
            input_transform, physical_input, node_attributes_data, transform_variables
        )

    _assert_close(repeated, reference)


def test_variable_agnostic_input_transform_spatiotemporal_ordering(
    input_transform: VariableAgnosticInputTransform,
    physical_input: Tensor,
    node_attributes_data: Tensor,
    transform_variables: list[str],
) -> None:
    """Verify flattened B/E/G rows and time-major features against independent calls."""
    input_transform.eval()
    B, T, E, G, _ = physical_input.shape

    # Use asymmetric positions to catch swapped or misaligned flattened axes.
    locations = [(0, 0, 0), (0, E - 1, 3), (B - 1, 0, 2), (B - 1, E - 1, G - 1)]
    with torch.no_grad():
        output = _forward(
            input_transform, physical_input, node_attributes_data, transform_variables
        )

        for b, e, g in locations:
            row = b * E * G + e * G + g
            attrs = node_attributes_data[row : row + 1]
            time_features = []

            for t in range(T):
                single_input = physical_input[
                    b : b + 1, t : t + 1, e : e + 1, g : g + 1, :
                ]
                single_output = _forward(
                    input_transform, single_input, attrs, transform_variables
                )
                assert single_output.shape == (1, OUTPUT_DIM + attrs.shape[-1])
                time_features.append(single_output[:, :OUTPUT_DIM])

            expected = torch.cat((*time_features, attrs), dim=-1)
            _assert_close(output[row : row + 1], expected)


# Default transform: preserve standard Anemoi behaviour without VA dependencies.


def test_default_input_transform_output_shape() -> None:
    """Verify the standard encoder input dimensions."""
    B, T, E, G, V = 2, 2, 3, 10, len(DEFAULT_VARIABLES)
    x = torch.rand(B, T, E, G, V)
    node_attributes = torch.rand(B * E * G, NUM_NODE_ATTRIBUTES)

    output = DefaultInputTransform()(
        x=x,
        node_attributes_data=node_attributes,
        variables=list(DEFAULT_VARIABLES),
    )
    assert output.shape == (B * E * G, T * V + NUM_NODE_ATTRIBUTES)
    assert output.dtype == x.dtype
    assert output.device == x.device


def test_default_input_transform_value_preservation() -> None:
    """Verify exact legacy value ordering using an independent indexing reference."""
    B, T, E, G, V = 2, 3, 2, 3, len(DEFAULT_VARIABLES)
    x = torch.arange(B * T * E * G * V, dtype=torch.float32).reshape(B, T, E, G, V)
    node_attributes = torch.arange(
        B * E * G * NUM_NODE_ATTRIBUTES, dtype=x.dtype
    ).reshape(
        B * E * G,
        NUM_NODE_ATTRIBUTES,
    )

    output = DefaultInputTransform()(
        x=x,
        node_attributes_data=node_attributes,
        variables=list(DEFAULT_VARIABLES),
    )

    expected_physical_values = torch.stack(
        [
            x[b, :, e, g, :].flatten()
            for b in range(B)
            for e in range(E)
            for g in range(G)
        ],
    )
    expected = torch.cat((expected_physical_values, node_attributes), dim=-1)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_default_input_transform_parameterless() -> None:
    """Verify that the default path introduces neither parameters nor an output-width override."""
    transform = DefaultInputTransform()
    assert not list(transform.parameters())
    assert transform.output_dim is None


# Output transforms: reuse the metadata tokenizer, backend and kernel fixtures
# without introducing another Cartesian product of all input-transform options.

DECODER_DIM = 64
OUTPUT_VARIABLES = ("2t", "t_850", "tp")


@pytest.fixture
def output_variables() -> list[str]:
    """Provide physical prediction targets, excluding input-only forcings."""
    return list(OUTPUT_VARIABLES)


@pytest.fixture
def decoder_dim() -> int:
    """Provide the spatial decoder feature dimension."""
    return DECODER_DIM


@pytest.fixture
def disaggregator(
    layer_kernels: DotDict,
    attention_config: AttentionConfig,
) -> PerceiverDisAggregator:
    """Provide the actual Perceiver disaggregator with compatible token width."""
    backend, _, _ = attention_config
    return PerceiverDisAggregator(
        input_dim=EMB_DIM,
        num_heads=NUM_HEADS,
        layer_kernels=layer_kernels,
        attention_implementation=backend,
    )


@pytest.fixture
def output_transform(
    vocabulary: VariableVocabulary,
    tokenizer: PhysicalTokenizer,
    disaggregator: PerceiverDisAggregator,
    decoder_dim: int,
    attention_config: AttentionConfig,
) -> VariableAgnosticOutputTransform:
    """Provide a complete variable-agnostic output transform."""
    _, device, dtype = attention_config
    return VariableAgnosticOutputTransform(
        variable_vocabulary=vocabulary,
        tokenizer=tokenizer,
        disaggregator=disaggregator,
        input_dim=decoder_dim,
        num_chunks=1,
        activation_checkpointing=False,
    ).to(device=device, dtype=dtype)


@pytest.fixture
def decoder_output(
    decoder_dim: int,
    attention_config: AttentionConfig,
    tensor_input_dimension: InputShape,
) -> Tensor:
    """Provide a flattened (B E G, C) spatial decoder output."""
    B, _, E, G = tensor_input_dimension
    _, device, dtype = attention_config
    return torch.rand(B * E * G, decoder_dim, device=device, dtype=dtype)


def _assert_decoding_contract(
    output: Tensor, latent: Tensor, variables: list[str]
) -> None:
    """Verify the physical output shape, device, dtype and finiteness."""
    assert output.shape == (latent.shape[0], len(variables))
    assert output.dtype == latent.dtype
    assert output.device == latent.device
    assert torch.isfinite(output).all()


def _output_forward_backward(
    transform: VariableAgnosticOutputTransform,
    latent: Tensor,
    variables: list[str],
) -> tuple[Tensor, Tensor, ParameterGradients]:
    """Capture independent outputs and gradients of the output transform."""
    transform.zero_grad(set_to_none=True)
    latent = latent.detach().clone().requires_grad_(True)
    output = transform(latent=latent, variables=variables)
    _assert_decoding_contract(output, latent, variables)
    output.float().square().mean().backward()

    assert latent.grad is not None
    assert latent.grad.shape == latent.shape
    assert torch.isfinite(latent.grad).all()
    assert torch.count_nonzero(latent.grad).item() > 0

    gradients = {
        name: parameter.grad.detach().clone() if parameter.grad is not None else None
        for name, parameter in transform.named_parameters()
        if parameter.requires_grad
    }
    return output.detach(), latent.grad.detach().clone(), gradients


def _assert_metadata_gradients(tokenizer: PhysicalTokenizer) -> None:
    """Require finite, nonzero metadata gradients without demanding gradients
    from the unused physical-value and token-fusion paths.
    """
    active_gradients = [
        parameter.grad
        for parameter in tokenizer.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    assert active_gradients, "No gradients reached the output metadata tokenizer."
    assert all(torch.isfinite(gradient).all() for gradient in active_gradients)
    assert any(torch.count_nonzero(gradient).item() for gradient in active_gradients)


# Constructor and forward validation use a single default CPU configuration.


@pytest.mark.parametrize(
    "invalid_case, exception, error_message",
    [
        pytest.param(
            "tokenizer_dimension",
            ValueError,
            "Tokenizer and disaggregator embedding dimensions",
            id="metadata-dimension-mismatch",
        ),
        pytest.param(
            "nondivisible_width",
            ValueError,
            "must be divisible by the disaggregator input_dim",
            id="nondivisible-decoder-width",
        ),
        pytest.param(
            "zero_width",
            AssertionError,
            "input_dim must be a positive integer",
            id="zero-width",
        ),
        pytest.param(
            "missing_width",
            AssertionError,
            "input_dim must be a positive integer",
            id="missing-width",
        ),
        pytest.param(
            "boolean_width",
            AssertionError,
            "input_dim must be a positive integer",
            id="boolean-width",
        ),
        pytest.param(
            "float_width",
            AssertionError,
            "input_dim must be a positive integer",
            id="float-width",
        ),
        pytest.param(
            "zero_chunks",
            AssertionError,
            "num_chunks must be a positive integer",
            id="zero-chunks",
        ),
        pytest.param(
            "invalid_checkpointing",
            AssertionError,
            "activation_checkpointing must be a boolean",
            id="invalid-checkpointing",
        ),
    ],
)
def test_variable_agnostic_output_transform_validate_constructor(
    vocabulary: VariableVocabulary,
    tokenizer: PhysicalTokenizer,
    disaggregator: PerceiverDisAggregator,
    layer_kernels: DotDict,
    invalid_case: str,
    exception: type[Exception],
    error_message: str,
) -> None:
    """Reject invalid decoder widths, metadata dimensions and execution settings."""
    kwargs: dict[str, Any] = {
        "variable_vocabulary": vocabulary,
        "tokenizer": tokenizer,
        "disaggregator": disaggregator,
        "input_dim": DECODER_DIM,
        "num_chunks": 1,
        "activation_checkpointing": False,
    }

    if invalid_case == "tokenizer_dimension":
        kwargs["disaggregator"] = PerceiverDisAggregator(
            input_dim=16,
            num_heads=NUM_HEADS,
            layer_kernels=layer_kernels,
        )
    elif invalid_case == "nondivisible_width":
        kwargs["input_dim"] = DECODER_DIM + 1
    elif invalid_case == "zero_width":
        kwargs["input_dim"] = 0
    elif invalid_case == "float_width":
        kwargs["input_dim"] = 32.5
    elif invalid_case == "missing_width":
        kwargs["input_dim"] = None
    elif invalid_case == "boolean_width":
        kwargs["input_dim"] = True
    elif invalid_case == "zero_chunks":
        kwargs["num_chunks"] = 0
    elif invalid_case == "invalid_checkpointing":
        kwargs["activation_checkpointing"] = "True"

    with pytest.raises(exception, match=error_message):
        VariableAgnosticOutputTransform(**kwargs)


@pytest.mark.parametrize(
    "invalid_case, error_message",
    [
        ("rank", "Expected spatial decoder output shaped"),
        ("width", "Expected spatial decoder feature dimension"),
        ("empty_nodes", "At least one spatial decoder node is required"),
        ("empty_variables", "At least one output variable is required"),
        (
            "too_many_chunks",
            "The number of chunks must not exceed the local number of nodes",
        ),
    ],
)
def test_variable_agnostic_output_transform_validate_forward(
    output_transform: VariableAgnosticOutputTransform,
    decoder_output: Tensor,
    output_variables: list[str],
    invalid_case: str,
    error_message: str,
) -> None:
    """Reject malformed latent tensors, missing queries and empty chunks."""
    if invalid_case == "rank":
        decoder_output = decoder_output.unsqueeze(1)
    elif invalid_case == "width":
        decoder_output = decoder_output[:, :-1]
    elif invalid_case == "empty_nodes":
        decoder_output = decoder_output[:0]
    elif invalid_case == "empty_variables":
        output_variables = []
    elif invalid_case == "too_many_chunks":
        output_transform.num_chunks = decoder_output.shape[0] + 1

    with pytest.raises(AssertionError, match=error_message):
        output_transform(latent=decoder_output, variables=output_variables)


# Shape and gradient tests cover all selected backends. CPU cases additionally
# exercise singleton and multiple latent/query counts and the metadata fusions.


@pytest.mark.parametrize(
    "attention_config, decoder_dim, output_variables",
    [
        pytest.param("sdpa_cpu", 64, list(OUTPUT_VARIABLES), id="cpu-two-latents"),
        pytest.param("sdpa_cpu", 32, ["t_850"], id="cpu-single-latent-single-query"),
        pytest.param("sdpa_cpu", 96, list(OUTPUT_VARIABLES), id="cpu-three-latents"),
        pytest.param("sdpa_cuda", 64, list(OUTPUT_VARIABLES), id="sdpa-cuda"),
        pytest.param("flash_attention", 64, list(OUTPUT_VARIABLES), id="flash-bf16"),
        pytest.param("triton_attention", 64, list(OUTPUT_VARIABLES), id="triton-bf16"),
    ],
    indirect=["attention_config"],
)
def test_variable_agnostic_output_transform_output_shape(
    output_transform: VariableAgnosticOutputTransform,
    decoder_output: Tensor,
    output_variables: list[str],
    decoder_dim: int,
    attention_config: AttentionConfig,
) -> None:
    """Decode dynamic variable counts from a compatible fixed-width spatial decoder."""
    output_transform.eval()
    assert output_transform.input_dim == decoder_dim
    assert output_transform.output_dim is None
    assert output_transform.num_chunks == 1
    assert output_transform.activation_checkpointing is False
    assert output_transform.num_latents == decoder_dim // EMB_DIM

    with torch.no_grad():
        output = output_transform(latent=decoder_output, variables=output_variables)

    _assert_decoding_contract(output, decoder_output, output_variables)


@pytest.mark.parametrize(
    "attention_config, metadata_fusion",
    [
        pytest.param("sdpa_cpu", AdditiveFusion, id="cpu-additive"),
        pytest.param("sdpa_cpu", MLPFusion, id="cpu-mlp"),
        pytest.param("sdpa_cpu", ConcatFusion, id="cpu-concat"),
        pytest.param("sdpa_cuda", AdditiveFusion, id="sdpa-cuda"),
        pytest.param("flash_attention", AdditiveFusion, id="flash-bf16"),
        pytest.param("triton_attention", AdditiveFusion, id="triton-bf16"),
    ],
    indirect=["attention_config", "metadata_fusion"],
)
def test_variable_agnostic_output_transform_gradient_propagation(
    output_transform: VariableAgnosticOutputTransform,
    decoder_output: Tensor,
    output_variables: list[str],
    metadata_fusion: BaseFusion,
    attention_config: AttentionConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify gradients reach the spatial decoder features and metadata queries."""
    output_transform.train()
    captured_queries: list[Tensor] = []
    original_tokenize = output_transform.tokenizer.tokenize_metadata

    def capture_queries(*args: Any, **kwargs: Any) -> Tensor:
        """Retain gradients on the metadata queries supplied to the decoder."""
        queries = original_tokenize(*args, **kwargs)
        assert queries.requires_grad
        queries.retain_grad()
        captured_queries.append(queries)
        return queries

    monkeypatch.setattr(
        output_transform.tokenizer, "tokenize_metadata", capture_queries
    )
    _output_forward_backward(output_transform, decoder_output, output_variables)

    assert len(captured_queries) == 1
    query_grad = captured_queries[0].grad
    assert query_grad is not None
    assert query_grad.shape == captured_queries[0].shape
    assert torch.isfinite(query_grad).all()
    assert torch.count_nonzero(query_grad).item() > 0
    _assert_metadata_gradients(output_transform.tokenizer)
    _assert_module_gradients(metadata_fusion)
    _assert_module_gradients(output_transform.disaggregator)


# Compare outputs and gradients on the same parameters instead of duplicating
# all combinations of backend, fusion and chunk count.


@pytest.mark.parametrize(
    "attention_config, num_chunks",
    [
        pytest.param("sdpa_cpu", 2, id="even-chunks"),
        pytest.param("sdpa_cpu", 7, id="uneven-chunks"),
        pytest.param("sdpa_cpu", None, id="singleton-chunks"),
        pytest.param("flash_attention", 3, id="flash-bf16"),
    ],
    indirect=["attention_config"],
)
def test_variable_agnostic_output_transform_chunking_equivalence(
    output_transform: VariableAgnosticOutputTransform,
    decoder_output: Tensor,
    output_variables: list[str],
    attention_config: AttentionConfig,
    num_chunks: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify chunked disaggregation, metadata reuse and gradient equivalence."""
    output_transform.train()
    if num_chunks is None:
        # Exercise single-node chunks without doing one pass per full grid row.
        decoder_output = decoder_output[:5]
        num_chunks = decoder_output.shape[0]
    reference = _output_forward_backward(
        output_transform, decoder_output, output_variables
    )

    observed_chunk_sizes: list[int] = []
    original_forward = output_transform.disaggregator.forward
    original_tokenize = output_transform.tokenizer.tokenize_metadata
    metadata_calls = 0

    def track_disaggregation(source: Tensor, queries: Tensor) -> Tensor:
        """Record actual latent chunk shapes and verify the shared query contract."""
        assert source.ndim == 3
        assert source.shape[1:] == (output_transform.num_latents, EMB_DIM)
        assert queries.shape == (len(output_variables), EMB_DIM)
        observed_chunk_sizes.append(source.shape[0])
        return original_forward(source=source, queries=queries)

    def track_metadata(*args: Any, **kwargs: Any) -> Tensor:
        """Count metadata embedding calls without changing the tokenizer."""
        nonlocal metadata_calls
        metadata_calls += 1
        return original_tokenize(*args, **kwargs)

    monkeypatch.setattr(output_transform.disaggregator, "forward", track_disaggregation)
    monkeypatch.setattr(output_transform.tokenizer, "tokenize_metadata", track_metadata)

    output_transform.num_chunks = num_chunks
    actual = _output_forward_backward(
        output_transform, decoder_output, output_variables
    )

    quotient, remainder = divmod(decoder_output.shape[0], num_chunks)
    assert observed_chunk_sizes == [
        quotient + int(i < remainder) for i in range(num_chunks)
    ]
    assert metadata_calls == 1
    _assert_backward_equivalence(actual, reference)


@pytest.mark.parametrize(
    "attention_config, num_chunks",
    [
        pytest.param("sdpa_cpu", 1, id="cpu-unchunked"),
        pytest.param("sdpa_cpu", 7, id="cpu-chunked"),
        pytest.param("flash_attention", 3, id="flash-bf16"),
        pytest.param("triton_attention", 3, id="triton-bf16"),
    ],
    indirect=["attention_config"],
)
def test_variable_agnostic_output_transform_checkpointing_equivalence(
    output_transform: VariableAgnosticOutputTransform,
    decoder_output: Tensor,
    output_variables: list[str],
    attention_config: AttentionConfig,
    num_chunks: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify non-reentrant checkpoint dispatch and gradients through both inputs."""
    output_transform.train()
    output_transform.num_chunks = num_chunks
    checkpoint_calls: list[bool | None] = []
    original_checkpoint = transforms_module.checkpoint

    def track_checkpoint(*args: Any, **kwargs: Any) -> Tensor:
        """Record non-reentrant checkpoint dispatch while preserving execution."""
        checkpoint_calls.append(kwargs.get("use_reentrant"))
        assert isinstance(kwargs["metadata_queries"], Tensor)
        return original_checkpoint(*args, **kwargs)

    monkeypatch.setattr(transforms_module, "checkpoint", track_checkpoint)

    output_transform.activation_checkpointing = False
    reference = _output_forward_backward(
        output_transform, decoder_output, output_variables
    )
    assert not checkpoint_calls

    output_transform.activation_checkpointing = True
    actual = _output_forward_backward(
        output_transform, decoder_output, output_variables
    )
    assert checkpoint_calls == [False] * num_chunks
    _assert_backward_equivalence(actual, reference)

    output_transform.eval()
    checkpoint_calls.clear()
    with torch.no_grad():
        enabled = output_transform(latent=decoder_output, variables=output_variables)
        output_transform.activation_checkpointing = False
        disabled = output_transform(latent=decoder_output, variables=output_variables)
    assert not checkpoint_calls
    _assert_close(enabled, disabled)


def test_variable_agnostic_output_transform_checkpointing_without_latent_gradients(
    output_transform: VariableAgnosticOutputTransform,
    decoder_output: Tensor,
    output_variables: list[str],
) -> None:
    """Propagate decoder-head and metadata gradients with frozen spatial features."""
    output_transform.train()
    output_transform.activation_checkpointing = True
    output_transform.num_chunks = 7
    assert not decoder_output.requires_grad

    output = output_transform(latent=decoder_output, variables=output_variables)
    output.float().square().mean().backward()

    _assert_metadata_gradients(output_transform.tokenizer)
    _assert_module_gradients(output_transform.disaggregator)


# Semantics: the output order follows the metadata query order, and the node
# order must survive reshaping and chunk concatenation.


def test_variable_agnostic_output_transform_variable_permutation(
    output_transform: VariableAgnosticOutputTransform,
    decoder_output: Tensor,
    output_variables: list[str],
) -> None:
    """Verify equivariance under permutation of output variable names."""
    output_transform.eval()
    permutation = torch.arange(
        len(output_variables) - 1, -1, -1, device=decoder_output.device
    )
    permuted_variables = [output_variables[index] for index in permutation.tolist()]

    with torch.no_grad():
        reference = output_transform(latent=decoder_output, variables=output_variables)
        actual = output_transform(latent=decoder_output, variables=permuted_variables)

    _assert_close(actual, reference[:, permutation])


def test_variable_agnostic_output_transform_variable_subset(
    output_transform: VariableAgnosticOutputTransform,
    decoder_output: Tensor,
    output_variables: list[str],
) -> None:
    """Request different variable subsets from the same model without reinitialization."""
    output_transform.eval()
    with torch.no_grad():
        reference = output_transform(latent=decoder_output, variables=output_variables)
        for indices in ([0, 2], [1]):
            subset = [output_variables[index] for index in indices]
            output = output_transform(latent=decoder_output, variables=subset)

            _assert_decoding_contract(output, decoder_output, subset)
            # PerceiverDisAggregator uses independent cross-attention queries
            # and a token-wise head; unlike the aggregator, no query self-attention.
            _assert_close(output, reference[:, indices])

        repeated = output_transform(latent=decoder_output, variables=output_variables)

    _assert_close(repeated, reference)


def test_variable_agnostic_output_transform_reshape_and_node_ordering(
    output_transform: VariableAgnosticOutputTransform,
    decoder_output: Tensor,
    output_variables: list[str],
) -> None:
    """Verify exact channel grouping and node ordering against independent decoding."""
    output_transform.eval()
    output_transform.num_chunks = 7

    with torch.no_grad():
        output = output_transform(latent=decoder_output, variables=output_variables)
        metadata = output_transform.variable_vocabulary.get_variables(
            output_variables,
            device=decoder_output.device,
        )
        queries = output_transform.tokenizer.tokenize_metadata(
            variables=output_variables,
            variable_metadata=metadata,
        )

        # Split each channel row into contiguous D-wide tokens independently
        # of the production einops expression. Include the first/last rows and
        # a chunk-boundary row.
        grid_size = decoder_output.shape[0]
        first_chunk_size = (
            grid_size + output_transform.num_chunks - 1
        ) // output_transform.num_chunks
        for node in (0, first_chunk_size - 1, first_chunk_size, grid_size - 1):
            source = torch.stack(
                decoder_output[node].split(EMB_DIM),
                dim=0,
            ).unsqueeze(0)

            expected = output_transform.disaggregator(source=source, queries=queries)
            _assert_close(output[node : node + 1], expected)


# Default output transform: the existing decoder already predicts variables.


def test_default_output_transform_identity() -> None:
    """Preserve the standard decoder's exact values, shape and gradient path."""
    latent = torch.randn(10, len(OUTPUT_VARIABLES), requires_grad=True)
    transform = DefaultOutputTransform()
    output = transform(latent=latent, variables=list(OUTPUT_VARIABLES))

    assert output is latent
    torch.testing.assert_close(output, latent, rtol=0, atol=0)
    output.sum().backward()
    assert latent.grad is not None
    torch.testing.assert_close(latent.grad, torch.ones_like(latent), rtol=0, atol=0)


def test_default_output_transform_parameterless() -> None:
    """Verify that the standard output path adds no parameters or width override."""
    transform = DefaultOutputTransform()
    assert not list(transform.parameters())
    assert transform.input_dim is None
    assert transform.output_dim is None


class _IdentityTransform(BaseTransform):
    """Minimal concrete transform used to check shared constructor validation."""

    def forward(self, x: Tensor) -> Tensor:
        """Return the supplied tensor unchanged."""
        return x


@pytest.mark.parametrize(
    "kwargs, error_message",
    [
        ({"input_dim": -1}, "input_dim must be None or a positive integer"),
        ({"input_dim": True}, "input_dim must be None or a positive integer"),
        ({"output_dim": 0}, "output_dim must be None or a positive integer"),
        ({"output_dim": 1.5}, "output_dim must be None or a positive integer"),
        ({"num_chunks": -1}, "num_chunks must be a positive integer"),
    ],
)
def test_base_transform_validate_dimensions(
    kwargs: dict[str, Any],
    error_message: str,
) -> None:
    """Reject invalid shared feature dimensions and execution settings."""
    with pytest.raises(AssertionError, match=error_message):
        _IdentityTransform(**kwargs)


def test_base_transform_preserves_configuration() -> None:
    """Verify that validated configuration is retained by the common base."""
    transform = _IdentityTransform(
        input_dim=32, output_dim=64, num_chunks=3, activation_checkpointing=True
    )
    assert transform.input_dim == 32
    assert transform.output_dim == 64
    assert transform.num_chunks == 3
    assert transform.activation_checkpointing is True


def test_default_input_transform_invalid_variable_count() -> None:
    """Apply the input alignment contract to the parameterless legacy path."""
    x = torch.zeros(1, 2, 1, 3, 1)
    attributes = torch.zeros(3, NUM_NODE_ATTRIBUTES)
    with pytest.raises(AssertionError, match="Expected 2 input variables, got 1"):
        DefaultInputTransform()(x, attributes, ["2t", "t_850"])


def test_variable_agnostic_input_transform_invalid_aggregator_output(
    input_transform: VariableAgnosticInputTransform,
    physical_input: Tensor,
    node_attributes_data: Tensor,
    transform_variables: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Detect an aggregator that violates the fixed physical feature width."""
    original = input_transform.aggregator.forward

    def wrong_width(tokens: Tensor) -> Tensor:
        """Return latent tokens with an intentionally truncated embedding."""
        return original(tokens)[..., :-1]

    monkeypatch.setattr(input_transform.aggregator, "forward", wrong_width)
    with pytest.raises(AssertionError, match="Expected aggregated feature dimension"):
        _forward(
            input_transform, physical_input, node_attributes_data, transform_variables
        )


def test_variable_agnostic_output_transform_invalid_metadata_queries(
    output_transform: VariableAgnosticOutputTransform,
    decoder_output: Tensor,
    output_variables: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Detect a tokenizer that returns the wrong number of output queries."""
    original = output_transform.tokenizer.tokenize_metadata

    def wrong_count(*args: Any, **kwargs: Any) -> Tensor:
        """Omit a metadata query to simulate an incompatible tokenizer."""
        return original(*args, **kwargs)[:-1]

    monkeypatch.setattr(output_transform.tokenizer, "tokenize_metadata", wrong_count)
    with pytest.raises(AssertionError, match="Metadata queries must be shaped"):
        output_transform(latent=decoder_output, variables=output_variables)


def test_variable_agnostic_output_transform_invalid_disaggregator_output(
    output_transform: VariableAgnosticOutputTransform,
    decoder_output: Tensor,
    output_variables: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Detect a disaggregator that fails to emit one scalar per output query."""
    original = output_transform.disaggregator.forward

    def wrong_width(source: Tensor, queries: Tensor) -> Tensor:
        """Omit the last output variable to violate the output contract."""
        return original(source=source, queries=queries)[:, :-1]

    monkeypatch.setattr(output_transform.disaggregator, "forward", wrong_width)
    with pytest.raises(AssertionError, match="Disaggregator must return one scalar"):
        output_transform(latent=decoder_output, variables=output_variables)
