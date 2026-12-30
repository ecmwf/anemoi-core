import math
from collections.abc import Mapping

import pytest
import torch
from torch import Tensor

from anemoi.models.variable.tokenizer import AdditiveFusion
from anemoi.models.variable.tokenizer import BaseContinuousTokenizer
from anemoi.models.variable.tokenizer import CategoricalTokenizer
from anemoi.models.variable.tokenizer import ConcatFusion
from anemoi.models.variable.tokenizer import FourierEncoding
from anemoi.models.variable.tokenizer import MLPFusion
from anemoi.models.variable.tokenizer import PhysicalTokenizer
from anemoi.models.variable.tokenizer import TemporalTokenizer
from anemoi.models.variable.tokenizer import VerticalTokenizer
from anemoi.models.variable.variable_vocabular import DomainVariableMetadata
from anemoi.models.variable.variable_vocabular import VariableVocabulary


@pytest.fixture(
    params=[AdditiveFusion, ConcatFusion, MLPFusion],
    ids=["additive", "concat", "mlp"],
)
def physical_tokenizer(
    request: pytest.FixtureRequest,
    vocabulary: VariableVocabulary,
    emb_dim: int,
) -> PhysicalTokenizer:
    """Provide a physical tokenizer for each supported fusion mechanism."""

    fusion_cls = request.param

    metadata_fusion = (
        AdditiveFusion()
        if fusion_cls is AdditiveFusion
        else fusion_cls(emb_dim=emb_dim, num_components=3)
    )

    token_fusion = (
        AdditiveFusion()
        if fusion_cls is AdditiveFusion
        else fusion_cls(emb_dim=emb_dim, num_components=2)
    )

    return PhysicalTokenizer(
        vocabulary=vocabulary,
        emb_dim=emb_dim,
        categorical_tokenizer=CategoricalTokenizer(
            vocabulary=vocabulary,
            emb_dim=emb_dim,
        ),
        vertical_tokenizer=VerticalTokenizer(
            vocabulary=vocabulary,
            emb_dim=emb_dim,
        ),
        temporal_tokenizer=TemporalTokenizer(
            vocabulary=vocabulary,
            emb_dim=emb_dim,
        ),
        metadata_fusion=metadata_fusion,
        token_fusion=token_fusion,
    )


def test_physical_tokenizer_shape(
    physical_tokenizer: PhysicalTokenizer,
    variables: list[str],
    variable_metadata: DomainVariableMetadata,
    emb_dim: int,
) -> None:
    """Verify that tokenization preserves input axes and produces finite embeddings."""

    B, T, E, G = 2, 3, 2, 10
    V = len(variables)

    x = torch.rand(B, T, E, G, V)

    output = physical_tokenizer(
        x=x,
        variables=variables,
        variable_metadata=variable_metadata,
    )

    assert output.shape == (B, T, E, G, V, emb_dim)
    assert torch.isfinite(output).all()


def test_physical_tokenizer_metadata_composition(
    physical_tokenizer: PhysicalTokenizer,
    variables: list[str],
    variable_metadata: DomainVariableMetadata,
    emb_dim: int,
) -> None:
    """Verify that metadata fusion receives the three aligned metadata components."""

    categorical_tokens = physical_tokenizer.categorical_tokenizer(
        variables=variables,
        variable_metadata=variable_metadata,
    )

    vertical_tokens = physical_tokenizer.vertical_tokenizer(
        variable_metadata=variable_metadata,
    )

    temporal_tokens = physical_tokenizer.temporal_tokenizer(
        variable_metadata=variable_metadata,
    )

    # Apply the configured metadata fusion mechanism.
    expected = physical_tokenizer.metadata_fusion(
        [
            categorical_tokens,
            vertical_tokens,
            temporal_tokens,
        ]
    )

    output = physical_tokenizer.tokenize_metadata(
        variables=variables,
        variable_metadata=variable_metadata,
    )

    assert output.shape == (len(variables), emb_dim)
    assert torch.isfinite(output).all()

    torch.testing.assert_close(output, expected)


def test_physical_tokenizer_value_composition(
    physical_tokenizer: PhysicalTokenizer,
    x: Tensor,
    variables: list[str],
    variable_metadata: DomainVariableMetadata,
) -> None:
    """Verify that the configured fusion combines physical values and metadata."""

    metadata_tokens = physical_tokenizer.tokenize_metadata(
        variables=variables,
        variable_metadata=variable_metadata,
    )

    value_tokens = physical_tokenizer.value_encoder(
        x.unsqueeze(-1),
    )

    # Apply the configured physical and metadata fusion mechanism.
    expected = physical_tokenizer.token_fusion(
        [
            value_tokens,
            metadata_tokens.to(dtype=value_tokens.dtype),
        ]
    )

    output = physical_tokenizer(
        x=x,
        variables=variables,
        variable_metadata=variable_metadata,
    )

    torch.testing.assert_close(output, expected)


def test_physical_tokenizer_variable_count_mismatch(
    physical_tokenizer: PhysicalTokenizer,
    variables: list[str],
    variable_metadata: DomainVariableMetadata,
) -> None:
    """Verify that a mismatched variable count is rejected before broadcasting."""

    B, T, E, G = 1, 2, 1, 10

    # A singleton variable dimension could otherwise be silently
    # broadcast across multiple variable metadata embeddings.
    x = torch.rand(B, T, E, G, 1)

    with pytest.raises(
        AssertionError,
        match=f"Expected {len(variables)} input variables, got 1",
    ):
        physical_tokenizer(
            x=x,
            variables=variables,
            variable_metadata=variable_metadata,
        )


def test_physical_tokenizer_variable_permutation(
    physical_tokenizer: PhysicalTokenizer,
    vocabulary: VariableVocabulary,
    variables: list[str],
    x: Tensor,
) -> None:
    """Verify equivariance to jointly permuted variable values and metadata."""

    V = len(variables)

    permutation = torch.arange(
        V - 1,
        -1,
        -1,
        device=x.device,
    )

    permuted_variables = [variables[idx] for idx in permutation.tolist()]

    permuted_x = x[..., permutation]

    # Metadata must follow the same permutation as the physical variables.
    metadata = vocabulary.get_variables(
        variables,
        device=x.device,
    )

    permuted_metadata = vocabulary.get_variables(
        permuted_variables,
        device=x.device,
    )

    physical_tokenizer.eval()

    output = physical_tokenizer(
        x=x,
        variables=variables,
        variable_metadata=metadata,
    )

    permuted_output = physical_tokenizer(
        x=permuted_x,
        variables=permuted_variables,
        variable_metadata=permuted_metadata,
    )

    torch.testing.assert_close(
        output[..., permutation, :],
        permuted_output,
    )


@pytest.mark.parametrize(
    "selection",
    ["subset", "singleton"],
)
def test_physical_tokenizer_variable_subset(
    physical_tokenizer: PhysicalTokenizer,
    vocabulary: VariableVocabulary,
    variables: list[str],
    x: Tensor,
    emb_dim: int,
    selection: str,
) -> None:
    """Verify that selecting a subset or singleton preserves retained embeddings."""

    if selection == "singleton":
        indices = [0]
    else:
        indices = list(range(0, len(variables), 2))

    subset_variables = [variables[idx] for idx in indices]

    subset_x = x[..., indices]

    metadata = vocabulary.get_variables(
        variables,
        device=x.device,
    )

    subset_metadata = vocabulary.get_variables(
        subset_variables,
        device=x.device,
    )

    physical_tokenizer.eval()

    output = physical_tokenizer(
        x=x,
        variables=variables,
        variable_metadata=metadata,
    )

    subset_output = physical_tokenizer(
        x=subset_x,
        variables=subset_variables,
        variable_metadata=subset_metadata,
    )

    # Tokenization must preserve the selected variable dimension.
    assert subset_output.shape == (*subset_x.shape, emb_dim)
    assert torch.isfinite(subset_output).all()

    # Removing unrelated variables must not change retained embeddings.
    torch.testing.assert_close(
        output[..., indices, :],
        subset_output,
    )


def test_statistics_duplicate_values() -> None:
    """Verify that repeated coordinate values do not bias category statistics."""

    values = torch.tensor([2.0, 2.0, 10.0])
    ids = torch.tensor([0, 0, 0])
    mask = torch.tensor([True, True, True])

    mean = BaseContinuousTokenizer._calculate_mean(
        values=values,
        ids=ids,
        mask=mask,
        num_categories=1,
    )

    stdev = BaseContinuousTokenizer._calculate_stdev(
        values=values,
        ids=ids,
        mask=mask,
        num_categories=1,
    )

    torch.testing.assert_close(mean, torch.tensor([6.0]))
    torch.testing.assert_close(stdev, torch.tensor([4.0]))


def test_categorical_tokenizer_shape(
    extended_vocabulary: VariableVocabulary,
    variables: list[str],
    variable_metadata: DomainVariableMetadata,
    emb_dim: int,
) -> None:
    """Verify one categorical embedding of the configured dimension per variable."""
    categorical_tokenizer = CategoricalTokenizer(
        vocabulary=extended_vocabulary, emb_dim=emb_dim
    )

    categorical_tokens = categorical_tokenizer(
        variables=variables, variable_metadata=variable_metadata
    )
    assert categorical_tokens.shape == (len(variables), emb_dim)


def test_forcing_to_id(extended_vocabulary: VariableVocabulary, emb_dim: int) -> None:
    """Verify that forcing names receive deterministic alphabetical IDs."""

    categorical_tokenizer = CategoricalTokenizer(
        vocabulary=extended_vocabulary, emb_dim=emb_dim
    )
    expected_forcing_ids = {"cos_latitude": 0, "insolation": 1, "sin_latitude": 2}

    assert expected_forcing_ids == categorical_tokenizer.forcing_to_id


def test_get_forcing_ids(
    extended_vocabulary: VariableVocabulary,
    extended_variables: list[str],
    emb_dim: int,
) -> None:
    """Verify that physical variables receive -1 and forcings receive their assigned IDs."""
    categorical_tokenizer = CategoricalTokenizer(
        vocabulary=extended_vocabulary, emb_dim=emb_dim
    )

    device = "cpu"
    dtype = torch.long
    expected_get_forcing_ids = torch.tensor(
        [-1, -1, -1, 0, 2, 1],
        dtype=dtype,
        device=device,
    )
    result = categorical_tokenizer.get_forcing_ids(
        variables=extended_variables, device=device
    )
    torch.testing.assert_close(result, expected_get_forcing_ids)


def test_categorical_tokenizer_embedding_composition(
    vocabulary: VariableVocabulary,
    variables: list[str],
    variable_metadata: DomainVariableMetadata,
    emb_dim: int,
) -> None:
    """Verify that physical variables and forcings use the applicable categorical embeddings."""
    tokenizer = CategoricalTokenizer(
        vocabulary=vocabulary,
        emb_dim=emb_dim,
    )

    output = tokenizer(
        variables=variables,
        variable_metadata=variable_metadata,
    )

    # Forcing variable
    forcing_name = "cos_latitude"
    forcing_idx = variables.index(forcing_name)
    forcing_id = tokenizer.forcing_to_id[forcing_name]

    # Shift IDs by 1 so that physical metadata IDs for forcings (-1)
    # and forcing IDs for physical variables (-1) map to the
    # reserved padding index (0).
    expected_forcing = tokenizer.encode_forcing.weight[forcing_id + 1]

    torch.testing.assert_close(output[forcing_idx], expected_forcing)

    # Physical variable
    physical_idx = variables.index("2t")

    param_id = variable_metadata.param_ids[physical_idx]
    vertical_type_id = variable_metadata.vertical_type_ids[physical_idx]
    temporal_id = variable_metadata.temporal_operator_ids[physical_idx]

    expected_physical = (
        tokenizer.encode_param_id.weight[param_id + 1]
        + tokenizer.encode_vertical_type_id.weight[vertical_type_id + 1]
        + tokenizer.encode_temporal_operator_id.weight[temporal_id + 1]
    )

    torch.testing.assert_close(output[physical_idx], expected_physical)


def test_calculate_mean(
    vocabulary: VariableVocabulary,
) -> None:
    """Verify category-specific means of distinct valid continuous metadata values."""

    dtype = torch.float32
    device = "cpu"

    metadata = vocabulary.get_variables(list(vocabulary.specification_by_name))
    vertical_args = (
        metadata.vertical_levels,
        metadata.vertical_type_ids,
        metadata.has_vertical_level,
        len(vocabulary.vertical_type_to_id),
    )
    vertical_mean = BaseContinuousTokenizer._calculate_mean(*vertical_args)

    # Input variables: [2t, t_850, tp, cos_latitude]
    # Valid variables: [2t, t_850, tp] (forcings excluded)
    # Vertical categories: [height_above_ground, pressure]
    # Category IDs: [0, 1]
    # Vertical levels per variable: [2.0, 850.0, 0.0, 0.0]
    # Vertical type IDs per variable: [0, 1, 0, -1]
    # Validity mask: [True, True, True, False]
    # Number of categories: 2
    # Mean per category: [(2.0 + 0.0) / 2, 850.0 / 1]
    # Expected mean: [1.0, 850.0]

    expected_vertical_mean = torch.tensor([1.0, 850.0], dtype=dtype, device=device)
    torch.testing.assert_close(vertical_mean, expected_vertical_mean)


def test_calculate_stdev(
    vocabulary: VariableVocabulary,
) -> None:
    """Verify population standard deviations and the fallback for singleton categories."""

    dtype = torch.float32
    device = "cpu"

    metadata = vocabulary.get_variables(list(vocabulary.specification_by_name))
    vertical_args = (
        metadata.vertical_levels,
        metadata.vertical_type_ids,
        metadata.has_vertical_level,
        len(vocabulary.vertical_type_to_id),
    )
    vertical_stdev = BaseContinuousTokenizer._calculate_stdev(*vertical_args)

    # Input variables: [2t, t_850, tp, cos_latitude]
    # Valid variables: [2t, t_850, tp] (forcings excluded)
    # Vertical categories: [height_above_ground, pressure]
    # Category IDs: [0, 1]
    # Vertical levels per variable: [2.0, 850.0, 0.0, 0.0]
    # Vertical type IDs per variable: [0, 1, 0, -1]
    # Validity mask: [True, True, True, False]
    # Number of categories: 2
    # Expected mean: [1.0, 850.0]
    # stdev per category: sum([(2.0 - 1.0)**2 + (0.0-1.0)**2]) / 2.0, sum([(850.0 - 850)]**2 / 1]
    # since (850.0 - 850) is zero, fallback stdev is set to 1
    # stdev = torch.tensor([1.0, 1.0], dtype=dtype, device=device)

    torch.testing.assert_close(
        torch.tensor([1.0, 1.0], dtype=dtype, device=device), vertical_stdev
    )


def test_statistics_masked_values() -> None:
    """Verify that masked values are excluded from their category statistics."""
    dtype = torch.float32
    device = "cpu"

    # values represents [2t,10u,t_1000], but in this case t_1000 is masked out
    values = torch.tensor([2.0, 10.0, 1000.0])
    ids = torch.tensor([0, 0, 0])
    mask = torch.tensor([True, True, False])
    num_categories = 1

    vertical_stdev = BaseContinuousTokenizer._calculate_stdev(
        values=values, ids=ids, mask=mask, num_categories=num_categories
    )
    vertical_mean = BaseContinuousTokenizer._calculate_mean(
        values=values, ids=ids, mask=mask, num_categories=num_categories
    )

    expected_vertical_mean = torch.tensor([6.0], device=device, dtype=dtype)
    expected_vertical_stdev = torch.tensor([4.0], device=device, dtype=dtype)

    torch.testing.assert_close(expected_vertical_mean, vertical_mean)
    torch.testing.assert_close(expected_vertical_stdev, vertical_stdev)


def test_statistics_single_value() -> None:
    """Verify that a singleton category uses its value as the mean and unit standard deviation."""
    # A single valid value belonging to one vertical coordinate category.

    dtype = torch.float32
    device = "cpu"

    # Tokenizer initialized with single variable e.g pressure t_1000
    # values represents [t_1000]
    values = torch.tensor([1000.0])
    ids = torch.tensor([0])
    mask = torch.tensor([True])
    num_categories = 1

    vertical_stdev = BaseContinuousTokenizer._calculate_stdev(
        values=values, ids=ids, mask=mask, num_categories=num_categories
    )
    vertical_mean = BaseContinuousTokenizer._calculate_mean(
        values=values, ids=ids, mask=mask, num_categories=num_categories
    )

    expected_vertical_mean = torch.tensor([1000.0], device=device, dtype=dtype)
    expected_vertical_stdev = torch.tensor([1.0], device=device, dtype=dtype)

    torch.testing.assert_close(expected_vertical_mean, vertical_mean)
    torch.testing.assert_close(expected_vertical_stdev, vertical_stdev)


def test_statistics_empty_category() -> None:
    """Verify zero means and unit standard deviations for categories without valid values."""

    dtype = torch.float32
    device = "cpu"

    # TemporalTokenizer initialized with two  variable e.g pressure t_1000 and surface 2t
    # values represents [2t,t_1000], temporal_window values [0.0,0.0]
    # category 1 -> sfc and category 2 -> pl
    values = torch.tensor([0.0, 0.0])
    # has_temporal is set to False and instaneous variables has id 1
    ids = torch.tensor([1, 1])
    mask = torch.tensor([False, False])
    num_categories = 2

    temporal_stdev = BaseContinuousTokenizer._calculate_stdev(
        values=values, ids=ids, mask=mask, num_categories=num_categories
    )
    temporal_mean = BaseContinuousTokenizer._calculate_mean(
        values=values, ids=ids, mask=mask, num_categories=num_categories
    )

    expected_temporal_mean = torch.tensor([0.0, 0.0], device=device, dtype=dtype)
    expected_temporal_stdev = torch.tensor([1.0, 1.0], device=device, dtype=dtype)

    torch.testing.assert_close(expected_temporal_mean, temporal_mean)
    torch.testing.assert_close(expected_temporal_stdev, temporal_stdev)


def test_normalize_continuous(
    vocabulary: VariableVocabulary,
    variable_metadata: DomainVariableMetadata,
) -> None:
    """Verify continuous metadata standardization against known category statistics."""
    dtype = torch.float32
    device = "cpu"

    metadata = vocabulary.get_variables(list(vocabulary.specification_by_name))
    vertical_args = (
        metadata.vertical_levels,
        metadata.vertical_type_ids,
        metadata.has_vertical_level,
        len(vocabulary.vertical_type_to_id),
    )
    vertical_stdev = BaseContinuousTokenizer._calculate_stdev(*vertical_args)
    vertical_mean = BaseContinuousTokenizer._calculate_mean(*vertical_args)

    normalized_vertical_levels = BaseContinuousTokenizer._normalize_continuous(
        values=variable_metadata.vertical_levels,
        ids=variable_metadata.vertical_type_ids,
        mask=variable_metadata.has_vertical_level,
        means=vertical_mean,
        stds=vertical_stdev,
    )

    expected_normalized_vertical_levels = torch.tensor(
        [1.0, 0.0, -1.0, 0.0], device=device, dtype=dtype
    )
    torch.testing.assert_close(
        normalized_vertical_levels, expected_normalized_vertical_levels
    )


def test_normalize_continuous_masking() -> None:
    """Verify that fully masked forcing metadata normalizes to zero without valid categories."""
    dtype = torch.float32
    device = "cpu"

    # values represents [cos_latitude,insolation] -> [0.0, 0.0]
    values = torch.tensor([0.0, 0.0])
    ids = torch.tensor(
        [
            -1,
            -1,
        ]
    )  # forcings ids -1
    mask = torch.tensor([False, False])  # no statistics generated
    num_categories = 0

    vertical_stdev = BaseContinuousTokenizer._calculate_stdev(
        values=values, ids=ids, mask=mask, num_categories=num_categories
    )
    vertical_mean = BaseContinuousTokenizer._calculate_mean(
        values=values, ids=ids, mask=mask, num_categories=num_categories
    )
    vertical_norm = BaseContinuousTokenizer._normalize_continuous(
        values=values, ids=ids, mask=mask, means=vertical_mean, stds=vertical_stdev
    )

    expected_vertical_mean = torch.tensor([], device=device, dtype=dtype)
    expected_vertical_stdev = torch.tensor([], device=device, dtype=dtype)
    expected_vertical_norm = torch.tensor([0.0, 0.0], device=device, dtype=dtype)

    torch.testing.assert_close(expected_vertical_mean, vertical_mean)
    torch.testing.assert_close(expected_vertical_stdev, vertical_stdev)
    torch.testing.assert_close(expected_vertical_norm, vertical_norm)


@pytest.mark.parametrize(
    "tokenizer_cls",
    [VerticalTokenizer, TemporalTokenizer],
)
def test_continuous_tokenizer_shape(
    tokenizer_cls: type[VerticalTokenizer | TemporalTokenizer],
    vocabulary: VariableVocabulary,
    variable_metadata: DomainVariableMetadata,
    emb_dim: int,
) -> None:
    """Verify one continuous metadata embedding of the configured dimension per variable."""
    tokenizer = tokenizer_cls(
        emb_dim=emb_dim,
        vocabulary=vocabulary,
    )
    # batch_size = 1
    # multi_step = 2
    # ensemble_dim = 1
    # vars = len(variables)
    # num_grid = 100
    # x = torch.rand((batch_size * multi_step, ensemble_dim, num_grid, vars))

    output = tokenizer(variable_metadata)
    expected_output_shape = (
        variable_metadata.param_ids.shape[0],
        emb_dim,
    )

    assert output.shape == expected_output_shape


def test_vertical_tokenizer_masking(
    vocabulary: VariableVocabulary,
    variable_metadata: DomainVariableMetadata,
    emb_dim: int,
) -> None:
    """Verify that variables without a vertical level receive zero embeddings."""
    device = "cpu"
    dtype = torch.float32
    # forcing variable cos_latitude is included in vocabulary.
    # no statistics, verticals, etc.. hence zero embedding.

    tokenizer = VerticalTokenizer(
        emb_dim=emb_dim,
        vocabulary=vocabulary,
    )
    output = tokenizer(variable_metadata)

    # [2t,t_850, tp, cos_latitude] -> has_vertical_level mask -> [True, True, True, False]
    # fetch forcings (inverse) -> ~has_vertical_level -> [False, False, False, True]

    expected_embedding_forcing = torch.zeros(
        (sum(~variable_metadata.has_vertical_level), emb_dim),
        device=device,
        dtype=dtype,
    )
    forcing_embedding = output[~variable_metadata.has_vertical_level]
    torch.testing.assert_close(expected_embedding_forcing, forcing_embedding)


def test_temporal_tokenizer_masking(
    vocabulary: VariableVocabulary,
    variable_metadata: DomainVariableMetadata,
    emb_dim: int,
) -> None:
    """Verify that variables without a temporal window receive zero embeddings."""
    device = "cpu"
    dtype = torch.float32
    # forcing variable cos_latitude is included in vocabulary.
    # no statistics, verticals, etc.. hence zero embedding.

    tokenizer = TemporalTokenizer(
        emb_dim=emb_dim,
        vocabulary=vocabulary,
    )
    output = tokenizer(variable_metadata)

    # [2t,t_850, tp, cos_latitude] -> has_vertical_level mask -> [True, True, True, False]
    # fetch forcings (inverse) -> ~has_vertical_level -> [False, False, False, True]

    expected_embedding_forcing = torch.zeros(
        (sum(~variable_metadata.has_temporal_window), emb_dim),
        device=device,
        dtype=dtype,
    )
    forcing_embedding = output[~variable_metadata.has_temporal_window]
    torch.testing.assert_close(expected_embedding_forcing, forcing_embedding)


def test_vertical_tokenizer_statistics(
    vocabulary: VariableVocabulary,
    emb_dim: int,
) -> None:
    """Verify vocabulary-derived vertical means and standard deviations."""
    device = "cpu"
    dtype = torch.float32

    tokenizer = VerticalTokenizer(
        emb_dim=emb_dim,
        vocabulary=vocabulary,
    )
    stdev = tokenizer.vertical_stds
    mean = tokenizer.vertical_means

    expected_mean = torch.tensor([1.0, 850.0], dtype=dtype, device=device)
    expected_std = torch.tensor([1.0, 1.0], dtype=dtype, device=device)

    torch.testing.assert_close(expected_mean, mean)
    torch.testing.assert_close(expected_std, stdev)


def test_temporal_tokenizer_statistics(
    vocabulary: VariableVocabulary,
    emb_dim: int,
) -> None:
    """Verify vocabulary-derived temporal means and standard deviations."""
    device = "cpu"
    dtype = torch.float32

    tokenizer = TemporalTokenizer(
        emb_dim=emb_dim,
        vocabulary=vocabulary,
    )
    # inst == instantenous
    # variables = [2t (inst), t_850(inst), tp(accum), cos_latitude(inst)]
    # temporal_window = [0,0,1800,0]
    # has_temporal_operator = [False,False,False,True]
    # ids = [1,1,0,-1] {accum: 0, inst: 1} - alphabetically e.g temporal_operator_to_id
    # num_categories = len(temporal_operator_to_id) = 2

    stdev = tokenizer.temporal_stds
    mean = tokenizer.temporal_means
    expected_mean = torch.tensor([1800.0, 0.0], dtype=dtype, device=device)
    expected_std = torch.tensor([1.0, 1.0], dtype=dtype, device=device)

    torch.testing.assert_close(expected_mean, mean)
    torch.testing.assert_close(expected_std, stdev)


@pytest.mark.parametrize(
    "tokenizer_cls",
    [VerticalTokenizer, TemporalTokenizer],
)
def test_continuous_tokenizer_subset_consistency(
    tokenizer_cls: type[VerticalTokenizer | TemporalTokenizer],
    metadata: Mapping[str, object],
    vocabulary: VariableVocabulary,
    emb_dim: int,
) -> None:
    """Verify that choosing a subset does not change retained continuous metadata embeddings."""
    device = "cpu"
    dtype = torch.float32

    tokenizer = tokenizer_cls(
        emb_dim=emb_dim,
        vocabulary=vocabulary,
    )
    all_variables = list(metadata.keys())
    variables_subset = all_variables[::2]  # choose every second variable
    all_variable_index_subset = [all_variables.index(name) for name in variables_subset]

    variable_metadata_full = vocabulary.get_variables(
        names=all_variables, device=device
    )
    variable_metadata_subset = vocabulary.get_variables(
        names=variables_subset, device=device
    )

    output_full = tokenizer(variable_metadata=variable_metadata_full)
    output_subset = tokenizer(variable_metadata=variable_metadata_subset)

    torch.testing.assert_close(output_full[all_variable_index_subset], output_subset)


@pytest.mark.parametrize(
    "fusion_cls",
    [AdditiveFusion, ConcatFusion, MLPFusion],
)
def test_metadata_fusion_shape(
    fusion_cls: type[AdditiveFusion | ConcatFusion | MLPFusion],
    variables: list[str],
    emb_dim: int,
) -> None:
    """Verify that fusing three metadata components preserves the embedding dimension."""
    device = "cpu"
    dtype = torch.float32

    fusion = (
        AdditiveFusion()
        if fusion_cls is AdditiveFusion
        else fusion_cls(emb_dim=emb_dim, num_components=3)
    )

    num_components = 3  # categorical, temporal, vertical
    tokens = [
        torch.zeros((len(variables), emb_dim), device=device, dtype=dtype)
    ] * num_components

    result_token = fusion(tokens=tokens)

    assert result_token.shape == (len(variables), emb_dim)


@pytest.mark.parametrize(
    "fusion_cls",
    [AdditiveFusion, ConcatFusion, MLPFusion],
)
def test_token_fusion_shape(
    fusion_cls: type[AdditiveFusion | ConcatFusion | MLPFusion],
    x: Tensor,
    emb_dim: int,
    variables: list[str],
) -> None:
    """Verify that physical and metadata fusion supports broadcasting across input axes."""
    device = "cpu"
    dtype = torch.float32

    num_components = 2  # metadata_token, x_tokens (e.g data input tokenized)

    fusion = (
        AdditiveFusion()
        if fusion_cls is AdditiveFusion
        else fusion_cls(emb_dim=emb_dim, num_components=num_components)
    )

    metadata_tokens = torch.zeros((len(variables), emb_dim), device=device, dtype=dtype)

    x_tokens = torch.rand(*x.shape, emb_dim)

    token_list = [metadata_tokens, x_tokens]

    result_token = fusion(tokens=token_list)
    expected_shape = (*x.shape, emb_dim)

    assert expected_shape == result_token.shape


def test_additive_fusion_values(x: Tensor, variables: list[str], emb_dim: int) -> None:
    """Verify that additive fusion returns the expected broadcasted element-wise sum."""
    device = "cpu"
    dtype = torch.float32

    fusion = AdditiveFusion()

    metadata_tokens = torch.ones((len(variables), emb_dim), device=device, dtype=dtype)

    x_tokens = x.unsqueeze(-1)

    token_list = [metadata_tokens, x_tokens]

    result_token = fusion(tokens=token_list)
    expected_additive_fusion = x_tokens + metadata_tokens

    torch.testing.assert_close(result_token, expected_additive_fusion)


def test_additive_fusion_single_tensor() -> None:
    """Verify that additive fusion of a single tensor leaves it unchanged."""
    device = "cpu"
    dtype = torch.float32

    fusion = AdditiveFusion()

    x_tokens = torch.rand((1, 2, 1, 4, 4, 16))

    token_list = [x_tokens]

    result_token = fusion(tokens=token_list)

    torch.testing.assert_close(result_token, x_tokens)


@pytest.mark.parametrize(
    "fusion_cls",
    [AdditiveFusion, ConcatFusion, MLPFusion],
)
def test_fusion_gradients(
    fusion_cls: type[AdditiveFusion | ConcatFusion | MLPFusion],
    emb_dim: int,
) -> None:
    """Verify finite, nonzero gradients for all input embeddings during fusion."""
    device = "cpu"
    dtype = torch.float32

    num_components = 3  # categorical, vertical and surface
    # enable gradient
    metadata_tokens = [
        torch.rand(
            num_components, emb_dim, device=device, dtype=dtype, requires_grad=True
        )
        for _ in range(num_components)
    ]

    fusion = (
        AdditiveFusion()
        if fusion_cls is AdditiveFusion
        else fusion_cls(emb_dim=emb_dim, num_components=num_components)
    )

    fused_token = fusion(metadata_tokens)

    loss = fused_token.sum()
    loss.backward()

    for token in metadata_tokens:
        assert token.grad is not None
        assert token.grad.shape == token.shape
        assert torch.isfinite(token.grad).all()
        assert (token.grad != 0).any()


def test_fourier_encoding_shape(x: Tensor, emb_dim: int) -> None:
    """Verify that Fourier encoding maps each scalar to the configured embedding dimension."""
    fourier_enc = FourierEncoding(emb_dim)
    expected_shape = (*x.shape, emb_dim)
    output = fourier_enc(x.unsqueeze(dim=-1))
    assert expected_shape == output.shape


def test_fourier_encoding_zero(x_zeros: Tensor, emb_dim: int) -> None:
    """Verify that zero-valued coordinates produce zero sine and unit cosine features."""
    half_dim = emb_dim // 2
    fourier_enc = FourierEncoding(emb_dim)

    output = fourier_enc(x_zeros.unsqueeze(dim=-1))

    # fourier encoding creates list of angles [torch.sin(angles), torch.cos(angles)]
    # where angles = 2 * math.pi * x * self.frequencies if x = tensor of zeros
    # and frequencies has length emb_dim // 2, so first half is zero and second half
    # is tensor of ones.
    expected_shape = (*x_zeros.shape, half_dim)
    expected_sine_part = torch.zeros(expected_shape)
    expected_cosine_part = torch.ones(expected_shape)

    torch.testing.assert_close(expected_sine_part, output[..., :half_dim])
    torch.testing.assert_close(expected_cosine_part, output[..., half_dim:])


def test_fourier_encoding_bounds(x: Tensor, emb_dim: int) -> None:
    """Verify that sine and cosine features remain within the interval [-1, 1]."""
    fourier_enc = FourierEncoding(emb_dim)
    output = fourier_enc(x.unsqueeze(dim=-1))

    # fourier encoding creates list of angles [torch.sin(angles), torch.cos(angles)]
    # where angles = 2 * math.pi * x * self.frequencies if x = tensor of zeros
    # and frequencies has length emb_dim // 2, so first half is zero and second half
    # is tensor of ones.
    assert output.min() >= -1.0
    assert output.max() <= 1.0


def test_fourier_encoding_frequencies(emb_dim: int) -> None:
    """Verify logarithmic frequency spacing between the provided bounds."""
    MIN_FREQ = 1.0
    MAX_FREQ = 10.0

    fourier_enc = FourierEncoding(
        emb_dim, min_frequency=MIN_FREQ, max_frequency=MAX_FREQ
    )

    expected_frequency = 10 ** torch.linspace(
        math.log10(MIN_FREQ), math.log10(MAX_FREQ), emb_dim // 2
    )

    torch.testing.assert_close(fourier_enc.frequencies, expected_frequency)


@pytest.mark.parametrize("emb_dim", [0, -2, 3, 15])
def test_fourier_encoding_invalid_dimension(emb_dim: int) -> None:
    """Verify rejection of non-positive and odd Fourier embedding dimensions."""

    with pytest.raises(
        AssertionError, match=f"received invalid emb_dim, got {emb_dim}"
    ):
        FourierEncoding(emb_dim)


@pytest.mark.parametrize(
    "min_frequency,max_frequency",
    [
        (None, 10.0),
        (0.1, None),
        (-1.0, 10.0),
        (10.0, 0.1),
        (1.0, 1.0),
    ],
)
def test_fourier_encoding_invalid_frequencies(
    emb_dim: int,
    min_frequency: float | None,
    max_frequency: float | None,
) -> None:
    """Verify rejection of incomplete, non-positive or incorrectly ordered frequency bounds."""
    with pytest.raises(
        (AssertionError, ValueError),
    ):
        FourierEncoding(emb_dim, min_frequency, max_frequency)
