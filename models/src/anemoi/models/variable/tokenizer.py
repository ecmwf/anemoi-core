import math
from abc import ABC
from abc import abstractmethod
from functools import cached_property
from typing import Optional

import torch
from torch import Tensor
from torch import nn

from .variable_vocabular import DomainVariableMetadata, VariableVocabulary


class BaseTokenizer(nn.Module, ABC):
    """Base class for tokenization of physical variables and their metadata.

    Defines a common interface for producing variable-specific metadata
    embeddings and combining them with scalar physical values. The embedding
    dimension is shared across variables, regardless of the number of
    variables selected from the vocabulary.

    Parameters
    ----------
    vocabulary : VariableVocabulary
        Vocabulary defining the supported variables and their metadata.
    emb_dim : int
        Dimension of each variable embedding.
    """

    def __init__(self, vocabulary: VariableVocabulary, emb_dim: int):
        super().__init__()
        assert isinstance(vocabulary, VariableVocabulary)
        assert isinstance(emb_dim, int) and emb_dim > 0

        self.vocabulary = vocabulary
        self.emb_dim = emb_dim

    @abstractmethod
    def tokenize_metadata(
        self, variables: list[str], variable_metadata: DomainVariableMetadata
    ) -> Tensor:
        """Encode metadata for the selected variables independently of physical values.

        Parameters
        ----------
        variables : list[str]
            Names of the selected variables in their desired order.
        variable_metadata : DomainVariableMetadata
            Metadata for the selected variables, aligned with ``variables``.

        Returns
        -------
        Tensor
            Variable-specific metadata embeddings with shape
            ``(num_variables, emb_dim)``.
        """
        ...

    @abstractmethod
    def forward(
        self,
        x: Tensor,
        variables: list[str],
        variable_metadata: DomainVariableMetadata,
    ) -> Tensor:
        """Encode scalar physical values together with their variable metadata.

        Parameters
        ----------
        x : Tensor
            Physical values with shape
            ``(batch, time, ensemble, grid, num_variables)``.
        variables : list[str]
            Variable names in the order of the final dimension of ``x``.
        variable_metadata : DomainVariableMetadata
            Metadata aligned with the selected variables.

        Returns
        -------
        Tensor
            Physical variable embeddings with shape
            ``(batch, time, ensemble, grid, num_variables, emb_dim)``.
        """
        ...


class BaseContinuousTokenizer(nn.Module, ABC):
    """Base class for embedding continuous variable metadata.

    Provides category-specific normalization of scalar metadata, followed by
    a configurable encoder and layer normalization. Category statistics are
    calculated from distinct valid coordinate values, avoiding dependence
    on the number of variables sharing a coordinate.

    Parameters
    ----------
    emb_dim : int
        Output embedding dimension.
    encoder : nn.Module, optional
        Encoder mapping scalar inputs with shape ``(..., 1)`` to embeddings
        with shape ``(..., emb_dim)``. Defaults to a two-layer MLP with a
        GELU activation.

    Notes
    -----
    These statistics describe metadata coordinates, such as vertical levels
    and temporal windows, rather than the distribution of physical data.
    Subclasses determine which categories and metadata fields to use.
    """

    def __init__(self, emb_dim: int, encoder: Optional[nn.Module] = None) -> None:
        super().__init__()

        self.emb_dim = emb_dim

        self.encoder = (
            encoder if encoder is not None else self._default_continuous_encoder()
        )

        self.normalize = nn.LayerNorm(self.emb_dim)

    @staticmethod
    def _calculate_mean(
        values: Tensor,
        ids: Tensor,
        mask: Tensor,
        num_categories: int,
    ) -> Tensor:
        """Calculate the mean of distinct valid values within each category.

        Parameters
        ----------
        values : Tensor
            Continuous metadata values with shape ``(num_variables,)``.
        ids : Tensor
            Integer category IDs with shape ``(num_variables,)``.
        mask : Tensor
            Boolean mask indicating valid metadata values.
        num_categories : int
            Number of categories, indexed from zero.

        Returns
        -------
        Tensor
            Category means with shape ``(num_categories,)``. Categories
            without valid values receive a mean of zero.
        """
        means = values.new_zeros(num_categories)

        for idx in range(num_categories):
            selected = values[(ids == idx) & mask].unique()

            if selected.numel() > 0:
                means[idx] = selected.mean()

        return means

    @staticmethod
    def _calculate_stdev(
        values: Tensor,
        ids: Tensor,
        mask: Tensor,
        num_categories: int,
    ) -> Tensor:
        """Calculate the population standard deviation of distinct valid values.

        Parameters
        ----------
        values : Tensor
            Continuous metadata values with shape ``(num_variables,)``.
        ids : Tensor
            Integer category IDs with shape ``(num_variables,)``.
        mask : Tensor
            Boolean mask indicating valid metadata values.
        num_categories : int
            Number of categories, indexed from zero.

        Returns
        -------
        Tensor
            Category standard deviations with shape ``(num_categories,)``.
            Categories with fewer than two distinct valid values or zero
            variance receive a standard deviation of one.
        """
        stds = values.new_ones(num_categories)

        for idx in range(num_categories):
            selected = values[(ids == idx) & mask].unique()

            if selected.numel() > 1:
                std = selected.std(unbiased=False)
                stds[idx] = std if std > 0 else 1.0

        return stds

    @staticmethod
    def _normalize_continuous(
        values: Tensor,
        ids: Tensor,
        mask: Tensor,
        means: Tensor,
        stds: Tensor,
    ) -> Tensor:
        """Standardize continuous metadata using its category statistics.

        Parameters
        ----------
        values : Tensor
            Continuous metadata values with shape ``(num_variables,)``.
        ids : Tensor
            Integer category IDs aligned with ``values``.
        mask : Tensor
            Boolean mask indicating valid metadata values.
        means : Tensor
            Category means with shape ``(num_categories,)``.
        stds : Tensor
            Positive category standard deviations with shape
            ``(num_categories,)``.

        Returns
        -------
        Tensor
            Normalized metadata with the same shape as ``values``.
            Masked entries and entries with negative category IDs are
            assigned zero.
        """
        valid = mask & (ids >= 0)

        normalized = torch.zeros_like(values)

        normalized[valid] = (values[valid] - means[ids[valid]]) / stds[ids[valid]]

        return normalized

    def _default_continuous_encoder(self) -> nn.Module:
        """Construct the default MLP mapping scalar metadata to embeddings."""
        return nn.Sequential(
            nn.Linear(1, self.emb_dim), nn.GELU(), nn.Linear(self.emb_dim, self.emb_dim)
        )

    @abstractmethod
    def forward(self, variable_metadata: DomainVariableMetadata) -> Tensor:
        """Encode continuous metadata for each selected variable.

        Parameters
        ----------
        variable_metadata : DomainVariableMetadata
            Metadata for the selected variables, in their desired order.

        Returns
        -------
        Tensor
            Continuous metadata embeddings with shape
            ``(num_variables, emb_dim)``.
        """
        ...


class BaseFusion(nn.Module, ABC):
    """Base class for combining multiple embeddings.

    Fusion mechanisms operate on broadcast-compatible tensors and return a
    single embedding representation for each broadcasted position. This
    supports combining metadata embeddings with spatially and temporally
    varying physical value embeddings.
    """

    @abstractmethod
    def forward(self, tokens: list[Tensor]) -> Tensor:
        """Fuse a non-empty sequence of embeddings.

        Parameters
        ----------
        tokens : list[Tensor]
            Embedding tensors with broadcast-compatible shapes and a
            compatible final embedding dimension.

        Returns
        -------
        Tensor
            Fused embeddings with broadcasted leading dimensions and the
            embedding dimension defined by the fusion mechanism.
        """
        ...


class CategoricalTokenizer(nn.Module):
    """Encode categorical variable metadata using learnable embeddings.

    Combines embeddings of physical parameter identity, vertical coordinate
    type, temporal operator and forcing identity through element-wise
    addition. Physical variables share embedding tables across their
    corresponding categorical attributes, while forcings have separate
    identity embeddings.

    Parameters
    ----------
    vocabulary : VariableVocabulary
        Vocabulary defining the categorical IDs and supported forcings.
    emb_dim : int
        Dimension of each categorical embedding.

    Notes
    -----
    Metadata IDs are shifted by one before embedding lookup. The reserved
    index zero represents an absent attribute (ID -1) and corresponds to
    a padding embedding. Forcing IDs are assigned deterministically by
    sorting the forcing names in the vocabulary.
    """

    def __init__(self, vocabulary, emb_dim):
        super().__init__()

        self.vocabulary = vocabulary
        self.num_parameters = len(self.vocabulary.param_to_id)
        self.num_vertical_types = len(self.vocabulary.vertical_type_to_id)
        self.num_temporal_operators = len(self.vocabulary.temporal_operator_to_id)

        # Shift IDs by 1 so that physical metadata IDs for forcings (-1)
        # and forcing IDs for physical variables (-1) map to the
        # reserved padding index (0).

        # categorical encoding
        self.encode_param_id = nn.Embedding(
            self.num_parameters
            + 1,  # accomodate for forcings due to represented as -1 in vocab
            embedding_dim=emb_dim,
            padding_idx=0,
        )
        self.encode_vertical_type_id = nn.Embedding(
            self.num_vertical_types
            + 1,  # accomodate for forcings due to represented as -1 in vocab
            embedding_dim=emb_dim,
            padding_idx=0,
        )
        self.encode_temporal_operator_id = nn.Embedding(
            self.num_temporal_operators
            + 1,  # accomodate for forcings due to represented as -1 in vocab
            embedding_dim=emb_dim,
            padding_idx=0,
        )

        self.encode_forcing = nn.Embedding(
            len(self.forcing_to_id) + 1,
            embedding_dim=emb_dim,
            padding_idx=0,
        )

    @cached_property
    def forcing_to_id(self) -> dict[str, int]:
        """Map forcing variable names to consecutive IDs in alphabetical order."""
        return {
            name: idx
            for idx, name in enumerate(
                sorted(
                    name
                    for name, spec in self.vocabulary.specification_by_name.items()
                    if spec.kind == "forcing"
                )
            )
        }

    def get_forcing_ids(
        self,
        variables: list[str],
        device: torch.device,
    ) -> Tensor:
        """Return forcing IDs in the order of the selected variables.

        Parameters
        ----------
        variables : list[str]
            Selected variable names.
        device : torch.device
            Device on which to create the ID tensor.

        Returns
        -------
        Tensor
            Integer forcing IDs with shape ``(num_variables,)`` and dtype
            ``torch.long``. Names absent from the forcing mapping receive -1.
        """
        return torch.tensor(
            [self.forcing_to_id.get(name, -1) for name in variables],
            dtype=torch.long,
            device=device,
        )

    def forward(
        self,
        variables: list[str],
        variable_metadata: DomainVariableMetadata,
    ) -> Tensor:
        """Combine the applicable categorical metadata embeddings.

        Parameters
        ----------
        variables : list[str]
            Names of the selected variables, in the desired output order.
        variable_metadata : DomainVariableMetadata
            Categorical metadata aligned with ``variables``.

        Returns
        -------
        Tensor
            Categorical embeddings with shape
            ``(num_variables, emb_dim)``.
        """
        # Categorical
        token_param_ids = self.encode_param_id(variable_metadata.param_ids + 1)
        token_vertical_type_ids = self.encode_vertical_type_id(
            variable_metadata.vertical_type_ids + 1
        )
        token_temporal_ids = self.encode_temporal_operator_id(
            variable_metadata.temporal_operator_ids + 1
        )

        forcing_ids = self.get_forcing_ids(
            variables=variables,
            device=variable_metadata.param_ids.device,
        )
        token_forcings = self.encode_forcing(forcing_ids + 1)

        return (
            token_param_ids
            + token_vertical_type_ids
            + token_forcings
            + token_temporal_ids
        )


class TemporalTokenizer(BaseContinuousTokenizer):
    """Encode continuous temporal metadata for physical variables.

    Temporal windows are standardized separately for each temporal operator
    using statistics derived from the complete vocabulary. Normalized windows
    are then encoded and layer-normalized. Variables without a temporal
    window receive zero embeddings.

    Parameters
    ----------
    emb_dim : int
        Output embedding dimension.
    vocabulary : VariableVocabulary
        Vocabulary used to calculate temporal normalization statistics.
    temporal_encoder : nn.Module, optional
        Encoder mapping scalar temporal coordinates to embeddings of
        dimension ``emb_dim``. Defaults to the continuous tokenizer MLP.

    Notes
    -----
    Normalization statistics are registered as buffers and remain fixed
    during forward passes. Selecting a subset of variables therefore does
    not change the normalization of the retained temporal windows.
    """

    def __init__(
        self,
        emb_dim: int,
        vocabulary: VariableVocabulary,
        temporal_encoder: Optional[nn.Module] = None,
    ) -> None:
        super().__init__(emb_dim=emb_dim, encoder=temporal_encoder)

        self.vocabulary = vocabulary
        metadata = self.vocabulary.get_variables(
            list(self.vocabulary.specification_by_name)
        )
        temporal_args = (
            metadata.temporal_windows,
            metadata.temporal_operator_ids,
            metadata.has_temporal_window,
            len(self.vocabulary.temporal_operator_to_id),
        )

        self.register_buffer("temporal_means", self._calculate_mean(*temporal_args))
        self.register_buffer("temporal_stds", self._calculate_stdev(*temporal_args))

    def forward(self, variable_metadata: DomainVariableMetadata) -> Tensor:
        """Encode temporal windows using operator-specific normalization.

        Parameters
        ----------
        variable_metadata : DomainVariableMetadata
            Metadata containing temporal windows, temporal operator IDs
            and a mask indicating the presence of temporal windows.

        Returns
        -------
        Tensor
            Temporal embeddings with shape ``(num_variables, emb_dim)``.
            Variables without a temporal window receive zero embeddings.
        """
        normalized_temporal = self._normalize_continuous(
            values=variable_metadata.temporal_windows,
            ids=variable_metadata.temporal_operator_ids,
            mask=variable_metadata.has_temporal_window,
            means=self.temporal_means,
            stds=self.temporal_stds,
        )

        dtype = self.normalize.weight.dtype

        token_temporal = self.encoder(normalized_temporal.unsqueeze(-1).to(dtype=dtype))

        token_temporal = self.normalize(token_temporal)

        token_temporal = token_temporal.masked_fill(
            ~variable_metadata.has_temporal_window.unsqueeze(-1),
            0.0,
        )

        return token_temporal


class VerticalTokenizer(BaseContinuousTokenizer):
    """Encode continuous vertical metadata for physical variables.

    Vertical levels are standardized separately for each vertical coordinate
    type using statistics derived from the complete vocabulary. Normalized
    levels are then encoded and layer-normalized. Variables without a
    vertical level receive zero embeddings.

    Parameters
    ----------
    emb_dim : int
        Output embedding dimension.
    vocabulary : VariableVocabulary
        Vocabulary used to calculate vertical normalization statistics.
    vertical_encoder : nn.Module, optional
        Encoder mapping scalar vertical coordinates to embeddings of
        dimension ``emb_dim``. Defaults to the continuous tokenizer MLP.

    Notes
    -----
    Category-specific normalization supports vertical coordinate types with
    different numerical scales, such as pressure and height above ground.
    Statistics are registered as buffers and remain fixed during forward
    passes, including when only a subset of variables is selected.
    """

    def __init__(
        self,
        emb_dim: int,
        vocabulary: VariableVocabulary,
        vertical_encoder: Optional[nn.Module] = None,
    ):
        super().__init__(emb_dim=emb_dim, encoder=vertical_encoder)

        self.vocabulary = vocabulary
        metadata = self.vocabulary.get_variables(
            list(self.vocabulary.specification_by_name)
        )

        vertical_args = (
            metadata.vertical_levels,
            metadata.vertical_type_ids,
            metadata.has_vertical_level,
            len(self.vocabulary.vertical_type_to_id),
        )

        self.register_buffer("vertical_means", self._calculate_mean(*vertical_args))
        self.register_buffer("vertical_stds", self._calculate_stdev(*vertical_args))

    def forward(self, variable_metadata: DomainVariableMetadata) -> Tensor:
        """Encode vertical levels using coordinate-type-specific normalization.

        Parameters
        ----------
        variable_metadata : DomainVariableMetadata
            Metadata containing vertical levels, vertical coordinate type IDs
            and a mask indicating the presence of vertical levels.

        Returns
        -------
        Tensor
            Vertical embeddings with shape ``(num_variables, emb_dim)``.
            Variables without a vertical level receive zero embeddings.
        """
        normalized_vertical_levels = self._normalize_continuous(
            values=variable_metadata.vertical_levels,
            ids=variable_metadata.vertical_type_ids,
            mask=variable_metadata.has_vertical_level,
            means=self.vertical_means,
            stds=self.vertical_stds,
        )

        dtype = self.normalize.weight.dtype

        token_vertical = self.encoder(
            normalized_vertical_levels.unsqueeze(-1).to(dtype=dtype)
        )

        token_vertical = self.normalize(token_vertical)

        token_vertical = token_vertical.masked_fill(
            ~variable_metadata.has_vertical_level.unsqueeze(-1),
            0.0,
        )

        return token_vertical


class AdditiveFusion(BaseFusion):
    """Combine embeddings through element-wise addition.

    Uses broadcasting to combine embeddings with different but compatible
    leading dimensions. The operation has no trainable parameters and a
    single input tensor is returned unchanged.
    """

    def forward(self, tokens: list[Tensor]) -> Tensor:
        """Sum the supplied embeddings using standard broadcasting rules.

        Parameters
        ----------
        tokens : list[Tensor]
            Non-empty list of broadcast-compatible embedding tensors.

        Returns
        -------
        Tensor
            Element-wise sum with the common broadcasted shape.
        """
        return sum(tokens[1:], tokens[0])


class ConcatFusion(BaseFusion):
    """Fuse embeddings by concatenation and learned linear projection.

    Embedding tensors are first broadcast to a common shape, concatenated
    along the final dimension and projected back to the embedding dimension.
    The order of the input components determines their positions in the
    concatenated representation.

    Parameters
    ----------
    emb_dim : int
        Embedding dimension of each component and the fused output.
    num_components : int
        Number of embeddings to concatenate.
    """

    def __init__(
        self,
        emb_dim: int,
        num_components: int,
    ) -> None:
        super().__init__()

        self.projection = nn.Linear(
            num_components * emb_dim,
            emb_dim,
        )

    def forward(self, tokens: list[Tensor]) -> Tensor:
        """Broadcast, concatenate and linearly project the input embeddings.

        Parameters
        ----------
        tokens : list[Tensor]
            List of ``num_components`` tensors with broadcast-compatible
            leading dimensions and final dimension ``emb_dim``.

        Returns
        -------
        Tensor
            Fused embeddings with broadcasted leading dimensions and final
            dimension ``emb_dim``.
        """
        tokens = torch.broadcast_tensors(*tokens)

        return self.projection(torch.cat(tokens, dim=-1))


class MLPFusion(BaseFusion):
    """Fuse embeddings through concatenation and nonlinear projection.

    Embedding tensors are broadcast to a common shape and concatenated
    along their final dimension. A two-layer MLP with a GELU activation
    maps the concatenated representation to the common embedding dimension.

    Parameters
    ----------
    emb_dim : int
        Embedding dimension of each component and the fused output.
    num_components : int
        Number of embeddings to concatenate.
    """

    def __init__(
        self,
        emb_dim: int,
        num_components: int,
    ) -> None:
        super().__init__()

        self.projection = nn.Sequential(
            nn.Linear(num_components * emb_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, tokens: list[Tensor]) -> Tensor:
        """Broadcast, concatenate and nonlinearly project the input embeddings.

        Parameters
        ----------
        tokens : list[Tensor]
            List of ``num_components`` tensors with broadcast-compatible
            leading dimensions and final dimension ``emb_dim``.

        Returns
        -------
        Tensor
            Fused embeddings with broadcasted leading dimensions and final
            dimension ``emb_dim``.
        """
        tokens = torch.broadcast_tensors(*tokens)

        return self.projection(torch.cat(tokens, dim=-1))


class PhysicalTokenizer(BaseTokenizer):
    """Tokenize scalar physical values together with variable-specific metadata.

    Combines categorical, vertical and temporal metadata into one embedding
    per selected variable. Physical values are separately mapped to the
    same embedding dimension and fused with the corresponding metadata
    embeddings across the batch, time, ensemble and spatial dimensions.

    Parameters
    ----------
    vocabulary : VariableVocabulary
        Vocabulary defining the supported variables and their metadata.
    emb_dim : int
        Dimension of each output variable embedding.
    categorical_tokenizer : CategoricalTokenizer
        Tokenizer for categorical variable attributes.
    vertical_tokenizer : BaseContinuousTokenizer
        Tokenizer for continuous vertical metadata.
    temporal_tokenizer : BaseContinuousTokenizer
        Tokenizer for continuous temporal metadata.
    value_encoder : nn.Module, optional
        Encoder mapping scalar physical values with shape ``(..., 1)``
        to embeddings with shape ``(..., emb_dim)``. Defaults to a linear
        projection.
    metadata_fusion : BaseFusion, optional
        Fusion mechanism combining the three metadata components. Defaults
        to additive fusion.
    token_fusion : BaseFusion, optional
        Fusion mechanism combining physical and metadata embeddings.
        Defaults to additive fusion.

    Notes
    -----
    With pointwise encoders and fusion mechanisms, tokenization is performed
    independently for each variable and position. The same tokenizer can
    therefore be used with different subsets and orderings of variables
    from the vocabulary.

    Metadata-only embeddings can also be obtained via
    ``tokenize_metadata`` and used as queries for variable-conditioned
    decoding. The caller determines which variables to encode.
    """

    def __init__(
        self,
        vocabulary: VariableVocabulary,
        emb_dim: int,
        categorical_tokenizer: CategoricalTokenizer,
        vertical_tokenizer: BaseContinuousTokenizer,
        temporal_tokenizer: BaseContinuousTokenizer,
        value_encoder: Optional[nn.Module] = None,
        metadata_fusion: Optional[BaseFusion] = None,
        token_fusion: Optional[BaseFusion] = None,
    ) -> None:

        super().__init__(vocabulary, emb_dim)

        self.categorical_tokenizer = categorical_tokenizer
        self.vertical_tokenizer = vertical_tokenizer
        self.temporal_tokenizer = temporal_tokenizer
        self.value_encoder = (
            value_encoder if value_encoder is not None else nn.Linear(1, self.emb_dim)
        )

        self.metadata_fusion = (
            metadata_fusion if metadata_fusion is not None else AdditiveFusion()
        )

        self.token_fusion = (
            token_fusion if token_fusion is not None else AdditiveFusion()
        )

    def tokenize_metadata(
        self, variables: list[str], variable_metadata: DomainVariableMetadata
    ) -> Tensor:
        """Construct variable-specific metadata embeddings without physical values.

        The categorical, vertical and temporal components are combined using
        the configured metadata fusion mechanism.

        Parameters
        ----------
        variables : list[str]
            Names of the selected variables, in the desired output order.
        variable_metadata : DomainVariableMetadata
            Metadata for the selected variables, aligned with ``variables``.

        Returns
        -------
        Tensor
            Fused metadata embeddings with shape
            ``(num_variables, emb_dim)``.
        """
        categorical_tokens = self.categorical_tokenizer(
            variables=variables, variable_metadata=variable_metadata
        )

        vertical_tokens = self.vertical_tokenizer(variable_metadata=variable_metadata)

        temporal_tokens = self.temporal_tokenizer(variable_metadata=variable_metadata)

        return self.metadata_fusion(
            [categorical_tokens, vertical_tokens, temporal_tokens]
        )

    def forward(
        self, x: Tensor, variables: list[str], variable_metadata: DomainVariableMetadata
    ) -> Tensor:
        """Encode and fuse physical values with their aligned variable metadata.

        Metadata embeddings are calculated once for the selected variables
        and broadcast over the batch, time, ensemble and spatial dimensions
        during fusion.

        Parameters
        ----------
        x : Tensor
            Physical values with shape
            ``(batch, time, ensemble, grid, num_variables)``.
        variables : list[str]
            Names of the variables in the order of the final dimension
            of ``x``.
        variable_metadata : DomainVariableMetadata
            Metadata for the selected variables, aligned with ``variables``.

        Returns
        -------
        Tensor
            Physical variable embeddings with shape
            ``(batch, time, ensemble, grid, num_variables, emb_dim)``.

        Raises
        ------
        AssertionError
            If the number of input variables differs from the number of
            supplied variable names.
        """
        assert x.shape[-1] == len(variables), (
            f"Expected {len(variables)} input variables, " f"got {x.shape[-1]}."
        )

        metadata_tokens = self.tokenize_metadata(
            variables=variables, variable_metadata=variable_metadata
        )

        x_tokens = self.value_encoder(x.unsqueeze(dim=-1))

        return self.token_fusion([x_tokens, metadata_tokens.to(x_tokens.dtype)])


class FourierEncoding(nn.Module):
    """Encode scalar coordinates using sinusoidal Fourier features.

    Each scalar is multiplied by a set of frequencies and converted to
    sine and cosine components. The features are concatenated to produce
    an embedding of the requested dimension.

    Parameters
    ----------
    emb_dim : int
        Positive, even output embedding dimension. Half of the components
        are sine features and half are cosine features.
    min_frequency : float, optional
        Positive lower frequency bound. Must be provided together with
        ``max_frequency``.
    max_frequency : float, optional
        Upper frequency bound, strictly greater than ``min_frequency``.

    Notes
    -----
    With both bounds specified, frequencies are logarithmically spaced
    using ``emb_dim // 2`` samples. If both bounds are omitted, powers
    of two starting at one are used.

    Frequencies are stored as a non-trainable buffer. The default
    frequencies grow exponentially with the embedding dimension, so
    explicit bounds may be preferable for numerical stability.
    """

    def __init__(
        self,
        emb_dim: int,
        min_frequency: Optional[float] = None,
        max_frequency: Optional[float] = None,
    ) -> None:
        super().__init__()

        assert (
            emb_dim > 0 and emb_dim % 2 == 0
        ), f"received invalid emb_dim, got {emb_dim}"

        if min_frequency is None and max_frequency is None:
            frequencies = 2.0 ** torch.arange(
                emb_dim // 2,
                dtype=torch.float32,
            )

        elif min_frequency is not None and max_frequency is not None:
            msg = f"received invalid for min_frequency or max_frequency. Got min: {min_frequency} and max: {max_frequency}"
            assert 0 < min_frequency < max_frequency, msg

            frequencies = torch.logspace(
                math.log10(min_frequency),
                math.log10(max_frequency),
                emb_dim // 2,
            )

        else:
            raise ValueError("Both frequency bounds must be provided or omitted.")

        self.register_buffer("frequencies", frequencies)

    def forward(self, x: Tensor) -> Tensor:
        """Map scalar coordinates to concatenated sine and cosine features.

        Parameters
        ----------
        x : Tensor
            Scalar coordinates with shape ``(..., 1)``.

        Returns
        -------
        Tensor
            Fourier features with shape ``(..., emb_dim)``, with all
            sine components followed by the cosine components.
        """
        angles = 2 * math.pi * x * self.frequencies

        return torch.cat(
            [torch.sin(angles), torch.cos(angles)],
            dim=-1,
        )
