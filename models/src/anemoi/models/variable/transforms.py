# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from abc import ABC
from abc import abstractmethod
from collections.abc import Callable
from typing import Any

import einops
import torch
from torch import nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from .aggregators import BaseAggregator
from .aggregators import BaseDisaggregator
from .contextualizer import BaseContextualizer
from .strategy import BaseStrategy
from .tokenizer import BaseTokenizer
from .variable_vocabular import DomainVariableMetadata
from .variable_vocabular import VariableVocabulary


class BaseTransform(nn.Module, ABC):
    """Common configuration and execution helpers for variable transforms.

    Parameters
    ----------
    input_dim : int or None, optional
        Fixed input feature dimension, if applicable.
    output_dim : int or None, optional
        Fixed output feature dimension, if applicable.
    num_chunks : int, optional
        Number of spatial chunks, by default 1.
    activation_checkpointing : bool, optional
        Whether to checkpoint chunk computations during gradient-enabled
        training, by default False.

    Notes
    -----
    The input and output transforms define different tensor and dimension
    contracts. Their subclasses specify how the shared dimensions are
    interpreted and which axis is chunked.
    """

    def __init__(
        self,
        input_dim: int | None = None,
        output_dim: int | None = None,
        num_chunks: int = 1,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()

        for name, dim in (("input_dim", input_dim), ("output_dim", output_dim)):
            assert dim is None or (
                isinstance(dim, int) and not isinstance(dim, bool) and dim > 0
            ), f"{name} must be None or a positive integer, got {dim}."

        assert isinstance(
            activation_checkpointing, bool
        ), "activation_checkpointing must be a boolean."
        assert (
            isinstance(num_chunks, int)
            and not isinstance(num_chunks, bool)
            and num_chunks > 0
        ), f"num_chunks must be a positive integer, got {num_chunks}."

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_chunks = num_chunks
        self.activation_checkpointing = activation_checkpointing

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Tensor:
        """Apply the transform according to its subclass-specific contract."""
        ...

    def _validate_chunk_count(self, size: int, axis_name: str) -> None:
        """Ensure every chunk contains at least one spatial element."""
        assert (
            isinstance(self.num_chunks, int)
            and not isinstance(self.num_chunks, bool)
            and self.num_chunks > 0
        ), f"num_chunks must be a positive integer, got {self.num_chunks}."
        assert (
            self.num_chunks <= size
        ), f"The number of chunks must not exceed the {axis_name}."

    def _transform_chunks(
        self,
        x: Tensor,
        *,
        dim: int,
        transform: Callable[..., Tensor],
        **kwargs: Any,
    ) -> Tensor:
        """Apply an operation to spatial chunks and concatenate their outputs.

        Parameters
        ----------
        x : Tensor
            Input tensor to split along the given dimension.
        dim : int
            Independent spatial dimension along which to split and concatenate.
        transform : Callable[..., Tensor]
            Chunk operation accepting the input tensor as keyword ``x``.
            Its output must preserve the chunk axis and its ordering.
        **kwargs : Any
            Additional arguments shared by all chunks, including any
            trainable metadata embeddings.

        Returns
        -------
        Tensor
            Concatenated chunk outputs in their original spatial order.

        Notes
        -----
        The caller validates the chunk count before invoking this helper.
        Non-reentrant checkpointing supports parameter gradients even if
        the physical input itself does not require gradients.
        """
        chunks = (
            (x,)
            if self.num_chunks == 1
            else torch.tensor_split(x, self.num_chunks, dim=dim)
        )
        use_checkpoint = (
            self.training and self.activation_checkpointing and torch.is_grad_enabled()
        )

        outputs: list[Tensor] = []
        for chunk in chunks:
            if use_checkpoint:
                output = checkpoint(
                    transform,
                    x=chunk,
                    **kwargs,
                    use_reentrant=False,
                )
            else:
                output = transform(x=chunk, **kwargs)

            outputs.append(output)

        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=dim)


class BaseInputTransform(BaseTransform):
    """Build spatial encoder inputs from physical values and node attributes.

    The number of input variables is determined by the dataset. When fixed,
    ``output_dim`` describes the physical feature dimension per grid point
    and time step, excluding node attributes.
    """

    @abstractmethod
    def forward(
        self,
        x: Tensor,
        node_attributes_data: Tensor,
        variables: list[str],
    ) -> Tensor:
        """Build the encoder input for a dataset.

        Parameters
        ----------
        x : Tensor
            Physical values with shape
            ``(batch, time, ensemble, grid, num_variables)``.
        node_attributes_data : Tensor
            Spatial node attributes with shape
            ``(batch * ensemble * grid, num_attributes)``, in B/E/G order.
        variables : list[str]
            Variable names aligned with the last dimension of ``x``.

        Returns
        -------
        Tensor
            Encoder input with shape
            ``(batch * ensemble * grid, num_features)``, including node
            attributes.
        """
        ...

    @staticmethod
    def _validate_node_attributes(
        node_attributes_data: Tensor,
        expected_nodes: int,
        device: torch.device,
    ) -> None:
        """Validate the rank, node count and device of spatial attributes."""
        assert node_attributes_data.ndim == 2, "Expected node attributes shaped (N, A)."
        assert (
            node_attributes_data.shape[0] == expected_nodes
        ), f"Expected {expected_nodes} node attribute rows, got {node_attributes_data.shape[0]}."
        assert (
            node_attributes_data.device == device
        ), "Physical features and node attributes must be on the same device."

    def _validate_input(
        self,
        x: Tensor,
        node_attributes_data: Tensor,
        variables: list[str],
    ) -> None:
        """Reject incorrectly shaped or misaligned encoder inputs."""
        assert x.ndim == 5, "Expected physical input shaped (B, T, E, G, V)."
        B, T, E, G, V = x.shape
        assert (
            B > 0 and T > 0 and E > 0 and G > 0
        ), "Batch, time, ensemble and grid dimensions must be positive."
        assert len(variables) > 0, "At least one input variable is required."
        assert V == len(
            variables
        ), f"Expected {len(variables)} input variables, got {V}."
        self._validate_node_attributes(node_attributes_data, B * E * G, x.device)

    @staticmethod
    def append_node_attributes(x_vars: Tensor, node_attributes_data: Tensor) -> Tensor:
        """Append node attributes to flattened physical features.

        Parameters
        ----------
        x_vars : Tensor
            Physical features with shape ``(num_nodes, num_features)``.
        node_attributes_data : Tensor
            Node attributes with shape ``(num_nodes, num_attributes)``
            in the same row order and on the same device.

        Returns
        -------
        Tensor
            Combined features with shape
            ``(num_nodes, num_features + num_attributes)``.

        Notes
        -----
        Dtypes follow the usual PyTorch concatenation and promotion rules.
        No detach or explicit dtype conversion is applied.
        """
        assert x_vars.ndim == 2, "Expected flattened physical features shaped (N, C)."
        BaseInputTransform._validate_node_attributes(
            node_attributes_data, x_vars.shape[0], x_vars.device
        )
        return torch.cat((x_vars, node_attributes_data), dim=-1)


class VariableAgnosticInputTransform(BaseInputTransform):
    """Construct fixed-width encoder features from variable physical inputs.

    Applies physical tokenization, group-wise or global contextualization
    and variable aggregation independently at each spatial position and
    time step. The resulting latent features are flattened in time-major
    order and concatenated with the node attributes.

    Parameters
    ----------
    variable_vocabulary : VariableVocabulary
        Vocabulary from which to retrieve metadata for the input variables.
    tokenizer : BaseTokenizer
        Tokenizer mapping scalar values and metadata to variable embeddings.
    grouping_strategy : BaseStrategy
        Strategy defining contextualization groups for the selected variables.
    contextualizer : BaseContextualizer
        Contextualizes variable embeddings within the selected groups.
    aggregator : BaseAggregator
        Aggregates variable embeddings to a fixed number of latent tokens.
    variable_dropout : bool, optional
        Reserved for future variable dropout support, by default False.
        Enabling it currently raises NotImplementedError.
    num_chunks : int, optional
        Number of chunks along the local grid axis, by default 1.
    activation_checkpointing : bool, optional
        Whether to checkpoint the variable transform during training,
        by default True.

    Notes
    -----
    If the aggregator produces K latent tokens of width D, its
    ``output_dim`` is K * D. For T input times and A node attributes,
    the spatial encoder receives T * output_dim + A features per row.
    The number of rows is B * E * G.
    """

    def __init__(
        self,
        variable_vocabulary: VariableVocabulary,
        tokenizer: BaseTokenizer,
        grouping_strategy: BaseStrategy,
        contextualizer: BaseContextualizer,
        aggregator: BaseAggregator,
        variable_dropout: bool = False,
        num_chunks: int = 1,
        activation_checkpointing: bool = True,
    ) -> None:
        super().__init__(
            output_dim=aggregator.output_dim,
            num_chunks=num_chunks,
            activation_checkpointing=activation_checkpointing,
        )

        assert (
            self.output_dim is not None
        ), "Input aggregation requires a fixed output dimension."
        assert isinstance(variable_dropout, bool), "variable_dropout must be a boolean."
        if variable_dropout:
            raise NotImplementedError("Variable dropout is not implemented.")

        if tokenizer.emb_dim != contextualizer.input_dim:
            raise ValueError("Tokenizer and contextualizer dimensions must match.")

        if contextualizer.output_dim != aggregator.input_dim:
            raise ValueError("Contextualizer and aggregator dimensions must match.")

        self.variable_vocabulary = variable_vocabulary
        self.tokenizer = tokenizer
        self.grouping_strategy = grouping_strategy
        self.contextualizer = contextualizer
        self.aggregator = aggregator
        self.variable_dropout = variable_dropout

    def transform(
        self,
        x: Tensor,
        variables: list[str],
        variable_metadata: DomainVariableMetadata,
        groups: dict[tuple[str, ...], list[int]],
    ) -> Tensor:
        """Tokenize, contextualize and aggregate a spatial chunk.

        Parameters
        ----------
        x : Tensor
            Physical values with shape ``(B, T, E, G_chunk, V)``.
        variables : list[str]
            Names of the input variables in tensor order.
        variable_metadata : DomainVariableMetadata
            Metadata for the selected variables.
        groups : dict[tuple[str, ...], list[int]]
            Contextualization groups containing the corresponding indices
            along the variable axis.

        Returns
        -------
        Tensor
            Aggregated latent tokens with shape
            ``(B, T, E, G_chunk, K, D)``.
        """
        tokens = self.tokenizer(
            x=x,
            variables=variables,
            variable_metadata=variable_metadata,
        )
        tokens = self.contextualizer(tokens=tokens, groups=groups)
        output = self.aggregator(tokens=tokens)

        assert (
            output.ndim == 6 and output.shape[:4] == x.shape[:4]
        ), "Aggregator must preserve (B, T, E, G) and return (B, T, E, G, K, D)."
        assert output.shape[-2] * output.shape[-1] == self.output_dim, (
            f"Expected aggregated feature dimension {self.output_dim}, "
            f"got {output.shape[-2] * output.shape[-1]}."
        )
        return output

    def forward(
        self,
        x: Tensor,
        node_attributes_data: Tensor,
        variables: list[str],
    ) -> Tensor:
        """Return encoder features shaped (B * E * G, T * output_dim + A)."""
        self._validate_input(x, node_attributes_data, variables)
        self._validate_chunk_count(x.shape[3], "local grid size")
        if self.training and self.variable_dropout:
            raise NotImplementedError("Variable dropout is not implemented.")

        variable_metadata = self.variable_vocabulary.get_variables(
            variables, device=x.device
        )
        groups = self.grouping_strategy(
            variables=variables,
            vocabulary=self.variable_vocabulary,
        )

        output = self._transform_chunks(
            x,
            dim=3,
            transform=self.transform,
            variables=variables,
            variable_metadata=variable_metadata,
            groups=groups,
        )

        x_vars = einops.rearrange(output, "B T E G K D -> (B E G) (T K D)")
        return self.append_node_attributes(x_vars, node_attributes_data)


class DefaultInputTransform(BaseInputTransform):
    """Preserve the standard encoder input construction without tokenization.

    The time and variable axes are flattened into feature channels, and
    node attributes are appended in the original spatial row order.
    No parameters or fixed output dimension are introduced.
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        x: Tensor,
        node_attributes_data: Tensor,
        variables: list[str],
    ) -> Tensor:
        """Return the standard encoder input with shape (B * E * G, T * V + A)."""
        self._validate_input(x, node_attributes_data, variables)

        x_vars = einops.rearrange(x, "B T E G V -> (B E G) (T V)")
        return self.append_node_attributes(x_vars, node_attributes_data)


class BaseOutputTransform(BaseTransform):
    """Convert spatial decoder features to physical variable predictions.

    The ``input_dim`` is the fixed decoder feature width when specified.
    The ``output_dim`` may be None when the requested output variable list
    determines the prediction width dynamically.
    """

    @abstractmethod
    def forward(self, latent: Tensor, variables: list[str]) -> Tensor:
        """Convert latent features into predictions for the requested variables.

        Parameters
        ----------
        latent : Tensor
            Spatial decoder output with shape ``(num_nodes, num_channels)``.
        variables : list[str]
            Output variable names in the desired prediction order.

        Returns
        -------
        Tensor
            Physical predictions with shape ``(num_nodes, num_variables)``.
        """
        ...


class DefaultOutputTransform(BaseOutputTransform):
    """Preserve the standard decoder's physical predictions unchanged.

    The conventional spatial decoder already produces physical output
    variables. No additional projection or metadata validation is necessary
    in this identity path.

    Parameters
    ----------
    input_dim : int or None, optional
        Optional decoder output width for configuration compatibility.
    output_dim : int or None, optional
        Optional physical output width for configuration compatibility.
        By default both dimensions are left unspecified.
    """

    def __init__(
        self,
        input_dim: int | None = None,
        output_dim: int | None = None,
    ) -> None:
        super().__init__(input_dim=input_dim, output_dim=output_dim)

    def forward(self, latent: Tensor, variables: list[str]) -> Tensor:
        """Return the existing decoder predictions without modifying them."""
        return latent


class VariableAgnosticOutputTransform(BaseOutputTransform):
    """Decode requested physical variables from fixed-width spatial features.

    Splits the channels of each spatial node into latent tokens. Variable
    metadata embeddings serve as cross-attention queries to disaggregate
    these tokens into scalar physical predictions.

    Parameters
    ----------
    variable_vocabulary : VariableVocabulary
        Vocabulary defining metadata for the output variables.
    tokenizer : BaseTokenizer
        Tokenizer providing metadata-only embeddings for the output queries.
    disaggregator : BaseDisaggregator
        Maps per-node latent tokens and metadata queries to scalar predictions.
    input_dim : int
        Feature width C of the spatial decoder output. Must be divisible
        by the disaggregator's embedding dimension D.
    num_chunks : int, optional
        Number of chunks along the flattened spatial node axis, by default 1.
    activation_checkpointing : bool, optional
        Whether to checkpoint disaggregation during training, by default True.

    Notes
    -----
    The decoder produces N rows, typically N = B * E * G. Each row is
    reshaped from C channels into K = C // D latent tokens of width D.
    The output width is dynamic and follows the requested variable names.
    Restoration of batch, ensemble and grid axes belongs to the calling
    model. The caller also selects prediction targets and excludes
    input-only forcings.
    """

    def __init__(
        self,
        variable_vocabulary: VariableVocabulary,
        tokenizer: BaseTokenizer,
        disaggregator: BaseDisaggregator,
        input_dim: int,
        num_chunks: int = 1,
        activation_checkpointing: bool = True,
    ) -> None:
        assert (
            isinstance(input_dim, int)
            and not isinstance(input_dim, bool)
            and input_dim > 0
        ), f"Spatial decoder input_dim must be a positive integer, got {input_dim}."
        super().__init__(
            input_dim=input_dim,
            output_dim=None,
            num_chunks=num_chunks,
            activation_checkpointing=activation_checkpointing,
        )

        if tokenizer.emb_dim != disaggregator.input_dim:
            raise ValueError(
                "Tokenizer and disaggregator embedding dimensions must match."
            )

        if input_dim % disaggregator.input_dim != 0:
            raise ValueError(
                "Spatial decoder input_dim must be divisible by the disaggregator input_dim."
            )

        self.variable_vocabulary = variable_vocabulary
        self.tokenizer = tokenizer
        self.disaggregator = disaggregator
        self.num_latents = input_dim // disaggregator.input_dim

    def transform(self, x: Tensor, metadata_queries: Tensor) -> Tensor:
        """Disaggregate a spatial chunk using shared metadata queries.

        Parameters
        ----------
        x : Tensor
            Decoder features with shape ``(num_nodes_in_chunk, input_dim)``.
        metadata_queries : Tensor
            Metadata embeddings with shape ``(num_variables, embedding_dim)``.

        Returns
        -------
        Tensor
            Physical predictions with shape
            ``(num_nodes_in_chunk, num_variables)``.
        """
        source = einops.rearrange(
            x,
            "N (K D) -> N K D",
            K=self.num_latents,
            D=self.disaggregator.input_dim,
        )

        output = self.disaggregator(source=source, queries=metadata_queries)
        assert output.shape == (
            x.shape[0],
            metadata_queries.shape[0],
        ), "Disaggregator must return one scalar per node and output variable."
        return output

    def forward(self, latent: Tensor, variables: list[str]) -> Tensor:
        """Return physical predictions with shape (num_nodes, len(variables))."""
        assert latent.ndim == 2, "Expected spatial decoder output shaped (N, C)."
        assert latent.shape[0] > 0, "At least one spatial decoder node is required."
        assert (
            latent.shape[-1] == self.input_dim
        ), f"Expected spatial decoder feature dimension {self.input_dim}, got {latent.shape[-1]}."
        assert len(variables) > 0, "At least one output variable is required."
        self._validate_chunk_count(latent.shape[0], "local number of nodes")

        variable_metadata = self.variable_vocabulary.get_variables(
            variables, device=latent.device
        )

        # Queries are shared across all nodes. Compute them once, and retain
        # their gradient path by passing them explicitly into the checkpoint.
        metadata_queries = self.tokenizer.tokenize_metadata(
            variables=variables,
            variable_metadata=variable_metadata,
        )
        assert metadata_queries.shape == (
            len(variables),
            self.disaggregator.input_dim,
        ), "Metadata queries must be shaped (num_variables, embedding_dim)."

        return self._transform_chunks(
            latent,
            dim=0,
            transform=self.transform,
            metadata_queries=metadata_queries,
        )
