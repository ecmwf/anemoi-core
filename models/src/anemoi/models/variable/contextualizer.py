from abc import ABC
from abc import abstractmethod
from typing import Optional

from einops import rearrange
from torch import Tensor
from torch import nn

from anemoi.models.layers.attention import MultiHeadSelfAttention
from anemoi.utils.config import DotDict
from .block import VariableTransformerBlock


class BaseContextualizer(nn.Module, ABC):
    """Base class for contextualization of physical variable embeddings.

    Enriches individual variable embeddings through interactions with other
    variables according to a specified grouping strategy, while preserving
    the batch, temporal, ensemble, spatial and variable dimensions.

    Parameters
    ----------
    input_dim : int
        Embedding dimension of the input variable tokens.
    output_dim : int
        Embedding dimension of the contextualized variable tokens.
    """

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()

        assert isinstance(input_dim, int) and input_dim > 0
        assert isinstance(output_dim, int) and output_dim > 0

        self.input_dim = input_dim
        self.output_dim = output_dim

    @abstractmethod
    def forward(
        self, tokens: Tensor, groups: dict[tuple[str, ...], list[int]]
    ) -> Tensor: ...

    """Contextualize physical variable embeddings.

    Parameters
    ----------
    tokens : Tensor
        Input variable embeddings, shaped
        ``(batch, time, ensemble, grid, vars, input_dim)``.
    groups : dict[tuple[str, ...], list[int]]
        Mapping from group identifiers to variable indices.
        Groups must form a complete, non-overlapping partition
        of the variable dimension.

    Returns
    -------
    Tensor
        Contextualized variable embeddings, shaped
        ``(batch, time, ensemble, grid, vars, output_dim)``.
        The original variable ordering is preserved.
    """


class HierarchicalContextualizer(BaseContextualizer):
    """Group-wise contextualizer for physical variable embeddings.

    Contextualizes physical variable tokens independently within each
    group through self-attention, allowing variables belonging to the
    same group to exchange information.

    Each group is processed using a shared Transformer block consisting
    of pre-normalization, multi-head self-attention, residual connections
    and a feed-forward network.

    Contextualization is performed independently for each batch sample,
    time step, ensemble member and grid point, without spatial
    communication or interactions between variable groups.

    Parameters
    ----------
    input_dim : int
        Embedding dimension of the input variable tokens.
    output_dim : int
        Embedding dimension of the contextualized variable tokens.
        Must equal ``input_dim``.
    num_heads : int
        Number of attention heads.
    layer_kernels : DotDict
        Layer implementations used by the attention mechanism.
    mlp_ratio : int, optional
        Expansion factor of the feed-forward hidden dimension,
        by default 2.
    attn_channels : int, optional
        Internal attention projection dimension.
        Defaults to ``input_dim``.
    qkv_bias : bool, optional
        Whether to include bias in the query, key and value projections,
        by default False.
    qk_norm : bool, optional
        Whether to normalize projected queries and keys,
        by default False.
    dropout_p : float, optional
        Attention dropout probability, by default 0.0.
    attention_implementation : str, optional
        Attention backend, by default "scaled_dot_product_attention".

    Notes
    -----
    The same Transformer parameters are shared across all variable
    groups, regardless of their size or physical composition.

    The grouping strategy determines the scope of variable interactions.
    A single group containing all variables corresponds to global
    variable self-attention, whereas multiple groups restrict attention
    to variables within each group.

    The number and ordering of variable tokens are preserved, allowing
    the contextualized embeddings to be subsequently aggregated into
    a fixed-dimensional latent representation.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_heads: int,
        layer_kernels: DotDict,
        mlp_ratio: int = 2,
        attn_channels: Optional[int] = None,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        dropout_p: float = 0.0,
        attention_implementation: str = "scaled_dot_product_attention",
    ) -> None:
        super().__init__(input_dim=input_dim, output_dim=output_dim)

        assert input_dim == output_dim, (
            f"Self-attention requires equal input and output dimensions, "
            f"got input_dim={input_dim} and output_dim={output_dim}."
        )
        assert isinstance(num_heads, int) and num_heads > 0, (
            f"Self-attention requires num_head to be postive or non-zero"
            f"got num_heads={num_heads}"
        )
        attention_kwargs = {
            "embed_dim": input_dim,
            "num_heads": num_heads,
            "layer_kernels": layer_kernels,
            "attn_channels": attn_channels,
            "qkv_bias": qkv_bias,
            "qk_norm": qk_norm,
            "dropout_p": dropout_p,
            "attention_implementation": attention_implementation,
            "is_causal": False,
            "window_size": None,
            "neighbourhood": None,
            "rotary": None,
        }

        self.self_attention_transformer = VariableTransformerBlock(
            emb_dim=input_dim,
            attention_method=MultiHeadSelfAttention(**attention_kwargs),
            mlp_ratio=mlp_ratio,
        )

    def contextualize_group(
        self,
        group_token: Tensor,
        batch_size: int,
    ) -> Tensor:
        """Contextualize variable embeddings within a single group.

        Applies a Transformer block to the variable tokens belonging to
        the same group, independently for each effective batch element.

        Parameters
        ----------
        tokens : Tensor
            Flattened variable embeddings belonging to a single group,
            shaped ``(batch_size * group_size, input_dim)``.
        batch_size : int
            Effective attention batch size, corresponding to
            ``batch * time * ensemble * grid``.

        Returns
        -------
        Tensor
            Contextualized group embeddings, shaped
            ``(batch_size * group_size, output_dim)``.
        """
        return self.self_attention_transformer(
            queries=group_token,
            batch_size=batch_size,
            source=None,
        )

    def forward(
        self,
        tokens: Tensor,
        groups: dict[tuple[str, ...], list[int]],
    ) -> Tensor:
        """Contextualize physical variable embeddings independently within groups.

        Partitions the input variable tokens according to the supplied
        groups, applies self-attention independently within each group,
        and reconstructs the contextualized tensor in the original
        variable ordering.

        Parameters
        ----------
        tokens : Tensor
            Input variable embeddings, shaped
            ``(batch, time, ensemble, grid, vars, input_dim)``.
        groups : dict[tuple[str, ...], list[int]]
            Mapping from group identifiers to variable indices.
            Each group must contain at least one variable, and all groups
            must collectively form a complete, non-overlapping partition
            of the variable dimension.

        Returns
        -------
        Tensor
            Contextualized variable embeddings, shaped
            ``(batch, time, ensemble, grid, vars, output_dim)``.

        Notes
        -----
        Attention operates exclusively along the variable dimension within
        each group. Batch samples, time steps, ensemble members and grid
        points are treated as independent attention batch elements.
        """
        B, T, E, G, V, EMB_DIM = tokens.shape

        assert (
            EMB_DIM == self.input_dim
        ), f"Expected embedding dimension to be equal input_dim {self.input_dim}, got {EMB_DIM}."
        assert V > 0, "At least one variable token is required."
        assert all(groups.values()), "Variable groups must not be empty."

        all_indices = [idx for indices in groups.values() for idx in indices]

        assert sorted(all_indices) == list(range(V)), (
            "Groups must form a complete, non-overlapping partition "
            "of the variable indices."
        )

        tokens = rearrange(tokens, "B T E G V EMB_DIM -> (B T E G) V EMB_DIM")
        enriched_tokens = tokens.new_empty((*tokens.shape[:-1], self.output_dim))

        for indices in groups.values():
            group_token = tokens[..., indices, :]
            group_token = rearrange(group_token, "N V_GROUP D -> (N V_GROUP) D")

            group_token = self.contextualize_group(
                group_token=group_token,
                batch_size=B * T * E * G,
            )

            group_token = rearrange(
                group_token,
                "(N V_GROUP) D -> N V_GROUP D",
                V_GROUP=len(indices),
            )

            enriched_tokens[..., indices, :] = group_token

        return rearrange(
            enriched_tokens, "(B T E G) V D -> B T E G V D", B=B, T=T, E=E, G=G, V=V
        )


class TwoStageContextualizer(HierarchicalContextualizer):
    """Placeholder for a two-stage variable contextualizer.

    Intended to extend group-wise contextualization with an additional
    stage of interactions between variable groups.

    Not yet implemented.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TwoStageContextualizer is not yet implemented.")
