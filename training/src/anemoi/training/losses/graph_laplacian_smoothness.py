# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import torch
from torch.distributed.distributed_c10d import ProcessGroup
from torch_geometric.data import HeteroData

from anemoi.models.data import TensorLayout
from anemoi.models.distributed.graph import all_to_all_transpose
from anemoi.models.distributed.shapes import ShardSizes, get_shard_sizes
from anemoi.training.losses.graph_score_base import BaseGraphScoreLoss, csr_matmul
from anemoi.training.losses.graph_score_graph import GraphScoreGraph
from anemoi.training.utils.enums import TensorDim


class GraphLaplacianSmoothnessLoss(BaseGraphScoreLoss):
    """Penalise the squared graph Laplacian using only prediction values.

    ``score_i = mean_over_members((sum_j w_ij * (f_i - f_j)) ** 2)``

    Self-edges are dropped from the loss graph. With ``row_normalize``, the sum
    is the node value minus the weighted mean of its neighbours.
    """

    min_ensemble_size: int = 1

    def __init__(
        self,
        loss_graph: dict,
        graph_data: HeteroData,
        no_autocast: bool = True,
        ignore_nans: bool = False,
    ) -> None:
        graph = GraphScoreGraph.from_definition(
            loss_graph,
            graph_data,
            graph_name="Graph Laplacian smoothness neighbourhood",
            allow_none=False,
            remove_self_edges=True,
        )
        assert graph is not None
        super().__init__(graph=graph, no_autocast=no_autocast, ignore_nans=ignore_nans)

    @property
    def name(self) -> str:
        return "graph_laplacian_smoothness"

    def _prepare_for_aggregation(
        self,
        y_pred_ens: torch.Tensor,
        y_target: torch.Tensor,
        group: ProcessGroup,
        grid_dim: int,
        grid_shard_sizes: ShardSizes,
        layout: TensorLayout,
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """Gather the full prediction grid for each rank's share of the variables."""
        channel_shard_sizes = get_shard_sizes(y_pred_ens, layout.axis(TensorDim.VARIABLE), group)
        y_pred_ens_full = all_to_all_transpose(
            y_pred_ens,
            layout.axis(TensorDim.VARIABLE),
            channel_shard_sizes,
            grid_dim,
            grid_shard_sizes,
            group,
        )
        return y_pred_ens_full, y_target, channel_shard_sizes

    def _compute_local_score_tensor(
        self,
        y_pred_ens: torch.Tensor,
        y_target: torch.Tensor,  # noqa: ARG002
        matrix: torch.Tensor | None,
        source_index: torch.Tensor | None,
        destination_index: torch.Tensor | None,
        edge_weights: torch.Tensor | None,
    ) -> torch.Tensor:
        assert matrix is not None
        assert source_index is None
        assert destination_index is None
        assert edge_weights is None
        if not self.ignore_nans:
            # Sum the incoming edge weights at each node.
            row_weight = csr_matmul(matrix, y_pred_ens.new_ones(matrix.shape[1], 1))
            laplacian = row_weight * y_pred_ens - csr_matmul(matrix, y_pred_ens)
            return laplacian.square().mean(dim=2)

        # Use only finite neighbours and renormalise their weights if row_normalize is set.
        # Skip the node if any member has a missing value there or has no finite neighbour.
        valid = torch.isfinite(y_pred_ens)
        values = torch.where(valid, y_pred_ens, torch.zeros_like(y_pred_ens))
        valid_weight = csr_matmul(matrix, valid.to(dtype=values.dtype))
        neighbour_sum = csr_matmul(matrix, values)
        if self.row_normalize:
            safe_weight = torch.where(valid_weight > 0, valid_weight, torch.ones_like(valid_weight))
            laplacian = values - neighbour_sum / safe_weight
        else:
            laplacian = valid_weight * values - neighbour_sum
        score = laplacian.square().masked_fill(~valid | (valid_weight <= 0), torch.nan)
        return score.mean(dim=2)
