# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#


import logging
from typing import Annotated, Iterable, Literal

from pydantic import Field, PositiveInt

from anemoi.utils.schemas import BaseModel

LOGGER = logging.getLogger(__name__)


class RemoveUnconnectedNodesSchema(BaseModel):
    target_: Literal["anemoi.graphs.processors.RemoveUnconnectedNodes"] = Field(..., alias="_target_")
    "Post processor to remove unconnected nodes."
    nodes_name: str | Iterable[str]
    "Nodes from which to remove the unconnected nodes."
    ignore: str | None = Field(default=None, examples=["cutout_mask"])
    "Boolean attribute of the nodes to keep even if unconnected. Defaults to None."
    save_mask_indices_to_attr: str | None = Field(default=None, examples=["indices_connected_nodes"])
    "New attribute name to store the indices of the kept nodes. Defaults to None."


class SubsetNodesInAreaSchema(BaseModel):
    target_: Literal["anemoi.graphs.processors.SubsetNodesInArea"] = Field(..., alias="_target_")
    "Post processor to keep only the nodes inside an area."
    nodes_name: str | Iterable[str]
    "Nodes to crop."
    area: tuple[float, float, float, float] = Field(examples=[(40, 10, 30, 20)])
    "Area of interest to crop the nodes, (north, west, south, east)."
    save_mask_indices_to_attr: str | None = Field(default=None, examples=["indices_in_area"])
    "New attribute name to store the indices of the kept nodes. Defaults to None."


class RestrictEdgeLengthSchema(BaseModel):
    target_: Literal["anemoi.graphs.processors.RestrictEdgeLength"] = Field(..., alias="_target_")
    "Post processor to edges longer than a threshold."
    source_name: str
    "Source nodes of edges to be post-processed."
    target_name: str
    "Target nodes of edges to be post-processed."
    max_length_km: float
    "Threshold length (in km), edges longer than this length will be removed"
    source_mask_attr_name: str | None = Field(default=None, example=None)
    "Boolean mask attribute on sources nodes. Only edges whose source is True under this mask will be post-processed. Default to None"
    target_mask_attr_name: str | None = Field(default=None, example=None)
    "Boolean mask attribute on target nodes. Only edges whose target is True under this mask will be post-processed. Default to None"


class RemoveSelfEdgesSchema(BaseModel):
    target_: Literal["anemoi.graphs.processors.RemoveSelfEdges"] = Field(..., alias="_target_")
    "Post processor to remove self edges."
    source_name: str
    "Source nodes of edges to be post-processed."
    target_name: str
    "Target nodes of edges to be post-processed."


class RemoveEdgesByAreaSchema(BaseModel):
    target_: Literal[
        "anemoi.graphs.processors.RemoveEdgesCrossingArea",
        "anemoi.graphs.processors.RemoveEdgesOutsideArea",
    ] = Field(..., alias="_target_")
    "Post processor to remove the edges crossing, or leaving, an area of interest."
    source_name: str
    "Source nodes of edges to be post-processed."
    target_name: str
    "Target nodes of edges to be post-processed."
    reference_nodes_name: str
    "Name of the nodes holding the attribute that defines the area."
    reference_attribute_name: str
    "Boolean attribute of the reference nodes. True marks the nodes inside the area."
    num_middle_points: PositiveInt = Field(default=1, example=1)
    "Number of points sampled along each edge to test it. Default to 1, the midpoint test."
    source_mask_attr_name: str | None = Field(default=None, example=None)
    "Boolean mask attribute on source nodes. Only edges whose source is True under this mask will be post-processed. Default to None"
    target_mask_attr_name: str | None = Field(default=None, example=None)
    "Boolean mask attribute on target nodes. Only edges whose target is True under this mask will be post-processed. Default to None"


class SortEdgeIndexSchema(BaseModel):
    target_: Literal[
        "anemoi.graphs.processors.SortEdgeIndexBySourceNodes",
        "anemoi.graphs.processors.SortEdgeIndexByTargetNodes",
    ] = Field(..., alias="_target_")
    "Post processor to sort edge indices based on either source or target nodes."
    descending: bool = Field(default=True, example=True)
    "Flag to sort edge indices in descending order."


ProcessorSchemas = Annotated[
    RemoveUnconnectedNodesSchema
    | SubsetNodesInAreaSchema
    | RestrictEdgeLengthSchema
    | RemoveSelfEdgesSchema
    | RemoveEdgesByAreaSchema
    | SortEdgeIndexSchema,
    Field(discriminator="target_"),
]
