# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The graph schemas list every builder of anemoi-graphs, and only builders that exist."""

import importlib
import inspect
import typing
from enum import Enum

import pytest
from pydantic import BaseModel, TypeAdapter

from anemoi.graphs.schemas.base_graph import BaseGraphSchema
from anemoi.graphs.schemas.edge_attributes_schemas import EdgeAttributeSchema
from anemoi.graphs.schemas.edge_schemas import EdgeBuilderSchemas
from anemoi.graphs.schemas.node_attributes_schemas import NodeAttributeSchemas
from anemoi.graphs.schemas.node_schemas import NodeBuilderSchemas
from anemoi.graphs.schemas.post_processors import ProcessorSchemas

UNIONS = [NodeBuilderSchemas, EdgeBuilderSchemas, NodeAttributeSchemas, EdgeAttributeSchema, ProcessorSchemas]

PACKAGES = [
    "anemoi.graphs.nodes",
    "anemoi.graphs.edges",
    "anemoi.graphs.nodes.attributes",
    "anemoi.graphs.edges.attributes",
    "anemoi.graphs.processors",
]

# Exported classes that are not built from a recipe.
NOT_IN_RECIPES = {
    "anemoi.graphs.nodes.LatLonNodes",  # takes arrays, Python API only
    "anemoi.graphs.edges.Timedeltas",  # re-export of anemoi.graphs.edges.attributes.Timedeltas
    "anemoi.graphs.edges.attributes.NormaliserMixin",
    "anemoi.graphs.edges.attributes.NodesAxis",
}


def _models(annotation) -> list[type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    return [model for arg in typing.get_args(annotation) for model in _models(arg)]


def _targets(model: type[BaseModel]) -> list[str]:
    annotation = model.model_fields["target_"].annotation
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return [member.value for member in annotation]
    return list(typing.get_args(annotation))


SCHEMA_TARGETS = sorted({target for union in UNIONS for model in _models(union) for target in _targets(model)})


def _exported_classes() -> list[str]:
    classes = []
    for package_name in PACKAGES:
        package = importlib.import_module(package_name)
        # a module without __all__ exports the public classes it defines
        names = getattr(package, "__all__", None) or [
            name
            for name, obj in vars(package).items()
            if inspect.isclass(obj) and obj.__module__ == package_name and not name.startswith("_")
        ]
        for name in names:
            obj = getattr(package, name)
            if inspect.isclass(obj) and not inspect.isabstract(obj) and not name.startswith("Base"):
                classes.append(f"{package_name}.{name}")
    return classes


@pytest.mark.parametrize("target", SCHEMA_TARGETS)
def test_schema_target_is_importable(target: str):
    module_name, class_name = target.rsplit(".", 1)
    assert hasattr(importlib.import_module(module_name), class_name), f"{target} does not exist."


@pytest.mark.parametrize("class_path", [c for c in _exported_classes() if c not in NOT_IN_RECIPES])
def test_exported_class_has_schema(class_path: str):
    assert class_path in SCHEMA_TARGETS, f"{class_path} has no schema in anemoi.graphs.schemas."


@pytest.mark.parametrize(
    ("union", "config"),
    [
        (EdgeAttributeSchema, {"_target_": "anemoi.graphs.edges.attributes.EdgeLength"}),
        (EdgeAttributeSchema, {"_target_": "anemoi.graphs.edges.attributes.EdgeDirection"}),
        (NodeAttributeSchemas, {"_target_": "anemoi.graphs.nodes.attributes.SphericalAreaWeights"}),
        (NodeAttributeSchemas, {"_target_": "anemoi.graphs.nodes.attributes.UniformWeights", "norm": "unit-range"}),
        (NodeBuilderSchemas, {"_target_": "anemoi.graphs.nodes.XArrayNodes", "dataset": "grid.nc"}),
        (ProcessorSchemas, {"_target_": "anemoi.graphs.processors.RemoveUnconnectedNodes", "nodes_name": "data"}),
        (
            ProcessorSchemas,
            {"_target_": "anemoi.graphs.processors.SubsetNodesInArea", "nodes_name": "data", "area": [60, 0, 40, 20]},
        ),
    ],
)
def test_schema_defaults_match_builders(union, config: dict):
    """Arguments with a default in the builder are optional in the schema."""
    TypeAdapter(union).validate_python(config)


def test_schema_refuses_unimplemented_normalisation():
    with pytest.raises(ValueError, match="norm"):
        TypeAdapter(EdgeAttributeSchema).validate_python(
            {"_target_": "anemoi.graphs.edges.attributes.EdgeLength", "norm": "unit-sum"}
        )


def test_graph_schema_accepts_minimal_recipe():
    BaseGraphSchema(
        overwrite=True,
        nodes={
            "data": {"node_builder": {"_target_": "anemoi.graphs.nodes.AnemoiDatasetNodes", "dataset": "o96.zarr"}},
            "hidden": {"node_builder": {"_target_": "anemoi.graphs.nodes.TriNodes", "resolution": 4}},
        },
        edges=[
            {
                "source_name": "data",
                "target_name": "hidden",
                "edge_builders": [{"_target_": "anemoi.graphs.edges.KNNEdges", "num_nearest_neighbours": 3}],
                "attributes": {"edge_length": {"_target_": "anemoi.graphs.edges.attributes.EdgeLength"}},
            }
        ],
    )
