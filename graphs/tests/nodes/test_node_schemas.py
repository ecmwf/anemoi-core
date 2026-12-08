# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
from pydantic import TypeAdapter
from pydantic import ValidationError

from anemoi.graphs.schemas.node_schemas import NodeBuilderSchemas

NODE_BUILDER = TypeAdapter(NodeBuilderSchemas)


@pytest.mark.parametrize("ordering", ["latlon", "diamonds"])
def test_tri_nodes_schema_accepts_ordering(ordering: str):
    schema = NODE_BUILDER.validate_python(
        {"_target_": "anemoi.graphs.nodes.TriNodes", "resolution": 3, "ordering": ordering}
    )
    assert schema.ordering == ordering


def test_tri_nodes_schema_orders_by_latlon_by_default():
    schema = NODE_BUILDER.validate_python({"_target_": "anemoi.graphs.nodes.TriNodes", "resolution": 3})
    assert schema.ordering == "latlon"


def test_tri_nodes_schema_refuses_unknown_ordering():
    with pytest.raises(ValidationError):
        NODE_BUILDER.validate_python(
            {"_target_": "anemoi.graphs.nodes.TriNodes", "resolution": 3, "ordering": "random"}
        )
