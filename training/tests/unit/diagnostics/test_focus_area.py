# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import numpy as np
import pytest
from pydantic import ValidationError

from anemoi.training.diagnostics.evaluation.geospatial.focus_area import (
    BoundingBoxSpatialMask,
    NodeAttributeSpatialMask,
    NoOpSpatialMask,
    build_spatial_mask,
)
from anemoi.training.schemas.diagnostics import FocusAreaSchema

_rng = np.random.default_rng()


def test_noop_mask() -> None:
    latlons = _rng.random((5, 2))
    field = _rng.random((5, 3))
    mask = NoOpSpatialMask()
    out_latlons, out_field = mask.apply({}, latlons, field)
    np.testing.assert_array_equal(out_latlons, latlons)
    np.testing.assert_array_equal(out_field, field)


def test_node_attribute_mask() -> None:
    latlons = np.array([[0, 0], [1, 1], [2, 2]])
    graph_data = {"data": {"mask": np.array([[0], [2]])}}
    field = _rng.random((3, 4))
    mask = NodeAttributeSpatialMask("mask")
    out_latlons, out_field = mask.apply(graph_data, latlons, field)
    np.testing.assert_array_equal(out_latlons[:, 0], [0, 2])
    assert out_field.shape[0] == 2


def test_node_attribute_missing() -> None:
    mask = NodeAttributeSpatialMask("missing")
    with pytest.raises(AssertionError):
        mask.compute_mask({"data": {}}, np.zeros((1, 2)))


def test_bbox_mask() -> None:
    latlons = np.array([[0, 0], [5, 5], [10, 10]])
    field = _rng.random((3, 2))
    mask = BoundingBoxSpatialMask((1, 1, 6, 6))
    out_latlons, out_field = mask.apply({}, latlons, field)
    np.testing.assert_array_equal(out_latlons[:, 0], [5])
    assert out_field.shape[0] == 1


def test_bbox_invalid() -> None:
    with pytest.raises(AssertionError):
        BoundingBoxSpatialMask((10, 0, 5, 5))


def test_build_spatial_mask_factory() -> None:
    assert isinstance(build_spatial_mask(), NoOpSpatialMask)
    assert isinstance(build_spatial_mask(node_attribute_name="a"), NodeAttributeSpatialMask)
    assert isinstance(build_spatial_mask(latlon_bbox=(0, 0, 1, 1)), BoundingBoxSpatialMask)


def test_focus_area_schema_accepts_four_bbox_values() -> None:
    assert FocusAreaSchema(latlon_bbox=[0, 0, 1, 1]).latlon_bbox == [0, 0, 1, 1]


@pytest.mark.parametrize("latlon_bbox", [[0, 0, 1], [0, 0, 1, 1, 2]])
def test_focus_area_schema_rejects_bbox_of_wrong_length(latlon_bbox: list[float]) -> None:
    with pytest.raises(ValidationError, match="latlon_bbox"):
        FocusAreaSchema(latlon_bbox=latlon_bbox)
