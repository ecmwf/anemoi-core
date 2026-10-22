# (C) Copyright 2025- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import Tensor

from anemoi.models.data import FlatSource, TensorLayout
from anemoi.models.data.sources.gridded import GriddedSource
from anemoi.models.models.target_features import (
    TARGET_FEATURE_REGISTRY,
    CompositeTargetFeature,
    DecodingTargetFeature,
    create_decoding_target_features,
    register_target_feature,
)
from tests.distributed._distributed_runner import _run_distributed_test


@dataclass
class DatasetSpec:
    """Per-dataset description of the fake model."""

    coord_dim: int = 4  # sin/cos encoded lat-lon
    forcing_idx: list[int] = field(default_factory=lambda: [0, 3])
    prognostic_idx: list[int] = field(default_factory=lambda: [1, 2, 4])
    num_trainable: int = 3
    input_dim: int = 11


@dataclass
class FakeModelConfig:
    """Configuration of the `BaseGraphModel` stand-in the target features are bound to."""

    specs: dict[str, DatasetSpec] = field(default_factory=lambda: {"data": DatasetSpec()})
    num_nodes: int = 5
    n_step_input: int = 2
    n_step_output: int = 1
    num_vars: int = 7
    input_datasets: list[str] | None = None  # defaults to every dataset in `specs`

    def build(self) -> SimpleNamespace:
        """Build a stand-in for `BaseGraphModel` exposing only what the target features read."""
        node_attributes = SimpleNamespace(trainable_tensors={}, num_trainable_parameters={})
        model = SimpleNamespace(
            node_attributes=node_attributes,
            n_step_input={name: self.n_step_input for name in self.specs},
            n_step_output={name: self.n_step_output for name in self.specs},
            num_input_channels_forcings={},
            num_input_channels_prognostic={},
            _forcing_input_idx={},
            _internal_input_idx={},
            input_dim={},
            input_datasets=list(self.specs) if self.input_datasets is None else self.input_datasets,
            dataset2decoder={name: f"decoder_{name}" for name in self.specs},
        )

        for name, spec in self.specs.items():
            setattr(node_attributes, f"latlons_{name}", torch.rand((self.num_nodes, spec.coord_dim)))
            trainable = torch.rand(self.num_nodes, spec.num_trainable) if spec.num_trainable > 0 else None
            node_attributes.trainable_tensors[name] = SimpleNamespace(trainable=trainable)
            node_attributes.num_trainable_parameters[name] = spec.num_trainable

            model._forcing_input_idx[name] = torch.tensor(spec.forcing_idx)
            model._internal_input_idx[name] = torch.tensor(spec.prognostic_idx)
            model.num_input_channels_forcings[name] = len(spec.forcing_idx)
            model.num_input_channels_prognostic[name] = len(spec.prognostic_idx)
            model.input_dim[name] = spec.input_dim

        # Every dataset has its own encoder, so the encoder mapper takes the dataset's own input.
        model.encoded_input_dim = model.input_dim.__getitem__
        return model


class TargetFeatureTestCase:
    """Fixtures shared by the target feature test classes."""

    BATCH_SIZE: int = 2
    ENSEMBLE_SIZE: int = 1
    DATASET: str = "data"

    @pytest.fixture
    def model_init(self) -> FakeModelConfig:
        return FakeModelConfig()

    @pytest.fixture
    def spec(self, model_init) -> DatasetSpec:
        return model_init.specs[self.DATASET]

    @pytest.fixture
    def model(self, model_init) -> SimpleNamespace:
        return model_init.build()

    @pytest.fixture
    def x_input_data(self, model_init) -> Tensor:
        """Input tensor of shape (batch, time, ensemble, grid, vars)."""
        shape = (
            self.BATCH_SIZE,
            model_init.n_step_input,
            self.ENSEMBLE_SIZE,
            model_init.num_nodes,
            model_init.num_vars,
        )
        return GriddedSource(
            name=self.DATASET,
            values=torch.rand(shape, dtype=torch.float32),
            coordinates=torch.zeros(model_init.num_nodes, 2),
            variables=[f"v{i}" for i in range(model_init.num_vars)],
            statistics={},
            layout=TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4),
        )

    @pytest.fixture
    def x_encoded_data(self, model_init, spec) -> Tensor:
        """Encoder output on the data nodes, already sharded and flattened by the encoder."""
        encoded_shape = (self.BATCH_SIZE * self.ENSEMBLE_SIZE * model_init.num_nodes, spec.input_dim)
        return torch.rand(encoded_shape, dtype=torch.float32)

    @pytest.fixture
    def target_spec(self, x_input_data: GriddedSource) -> FlatSource:
        """Flat target nodes the decoder is asked to predict at: the input grid."""
        return x_input_data.template().flatten()


class TestTargetFeatures(TargetFeatureTestCase):
    """Test the width each target feature contributes to the decoder target input."""

    @pytest.mark.parametrize(
        ("feature_name", "expected_dim"),
        [
            ("coordinates", 4),  # spec.coord_dim
            ("forcings", 2 * 2),  # n_step_input * len(spec.forcing_idx)
            ("prognostics", 2 * 3),  # n_step_input * len(spec.prognostic_idx)
            ("trainable_parameters", 3),  # spec.num_trainable
            ("encoded_data", 11),  # spec.input_dim
        ],
    )
    def test_target_feature(
        self,
        feature_name: str,
        expected_dim: int,
        model: SimpleNamespace,
        model_init: FakeModelConfig,
        x_input_data: GriddedSource,
        x_encoded_data: Tensor,
        target_spec: FlatSource,
    ) -> None:
        """Test that the target feature has the expected dimension and produces the correct tensor shape."""
        feature = create_decoding_target_features([feature_name], [self.DATASET], model)

        # Test feature dimension
        assert feature.dim == expected_dim

        # Test feature shape
        out = feature.tensor(
            x_input_data,
            x_encoded_data,
            x_input_data,
            target_spec,
            batch_size=self.BATCH_SIZE,
            dataset_name=self.DATASET,
        )
        ensemble_size, num_nodes, n_step_input = self.ENSEMBLE_SIZE, model_init.num_nodes, model_init.n_step_input
        var_idx = model_init.specs[self.DATASET].forcing_idx
        num_rows = self.BATCH_SIZE * ensemble_size * num_nodes
        assert out.shape == (num_rows, feature.dim)

        out = feature.tensor(
            x_input_data,
            x_encoded_data,
            x_input_data,
            target_spec,
            batch_size=self.BATCH_SIZE,
            dataset_name=self.DATASET,
        )
        if feature_name == "forcings":
            # Test forcing specific shape and content
            assert out.shape == (self.BATCH_SIZE * ensemble_size * num_nodes, feature.dim)
            for batch in range(self.BATCH_SIZE):
                for ens in range(ensemble_size):
                    for node in range(num_nodes):
                        row = (batch * ensemble_size + ens) * num_nodes + node
                        expected = torch.cat(
                            [x_input_data.values[batch, step, ens, node, var_idx] for step in range(n_step_input)],
                        )
                        torch.testing.assert_close(out[row], expected)
        elif feature_name == "encoded_data":
            # Test encoded_data is passed through correctly
            assert out is x_encoded_data
            with pytest.raises(ValueError, match="requires the encoder output for dataset 'data'"):
                feature.tensor(
                    x_input_data, None, x_input_data, target_spec, batch_size=self.BATCH_SIZE, dataset_name=self.DATASET
                )
        elif feature_name == "coordinates":
            # Test coordinates feature requires dataset_name to be provided
            with pytest.raises(AssertionError, match="dataset_name must be provided"):
                feature.tensor(x_input_data, None, x_input_data, target_spec, batch_size=self.BATCH_SIZE)

    def test_composite_dim_is_the_sum_of_its_features(self, model: SimpleNamespace) -> None:
        """Test that the composite feature's dimension is the sum of its child features."""
        feature_names = ["coordinates", "forcings", "trainable_parameters"]
        composite = create_decoding_target_features(feature_names, [self.DATASET], model)

        expected_dim = sum(create_decoding_target_features([name], [self.DATASET], model).dim for name in feature_names)
        assert composite.dim == expected_dim

    def test_composite_concatenates_in_declared_order(
        self,
        model_init: FakeModelConfig,
        spec: DatasetSpec,
        model: SimpleNamespace,
        x_input_data: GriddedSource,
        target_spec: FlatSource,
    ) -> None:
        """Test that a composite feature concatenates its child features in the declared order."""
        composite = create_decoding_target_features(["coordinates", "trainable_parameters"], [self.DATASET], model)

        out = composite.tensor(
            x_input_data, None, x_input_data, target_spec, batch_size=self.BATCH_SIZE, dataset_name=self.DATASET
        )

        num_nodes = model_init.num_nodes
        assert out.shape == (self.BATCH_SIZE * num_nodes, composite.dim)
        torch.testing.assert_close(
            out[:num_nodes, : spec.coord_dim], torch.tensor([0.0, 0.0, 1.0, 1.0]).expand(num_nodes, 4)
        )
        torch.testing.assert_close(
            out[:num_nodes, spec.coord_dim :],
            model.node_attributes.trainable_tensors[self.DATASET].trainable,
        )


class TestTargetGeometryAndForcings(TargetFeatureTestCase):
    """Test the features that read the decoder target rather than the encoder input."""

    @pytest.fixture
    def x_target(self, model_init: FakeModelConfig, spec: DatasetSpec) -> GriddedSource:
        """Decoder target carrying the forcings over the output time window."""
        shape = (
            self.BATCH_SIZE,
            model_init.n_step_output,
            self.ENSEMBLE_SIZE,
            model_init.num_nodes,
            len(spec.forcing_idx),
        )
        return GriddedSource(
            name=self.DATASET,
            values=torch.rand(shape, dtype=torch.float32),
            coordinates=torch.zeros(model_init.num_nodes, 2),
            variables=[f"f{i}" for i in range(len(spec.forcing_idx))],
            statistics={},
            layout=TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4),
        )

    def test_coordinates_are_sin_cos_of_the_target_geometry(
        self,
        model: SimpleNamespace,
        model_init: FakeModelConfig,
        x_input_data: GriddedSource,
        x_target: GriddedSource,
        target_spec: FlatSource,
    ) -> None:
        """``coordinates`` reads the *target* geometry, not the input grid."""
        target_spec = replace(target_spec, coordinates=torch.rand_like(target_spec.coordinates))
        feature = create_decoding_target_features(["coordinates"], [self.DATASET], model)

        out = feature.tensor(
            x_input_data, None, x_target, target_spec, batch_size=self.BATCH_SIZE, dataset_name=self.DATASET
        )

        expected = torch.cat([torch.sin(target_spec.coordinates), torch.cos(target_spec.coordinates)], dim=-1)
        torch.testing.assert_close(out, expected)

    def test_target_forcings_pass_the_target_data_through(
        self,
        model: SimpleNamespace,
        model_init: FakeModelConfig,
        x_input_data: GriddedSource,
        x_target: GriddedSource,
        target_spec: FlatSource,
    ) -> None:
        """``target_forcings`` is the flattened target payload verbatim, ``n_step_output`` forcings per node."""
        feature = create_decoding_target_features(["target_forcings"], [self.DATASET], model)

        assert feature.dim == 1 * 2  # n_step_output * len(spec.forcing_idx)

        out = feature.tensor(
            x_input_data, None, x_target, target_spec, batch_size=self.BATCH_SIZE, dataset_name=self.DATASET
        )

        assert out.shape == (self.BATCH_SIZE * self.ENSEMBLE_SIZE * model_init.num_nodes, feature.dim)
        torch.testing.assert_close(out, x_target.flatten().values)

    def test_target_forcings_reject_a_mismatched_width(
        self,
        model: SimpleNamespace,
        x_input_data: GriddedSource,
        x_target: GriddedSource,
        target_spec: FlatSource,
    ) -> None:
        """A target carrying the wrong number of forcings fails here, not deep inside the decoder."""
        feature = create_decoding_target_features(["target_forcings"], [self.DATASET], model)
        bad_target = x_target.select(variables=[0])

        with pytest.raises(AssertionError, match="Expected flattened target forcing width"):
            feature.tensor(
                x_input_data, None, bad_target, target_spec, batch_size=self.BATCH_SIZE, dataset_name=self.DATASET
            )


class TestTargetFeatureValidate(TargetFeatureTestCase):
    """Test the build-time checks of the target features."""

    def test_validate_trainable_parameters_requires_configured_parameters(
        self,
        model_init: FakeModelConfig,
    ) -> None:
        """Test that validating trainable parameters requires configured parameters."""
        model_init.specs[self.DATASET] = replace(model_init.specs[self.DATASET], num_trainable=0)
        feature = create_decoding_target_features(["trainable_parameters"], [self.DATASET], model_init.build())

        with pytest.raises(ValueError, match="No trainable parameters configured for dataset 'data'"):
            feature.validate()

    def test_validate_encoded_data_requires_an_encoded_dataset(self, model_init: FakeModelConfig) -> None:
        """Test that validating an encoded data feature requires an encoded dataset."""
        model_init = replace(model_init, input_datasets=[])
        feature = create_decoding_target_features(["encoded_data"], [self.DATASET], model_init.build())

        with pytest.raises(ValueError, match=f'requires dataset "{self.DATASET}" to have an encoder'):
            feature.validate()

    def test_composite_validate_propagates_child_failures(self, model_init: FakeModelConfig) -> None:
        """Test that a composite feature propagates validation failures from its child features."""
        model_init.specs[self.DATASET] = replace(model_init.specs[self.DATASET], num_trainable=0)
        composite = create_decoding_target_features(
            ["coordinates", "trainable_parameters"],
            [self.DATASET],
            model_init.build(),
        )

        with pytest.raises(ValueError, match="No trainable parameters configured"):
            composite.validate()

    def test_composite_requires_at_least_one_feature(self, model: SimpleNamespace) -> None:
        """Test that creating a composite feature with no child features raises an assertion error."""
        with pytest.raises(AssertionError, match="must declare at least one target feature"):
            create_decoding_target_features([], [self.DATASET], model)


class TestTargetFeatureRegistry(TargetFeatureTestCase):
    """Test the target feature registry and the decoder-side factory."""

    def test_register_target_feature_sets_name_and_registers(self) -> None:
        """Test that registering a new target feature sets its name and registers it correctly."""

        @register_target_feature("new_feature")
        class NewFeature(DecodingTargetFeature):
            @property
            def dim(self) -> int:
                return 1

            def _compute(self, *args) -> Tensor:
                return torch.zeros(1, 1)

        assert TARGET_FEATURE_REGISTRY["new_feature"] is NewFeature
        assert NewFeature.name == "new_feature"

    def test_register_target_feature_rejects_duplicate_name(self) -> None:
        """Test that registering a target feature with a duplicate name raises a ValueError."""
        with pytest.raises(ValueError, match="already registered"):

            @register_target_feature("coordinates")
            class Duplicate(DecodingTargetFeature):
                @property
                def dim(self) -> int:
                    return 1

                def _compute(self, *args) -> Tensor:
                    return torch.zeros(1, 1)

    def test_create_decoding_target_features_builds_a_composite(self, model: SimpleNamespace) -> None:
        """Test that creating decoding target features with valid names builds a composite feature."""
        feature_names = ["coordinates", "forcings"]

        composite = create_decoding_target_features(feature_names, [self.DATASET], model)

        assert isinstance(composite, CompositeTargetFeature)
        assert [feature.name for feature in composite.features] == feature_names

    def test_create_decoding_target_features_rejects_unknown_features(self, model: SimpleNamespace) -> None:
        """Test that creating decoding target features with unknown names raises an AssertionError."""
        with pytest.raises(AssertionError, match="invalid target_node_features: {'not_a_feature'}"):
            create_decoding_target_features(["coordinates", "not_a_feature"], [self.DATASET], model)


def _test_composite_target_layout_rank(
    *, rank: int, world_size: int, device: torch.device, group: dist.ProcessGroup, input_is_sharded: bool
) -> None:
    """Encoded features, target geometry and prognostics share the external row layout."""
    splits = [3] + [2] * (world_size - 1)
    num_nodes = sum(splits)
    start, stop = sum(splits[:rank]), sum(splits[: rank + 1])
    # Distinct raw coordinate pairs let us check row order after encoding and sharding.
    coordinates = torch.arange(num_nodes * 2, dtype=torch.float32, device=device).reshape(num_nodes, 2) / num_nodes
    encoded = torch.arange(num_nodes * 8, dtype=torch.float32, device=device).reshape(num_nodes, 8) / 7
    inputs = torch.arange(num_nodes * 2, dtype=torch.float32, device=device).reshape(1, 1, 1, num_nodes, 2)
    source = GriddedSource(
        name="data",
        values=inputs,
        coordinates=coordinates,
        variables=["v0", "v1"],
        statistics={},
        layout=TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4),
    )
    if input_is_sharded:
        source = source.shard(group)
        assert source.shard_sizes == splits
    model = SimpleNamespace(n_step_input={"data": 1}, _internal_input_idx={"data": [0, 1]})
    feature = create_decoding_target_features(["encoded_data", "coordinates", "prognostics"], ["data"], model)
    actual = feature.tensor(
        source,
        encoded[start:stop] if input_is_sharded else encoded,
        x_target=source,
        target_spec=source.template().flatten(),
        batch_size=1,
        grid_shard_sizes=splits if input_is_sharded else None,
        model_comm_group=group,
        dataset_name="data",
    )
    coordinate_features = torch.cat([coordinates.sin(), coordinates.cos()], dim=1)
    expected = torch.cat([encoded, coordinate_features, inputs.reshape(num_nodes, 2)], dim=1)
    # Callable messages retain numerical details while identifying the layout and rank.
    torch.testing.assert_close(
        actual,
        expected[start:stop] if input_is_sharded else expected,
        msg=lambda details: f"composite features on rank {rank}, input_is_sharded={input_is_sharded}\n{details}",
    )


@pytest.mark.distributed
@pytest.mark.parametrize("input_is_sharded", [True, False], ids=["sharded-features", "replicated-features"])
def test_composite_target_features_preserve_layout(
    distributed_backend: str, distributed_world_size: int, input_is_sharded: bool
) -> None:
    """Composite target features concatenate matching rows in both external layouts."""
    _run_distributed_test(
        _test_composite_target_layout_rank,
        backend=distributed_backend,
        world_size=distributed_world_size,
        input_is_sharded=input_is_sharded,
    )
