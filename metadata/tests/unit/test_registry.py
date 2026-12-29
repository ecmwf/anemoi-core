# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

"""Tests for the component registry, format detection and adapter loading.

Tests that register adapters use the ``registry_state`` fixture, which
saves and restores the global registry.

Version expectations come in two kinds.  "The newest" and "all registered"
are derived from ``COMPONENT_VERSIONS`` and the registry, so that a new
version does not edit them.  What a given file or format reads as (a 3.x file
is layout 3) uses the named constants of ``anemoi.metadata.formats``; those do
not move when a version is added.
"""

import warnings
from collections.abc import Callable
from typing import Any

import pytest

from anemoi.metadata import formats
from anemoi.metadata.base import CheckpointAdapter
from anemoi.metadata.components.base import ComponentAdapter
from anemoi.metadata.components.base import requires
from anemoi.metadata.components.data import DataReaderV3
from anemoi.metadata.components.data import register_data_version
from anemoi.metadata.exceptions import UnknownVersionError
from anemoi.metadata.formats import DATA
from anemoi.metadata.formats import LAYOUT_2
from anemoi.metadata.formats import LAYOUT_3
from anemoi.metadata.formats import LEGACY
from anemoi.metadata.formats import LINEAGE
from anemoi.metadata.formats import LINEAGE_ENTRIES
from anemoi.metadata.formats import LINEAGE_NOT_RECORDED
from anemoi.metadata.formats import LINEAGE_UUID
from anemoi.metadata.formats import TASK
from anemoi.metadata.registry import ComponentRegistry
from anemoi.metadata.write_schema import COMPONENT_VERSIONS

ForecasterV1 = ComponentRegistry.get("task", 1, "forecaster")
GriddedV1 = ComponentRegistry.get("data", 1, "gridded")
TaskV1 = ComponentRegistry.get("task", 1)
GriddedV2 = ComponentRegistry.get("data", 2, "gridded")
TaskV2 = ComponentRegistry.get("task", 2)
GriddedV3 = ComponentRegistry.get("data", 3, "gridded")
TabularV3 = ComponentRegistry.get("data", 3, "tabular")
TaskV3 = ComponentRegistry.get("task", 3)

# The newest registered adapters, and the version numbers a file or stamp can
# name that no adapter has yet.
NEWEST_DATA = ComponentRegistry.newest_version("data", "gridded")
NEWEST_TASK = ComponentRegistry.newest_version("task")
GriddedNewest = ComponentRegistry.get("data", NEWEST_DATA, "gridded")
TabularNewest = ComponentRegistry.get("data", NEWEST_DATA, "tabular")
TaskNewest = ComponentRegistry.get("task", NEWEST_TASK)
ALL_GRIDDED = ComponentRegistry.versions("data", "gridded")
ALL_TASK = ComponentRegistry.versions("task")
FUTURE_FORMAT = "99.0"
FUTURE_VERSION = 99


@pytest.fixture
def generic_tasks_only(registry_state: None) -> None:
    """Remove the named task adapters from the registry (restored afterwards by ``registry_state``).

    Tests of the generic fallback and of registering a named adapter need a registry
    in which no task name has an adapter yet.
    """
    del registry_state  # Requested for its teardown, which restores the registry.
    for key in [key for key in ComponentRegistry._adapters if key[0] == "task" and key[1] is not None]:
        del ComponentRegistry._adapters[key]


# ---------------------------------------------------------------------------
# Registered adapters
# ---------------------------------------------------------------------------


class TestRegisteredAdapters:
    """Importing the package registers the data and task adapters."""

    def test_data_versions(self) -> None:
        written = COMPONENT_VERSIONS[DATA]
        assert ComponentRegistry.versions("data", "gridded") == list(range(LEGACY, written + 1))
        # Layout 2 reads every dataset as gridded, so tabular starts at layout 3.
        assert ComponentRegistry.versions("data", "tabular") == list(range(LAYOUT_3, written + 1))
        with pytest.raises(UnknownVersionError):
            ComponentRegistry.get("data", LAYOUT_2, "tabular")

    def test_data_adapters_are_registered_for_every_data_type(self) -> None:
        assert ComponentRegistry.names("data") == ["gridded", "tabular"]

    def test_task_versions(self) -> None:
        assert ComponentRegistry.versions("task") == list(range(LEGACY, COMPONENT_VERSIONS[TASK] + 1))

    def test_legacy_adapters_are_registered_at_1(self) -> None:
        assert ComponentRegistry.get("data", LEGACY, "gridded") is GriddedV1
        assert ComponentRegistry.get("task", LEGACY) is TaskV1
        assert ComponentRegistry.get("task", LEGACY, "forecaster") is ForecasterV1

    def test_get_exact(self) -> None:
        assert ComponentRegistry.get("data", LAYOUT_2, "gridded") is GriddedV2
        assert ComponentRegistry.get("data", LAYOUT_3, "gridded") is GriddedV3
        assert ComponentRegistry.get("data", LAYOUT_3, "tabular") is TabularV3
        assert ComponentRegistry.get("task", LAYOUT_2) is TaskV2
        assert ComponentRegistry.get("task", LAYOUT_3) is TaskV3

    def test_registration_records_key_on_class(self) -> None:
        assert (GriddedV3.component, GriddedV3.version, GriddedV3.name) == (DATA, LAYOUT_3, "gridded")
        assert (TabularV3.component, TabularV3.version, TabularV3.name) == (DATA, LAYOUT_3, "tabular")

    def test_get_unknown_raises(self) -> None:
        with pytest.raises(UnknownVersionError):
            ComponentRegistry.get("data", FUTURE_VERSION, "gridded")

    def test_newest_version(self) -> None:
        assert ComponentRegistry.newest_version("data", "gridded") == COMPONENT_VERSIONS[DATA]
        assert ComponentRegistry.newest_version("task") == COMPONENT_VERSIONS[TASK]

    def test_newest_version_unknown_component_raises(self) -> None:
        with pytest.raises(UnknownVersionError):
            ComponentRegistry.newest_version("nonexistent")

    def test_cannot_instantiate(self) -> None:
        with pytest.raises(RuntimeError):
            ComponentRegistry()


# ---------------------------------------------------------------------------
# Registration and task names
# ---------------------------------------------------------------------------


class TestRegistration:
    """The register decorator, keyed by (component, version) and (task name, version)."""

    @pytest.mark.usefixtures("registry_state")
    def test_register_new_version_subclassing_nearest(self) -> None:
        new = NEWEST_DATA + 1

        @ComponentRegistry.register("data", new, name="gridded")
        class GriddedNext(GriddedNewest):
            pass

        assert ComponentRegistry.get("data", new, "gridded") is GriddedNext
        assert ComponentRegistry.versions("data", "gridded") == [*ALL_GRIDDED, new]
        assert ComponentRegistry.newest_version("data", "gridded") == new

    @pytest.mark.usefixtures("registry_state")
    def test_versions_sorted_numerically_not_by_text(self) -> None:
        # 9 and 10 sort differently as text and as numbers; they are not adapters yet.
        nine, ten = 9, 10
        assert nine > NEWEST_DATA

        @ComponentRegistry.register("data", ten, name="gridded")
        class GriddedTen(GriddedNewest):
            pass

        @ComponentRegistry.register("data", nine, name="gridded")
        class GriddedNine(GriddedNewest):
            pass

        assert ComponentRegistry.versions("data", "gridded") == [*ALL_GRIDDED, nine, ten]

    @pytest.mark.usefixtures("registry_state")
    def test_duplicate_registration_raises(self) -> None:
        with pytest.raises(ValueError, match="already registered"):

            @ComponentRegistry.register("data", NEWEST_DATA, name="gridded")
            class Duplicate(GriddedNewest):
                pass

    @pytest.mark.parametrize("version", [True, False, 3.0, "2", "1.0", None])
    def test_register_rejects_non_int_versions(self, version: object) -> None:
        with pytest.raises(ValueError, match="must be an integer"):
            ComponentRegistry.register("data", version)  # type: ignore[arg-type]

    @pytest.mark.parametrize("version", [0, -1])
    def test_register_rejects_versions_below_one(self, version: int) -> None:
        with pytest.raises(ValueError, match="start at 1"):
            ComponentRegistry.register("data", version)

    @pytest.mark.parametrize("version", [0, -1])
    def test_requires_rejects_bounds_below_one(self, version: int) -> None:
        with pytest.raises(ValueError, match="start at 1"):
            requires(min_version=version)
        with pytest.raises(ValueError, match="start at 1"):
            requires(max_version=version)

    @pytest.mark.usefixtures("generic_tasks_only")
    def test_named_task_adapter(self) -> None:
        @ComponentRegistry.register("task", LAYOUT_2, name="forecaster")
        class Forecaster(TaskV2):
            pass

        assert ComponentRegistry.get("task", LAYOUT_2, "forecaster") is Forecaster
        assert ComponentRegistry.names("task") == ["forecaster"]
        assert ComponentRegistry.versions("task", "forecaster") == [LAYOUT_2]
        assert ComponentRegistry.versions("task") == ALL_TASK
        assert Forecaster.name == "forecaster"

    def test_named_task_adapters_are_registered_for_every_task(self) -> None:
        assert ComponentRegistry.names("task") == [
            "autoencoder",
            "forecaster",
            "offset-forecaster",
            "temporal-downscaler",
            "timeless",
        ]

    @pytest.mark.usefixtures("registry_state")
    def test_registry_state_fixture_isolates_registrations(self) -> None:
        """Registers a version; ``test_registry_state_fixture_restores`` (next) checks it is gone."""

        @ComponentRegistry.register("data", NEWEST_DATA + 1, name="gridded")
        class DataNext(GriddedNewest):
            pass

        assert NEWEST_DATA + 1 in ComponentRegistry.versions("data", "gridded")

    @pytest.mark.usefixtures("registry_state")
    def test_registry_state_fixture_restores(self) -> None:
        """Registrations (and removals) of the previous registry_state tests did not leak."""
        assert ComponentRegistry.versions("data", "gridded") == ALL_GRIDDED
        assert ComponentRegistry.versions("task") == ALL_TASK
        assert "forecaster" in ComponentRegistry.names("task")


# ---------------------------------------------------------------------------
# resolve(): fallbacks
# ---------------------------------------------------------------------------


class TestResolve:
    """resolve() picks the nearest older adapter and warns for unknown versions."""

    def test_exact_match_is_silent(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert ComponentRegistry.resolve("data", NEWEST_DATA, name="gridded") is GriddedNewest

    def test_future_version_falls_back_to_newest_with_warning(self) -> None:
        with pytest.warns(UserWarning, match=f"Unknown data version {FUTURE_VERSION}"):
            assert ComponentRegistry.resolve("data", FUTURE_VERSION, name="gridded") is GriddedNewest

    @pytest.mark.usefixtures("registry_state")
    def test_between_versions_uses_nearest_lower_silently(self) -> None:
        @ComponentRegistry.register("data", NEWEST_DATA + 3, name="gridded")
        class DataLater(GriddedNewest):
            pass

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert ComponentRegistry.resolve("data", NEWEST_DATA + 2, name="gridded") is GriddedNewest

    def test_legacy_version_is_an_exact_match(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert ComponentRegistry.resolve("data", LEGACY, name="gridded") is GriddedV1
            assert ComponentRegistry.resolve("task", LEGACY, name="forecaster") is ForecasterV1

    @pytest.mark.usefixtures("registry_state")
    def test_older_than_any_adapter_warns_and_uses_oldest(self) -> None:
        @ComponentRegistry.register("data", NEWEST_DATA + 2, name="late_type")
        class Late(GriddedNewest):
            pass

        with pytest.warns(UserWarning, match="older than any known adapter"):
            assert ComponentRegistry.resolve("data", NEWEST_DATA + 1, name="late_type") is Late

    @pytest.mark.parametrize("version", [True, False, 3.0, "2", "garbage"])
    def test_resolve_rejects_non_int_versions(self, version: object) -> None:
        with pytest.raises(ValueError, match="must be an integer"):
            ComponentRegistry.resolve("data", version, name="gridded")  # type: ignore[arg-type]

    @pytest.mark.parametrize("version", [0, -1])
    def test_resolve_rejects_versions_below_one(self, version: int) -> None:
        with pytest.raises(ValueError, match="start at 1"):
            ComponentRegistry.resolve("data", version, name="gridded")

    def test_none_version_warns_and_uses_newest(self) -> None:
        with pytest.warns(UserWarning, match="Unusable"):
            assert ComponentRegistry.resolve("task", None) is TaskNewest

    @pytest.mark.usefixtures("generic_tasks_only")
    def test_unknown_task_name_is_silent_without_named_adapters(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert ComponentRegistry.resolve("task", LAYOUT_2, name="medium-range") is TaskV2

    @pytest.mark.usefixtures("generic_tasks_only")
    def test_unknown_task_name_warns_once_named_adapters_exist(self) -> None:
        @ComponentRegistry.register("task", LAYOUT_2, name="forecaster")
        class Forecaster(TaskV2):
            pass

        with pytest.warns(UserWarning, match="No task adapter for 'other'"):
            assert ComponentRegistry.resolve("task", LAYOUT_2, name="other") is TaskV2

    @pytest.mark.usefixtures("generic_tasks_only")
    def test_named_task_adapter_selected_by_name_and_version(self) -> None:
        @ComponentRegistry.register("task", LAYOUT_2, name="forecaster")
        class Forecaster(TaskV2):
            pass

        @ComponentRegistry.register("task", LAYOUT_3, name="forecaster")
        class Forecaster1(Forecaster):
            pass

        assert ComponentRegistry.resolve("task", LAYOUT_2, name="forecaster") is Forecaster
        assert ComponentRegistry.resolve("task", LAYOUT_3, name="forecaster") is Forecaster1
        assert ComponentRegistry.resolve("task", LAYOUT_3) is TaskV3

    def test_resolve_unknown_component_raises(self) -> None:
        with pytest.raises(UnknownVersionError):
            ComponentRegistry.resolve("nonexistent", LAYOUT_3)


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------


def _with_inference(version: str | None = None, **extra: Any) -> dict[str, Any]:
    raw = {"metadata_inference": {"dataset_names": ["ds"], "ds": {}}}
    if version is not None:
        raw["version"] = version
    raw.update(extra)
    return raw


def _versions(data: int, task: int, lineage: int) -> dict[str, int]:
    return {DATA: data, TASK: task, LINEAGE: lineage}


# The newest layout the inference table knows, and what a format newer than that reads as.
_NEWEST_MAJOR = {component: max(formats.INFERENCE_TABLE[component]) for component in (DATA, TASK)}
NEWEST_LAYOUT = {component: formats.INFERENCE_TABLE[component][_NEWEST_MAJOR[component]] for component in (DATA, TASK)}


class TestFormatDetection:
    """component_versions(): stamps first, otherwise inferred from version and content."""

    def test_legacy_without_metadata_inference(self) -> None:
        legacy = _versions(LEGACY, LEGACY, LINEAGE_NOT_RECORDED)
        assert formats.component_versions({}) == legacy
        assert formats.component_versions({"version": "1.0"}) == legacy

    def test_is_legacy(self) -> None:
        assert formats.is_legacy({"version": "2.0"})
        assert not formats.is_legacy(_with_inference("2.0"))

    @pytest.mark.parametrize("version", [None, "1.0", "2.0"])
    def test_2_0_layout(self, version: str | None) -> None:
        expected = _versions(LAYOUT_2, LAYOUT_2, LINEAGE_NOT_RECORDED)
        assert formats.component_versions(_with_inference(version)) == expected

    @pytest.mark.parametrize("version", ["3.0", "3.1"])
    def test_3_x_layout(self, version: str) -> None:
        expected = _versions(LAYOUT_3, LAYOUT_3, LINEAGE_NOT_RECORDED)
        assert formats.component_versions(_with_inference(version)) == expected

    def test_absent_version_with_layout_3_content(self) -> None:
        raw = _with_inference()
        raw["metadata_inference"]["ds"]["grid_size"] = 10
        assert formats.component_versions(raw)[DATA] == LAYOUT_3

    @pytest.mark.parametrize("version", [None, "2.0", "3.1"])
    def test_lineage_version_follows_the_content_not_the_version(self, version: str | None) -> None:
        def lineage(**extra: Any) -> int:
            return formats.component_versions(_with_inference(version, **extra))[LINEAGE]

        assert lineage(uuid="u") == LINEAGE_UUID
        assert lineage(parent_uuid="p") == LINEAGE_UUID
        assert lineage(uuid="u", checkpoint_lineage=[]) == LINEAGE_ENTRIES
        assert lineage(checkpoint_lineage="bad") == LINEAGE_NOT_RECORDED

    def test_lineage_of_a_legacy_file_with_a_uuid(self) -> None:
        assert formats.component_versions({"version": "1.0", "uuid": "u"}) == _versions(
            LEGACY,
            LEGACY,
            LINEAGE_UUID,
        )

    def test_invalid_version_string_treated_as_absent(self) -> None:
        assert formats.component_versions(_with_inference("abc"))[DATA] == LAYOUT_2

    def test_stamps_win_over_version(self) -> None:
        raw = _with_inference("3.1", component_versions={DATA: LAYOUT_3, TASK: LAYOUT_2})
        assert formats.component_versions(raw) == _versions(LAYOUT_3, LAYOUT_2, LINEAGE_NOT_RECORDED)

    def test_partial_stamps_infer_the_rest(self) -> None:
        raw = _with_inference("2.0", component_versions={TASK: LAYOUT_3})
        assert formats.component_versions(raw) == _versions(LAYOUT_2, LAYOUT_3, LINEAGE_NOT_RECORDED)

    def test_unknown_components_in_stamps_ignored(self) -> None:
        raw = _with_inference("3.1", component_versions={"model": 3, DATA: LAYOUT_3, TASK: LAYOUT_3})
        assert formats.stamped_versions(raw) == {DATA: LAYOUT_3, TASK: LAYOUT_3}
        assert formats.component_versions(raw) == _versions(LAYOUT_3, LAYOUT_3, LINEAGE_NOT_RECORDED)

    @pytest.mark.parametrize("stamp", ["1.0", "3", True, False, 3.0, None, [3]])
    def test_non_int_stamp_warns_and_is_inferred(self, stamp: object) -> None:
        raw = _with_inference("2.0", component_versions={DATA: stamp})
        with pytest.warns(UserWarning, match="Ignoring the data component version stamp"):
            assert formats.stamped_versions(raw) == {}
        with pytest.warns(UserWarning, match="must be an integer"):
            assert formats.component_versions(raw) == _versions(LAYOUT_2, LAYOUT_2, LINEAGE_NOT_RECORDED)

    @pytest.mark.parametrize("stamp", [0, -1])
    def test_stamp_below_one_warns_and_is_inferred(self, stamp: int) -> None:
        raw = _with_inference("3.1", component_versions={DATA: stamp})
        with pytest.warns(UserWarning, match="Ignoring the data component version stamp"):
            assert formats.stamped_versions(raw) == {}
        with pytest.warns(UserWarning, match="at least 1"):
            assert formats.component_versions(raw)[DATA] == LAYOUT_3

    def test_future_version_uses_newest_known_with_warning(self) -> None:
        with pytest.warns(UserWarning, match=f"Unknown metadata version '{FUTURE_FORMAT}'"):
            result = formats.component_versions(_with_inference(FUTURE_FORMAT))
        assert result == _versions(NEWEST_LAYOUT[DATA], NEWEST_LAYOUT[TASK], LINEAGE_NOT_RECORDED)

    def test_new_format_is_one_table_edit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A made-up format 4.0 with data 4 and task 3 needs only a table entry."""
        table = {
            formats.DATA: {3: LAYOUT_3, 4: LAYOUT_3 + 1},
            formats.TASK: {3: LAYOUT_3, 4: LAYOUT_3},
        }
        monkeypatch.setattr(formats, "INFERENCE_TABLE", table)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert formats.component_versions(_with_inference("4.0")) == _versions(
                LAYOUT_3 + 1,
                LAYOUT_3,
                LINEAGE_NOT_RECORDED,
            )
            assert formats.component_versions(_with_inference("3.1")) == _versions(
                LAYOUT_3,
                LAYOUT_3,
                LINEAGE_NOT_RECORDED,
            )
        # Newer than the table: the newest entry of each component, with a warning.
        with pytest.warns(UserWarning, match=f"Unknown metadata version '{FUTURE_FORMAT}'"):
            assert formats.component_versions(_with_inference(FUTURE_FORMAT)) == _versions(
                LAYOUT_3 + 1,
                LAYOUT_3,
                LINEAGE_NOT_RECORDED,
            )

    def test_future_version_without_metadata_inference_warns(self) -> None:
        with pytest.warns(UserWarning, match=f"Unknown metadata version '{FUTURE_FORMAT}' without metadata_inference"):
            result = formats.component_versions({"version": FUTURE_FORMAT})
        assert result == _versions(LEGACY, LEGACY, LINEAGE_NOT_RECORDED)

    @pytest.mark.parametrize("version", [None, "1.0", "2.0", "3.0", "3.1", "abc"])
    def test_known_version_without_metadata_inference_does_not_warn(self, version: str | None) -> None:
        raw = {} if version is None else {"version": version}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert formats.component_versions(raw) == _versions(LEGACY, LEGACY, LINEAGE_NOT_RECORDED)

    def test_future_version_with_stamps_does_not_warn(self) -> None:
        raw = _with_inference(FUTURE_FORMAT, component_versions={DATA: LAYOUT_3, TASK: LAYOUT_3})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert formats.component_versions(raw) == _versions(LAYOUT_3, LAYOUT_3, LINEAGE_NOT_RECORDED)

    def test_parse_version(self) -> None:
        assert str(formats.parse_version("3.1")) == "3.1"
        assert formats.parse_version(None) is None
        assert formats.parse_version(3) is None
        assert formats.parse_version("x") is None


# ---------------------------------------------------------------------------
# CheckpointAdapter: component selection
# ---------------------------------------------------------------------------


class TestCheckpointAdapterSelection:
    """CheckpointAdapter selects the component adapters from the stamps and the layout."""

    def test_missing_version_does_not_warn(self, golden_loader: Callable[[str], dict[str, Any]]) -> None:
        raw = golden_loader("f6_main")
        del raw["version"]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            adapter = CheckpointAdapter(raw)
        assert adapter.version is None
        assert adapter.component_versions == _versions(LAYOUT_2, LAYOUT_2, LINEAGE_ENTRIES)

    def test_unknown_future_version_loads_with_warning(self, golden_loader: Callable[[str], dict[str, Any]]) -> None:
        raw = golden_loader("f7_richer_batch")
        raw["version"] = FUTURE_FORMAT
        with pytest.warns(UserWarning, match="Unknown metadata version"):
            adapter = CheckpointAdapter(raw)
        # The newest layout the table knows, not necessarily the newest registered version.
        assert type(adapter.data("data")) is ComponentRegistry.get("data", NEWEST_LAYOUT[DATA], "gridded")
        assert type(adapter.data("obs")) is ComponentRegistry.get("data", NEWEST_LAYOUT[DATA], "tabular")
        assert adapter.dataset_names == ["data", "obs"]

    def test_unknown_future_stamp_loads_with_warning(self, golden_loader: Callable[[str], dict[str, Any]]) -> None:
        raw = golden_loader("f7_richer_batch")
        raw["version"] = "3.1"
        raw["component_versions"] = {DATA: FUTURE_VERSION, TASK: LAYOUT_3}
        with pytest.warns(UserWarning, match=f"Unknown data version {FUTURE_VERSION}"):
            adapter = CheckpointAdapter(raw)
        assert type(adapter.data("data")) is GriddedNewest
        assert type(adapter.data("obs")) is TabularNewest
        assert adapter.component_versions[DATA] == FUTURE_VERSION

    def test_int_stamp_selects_the_adapter(self, golden_loader: Callable[[str], dict[str, Any]]) -> None:
        """A stamp wins over the layout: version 2 reads a 3.x file with the layout 2 adapters."""
        raw = golden_loader("f6_main")
        raw["version"] = "3.1"
        raw["component_versions"] = _versions(LAYOUT_2, LAYOUT_2, LINEAGE_UUID)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            adapter = CheckpointAdapter(raw)
        assert adapter.component_versions == _versions(LAYOUT_2, LAYOUT_2, LINEAGE_UUID)
        assert type(adapter.data(adapter.dataset_names[0])) is GriddedV2
        assert adapter.task.version == LAYOUT_2

    @pytest.mark.parametrize("stamp", ["1.0", True, False, 3.0, 0, -1])
    def test_non_int_stamp_warns_and_falls_back_to_inference(
        self,
        golden_loader: Callable[[str], dict[str, Any]],
        stamp: object,
    ) -> None:
        raw = golden_loader("f7_richer_batch")
        raw["version"] = "3.1"
        raw["component_versions"] = {DATA: stamp, TASK: stamp, LINEAGE: stamp}
        with pytest.warns(UserWarning, match="must be an integer"):  # also matches "an integer of at least 1"
            adapter = CheckpointAdapter(raw)
        assert adapter.component_versions == _versions(LAYOUT_3, LAYOUT_3, LINEAGE_ENTRIES)
        assert type(adapter.data("data")) is GriddedV3
        assert type(adapter.data("obs")) is TabularV3

    @pytest.mark.usefixtures("registry_state")
    def test_new_data_version_reaches_gridded_and_tabular_datasets(
        self,
        golden_loader: Callable[[str], dict[str, Any]],
    ) -> None:
        """A test-only reader registered with ``register_data_version`` serves every data type."""

        class ShoutingReader(DataReaderV3):
            def variable_indices(self) -> dict[str, int]:
                return {name.upper(): index for name, index in super().variable_indices().items()}

        new = NEWEST_DATA + 1
        register_data_version(new, ShoutingReader)

        raw = golden_loader("f7_richer_batch")
        raw["version"] = "3.1"
        raw["component_versions"] = {DATA: new, TASK: LAYOUT_3}
        adapter = CheckpointAdapter(raw)
        gridded, tabular = adapter.data("data"), adapter.data("obs")

        # The version's reading change reaches both kinds of dataset ...
        for data in (gridded, tabular):
            assert data.variable_indices()
            assert all(name.isupper() for name in data.variable_indices())
        # ... while each keeps the behaviour of its data type.
        assert (gridded.data_type(), tabular.data_type()) == ("gridded", "tabular")
        assert gridded.grid_size() == 40320
        assert tabular.grid_size() is None
        assert tabular.data_request() is None

    @pytest.mark.usefixtures("registry_state")
    def test_registered_task_adapter_is_selected_by_name(
        self,
        golden_loader: Callable[[str], dict[str, Any]],
    ) -> None:
        @ComponentRegistry.register("task", LAYOUT_2, name="brand-new-task")
        class BrandNew(TaskV2):
            def timestep(self, dataset_name: str | None = None) -> str:
                del dataset_name
                return "overridden"

        raw = golden_loader("f6_main")
        raw["metadata_inference"]["task"] = "brand-new-task"
        adapter = CheckpointAdapter(raw)
        assert type(adapter.task) is BrandNew
        assert adapter.task.timestep() == "overridden"


class TestComponentAdapterBase:
    """The component adapter base class."""

    def test_resolve_dataset_default_is_first(self, golden_loader: Callable[[str], dict[str, Any]]) -> None:
        adapter = ComponentAdapter(golden_loader("f3_multi_dataset"))
        assert adapter.resolve_dataset() == "era5"
        assert adapter.resolve_dataset("cerra") == "cerra"

    def test_resolve_dataset_unknown_raises(self, golden_loader: Callable[[str], dict[str, Any]]) -> None:
        with pytest.raises(KeyError, match="Available datasets"):
            ComponentAdapter(golden_loader("f6_main")).resolve_dataset("x")
