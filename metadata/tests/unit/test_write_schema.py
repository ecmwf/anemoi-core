# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

"""Tests for the strict write schema of the format this package writes.

Strict writes are checked with F8 dicts only (the F7 golden file stamped as
this package writes it).  Historical formats are read, never written.

"The written version" comes from ``CURRENT_VERSION`` and ``COMPONENT_VERSIONS``
and "an unknown version" from the registered write schemas, so that a new
version does not edit the expectations.  Historical layouts keep named
constants: they are never writable.
"""

import copy
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import StrictInt
from pydantic import StrictStr

import anemoi.metadata as anemoi_metadata
from anemoi.metadata import Metadata
from anemoi.metadata import save_metadata
from anemoi.metadata.exceptions import MetadataError
from anemoi.metadata.formats import COMPONENTS
from anemoi.metadata.formats import DATA
from anemoi.metadata.formats import LAYOUT_2
from anemoi.metadata.formats import LINEAGE
from anemoi.metadata.formats import LINEAGE_NOT_RECORDED
from anemoi.metadata.formats import TASK
from anemoi.metadata.formats import parse_version
from anemoi.metadata.registry import ComponentRegistry
from anemoi.metadata.write_schema import _RELABELLED_VERSIONS
from anemoi.metadata.write_schema import COMPONENT_VERSIONS
from anemoi.metadata.write_schema import CURRENT_VERSION
from anemoi.metadata.write_schema import WriteValidationError
from anemoi.metadata.write_schema import _DatasetDataV3
from anemoi.metadata.write_schema import _LineageV3
from anemoi.metadata.write_schema import _TimestepsV3
from anemoi.metadata.write_schema import check_component_versions
from anemoi.metadata.write_schema import register_write_schema
from anemoi.metadata.write_schema import validate_for_write
from anemoi.metadata.write_schema import write_schema_versions

#: The write schema versions registered on import, and the next version of each component (no schema yet).
SCHEMA_VERSIONS = {component: write_schema_versions(component) for component in COMPONENTS}
NEXT_VERSION = {component: max(versions) + 1 for component, versions in SCHEMA_VERSIONS.items()}

#: A version far above any registered one.
FAR_FUTURE_VERSION = 99

_CURRENT = parse_version(CURRENT_VERSION)
#: A ``version`` that is relabelled, other than the absent one.
RELABELLED_VERSION = next(version for version in _RELABELLED_VERSIONS if version is not None)


@pytest.fixture
def f8(golden_loader: Callable[[str], dict[str, Any]]) -> dict[str, Any]:
    """An F8 dict: the F7 golden file (gridded ``data`` + tabular ``obs``) stamped as written."""
    metadata = golden_loader("f7_richer_batch")
    metadata["version"] = CURRENT_VERSION
    metadata["component_versions"] = dict(COMPONENT_VERSIONS)
    return metadata


def _rejected(metadata: dict[str, Any], match: str) -> WriteValidationError:
    with pytest.raises(WriteValidationError, match=match) as info:
        validate_for_write(metadata)
    return info.value


# ---------------------------------------------------------------------------
# Constants and exports
# ---------------------------------------------------------------------------


class TestConstants:
    def test_current_version(self) -> None:
        assert _CURRENT is not None
        assert str(_CURRENT) == CURRENT_VERSION
        assert CURRENT_VERSION not in _RELABELLED_VERSIONS

    def test_component_versions(self) -> None:
        assert set(COMPONENT_VERSIONS) == set(COMPONENTS)
        assert all(type(version) is int for version in COMPONENT_VERSIONS.values())

    def test_each_written_version_has_a_schema_and_an_adapter(self) -> None:
        for component, version in COMPONENT_VERSIONS.items():
            assert version in write_schema_versions(component)
            assert ComponentRegistry.get(component, version, "gridded" if component == DATA else None) is not None

    def test_public_exports(self) -> None:
        assert anemoi_metadata.CURRENT_VERSION == CURRENT_VERSION
        assert anemoi_metadata.COMPONENT_VERSIONS == COMPONENT_VERSIONS
        assert anemoi_metadata.validate_for_write is validate_for_write
        assert anemoi_metadata.WriteValidationError is WriteValidationError

    def test_error_is_a_metadata_error(self) -> None:
        assert issubclass(WriteValidationError, MetadataError)

    def test_duplicate_schema_registration_rejected(self) -> None:
        with pytest.raises(ValueError, match="already registered"):
            register_write_schema(DATA, COMPONENT_VERSIONS[DATA], block=_DatasetDataV3)


# ---------------------------------------------------------------------------
# Valid input
# ---------------------------------------------------------------------------


class TestValid:
    def test_f8_is_valid_and_returned_as_new_dict(self, f8: dict[str, Any]) -> None:
        original = copy.deepcopy(f8)
        result = validate_for_write(f8)
        assert result == original
        assert result is not f8
        assert result["metadata_inference"] is not f8["metadata_inference"]

    def test_input_is_untouched_when_restamped(self, f8: dict[str, Any]) -> None:
        f8["version"] = RELABELLED_VERSION
        before = copy.deepcopy(f8)
        result = validate_for_write(f8)
        assert f8 == before
        assert result["version"] == CURRENT_VERSION

    @pytest.mark.parametrize("version", [*_RELABELLED_VERSIONS, CURRENT_VERSION])
    def test_version_is_set_to_current(self, f8: dict[str, Any], version: str | None) -> None:
        if version is None:
            del f8["version"]
        else:
            f8["version"] = version
        assert validate_for_write(f8)["version"] == CURRENT_VERSION

    def test_unknown_raw_sections_and_keys_are_kept(self, f8: dict[str, Any]) -> None:
        f8["future_section"] = {"anything": [1, 2]}
        f8["config"] = {"free": {"form": True}}
        assert validate_for_write(f8)["future_section"] == {"anything": [1, 2]}

    def test_raw_dumps_are_not_inspected(self, f8: dict[str, Any]) -> None:
        for key in ("provenance_training", "training", "tracker", "model", "timestamp"):
            f8.pop(key, None)
        f8["dataset"]["data"] = {"anything": "goes"}
        validate_for_write(f8)

    def test_gridded_only(self, f8: dict[str, Any]) -> None:
        f8["metadata_inference"]["dataset_names"] = ["data"]
        del f8["metadata_inference"]["obs"]
        del f8["dataset"]["obs"]
        validate_for_write(f8)

    def test_tabular_only(self, f8: dict[str, Any]) -> None:
        f8["metadata_inference"]["dataset_names"] = ["obs"]
        del f8["metadata_inference"]["data"]
        del f8["dataset"]["data"]
        validate_for_write(f8)

    def test_offset_forecaster(self, f8: dict[str, Any]) -> None:
        f8["metadata_inference"]["task"] = "offset-forecaster"
        for name in ("data", "obs"):
            f8["metadata_inference"][name]["timesteps"].update(
                input_offsets=["-6h", "0h"],
                output_offsets=["6h"],
                rollout_shift="6h",
                advance_map={"inin": [[1, 0]], "outin": [[0, 1]]},
            )
        validate_for_write(f8)

    def test_round_trips_through_save_and_from_checkpoint(
        self,
        empty_ckpt: Callable[..., Path],
        f8: dict[str, Any],
    ) -> None:
        ckpt = empty_ckpt("f8.ckpt")
        save_metadata(ckpt, f8)
        metadata = Metadata.from_checkpoint(ckpt)
        assert metadata.version == CURRENT_VERSION
        assert metadata.component_versions == COMPONENT_VERSIONS
        assert metadata.dataset_names == ["data", "obs"]
        assert metadata.dataset("data").data.data_type() == "gridded"
        assert metadata.dataset("data").data.grid_size() == 40320
        assert metadata.dataset("obs").data.data_type() == "tabular"
        assert metadata.dataset("obs").data.grid_size() is None
        assert metadata.task.timestep() == "6h"


# ---------------------------------------------------------------------------
# Invalid input
# ---------------------------------------------------------------------------


class TestInvalid:
    def test_not_a_dict(self) -> None:
        with pytest.raises(TypeError, match="dict"):
            validate_for_write("metadata")  # type: ignore[arg-type]

    def test_missing_dataset_names(self, f8: dict[str, Any]) -> None:
        del f8["metadata_inference"]["dataset_names"]
        error = _rejected(f8, "dataset_names")
        assert any("metadata_inference.dataset_names" in line for line in error.errors)

    @pytest.mark.parametrize("names", [[], "data", ["data", "data"], ["data", 3]])
    def test_bad_dataset_names(self, f8: dict[str, Any], names: Any) -> None:
        f8["metadata_inference"]["dataset_names"] = names
        _rejected(f8, "dataset_names")

    def test_missing_metadata_inference(self, f8: dict[str, Any]) -> None:
        del f8["metadata_inference"]
        _rejected(f8, "metadata_inference")

    def test_dataset_block_missing(self, f8: dict[str, Any]) -> None:
        del f8["metadata_inference"]["obs"]
        _rejected(f8, "metadata_inference.obs")

    def test_data_type_image(self, f8: dict[str, Any]) -> None:
        f8["metadata_inference"]["data"]["data_type"] = "image"
        _rejected(f8, "data_type")

    def test_data_type_missing(self, f8: dict[str, Any]) -> None:
        del f8["metadata_inference"]["data"]["data_type"]
        _rejected(f8, "data_type")

    def test_grid_size_missing_on_gridded(self, f8: dict[str, Any]) -> None:
        del f8["metadata_inference"]["data"]["grid_size"]
        _rejected(f8, "grid_size")

    def test_grid_size_null_on_gridded(self, f8: dict[str, Any]) -> None:
        f8["metadata_inference"]["data"]["grid_size"] = None
        _rejected(f8, "grid_size is required for a gridded dataset")

    @pytest.mark.parametrize("value", [0, -5, 1.5, "40320", True])
    def test_grid_size_wrong_value(self, f8: dict[str, Any], value: Any) -> None:
        f8["metadata_inference"]["data"]["grid_size"] = value
        _rejected(f8, "grid_size")

    def test_grid_size_on_tabular(self, f8: dict[str, Any]) -> None:
        f8["metadata_inference"]["obs"]["grid_size"] = 10
        _rejected(f8, "grid_size must be null for a tabular dataset")

    def test_data_indices_missing_output(self, f8: dict[str, Any]) -> None:
        del f8["metadata_inference"]["data"]["data_indices"]["output"]
        _rejected(f8, "data_indices.output")

    def test_data_indices_duplicate(self, f8: dict[str, Any]) -> None:
        f8["metadata_inference"]["obs"]["data_indices"]["input"]["msl"] = 0
        _rejected(f8, "input indices must be unique")

    def test_data_indices_not_int(self, f8: dict[str, Any]) -> None:
        f8["metadata_inference"]["obs"]["data_indices"]["input"]["msl"] = "2"
        _rejected(f8, "data_indices.input")

    def test_variable_types_missing_key(self, f8: dict[str, Any]) -> None:
        del f8["metadata_inference"]["obs"]["variable_types"]["target"]
        _rejected(f8, "variable_types.target")

    def test_variable_type_not_in_indices(self, f8: dict[str, Any]) -> None:
        f8["metadata_inference"]["obs"]["variable_types"]["forcing"].append("ghost")
        _rejected(f8, "ghost")

    def test_unknown_key_in_dataset_block(self, f8: dict[str, Any]) -> None:
        f8["metadata_inference"]["data"]["shapes"] = {"grid": 1}
        _rejected(f8, "shapes")

    def test_task_missing(self, f8: dict[str, Any]) -> None:
        del f8["metadata_inference"]["task"]
        _rejected(f8, "metadata_inference.task")

    def test_task_not_a_string(self, f8: dict[str, Any]) -> None:
        f8["metadata_inference"]["task"] = 3
        _rejected(f8, "metadata_inference.task")

    def test_timesteps_missing(self, f8: dict[str, Any]) -> None:
        del f8["metadata_inference"]["obs"]["timesteps"]
        _rejected(f8, "metadata_inference.obs.timesteps")

    def test_timestep_unparsable(self, f8: dict[str, Any]) -> None:
        for name in ("data", "obs"):
            f8["metadata_inference"][name]["timesteps"]["timestep"] = "soon"
        _rejected(f8, "not a valid time step")

    def test_empty_input_indices(self, f8: dict[str, Any]) -> None:
        for name in ("data", "obs"):
            f8["metadata_inference"][name]["timesteps"]["input_relative_date_indices"] = []
        _rejected(f8, "input_relative_date_indices")

    def test_timesteps_differ_between_datasets(self, f8: dict[str, Any]) -> None:
        f8["metadata_inference"]["obs"]["timesteps"]["timestep"] = "12h"
        _rejected(f8, "checkpoint level")

    def test_offset_forecaster_needs_offsets(self, f8: dict[str, Any]) -> None:
        f8["metadata_inference"]["task"] = "offset-forecaster"
        error = _rejected(f8, "rollout_shift")
        assert any("advance_map" in line for line in error.errors)

    @pytest.mark.parametrize("kind", ["input", "output"])
    def test_indices_must_be_in_training_indices(self, f8: dict[str, Any], kind: str) -> None:
        for name in ("data", "obs"):
            f8["metadata_inference"][name]["timesteps"][f"{kind}_relative_date_indices"] = [0, 7]
        error = _rejected(f8, "not in relative_date_indices_training")
        assert any(f"{kind}_relative_date_indices" in line for line in error.errors)

    def test_repeated_training_indices_are_a_set(self, f8: dict[str, Any]) -> None:
        for name in ("data", "obs"):
            f8["metadata_inference"][name]["timesteps"]["relative_date_indices_training"] = [0, 1, 2, 2]
        validate_for_write(f8)

    @pytest.mark.parametrize("kind", ["input", "output"])
    def test_offsets_must_match_indices(self, f8: dict[str, Any], kind: str) -> None:
        f8["metadata_inference"]["task"] = "offset-forecaster"
        for name in ("data", "obs"):
            f8["metadata_inference"][name]["timesteps"].update(
                input_offsets=["-6h", "0h"],
                output_offsets=["6h"],
                rollout_shift="6h",
                advance_map={"inin": [[1, 0]], "outin": [[0, 1]]},
            )
            f8["metadata_inference"][name]["timesteps"][f"{kind}_offsets"].append("12h")
        _rejected(f8, f"{kind}_offsets: .* offsets for")

    def test_offsets_rejected_for_other_tasks(self, f8: dict[str, Any]) -> None:
        f8["metadata_inference"]["data"]["timesteps"]["rollout_shift"] = "6h"
        _rejected(f8, "rollout_shift")

    def test_config_missing(self, f8: dict[str, Any]) -> None:
        del f8["config"]
        _rejected(f8, "config")

    def test_dataset_dump_missing(self, f8: dict[str, Any]) -> None:
        del f8["dataset"]
        _rejected(f8, "dataset: required")

    def test_dataset_dump_entry_missing(self, f8: dict[str, Any]) -> None:
        del f8["dataset"]["obs"]
        _rejected(f8, "dataset.obs")

    def test_all_problems_are_reported_together(self, f8: dict[str, Any]) -> None:
        f8["metadata_inference"]["data"]["data_type"] = "image"
        del f8["config"]
        error = _rejected(f8, "data_type")
        assert len(error.errors) >= 2
        assert "config" in str(error)


# ---------------------------------------------------------------------------
# lineage 1.0
# ---------------------------------------------------------------------------


class TestLineage:
    def test_fresh_run_and_warm_start_are_valid(self, f8: dict[str, Any]) -> None:
        validate_for_write(f8)
        f8["checkpoint_lineage"] = [{"loading_strategy": "warm_start", "parent_uuid": "0dc0e962"}]
        f8["parent_uuid"] = "0dc0e962"
        assert validate_for_write(f8)["parent_uuid"] == "0dc0e962"

    def test_parent_uuid_may_be_none_for_a_parent_without_uuid(self, f8: dict[str, Any]) -> None:
        f8["checkpoint_lineage"] = [{"loading_strategy": "cold_start", "parent_uuid": None}]
        f8["parent_uuid"] = None
        validate_for_write(f8)

    @pytest.mark.parametrize("key", ["uuid", "checkpoint_lineage"])
    def test_required(self, f8: dict[str, Any], key: str) -> None:
        del f8[key]
        _rejected(f8, f"lineage.{key}")

    @pytest.mark.parametrize("uuid", ["", None, 3])
    def test_uuid_must_be_a_non_empty_string(self, f8: dict[str, Any], uuid: Any) -> None:
        f8["uuid"] = uuid
        _rejected(f8, "lineage.uuid")

    def test_entries_are_checked(self, f8: dict[str, Any]) -> None:
        f8["checkpoint_lineage"] = [{"loading_strategy": "warm_start"}]
        _rejected(f8, r"lineage.checkpoint_lineage.0.parent_uuid")
        f8["checkpoint_lineage"] = [{"loading_strategy": "warm_start", "parent_uuid": "a", "extra": 1}]
        _rejected(f8, r"lineage.checkpoint_lineage.0.extra")
        f8["checkpoint_lineage"] = "none"
        _rejected(f8, "lineage.checkpoint_lineage")

    def test_omitted_or_none_parent_uuid_contradicting_the_last_entry_is_rejected(self, f8: dict[str, Any]) -> None:
        f8["checkpoint_lineage"] = [{"loading_strategy": "warm_start", "parent_uuid": "parent"}]
        f8.pop("parent_uuid", None)
        _rejected(f8, "differs from the last entry")
        f8["parent_uuid"] = None
        _rejected(f8, "differs from the last entry")

    def test_omitted_parent_uuid_is_fine_when_the_last_entry_has_no_parent(self, f8: dict[str, Any]) -> None:
        f8["checkpoint_lineage"] = [{"loading_strategy": "cold_start", "parent_uuid": None}]
        f8.pop("parent_uuid", None)
        validate_for_write(f8)

    def test_parent_uuid_must_match_the_last_entry(self, f8: dict[str, Any]) -> None:
        f8["checkpoint_lineage"] = [{"loading_strategy": "warm_start", "parent_uuid": "a"}]
        f8["parent_uuid"] = "b"
        _rejected(f8, "differs from the last entry")
        f8["checkpoint_lineage"] = []
        f8["parent_uuid"] = "a"
        _rejected(f8, "differs from the last entry")


# ---------------------------------------------------------------------------
# Versions and stamps
# ---------------------------------------------------------------------------


class TestVersionsAndStamps:
    def test_component_versions_required(self, f8: dict[str, Any]) -> None:
        del f8["component_versions"]
        _rejected(f8, "component_versions")

    def test_component_versions_not_a_dict(self, f8: dict[str, Any]) -> None:
        f8["component_versions"] = ["data", "task"]
        _rejected(f8, "component_versions")

    @pytest.mark.parametrize("component", ["data", "task", "lineage"])
    def test_stamp_missing(self, f8: dict[str, Any], component: str) -> None:
        del f8["component_versions"][component]
        _rejected(f8, f"component_versions.{component}: required")

    @pytest.mark.parametrize(
        ("component", "stamp"),
        [
            (TASK, FAR_FUTURE_VERSION),
            (DATA, LAYOUT_2),  # historical: read, never written
            (DATA, NEXT_VERSION[DATA]),
            (TASK, "1.0"),
            (LINEAGE, LINEAGE_NOT_RECORDED),
            (LINEAGE, str(COMPONENT_VERSIONS[LINEAGE])),
            (LINEAGE, NEXT_VERSION[LINEAGE]),
        ],
    )
    def test_unknown_stamp(self, f8: dict[str, Any], component: str, stamp: str | int) -> None:
        f8["component_versions"][component] = stamp
        _rejected(f8, f"component_versions.{component}")

    @pytest.mark.parametrize("component", ["data", "task", "lineage"])
    @pytest.mark.parametrize("stamp", ["1.0", "3", True, False, 3.0, 1.0, 0, -1, [3]])
    def test_invalid_stamp_type_or_range(self, f8: dict[str, Any], component: str, stamp: object) -> None:
        """Only an int of at least 1 is a stamp; ``True`` (== 1) and ``3.0`` (== 3) are not."""
        f8["component_versions"][component] = stamp
        _rejected(f8, re.escape(f"component_versions.{component}: invalid version {stamp!r}"))

    @pytest.mark.parametrize("component", ["data", "task", "lineage"])
    def test_unknown_int_stamp_names_component_and_value(self, f8: dict[str, Any], component: str) -> None:
        f8["component_versions"][component] = NEXT_VERSION[component]
        _rejected(f8, f"component_versions.{component}: unknown version {NEXT_VERSION[component]}")

    def test_unknown_component_stamp(self, f8: dict[str, Any]) -> None:
        f8["component_versions"]["model"] = COMPONENT_VERSIONS[DATA]
        _rejected(f8, "component_versions.model: unknown component")

    @pytest.mark.parametrize(
        "version",
        [
            "2.0",
            "1.0",
            f"{_CURRENT.major}.{_CURRENT.minor + 1}",  # a newer minor
            f"{_CURRENT.major + 1}.0",  # a newer major
            str(_CURRENT.major),  # not a "major.minor" string
            _CURRENT.major,  # not a string
            float(CURRENT_VERSION),
        ],
    )
    def test_existing_version_not_known_is_rejected_not_restamped(
        self,
        f8: dict[str, Any],
        version: str | float,
    ) -> None:
        f8["version"] = version
        _rejected(f8, "version")

    def test_historical_layout_is_never_relabelled(self, golden_loader: Callable[[str], dict[str, Any]]) -> None:
        for name in ("f6_main", "f3_multi_dataset", "f0_ai_models"):
            metadata = golden_loader(name)
            with pytest.raises(WriteValidationError):
                validate_for_write(metadata)

    def test_historical_layout_with_stamps_added_is_still_rejected_by_version(
        self,
        golden_loader: Callable[[str], dict[str, Any]],
    ) -> None:
        metadata = golden_loader("f6_main")
        metadata["component_versions"] = dict(COMPONENT_VERSIONS)
        _rejected(metadata, "version")

    @pytest.mark.usefixtures("schemas_state")
    def test_future_schema_does_not_touch_others(self, f8: dict[str, Any]) -> None:
        """A schema registered for a new data version is used for that stamp only."""

        class _DatasetDataV4(_DatasetDataV3):
            ensemble: StrictInt

        new = NEXT_VERSION[DATA]
        register_write_schema(DATA, new, block=_DatasetDataV4)
        f8["component_versions"][DATA] = new
        _rejected(f8, "ensemble")
        for name in ("data", "obs"):
            f8["metadata_inference"][name]["ensemble"] = 1
        validate_for_write(f8)
        assert write_schema_versions(DATA) == [*SCHEMA_VERSIONS[DATA], new]
        assert write_schema_versions(TASK) == SCHEMA_VERSIONS[TASK]

    @pytest.mark.usefixtures("schemas_state")
    def test_new_task_version_is_a_model_subclass(self, f8: dict[str, Any]) -> None:
        """A new task version is one model subclass and one registration."""

        class _TimestepsV4(_TimestepsV3):
            ensemble_size: StrictInt

        new = NEXT_VERSION[TASK]
        register_write_schema(TASK, new, timesteps=_TimestepsV4)
        f8["component_versions"][TASK] = new
        _rejected(f8, r"task: metadata_inference\.data\.timesteps\.ensemble_size")
        for name in ("data", "obs"):
            f8["metadata_inference"][name]["timesteps"]["ensemble_size"] = 10
        validate_for_write(f8)

        # The written version's schema is untouched and still rejects the new key.
        f8["component_versions"][TASK] = COMPONENT_VERSIONS[TASK]
        _rejected(f8, "ensemble_size")

    @pytest.mark.usefixtures("schemas_state")
    def test_task_version_without_offset_model_rejects_offset_forecaster(self, f8: dict[str, Any]) -> None:
        new = NEXT_VERSION[TASK]
        register_write_schema(TASK, new, timesteps=_TimestepsV3)
        f8["component_versions"][TASK] = new
        f8["metadata_inference"]["task"] = "offset-forecaster"
        _rejected(f8, "has no timesteps schema in this task version")

    @pytest.mark.usefixtures("schemas_state")
    def test_lineage_schema_owns_the_fields_of_its_model(self, f8: dict[str, Any]) -> None:
        class _LineageV4(_LineageV3):
            origin: StrictStr

        new = NEXT_VERSION[LINEAGE]
        register_write_schema(LINEAGE, new, top_level=_LineageV4)
        f8["component_versions"][LINEAGE] = new
        _rejected(f8, r"lineage\.origin")
        f8["origin"] = "run"
        validate_for_write(f8)

    @pytest.mark.usefixtures("schemas_state")
    def test_registration_rejects_unknown_component_and_models(self) -> None:
        with pytest.raises(ValueError, match="Unknown component"):
            register_write_schema("nothing", 1, block=_DatasetDataV3)
        with pytest.raises(TypeError):
            register_write_schema(DATA, NEXT_VERSION[DATA], timesteps=_TimestepsV3)
        with pytest.raises(ValueError, match="integer"):
            register_write_schema("data", True, block=_DatasetDataV3)  # type: ignore[arg-type]
        assert write_schema_versions(DATA) == SCHEMA_VERSIONS[DATA]


# ---------------------------------------------------------------------------
# The written versions are checked against the registries
# ---------------------------------------------------------------------------


class TestCheckComponentVersions:
    def test_current_versions_pass(self) -> None:
        check_component_versions(COMPONENT_VERSIONS)

    def test_version_without_write_schema_raises(self) -> None:
        new = NEXT_VERSION[TASK]
        has = re.escape(str(SCHEMA_VERSIONS[TASK]))
        with pytest.raises(ValueError, match=rf"task {new}: no write schema registered \(has {has}\)"):
            check_component_versions({**COMPONENT_VERSIONS, TASK: new})

    @pytest.mark.usefixtures("schemas_state")
    def test_version_without_read_adapter_raises(self) -> None:
        register_write_schema(TASK, FAR_FUTURE_VERSION, timesteps=_TimestepsV3)
        with pytest.raises(ValueError, match=rf"task {FAR_FUTURE_VERSION}: no read adapter registered"):
            check_component_versions({**COMPONENT_VERSIONS, TASK: FAR_FUTURE_VERSION})

    @pytest.mark.parametrize("bad", [3.0, True, "3", 0, -1])
    def test_version_that_is_not_a_positive_int_raises(self, bad: object) -> None:
        with pytest.raises(ValueError, match=rf"task {re.escape(repr(bad))}: "):
            check_component_versions({**COMPONENT_VERSIONS, TASK: bad})  # type: ignore[dict-item]

    def test_missing_and_unknown_components_raise(self) -> None:
        with pytest.raises(ValueError, match="lineage: no version") as info:
            check_component_versions({DATA: COMPONENT_VERSIONS[DATA], TASK: COMPONENT_VERSIONS[TASK], "other": 1})
        assert "'other' is not a component" in str(info.value)


# ---------------------------------------------------------------------------
# Reading stays lenient
# ---------------------------------------------------------------------------


class TestReadingIsLenient:
    def test_invalid_f8_still_reads(self, f8: dict[str, Any]) -> None:
        """Content the strict writer rejects is still readable."""
        f8["metadata_inference"]["data"]["data_type"] = "image"
        del f8["config"]
        metadata = Metadata.from_dict(f8)
        assert metadata.dataset_names == ["data", "obs"]
