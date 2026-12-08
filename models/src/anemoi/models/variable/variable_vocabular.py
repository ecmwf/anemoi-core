# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import re
from dataclasses import dataclass
from typing import Any
from typing import Literal
from typing import Optional

import torch

VerticalCoordinateType = Literal[
    "surface",
    "pressure",
    "height_above_ground",
    "height_above_sea",
    "model",
    "layer",
]

TemporalOperator = Literal[
    "instantaneous",
    "accumulation",
    "mean",
    "maximum",
    "minimum",
]


@dataclass(frozen=True)
class VerticalCoordinate:
    """Physical vertical coordinate associated with a variable.

    Parameters
    ----------
    type : VerticalCoordinateType
        Type of vertical coordinate, such as pressure, surface, or
        height above ground.
    level : int | float | None, optional
        Numerical vertical level. ``None`` indicates that no numerical
        vertical coordinate applies to the variable.
    unit : str | None, optional
        Unit of the vertical level, when applicable.
    """

    type: VerticalCoordinateType
    level: int | float | None = None
    unit: str | None = None


@dataclass(frozen=True)
class VariableSpecification:
    """Semantic specification of a physical variable.

    Parameters
    ----------
    name : str
        Variable name used by the dataset and model.
    param : str
        Physical parameter represented by the variable.
    vertical_coordinate : VerticalCoordinate
        Vertical-coordinate metadata associated with the variable.
    temporal_operator : TemporalOperator
        Temporal operation represented by the variable.
    temporal_window : int | float | None, optional
        Duration of the temporal operation, when applicable.
    """

    name: str
    param: str
    vertical_coordinate: VerticalCoordinate | None = None
    temporal_operator: TemporalOperator | None = None
    temporal_window: int | float | None = None
    value_unit: str | None = None
    kind: Literal["physical", "forcing"] = "physical"


@dataclass(frozen=True)
class DomainVariableMetadata:
    """Tensorized metadata for an ordered set of domain variables.

    Categorical metadata is represented by foundation vocabulary indices,
    while continuous metadata is represented by floating-point values.
    Boolean masks distinguish missing or non-applicable continuous metadata
    from valid numerical values.

    All tensors have shape ``[num_variables]`` and preserve the ordering of
    the requested domain variables.
    """

    param_ids: torch.Tensor
    vertical_type_ids: torch.Tensor
    temporal_operator_ids: torch.Tensor

    vertical_levels: torch.Tensor
    temporal_windows: torch.Tensor

    has_vertical_level: torch.Tensor
    has_temporal_window: torch.Tensor
    is_forcing: torch.Tensor


class VariableVocabulary:
    """Foundation vocabulary describing the variables known to the model.

    The vocabulary maps variable names to physical variable specifications
    and assigns stable integer indices to categorical metadata such as
    parameter, vertical-coordinate type, and temporal operator.

    The vocabulary is constructed from the foundation variable superset and
    can subsequently be queried with arbitrary domain subsets, such as global,
    stretched-grid, or LAM variables. Domain-specific variable ordering does
    not modify the foundation vocabulary.

    Parameters
    ----------
    specifications : dict[str, VariableSpecification]
        Mapping from variable names to their semantic specifications.
    param_to_id : dict[str, int]
        Mapping from physical parameters to foundation indices.
    vertical_type_to_id : dict[str, int]
        Mapping from vertical-coordinate types to foundation indices.
    temporal_operator_to_id : dict[str, int]
        Mapping from temporal operators to foundation indices.
    """

    def __init__(
        self,
        specifications: dict[str, VariableSpecification],
        param_to_id: dict[str, int],
        vertical_type_to_id: dict[str, int],
        temporal_operator_to_id: dict[str, int],
    ) -> None:
        self.specification_by_name = specifications

        self.param_to_id = param_to_id
        self.vertical_type_to_id = vertical_type_to_id
        self.temporal_operator_to_id = temporal_operator_to_id

    # ------------------------------------------------------------------
    # Metadata extraction
    # ------------------------------------------------------------------

    @staticmethod
    def fetch_temporal_information(
        mars: dict[str, Any],
    ) -> tuple[float | None, TemporalOperator]:
        """Extract temporal semantics from MARS metadata.

        NOTE:
        This is intentionally conservative for now. The exact mapping of
        accumulation / mean / maximum / minimum should eventually use
        explicit metadata rather than guessing from the presence of step.
        """
        time = mars.get("time")
        step = mars.get("step")

        if time == 0 and step == 0:
            return None, "instantaneous"

        if time is None and step is None:
            return None, "instantaneous"

        # TODO:
        # Replace this with explicit temporal-operator metadata when
        # available.
        temporal_operator: TemporalOperator = "accumulation"

        # TODO:
        # Canonicalize the temporal window to a known physical unit
        # such as seconds once the exact semantics of `step` are known.
        temporal_window = float(time) if step is not None else None

        return temporal_window, temporal_operator

    @staticmethod
    def _fetch_height(
        mars: dict[str, Any],
    ) -> tuple[str | None, int | None]:
        """Extract height from surface parameters such as 2t and 10u.

        Examples:
            2t  -> ("t", 2)
            10u -> ("u", 10)
            sp  -> (None, None)
        """
        if mars.get("levtype") != "sfc":
            return None, None

        match = re.match(
            r"^(\d+)(.+)$",
            mars.get("param", ""),
        )

        if match is None:
            return None, None

        height, param = match.groups()

        return param, int(height)

    @staticmethod
    def _fetch_level_and_type(
        mars: dict[str, Any],
    ) -> tuple[
        str | None,
        float | None,
        VerticalCoordinateType,
        str | None,
    ]:
        """Extract the physical vertical-coordinate description."""

        level = mars.get("levelist")
        levtype = mars.get("levtype")

        # --------------------------------------------------------------
        # Pressure-level variable
        #
        # Example:
        #   t_850 -> param=t, type=pressure, level=850, unit=hPa
        # --------------------------------------------------------------
        if levtype == "pl" and level is not None:
            return (
                None,
                float(level),
                "pressure",
                "hPa",
            )

        # --------------------------------------------------------------
        # Surface or height-above-surface variable
        #
        # Examples:
        #   2t  -> param=t, type=height, level=2, unit=m
        #   10u -> param=u, type=height, level=10, unit=m
        #   sp  -> param=sp, type=surface, level=None
        # --------------------------------------------------------------
        if levtype == "sfc":
            param_group, height = VariableVocabulary._fetch_height(mars)

            if height is not None:
                return (
                    param_group,
                    float(height),
                    "height_above_ground",
                    "m",
                )

            return (
                None,
                None,
                "surface",
                None,
            )

        # --------------------------------------------------------------
        # TODO: Explicit handling for model/layer coordinates.
        #
        # Until metadata for those coordinates is available, variables
        # without a known vertical coordinate are treated as surface-like
        # / non-applicable vertical coordinates.
        # --------------------------------------------------------------
        return (
            None,
            None,
            "surface",
            None,
        )

    @staticmethod
    def make_specification(
        name: str,
        metadata: dict[str, dict[str, Any]],
    ) -> VariableSpecification | None:
        """Construct the semantic specification of a dataset variable.

        Extracts the physical parameter, vertical-coordinate metadata, and
        temporal metadata from the available dataset metadata.

        Variables for which the required physical metadata is unavailable, such
        as computed forcings, are currently excluded.

        Parameters
        ----------
        name : str
            Name of the variable.
        metadata : dict[str, dict[str, Any]]
            Dataset metadata indexed by variable name.

        Returns
        -------
        VariableSpecification | None
            Semantic variable specification, or ``None`` when the variable cannot
            currently be represented by the physical metadata vocabulary.
        """

        variable_metadata = metadata[name]
        mars = variable_metadata.get(
            "mars",
            variable_metadata,
        )

        value_unit = variable_metadata.get("units", mars.get("units"))

        if mars.get("levtype") is None:
            return VariableSpecification(
                name=name,
                param=mars.get("param", name),
                vertical_coordinate=None,
                temporal_operator=None,
                temporal_window=None,
                value_unit=value_unit,
                kind="forcing",
            )

        param = mars.get("param", name)
        if name in {"msl", "mslp"} or param in {"msl", "mslp"}:
            vertical_coordinate = VerticalCoordinate(
                type="height_above_sea", level=0.0, unit="m"
            )
            param = "p"
        elif name == "sp" or param == "sp":
            vertical_coordinate = VerticalCoordinate(
                type="height_above_ground", level=0.0, unit="m"
            )
            param = "p"
        elif name == "tp" or param == "tp":
            vertical_coordinate = VerticalCoordinate(
                type="height_above_ground", level=0.0, unit="m"
            )
            param = "tp"
        else:
            (
                param_group,
                level,
                vertical_type,
                unit,
            ) = VariableVocabulary._fetch_level_and_type(mars)

            vertical_coordinate = VerticalCoordinate(
                type=vertical_type,
                level=level,
                unit=unit,
            )
            param = param_group if param_group is not None else param

        (
            temporal_window,
            temporal_operator,
        ) = VariableVocabulary.fetch_temporal_information(mars)
        return VariableSpecification(
            name=name,
            param=param,
            vertical_coordinate=vertical_coordinate,
            temporal_operator=temporal_operator,
            temporal_window=temporal_window,
            value_unit=value_unit,
            kind="physical",
        )

    # ------------------------------------------------------------------
    # Foundation vocabulary construction
    # ------------------------------------------------------------------

    @classmethod
    def from_foundation(
        cls,
        metadata: dict[str, dict[str, Any]],
    ) -> "VariableVocabulary":
        """Construct the variable vocabulary for foundation training.

        Builds the vocabulary from every variable described in ``metadata``.
        Categorical metadata values are assigned stable foundation indices that
        define the embedding tables used by the model.

        The resulting vocabulary represents the variable superset known during
        foundation training. During transfer learning or inference, this
        vocabulary should be restored from the checkpoint rather than rebuilt
        from a domain-specific subset.

        Parameters
        ----------
        metadata : dict[str, dict[str, Any]]
            Dataset metadata indexed by variable name.

        Returns
        -------
        VariableVocabulary
            Foundation variable vocabulary.
        """
        specifications: dict[str, VariableSpecification] = {}
        for name in metadata:
            spec = cls.make_specification(
                name=name,
                metadata=metadata,
            )
            if spec is None:
                continue

            specifications[name] = spec
        return cls._from_specifications(specifications)

    @classmethod
    def from_datasets(
        cls,
        metadata: dict[str, dict[str, dict[str, Any]]],
    ) -> "VariableVocabulary":
        """Build one stable vocabulary from the union of all domain fields."""
        specifications: dict[str, VariableSpecification] = {}
        for dataset_name, dataset_metadata in metadata.items():
            domain_vocabulary = cls.from_foundation(dataset_metadata)
            for name, specification in domain_vocabulary.specification_by_name.items():
                previous = specifications.get(name)
                if previous is not None and previous != specification:
                    raise ValueError(
                        f"Variable {name!r} has incompatible metadata in dataset {dataset_name!r}: "
                        f"{previous!r} != {specification!r}"
                    )
                specifications[name] = specification

        return cls._from_specifications(specifications)

    @classmethod
    def _from_specifications(
        cls,
        specifications: dict[str, VariableSpecification],
    ) -> "VariableVocabulary":
        """Assign deterministic categorical IDs to a specification union."""
        physical = [spec for spec in specifications.values() if spec.kind == "physical"]
        param_to_id = {
            value: index
            for index, value in enumerate(sorted({spec.param for spec in physical}))
        }
        vertical_type_to_id = {
            value: index
            for index, value in enumerate(
                sorted({spec.vertical_coordinate.type for spec in physical})
            )
        }
        temporal_operator_to_id = {
            value: index
            for index, value in enumerate(
                sorted({spec.temporal_operator for spec in physical})
            )
        }
        return cls(
            specifications=dict(sorted(specifications.items())),
            param_to_id=param_to_id,
            vertical_type_to_id=vertical_type_to_id,
            temporal_operator_to_id=temporal_operator_to_id,
        )

    # ------------------------------------------------------------------
    # Runtime variable selection
    # ------------------------------------------------------------------

    def get_variables(
        self,
        names: str | list[str],
        device: Optional[torch.device] = None,
    ) -> DomainVariableMetadata:
        """Return tensorized metadata for the requested domain variables.

        Maps an ordered set of variable names from the current domain to their
        corresponding entries in the foundation vocabulary. The returned
        metadata preserves the ordering of ``names``.

        Parameters
        ----------
        names : str | list[str]
            Variable name or ordered list of variable names.
        device : torch.device, optional
            Device on which to construct the metadata tensors.
            If None, use the default PyTorch device.
        Returns
        -------
        DomainVariableMetadata
            Tensorized physical metadata for the requested variables.

        Raises
        ------
        KeyError
            If a requested variable is not present in the foundation vocabulary.
        """
        if isinstance(names, str):
            names = [names]

        unknown = [name for name in names if name not in self.specification_by_name]

        if unknown:
            raise KeyError(f"Unknown variable in global vocabulary: {unknown}")

        specs = [self.specification_by_name[name] for name in names]

        return self.tensorize(specs, device=device)

    # ------------------------------------------------------------------
    # Tensorization
    # ------------------------------------------------------------------

    def tensorize(
        self,
        specs: list[VariableSpecification],
        device: Optional[torch.device] = None,
    ) -> DomainVariableMetadata:
        """Convert variable specifications to model-ready metadata tensors.

        Categorical metadata is converted to foundation vocabulary indices.
        Continuous metadata is represented as floating-point values, with zero
        used as a placeholder when a value is not applicable. Boolean masks
        indicate whether each continuous value is physically present.

        Parameters
        ----------
        specs : list[VariableSpecification]
            Ordered variable specifications to tensorize.
        device : torch.device, optional
            Device on which to construct the metadata tensors.
            If None, use the default PyTorch device.
        Returns
        -------
        DomainVariableMetadata
            Tensorized metadata preserving the ordering of ``specs``.
        """
        return DomainVariableMetadata(
            # ----------------------------------------------------------
            # Categorical
            # ----------------------------------------------------------
            param_ids=torch.tensor(
                [
                    self.param_to_id[spec.param] if spec.kind == "physical" else -1
                    for spec in specs
                ],
                dtype=torch.long,
                device=device,
            ),
            vertical_type_ids=torch.tensor(
                [
                    (
                        self.vertical_type_to_id[spec.vertical_coordinate.type]
                        if spec.kind == "physical"
                        else -1
                    )
                    for spec in specs
                ],
                dtype=torch.long,
                device=device,
            ),
            temporal_operator_ids=torch.tensor(
                [
                    (
                        self.temporal_operator_to_id[spec.temporal_operator]
                        if spec.kind == "physical"
                        else -1
                    )
                    for spec in specs
                ],
                dtype=torch.long,
                device=device,
            ),
            # ----------------------------------------------------------
            # Continuous
            # ----------------------------------------------------------
            vertical_levels=torch.tensor(
                [
                    (
                        float(spec.vertical_coordinate.level)
                        if (
                            spec.vertical_coordinate is not None
                            and spec.vertical_coordinate.level is not None
                        )
                        else 0.0
                    )
                    for spec in specs
                ],
                dtype=torch.float32,
                device=device,
            ),
            temporal_windows=torch.tensor(
                [
                    (
                        0.0
                        if spec.temporal_window is None
                        else float(spec.temporal_window)
                    )
                    for spec in specs
                ],
                dtype=torch.float32,
                device=device,
            ),
            # ----------------------------------------------------------
            # Missing-value masks
            # ----------------------------------------------------------
            has_vertical_level=torch.tensor(
                [
                    spec.vertical_coordinate is not None
                    and spec.vertical_coordinate.level is not None
                    for spec in specs
                ],
                dtype=torch.bool,
                device=device,
            ),
            has_temporal_window=torch.tensor(
                [spec.temporal_window is not None for spec in specs],
                dtype=torch.bool,
                device=device,
            ),
            is_forcing=torch.tensor(
                [spec.kind == "forcing" for spec in specs],
                dtype=torch.bool,
                device=device,
            ),
        )

    # ------------------------------------------------------------------
    # Checkpoint serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize the foundation variable vocabulary.

        Returns
        -------
        dict[str, Any]
            Serializable representation containing the variable specifications
            and categorical foundation index mappings.
        """
        return {
            "param_to_id": dict(self.param_to_id),
            "vertical_type_to_id": dict(self.vertical_type_to_id),
            "temporal_operator_to_id": dict(self.temporal_operator_to_id),
            "specifications": {
                name: {
                    "name": spec.name,
                    "param": spec.param,
                    "vertical_coordinate": (
                        {
                            "type": (spec.vertical_coordinate.type),
                            "level": (spec.vertical_coordinate.level),
                            "unit": (spec.vertical_coordinate.unit),
                        }
                        if spec.vertical_coordinate is not None
                        else None
                    ),
                    "temporal_operator": (spec.temporal_operator),
                    "temporal_window": (spec.temporal_window),
                    "value_unit": (spec.value_unit),
                    "kind": (spec.kind),
                }
                for name, spec in self.specification_by_name.items()
            },
        }

    @classmethod
    def from_dict(
        cls,
        state: dict[str, Any],
    ) -> "VariableVocabulary":
        """Restore a foundation variable vocabulary from serialized state.

        Restores both the semantic variable specifications and the original
        categorical index mappings, preserving the meaning of learned embedding
        rows across checkpoint loading, transfer learning, and inference.

        Parameters
        ----------
        state : dict[str, Any]
            Serialized vocabulary produced by :meth:`to_dict`.

        Returns
        -------
        VariableVocabulary
            Restored foundation variable vocabulary.
        """
        specifications: dict[
            str,
            VariableSpecification,
        ] = {}

        for name, spec in state["specifications"].items():
            kind = spec.get("kind", "physical")
            vertical_data = spec["vertical_coordinate"]

            vertical_coordinate = (
                VerticalCoordinate(
                    type=vertical_data["type"],
                    level=vertical_data["level"],
                    unit=vertical_data["unit"],
                )
                if vertical_data is not None
                else None
            )

            specifications[name] = VariableSpecification(
                name=spec["name"],
                param=spec["param"],
                kind=kind,
                vertical_coordinate=vertical_coordinate,
                temporal_operator=spec["temporal_operator"],
                temporal_window=spec["temporal_window"],
                value_unit=spec.get("value_unit"),
            )

        return cls(
            specifications=specifications,
            param_to_id=dict(state["param_to_id"]),
            vertical_type_to_id=dict(state["vertical_type_to_id"]),
            temporal_operator_to_id=dict(state["temporal_operator_to_id"]),
        )
