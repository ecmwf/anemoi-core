# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
import operator
from collections.abc import Iterable

import yaml
from omegaconf import OmegaConf

from anemoi.models.data_indices.index import BaseIndex
from anemoi.models.data_indices.index import DataIndex
from anemoi.models.data_indices.index import ModelIndex
from anemoi.models.data_indices.tensor import BaseTensorIndex
from anemoi.models.data_indices.tensor import InputTensorIndex
from anemoi.models.data_indices.tensor import OutputTensorIndex

LOGGER = logging.getLogger(__name__)


class IndexCollection:
    """Collection of data and model indices."""

    @staticmethod
    def _contiguous_span(indices: list[int]) -> tuple[bool, int, int]:
        """Return whether indices form a contiguous run and, if so, its start and length."""
        if not indices:
            return True, 0, 0
        start = indices[0]
        for offset, index in enumerate(indices):
            if index != start + offset:
                return False, 0, 0
        return True, start, len(indices)

    def __init__(self, data_config, name_to_index) -> None:
        self.config = OmegaConf.to_container(data_config, resolve=True)
        self.name_to_index = dict(sorted(name_to_index.items(), key=operator.itemgetter(1)))
        self.forcing = (
            []
            if data_config.get("forcing", None) is None
            else OmegaConf.to_container(data_config.forcing, resolve=True)
        )
        self.diagnostic = (
            []
            if data_config.get("diagnostic", None) is None
            else OmegaConf.to_container(data_config.diagnostic, resolve=True)
        )
        self.target = (
            [] if data_config.get("target", None) is None else OmegaConf.to_container(data_config.target, resolve=True)
        )
        self.corrector = (
            []
            if data_config.get("corrector", None) is None
            else OmegaConf.to_container(data_config.corrector, resolve=True)
        )
        self.decoder_forcing = (
            []
            if data_config.get("decoder_forcing", None) is None
            else OmegaConf.to_container(data_config.decoder_forcing, resolve=True)
        )
        # decoder_forcing may overlap with forcing (same variable read at different time steps).
        # Decoder-forcing-only variables (not also in forcing) are excluded here so they are
        # not classified as prognostic.
        defined_variables = set.union(
            set(self.forcing),
            set(self.diagnostic),
            set(self.target),
            set(self.corrector),
            set(self.decoder_forcing),
        )
        self.prognostic = [v for v in self.name_to_index.keys() if v not in defined_variables]

        assert set(self.diagnostic).isdisjoint(self.forcing), (
            f"Diagnostic and forcing variables overlap: {set(self.diagnostic).intersection(self.forcing)}. ",
            "Please drop them at a dataset-level to exclude them from the training data.",
        )
        assert set(self.diagnostic).isdisjoint(self.target), (
            f"Diagnostic and target variables overlap: {set(self.diagnostic).intersection(self.target)}. ",
            "Please drop them at a dataset-level to exclude them from the training data.",
        )
        assert set(self.corrector).isdisjoint(self.forcing), (
            f"Corrector and forcing variables overlap: {set(self.corrector).intersection(self.forcing)}. ",
            "Please drop them at a dataset-level to exclude them from the training data.",
        )
        assert set(self.corrector).isdisjoint(self.diagnostic), (
            f"Corrector and diagnostic variables overlap: {set(self.corrector).intersection(self.diagnostic)}. ",
            "Please drop them at a dataset-level to exclude them from the training data.",
        )
        # decoder_forcing is deliberately allowed to overlap with forcing: the same variable
        # can be used as a regular forcing at time t (encoder input) AND as a decoder-forcing
        # at time t+1 (injected pre-decoder). It must not overlap with other categories.
        assert set(self.decoder_forcing).isdisjoint(self.diagnostic), (
            f"Decoder-forcing and diagnostic variables overlap: "
            f"{set(self.decoder_forcing).intersection(self.diagnostic)}.",
        )
        assert set(self.decoder_forcing).isdisjoint(self.corrector), (
            f"Decoder-forcing and corrector variables overlap: "
            f"{set(self.decoder_forcing).intersection(self.corrector)}.",
        )
        assert set(self.decoder_forcing).isdisjoint(self.target), (
            f"Decoder-forcing and target variables overlap: {set(self.decoder_forcing).intersection(self.target)}.",
        )
        name_to_index_model_input = {
            name: i
            for i, name in enumerate(
                key
                for key in self.name_to_index
                if key in self.forcing or key in self.prognostic or key in self.corrector
            )
        }
        name_to_index_model_output = {
            name: i
            for i, name in enumerate(
                key for key in self.name_to_index if key in self.prognostic or key in self.diagnostic
            )
        }
        self.data = DataIndex(
            diagnostic=self.diagnostic,
            forcing=self.forcing,
            target=self.target,
            corrector=self.corrector,
            decoder_forcing=self.decoder_forcing,
            name_to_index=self.name_to_index,
        )
        self.model = ModelIndex(
            diagnostic=self.diagnostic,
            forcing=self.forcing,
            target=self.target,
            corrector=self.corrector,
            decoder_forcing=self.decoder_forcing,
            name_to_index_model_input=name_to_index_model_input,
            name_to_index_model_output=name_to_index_model_output,
        )
        self.data_full_ordered_names = [
            name for name, _ in sorted(self.name_to_index.items(), key=operator.itemgetter(1))
        ]
        self.data_full_name_to_position = {name: position for position, name in enumerate(self.data_full_ordered_names)}
        self.data_output_positions_in_data_full = [
            self.data_full_name_to_position[name] for name in self.data.output.ordered_names
        ]
        self.model_output_positions_in_data_full = [
            self.data_full_name_to_position[name] for name in self.model.output.ordered_names
        ]
        self.model_output_positions_in_data_output = self.data.output.positions_for_names(
            self.model.output.ordered_names
        )
        data_output_size = len(self.data.output.ordered_names)
        self.model_output_in_data_output_is_identity = len(
            self.model_output_positions_in_data_output
        ) == data_output_size and self.model_output_positions_in_data_output == list(range(data_output_size))
        (
            self.model_output_in_data_output_is_contiguous,
            self.model_output_in_data_output_contiguous_start,
            self.model_output_in_data_output_contiguous_length,
        ) = self._contiguous_span(self.model_output_positions_in_data_output)

    def __repr__(self) -> str:
        return f"IndexCollection(data_config={self.config}, name_to_index={self.name_to_index})"

    def __eq__(self, other):
        if not isinstance(other, IndexCollection):
            # don't attempt to compare against unrelated types
            return NotImplemented

        return self.model == other.model and self.data == other.data

    def __getitem__(self, key):
        return getattr(self, key)

    def todict(self):
        return {
            "data": self.data.todict(),
            "model": self.model.todict(),
        }

    @staticmethod
    def representer(dumper, data):
        return dumper.represent_scalar(f"!{data.__class__.__name__}", repr(data))

    def compare_variables(
        self,
        ckpt_name_to_index: dict[str, int],
        data_name_to_index: dict[str, int],
        ignore_variables: Iterable[str] = (),
        *,
        allow_subset: bool = False,
    ) -> None:
        """Compare the order of the variables in the model from checkpoint and the data.

        Parameters
        ----------
        ckpt_name_to_index : dict[str, int]
            The dictionary mapping variable names to their indices in the checkpoint/model.
        data_name_to_index : dict[str, int]
            The dictionary mapping variable names to their indices in the data.
        ignore_variables : Iterable[str], optional
            Loss-only (``target``-category) variables that are neither model inputs nor
            outputs. They may be added or removed between checkpoint and data without
            affecting the model tensors; when the variable sets differ only by such names
            and the *relative* order of all remaining variables is unchanged, the check
            passes. The ``target`` variables of this collection are always included.
        allow_subset : bool, optional
            When True, tolerate the current data being a strict subset of the checkpoint's
            variables (fine-tuning into a model with FEWER variables, e.g. issue #838), as
            long as the shared variables keep the same relative order. The dropped variables
            are logged and the check passes instead of raising, so the checkpoint's
            variable ordering does not need to match. Default False preserves the strict
            behaviour used by the sanity checks and normal training.

            This relaxes the *check* only. The variable-dependent encoder/decoder layers
            are re-initialised for the reduced set only by a loading strategy that skips
            shape-mismatched parameters — ``TransferLearningLoader``, or
            ``WeightsOnlyLoader`` / ``ColdStartLoader`` with ``skip_mismatched: true``. A
            plain weights load still treats the shape difference as an error.

        Raises
        ------
        ValueError
            If the variable order in the model and data is verifiably different. When
            allow_subset is True this is still raised if the current data introduces new
            variables or reorders the shared ones.
        """
        if ckpt_name_to_index is None:
            LOGGER.info("No variable order to compare. Skipping variable order check.")
            return

        if ckpt_name_to_index == data_name_to_index:
            LOGGER.info("The order of the variables in the model matches the order in the data.")
            LOGGER.debug("%s, %s", ckpt_name_to_index, data_name_to_index)
            return

        ignore = set(ignore_variables) | set(getattr(self, "target", None) or [])
        if ignore:
            ckpt_kept = {k: v for k, v in ckpt_name_to_index.items() if k not in ignore}
            data_kept = {k: v for k, v in data_name_to_index.items() if k not in ignore}
            if set(ckpt_kept) == set(data_kept) and sorted(ckpt_kept, key=ckpt_kept.get) == sorted(
                data_kept, key=data_kept.get
            ):
                changed = sorted((set(ckpt_name_to_index) ^ set(data_name_to_index)) & ignore)
                LOGGER.info(
                    "Variables differ from the checkpoint only by loss-only (target) variables %s; "
                    "the relative order of the remaining variables matches. Continuing.",
                    changed,
                )
                return

        keys1 = set(ckpt_name_to_index.keys())
        keys2 = set(data_name_to_index.keys())

        error_msg = ""

        # Find keys unique to each dictionary
        only_in_model = {key: ckpt_name_to_index[key] for key in (keys1 - keys2)}
        only_in_data = {key: data_name_to_index[key] for key in (keys2 - keys1)}

        # Find common keys
        common_keys = keys1 & keys2

        # Compare values for common keys
        different_values = {
            k: (ckpt_name_to_index[k], data_name_to_index[k])
            for k in common_keys
            if ckpt_name_to_index[k] != data_name_to_index[k]
        }

        LOGGER.warning(
            "The variables in the model do not match the variables in the data. "
            "If you're fine-tuning or pre-training, you may have to adjust the "
            "variable order and naming in your config.",
        )
        if only_in_model:
            LOGGER.warning("Variables only in model: %s", only_in_model)
        if only_in_data:
            LOGGER.warning("Variables only in data: %s", only_in_data)

        # Fine-tuning into a model with FEWER variables (issue #838): the current data is a
        # strict subset of the checkpoint's variables. This is a legitimate reduction as long
        # as the shared variables keep the same relative order, because the loading strategy
        # re-initialises the variable-dependent layers for the reduced set. Their absolute
        # indices are allowed to shift (removing variables re-indexes the survivors).
        if allow_subset and keys2 and not only_in_data:
            ckpt_order = sorted(common_keys, key=ckpt_name_to_index.__getitem__)
            data_order = sorted(common_keys, key=data_name_to_index.__getitem__)
            if ckpt_order == data_order:
                LOGGER.warning(
                    "Continuing with a reduced variable set (allow_subset=True): %d of %d "
                    "checkpoint variables are absent from the current data and will be "
                    "re-initialised: %s",
                    len(only_in_model),
                    len(keys1),
                    sorted(only_in_model),
                )
                return

        if set(only_in_model.values()) == set(only_in_data.values()):
            # This checks if the order is the same, but the naming is different. This is not be treated as an error.
            LOGGER.warning(
                "The variable naming is different, but the order appears to be the same. Continuing with training.",
            )
        else:
            # If the renamed variables are not in the same index locations, raise an error.
            error_msg += (
                "The variable order in the model and data is different.\n"
                "Please adjust the variable order in your config, you may need to "
                "use the 'reorder' and 'rename' key in the dataloader config.\n"
                "Refer to the Anemoi Datasets documentation for more information.\n"
            )
        if different_values:
            # If the variables are named the same but in different order, raise an error.
            error_msg += (
                f"Detected a different sort order of the same variables: {different_values}.\n"
                "Please adjust the variable order in your config, you may need to use the "
                f"'reorder' key in the dataloader config. With:\n `reorder: {ckpt_name_to_index}`\n"
            )

        if error_msg:
            LOGGER.error(error_msg)
            raise ValueError(error_msg)


for cls in [
    BaseTensorIndex,
    InputTensorIndex,
    OutputTensorIndex,
    BaseIndex,
    DataIndex,
    ModelIndex,
    IndexCollection,
]:
    yaml.add_representer(cls, cls.representer)
