# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from abc import abstractmethod
from collections.abc import Mapping

import torch

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.training.losses.scalers.base_scaler import BaseScaler
from anemoi.training.utils.enums import TensorDim
from anemoi.utils.dates import as_timedelta
from anemoi.utils.dates import frequency_to_string

LOGGER = logging.getLogger(__name__)


class BaseTendencyScaler(BaseScaler):
    """Configurable method to scale prognostic variables based on data statistics and statistics_tendencies."""

    scale_dims: TensorDim = TensorDim.VARIABLE

    def __init__(
        self,
        data_indices: IndexCollection,
        statistics: dict,
        statistics_tendencies: Mapping | None,
        timestep: str | None = None,
        norm: str | None = None,
        nodes_name: str | None = None,
        **kwargs,
    ) -> None:
        """Initialise variable level scaler.

        Parameters
        ----------
        data_indices : IndexCollection
            Collection of data indices.
        statistics : dict
            Data statistics dictionary
        statistics_tendencies : dict
            Data statistics dictionary for tendencies
        timestep : str, optional
            Tendency statistics lead time. Defaults to the first available lead time.
        norm : str, optional
            Type of normalization to apply. Options are None, unit-sum, unit-mean and l1.
        nodes_name : str, optional
            Name of the dataset the scaler belongs to.
        """
        super().__init__(norm=norm)
        del kwargs
        self.data_indices = data_indices
        self.statistics = statistics
        self.statistics_tendencies = None
        self.timestep = None

        if statistics_tendencies is not None:
            assert isinstance(statistics_tendencies, Mapping), "statistics_tendencies must be a mapping."
            assert "lead_times" in statistics_tendencies, "statistics_tendencies must contain 'lead_times' key."

            lead_times = statistics_tendencies.get("lead_times")
            assert lead_times is not None, "lead_times must be a non-empty list"
            lead_times = list(lead_times)
            assert lead_times, "lead_times must be a non-empty list"
            if timestep is None:
                timestep = lead_times[0]
                LOGGER.warning(
                    "%s: no timestep configured for dataset %r, defaulting to the first lead time %r.",
                    type(self).__name__,
                    nodes_name,
                    timestep,
                )
            self.timestep = frequency_to_string(as_timedelta(timestep))
            self.statistics_tendencies = statistics_tendencies.get(self.timestep)
            assert self.statistics_tendencies is not None, f"No tendency statistics for timestep '{self.timestep}'."
        else:
            LOGGER.warning(
                "%s: dataset %r has no tendency statistics, its prognostic variables will be scaled by 1.0.",
                type(self).__name__,
                nodes_name,
            )

    @abstractmethod
    def get_level_scaling(self, variable_level: int) -> float: ...

    def get_scaling_values(self, **_kwargs) -> torch.Tensor:
        variable_level_scaling = torch.ones((len(self.data_indices.data.output.full),), dtype=torch.float32)

        # Without tendency statistics every prognostic keeps a scaling of one.
        if self.statistics_tendencies is None:
            return variable_level_scaling

        model_output = self.data_indices.model.output
        prognostic_idx = set(model_output.prognostic.tolist())
        prognostic_names = {name for name, idx in model_output.name_to_index.items() if idx in prognostic_idx}

        # Iterate over the data.output space (loss-tensor layout): statistics are looked up with the
        # data index, and the scaling is written at the variable's position in the loss tensor.
        index_to_name = {idx: name for name, idx in self.data_indices.data.output.name_to_index.items()}
        for position, raw_idx in enumerate(self.data_indices.data.output.full.tolist()):
            if index_to_name[raw_idx] not in prognostic_names:
                continue
            variable_stdev = self.statistics["stdev"][raw_idx]
            variable_tendency_stdev = self.statistics_tendencies["stdev"][raw_idx]
            variable_level_scaling[position] *= self.get_level_scaling(variable_stdev, variable_tendency_stdev)

        return variable_level_scaling


class NoTendencyScaler(BaseTendencyScaler):
    """No scaling by tendency statistics."""

    def get_level_scaling(self, variable_stdev: float, variable_tendency_stdev: float) -> float:
        del variable_stdev, variable_tendency_stdev
        return 1.0


class StdevTendencyScaler(BaseTendencyScaler):
    """Scale loses by standard deviation of tendency statistics."""

    def get_level_scaling(self, variable_stdev: float, variable_tendency_stdev: float) -> float:
        return variable_stdev / variable_tendency_stdev


class VarTendencyScaler(BaseTendencyScaler):
    """Scale loses by variance of tendency statistics."""

    def get_level_scaling(self, variable_stdev: float, variable_tendency_stdev: float) -> float:
        return variable_stdev**2 / variable_tendency_stdev**2
