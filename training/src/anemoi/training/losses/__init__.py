# (C) Copyright 2024- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from .aggregate import TimeAggregateLossWrapper
from .combined import CombinedLoss
from .energy_score import EnergyScoreLoss
from .graph_edge_crps import GraphEdgeCRPSLoss
from .graph_edge_energy_score import GraphEdgeEnergyScoreLoss
from .graph_energy_score import GraphEnergyScoreLoss
from .graph_smoothness import GraphLaplacianSmoothnessLoss
from .graph_variogram_score import GraphVariogramScoreLoss
from .huber import HuberLoss
from .increment_smoothness import SpectralIncrementSmoothnessLoss
from .kcrps import CRPS
from .logcosh import LogCoshLoss
from .loss import get_loss_function
from .mae import MAELoss
from .mse import MSELoss
from .multiscale import MultiscaleLossWrapper
from .nan_aware_mse import BandNaNAwareMSELoss
from .nan_aware_mse import NaNAwareMSELoss
from .obs_error import ObsErrorPerturbedLoss
from .obs_source_weighted import ObsSourceWeightedLoss
from .obs_source_weighted import ObsSourceWeightedMSELoss
from .refractivity import RefractivityOperatorLoss
from .rmse import RMSELoss
from .spectral import FourierCorrelationLoss
from .spectral import LogFFT2Distance
from .spectral import LogSpectralDistance
from .spectral import PowerSpectrumLoss
from .spectral import SpectralAMSELoss
from .spectral import SpectralCRPSLoss
from .target_identity import TargetIdentityLoss
from .variable_mapper import LossVariableMapper
from .weighted_mse import WeightedMSELoss

__all__ = [
    "CRPS",
    "BandNaNAwareMSELoss",
    "CombinedLoss",
    "EnergyScoreLoss",
    "FourierCorrelationLoss",
    "GraphEdgeCRPSLoss",
    "GraphEdgeEnergyScoreLoss",
    "GraphEnergyScoreLoss",
    "GraphLaplacianSmoothnessLoss",
    "GraphVariogramScoreLoss",
    "HuberLoss",
    "LogCoshLoss",
    "LogFFT2Distance",
    "LogSpectralDistance",
    "LossVariableMapper",
    "MAELoss",
    "MSELoss",
    "MultiscaleLossWrapper",
    "NaNAwareMSELoss",
    "ObsErrorPerturbedLoss",
    "ObsSourceWeightedLoss",
    "ObsSourceWeightedMSELoss",
    "PowerSpectrumLoss",
    "RMSELoss",
    "RefractivityOperatorLoss",
    "SpectralAMSELoss",
    "SpectralCRPSLoss",
    "SpectralIncrementSmoothnessLoss",
    "TargetIdentityLoss",
    "TimeAggregateLossWrapper",
    "WeightedMSELoss",
    "get_loss_function",
]
