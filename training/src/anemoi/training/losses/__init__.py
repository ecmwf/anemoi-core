# (C) Copyright 2024- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from .aggregate import TimeAggregateLossWrapper
from .bce import BinaryCrossEntropyLoss
from .combined import CombinedLoss
from .cross_entropy import CrossEntropyLoss
from .energy_score import EnergyScoreLoss
from .gradient_scaling import LossGradientScaler
from .graph_edge_crps import GraphEdgeCRPSLoss
from .graph_edge_energy_score import GraphEdgeEnergyScoreLoss
from .graph_energy_score import GraphEnergyScoreLoss
from .graph_laplacian_smoothness import GraphLaplacianSmoothnessLoss
from .graph_variogram_score import GraphVariogramScoreLoss
from .huber import HuberLoss
from .kcrps import CRPS
from .logcosh import LogCoshLoss
from .loss import get_loss_function
from .mae import MAELoss
from .mse import MSELoss
from .multiscale import MultiscaleLossWrapper
from .rmse import RMSELoss
from .spectral import (
    FourierCorrelationLoss,
    LogFFT2Distance,
    LogSpectralDistance,
    PowerSpectrumLoss,
    SpectralAMSELoss,
    SpectralCRPSLoss,
)
from .temporal_variogram_score import TemporalVariogramScoreLoss
from .variable_mapper import LossVariableMapper
from .wavelet import DTCWT2DLoss

__all__ = [
    "CRPS",
    "BinaryCrossEntropyLoss",
    "CombinedLoss",
    "CrossEntropyLoss",
    "DTCWT2DLoss",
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
    "LossGradientScaler",
    "LossVariableMapper",
    "MAELoss",
    "MSELoss",
    "MultiscaleLossWrapper",
    "PowerSpectrumLoss",
    "RMSELoss",
    "SpectralAMSELoss",
    "SpectralCRPSLoss",
    "TemporalVariogramScoreLoss",
    "TimeAggregateLossWrapper",
    "get_loss_function",
]
