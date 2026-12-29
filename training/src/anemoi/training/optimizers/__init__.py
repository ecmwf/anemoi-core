# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import torch

from .composite import CompositeOptimizer

__all__ = ["CompositeOptimizer"]

if hasattr(torch.optim, "Muon"):  # PyTorch 2.9 or later
    from .muon import Muon

    __all__ += ["Muon"]
