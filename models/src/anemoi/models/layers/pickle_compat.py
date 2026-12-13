# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Helpers for modules unpickled from checkpoints saved by older versions."""

from typing import Any

from torch import nn


def fill_missing_attributes(module: nn.Module, **defaults: Any) -> None:
    """Give a module unpickled from an older version the attributes it lacks.

    Inference checkpoints pickle whole modules, so a module saved before an attribute existed
    comes back without it. Call from ``__setstate__``; existing attributes, submodules,
    parameters and buffers are left alone.

    Parameters
    ----------
    module : nn.Module
        The unpickled module.
    **defaults : Any
        Attribute names and the values to give them when missing.
    """
    for name, value in defaults.items():
        if not hasattr(module, name):
            setattr(module, name, value)
