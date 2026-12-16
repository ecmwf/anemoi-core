# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Triton import shared by the graph kernels, with stand-ins so that the modules import without Triton."""

import logging

LOGGER = logging.getLogger(__name__)


class DummyModule:
    """Dummy module to allow import of Triton modules when Triton is not available."""

    def __getattribute__(self, name):
        return DummyModule()

    def __call__(self, *_, **__):
        return DummyModule()

    def __getitem__(self, key):
        return DummyModule()


try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    HAS_TRITON = True
except ImportError as e:  # pragma: no cover - triton ships with CUDA builds of torch
    LOGGER.debug("Triton failed to import, the graph kernels fall back to torch: %s", e)
    triton = DummyModule()
    tl = DummyModule()
    libdevice = DummyModule()
    HAS_TRITON = False
