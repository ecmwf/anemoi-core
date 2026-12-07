# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
from functools import reduce
from importlib.util import find_spec

import torch
import torch_geometric
from hydra.utils import get_class
from numpy import unique
from omegaconf import DictConfig
from torch.nn import Module

LOGGER = logging.getLogger(__name__)


def _get_compile_entry(module: str, compile_config: DictConfig) -> DictConfig | None:
    """Search the compile config for an entry c module name.

    module: str -> full module name e.g. 'anemoi.models.layers.conv.GraphTransformerConv'
    compile_config : DictConfig -> The 'compile' entry within the models config

    returns: None, if 'module' is not listed within 'compile_config'. Otherwise returns the modules entry.

    """
    for entry in compile_config:
        if get_class(entry["module"]) is type(module):
            return entry

    return None


def _meets_library_versions_for_compile() -> bool:
    """Returns True if minimum library versions for compilation in Anemoi is met."""
    has_triton = True
    if find_spec("triton") is None:
        msg = "Triton not installed! Consider installing Triton to "
        msg += "enable compilation and improve speed and memory usage."
        LOGGER.warning(msg)
        has_triton = False

    version_req = torch.__version__ >= "2.6" and torch_geometric.__version__ >= "2.6"

    if not version_req:
        msg = "Minimum library versions for compilation not met. "
        msg += f"torch: v{torch.__version__}<2.6 or torch_geometric: v{torch_geometric.__version__}<2.6. "
        msg += "Please upgrade these libraries to enable compilation."
        LOGGER.warning(msg)

    return version_req and has_triton


def mark_for_compilation(model: Module, compile_config: DictConfig | None) -> Module:
    """Marks modules within 'model' for compilation, according to 'compile_config'.

    Modules are not compiled here. The compilation will occur
    automatically before the first forward iteration.

    A module may define ``compile_for_training()`` to select what should
    be compiled. All other modules use ``torch.nn.Module.compile()``.

    returns an updated model, with modules marked for compilation
    """
    if compile_config is None:
        return model

    if not _meets_library_versions_for_compile():
        return model

    default_compile_options = {}
    compiled_modules = []
    # Loop through all modules
    for name, module in model.named_modules():
        entry = _get_compile_entry(module, compile_config)
        # entry is 'None' if compilation was not requested for this module
        if entry is not None:
            options = entry.get("options", default_compile_options)

            LOGGER.debug("%s will be compiled with the following options: %s", str(module), str(options))
            # It is just marked for JIT-compilation later
            # It will be compiled before its first forward pass

            compile_for_training = getattr(module, "compile_for_training", None)
            if compile_for_training is not None:
                compile_for_training(**options)
            else:
                module.compile(**options)

            parts = name.split(".")
            parent = reduce(getattr, parts[:-1], model)
            LOGGER.debug("Replacing %s with a compiled version", str(parts[-1]))
            setattr(parent, parts[-1], module)

            compiled_modules.append(entry.module)

    LOGGER.info("The following modules will be compiled: %s", str(unique(compiled_modules)))

    return model


class CompiledCallPrepass:
    """Mixin for modules which need an eager pre-pass before their compiled forward.

    Some modules cache data-dependent metadata (e.g. chunking plans or halo-exchange info) which
    cannot be built inside a compiled region, or inside a checkpointed region of one. After
    `module.compile()`, `compile_prepass(*args, **kwargs)` is run eagerly before every compiled
    call, so the caches are populated before dynamo traces forward. Must come before nn.Module
    in the class bases.
    """

    def compile_prepass(self, *args, **kwargs) -> None:
        """Run eagerly before each compiled call with the forward arguments. Should be cheap once cached."""

    def compile(self, *args, **kwargs) -> None:
        super().compile(*args, **kwargs)
        self._compiled_forward_impl = self._compiled_call_impl
        self._compiled_call_impl = self._compiled_call_with_prepass

    def _compiled_call_with_prepass(self, *args, **kwargs):
        self.compile_prepass(*args, **kwargs)
        return self._compiled_forward_impl(*args, **kwargs)

    def __getstate__(self) -> dict:
        # like nn.Module, which drops _compiled_call_impl, don't pickle the compiled forward
        state = super().__getstate__()
        state.pop("_compiled_forward_impl", None)
        return state
