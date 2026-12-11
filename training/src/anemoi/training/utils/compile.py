# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
import logging
import os

import torch
from omegaconf import DictConfig
from packaging import version

from anemoi.models.utils.compile import mark_for_compilation

LOGGER = logging.getLogger(__name__)


def subset_tensor(
    x: torch.Tensor,
    subset_indices: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, int | None]:
    """Wrapper around torch.index_select to subset a tensor along a given dimension.

    'x_subset = x[subset_indices]' will likely not compile, but 'torch.index_select(x, dim, index)' will.
    This wrapper exists to support rewriting the subsetting operation in torch.compile()-friendly way.

    The subset indices can be a tuple of indices or a single index or None.
    The subset_indices might not be a tensor, in which case it will be converted to a tensor.

    tuple can also contain Ellipsis to indicate that the last dimension should be used for subsetting.
    These must be guarded explicitly because torch.index_select does not support Ellipsis.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor | None, int | None]
    The subsetted tensor, the subset indices, and the subset dimension
    """
    # Guard against Ellipsis and None, which are not supported by torch.index_select
    # e.g. subset_indices = (...,) or subset_indices = None
    # means that the last dimension should be used for subsetting
    if subset_indices is None or (len(subset_indices) == 1 and subset_indices[0] is Ellipsis):
        return x, None, None

    # Guard against Ellipsis in the subset indices,
    # which indicates that the last dimension should be used for subsetting
    # e.g. (..., indices) means that the last dimension should be used for subsetting
    if subset_indices[0] is Ellipsis:
        subset_dim = -1
        subset_index = subset_indices[-1]
    else:
        subset_dim = 0
        subset_index = subset_indices[0] if len(subset_indices) == 1 else subset_indices

    # Convert subset_index to a tensor if it is not already one, and move it to the same device as x
    if not isinstance(subset_index, torch.Tensor):
        subset_index = torch.as_tensor(
            subset_index,
            device=x.device,
            dtype=torch.long,
        )
    else:
        subset_index = subset_index.to(device=x.device, dtype=torch.long)

    # perform the subsetting using torch.index_select
    return torch.index_select(x, dim=subset_dim, index=subset_index), subset_index, subset_dim


def _check_env_and_warn() -> None:
    """Reads env for settings which interfere with compilation and gives a warning.

    checks 'PYTORCH_CUDA_ALLOC_CONF' for 'expandable_segments:true', this can cause
    null pointer exceptions when compiling with certain versions of pytorch.
    """
    conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")

    # convert 'keyword1:value,keyword2:value,...' into a dict
    options: dict[str, str] = {}
    for item in conf.split(","):
        if ":" not in item:
            continue
        key, value = (s.strip() for s in item.split(":", 1))
        options[key] = value

    # check if expandable segments is true
    using_expandable_segments = options.get("expandable_segments", "False").lower() == "true"
    if using_expandable_segments:
        LOGGER.warning(
            "You are using the 'expandable_segments' option for PyTorch's CUDA caching memory "
            "allocator, alongside torch.compile(). "
            "This can cause null pointer exceptions at runtime: 'RuntimeError: Expected "
            "curr_block->next == nullptr to be true, but got false.' "
            "To avoid this error, unset expandable segments (e.g. 'unset PYTORCH_CUDA_ALLOC_CONF') "
            "or try upgrading your PyTorch.",
        )


def _set_num_threads(num_threads: int) -> None:
    """Sets the number of threads for PyTorch and the OMP environment variable.

    Otherwise Pytorch Lightning sets it multiple times during runtime, leading to
    spurious recompilations due to 'global state (num_threads)' changing.
    """
    torch.set_num_threads(num_threads)
    os.environ["OMP_NUM_THREADS"] = str(num_threads)


def _check_gradient_checkpointing(model_config: DictConfig) -> bool:
    """Checks if gradient checkpointing is enabled in the model configuration.

    A staged decoder sets it on each of its stages, so their layers are checked as well.
    """
    layer_configs = [model_config.get("processor", {})]
    for components in (model_config.get("encoders", {}), model_config.get("decoders", {})):
        for component in components.values():
            mapper = component.get("mapper", {})
            layer_configs.append(mapper)
            layer_configs.extend(stage.get("processor") or stage.get("mapper") for stage in mapper.get("stages", []))
    return any(layer_config.get("gradient_checkpointing", False) for layer_config in layer_configs)


def prepare_compilation(
    model: torch.nn.Module,
    model_config: DictConfig,
    training_config: DictConfig,
) -> torch.nn.Module:
    """Reads model_config and marks the matching submodules in model for compilation."""
    _set_num_threads(16)  # Set the number of threads for PyTorch and OMP

    gradient_checkpointing_enabled = _check_gradient_checkpointing(model_config)
    if gradient_checkpointing_enabled:
        LOGGER.warning(
            "Gradient checkpointing is enabled. Be aware that using torch.compile() with gradient checkpointing "
            "can lead to non-deterministic errors stemming from micro-benchmarks leading to different compilation "
            "decisions for checkpointed code, which can lead to 'checkpoint metadata does not match' errors. "
            "\"mode='max-autotune'\" in particular can error due to different block sizes based on micro-benchmarks.",
        )
        # non-deterministic shape padding can error when using torch compile inside checkpointed regions
        torch._inductor.config.shape_padding = False
        LOGGER.info("Disabled non-deterministic shape padding due to gradient checkpointing being enabled.")

    # disable LRU cache, this is a fix for https://github.com/pytorch/pytorch/issues/166926
    # The runtime impact of this should be marginal
    if version.parse(torch.__version__) >= version.parse("2.10.0"):
        torch._C._dynamo.eval_frame._set_lru_cache(False)
        LOGGER.info("disabling torch compile LRU cache")
    else:
        # A single pre-formatted message: %-style logging args would be applied to the
        # format string, and there are no placeholders in it to consume them.
        LOGGER.warning(
            "Could not disable torch compile LRU cache because torch version is < 2.10.0. This may "
            "result in runtime errors when using torch.compile() alongside activation checkpointing. If you "
            "encounter errors, consider either upgrading to torch >= 2.10.0, or disabling torch.compile() "
            "(model.compile=[]) or disabling activation checkpointing "
            "(e.g. model.processor.gradient_checkpointing=False). "
            "For more information, see 'https://github.com/pytorch/pytorch/issues/166926'.",
        )

    if hasattr(model_config, "compile"):
        model = mark_for_compilation(model, model_config.compile)
        _check_env_and_warn()  # warn if env settings interfere with compilation
    recompile_limit = getattr(model_config, "recompile_limit", None)
    if hasattr(training_config, "recompile_limit"):
        LOGGER.warning(
            "The recompile_limit in config.training is deprecated. Please use config.model.recompile_limit instead.",
        )
        recompile_limit = getattr(training_config, "recompile_limit", None)
    if recompile_limit is not None:
        torch._dynamo.config.cache_size_limit = int(recompile_limit)
        torch._dynamo.config.accumulated_cache_size_limit = max(8 * int(recompile_limit), 256)
        LOGGER.info(
            "Recompile limit set to %d per kernel, %d accumulated",
            torch._dynamo.config.cache_size_limit,
            torch._dynamo.config.accumulated_cache_size_limit,
        )
    return model
