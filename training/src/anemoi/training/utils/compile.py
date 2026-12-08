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
import tempfile
from pathlib import Path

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
    """Checks if gradient checkpointing is enabled in the model configuration."""
    mapper_configs = (
        component.get("mapper", {})
        for components in (model_config.get("encoders", {}), model_config.get("decoders", {}))
        for component in components.values()
    )
    return any(getattr(mapper, "gradient_checkpointing", False) for mapper in mapper_configs) or getattr(
        model_config.get("processor", {}),
        "gradient_checkpointing",
        False,
    )


def _block_distant_fusion() -> None:
    """Prevent inductor from fusing nodes which are far apart in the graph.

    With activation checkpointing, inductor can fuse the early partial sum of a gradient
    (e.g. of edge_attr, which is shared by all processor layers) with the final sum at the end
    of the backward graph. Scheduling the fused node pulls the remaining input-gradient chain
    ahead of it and defers all weight-gradient computations to the end of the graph, keeping
    the activations of every remaining layer alive (~2x peak memory for n320 with a level-7 mesh).

    torch's scheduler already has a heuristic for this (Scheduler.are_long_distant_nodes) but
    does not use it (torch 2.9). This patches Scheduler.can_fuse to apply it.
    """
    from torch._inductor.scheduler import BaseSchedulerNode
    from torch._inductor.scheduler import Scheduler

    if getattr(Scheduler.can_fuse, "_anemoi_blocks_distant_fusion", False):
        return
    if not hasattr(Scheduler, "are_long_distant_nodes"):
        LOGGER.warning("torch._inductor Scheduler.are_long_distant_nodes not found, not blocking distant fusions.")
        return

    can_fuse = Scheduler.can_fuse

    def can_fuse_unless_distant(self: Scheduler, node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> bool:
        if self.are_long_distant_nodes(node1, node2):
            return False
        return can_fuse(self, node1, node2)

    can_fuse_unless_distant._anemoi_blocks_distant_fusion = True
    Scheduler.can_fuse = can_fuse_unless_distant


def apply_compile_fusion_fix(fusion_fix: str) -> None:
    """Apply a workaround for inductor fusions which inflate backward memory.

    'block_distant_fusion' (default): don't fuse nodes far apart in the graph, see _block_distant_fusion.
    'no_split_sums': raise inductor's realize thresholds so large sums (e.g. gradients of tensors
        shared by many layers) are not split into partial sums that can be fused across the graph.
        Only uses public inductor config, but generates slower code.
    'none': leave inductor unchanged.
    """
    if fusion_fix == "block_distant_fusion":
        _block_distant_fusion()
    elif fusion_fix == "no_split_sums":
        import torch._inductor.config

        torch._inductor.config.realize_acc_reads_threshold = 64
        torch._inductor.config.realize_opcount_threshold = 1000
    elif fusion_fix != "none":
        msg = f"Unknown compile_fusion_fix '{fusion_fix}', expected 'block_distant_fusion', 'no_split_sums' or 'none'."
        raise ValueError(msg)
    LOGGER.info("torch.compile fusion fix: %s", fusion_fix)


def set_activation_memory_budget(budget: float | None) -> None:
    """Set the fraction of activations torch.compile saves for backward, recomputing the rest.

    Applies to compiled regions only. None keeps torch's default (1.0, save everything).
    """
    if budget is None:
        return
    if not 0.0 <= budget <= 1.0:
        msg = f"compile_activation_memory_budget must be in [0, 1], got {budget}."
        raise ValueError(msg)
    import torch._functorch.config

    torch._functorch.config.activation_memory_budget = float(budget)
    LOGGER.info("torch.compile activation memory budget: %s", budget)


def prepare_compilation(
    model: torch.nn.Module,
    model_config: DictConfig,
    training_config: DictConfig,
) -> torch.nn.Module:
    """Reads model_config and marks the matching submodules in model for compilation."""
    _set_num_threads(16)  # Set the number of threads for PyTorch and OMP
    # Let dynamo call the logger methods eagerly. Otherwise logging calls in compiled modules cause graph breaks.
    torch._dynamo.config.ignore_logger_methods.add(logging.Logger.info)
    torch._dynamo.config.ignore_logger_methods.add(logging.Logger.warning)
    # Prevent the warning "The AccumulateGrad node's stream does not match the stream of the node that produced
    # the incoming gradient." at the start of the backward pass when the full processor is compiled.
    # Only available in torch > 2.9.
    if hasattr(torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch"):
        torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
    if hasattr(torch._inductor.config.triton, "mix_order_reduction"):
        # Prevent a bug in torch 2.10 that silently computes incorrect gradients.
        # See https://github.com/pytorch/pytorch/issues/193061
        torch._inductor.config.triton.mix_order_reduction = False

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
        apply_compile_fusion_fix(getattr(model_config, "compile_fusion_fix", "block_distant_fusion"))
        set_activation_memory_budget(getattr(model_config, "compile_activation_memory_budget", None))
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


def configure_compile_cache_environment() -> None:
    """Set portable torch.compile cache settings before the model compiles.

    If TORCHINDUCTOR_CACHE_DIR is not set, the inductor cache goes to '$TMPDIR/anemoi_compile_cache'
    (a fast local file system on most clusters). If TMPDIR is not set, it goes to the system temporary directory.

    Inductor writes the local-autotune setting into the Python code that it generates. The local autotune
    cache path comes from the absolute path of that file. Thus, this path is not portable between ranks
    which have different TMPDIR locations. This function disables the local autotune cache to prevent this problem.
    """
    if "TORCHINDUCTOR_CACHE_DIR" not in os.environ:
        tmpdir = os.environ.get("TMPDIR") or tempfile.gettempdir()
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(Path(tmpdir) / "anemoi_compile_cache")
    torch._inductor.config.autotune_local_cache = False


def compile_cache_file(cache_dir: Path, model_comm_group_rank: int, model_comm_group_size: int) -> Path:
    """Return the torch.compile cache file of a rank in the model communication group.

    With model sharding, each rank of a model communication group compiles different shapes (for example,
    different edge counts). The ranks with the same position in all model communication groups compile the
    same shapes. Thus, there is one file for each position. The group size is in the file name, because a
    different group size gives different shapes.
    """
    return Path(cache_dir) / f"model_rank_{model_comm_group_rank}_of_{model_comm_group_size}.pt"


def load_compile_cache(compile_cache_file: Path) -> None:
    """Load the torch.compile cache from a file, if the file exists.

    The file fills these caches:
        FXGraphCache: graph-based IR components used during compilation.
        TritonCache: Triton compilation results, for example cubin files.
        InductorCache: a bundle of FXGraphCache and TritonCache.
        AOTAutogradCache: joint forward and backward graphs.
        PGO-cache: dynamic shape decisions, to decrease the number of recompilations.
        AutotuningCache: benchmark results of different inductor-generated Triton kernels.

    The caches are in '$TORCHINDUCTOR_CACHE_DIR', see configure_compile_cache_environment.
    """
    path = Path(compile_cache_file)
    if not path.exists():
        LOGGER.info("No torch.compile cache found at %s", path)
        return
    if not path.is_file():
        LOGGER.warning("The torch.compile cache '%s' is not a file. Loading is skipped.", path)
        return

    LOGGER.info("Loading torch.compile cache from %s", path)
    cache_info = torch.compiler.load_cache_artifacts(path.read_bytes())
    if cache_info is not None:
        LOGGER.debug("Loaded torch.compile cache info: %s", cache_info)


def save_compile_cache(compile_cache_file: Path) -> None:
    """Save the torch.compile cache of this process to one file.

    Keep the file on a persistent file system (for example $SCRATCH), to use it again in other runs.
    load_compile_cache then copies the contents into the fast local cache directory,
    which prevents recompilation and makes startup faster.

    The file is written to a temporary file first and then renamed. Thus, a run that reads the file
    at the same time never reads a file that is not complete.
    """
    artifacts = torch.compiler.save_cache_artifacts()
    if artifacts is None:
        LOGGER.info("No torch.compile cache artifacts to save.")
        return
    artifact_bytes, cache_info = artifacts

    path = Path(compile_cache_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp_file:
        tmp_file.write(artifact_bytes)
    Path(tmp_file.name).replace(path)
    LOGGER.info("Saved torch.compile cache to %s", path)
    LOGGER.debug("Torch compile cache info: %s", cache_info)
