# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Whole models give the same outputs and gradients whether or not they are sharded across a model group.

This is a temporary test to support the development of model sharding for the richer-batch models.
It builds whole models from a hand-written configuration, so it is expected to be replaced or removed
once that work settles.

A small deterministic model and a small EDM transport model, each with a gridded dataset and an
observation dataset, run once on the whole batch without communication and once sharded across the
process group, in float64 on CPU. Two further transport models, one predicting states and one predicting
tendencies, predict the grid only and read the observations as input only. The sharded gradients are
combined the way training combines them: the strategy's hooks multiply every gradient by the group size
except those of parameters named ``trainable`` or ``no_gradscaling``, and DDP then averages over the
ranks.

A further deterministic model reads and predicts the observations only. Observation windows can be
empty, so every model also runs with empty input windows, an empty target window, or both, and with
windows smaller than the group, where some ranks hold no rows. ``test_whole_model_with_empty_observations``
runs those cases without a process group, so that they are also covered without ``--distributed``.
Two further whole-model tests check that the samples of a batch, and the members of an ensemble, are
decoded independently when some of them have no observations: each one's outputs equal those of a run
on it alone, and the batch gradient is the sum of the single-run gradients.

A sharded batch reaches the observation graph in a different row order, so the per-batch graph must
not depend on row order. Each model runs with pyg-lib's neighbour search and a cap above the number of
observations, and with the scikit-learn search, which keeps the nearest neighbours, and a cap small
enough that observations are dropped.

The ``obs_processors`` decoders run a graph transformer on the observation rows, whose edges are built for each
batch. A split graph transformer builds a plan for exchanging nodes between ranks from its edges, so
``test_sharded_obs_processor_follows_changing_edges`` runs a batch with the same numbers of rows in other places
first: a plan kept from that batch would give the second batch the wrong neighbours.
"""

import os
from copy import deepcopy
from functools import partial

import numpy as np
import pytest
import torch
from omegaconf import DictConfig
from omegaconf import OmegaConf

from anemoi.models.data import Batch
from anemoi.models.data import TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data.sources import TabularSource
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.distributed.balanced_partition import get_balanced_partition_sizes
from anemoi.models.models.encoder_processor_decoder import AnemoiModelEncProcDec
from anemoi.models.models.ens_encoder_processor_decoder import AnemoiEnsModelEncProcDec
from anemoi.models.models.transport_encoder_processor_decoder import AnemoiTransportModelEncProcDec
from anemoi.models.models.transport_encoder_processor_decoder import AnemoiTransportTendModelEncProcDec
from anemoi.models.utils.graphs import build_graph
from anemoi.utils.config import DotDict

from ._distributed_runner import _run_distributed_test

DTYPE = torch.float64
NUM_GRID_POINTS = 80
OBS_ROWS_PER_WINDOW = (23, 29)  # the two input windows of the observation dataset
OBS_TARGET_ROWS = 26
GRID_VARIABLES = ["a", "b", "f", "d"]  # "f" is a forcing, "d" a diagnostic
OBS_VARIABLES = ["o1", "o2", "fo"]  # "fo" is a forcing
GRIDDED_LAYOUT = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)
TABULAR_LAYOUT = TensorLayout(ensemble=0, grid=1, variables=2)
# Parameters whose gradient is already complete on every rank; the strategy does not scale them.
UNSCALED_PARAMETERS = ("trainable", "no_gradscaling")
MODELS = {
    "deterministic": {"model_class": AnemoiModelEncProcDec, "obs_predicted": True},
    "deterministic_obs_only": {"model_class": AnemoiModelEncProcDec, "obs_predicted": True, "with_grid": False},
    "edm_transport": {"model_class": AnemoiTransportModelEncProcDec, "obs_predicted": True},
    "edm_transport_obs_input_only": {"model_class": AnemoiTransportModelEncProcDec, "obs_predicted": False},
    "edm_tendency_obs_input_only": {"model_class": AnemoiTransportTendModelEncProcDec, "obs_predicted": False},
    # One 'sequential' encoder fuses the grid and the observations, with different input channels, through a node embedder.
    "fused_sequential": {"model_class": AnemoiModelEncProcDec, "obs_predicted": True, "fused": True},
    # These cases decode in stages (see _big_decoders): with processing on the hidden mesh, output grid and
    # observation rows, or through a further mesh between the hidden mesh and the target nodes.
    "big_decoder": {"model_class": AnemoiModelEncProcDec, "obs_predicted": True, "big_decoder": "processors"},
    "edm_transport_big_decoder": {
        "model_class": AnemoiTransportModelEncProcDec,
        "obs_predicted": True,
        "big_decoder": "processors",
    },
    "mesh_decoder": {"model_class": AnemoiModelEncProcDec, "obs_predicted": True, "big_decoder": "mesh"},
    "edm_transport_mesh_decoder": {
        "model_class": AnemoiTransportModelEncProcDec,
        "obs_predicted": True,
        "big_decoder": "mesh",
    },
    # A graph transformer on the observation rows, whose edges are built for each batch.
    "obs_processor_decoder": {
        "model_class": AnemoiModelEncProcDec,
        "obs_predicted": True,
        "big_decoder": "obs_processors",
    },
}
# Observation rows per input window and in the target window.
OBS_ROWS = {
    "observed": {"obs_rows_per_window": OBS_ROWS_PER_WINDOW, "obs_target_rows": OBS_TARGET_ROWS},
    "input_empty": {"obs_rows_per_window": (0, 0), "obs_target_rows": OBS_TARGET_ROWS},
    "target_empty": {"obs_rows_per_window": OBS_ROWS_PER_WINDOW, "obs_target_rows": 0},
    "all_empty": {"obs_rows_per_window": (0, 0), "obs_target_rows": 0},
    # Fewer rows than ranks: some ranks hold no rows of a window that is not empty.
    "single_rows": {"obs_rows_per_window": (1, 0), "obs_target_rows": 1},
}
EMPTY_OBS_ROWS = [name for name in OBS_ROWS if name != "observed"]
# Whole-model tests only: a sharded tabular source supports a single ensemble member.
ENSEMBLE_MODEL = {"model_class": AnemoiEnsModelEncProcDec, "obs_predicted": True}
ENSEMBLE_BIG_DECODER_MODEL = {**ENSEMBLE_MODEL, "big_decoder": "processors"}
ENSEMBLE_MESH_DECODER_MODEL = {**ENSEMBLE_MODEL, "big_decoder": "mesh"}
ENSEMBLE_OBS_PROCESSOR_DECODER_MODEL = {**ENSEMBLE_MODEL, "big_decoder": "obs_processors"}
# Observation rows (per input window, target) of the two samples of a mixed batch.
MIXED_BATCHES = {
    "both_observed": (OBS_ROWS["observed"], OBS_ROWS["observed"]),
    "first_target_empty": (OBS_ROWS["target_empty"], OBS_ROWS["observed"]),
    "second_target_empty": (OBS_ROWS["observed"], OBS_ROWS["target_empty"]),
    "first_all_empty": (OBS_ROWS["all_empty"], OBS_ROWS["observed"]),
    "both_targets_empty": (OBS_ROWS["target_empty"], OBS_ROWS["all_empty"]),
}
NEIGHBOUR_SEARCH = {
    # pyg-lib keeps the first neighbours in row order, so its cap is above the number of observations.
    "pyg_all_neighbours": {"disable_pyg_lib": False, "max_obs_neighbours": 4096},
    # scikit-learn keeps the nearest neighbours. Hidden nodes see up to 7 history observations
    # (deterministic) and up to 9 history and noisy-target observations (transport), so a cap of 2 drops
    # observations in both models.
    "nearest_cropped": {"disable_pyg_lib": True, "max_obs_neighbours": 2},
}


def _points_on_sphere(num_points: int, generator: torch.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Latitudes and longitudes in degrees, spread evenly over the sphere."""
    latitudes = torch.rad2deg(torch.asin(2 * torch.rand(num_points, generator=generator) - 1))
    longitudes = 360 * torch.rand(num_points, generator=generator) - 180
    return latitudes.numpy(), longitudes.numpy()


def _graph_config(
    grid_latitudes: np.ndarray,
    grid_longitudes: np.ndarray,
    max_obs_neighbours: int,
    with_grid: bool = True,
    big_decoder: str | None = None,
) -> DictConfig:
    edge_attributes = {
        "edge_length": {"_target_": "anemoi.graphs.edges.attributes.EdgeLength", "norm": "unit-std"},
        "edge_dirs": {"_target_": "anemoi.graphs.edges.attributes.EdgeDirection", "norm": "unit-std"},
    }

    def edges(source, target, builder):
        return {"source_name": source, "target_name": target, "edge_builders": [builder], "attributes": edge_attributes}

    knn = {"_target_": "anemoi.graphs.edges.KNNEdges", "num_nearest_neighbours": 3}
    config = OmegaConf.create(
        {
            "nodes": {
                "grid": {
                    "node_builder": {
                        "_target_": "anemoi.graphs.nodes.LatLonNodes",
                        "latitudes": grid_latitudes.tolist(),
                        "longitudes": grid_longitudes.tolist(),
                    },
                },
                # Observation nodes change with every sample, so only their edges are configured.
                "obs": {"node_builder": {"_target_": "anemoi.graphs.nodes.LatLonNodes"}, "attributes": {}},
                "hidden": {"node_builder": {"_target_": "anemoi.graphs.nodes.TriNodes", "resolution": 1}},
            },
            "edges": [
                edges("grid", "hidden", {"_target_": "anemoi.graphs.edges.CutOffEdges", "cutoff_factor": 0.6}),
                edges(
                    "obs",
                    "hidden",
                    {
                        "_target_": "anemoi.graphs.edges.CutOffEdges",
                        "cutoff_factor": 0.6,
                        "max_num_neighbours": max_obs_neighbours,
                    },
                ),
                edges(
                    "hidden",
                    "hidden",
                    {"_target_": "anemoi.graphs.edges.MultiScaleEdges", "x_hops": 1, "scale_resolutions": 1},
                ),
                edges("hidden", "grid", knn),
                edges("hidden", "obs", knn),
            ],
        },
    )
    if big_decoder in ("processors", "obs_processors"):
        # Connect neighbouring grid points for the decoder's output processor.
        config.edges.append(
            edges("grid", "grid", {"_target_": "anemoi.graphs.edges.KNNEdges", "num_nearest_neighbours": 4})
        )
    if big_decoder == "obs_processors":
        # Connect neighbouring observations, for each batch, for the observation decoder's output processor.
        config.edges.append(
            edges("obs", "obs", {"_target_": "anemoi.graphs.edges.KNNEdges", "num_nearest_neighbours": 4})
        )
    if big_decoder == "mesh":
        # A finer mesh without data between the hidden mesh and the target nodes.
        config.nodes["mesh"] = {"node_builder": {"_target_": "anemoi.graphs.nodes.TriNodes", "resolution": 2}}
        for source, target in (("hidden", "mesh"), ("mesh", "mesh"), ("mesh", "grid"), ("mesh", "obs")):
            config.edges.append(edges(source, target, knn))
    if not with_grid:
        del config.nodes["grid"]
        config.edges = [edge for edge in config.edges if "grid" not in (edge.source_name, edge.target_name)]
    return config


def _model_config(
    model_class: type,
    obs_predicted: bool,
    with_grid: bool = True,
    fused: bool = False,
    big_decoder: str | None = None,
) -> DictConfig:
    transport = issubclass(model_class, AnemoiTransportModelEncProcDec)
    tendency = issubclass(model_class, AnemoiTransportTendModelEncProcDec)
    ensemble = issubclass(model_class, AnemoiEnsModelEncProcDec)
    channels = 16
    layer_norm = (
        {
            "_target_": "anemoi.models.layers.normalization.ConditionalLayerNorm",
            "normalized_shape": channels,
            "condition_shape": 4,
            # Non-zero, so the noise MLP gets a gradient in the first step.
            "zero_init": False,
            "autocast": False,
        }
        if transport
        else {"_target_": "torch.nn.LayerNorm", "normalized_shape": channels}
    )
    block = {
        "num_channels": channels,
        "sub_graph_edge_attributes": ["edge_length", "edge_dirs"],
        "num_chunks": 2,
        "mlp_hidden_ratio": 2,
        "num_heads": 2,
        "qk_norm": False,
        "cpu_offload": False,
        "gradient_checkpointing": False,
        "layer_kernels": {
            "LayerNorm": layer_norm,
            "Linear": {"_target_": "torch.nn.Linear"},
            "Activation": {"_target_": "torch.nn.GELU"},
        },
        # The Triton kernels have no float64 path.
        "graph_attention_backend": "pyg",
        "edge_pre_mlp": False,
    }

    def mapper(target: str, trainable_size: int, **extra) -> dict:
        return {"_target_": f"anemoi.models.layers.mapper.{target}", "trainable_size": trainable_size, **block, **extra}

    config = {
        "model": {"hidden_nodes_name": "hidden", "latent_skip": True},
        "processor": {
            "_target_": "anemoi.models.layers.processor.GraphTransformerProcessor",
            "trainable_size": 2,
            "num_layers": 2,
            **block,
        },
        "latent_aggregator": {"_target_": "anemoi.models.layers.aggregator.SumAggregator"},
        "encoders": {
            name: {
                "source_datasets": [name],
                "dataset_fusing_strategy": "none",
                "mapper": mapper("GraphTransformerForwardMapper", 2, shard_strategy="edges"),
            }
            for name in ("grid", "obs")
        },
        "decoders": {
            "grid": {
                "target_datasets": ["grid"],
                "target_node_features": ["encoded_data", "target_forcings"],
                "mapper": mapper(
                    "GraphTransformerBackwardMapper",
                    2,
                    shard_strategy="edges",
                    initialise_data_extractor_zero=False,
                ),
            },
            "obs": {
                "target_datasets": ["obs"],
                "target_node_features": ["coordinates", "target_forcings"],
                "mapper": mapper(
                    "GraphTransformerBackwardMapper",
                    2,
                    shard_strategy="edges",
                    initialise_data_extractor_zero=False,
                ),
            },
        },
        "residual": {"datasets": {"grid": {"_target_": "anemoi.models.layers.residual.SkipConnection", "step": -1}}},
        "node_trainable_parameters": {"grid": 2, "obs": 0, "hidden": 2},
        "bounding": {"datasets": {"grid": [], "obs": []}},
    }
    if transport:
        config["model"]["transport"] = {
            "objective": "edm_diffusion",
            "sigma_data": 1.0,
            "noise_channels": 8,
            "noise_cond_dim": 4,
            "noise_embedder": {
                "_target_": "anemoi.models.layers.diffusion.SinusoidalEmbeddings",
                "num_channels": 8,
                "max_period": 1000,
            },
        }
        if tendency:
            # The tendency model takes the latest grid state as its reference and is conditioned on it.
            config["condition_on_residual"] = True
        else:
            # The transport network predicts the noisy target itself, without a skip connection.
            config["residual"] = {"datasets": {}}
    if ensemble:
        config["condition_on_residual"] = False
        config["noise_injector"] = {
            "_target_": "anemoi.models.layers.ensemble.NoiseConditioning",
            # No noise, so that runs on different batches are comparable; the noise MLP still runs.
            "noise_std": 0,
            "noise_channels_dim": 4,
            "noise_mlp_hidden_dim": 8,
            "layer_kernels": {"Activation": {"_target_": "torch.nn.GELU"}},
        }
        # The processor is conditioned on the noise.
        config["processor"]["layer_kernels"] = {
            **block["layer_kernels"],
            "LayerNorm": {
                "_target_": "anemoi.models.layers.normalization.ConditionalLayerNorm",
                "normalized_shape": channels,
                "condition_shape": 4,
                "zero_init": False,
                "autocast": False,
            },
        }
    if ensemble and big_decoder:
        # Use the main processor's noise on the hidden mesh and draw separate noise for the target rows.
        config["decoder_noise_injector"] = deepcopy(config["noise_injector"])
        for decoder in config["decoders"].values():
            decoder["mapper"]["layer_kernels"] = deepcopy(config["processor"]["layer_kernels"])
    if fused:
        config["encoders"] = {
            "fused": {
                "source_datasets": ["grid", "obs"],
                "dataset_fusing_strategy": "sequential",
                "node_embedder": {
                    "_target_": "anemoi.models.layers.node_embedder.LinearNodeEmbedder",
                    "num_channels": 10,
                },
                "mapper": mapper("GraphTransformerForwardMapper", 0, shard_strategy="edges"),
            }
        }
    if big_decoder:
        _big_decoders(config, block, channels=8, layout=big_decoder)
    if not obs_predicted:
        del config["decoders"]["obs"]
        del config["bounding"]["datasets"]["obs"]
    if not with_grid:
        for section in (config["encoders"], config["decoders"], config["bounding"]["datasets"]):
            del section["grid"]
        del config["node_trainable_parameters"]["grid"]
        config["residual"] = {"datasets": {}}
    return OmegaConf.create(config)


def _big_decoders(config: dict, block: dict, channels: int, layout: str) -> None:
    """Turn both decoders into staged decoders that use fewer channels than the hidden mesh in places.

    With ``layout="processors"``, the grid decoder runs a graph transformer before and after its mapper.
    Observation rows vary by sample, so their decoder runs an MLP on each row after mapping. With
    ``layout="obs_processors"``, it runs a graph transformer instead, on edges between observations built for each
    batch.

    With ``layout="mesh"``, the grid decoder processes on the hidden mesh, maps onto a finer mesh without data,
    processes there, maps onto the grid and changes the width with a point-wise mapper. The observation decoder
    maps onto the finer mesh and from there onto the observations, whose edges are built for each batch.

    The graph transformers use the main processor's normalization settings, and the mappers keep their own, so
    they can use the transport noise level or the ensemble noise.
    """

    def narrow(layer_kernels: dict) -> dict:
        layer_kernels = deepcopy(layer_kernels)
        layer_kernels["LayerNorm"]["normalized_shape"] = channels
        return layer_kernels

    grid_mapper, obs_mapper = config["decoders"]["grid"]["mapper"], config["decoders"]["obs"]["mapper"]
    narrow_processor = {
        **block,
        "_target_": "anemoi.models.layers.processor.GraphTransformerProcessor",
        "num_channels": channels,
        "layer_kernels": narrow(config["processor"]["layer_kernels"]),
        "trainable_size": 2,
        "num_layers": 2,
    }
    if layout in ("processors", "obs_processors"):
        grid_stages = [
            {"processor": deepcopy(config["processor"])},
            {"mapper": grid_mapper, "nodes": "target"},
            {"processor": narrow_processor},
        ]
        obs_stages = [
            {"mapper": obs_mapper, "nodes": "target"},
            {
                "processor": {
                    "_target_": "anemoi.models.layers.processor.PointWiseMLPProcessor",
                    "num_channels": channels,
                    "num_layers": 2,
                    "num_chunks": 1,
                    "mlp_hidden_ratio": 2,
                    "cpu_offload": False,
                    "gradient_checkpointing": False,
                    # Each pointwise block uses plain LayerNorm and passes in the width of its hidden layer.
                    "layer_kernels": {
                        **config["processor"]["layer_kernels"],
                        "LayerNorm": {"_target_": "torch.nn.LayerNorm"},
                    },
                }
            },
        ]
        if layout == "obs_processors":
            # Edges built for each batch carry no learned features.
            obs_stages[1] = {"processor": {**deepcopy(narrow_processor), "trainable_size": 0}}
    else:
        narrow_mapper = {
            **grid_mapper,
            "num_channels": channels,
            "layer_kernels": narrow(grid_mapper["layer_kernels"]),
            "trainable_size": 0,
        }
        grid_stages = [
            {"processor": deepcopy(config["processor"])},
            {"mapper": {**deepcopy(grid_mapper), "trainable_size": 1}, "nodes": "mesh"},
            {"processor": narrow_processor},
            {"mapper": narrow_mapper, "nodes": "target"},
            {
                "mapper": {
                    "_target_": "anemoi.models.layers.mapper.PointWiseBackwardMapper",
                    "num_channels": channels,
                    "cpu_offload": False,
                    "gradient_checkpointing": False,
                    "layer_kernels": {**block["layer_kernels"], "LayerNorm": {"_target_": "torch.nn.LayerNorm"}},
                },
                "nodes": "target",
            },
        ]
        obs_stages = [
            {"mapper": {**deepcopy(obs_mapper), "trainable_size": 1}, "nodes": "mesh"},
            {"mapper": {**obs_mapper, "trainable_size": 0}, "nodes": "target"},
        ]
        config["node_trainable_parameters"]["mesh"] = 2
    for name, stages in (("grid", grid_stages), ("obs", obs_stages)):
        config["decoders"][name]["mapper"] = {
            "_target_": "anemoi.models.layers.mapper.StagedBackwardMapper",
            "stages": stages,
        }


def _data_indices() -> dict[str, IndexCollection]:
    return {
        "grid": IndexCollection(
            DictConfig({"forcing": ["f"], "diagnostic": ["d"], "target": []}),
            {name: index for index, name in enumerate(GRID_VARIABLES)},
        ),
        "obs": IndexCollection(
            DictConfig({"forcing": ["fo"], "diagnostic": [], "target": []}),
            {name: index for index, name in enumerate(OBS_VARIABLES)},
        ),
    }


def _statistics() -> dict[str, dict[str, np.ndarray]]:
    def stats(num_variables: int) -> dict[str, np.ndarray]:
        return {
            "mean": np.zeros(num_variables),
            "stdev": np.ones(num_variables),
            "minimum": -np.ones(num_variables),
            "maximum": np.ones(num_variables),
        }

    return {"grid": stats(len(GRID_VARIABLES)), "obs": stats(len(OBS_VARIABLES))}


def _build_model(
    model_class: type,
    obs_predicted: bool,
    max_obs_neighbours: int,
    with_grid: bool = True,
    fused: bool = False,
    big_decoder: str | None = None,
) -> torch.nn.Module:
    generator = torch.Generator().manual_seed(0)
    latitudes, longitudes = _points_on_sphere(NUM_GRID_POINTS, generator)
    datasets = ["grid", "obs"] if with_grid else ["obs"]
    torch.manual_seed(1)
    static_graph_data, dynamic_graph_config = build_graph(
        DotDict(_graph_config(latitudes, longitudes, max_obs_neighbours, with_grid, big_decoder)),
        is_dataset_static={name: name == "grid" for name in datasets},
        hidden_nodes_name="hidden",
    )
    model = model_class(
        model_config=_model_config(model_class, obs_predicted, with_grid, fused, big_decoder),
        static_graph_data=static_graph_data,
        dynamic_graph_config=dynamic_graph_config,
        data_indices={name: index for name, index in _data_indices().items() if name in datasets},
        statistics={name: stats for name, stats in _statistics().items() if name in datasets},
        n_step_input={name: 2 for name in datasets},
        n_step_output={name: 1 for name in datasets},
    )
    # The model does not keep the graph; the synthetic batches need its grid coordinates.
    model.test_grid_coordinates = static_graph_data["grid"].x if with_grid else None
    if isinstance(model, AnemoiEnsModelEncProcDec):
        # The ensemble model draws its noise in the injector's default float32.
        model.noise_injector.forward = partial(model.noise_injector.forward, noise_dtype=DTYPE)
        if model.decoder_noise_injector is not None:
            model.decoder_noise_injector.noise_for_rows = partial(
                model.decoder_noise_injector.noise_for_rows, noise_dtype=DTYPE
            )
    return model.to(DTYPE)


def _variable_names(data_indices: IndexCollection, positions) -> list[str]:
    index_to_name = {index: name for name, index in data_indices.name_to_index.items()}
    return [index_to_name[int(position)] for position in positions]


def _gridded(variables: list[str], data: torch.Tensor, coordinates: torch.Tensor) -> GriddedSource:
    statistics = {
        key: value[[GRID_VARIABLES.index(name) for name in variables]] for key, value in _statistics()["grid"].items()
    }
    return GriddedSource(
        name="grid",
        variables=variables,
        layout=GRIDDED_LAYOUT,
        statistics=statistics,
        values=data,
        coordinates=coordinates,
    )


def _tabular(variables: list[str], windows: list[torch.Tensor], coordinates: list[torch.Tensor]) -> TabularSource:
    """One sample of observations, one ``(rows, variables)`` tensor per time window."""
    statistics = {
        key: value[[OBS_VARIABLES.index(name) for name in variables]] for key, value in _statistics()["obs"].items()
    }
    starts = np.cumsum([0, *[window.shape[0] for window in windows]])
    return TabularSource(
        name="obs",
        variables=variables,
        layout=TABULAR_LAYOUT,
        statistics=statistics,
        values=[torch.cat(windows)[None]],
        coordinates=[torch.cat(coordinates)],
        timedeltas=[torch.cat([torch.full((window.shape[0],), float(step)) for step, window in enumerate(windows)])],
        boundaries=[tuple(slice(int(start), int(stop)) for start, stop in zip(starts[:-1], starts[1:]))],
    )


def _shard_tabular(source: TabularSource, rank: int, world_size: int) -> TabularSource:
    """This rank's share of every time window, as the observation reader splits it."""
    data, coordinates, timedeltas = source.values[0], source.coordinates[0], source.timedeltas[0]
    keep, boundaries, window_sizes, start = [], [], [], 0
    for window in source.boundaries[0]:
        sizes = get_balanced_partition_sizes(window.stop - window.start, world_size)
        first = window.start + sum(sizes[:rank])
        keep.append(torch.arange(first, first + sizes[rank]))
        boundaries.append(slice(start, start + sizes[rank]))
        window_sizes.append(sizes)
        start += sizes[rank]
    rows = torch.cat(keep)
    return source.clone(
        values=[data[:, rows]],
        coordinates=[coordinates[rows]],
        timedeltas=[timedeltas[rows]],
        boundaries=[tuple(boundaries)],
        shard_sizes=[window_sizes],
    )


def _local_rows(source, rank: int, world_size: int) -> torch.Tensor:
    """Indices of this rank's rows in the whole source's flattened node order."""
    if isinstance(source, TabularSource):
        rows = []
        for window in source.boundaries[0]:
            sizes = get_balanced_partition_sizes(window.stop - window.start, world_size)
            first = window.start + sum(sizes[:rank])
            rows.append(torch.arange(first, first + sizes[rank]))
        return torch.cat(rows)
    sizes = get_balanced_partition_sizes(source.grid_size, world_size)
    return torch.arange(sum(sizes[:rank]), sum(sizes[: rank + 1]))


def _synthetic_batches(
    model: torch.nn.Module,
    obs_rows_per_window: tuple[int, ...] = OBS_ROWS_PER_WINDOW,
    obs_target_rows: int = OBS_TARGET_ROWS,
    seed: int = 2,
) -> dict[str, Batch]:
    """Inputs, target forcings and the noisy target of one sample, on the whole grid.

    The target forcings and the noisy target cover the predicted datasets only. Another ``seed`` gives other values
    and other observation positions, with the same numbers of rows.
    """
    generator = torch.Generator().manual_seed(seed)
    with_grid = model.test_grid_coordinates is not None
    # radians, as the graph stores them; a model without the grid gets a batch without it
    grid_coordinates = model.test_grid_coordinates.float() if with_grid else torch.zeros(NUM_GRID_POINTS, 2)
    indices = _data_indices()

    def randn(*shape):
        return torch.randn(*shape, generator=generator, dtype=DTYPE)

    def obs_coordinates(num_rows):
        latitudes, longitudes = _points_on_sphere(num_rows, generator)
        return torch.deg2rad(torch.stack([torch.as_tensor(latitudes), torch.as_tensor(longitudes)], dim=-1)).float()

    grid_inputs = _variable_names(indices["grid"], indices["grid"].data.input.full)
    grid_outputs = _variable_names(indices["grid"], indices["grid"].data.output.full)
    obs_inputs = _variable_names(indices["obs"], indices["obs"].data.input.full)
    obs_outputs = _variable_names(indices["obs"], indices["obs"].data.output.full)
    history_coordinates = [obs_coordinates(rows) for rows in obs_rows_per_window]
    target_coordinates = [obs_coordinates(obs_target_rows)]

    batches = {
        "x": Batch(
            {
                "grid": _gridded(grid_inputs, randn(1, 2, 1, NUM_GRID_POINTS, len(grid_inputs)), grid_coordinates),
                "obs": _tabular(
                    obs_inputs,
                    [randn(rows, len(obs_inputs)) for rows in obs_rows_per_window],
                    history_coordinates,
                ),
            },
        ),
        "target_forcing": Batch(
            {
                "grid": _gridded(["f"], randn(1, 1, 1, NUM_GRID_POINTS, 1), grid_coordinates),
                "obs": _tabular(["fo"], [randn(obs_target_rows, 1)], target_coordinates),
            },
        ),
        "noisy_target": Batch(
            {
                "grid": _gridded(grid_outputs, randn(1, 1, 1, NUM_GRID_POINTS, len(grid_outputs)), grid_coordinates),
                "obs": _tabular(obs_outputs, [randn(obs_target_rows, len(obs_outputs))], target_coordinates),
            },
        ),
    }
    for key in ("target_forcing", "noisy_target"):
        batches[key] = Batch({name: batches[key][name] for name in model.target_datasets})
    if not with_grid:
        batches["x"] = Batch({"obs": batches["x"]["obs"]})
    return batches


def _shard_batch(batch: Batch, rank: int, world_size: int, group) -> Batch:
    return Batch(
        {
            name: _shard_tabular(source, rank, world_size) if source.is_tabular else source.shard(group)
            for name, source in batch.items()
        },
    )


def _forward(model, batches: dict[str, Batch], transport: bool, group) -> Batch:
    if transport:
        sigma = torch.full((1, 1, 1, 1, 1), 0.7, dtype=DTYPE)
        return model(
            batches["x"],
            batches["noisy_target"],
            {name: sigma for name in batches["noisy_target"].dataset_names},
            model_comm_group=group,
            target_forcings=batches["target_forcing"],
        )
    return model(
        batches["x"],
        batches["target_forcing"],
        # What to predict: the output variables on the target nodes, as the task's target template.
        {name: source.template() for name, source in batches["noisy_target"].items()},
        model_comm_group=group,
    )


def _flat_output(source) -> torch.Tensor:
    return source.flatten().values


def _loss(outputs: Batch, weights: dict[str, torch.Tensor], rows: dict[str, torch.Tensor] | None) -> torch.Tensor:
    """Weighted sum of the outputs; ``rows`` picks this rank's weights when the outputs are sharded."""
    total = 0
    for name, source in outputs.items():
        out = _flat_output(source)
        weight = weights[name] if rows is None else weights[name][rows[name]]
        total = total + (out * weight).sum()
    return total


def _parameters_without_gradient(model: torch.nn.Module) -> set[str]:
    return {name for name, parameter in model.named_parameters() if parameter.grad is None}


def _run_whole_model(model: dict, obs_rows: dict, max_obs_neighbours: int) -> tuple[Batch, set[str]]:
    """Forward and backward on the whole batch; returns the outputs and the parameters left without a gradient."""
    transport = issubclass(model["model_class"], AnemoiTransportModelEncProcDec)
    network = _build_model(
        model["model_class"],
        model["obs_predicted"],
        max_obs_neighbours,
        model.get("with_grid", True),
        model.get("fused", False),
        model.get("big_decoder"),
    )
    outputs = _forward(network, _synthetic_batches(network, **obs_rows), transport, group=None)
    generator = torch.Generator().manual_seed(3)
    weights = {
        name: torch.randn(_flat_output(source).shape, generator=generator, dtype=DTYPE)
        for name, source in outputs.items()
    }
    _loss(outputs, weights, rows=None).backward()
    return outputs, _parameters_without_gradient(network)


def _check_sharded_model(
    *,
    rank,
    world_size,
    device,
    group,
    model,
    keep_batch_sharded,
    neighbour_search,
    obs_rows=OBS_ROWS["observed"],
    earlier_batch_seed=None,
):
    """Compare the sharded model with the whole model on one batch.

    With ``earlier_batch_seed``, the sharded model first runs a batch made with that seed, which has the same numbers
    of rows in other places, so that anything it keeps from that batch's edges would show in the compared batch.
    """
    del device  # CPU only: the Triton kernels have no float64 path
    # Read by anemoi-graphs whenever it builds a graph: the graph stays on the CPU, also on a GPU node.
    os.environ["ANEMOI_GRAPHS_FORCE_CPU"] = "1"
    if neighbour_search["disable_pyg_lib"]:
        # Read by anemoi-graphs whenever it builds edges; this process is one spawned rank.
        os.environ["ANEMOI_GRAPHS_DISABLE_PYG_LIB"] = "1"
    max_obs_neighbours = neighbour_search["max_obs_neighbours"]
    transport = issubclass(model["model_class"], AnemoiTransportModelEncProcDec)
    reference_model = _build_model(
        model["model_class"],
        model["obs_predicted"],
        max_obs_neighbours,
        model.get("with_grid", True),
        model.get("fused", False),
        model.get("big_decoder"),
    )
    if model.get("decoder_noise_std"):
        reference_model.decoder_noise_injector.noise_std = model["decoder_noise_std"]
    sharded_model = deepcopy(reference_model)
    batches = _synthetic_batches(reference_model, **obs_rows)

    # Reference: the whole batch on one rank, no communication. Both runs start from the same random state, so a
    # model that draws noise draws the same values whether or not it is split.
    torch.manual_seed(4)
    reference_out = _forward(reference_model, batches, transport, group=None)
    generator = torch.Generator().manual_seed(3)
    weights = {
        name: torch.randn(_flat_output(source).shape, generator=generator, dtype=DTYPE)
        for name, source in reference_out.items()
    }
    _loss(reference_out, weights, rows=None).backward()

    # Sharded: the same weights, the batch whole or split across the group.
    if earlier_batch_seed is not None:
        earlier = _synthetic_batches(reference_model, **obs_rows, seed=earlier_batch_seed)
        if keep_batch_sharded:
            earlier = {key: _shard_batch(batch, rank, world_size, group) for key, batch in earlier.items()}
        with torch.no_grad():
            _forward(sharded_model, earlier, transport, group=group)
    rows = None
    if keep_batch_sharded:
        batches = {key: _shard_batch(batch, rank, world_size, group) for key, batch in batches.items()}
        rows = {name: _local_rows(source, rank, world_size) for name, source in reference_out.items()}
    torch.manual_seed(4)
    sharded_out = _forward(sharded_model, batches, transport, group=group)
    _loss(sharded_out, weights, rows).backward()

    for name, source in sharded_out.items():
        expected = _flat_output(reference_out[name]).detach()
        if rows is not None:
            expected = expected[rows[name]]
        torch.testing.assert_close(_flat_output(source).detach(), expected, rtol=1e-12, atol=1e-12)

    reference_parameters = dict(reference_model.named_parameters())
    for name, parameter in sharded_model.named_parameters():
        expected = reference_parameters[name].grad
        if expected is None:
            assert parameter.grad is None, f"{name} has a gradient only when sharded."
            continue
        assert parameter.grad is not None, f"{name} has no gradient when sharded."
        gradient = parameter.grad.clone()
        if not any(marker in name for marker in UNSCALED_PARAMETERS):
            gradient *= world_size
        torch.distributed.all_reduce(gradient, group=group)
        gradient /= world_size
        torch.testing.assert_close(
            gradient, expected, rtol=1e-10, atol=1e-12, msg=lambda message, name=name: f"{name}: {message}"
        )


@pytest.mark.distributed
@pytest.mark.parametrize("neighbour_search", list(NEIGHBOUR_SEARCH))
@pytest.mark.parametrize("keep_batch_sharded", [False, True], ids=["batch_gathered", "batch_sharded"])
@pytest.mark.parametrize("model", list(MODELS))
def test_sharded_model_matches_whole_model(
    distributed_backend, distributed_world_size, model, keep_batch_sharded, neighbour_search
):
    if distributed_backend != "gloo":
        pytest.skip("Float64 comparison runs on CPU only.")
    _run_distributed_test(
        _check_sharded_model,
        backend=distributed_backend,
        world_size=distributed_world_size,
        model=MODELS[model],
        keep_batch_sharded=keep_batch_sharded,
        neighbour_search=NEIGHBOUR_SEARCH[neighbour_search],
    )


@pytest.mark.distributed
@pytest.mark.parametrize("obs_rows", EMPTY_OBS_ROWS)
@pytest.mark.parametrize("keep_batch_sharded", [False, True], ids=["batch_gathered", "batch_sharded"])
@pytest.mark.parametrize("model", list(MODELS))
def test_sharded_model_with_empty_observations_matches_whole_model(
    distributed_backend, distributed_world_size, model, keep_batch_sharded, obs_rows
):
    if distributed_backend != "gloo":
        pytest.skip("Float64 comparison runs on CPU only.")
    _run_distributed_test(
        _check_sharded_model,
        backend=distributed_backend,
        world_size=distributed_world_size,
        model=MODELS[model],
        keep_batch_sharded=keep_batch_sharded,
        neighbour_search=NEIGHBOUR_SEARCH["pyg_all_neighbours"],
        obs_rows=OBS_ROWS[obs_rows],
    )


@pytest.mark.distributed
@pytest.mark.parametrize("keep_batch_sharded", [False, True], ids=["batch_gathered", "batch_sharded"])
@pytest.mark.parametrize("layout", ["processors", "mesh", "obs_processors"])
def test_sharded_ensemble_decoder_noise_matches_whole_model(
    distributed_backend, distributed_world_size, keep_batch_sharded, layout
):
    """The ensemble's decoder noise and the gradients of its noise network do not depend on how the model is split.

    The decoder noise is switched on, so each target row, and each node of the mesh the decoder maps onto, gets its
    own draw. With the batch gathered, every rank starts with all target rows; with it sharded, each rank holds its
    own rows. In both cases the outputs and the gradients, combined as the strategy combines them, must match the
    run on a single device.
    """
    if distributed_backend != "gloo":
        pytest.skip("Float64 comparison runs on CPU only.")
    _run_distributed_test(
        _check_sharded_model,
        backend=distributed_backend,
        world_size=distributed_world_size,
        model={**ENSEMBLE_MODEL, "big_decoder": layout, "decoder_noise_std": 1.0},
        keep_batch_sharded=keep_batch_sharded,
        neighbour_search=NEIGHBOUR_SEARCH["pyg_all_neighbours"],
    )


@pytest.mark.distributed
@pytest.mark.parametrize("keep_batch_sharded", [False, True], ids=["batch_gathered", "batch_sharded"])
@pytest.mark.parametrize("model", ["obs_processor_decoder", "ensemble_obs_processor_decoder"])
def test_sharded_obs_processor_follows_changing_edges(
    distributed_backend, distributed_world_size, keep_batch_sharded, model
):
    """A split graph transformer on observation rows uses the edges of the batch it runs on.

    Its plan for exchanging nodes between ranks depends on which rows the edges connect. The sharded model first runs
    a batch with the same numbers of rows on every rank in other places, so the split sizes match, and must then
    match the whole model on the second batch. The ensemble case draws decoder noise for each row, as the big
    decoder does in training.
    """
    if distributed_backend != "gloo":
        pytest.skip("Float64 comparison runs on CPU only.")
    spec = (
        {**ENSEMBLE_OBS_PROCESSOR_DECODER_MODEL, "decoder_noise_std": 1.0}
        if model.startswith("ensemble")
        else MODELS[model]
    )
    _run_distributed_test(
        _check_sharded_model,
        backend=distributed_backend,
        world_size=distributed_world_size,
        model=spec,
        keep_batch_sharded=keep_batch_sharded,
        neighbour_search=NEIGHBOUR_SEARCH["pyg_all_neighbours"],
        earlier_batch_seed=5,
    )


@pytest.mark.parametrize("obs_rows", EMPTY_OBS_ROWS)
@pytest.mark.parametrize("model", list(MODELS))
def test_whole_model_with_empty_observations(model, obs_rows) -> None:
    """Empty observation windows are encoded and decoded, not skipped.

    A skipped encoder left a model whose only source is the observation dataset without a latent
    ("At least one latent tensor is required"), and left the encoder's parameters out of the autograd
    graph, which DDP only tolerates with ``find_unused_parameters``. With empty windows the outputs must
    keep the target rows, stay finite, and no parameter may lose its gradient.
    """
    os.environ["ANEMOI_GRAPHS_FORCE_CPU"] = "1"
    max_obs_neighbours = NEIGHBOUR_SEARCH["pyg_all_neighbours"]["max_obs_neighbours"]
    _, observed_without_gradient = _run_whole_model(MODELS[model], OBS_ROWS["observed"], max_obs_neighbours)
    outputs, without_gradient = _run_whole_model(MODELS[model], OBS_ROWS[obs_rows], max_obs_neighbours)

    for name, source in outputs.items():
        out = _flat_output(source)
        assert torch.isfinite(out).all(), f"{name}: non-finite outputs"
        if name == "obs":
            assert out.shape[0] == OBS_ROWS[obs_rows]["obs_target_rows"]
    assert without_gradient == observed_without_gradient, (
        f"Parameters without a gradient only with {obs_rows} observations: "
        f"{sorted(without_gradient - observed_without_gradient)}"
    )


def _shifted(batches: dict[str, Batch], shift: float) -> dict[str, Batch]:
    """The batches with ``shift`` added to every value, so that joined samples or members differ."""
    return {
        key: Batch(
            {
                name: source.clone(
                    values=[d + shift for d in source.values] if source.is_tabular else source.values + shift
                )
                for name, source in batch.items()
            },
        )
        for key, batch in batches.items()
    }


def _join(first: dict[str, Batch], second: dict[str, Batch], axis: str) -> dict[str, Batch]:
    """Join two batches into one, as two samples (``axis="sample"``) or two ensemble members (``"member"``)."""
    joined = {}
    for key, batch in first.items():
        sources = {}
        for name, a in batch.items():
            b = second[key][name]
            if axis == "member":  # same nodes, values stacked along the ensemble axis
                data = (
                    [torch.cat([x, y], dim=0) for x, y in zip(a.values, b.values)]
                    if a.is_tabular
                    else torch.cat([a.values, b.values], dim=2)
                )
                sources[name] = a.clone(values=data)
            elif a.is_tabular:
                sources[name] = a.clone(
                    values=a.values + b.values,
                    coordinates=a.coordinates + b.coordinates,
                    timedeltas=a.timedeltas + b.timedeltas,
                    boundaries=a.boundaries + b.boundaries,
                )
            else:
                sources[name] = a.clone(values=torch.cat([a.values, b.values], dim=0))
        joined[key] = Batch(sources)
    return joined


def _samples(source) -> list[torch.Tensor]:
    """One tensor per sample: ``(members, points, variables)`` or ``(time, members, points, variables)``."""
    return list(source.values) if source.is_tabular else list(source.values.unbind(0))


def _weighted_run(network, batches: dict[str, Batch], weights: dict[str, list[torch.Tensor]]):
    """Outputs and parameter gradients of a weighted sum of the outputs, one weight tensor per sample."""
    network.zero_grad(set_to_none=True)
    outputs = _forward(network, batches, transport=False, group=None)
    total = sum(
        (sample * weight).sum()
        for name, source in outputs.items()
        for sample, weight in zip(_samples(source), weights[name])
    )
    total.backward()
    return outputs, {name: parameter.grad for name, parameter in network.named_parameters()}


def _random_weights(network, batches: dict[str, Batch], seed: int) -> dict[str, list[torch.Tensor]]:
    """One random weight tensor per sample, shaped like the network's outputs for ``batches``."""
    with torch.no_grad():
        outputs = _forward(network, batches, transport=False, group=None)
    generator = torch.Generator().manual_seed(seed)
    return {
        name: [torch.randn(sample.shape, generator=generator, dtype=DTYPE) for sample in _samples(source)]
        for name, source in outputs.items()
    }


def _assert_gradients_add_up(joined: dict, parts: list[dict]) -> None:
    """The joined run's gradients are the sum of the separate runs' gradients, and none is missing.

    Compared against the largest gradient of the model: the attention key biases have analytically
    zero gradients (attention ignores a shift shared by all keys of a query), so their round-off would
    fail any per-parameter relative tolerance.
    """
    missing = sorted(name for name, gradient in joined.items() if gradient is None)
    assert not missing, f"Parameters without a gradient: {missing}"
    scale = max(float(gradient.abs().max()) for gradient in joined.values())
    for name, gradient in joined.items():
        expected = sum(part[name] for part in parts if part[name] is not None)
        torch.testing.assert_close(
            gradient, expected, rtol=0, atol=1e-12 * scale, msg=lambda message, name=name: f"{name}: {message}"
        )


@pytest.mark.parametrize("batch_rows", list(MIXED_BATCHES))
@pytest.mark.parametrize(
    "model",
    [
        "deterministic",
        "deterministic_obs_only",
        "big_decoder",
        "mesh_decoder",
        "ensemble",
        "ensemble_big_decoder",
        "ensemble_mesh_decoder",
        "obs_processor_decoder",
        "ensemble_obs_processor_decoder",
    ],
)
def test_mixed_batch_matches_single_samples(model, batch_rows) -> None:
    """Samples without observations do not change the outputs or gradients of their batch-mates.

    Each sample of a two-sample batch, some with empty observation windows, must get the outputs it
    gets alone, so that empty targets are decoded to empty outputs and no rows are paired with the
    wrong sample; the batch gradient must be the sum of the single-sample gradients.
    """
    os.environ["ANEMOI_GRAPHS_FORCE_CPU"] = "1"
    ensemble_models = {
        "ensemble": ENSEMBLE_MODEL,
        "ensemble_big_decoder": ENSEMBLE_BIG_DECODER_MODEL,
        "ensemble_mesh_decoder": ENSEMBLE_MESH_DECODER_MODEL,
        "ensemble_obs_processor_decoder": ENSEMBLE_OBS_PROCESSOR_DECODER_MODEL,
    }
    spec = ensemble_models.get(model) or MODELS[model]
    network = _build_model(
        spec["model_class"],
        spec["obs_predicted"],
        NEIGHBOUR_SEARCH["pyg_all_neighbours"]["max_obs_neighbours"],
        spec.get("with_grid", True),
        spec.get("fused", False),
        spec.get("big_decoder"),
    )

    def single_sample(obs_rows: dict, shift: float) -> dict[str, Batch]:
        batches = _shifted(_synthetic_batches(network, **obs_rows), shift)
        if model.startswith("ensemble"):  # two members that differ
            batches = _join(batches, _shifted(batches, 0.25), axis="member")
        return batches

    first, second = (single_sample(rows, shift) for rows, shift in zip(MIXED_BATCHES[batch_rows], (0.0, 0.5)))
    first_weights, second_weights = _random_weights(network, first, 3), _random_weights(network, second, 4)

    first_out, first_grads = _weighted_run(network, first, first_weights)
    second_out, second_grads = _weighted_run(network, second, second_weights)
    joint_weights = {name: first_weights[name] + second_weights[name] for name in first_weights}
    joint_out, joint_grads = _weighted_run(network, _join(first, second, axis="sample"), joint_weights)

    for name, source in joint_out.items():
        expected = _samples(first_out[name]) + _samples(second_out[name])
        for index, (sample, alone) in enumerate(zip(_samples(source), expected, strict=True)):
            torch.testing.assert_close(sample, alone, rtol=1e-10, atol=1e-12, msg=f"{name}, sample {index}")
    _assert_gradients_add_up(joint_grads, [first_grads, second_grads])


@pytest.mark.parametrize(
    "big_decoder",
    [None, "processors", "mesh", "obs_processors"],
    ids=["plain_decoder", "big_decoder", "mesh_decoder", "obs_processor_decoder"],
)
@pytest.mark.parametrize("obs_rows", list(OBS_ROWS))
def test_ensemble_members_match_single_members(obs_rows, big_decoder) -> None:
    """The members of an ensemble are encoded and decoded independently, also with empty observations.

    Without noise, each member of a two-member run must get the outputs of a one-member run on its
    own inputs; the per-(sample, member) row blocks of the dynamic graphs must line up with the
    decoded rows. The two-member gradient must be the sum of the one-member gradients.
    """
    os.environ["ANEMOI_GRAPHS_FORCE_CPU"] = "1"
    network = _build_model(
        ENSEMBLE_MODEL["model_class"],
        True,
        NEIGHBOUR_SEARCH["pyg_all_neighbours"]["max_obs_neighbours"],
        big_decoder=big_decoder,
    )
    first = _synthetic_batches(network, **OBS_ROWS[obs_rows])
    second = _shifted(first, 0.25)
    first_weights, second_weights = _random_weights(network, first, 3), _random_weights(network, second, 4)

    first_out, first_grads = _weighted_run(network, first, first_weights)
    second_out, second_grads = _weighted_run(network, second, second_weights)
    member_axis = {"obs": 0, "grid": 1}  # in a sample tensor
    joint_weights = {
        name: [torch.cat([a, b], dim=member_axis[name]) for a, b in zip(first_weights[name], second_weights[name])]
        for name in first_weights
    }
    joint_out, joint_grads = _weighted_run(network, _join(first, second, axis="member"), joint_weights)

    for name, source in joint_out.items():
        (sample,) = _samples(source)
        assert sample.shape[member_axis[name]] == 2
        for member, alone in enumerate((first_out[name], second_out[name])):
            torch.testing.assert_close(
                sample.select(member_axis[name], member),
                _samples(alone)[0].select(member_axis[name], 0),
                rtol=1e-10,
                atol=1e-12,
                msg=f"{name}, member {member}",
            )
        if name == "obs":
            assert sample.shape[1] == OBS_ROWS[obs_rows]["obs_target_rows"]
    _assert_gradients_add_up(joint_grads, [first_grads, second_grads])
