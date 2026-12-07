# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
import uuid
from typing import Optional

import torch
from hydra.utils import get_class
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.distributed.distributed_c10d import ProcessGroup
from torch_geometric.data import HeteroData

from anemoi.models.data.batch import Batch
from anemoi.models.data.layout import TensorLayout
from anemoi.models.data.sample import create_batched_struct
from anemoi.models.data.sources import BaseTemplate
from anemoi.models.data.sources import Source
from anemoi.models.data.sources import TabularSource
from anemoi.models.data.time import TimeAxis
from anemoi.models.data.time import format_offsets
from anemoi.models.preprocessing import Processors
from anemoi.models.preprocessing.spatial import SpatialPreprocessor
from anemoi.models.utils.config import get_multiple_datasets_config
from anemoi.models.utils.graphs import build_graph
from anemoi.utils.config import DotDict


class AnemoiModelInterface(torch.nn.Module):
    """An interface for Anemoi models.

    This class is a wrapper around the Anemoi model that includes pre-processing and post-processing steps.
    It inherits from the PyTorch Module class.

    Attributes
    ----------
    config : DictConfig
        Configuration settings for the model.
    id : str
        A unique identifier for the model instance.
    n_step_input : dict[str, int]
        Number of input timesteps provided to the model for each dataset and location.
    n_step_output : dict[str, int]
        Number of output timesteps predicted by the model for each dataset and location.
    input_offsets : dict[str, list[datetime.timedelta]] | None
        The time offsets of the input steps of each dataset, from the forecast reference time,
        or ``None`` when the model does not know them. ``n_step_input`` counts them.
    output_offsets : dict[str, list[datetime.timedelta]] | None
        The time offsets of the output steps of each dataset, from the same reference time,
        or ``None`` when the model does not know them. ``n_step_output`` counts them.
    statistics : dict
        Statistics for the data.
    metadata : dict
        Metadata for the model.
    statistics_tendencies : dict
        Statistics for the tendencies of the data.
    supporting_arrays : dict
        Numpy arraysto store in the checkpoint.
    data_indices : dict
        Indices for the data.
    data_types : dict[str, str]
        Kind of data of each dataset, as registered in the sample registry (``"gridded"``, ``"tabular"``).
    pre_processors : Processors
        Pre-processing steps to apply to the data before passing it to the model.
    post_processors : Processors
        Post-processing steps to apply to the model's output.
    model : AnemoiModelEncProcDec
        The underlying Anemoi model.
    """

    def __init__(
        self,
        *,
        config: DictConfig,
        n_step_input: dict[str, int],
        n_step_output: dict[str, int],
        statistics: dict,
        data_indices: dict,
        metadata: dict,
        data_types: dict[str, str],
        statistics_tendencies: dict | None = None,
        supporting_arrays: dict | None = None,
        input_offsets: dict[str, list[datetime.timedelta]] | None = None,
        output_offsets: dict[str, list[datetime.timedelta]] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.id = str(uuid.uuid4())
        self.n_step_input = n_step_input
        self.n_step_output = n_step_output
        self.input_offsets = _checked_offsets(input_offsets, n_step_input, "input")
        self.output_offsets = _checked_offsets(output_offsets, n_step_output, "output")
        self.statistics = statistics
        self.statistics_tendencies = statistics_tendencies
        self.metadata = metadata
        self.supporting_arrays = supporting_arrays if supporting_arrays is not None else {}
        self.data_indices = data_indices
        self.data_types = data_types

        self._build_model()
        self._update_metadata()

    @staticmethod
    def _build_processors(
        processors_configs: dict,
        data_indices: dict,
    ) -> tuple[Processors, Processors]:
        """Build the (pre, post) processor pair for one dataset.

        Processors are stateless: they normalise with the statistics carried by each
        :class:`Source`. Tendencies go through the same pair, as sources carrying
        tendency statistics (see AnemoiTransportTendModelEncProcDec.compute_tendency).
        """
        processors = [
            [name, instantiate(processor, data_indices=data_indices)] for name, processor in processors_configs.items()
        ]
        return Processors(processors), Processors(processors, inverse=True)

    def _build_model(self) -> None:
        """Builds the model and pre- and post-processors."""
        # Multi-dataset mode: create processors for each dataset
        self.pre_processors = torch.nn.ModuleDict()
        self.post_processors = torch.nn.ModuleDict()

        data_config = get_multiple_datasets_config(self.config.data)
        for dataset_name in self.statistics.keys():
            pre, post = self._build_processors(
                data_config[dataset_name].processors,
                self.data_indices[dataset_name],
            )
            self.pre_processors[dataset_name] = pre
            self.post_processors[dataset_name] = post

        # Instantiate the model. The class is called directly rather than through hydra's instantiate,
        # which would convert the dynamic graph config (keyed by edge-type tuples) to an OmegaConf node.
        self.graph_data, dynamic_graph_config = self._build_graph()
        model_class = get_class(self.config.model.model._target_)
        self.model = model_class(
            model_config=self.config.model,
            static_graph_data=self.graph_data,
            dynamic_graph_config=dynamic_graph_config,
            data_indices=self.data_indices,
            statistics=self.statistics,
            n_step_input=self.n_step_input,
            n_step_output=self.n_step_output,
        )

        self._share_statistics_remap(self.model, self.pre_processors)

        # Spatial preprocessors (e.g. CrossGridProjector for downscaling).
        # Keyed by dataset name; empty by default so existing models are unaffected.
        # Built from optional config.data.datasets.<dataset_name>.spatial_processor entries.
        self.spatial_pre_processors: torch.nn.ModuleDict = torch.nn.ModuleDict()
        for dataset_name, dataset_config in data_config.items():
            sp_config = getattr(dataset_config, "spatial_processor", None)
            if sp_config is None:
                continue
            projector = instantiate(sp_config, graph=self.graph_data, _recursive_=False)
            if not isinstance(projector, SpatialPreprocessor):
                raise TypeError(
                    f"datasets.{dataset_name}.spatial_processor must instantiate a SpatialPreprocessor, "
                    f"got {type(projector)}"
                )
            self.spatial_pre_processors[dataset_name] = projector

        # Use the forward method of the model directly
        self.forward = self.model.forward

    @staticmethod
    def _share_statistics_remap(model: torch.nn.Module, pre_processors: torch.nn.ModuleDict) -> None:
        """Give the output boundings that normalise thresholds their dataset's normaliser remap.

        The boundings are built after the processors, so, as when the normaliser rewrote the shared
        statistics in place, they see the remap of every normaliser of their dataset; see
        :attr:`~anemoi.models.preprocessing.BasePreprocessor.shares_statistics_remap`.
        """
        for dataset_name, boundings in getattr(model, "boundings", {}).items():
            remap = {}
            if dataset_name in pre_processors:
                remap = dict(getattr(pre_processors[dataset_name], "statistics_remap", {}))
            for bounding in boundings.modules():
                if getattr(bounding, "uses_statistics_remap", False):
                    bounding.statistics_remap = dict(remap)

    def _build_graph(self) -> tuple[HeteroData, DotDict]:
        """Build the static graph and the dynamic graph configuration from ``config.graph``.

        The graph stored at ``system.input.graph`` is loaded unless ``graph.overwrite`` is set; the
        static nodes and edges of the config missing from it are then built. The dynamic part of
        the config (nodes and edges touching tabular datasets) is built by the model per batch.
        """
        system_input = (self.config.get("system") or {}).get("input") or {}
        return build_graph(
            DotDict(self.config.graph),
            is_dataset_static={name: data_type == "gridded" for name, data_type in self.data_types.items()},
            hidden_nodes_name=self.config.model.model.hidden_nodes_name,
            graph_path=system_input.get("graph"),
        )

    def apply_spatial_pre_processors(self, batch: Batch, model_comm_group: Optional[ProcessGroup] = None) -> Batch:
        """Project each dataset that has a spatial preprocessor onto its graph node set.

        Applied to raw (un-normalized) data. The projected source carries the coordinates
        of the dataset's graph nodes, which is the grid the encoder runs on.
        """
        for dataset_name, projector in self.spatial_pre_processors.items():
            if dataset_name in batch:
                projected = projector.project_source(
                    batch[dataset_name],
                    self.model.graph_geometry.coordinates(dataset_name),
                    model_comm_group=model_comm_group,
                )
                batch = batch.replace(dataset_name, projected)
        return batch

    def _statistics_for(self, dataset_name: str, variables: list[str]) -> dict:
        """Slice the checkpoint's data-space statistics down to the variables.
        Same alignment that is done for the model outputs in AnemoiModelEncProcDec._assemble_output.
        """
        name_to_index = self.data_indices[dataset_name].name_to_index
        positions = [name_to_index[name] for name in variables]
        return {name: values[positions] for name, values in self.statistics[dataset_name].items()}

    def _get_batch(self, payloads: dict[str, dict], n_steps: Optional[dict[str, int]] = None, role: str = "") -> Batch:
        """Build a :class:`Batch` from raw per-dataset payload dicts.

        The ``time`` axis of a payload must hold its dataset's entry in ``n_steps``, so that a
        layout that does not describe its values fails here, naming the layout, rather than
        inside the model.
        """
        n_steps = n_steps or {}
        samples = {
            name: create_batched_struct(statistics=self._statistics_for(name, payload["variables"]), **payload)
            for name, payload in self._with_model_offsets(payloads, role).items()
        }
        for name, sample in samples.items():
            if name not in n_steps or not sample.layout.has_axis("time"):
                continue
            steps = sample.values.shape[sample.layout.axis("time")]
            if steps != n_steps[name]:
                msg = (
                    f"Dataset {name!r}: the {role} payload holds {steps} steps along its 'time' axis, but the model "
                    f"takes {n_steps[name]}. Check that its layout {payloads[name]['layout']} names the axes of its "
                    "values in order."
                )
                raise ValueError(msg)
        return Batch.collate(samples)

    def _get_template(
        self,
        target_template: dict[str, dict],
        ensemble_size: int = 1,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
    ) -> dict[str, BaseTemplate]:
        """Build a template batch with the given ensemble size, batch size, and number of target timesteps.

        A template has no data to take a device from, so its geometry (coordinates and, for tabular
        templates, timedeltas) is placed on ``device``, the device of the input batch.
        """
        return {
            name: create_batched_struct(
                name=name,
                statistics=self._statistics_for(name, payload["variables"]),
                device=device,
                **payload,
                ensemble_size=ensemble_size,
                batch_size=batch_size,
                time_size=self.n_step_output[name],
            )
            for name, payload in self._with_model_offsets(target_template, "target template").items()
        }

    def _with_model_offsets(self, payloads: dict[str, dict], role: str) -> dict[str, dict]:
        """Return ``payloads`` with the model's offsets as the ``time_offsets`` of those that give none.

        The input payloads take the model's input offsets; the target forcing and template its
        output offsets. A payload that gives its own ``time_offsets`` keeps them, to be checked
        against the model's afterwards.
        """
        offsets = self.input_offsets if role == "input" else self.output_offsets
        if offsets is None:
            return payloads
        return {
            name: payload
            if "time_offsets" in payload or name not in offsets
            else {**payload, "time_offsets": offsets[name]}
            for name, payload in payloads.items()
        }

    def unwrap_batch(
        self,
        batch: Batch,
        layouts: Optional[dict[str, TensorLayout | tuple[str, ...]]] = None,
    ) -> dict[str, dict]:
        """Convert a model output Batch back to plain per-dataset payload dicts.

        The coordinates are converted from radians to degrees, and the batch axis of one is dropped.
        A dataset with an entry in ``layouts`` is returned in that layout: its axes in that order, and
        without the axes it leaves out, which must then be of size 1. Other datasets keep the
        canonical layout.
        """
        unwrapped = {}
        for dataset_name, sample in batch.items():
            data, coordinates, layout = sample.values, sample.coordinates, sample.layout
            tabular_payload = {}
            if isinstance(sample, TabularSource):
                # Tabular payloads keep the batch as the outer list; unwrap the one sample.
                data = data[0]
                coordinates = coordinates[0]
                tabular_payload = {
                    "timedeltas": sample.timedeltas[0],
                    "boundaries": [(int(s.start), int(s.stop)) for s in sample.boundaries[0]],
                }

            # Drops the batch axis of the single sample, and lays the rest out as requested.
            target = (layouts or {}).get(dataset_name, layout.without_batch_dim())
            if not isinstance(target, TensorLayout):
                target = TensorLayout.from_tuple(*target)
            try:
                data = layout.conform_to(data, target)
            except ValueError as err:
                msg = f"Dataset {dataset_name!r}: the prediction cannot be returned in the layout {target!r}: {err}"
                raise ValueError(msg) from err
            layout = target

            coords_deg = torch.rad2deg(coordinates)

            payload = {
                "values": data,
                "latitudes": coords_deg[:, 0],
                "longitudes": coords_deg[:, 1],
                "variables": sample.variables,
                "layout": layout.axis_names,
                **tabular_payload,
            }
            if sample.time is not None:
                payload["time_offsets"] = sample.time.offsets
                if sample.time.reference is not None:
                    payload["reference_date"] = sample.time.reference[0]
            unwrapped[dataset_name] = payload

        return unwrapped

    def predict_step(
        self,
        x: dict[str, dict],
        target_template: Optional[dict[str, dict]] = None,
        target_forcing: Optional[dict[str, dict]] = None,
        model_comm_group: Optional[ProcessGroup] = None,
        gather_out: bool = True,
        **kwargs,
    ) -> dict[str, dict]:
        """Prediction step for the model.

        Parameters
        ----------
        x : dict[str, dict]
            Input data in physical units, one payload per input dataset, as taken by
            :func:`~anemoi.models.data.sample.create_batched_struct`: the ``values`` (with
            the model's input variables, in model-input order), its ``data_type``,
            ``variables`` and ``layout``, and the ``latitudes`` and ``longitudes`` in
            degrees (required; there is no fallback to the graph). Tabular payloads also
            carry ``timedeltas`` and ``boundaries``. The ``layout`` names exactly the axes
            of ``values``, in any order; it may leave out the ``ensemble`` axis, which then
            has one member. A gridded ``time`` axis must hold the model's input steps.
            Optional ``time_offsets`` (one ``timedelta`` per step, from the forecast
            reference time) and ``reference_date`` (the absolute reference time) describe the
            payload's times. A model that knows its input offsets fills in missing
            ``time_offsets`` and rejects different ones.
        target_template : Optional[dict[str, dict]]
            Output geometry, one payload per dataset to decode; required despite the
            default. Like an input payload without ``values``, naming the variables to decode.
            Only the datasets given here are decoded. Its ``layout`` is the layout the
            prediction is returned in. Its ``time_offsets`` default to the model's output
            offsets, and its ``reference_date`` to the input's, so the prediction is returned
            with ``time_offsets`` and, when the reference is known, ``reference_date``.
        target_forcing : Optional[dict[str, dict]]
            Decoder conditioning, one payload per decoded dataset, holding the forcing
            variables at the output valid times. ``None`` for decoders that take no forcings.
        model_comm_group : Optional[ProcessGroup], optional
            Model communication group, specifies which GPUs work together.
        gather_out : bool, optional
            Whether to gather the output, by default True.
        **kwargs
            Additional keyword arguments for the model's ``predict_step``.

        Returns
        -------
        dict[str, dict]
            The prediction, one payload per decoded dataset, laid out per the ``layout`` of its
            ``target_template`` entry (which the returned ``layout`` repeats). A template that
            leaves out the ``ensemble`` axis needs a single-member prediction.
        """
        assert target_template is not None, "target_template must be provided for prediction."
        if target_forcing is None:
            target_forcing = {}

        # Convert input data to batch
        x = self._get_batch(x, self.n_step_input, "input")
        x = self._placed_in_time(x, self.input_offsets, None, "input")
        reference = x.time_reference

        target_forcing = self._get_batch(target_forcing, self.n_step_output, "target forcing")
        target_forcing = self._placed_in_time(target_forcing, self.output_offsets, reference, "target forcing")

        target = self._get_template(
            target_template, ensemble_size=x.ensemble_size, batch_size=x.batch_size, device=x.device
        )
        target = self._placed_in_time(target, self.output_offsets, reference, "target template")

        # Prepare kwargs for model's predict_step
        predict_kwargs = {
            "x": x,
            "target_template": target,
            "target_forcing": target_forcing,
            "pre_processors": self.pre_processors,
            "post_processors": self.post_processors,
            "model_comm_group": model_comm_group,
            "gather_out": gather_out,
        }

        # Tendency models convert sampled tendencies back to states with these statistics.
        if self.statistics_tendencies is not None:
            predict_kwargs["statistics_tendencies"] = self.statistics_tendencies
        if getattr(self, "spatial_pre_processors", None):
            predict_kwargs["spatial_pre_processors"] = self.spatial_pre_processors

        pred_batch = self.model.predict_step(**predict_kwargs, **kwargs)
        return self.unwrap_batch(
            pred_batch, layouts={name: payload["layout"] for name, payload in target_template.items()}
        )

    @staticmethod
    def _placed_in_time(
        batch: Batch | dict[str, BaseTemplate],
        offsets: dict[str, list[datetime.timedelta]] | None,
        reference: tuple[datetime.datetime, ...] | None,
        role: str,
    ) -> Batch | dict[str, BaseTemplate]:
        """Return ``batch`` with every dataset placed at the model's ``offsets`` from ``reference``.

        A payload that gave no ``time_offsets`` takes the model's; one that gave them must
        agree. A payload that gave no ``reference_date`` takes ``reference`` (the input's);
        one that gave it must agree. Nothing is filled in for a dataset whose offsets the
        model does not know.
        """
        if offsets is None:
            return batch
        placed = {name: _place_in_time(name, item, offsets.get(name), reference, role) for name, item in batch.items()}
        return Batch(placed) if isinstance(batch, Batch) else placed

    def _update_metadata(self) -> None:
        self.model.fill_metadata(self.metadata)


def _checked_offsets(
    offsets: dict[str, list[datetime.timedelta]] | None,
    n_steps: dict[str, int],
    role: str,
) -> dict[str, tuple[datetime.timedelta, ...]] | None:
    """Return the per-dataset ``offsets`` as tuples, checked to count the dataset's ``n_steps``."""
    if offsets is None:
        return None
    checked = {}
    for name, dataset_offsets in offsets.items():
        checked[name] = tuple(dataset_offsets)
        if name in n_steps and len(checked[name]) != n_steps[name]:
            msg = (
                f"Dataset {name!r}: the model takes {n_steps[name]} {role} steps but was given the "
                f"{role} offsets {format_offsets(checked[name])}."
            )
            raise ValueError(msg)
    return checked


def _place_in_time(
    name: str,
    item: Source | BaseTemplate,
    offsets: tuple[datetime.timedelta, ...] | None,
    reference: tuple[datetime.datetime, ...] | None,
    role: str,
) -> Source | BaseTemplate:
    """Return ``item`` with its time axis at ``offsets`` from ``reference``, keeping what it already states."""
    if offsets is None:
        return item
    if item.time is None:
        return item.with_time(TimeAxis(offsets, reference))
    if item.time.offsets != offsets:
        msg = (
            f"Dataset {name!r}: the {role} payload places its steps at the time offsets "
            f"{format_offsets(item.time.offsets)}, but the model takes them at {format_offsets(offsets)}."
        )
        raise ValueError(msg)
    if item.time.reference is None:
        return item.with_time(item.time.with_reference(reference))
    if reference is not None and item.time.reference != reference:
        msg = (
            f"Dataset {name!r}: the {role} payload is measured from the reference date "
            f"{item.time.reference}, but the input from {reference}."
        )
        raise ValueError(msg)
    return item
