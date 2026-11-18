# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Crop training on the task side: the crop draw, the folding of the grid scalers and the cropped step."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import scipy.sparse as sp
import torch

from anemoi.models.layers.crop import CropConfig
from anemoi.training.losses.scaler_tensor import ScaleTensor
from anemoi.training.losses.weighted_mse import WeightedMSELoss
from anemoi.training.train.tasks.diffusiondownscaler import GraphDiffusionDownscaler
from anemoi.training.train.tasks.diffusiondownscaler import crop_draw_seed
from anemoi.training.utils.enums import TensorDim

CPU = torch.device("cpu")


def test_crop_draw_seed_is_distinct_per_rank_and_draw():
    seeds = {crop_draw_seed(1234, r, d) for r in range(8) for d in range(1000)}
    assert len(seeds) == 8000
    assert crop_draw_seed(1234, 0, 5) == crop_draw_seed(1234, 0, 5)
    assert crop_draw_seed(1234, 0, 5) != crop_draw_seed(1235, 0, 5)


# ------------------------------------------------------------------------------------------- crop draw


class _Sampler:
    def __init__(self, n: int = 10) -> None:
        self.centres = torch.zeros(n, 3)
        self.stats = {"fallback": 0, "draws": 0}
        self.cut_calls: list[int] = []

    def cut(self, centre: int):
        self.cut_calls.append(centre)
        return SimpleNamespace(counts={"centre": centre})

    def sample(self, generator):
        return self.cut(int(torch.randint(0, self.centres.shape[0], (1,), generator=generator)))


def _stub(global_step: int = 0, rank: int = 0, accum: int = 1, seed: int | None = 7, **cfg):
    task = SimpleNamespace(
        crop_config=CropConfig(enabled=True, **cfg),
        _crop_samplers={"training": _Sampler(), "validation": _Sampler()},
        _crop_base_seed=seed,  # resolved base seed; None = read ANEMOI_BASE_SEED at the first draw
        _crop_draws=None,
        _crop_accum=accum,
        global_step=global_step,
        global_rank=rank,
    )
    task._crop_sampler = lambda device, target_ds, validation: GraphDiffusionDownscaler._crop_sampler(
        task,
        device,
        target_ds,
        validation,
    )
    return task


def _next(task, **kw):
    return GraphDiffusionDownscaler._next_crop(task, CPU, "out_hres", **kw)


@pytest.mark.parametrize("global_step", [0, 1000, 3])
def test_loader_read_cuts_the_given_centre_and_counts_draws(global_step):
    task = _stub(global_step)
    assert _next(task, centre=4).counts == {"centre": 4}
    assert task._crop_samplers["training"].cut_calls == [4]
    assert task._crop_draws == global_step + 1
    _next(task, centre=2)
    assert task._crop_draws == global_step + 2


def test_loader_read_rejects_out_of_range_centre():
    with pytest.raises(RuntimeError, match="outside"):
        _next(_stub(), centre=10)


def test_model_side_draw_resumes_on_the_same_sequence_and_differs_between_ranks(monkeypatch):
    uninterrupted = _stub(0, rank=3, accum=2)
    for _ in range(20):
        _next(uninterrupted)
    resumed = _stub(4, rank=3, accum=2)  # 4 optimiser steps x 2 micro-batches done
    for _ in range(12):
        _next(resumed)
    assert resumed._crop_samplers["training"].cut_calls == uninterrupted._crop_samplers["training"].cut_calls[8:]
    other = _stub(0, rank=2, accum=2)
    for _ in range(20):
        _next(other)
    assert other._crop_samplers["training"].cut_calls != uninterrupted._crop_samplers["training"].cut_calls
    monkeypatch.setenv("ANEMOI_BASE_SEED", "5555")
    s = _stub(seed=None)
    _next(s)
    assert s._crop_base_seed == 5555


def test_validation_uses_its_own_sampler_only_with_its_own_radius():
    task = _stub(loader_read=True, validation_caps=16, validation_radius_km=2000.0)
    _next(task, centre=3, validation=True)
    _next(task, centre=5)
    assert task._crop_samplers["validation"].cut_calls == [3]
    assert task._crop_samplers["training"].cut_calls == [5]
    same_radius = _stub(loader_read=True, validation_caps=16)
    _next(same_radius, centre=3, validation=True)
    assert same_radius._crop_samplers["training"].cut_calls == [3]


# ------------------------------------------------------------------------------------------- loss weights


def _loss(n_grid: int, n_var: int, gen: torch.Generator) -> WeightedMSELoss:
    loss = WeightedMSELoss()
    w = torch.rand(n_grid, generator=gen) + 0.1
    loss.add_scaler(TensorDim.GRID, w / w.sum(), name="node_weights")
    loss.add_scaler(TensorDim.VARIABLE, torch.rand(n_var, generator=gen) + 0.5, name="general_variable")
    mask = torch.ones(n_grid, n_var)
    mask[::5, 1] = 0.0
    loss.add_scaler((TensorDim.GRID, TensorDim.VARIABLE), mask, name="nan_mask_weights")
    return loss


def _crop(idx_hres: torch.Tensor, inner: torch.Tensor, full_w: torch.Tensor):
    w = full_w[idx_hres] * inner
    return SimpleNamespace(idx_hres=idx_hres, inner_mask=inner, loss_weight=w / w.sum())


def test_crop_loss_folds_the_grid_scalers_and_ignores_the_halo():
    gen = torch.Generator().manual_seed(0)
    n_grid, n_var = 40, 3
    loss = _loss(n_grid, n_var, gen)
    task = SimpleNamespace(loss={"out_hres": loss}, _crop_scaler_tensors=GraphDiffusionDownscaler._crop_scaler_tensors)
    full_w = loss.scaler.tensors["node_weights"][1]
    noise_w = {"out_hres": torch.rand(2, 1, 1, 1, 1, generator=gen) + 0.5}
    pred = torch.randn(2, 1, 1, n_grid, n_var, generator=gen)
    target = torch.randn(2, 1, 1, n_grid, n_var, generator=gen)

    # identity crop: the crop loss is the full loss
    ident = _crop(torch.arange(n_grid), torch.ones(n_grid, dtype=torch.bool), full_w)
    weights, names = GraphDiffusionDownscaler._crop_loss_weights(task, "out_hres", ident, noise_w)
    assert set(names) == {"node_weights", "nan_mask_weights"}
    full = loss(pred, target, weights=noise_w["out_hres"])
    cropped = loss(pred, target, weights=weights["out_hres"], without_scalers=names)
    torch.testing.assert_close(cropped, full)

    # a real crop: the halo has no influence, the inner points carry the crop's node weights
    idx = torch.arange(5, 30)
    inner = torch.zeros(len(idx), dtype=torch.bool)
    inner[5:20] = True
    crop = _crop(idx, inner, full_w)
    weights, names = GraphDiffusionDownscaler._crop_loss_weights(task, "out_hres", crop, noise_w)
    p, t = pred[..., idx, :], target[..., idx, :]
    value = loss(p, t, weights=weights["out_hres"], without_scalers=names)
    p_halo = p.clone()
    p_halo[..., ~inner, :] += 100.0
    assert torch.equal(loss(p_halo, t, weights=weights["out_hres"], without_scalers=names), value)
    var = loss.scaler.tensors["general_variable"][1]
    mask = loss.scaler.tensors["nan_mask_weights"][1][idx]
    manual = (
        ((p - t).square() * noise_w["out_hres"] * crop.loss_weight[:, None] * mask * var)
        .mean(-1)
        .sum(dim=(1, 3))
        .mean()
    )
    torch.testing.assert_close(value, manual)


def test_crop_scaler_tensors_restrict_the_grid_scalers_only():
    idx = torch.tensor([2, 5, 7])
    full = ScaleTensor(
        node_weights=((TensorDim.GRID,), torch.arange(10, dtype=torch.float32)),
        other_grid=((TensorDim.GRID,), torch.arange(10, dtype=torch.float32) * 10),
        per_time=((TensorDim.TIME,), torch.tensor([3.0])),
    )
    crop = SimpleNamespace(idx_hres=idx, loss_weight=torch.tensor([0.0, 0.5, 0.5]))
    t = GraphDiffusionDownscaler._crop_scaler_tensors(full, crop, ndim=5)
    assert set(t) == {"node_weights", "other_grid"}
    assert torch.equal(t["node_weights"][1].reshape(-1), crop.loss_weight)
    assert torch.equal(t["other_grid"][1].reshape(-1), torch.tensor([20.0, 50.0, 70.0]))
    assert full.tensors["node_weights"][1].numel() == 10  # the original is untouched


def test_crop_config_from_omegaconf_and_schema():
    from omegaconf import OmegaConf

    from anemoi.training.schemas.training import CropSchema

    cfg = CropConfig.from_any(OmegaConf.create({"enabled": True, "radius_km": 4000.0, "halo_km": 800}))
    assert cfg.enabled and cfg.radius_km == 4000.0 and cfg.halo_km == 800
    assert CropConfig.from_any(CropSchema()) == CropConfig()


# ------------------------------------------------------------------------------------------- end to end


def _fixtures():
    path = Path(__file__).parents[4] / "models" / "tests" / "models"
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    spec = importlib.util.spec_from_file_location("crop_fixtures", path / "crop_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Identity(torch.nn.Module):
    def forward(self, x, in_place=False, **_kwargs):
        return x if in_place else x.clone()


class _Shell(GraphDiffusionDownscaler):
    global_step = 0  # the LightningModule properties need a trainer
    global_rank = 0


def _task_with_tiny_model(tmp_path, crop_cfg: CropConfig):
    """A GraphDiffusionDownscaler shell around the tiny model of the models' crop tests (no trainer)."""
    fx = _fixtures()
    graphs, coords = fx.make_box_graph()
    interp_path = str(tmp_path / "interp.npz")
    sp.save_npz(interp_path, fx.make_interp(coords))
    model = fx.make_tiny_model(graphs, interp_path)

    task = _Shell.__new__(_Shell)
    torch.nn.Module.__init__(task)
    ident = {k: _Identity() for k in ("in_lres", "in_hres", "out_hres")}
    task.model = SimpleNamespace(
        model=model,
        pre_processors=ident,
        post_processors=ident,
        post_processors_tendencies=None,
    )
    task._residual_pairs = {"out_hres": "in_lres"}
    task._residual_pre_processors = {}
    task.rho, task.lognormal_mean, task.lognormal_std, task.lognormal_mixture = 7.0, 0.0, 1.0, None
    task.training_approach = "probabilistic_low_noise"
    task.model_comm_group = None
    task.grid_shard_sizes = {"in_lres": None, "in_hres": None, "out_hres": None}
    task.grid_shard_slice = {"in_lres": None, "in_hres": None, "out_hres": None}
    task.target_dataset_names = ["out_hres"]
    task.loss_supports_sharding = True
    task.metrics_support_sharding = True
    task.metrics = {"out_hres": {}}
    task.val_metric_ranges = {"out_hres": {}}
    n_hres = graphs["out_hres"]["data"].num_nodes
    loss = WeightedMSELoss()
    w = graphs["out_hres"]["data"].area_weight_ring2
    loss.add_scaler(TensorDim.GRID, w / w.sum(), name="node_weights")
    loss.add_scaler(TensorDim.VARIABLE, torch.tensor([1.0, 2.0]), name="general_variable")
    task.loss = torch.nn.ModuleDict({"out_hres": loss})
    task.crop_config = crop_cfg
    task._crop_samplers, task._crop_base_seed, task._crop_draws, task._crop_accum = {}, 1, None, 1
    task._metric_crop = None
    gen = torch.Generator().manual_seed(3)
    batch = {
        "in_lres": torch.randn(2, 1, 1, graphs["in_lres"]["data"].num_nodes, 2, generator=gen),
        "in_hres": torch.randn(2, 1, 1, n_hres, 1, generator=gen),
        "out_hres": torch.randn(2, 1, 1, n_hres, 2, generator=gen),
    }
    return task, batch


def _run_step(task, batch, validation_mode=False):
    torch.manual_seed(11)
    with torch.no_grad():
        loss, _, (pred,) = GraphDiffusionDownscaler._step(task, batch, validation_mode=validation_mode)
    return loss, pred


CAP = dict(halo_km=4 * 74.0, centre_spacing_km=40.0, capacity_probes=32)


def test_a_cap_covering_the_grid_gives_the_full_step(tmp_path):
    task, batch = _task_with_tiny_model(tmp_path, CropConfig(enabled=False))
    batch = {k: v[:1] for k, v in batch.items()}  # one sample: the noise draw then covers the same points
    loss_full, pred_full = _run_step(task, batch)
    task.crop_config = CropConfig(enabled=True, radius_km=5000.0, **CAP)  # every cap holds the whole box
    loss_crop, pred_crop = _run_step(task, batch)
    n = batch["out_hres"].shape[3]
    crop = task._crop_samplers["training"].cut(0)
    assert torch.equal(crop.idx_hres[:n], torch.arange(n))
    torch.testing.assert_close(loss_crop, loss_full, rtol=1e-5, atol=0.0)
    torch.testing.assert_close(pred_crop[..., :n, :], pred_full, rtol=1e-5, atol=1e-6)


def test_step_crops_in_training_and_not_in_full_grid_validation(tmp_path):
    task, batch = _task_with_tiny_model(tmp_path, CropConfig(enabled=True, radius_km=300.0, **CAP))
    n = batch["out_hres"].shape[3]
    loss, pred = _run_step(task, batch)
    assert torch.isfinite(loss)
    assert pred.shape[3] == task._crop_samplers["training"].capacities["hres"] < n
    _, pred_val = _run_step(task, batch, validation_mode=True)
    assert pred_val.shape[3] == n
    assert task._crop_draws == 1  # validation did not draw


def test_loader_read_step_equals_the_model_side_cut(tmp_path):
    task, batch = _task_with_tiny_model(tmp_path, CropConfig(enabled=True, radius_km=300.0, **CAP))
    sampler = task.model.model.build_crop_sampler(
        task.crop_config,
        node_weights=task.loss["out_hres"].scaler.tensors["node_weights"][1],
    )
    c = 7
    crop = sampler.cut(c)
    # the loader shipped the whole grid as the "band" (lo = 0): the task must cut the same crop
    loader_batch = dict(batch)
    loader_batch["crop_centre"] = torch.tensor([c])
    for k in ("in_lres", "in_hres", "out_hres"):
        loader_batch[f"crop_band_{k}"] = torch.tensor([[0, batch[k].shape[3]]])
    _, pred = _run_step(task, loader_batch)
    assert pred.shape[3] == crop.num_hres
    assert task._crop_draws == 1


def test_cropped_step_backward_through_the_checkpointed_loss(tmp_path):
    task, batch = _task_with_tiny_model(tmp_path, CropConfig(enabled=True, radius_km=300.0, **CAP))
    task.model.model.train()
    torch.manual_seed(5)
    loss, _, _ = GraphDiffusionDownscaler._step(task, batch)
    loss.sum().backward()
    grads = [p.grad for p in task.model.model.decoder.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)
