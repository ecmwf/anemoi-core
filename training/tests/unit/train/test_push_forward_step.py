# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Equivalence tests of EnsembleTraining._step with push-forward (fp32, small T).

(i)   push_forward: null gives the same loss and gradient as the unchanged _step.
(ii)  PF-all with per-window backward gives the gradient of one combined backward with all
      window graphs kept.
(iii) PF-last with k = T matches a full-backprop loop with the loss at step T only.
"""

from __future__ import annotations

import datetime
import pathlib
from typing import Any

import einops
import pytest
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.training.tasks import Forecaster
from anemoi.training.tasks.base import INIT_TIME_KEY
from anemoi.training.train.methods.ensemble import EnsembleTraining
from anemoi.training.utils.index_space import IndexSpace
from anemoi.training.utils.masks import NoOutputMask

_NAMES = {"A": 0, "B": 1, "F": 2}  # A, B prognostic; F a constant forcing


class _TinyModel(torch.nn.Module):
    """Differentiable stand-in for the anemoi model: residual plus a small MLP of both input steps."""

    def __init__(self, n_inputs: int = 2) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.layer1 = torch.nn.Linear(3 * n_inputs + 1, 8)
        self.layer2 = torch.nn.Linear(8, 2)

    def forward(self, x: dict[str, torch.Tensor], fcstep: int = 0, **_kwargs: Any) -> dict[str, torch.Tensor]:
        out = {}
        for name, x_ds in x.items():
            features = einops.rearrange(x_ds, "b t e g v -> b e g (t v)")
            step = torch.full_like(features[..., :1], float(min(1, fcstep)))
            update = self.layer2(torch.tanh(self.layer1(torch.cat([features, step], dim=-1))))
            out[name] = (x_ds[:, -1, ..., :2] + 0.1 * update).unsqueeze(1)
        return out


def _loss_stub(
    y_pred: dict[str, torch.Tensor],
    y: dict[str, torch.Tensor],
    validation_mode: bool = False,
    **_kwargs: Any,
) -> tuple[torch.Tensor, dict, dict]:
    loss = ((y_pred["data"] - y["data"][..., :2]) ** 2).mean().reshape(1)
    metrics = {"data_stub_loss": loss.detach()} if validation_mode else {}
    return loss, metrics, y_pred


def _module(task: Forecaster) -> EnsembleTraining:
    data_indices = {"data": IndexCollection(DictConfig({"forcing": ["F"], "diagnostic": [], "target": []}), _NAMES)}
    module = EnsembleTraining.__new__(EnsembleTraining)
    pl.LightningModule.__init__(module)
    module.task = task
    module.data_indices = data_indices
    module.dataset_names = ["data"]
    module.model = _TinyModel()
    module.model_comm_group = None
    module.grid_shard_sizes = {"data": None}
    module.grid_shard_slice = {"data": None}
    module.output_mask = {"data": NoOutputMask()}
    module.nens_per_device = 2
    module.compute_loss_metrics = _loss_stub
    return module


def _task(n_steps: int, k: int | None = None, windows: str = "last") -> Forecaster:
    return Forecaster(
        multistep_input=2,
        multistep_output=1,
        timestep="6h",
        rollout={"start": n_steps, "epoch_increment": 0, "maximum": n_steps},
        push_forward={"backprop_depth": k, "windows": windows},
    )


def _dense_batch(n_steps: int, seed: int = 1) -> torch.Tensor:
    """(B=1, n_steps + 2 dates, E=1, G=6, V=3) with a forcing F that is constant in time."""
    gen = torch.Generator().manual_seed(seed)
    batch = torch.randn(1, n_steps + 2, 1, 6, 3, generator=gen)
    batch[..., 2] = batch[:, :1, ..., 2]
    return batch


def _sparse_batch(task: Forecaster, dense: torch.Tensor) -> dict[str, torch.Tensor]:
    full_offsets = task.get_offsets()
    keep = [full_offsets.index(o) for o in task.get_offsets("training")]
    init = datetime.datetime(2020, 1, 1) - datetime.datetime(1970, 1, 1)
    return {"data": dense[:, keep], INIT_TIME_KEY: torch.tensor([int(init.total_seconds())])}


def _grads(module: torch.nn.Module) -> list[torch.Tensor]:
    grads = [p.grad.clone() for p in module.parameters()]
    module.zero_grad(set_to_none=True)
    return grads


def _reference_step(module: EnsembleTraining, batch: dict[str, torch.Tensor], n_steps: int) -> torch.Tensor:
    """EnsembleTraining._step at anemoi-core c6bdcdb44 (before push-forward), with the steps it got then."""
    loss = torch.zeros(1, dtype=next(iter(batch.values())).dtype, device=module.device, requires_grad=False)
    x = module.task.get_inputs(batch, data_indices=module.data_indices)
    x = module._expand_ens_dim(x)
    task_steps = tuple({"rollout_step": i} for i in range(n_steps))
    for i, task_step_kwargs in enumerate(task_steps):
        y_pred = module(x, **task_step_kwargs)
        y = module.task.get_targets(batch, **task_step_kwargs)
        loss_next, _, _ = torch.utils.checkpoint.checkpoint(
            module.compute_loss_metrics,
            y_pred,
            y,
            **task_step_kwargs,
            validation_mode=False,
            pred_layout=IndexSpace.MODEL_OUTPUT,
            target_layout=IndexSpace.DATA_FULL,
            use_reentrant=False,
        )
        if i < len(task_steps) - 1:
            x = module.task.advance_input(
                x,
                y_pred,
                batch,
                **task_step_kwargs,
                data_indices=module.data_indices,
                output_mask=module.output_mask,
                grid_shard_slice=module.grid_shard_slice,
            )
        loss = loss + loss_next
    loss *= 1.0 / len(task_steps)
    return loss


def _reference_windows(
    module: EnsembleTraining,
    dense: torch.Tensor,
    n_steps: int,
    windows: list[tuple[int, int]],
) -> torch.Tensor:
    """All window graphs kept, one combined backward later. Dense batch, no task flags."""
    x = module._expand_ens_dim(module.task.get_inputs({"data": dense}, data_indices=module.data_indices))
    starts = {start for start, _ in windows}
    grad_steps = {i for start, stop in windows for i in range(start, stop)}
    loss_steps = [stop - 1 for _, stop in windows]
    total = torch.zeros(1)
    for i in range(n_steps):
        if i in starts:
            x = {name: x_ds.detach() for name, x_ds in x.items()}
        with torch.set_grad_enabled(i in grad_steps):
            y_pred = module(x, rollout_step=i)
            if i in loss_steps:
                total = total + _loss_stub(y_pred, module.task.get_targets({"data": dense}, rollout_step=i))[0]
            x = module.task.advance_input(
                x,
                y_pred,
                {"data": dense},
                rollout_step=i,
                data_indices=module.data_indices,
                output_mask=module.output_mask,
            )
    return total / len(loss_steps)


def test_null_push_forward_equals_unchanged_step() -> None:
    """(i) Bit-identical loss and gradient for push_forward: null."""
    n_steps = 5
    module = _module(_task(n_steps, None))
    batch = {"data": _dense_batch(n_steps)}

    out = module._step({"data": batch["data"].clone()})
    out.loss.backward()
    grads = _grads(module)

    reference = _reference_step(module, {"data": batch["data"].clone()}, n_steps)
    reference.backward()
    reference_grads = _grads(module)

    assert torch.equal(out.loss, reference)
    for g, g_ref in zip(grads, reference_grads):
        assert torch.equal(g, g_ref)


def test_pf_all_per_window_backward_equals_combined_backward() -> None:
    """(ii) T = 8, k = 4, two windows: per-window autograd.grad plus surrogate = one combined backward."""
    n_steps, k = 8, 4
    task = _task(n_steps, k, "all")
    module = _module(task)
    dense = _dense_batch(n_steps)

    calls = []
    original = EnsembleTraining._accumulate_window_gradient

    def _spy(*args: Any, **kwargs: Any) -> list[torch.Tensor]:
        calls.append(1)
        return original(*args, **kwargs)

    module._accumulate_window_gradient = _spy
    out = module._step(_sparse_batch(task, dense))
    assert len(calls) == 1  # the first window is backpropagated inside _step
    assert all(p.grad is None for p in module.parameters())  # autograd.grad leaves p.grad alone
    out.loss.backward()
    grads = _grads(module)

    reference = _reference_windows(module, dense, n_steps, task.push_forward.window_ranges(n_steps))
    reference.backward()
    reference_grads = _grads(module)

    torch.testing.assert_close(out.loss.detach(), reference.detach(), rtol=1e-6, atol=0)
    for g, g_ref in zip(grads, reference_grads):
        torch.testing.assert_close(g, g_ref, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("windows", ["last", "first_last"])
def test_pf_windows_match_reference(windows: str) -> None:
    """PF-last and PF-firstlast at T = 8, k = 4 against the dense reference loop."""
    n_steps, k = 8, 4
    task = _task(n_steps, k, windows)
    module = _module(task)
    dense = _dense_batch(n_steps, seed=3)

    module._step(_sparse_batch(task, dense)).loss.backward()
    grads = _grads(module)
    _reference_windows(module, dense, n_steps, task.push_forward.window_ranges(n_steps)).backward()
    for g, g_ref in zip(grads, _grads(module)):
        torch.testing.assert_close(g, g_ref, rtol=1e-5, atol=1e-8)


def test_pf_last_with_k_equal_t_is_full_backprop_with_final_loss() -> None:
    """(iii) PF-last with k = T: full backprop, loss at step T only."""
    n_steps = 6
    task = _task(n_steps, n_steps, "last")
    module = _module(task)
    dense = _dense_batch(n_steps, seed=2)

    out = module._step(_sparse_batch(task, dense))
    out.loss.backward()
    grads = _grads(module)

    # independent reference: plain loop, gradients everywhere, loss at the last step only
    x = module._expand_ens_dim(task.get_inputs({"data": dense}, data_indices=module.data_indices))
    for i in range(n_steps):
        y_pred = module(x, rollout_step=i)
        x = task.advance_input(
            x,
            y_pred,
            {"data": dense},
            rollout_step=i,
            data_indices=module.data_indices,
            output_mask=module.output_mask,
        )
    reference = _loss_stub(y_pred, task.get_targets({"data": dense}, rollout_step=n_steps - 1))[0]
    reference.backward()

    torch.testing.assert_close(out.loss.detach(), reference.detach(), rtol=1e-6, atol=0)
    for g, g_ref in zip(grads, _grads(module)):
        torch.testing.assert_close(g, g_ref, rtol=1e-5, atol=1e-8)


def test_no_grad_steps_build_no_graph() -> None:
    """PF-last: only the 4 window steps keep a graph, so the predictions before it carry no grad_fn."""
    n_steps = 8
    task = _task(n_steps, 4, "last")
    module = _module(task)
    seen = []
    forward = module.model.forward

    def _record(x: dict[str, torch.Tensor], **kwargs: Any) -> dict[str, torch.Tensor]:
        out = forward(x, **kwargs)
        seen.append(out["data"].requires_grad)
        return out

    module.model.forward = _record
    module._step(_sparse_batch(task, _dense_batch(n_steps)))
    assert seen == [False] * 4 + [True] * 4


def test_sparse_validation_logs_loss_per_lead(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    task = Forecaster(
        multistep_input=2,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 4, "maximum": 4},
        validation_rollout=8,
        validation_leads=[4, 8],
    )
    module = _module(task)
    dense = _dense_batch(8)
    full_offsets = task.get_offsets()
    keep = [full_offsets.index(o) for o in task.get_offsets("validation")]
    init = int((datetime.datetime(2023, 3, 1) - datetime.datetime(1970, 1, 1)).total_seconds())
    with torch.no_grad():
        out = module._step({"data": dense[:, keep], INIT_TIME_KEY: torch.tensor([init])}, validation_mode=True)
    assert set(out.metrics) == {"data_stub_loss", "data_stub_loss_lead/4", "data_stub_loss_lead/8"}
    assert len(out.predictions) == 2
    torch.testing.assert_close(
        out.loss,
        (out.metrics["data_stub_loss_lead/4"] + out.metrics["data_stub_loss_lead/8"]) / 2,
    )

    # The MLflow file store (offline runs on MN5) writes each metric to metrics/<name>, so no
    # name may also be a directory of another one ("x_loss" next to "x_loss/4" failed there).
    from mlflow.entities import Metric
    from mlflow.tracking import MlflowClient

    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")  # mlflow >= 3.x refuses the file store otherwise
    client = MlflowClient(tracking_uri=tmp_path.as_uri())
    run_id = client.create_run(client.create_experiment("pf")).info.run_id
    client.log_batch(run_id, metrics=[Metric("val_" + k, float(v), 0, 0) for k, v in out.metrics.items()])
