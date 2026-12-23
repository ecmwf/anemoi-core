# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import importlib
from importlib.resources import files

import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from pytest_mock import MockerFixture
from pytorch_lightning.utilities.types import LRSchedulerConfig
from timm.scheduler import CosineLRScheduler

from anemoi.training.optimizers.AdEMAMix import AdEMAMix
from anemoi.training.schemas.training import OptimizationSchema
from anemoi.training.train.methods.base import BaseTrainingModule, resolve_learning_rates
from anemoi.training.train.methods.ensemble import EnsembleTraining

_ADAM_CFG = OmegaConf.create({"_target_": "torch.optim.Adam", "betas": [0.9, 0.95], "weight_decay": 0.1})


@pytest.fixture
def mocked_module(mocker: MockerFixture) -> BaseTrainingModule:
    """Create a lightweight mock BaseTrainingModule instance with real methods bound."""
    module = mocker.MagicMock(spec=BaseTrainingModule)

    module.parameters.return_value = [torch.nn.Parameter(torch.randn(2, 2))]
    module.learning_rate = 0.001
    module.learning_rate_minimum = None

    # Default config: no scheduler
    module.config = mocker.MagicMock()
    module.config.training.optimization.lr_scheduler = None
    module.config.training.optimization.parameter_groups = []

    # Bind real methods from the class so they work on this mock
    module.configure_optimizers = BaseTrainingModule.configure_optimizers.__get__(module)
    module.log_optimizer = BaseTrainingModule.log_optimizer
    module.lr_scheduler_step = BaseTrainingModule.lr_scheduler_step.__get__(module)
    module.current_epoch = 0
    module.trainer = mocker.MagicMock()
    module.trainer.global_step = 0

    return module


# ---- Tests ----


def test_create_optimizer_from_config(mocked_module: BaseTrainingModule) -> None:
    mocked_module.config.training.optimization.optimizer = _ADAM_CFG

    result = mocked_module.configure_optimizers()

    assert isinstance(result, torch.optim.Adam)
    param_group = result.param_groups[0]
    assert param_group["lr"] == pytest.approx(mocked_module.learning_rate)
    assert param_group["weight_decay"] == pytest.approx(0.1)
    assert result.defaults["betas"] == (0.9, 0.95)


def test_create_optimizer_from_config_ademamix(mocked_module: BaseTrainingModule) -> None:
    mocked_module.config.training.optimization.optimizer = OmegaConf.create(
        {
            "_target_": "anemoi.training.optimizers.AdEMAMix.AdEMAMix",
            "betas": [0.9, 0.95, 0.9999],
            "weight_decay": 0.1,
        },
    )

    result = mocked_module.configure_optimizers()

    assert isinstance(result, torch.optim.Optimizer)
    param_group = result.param_groups[0]
    assert param_group["lr"] == pytest.approx(mocked_module.learning_rate)
    assert param_group["weight_decay"] == pytest.approx(0.1)
    assert result.defaults["betas"] == (0.9, 0.95, 0.9999)


def test_create_optimizer_from_config_invalid(mocked_module: BaseTrainingModule) -> None:
    mocked_module.config.training.optimization.optimizer = OmegaConf.create(
        {"_target_": "nonexistent.OptimizerClass"},
    )
    with pytest.raises(Exception, match="Error locating target"):
        mocked_module.configure_optimizers()


_COMPOSITE_CFG = {
    "_target_": "anemoi.training.optimizers.CompositeOptimizer",
    "default": "adam",
    "optimizers": {
        "adam": {"_target_": "torch.optim.Adam", "_partial_": True, "betas": [0.9, 0.95]},
        "sgd": {"_target_": "torch.optim.SGD", "_partial_": True, "momentum": 0.9},
        "adagrad": {"_target_": "torch.optim.Adagrad", "_partial_": True},
        "unused": {"_target_": "torch.optim.RMSprop", "_partial_": True},
    },
}


def _configure(module: BaseTrainingModule, optimizer: dict, groups: list[dict]) -> tuple:
    """Configure the optimizer and a timm scheduler for a new network."""
    torch.manual_seed(0)
    net = torch.nn.ModuleDict({name: torch.nn.Linear(3, 3) for name in ("enc", "dec")})
    net["norm"] = torch.nn.LayerNorm(3)
    net["dec"].bias.requires_grad_(False)
    module.parameters.side_effect = net.parameters
    module.named_parameters.side_effect = net.named_parameters
    scheduler = {"_target_": "timm.scheduler.CosineLRScheduler", "lr_min": 0.0, "t_initial": 10, "t_in_epochs": False}
    schema = OptimizationSchema(learning_rate=1.0, optimizer=optimizer, parameter_groups=groups, lr_scheduler=scheduler)
    module.config.training.optimization = OmegaConf.create(schema.model_dump(by_alias=True))
    (optimizer,), (scheduler,) = module.configure_optimizers()
    return net, optimizer, scheduler["scheduler"]


def _train(net: torch.nn.Module, optimizer: torch.optim.Optimizer, scheduler: CosineLRScheduler, steps: range) -> None:
    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = net["dec"](net["norm"](net["enc"](torch.arange(6.0).reshape(2, 3)))).square().sum()
        loss.backward()
        return loss

    for step in steps:
        assert optimizer.step(closure) > 0
        scheduler.step_update(step + 1)


def test_parameter_groups(mocked_module: BaseTrainingModule, caplog: pytest.LogCaptureFixture) -> None:
    """All matching rules apply in order, frozen parameters are left out and a useless rule is an error."""
    rules = [
        {"name": "encoder", "match": ["enc.*"], "lr_scale": 0.1, "weight_decay": 0.3, "betas": [0.5, 0.6]},
        {"name": "vectors", "ndim": [1], "weight_decay": 0.0},
        {"name": "frozen", "match": ["dec.bias"]},
        {"name": "norm", "match": ["norm.*"], "weight_deacy": 0.0},
    ]
    _, optimizer, _ = _configure(mocked_module, _ADAM_CFG, rules)

    groups = {g["name"]: (g["param_names"], g["lr"], g["weight_decay"]) for g in optimizer.param_groups}
    assert groups == {
        "encoder": (["enc.weight"], pytest.approx(1e-4), 0.3),
        "encoder.vectors": (["enc.bias"], pytest.approx(1e-4), 0.0),
        "vectors.norm": (["norm.weight", "norm.bias"], 1e-3, 0.0),
        "default": (["dec.weight"], 1e-3, 0.1),
    }
    assert all(type(group["betas"]) in (list, tuple) for group in optimizer.param_groups)
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warnings == ["Parameter group 'vectors.norm' sets ['weight_deacy'], which Adam may ignore."]
    assert "Parameter group 'vectors.norm' holds norm.bias, norm.weight" in caplog.text

    for bad_rule, message in (
        ({"name": "typo", "match": ["encoder.*"]}, "matches no parameter"),
        ({"name": "default", "ndim": [1]}, "must be unique"),
        ({"name": "matrices", "ndim": [2], "optimizer": "sgd"}, "needs .*CompositeOptimizer"),
    ):
        with pytest.raises(ValueError, match=message):
            _configure(mocked_module, _ADAM_CFG, [*rules, bad_rule])


def test_composite_optimizer_resume(mocked_module: BaseTrainingModule, caplog: pytest.LogCaptureFixture) -> None:
    """Groups of different child optimizers can alternate, and a resumed run continues exactly."""
    rules = [
        {"name": "encoder", "match": ["enc.weight"], "optimizer": "sgd", "lr_scale": 0.1},
        {"name": "norm", "match": ["norm.weight"]},
        {"name": "decoder", "match": ["dec.*"], "optimizer": "adagrad"},
    ]
    reference = _configure(mocked_module, _COMPOSITE_CFG, rules)
    assert "no parameter group uses ['unused']" in caplog.text
    _train(*reference, range(6))
    half = _configure(mocked_module, _COMPOSITE_CFG, rules)
    _train(*half, range(3))
    resumed = _configure(mocked_module, _COMPOSITE_CFG, rules)
    for new, old in zip(resumed, half, strict=True):
        new.load_state_dict(old.state_dict())
    _train(*resumed, range(3, 6))
    assert "differ in" not in caplog.text

    net, optimizer, _ = resumed
    assert {name: type(child) for name, child in optimizer.children.items()} == {
        "sgd": torch.optim.SGD,
        "adam": torch.optim.Adam,
        "adagrad": torch.optim.Adagrad,
    }
    assert [g["optimizer"] for g in optimizer.param_groups] == ["sgd", "adam", "adagrad", "adam"]
    assert "momentum_buffer" in optimizer.state[net["enc"].weight]
    assert "sum" in optimizer.state[net["dec"].weight]
    assert "exp_avg" in optimizer.state[net["norm"].weight]
    for param, expected in zip(net.parameters(), reference[0].parameters(), strict=True):
        assert torch.equal(param, expected)

    # The same names and sizes of groups, but other parameters or another child optimizer.
    for i, changed in ((1, {"match": ["norm.bias"]}), (0, {"optimizer": "adam"})):
        new_rules = [rule | changed if i == j else rule for j, rule in enumerate(rules)]
        _, optimizer, _ = _configure(mocked_module, _COMPOSITE_CFG, new_rules)
        with pytest.raises(ValueError, match="load only the weights"):
            optimizer.load_state_dict(half[1].state_dict())

    # The same parameters with other options: the checkpoint's are used, and the log says so.
    _, optimizer, _ = _configure(mocked_module, _COMPOSITE_CFG, [rules[0] | {"momentum": 0.5}, *rules[1:]])
    optimizer.load_state_dict(half[1].state_dict())
    assert "Parameter group 'encoder': the checkpoint and the config differ in {'momentum': (0.9, 0.5)}" in caplog.text
    assert optimizer.param_groups[0]["momentum"] == 0.9


def test_composite_optimizer_errors_name_the_group(mocked_module: BaseTrainingModule) -> None:
    rule = {"name": "matrices", "ndim": [2], "optimizer": "muon"}
    with pytest.raises(Exception, match="uses the optimizer 'muon'"):
        _configure(mocked_module, _COMPOSITE_CFG, [rule])
    with pytest.raises(Exception, match="has no default"):
        _configure(mocked_module, {**_COMPOSITE_CFG, "default": None}, [{**rule, "optimizer": "sgd"}])
    optimizers = {
        **_COMPOSITE_CFG["optimizers"],
        "sgd": {"_target_": "torch.optim.SGD", "_partial_": True, "momentum": -1},
    }
    with pytest.raises(Exception, match=r"'sgd' refuses the parameter groups \['matrices'\]: Invalid momentum"):
        _configure(mocked_module, {**_COMPOSITE_CFG, "optimizers": optimizers}, [{**rule, "optimizer": "sgd"}])


def test_adamw_muon_preset_without_muon(monkeypatch: pytest.MonkeyPatch) -> None:
    """Before PyTorch 2.9 the preset fails also without a Muon group, and works without its muon entry."""
    preset = OmegaConf.load(files("anemoi.training") / "config/training/optimization/optimizer/adamw_muon.yaml")
    module, name = preset.optimizers.muon._target_.rsplit(".", 1)
    monkeypatch.delattr(importlib.import_module(module), name, raising=False)
    params = list(torch.nn.Linear(2, 2).parameters())
    with pytest.raises(Exception, match="Error locating target"):
        instantiate(preset, params=params, lr=0.1)
    del preset.optimizers.muon
    assert list(instantiate(preset, params=params, lr=0.1).children) == ["adamw"]


def test_create_scheduler(mocked_module: BaseTrainingModule) -> None:
    """Ensure cosine scheduler is constructed correctly via configure_optimizers."""
    mocked_module.config.training.optimization.optimizer = _ADAM_CFG
    mocked_module.config.training.optimization.lr_scheduler = OmegaConf.create(
        {
            "_target_": "timm.scheduler.CosineLRScheduler",
            "lr_min": 1e-5,
            "t_initial": 1000,
            "warmup_t": 100,
        },
    )
    mocked_module.config.training.optimization.pl_lr_scheduler = OmegaConf.create({"interval": "epoch"})

    optimizers, schedulers = mocked_module.configure_optimizers()
    optimizer = optimizers[0]
    scheduler_dict = schedulers[0]

    assert isinstance(optimizer, torch.optim.Adam)
    assert isinstance(scheduler_dict["scheduler"], CosineLRScheduler)
    assert scheduler_dict["scheduler"].optimizer is optimizer
    assert scheduler_dict["interval"] == "epoch"


def test_create_timm_scheduler_defaults_to_step_interval(
    mocked_module: BaseTrainingModule,
) -> None:
    mocked_module.config.training.optimization.optimizer = _ADAM_CFG
    mocked_module.config.training.optimization.lr_scheduler = OmegaConf.create(
        {
            "_target_": "timm.scheduler.CosineLRScheduler",
            "lr_min": 1e-5,
            "t_initial": 1000,
            "warmup_t": 100,
        },
    )
    mocked_module.config.training.optimization.pl_lr_scheduler = OmegaConf.create({"interval": "step"})

    optimizers, schedulers = mocked_module.configure_optimizers()
    optimizer = optimizers[0]
    scheduler_dict = schedulers[0]

    assert isinstance(optimizer, torch.optim.Adam)
    assert isinstance(scheduler_dict["scheduler"], CosineLRScheduler)
    assert scheduler_dict["scheduler"].optimizer is optimizer
    assert scheduler_dict["interval"] == "step"


def test_scheduler_gets_minimum_learning_rate(mocked_module: BaseTrainingModule) -> None:
    mocked_module.learning_rate_minimum = 2e-6
    mocked_module.config.training.optimization.optimizer = _ADAM_CFG
    mocked_module.config.training.optimization.lr_scheduler = OmegaConf.create(
        {"_target_": "timm.scheduler.CosineLRScheduler", "t_initial": 1000, "warmup_t": 100},
    )
    mocked_module.config.training.optimization.pl_lr_scheduler = OmegaConf.create({"interval": "step"})

    _, schedulers = mocked_module.configure_optimizers()

    assert schedulers[0]["scheduler"].lr_min == pytest.approx(2e-6)


def test_scheduler_rejects_minimum_set_twice(mocked_module: BaseTrainingModule) -> None:
    mocked_module.learning_rate_minimum = 2e-6
    mocked_module.config.training.optimization.optimizer = _ADAM_CFG
    mocked_module.config.training.optimization.lr_scheduler = OmegaConf.create(
        {"_target_": "timm.scheduler.CosineLRScheduler", "lr_min": 1e-5, "t_initial": 1000},
    )

    with pytest.raises(ValueError, match="lr_min"):
        mocked_module.configure_optimizers()


def _optimization_config(**learning_rates: float | None) -> OmegaConf:
    keys = ("learning_rate", "learning_rate_per_replica", "learning_rate_minimum", "learning_rate_per_replica_minimum")
    return OmegaConf.create({key: learning_rates.get(key) for key in keys})


@pytest.mark.parametrize(
    ("learning_rates", "expected"),
    [
        ({"learning_rate": 1e-3, "learning_rate_minimum": 1e-6}, (1e-3, 1e-6)),
        ({"learning_rate_per_replica": 1e-4, "learning_rate_per_replica_minimum": 1e-7}, (4e-4, 4e-7)),
        ({"learning_rate": 1e-3, "learning_rate_per_replica_minimum": 1e-7}, (1e-3, 4e-7)),
        ({"learning_rate_per_replica": 1e-4, "learning_rate_minimum": 1e-6}, (4e-4, 1e-6)),
        ({"learning_rate": 1e-3}, (1e-3, None)),
    ],
)
def test_resolve_learning_rates(learning_rates: dict, expected: tuple[float, float | None]) -> None:
    peak, minimum = resolve_learning_rates(_optimization_config(**learning_rates), num_model_replicas=4)

    assert peak == pytest.approx(expected[0])
    assert minimum == (None if expected[1] is None else pytest.approx(expected[1]))


@pytest.mark.parametrize(
    "learning_rates",
    [
        {"learning_rate": 1e-3, "learning_rate_per_replica": 1e-4},
        {"learning_rate": 1e-3, "learning_rate_minimum": 1e-6, "learning_rate_per_replica_minimum": 1e-7},
    ],
)
def test_resolve_learning_rates_rejects_both_keys_of_a_pair(learning_rates: dict) -> None:
    with pytest.raises(ValueError, match="Set one of them and the other to null"):
        resolve_learning_rates(_optimization_config(**learning_rates), num_model_replicas=4)


def test_resolve_learning_rates_requires_peak() -> None:
    with pytest.raises(ValueError, match="learning_rate_per_replica"):
        resolve_learning_rates(_optimization_config(learning_rate_minimum=1e-6), num_model_replicas=4)


@pytest.mark.parametrize(
    ("module_class", "expected"),
    [(BaseTrainingModule, 8), (EnsembleTraining, 4)],
)
def test_num_model_replicas(mocker: MockerFixture, module_class: type, expected: int) -> None:
    module = mocker.MagicMock(spec=module_class)
    module.config = OmegaConf.create(
        {
            "system": {
                "hardware": {
                    "num_nodes": 2,
                    "num_gpus_per_node": 8,
                    "num_gpus_per_model": 2,
                    "num_gpus_per_ensemble": 4,
                },
            },
        },
    )

    assert module_class._num_model_replicas(module) == expected


def test_lr_scheduler_step_uses_step_update_for_step_interval(
    mocked_module: BaseTrainingModule,
    mocker: MockerFixture,
) -> None:
    optimizer = torch.optim.Adam(
        mocked_module.parameters(),
        lr=mocked_module.learning_rate,
    )
    scheduler = CosineLRScheduler(optimizer, t_initial=1000, warmup_t=100, t_in_epochs=False)
    step_update = mocker.patch.object(scheduler, "step_update")
    step = mocker.patch.object(scheduler, "step")
    mocked_module.trainer.global_step = 123
    mocked_module.trainer.lr_scheduler_configs = [LRSchedulerConfig(scheduler=scheduler, interval="step")]

    mocked_module.lr_scheduler_step(scheduler)

    step_update.assert_called_once_with(123, None)
    step.assert_not_called()


def test_lr_scheduler_step_uses_epoch_step_for_epoch_interval(
    mocked_module: BaseTrainingModule,
    mocker: MockerFixture,
) -> None:
    optimizer = torch.optim.Adam(
        mocked_module.parameters(),
        lr=mocked_module.learning_rate,
    )
    scheduler = CosineLRScheduler(optimizer, t_initial=10, warmup_t=1, t_in_epochs=True)
    step_update = mocker.patch.object(scheduler, "step_update")
    step = mocker.patch.object(scheduler, "step")
    mocked_module.current_epoch = 4
    mocked_module.trainer.lr_scheduler_configs = [LRSchedulerConfig(scheduler=scheduler, interval="epoch")]

    mocked_module.lr_scheduler_step(scheduler)

    step.assert_called_once_with(5, None)
    step_update.assert_not_called()


def test_ademamix_single_step_numerical() -> None:
    # --- Setup a single scalar parameter ---
    param = torch.tensor([1.0], requires_grad=True)
    optimizer = AdEMAMix([param], lr=1e-3, betas=(0.9, 0.999, 0.9999), alpha=2.0)

    # --- Define a simple loss ---
    loss = (param - 5) ** 2 / 2  # grad = param - 5 = -4
    loss.backward()

    # --- Capture gradient manually ---
    grad = param.grad.clone().detach()

    # --- Compute expected update manually (step = 1) ---
    beta1, beta2, beta3 = (0.9, 0.999, 0.9999)
    eps = 1e-8
    alpha = 2.0
    lr = 1e-3

    # Initialize states
    exp_avg_fast = (1 - beta1) * grad
    exp_avg_slow = (1 - beta3) * grad
    exp_avg_sq = (1 - beta2) * (grad * grad)

    bias_correction1 = 1 - beta1
    bias_correction2 = 1 - beta2

    denom = (exp_avg_sq.sqrt() / torch.sqrt(torch.tensor(bias_correction2))) + eps
    update = (exp_avg_fast / bias_correction1 + alpha * exp_avg_slow) / denom

    expected_param = 1.0 - lr * update.item()

    # --- Step optimizer ---
    optimizer.step()

    # --- Compare ---
    assert torch.allclose(param, torch.tensor([expected_param]), atol=1e-8)


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="Muon needs PyTorch 2.9 or later")
@pytest.mark.parametrize(("nesterov", "adjust_lr_fn"), [(True, None), (False, "match_rms_adamw")])
def test_muon_matches_torch(nesterov: bool, adjust_lr_fn: str | None) -> None:
    """Same updates as torch.optim.Muon up to bf16 rounding, and the state can move between the two classes."""
    from anemoi.training.optimizers import Muon

    torch.manual_seed(0)
    shapes = [(8, 8), (8, 8), (4, 12), (12, 4), (12, 4), (3, 8)]
    start = [torch.randn(shape) for shape in shapes]
    grads = [[torch.randn(shape) for shape in shapes] for _ in range(4)]

    def run(classes: tuple[type, type]) -> list[torch.Tensor]:
        params, state = [torch.nn.Parameter(x.clone()) for x in start], None
        for cls, steps in zip(classes, (grads[:2], grads[2:]), strict=True):
            optimizer = cls(params, lr=0.1, weight_decay=0.1, nesterov=nesterov, adjust_lr_fn=adjust_lr_fn)
            if state is not None:
                optimizer.load_state_dict(state)
            for step in steps:

                def closure(step: list[torch.Tensor] = step) -> float:
                    for param, grad in zip(params, step, strict=True):
                        param.grad = grad.clone()
                    return 1.0

                assert optimizer.step(closure) == 1.0
            state = optimizer.state_dict()
        return params

    expected = run((torch.optim.Muon, torch.optim.Muon))
    for classes in ((Muon, Muon), (Muon, torch.optim.Muon), (torch.optim.Muon, Muon)):
        for param, want in zip(run(classes), expected, strict=True):
            torch.testing.assert_close(param, want, rtol=0, atol=5e-3)


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="Muon needs PyTorch 2.9 or later")
def test_muon_ns_dtype() -> None:
    """The Newton-Schulz iteration runs in ns_dtype, given as a dtype or its name."""
    from anemoi.training.optimizers import Muon

    torch.manual_seed(0)
    start, grad = torch.randn(8, 12, dtype=torch.float64), torch.randn(8, 12, dtype=torch.float64)

    def step(ns_dtype: torch.dtype | str) -> torch.Tensor:
        param = torch.nn.Parameter(start.clone())
        param.grad = grad.clone()
        Muon([param], lr=0.1, ns_dtype=ns_dtype).step()
        return param.detach()

    exact = step(torch.float64)
    assert (step("float32") - exact).abs().max() < 1e-6 < (step(torch.bfloat16) - exact).abs().max()
