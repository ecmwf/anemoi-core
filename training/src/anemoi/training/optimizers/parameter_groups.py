# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
from fnmatch import fnmatchcase
from typing import Any

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from anemoi.training.optimizers.composite import CompositeOptimizer
from anemoi.training.schemas.training import ParameterGroupSchema

LOGGER = logging.getLogger(__name__)


def create_grouped_optimizer(module: torch.nn.Module, config: DictConfig, lr: float) -> torch.optim.Optimizer:
    """Create the optimizer of an optimization config that has ``parameter_groups``."""
    rules = [ParameterGroupSchema(**rule) for rule in OmegaConf.to_container(config.parameter_groups, resolve=True)]
    groups = build_parameter_groups(module, rules, lr)

    # Hydra would turn a list of groups into configs, but it leaves an iterator as it is.
    optimizer = instantiate(config.optimizer, params=iter(groups), lr=lr, _convert_="all")

    if not isinstance(optimizer, CompositeOptimizer) and any(rule.optimizer for rule in rules):
        msg = (
            "The 'optimizer' key of training.optimization.parameter_groups needs "
            f"anemoi.training.optimizers.CompositeOptimizer, but the optimizer is {type(optimizer).__name__}."
        )
        raise ValueError(msg)

    for group in optimizer.param_groups:
        child = optimizer.children[group["optimizer"]] if isinstance(optimizer, CompositeOptimizer) else optimizer
        child = getattr(child, "optim", child)  # ZeroRedundancyOptimizer wraps the optimizer that has the options
        known = {"params", "param_names", "name", "lr", "optimizer", *child.defaults}
        if unknown := group.keys() - known:
            LOGGER.warning(
                "Parameter group '%s' sets %s, which %s may ignore.",
                group["name"],
                sorted(unknown),
                type(child).__name__,
            )

    optimizer.register_load_state_dict_pre_hook(_check_same_groups)
    return optimizer


def build_parameter_groups(
    module: torch.nn.Module,
    rules: list[ParameterGroupSchema],
    lr: float,
) -> list[dict[str, Any]]:
    """Group the trainable parameters that match the same rules.

    The options of all matching rules apply, and a later rule overrides an earlier one. Parameters that match
    no rule form the group ``default``.
    """
    names = [rule.name for rule in rules]
    if "default" in names or len(set(names)) < len(names):
        msg = f"The names of the parameter groups must be unique and not 'default', got {names}."
        raise ValueError(msg)

    members: dict[tuple[int, ...], dict[str, torch.nn.Parameter]] = {}
    matched, trained = set(), set()
    for name, param in module.named_parameters():
        matching = tuple(i for i, rule in enumerate(rules) if _matches(rule, name, param))
        matched.update(matching)
        if param.requires_grad:
            trained.update(matching)
            members.setdefault(matching, {})[name] = param

    for i, rule in enumerate(rules):
        if i not in matched:
            msg = f"Parameter group '{rule.name}' (match={rule.match}, ndim={rule.ndim}) matches no parameter."
            raise ValueError(msg)
        if i not in trained:
            LOGGER.info("Parameter group '%s' only matches frozen parameters, it is not used.", rule.name)

    groups = []
    for matching, params in members.items():
        options: dict[str, Any] = {}
        for i in matching:
            options |= rules[i].options
        # timm schedulers would apply an `lr_scale` left in the group a second time.
        lr_scale = options.pop("lr_scale", 1.0)
        groups.append(
            {
                "params": list(params.values()),
                "param_names": list(params),
                "name": ".".join(names[i] for i in matching) or "default",
                "lr": lr * lr_scale,
                **options,
            },
        )
    return groups


def _matches(rule: ParameterGroupSchema, name: str, param: torch.nn.Parameter) -> bool:
    by_name = not rule.match or any(fnmatchcase(name, pattern) for pattern in rule.match)
    by_ndim = not rule.ndim or param.ndim in rule.ndim
    return by_name and by_ndim


def _check_same_groups(optimizer: torch.optim.Optimizer, state_dict: dict[str, Any]) -> None:
    """Refuse a state whose groups hold other parameters: torch only compares the sizes of the groups."""
    saved = [group.get("param_names", []) for group in state_dict["param_groups"]]
    current = [group["param_names"] for group in optimizer.param_groups]
    if saved != current:
        saved, current = _members(state_dict["param_groups"]), _members(optimizer.param_groups)
        msg = (
            "The parameter groups of the checkpoint hold other parameters than those of the config. "
            f"Only in the checkpoint: {sorted(saved - current)[:3]}, only in the config: {sorted(current - saved)[:3]} "
            "(first three of each). To change training.optimization.parameter_groups or the frozen parameters, "
            "load only the weights of the checkpoint."
        )
        raise ValueError(msg)

    # torch restores the options of the checkpoint; ``lr`` is the scheduled value and always differs.
    for old, new in zip(state_dict["param_groups"], optimizer.param_groups, strict=True):
        keys = (old.keys() | new.keys()) - {"params", "param_names", "lr"}
        if changed := {key: (old.get(key), new.get(key)) for key in sorted(keys) if old.get(key) != new.get(key)}:
            LOGGER.warning(
                "Parameter group '%s': the checkpoint and the config differ in %s (checkpoint, config). "
                "A warm start uses the values of the checkpoint.",
                new["name"],
                changed,
            )


def _members(groups: list[dict[str, Any]]) -> set[str]:
    return {f"{name} in {group['name']}" for group in groups for name in group.get("param_names", [])}
