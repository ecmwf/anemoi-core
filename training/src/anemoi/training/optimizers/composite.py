# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch.optim import Optimizer

LOGGER = logging.getLogger(__name__)


class CompositeOptimizer(Optimizer):
    """One optimizer made of several, each updating its own parameter groups.

    ``optimizers`` holds the child optimizers by name, as partial functions that take ``params`` and ``lr``. The
    ``optimizer`` key of a parameter group names its child, and groups without this key use ``default``.

    The children share the parameter groups and the state of this optimizer, so schedulers, gradient clipping
    and checkpoints act on it as on any torch optimizer. Children must keep all their state in ``state``, which
    ``ZeroRedundancyOptimizer`` does not.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float,
        optimizers: dict[str, Callable[..., Optimizer]],
        default: str | None = None,
    ) -> None:
        groups = list(params)
        if groups and not isinstance(groups[0], dict):
            groups = [{"params": groups}]
        groups = [{"optimizer": default, **group} for group in groups]
        for group in groups:
            label = group.get("name", "default")
            if group["optimizer"] is None:
                msg = f"Parameter group '{label}' sets no optimizer, and CompositeOptimizer has no default."
                raise ValueError(msg)
            if group["optimizer"] not in optimizers:
                msg = (
                    f"Parameter group '{label}' uses the optimizer '{group['optimizer']}', "
                    f"but CompositeOptimizer only has {list(optimizers)}."
                )
                raise ValueError(msg)

        # A child optimizer without parameters is not built: torch optimizers refuse an empty list.
        # The children fill the defaults of their own options into the group dictionaries.
        self.children = {}
        for name in dict.fromkeys(group["optimizer"] for group in groups):
            own = [group for group in groups if group["optimizer"] == name]
            try:
                self.children[name] = optimizers[name](own, lr=lr)
            except ValueError as e:
                labels = [group.get("name", "default") for group in own]
                msg = f"The optimizer '{name}' refuses the parameter groups {labels}: {e}"
                raise ValueError(msg) from e
        if unused := [name for name in optimizers if name not in self.children]:
            LOGGER.warning("CompositeOptimizer: no parameter group uses %s, these optimizers are not created.", unused)
        super().__init__(groups, {"lr": lr})
        for child in self.children.values():
            self.state.update(child.state)
        self._share_with_children()

    def _share_with_children(self) -> None:
        for name, child in self.children.items():
            groups = [group for group in self.param_groups if group["optimizer"] == name]
            child.state, child.param_groups = self.state, groups

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Step every child optimizer."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for child in self.children.values():
            child.step()
        return loss

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load a state whose groups use the same child optimizers."""
        saved = [group.get("optimizer") for group in state_dict["param_groups"]]
        current = [group["optimizer"] for group in self.param_groups]
        if saved != current:
            msg = (
                f"The parameter groups of the checkpoint use the optimizers {saved}, those of the config {current}. "
                "To change them, load only the weights of the checkpoint."
            )
            raise ValueError(msg)
        super().load_state_dict(state_dict)
        self._share_with_children()
