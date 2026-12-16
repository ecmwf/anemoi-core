# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from collections import defaultdict
from collections.abc import Callable

import torch
from torch.optim._muon import _adjust_lr


class Muon(torch.optim.Muon):
    """``torch.optim.Muon`` that updates the matrices of the same shape together.

    PyTorch updates one matrix after the other, with about 30 kernel launches each, so the CPU sets the pace for
    the small matrices of a model. This class stacks the matrices of the same shape, dtype and device and runs
    one batched Newton-Schulz iteration per stack. It computes the same update up to the rounding of bf16, and it
    has the same options and state, so checkpoints work with both classes.
    """

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params, grads, buffers = [], [], []
            self._init_group(group, params, grads, buffers)
            stacks = defaultdict(list)
            for i, param in enumerate(params):
                stacks[param.shape, param.dtype, param.device].append(i)

            lr, momentum = group["lr"], group["momentum"]
            for indices in stacks.values():
                p = [params[i] for i in indices]
                g = [grads[i] for i in indices]
                b = [buffers[i] for i in indices]
                torch._foreach_lerp_(b, g, 1 - momentum)
                update = torch._foreach_lerp(g, b, momentum) if group["nesterov"] else b
                update = _newton_schulz(torch.stack(update), group["ns_coefficients"], group["ns_steps"], group["eps"])
                torch._foreach_mul_(p, 1 - lr * group["weight_decay"])
                adjusted_lr = _adjust_lr(lr, group["adjust_lr_fn"], p[0].shape)
                torch._foreach_add_(p, update.to(p[0].dtype).unbind(), alpha=-adjusted_lr)
        return loss


def _newton_schulz(
    grad: torch.Tensor,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
) -> torch.Tensor:
    """Batched version of ``torch.optim._muon._zeropower_via_newtonschulz``, for a stack of matrices."""
    a, b, c = ns_coefficients
    x = grad.bfloat16()
    tall = grad.size(-2) > grad.size(-1)
    if tall:
        x = x.mT
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
    for _ in range(ns_steps):
        gram = x @ x.mT
        x = torch.baddbmm(x, torch.baddbmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
    return x.mT if tall else x
