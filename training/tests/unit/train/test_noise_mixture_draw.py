# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Training-noise draw of the diffusion downscaler, with and without the log-normal mixture."""

import math

import torch

from anemoi.training.train.tasks.diffusiondownscaler import GraphDiffusionDownscaler

MEAN, STD = math.log(2.0), 0.75
SHAPE = {"out_hres": (4096, 1, 1, 10, 3)}


def _task(mixture):
    task = object.__new__(GraphDiffusionDownscaler)
    task.lognormal_mean, task.lognormal_std = MEAN, STD
    task.lognormal_mixture = mixture
    task.training_approach = "probabilistic_low_noise"
    return task


def _draw(task, seed=0):
    torch.manual_seed(seed)
    sigma, weight = task._get_noise_level(SHAPE, sigma_max=1e5, sigma_min=0.0, sigma_data=1.0, rho=7.0, device="cpu")
    return sigma["out_hres"].reshape(-1), weight["out_hres"].reshape(-1)


def test_without_mixture_is_the_plain_log_normal():
    sigma, weight = _draw(_task(None))
    torch.manual_seed(0)
    expected = torch.exp(torch.normal(mean=MEAN, std=STD, size=(4096, 1)).reshape(-1))
    assert torch.equal(sigma, expected)
    assert torch.allclose(weight, (sigma**2 + 1.0) / sigma**2)


def test_mixture_draw_order_and_share():
    weight, mix_mean, mix_std = 0.5, 1.0, 2.5
    sigma, _ = _draw(_task((weight, mix_mean, mix_std)))
    # same RNG order as the task: main draw, mixture draw, then the component choice
    torch.manual_seed(0)
    main = torch.normal(mean=MEAN, std=STD, size=(4096, 1))
    mix = torch.normal(mean=mix_mean, std=mix_std, size=(4096, 1))
    use_mix = torch.rand((4096, 1)) < weight
    assert torch.equal(sigma, torch.exp(torch.where(use_mix, mix, main)).reshape(-1))
    assert abs(float(use_mix.float().mean()) - weight) < 0.03
