# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import math

import pytest
import torch

from anemoi.models.transport.paths import karras_sigma_from_unit_time
from anemoi.models.transport.schedules import (
    SIGMA_TRAINING_DISTRIBUTIONS,
    KarrasSigmaTrainingDistribution,
    LogNormalSigmaTrainingDistribution,
    PiecewiseSigmaSchedule,
    UniformTimeTrainingDistribution,
    UnitTimeSchedule,
)


def test_unit_time_schedule_returns_monotonic_time_grid() -> None:
    times = UnitTimeSchedule(num_steps=4).get_schedule(dtype_compute=torch.float64)

    torch.testing.assert_close(times, torch.linspace(0.0, 1.0, 5, dtype=torch.float64))


def test_unit_time_schedule_validates_num_steps() -> None:
    with pytest.raises(ValueError, match="num_steps"):
        UnitTimeSchedule(num_steps=0)


def test_time_schedule_rejects_sigma_parameters() -> None:
    with pytest.raises(TypeError):
        UnitTimeSchedule(num_steps=4, sigma_max=2.0)

    with pytest.raises(TypeError):
        UniformTimeTrainingDistribution(sigma_max=2.0)


def test_piecewise_sigma_schedule_has_one_transition_and_terminal_zero() -> None:
    schedule = PiecewiseSigmaSchedule(
        sigma_max=100.0,
        sigma_min=0.02,
        sigma_transition=10.0,
        num_steps=8,
        num_steps_high=5,
    ).get_schedule(dtype_compute=torch.float64)

    assert schedule.shape == (9,)
    torch.testing.assert_close(schedule[[0, 5, -2, -1]], torch.tensor([100.0, 10.0, 0.02, 0.0], dtype=torch.float64))
    assert torch.count_nonzero(torch.isclose(schedule, torch.tensor(10.0, dtype=schedule.dtype))).item() == 1
    assert torch.all(schedule[1:] < schedule[:-1])


def test_piecewise_sigma_schedule_uses_requested_segment_types() -> None:
    schedule = PiecewiseSigmaSchedule(
        sigma_max=100.0,
        sigma_min=0.02,
        sigma_transition=10.0,
        num_steps=8,
        num_steps_high=3,
        high_schedule_type="karras",
        low_schedule_type="exponential",
        rho_high=3.0,
    ).get_schedule(dtype_compute=torch.float64)

    high = karras_sigma_from_unit_time(
        torch.linspace(0.0, 1.0, 4, dtype=torch.float64),
        sigma_max=100.0,
        sigma_min=10.0,
        rho=3.0,
    )
    low = torch.logspace(1.0, math.log10(0.02), 5, dtype=torch.float64)
    torch.testing.assert_close(schedule[:-1], torch.cat((high, low[1:])))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"sigma_transition": 0.02}, "sigma_transition"),
        ({"sigma_transition": 100.0}, "sigma_transition"),
        ({"num_steps_high": 0}, "num_steps_high"),
        ({"num_steps_high": 7}, "num_steps_high"),
        ({"num_steps": 2, "num_steps_high": 1}, "num_steps of at least 3"),
        ({"high_schedule_type": "linear"}, "Unsupported high_schedule_type"),
        ({"low_schedule_type": "linear"}, "Unsupported low_schedule_type"),
        ({"rho_high": 3.0}, "rho_high"),
        ({"low_schedule_type": "exponential", "rho_low": 3.0}, "rho_low"),
    ],
)
def test_piecewise_sigma_schedule_validates_configuration(kwargs: dict[str, object], match: str) -> None:
    kwargs = {"num_steps": 8, "sigma_transition": 10.0, "num_steps_high": 4} | kwargs
    with pytest.raises(ValueError, match=match):
        PiecewiseSigmaSchedule(sigma_max=100.0, sigma_min=0.02, **kwargs)


@pytest.mark.parametrize(
    "distribution",
    [
        KarrasSigmaTrainingDistribution(sigma_max=2.0, sigma_min=0.5, rho=7.0),
        LogNormalSigmaTrainingDistribution(mean=-1.2, std=1.2, mixture_weight=0.5, mixture_mean=1.0, mixture_std=2.5),
        UniformTimeTrainingDistribution(),
    ],
)
def test_training_condition_distribution_samples_one_shared_condition_per_sample_and_ensemble(
    distribution,
) -> None:
    shapes = {
        "a": (2, 1, 3, 5, 4),
        "b": (2, 2, 3, 7, 1),
    }

    condition = distribution.sample(shapes, device=torch.device("cpu"), dtype=torch.float64)

    assert set(condition) == set(shapes)
    assert condition["a"].shape == condition["b"].shape == (2, 1, 3, 1, 1)
    assert condition["a"].dtype == condition["b"].dtype == torch.float64
    torch.testing.assert_close(condition["a"], condition["b"])


@pytest.mark.parametrize("name", sorted(set(SIGMA_TRAINING_DISTRIBUTIONS) - {"log_normal"}))
def test_sigma_training_distributions_map_unit_time_onto_the_noise_range(name: str) -> None:
    """Unit time 0 is the largest noise level and 1 the smallest; noise falls steadily in between."""
    settings = {"sigma_max": 80.0, "sigma_min": 0.02}
    if name == "karras":
        settings["rho"] = 7.0
    distribution = SIGMA_TRAINING_DISTRIBUTIONS[name](**settings)

    sigma = distribution._sigma_from_unit_time(torch.linspace(0.0, 1.0, 101, dtype=torch.float64))

    assert sigma[0].item() == pytest.approx(80.0)
    assert sigma[-1].item() == pytest.approx(0.02)
    assert torch.all(sigma[1:] < sigma[:-1])


@pytest.mark.parametrize("name", sorted(set(SIGMA_TRAINING_DISTRIBUTIONS) - {"log_normal"}))
def test_sigma_training_distributions_sample_within_the_noise_range(name: str) -> None:
    settings = {"sigma_max": 80.0, "sigma_min": 0.02}
    if name == "karras":
        settings["rho"] = 7.0
    distribution = SIGMA_TRAINING_DISTRIBUTIONS[name](**settings)

    sigma = distribution.sample({"a": (64, 1, 4, 5, 3)}, device=torch.device("cpu"), dtype=torch.float64)["a"]

    assert sigma.shape == (64, 1, 4, 1, 1)
    assert torch.all((sigma >= 0.02 * (1 - 1e-12)) & (sigma <= 80.0 * (1 + 1e-12)))


def test_log_normal_training_distribution_draws_each_component_with_its_weight() -> None:
    distribution = LogNormalSigmaTrainingDistribution(
        mean=0.5, std=0.1, mixture_weight=0.3, mixture_mean=3.0, mixture_std=0.1
    )
    torch.manual_seed(0)
    log_sigma = distribution.sample({"a": (100_000, 1, 1, 1, 1)}, device=torch.device("cpu"))["a"].log().flatten()

    second = log_sigma > 1.75
    assert second.float().mean().item() == pytest.approx(0.3, abs=0.01)
    assert log_sigma[~second].mean().item() == pytest.approx(0.5, abs=0.01)
    assert log_sigma[second].mean().item() == pytest.approx(3.0, abs=0.01)


@pytest.mark.parametrize(
    "kwargs", [{"std": 0.0}, {"std": 1.0, "mixture_std": -1.0}, {"std": 1.0, "mixture_weight": 1.0}]
)
def test_log_normal_training_distribution_validates_its_settings(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        LogNormalSigmaTrainingDistribution(mean=0.0, **kwargs)
