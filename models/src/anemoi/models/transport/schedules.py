# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch

from anemoi.models.transport.paths import karras_sigma_from_unit_time


class SamplingSchedule(ABC):
    """Base class for inference schedules passed to transport samplers."""

    def __init__(self, num_steps: int) -> None:
        self._validate_num_steps(num_steps)
        self.num_steps = int(num_steps)

    def get_schedule(
        self,
        device: torch.device = None,
        dtype_compute: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        """Build the schedule values used by an inference sampler."""
        values = self._build_schedule(
            device=device,
            dtype_compute=dtype_compute,
        )
        self._validate_schedule(values)
        return self._finalize_schedule(values)

    @abstractmethod
    def _build_schedule(
        self,
        device: torch.device = None,
        dtype_compute: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        """Generate schedule-specific values."""
        pass

    @staticmethod
    def _validate_num_steps(num_steps: int) -> None:
        if int(num_steps) < 1:
            raise ValueError("num_steps must be at least 1.")

    def _validate_schedule(self, values: torch.Tensor) -> None:
        if values.ndim != 1:
            raise ValueError(f"Sampling schedule must be 1D, got shape {tuple(values.shape)}.")
        if values.numel() == 0:
            raise ValueError("Sampling schedule must contain at least one value.")
        if not torch.isfinite(values).all():
            raise ValueError("Sampling schedule must contain only finite values.")

    def _finalize_schedule(self, values: torch.Tensor) -> torch.Tensor:
        return values


class SigmaSchedule(SamplingSchedule):
    """Base class for EDM sigma schedules."""

    def __init__(
        self,
        sigma_max: float,
        sigma_min: float,
        num_steps: int,
    ) -> None:
        self._validate_sigma_parameters(sigma_max=sigma_max, sigma_min=sigma_min)
        self.sigma_max = float(sigma_max)
        self.sigma_min = float(sigma_min)
        super().__init__(num_steps=num_steps)

    @staticmethod
    def _validate_sigma_parameters(sigma_max: float, sigma_min: float) -> None:
        if sigma_min <= 0:
            raise ValueError("sigma_min must be strictly positive; the final zero is added separately.")
        if sigma_max <= 0:
            raise ValueError("sigma_max must be strictly positive.")
        if sigma_max < sigma_min:
            raise ValueError("sigma_max must be greater than or equal to sigma_min.")

    def _validate_schedule(self, values: torch.Tensor) -> None:
        super()._validate_schedule(values)
        if values.numel() != self.num_steps:
            raise ValueError(
                f"Sigma schedule must contain {self.num_steps} values before the final zero; got {values.numel()}.",
            )

    def _finalize_schedule(self, values: torch.Tensor) -> torch.Tensor:
        """Append the final zero noise level, where the sampler returns its clean estimate."""
        return torch.cat((values, values.new_zeros(1)))


class KarrasSigmaSchedule(SigmaSchedule):
    """Karras et al. EDM sigma schedule."""

    def __init__(
        self,
        sigma_max: float,
        sigma_min: float,
        num_steps: int,
        rho: float = 7.0,
    ) -> None:
        super().__init__(sigma_max=sigma_max, sigma_min=sigma_min, num_steps=num_steps)
        self.rho = float(rho)

    def _build_schedule(
        self,
        device: torch.device = None,
        dtype_compute: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        if self.num_steps == 1:
            return torch.tensor([self.sigma_max], device=device, dtype=dtype_compute)

        step_indices = torch.arange(self.num_steps, device=device, dtype=dtype_compute)
        unit_time = step_indices / (self.num_steps - 1.0)
        return karras_sigma_from_unit_time(
            unit_time,
            sigma_max=self.sigma_max,
            sigma_min=self.sigma_min,
            rho=self.rho,
        )


class LinearSigmaSchedule(SigmaSchedule):
    """Linear schedule in sigma space."""

    def _build_schedule(
        self,
        device: torch.device = None,
        dtype_compute: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        return torch.linspace(
            self.sigma_max,
            self.sigma_min,
            self.num_steps,
            device=device,
            dtype=dtype_compute,
        )


class CosineSigmaSchedule(SigmaSchedule):
    """Cosine EDM sigma schedule."""

    def _build_schedule(
        self,
        device: torch.device = None,
        dtype_compute: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        return cosine_sigma_from_unit_time(
            torch.linspace(0.0, 1.0, self.num_steps, device=device, dtype=dtype_compute),
            sigma_max=self.sigma_max,
            sigma_min=self.sigma_min,
        )


class ExponentialSigmaSchedule(SigmaSchedule):
    """Exponential schedule, linear in log-sigma space."""

    def _build_schedule(
        self,
        device: torch.device = None,
        dtype_compute: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        return exponential_sigma_from_unit_time(
            torch.linspace(0.0, 1.0, self.num_steps, device=device, dtype=dtype_compute),
            sigma_max=self.sigma_max,
            sigma_min=self.sigma_min,
        )


class PiecewiseSigmaSchedule(SigmaSchedule):
    """Two-segment EDM schedule with a denser low-noise region.

    The first ``num_steps_high`` solver steps go from ``sigma_max`` down to
    ``sigma_transition``. The remaining ``num_steps - num_steps_high`` steps go on
    down to ``sigma_min`` and include the terminal step to zero, so at least two
    steps must be left for them. :class:`SigmaSchedule` appends the terminal zero.

    Each segment is either ``"exponential"`` or ``"karras"``. ``rho_high`` and
    ``rho_low`` set the Karras ``rho`` of their segment, 7.0 when left out, and
    may only be given for a Karras segment.
    """

    def __init__(
        self,
        sigma_max: float,
        sigma_min: float,
        num_steps: int,
        sigma_transition: float,
        num_steps_high: int,
        high_schedule_type: str = "exponential",
        low_schedule_type: str = "karras",
        rho_high: float | None = None,
        rho_low: float | None = None,
    ) -> None:
        super().__init__(sigma_max=sigma_max, sigma_min=sigma_min, num_steps=num_steps)
        self.sigma_transition = float(sigma_transition)
        if not self.sigma_min < self.sigma_transition < self.sigma_max:
            raise ValueError("sigma_transition must be strictly between sigma_min and sigma_max.")

        if self.num_steps < 3:
            raise ValueError(f"The piecewise schedule needs num_steps of at least 3; got {self.num_steps}.")
        self.num_steps_high = int(num_steps_high)
        self.num_steps_low = self.num_steps - self.num_steps_high
        if self.num_steps_high < 1 or self.num_steps_low < 2:
            raise ValueError(
                f"num_steps_high must be between 1 and num_steps - 2 ({self.num_steps - 2}); "
                f"got {self.num_steps_high}.",
            )

        self.high_schedule_type = high_schedule_type
        self.low_schedule_type = low_schedule_type
        self.rho_high = self._segment_rho("high", high_schedule_type, rho_high)
        self.rho_low = self._segment_rho("low", low_schedule_type, rho_low)

    @staticmethod
    def _segment_rho(segment: str, schedule_type: str, rho: float | None) -> float | None:
        """Check the type of one segment and return its Karras ``rho``, or None for an exponential segment."""
        if schedule_type == "exponential":
            if rho is not None:
                raise ValueError(f"rho_{segment} only applies to a karras {segment} segment, not an exponential one.")
            return None
        if schedule_type == "karras":
            return 7.0 if rho is None else float(rho)
        raise ValueError(f"Unsupported {segment}_schedule_type: {schedule_type!r}.")

    @staticmethod
    def _build_segment(
        schedule_type: str,
        sigma_start: float,
        sigma_end: float,
        num_points: int,
        rho: float | None,
        device: torch.device | None,
        dtype_compute: torch.dtype,
    ) -> torch.Tensor:
        unit_time = torch.linspace(0.0, 1.0, num_points, device=device, dtype=dtype_compute)
        if schedule_type == "exponential":
            return exponential_sigma_from_unit_time(unit_time, sigma_max=sigma_start, sigma_min=sigma_end)
        return karras_sigma_from_unit_time(unit_time, sigma_max=sigma_start, sigma_min=sigma_end, rho=rho)

    def _build_schedule(
        self,
        device: torch.device = None,
        dtype_compute: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        high = self._build_segment(
            self.high_schedule_type,
            self.sigma_max,
            self.sigma_transition,
            self.num_steps_high + 1,
            self.rho_high,
            device,
            dtype_compute,
        )
        low = self._build_segment(
            self.low_schedule_type,
            self.sigma_transition,
            self.sigma_min,
            self.num_steps_low,
            self.rho_low,
            device,
            dtype_compute,
        )
        return torch.cat((high, low[1:]))


class TimeSchedule(SamplingSchedule):
    """Base class for time schedules used by vector-field transport samplers."""

    def _validate_schedule(self, values: torch.Tensor) -> None:
        super()._validate_schedule(values)
        if values.numel() != self.num_steps + 1:
            raise ValueError(
                f"Time schedule must contain {self.num_steps + 1} values; got {values.numel()}.",
            )
        if values[0].item() != 0.0 or values[-1].item() != 1.0:
            raise ValueError("Time schedule must start at 0 and end at 1.")
        if not torch.all(values[1:] >= values[:-1]):
            raise ValueError("Time schedule must be monotonically increasing.")


class UnitTimeSchedule(TimeSchedule):
    """Uniform time schedule from 0 to 1."""

    def _build_schedule(
        self,
        device: torch.device = None,
        dtype_compute: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        return torch.linspace(0.0, 1.0, self.num_steps + 1, device=device, dtype=dtype_compute)


class TrainingConditionDistribution(ABC):
    """Base class for one-shot training condition sampling."""

    def sample(
        self,
        shape: dict[str, tuple[int, ...]],
        *,
        device: torch.device,
        dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample one scalar condition per batch and ensemble member."""
        batch_size, ensemble_size = _validate_condition_shape(shape)
        base = self._sample_base(
            batch_size=batch_size,
            ensemble_size=ensemble_size,
            device=device,
            dtype=dtype,
        )
        base = base[:, None, :, None, None]
        return {dataset_name: base for dataset_name in shape}

    @abstractmethod
    def _sample_base(
        self,
        *,
        batch_size: int,
        ensemble_size: int,
        device: torch.device,
        dtype: torch.dtype | None,
    ) -> torch.Tensor:
        pass


class SigmaTrainingDistribution(TrainingConditionDistribution):
    """Base class for EDM training sigma distributions."""

    def __init__(self, sigma_max: float, sigma_min: float) -> None:
        SigmaSchedule._validate_sigma_parameters(sigma_max=sigma_max, sigma_min=sigma_min)
        self.sigma_max = float(sigma_max)
        self.sigma_min = float(sigma_min)

    def _sample_base(
        self,
        *,
        batch_size: int,
        ensemble_size: int,
        device: torch.device,
        dtype: torch.dtype | None,
    ) -> torch.Tensor:
        unit_time = torch.rand((batch_size, ensemble_size), device=device, dtype=dtype)
        return self._sigma_from_unit_time(unit_time)

    @abstractmethod
    def _sigma_from_unit_time(self, unit_time: torch.Tensor) -> torch.Tensor:
        pass


class KarrasSigmaTrainingDistribution(SigmaTrainingDistribution):
    """Continuous Karras sigma distribution used by EDM training."""

    def __init__(self, sigma_max: float, sigma_min: float, rho: float = 7.0) -> None:
        super().__init__(sigma_max=sigma_max, sigma_min=sigma_min)
        self.rho = float(rho)

    def _sigma_from_unit_time(self, unit_time: torch.Tensor) -> torch.Tensor:
        return karras_sigma_from_unit_time(
            unit_time,
            sigma_max=self.sigma_max,
            sigma_min=self.sigma_min,
            rho=self.rho,
        )


class LinearSigmaTrainingDistribution(SigmaTrainingDistribution):
    """Continuous linear sigma distribution."""

    def _sigma_from_unit_time(self, unit_time: torch.Tensor) -> torch.Tensor:
        return self.sigma_max + unit_time * (self.sigma_min - self.sigma_max)


class ExponentialSigmaTrainingDistribution(SigmaTrainingDistribution):
    """Continuous log-linear sigma distribution."""

    def _sigma_from_unit_time(self, unit_time: torch.Tensor) -> torch.Tensor:
        return exponential_sigma_from_unit_time(
            unit_time,
            sigma_max=self.sigma_max,
            sigma_min=self.sigma_min,
        )


class CosineSigmaTrainingDistribution(SigmaTrainingDistribution):
    """Continuous cosine sigma distribution."""

    def _sigma_from_unit_time(self, unit_time: torch.Tensor) -> torch.Tensor:
        return cosine_sigma_from_unit_time(
            unit_time,
            sigma_max=self.sigma_max,
            sigma_min=self.sigma_min,
        )


class LogNormalSigmaTrainingDistribution(TrainingConditionDistribution):
    """Log-normal sigma distribution used by EDM training, with an optional second log-normal component.

    ``ln(sigma)`` is normal with mean ``mean`` and standard deviation ``std`` (``P_mean`` and ``P_std`` of
    Karras et al., 2022). With probability ``mixture_weight``, a draw comes instead from a second component
    with ``mixture_mean`` and ``mixture_std``. It takes no noise range, and its draws are not clipped.
    """

    def __init__(
        self,
        mean: float,
        std: float,
        mixture_weight: float = 0.0,
        mixture_mean: float = 0.0,
        mixture_std: float = 1.0,
    ) -> None:
        if std <= 0.0 or mixture_std <= 0.0:
            raise ValueError("std and mixture_std must be strictly positive.")
        if not 0.0 <= mixture_weight < 1.0:
            raise ValueError("mixture_weight must be in [0, 1).")
        self.mean = float(mean)
        self.std = float(std)
        self.mixture_weight = float(mixture_weight)
        self.mixture_mean = float(mixture_mean)
        self.mixture_std = float(mixture_std)

    def _sample_base(
        self,
        *,
        batch_size: int,
        ensemble_size: int,
        device: torch.device,
        dtype: torch.dtype | None,
    ) -> torch.Tensor:
        shape = (batch_size, ensemble_size)
        log_sigma = torch.normal(self.mean, self.std, size=shape, device=device, dtype=dtype)
        if self.mixture_weight > 0.0:
            log_sigma_mix = torch.normal(self.mixture_mean, self.mixture_std, size=shape, device=device, dtype=dtype)
            log_sigma = torch.where(torch.rand(shape, device=device) < self.mixture_weight, log_sigma_mix, log_sigma)
        return torch.exp(log_sigma)


class UniformTimeTrainingDistribution(TrainingConditionDistribution):
    """Uniform time distribution used by flow-matching training."""

    def _sample_base(
        self,
        *,
        batch_size: int,
        ensemble_size: int,
        device: torch.device,
        dtype: torch.dtype | None,
    ) -> torch.Tensor:
        return torch.rand((batch_size, ensemble_size), device=device, dtype=dtype)


def exponential_sigma_from_unit_time(
    unit_time: torch.Tensor,
    *,
    sigma_max: float,
    sigma_min: float,
) -> torch.Tensor:
    """Map unit time to a log-linear EDM sigma path."""
    log_sigma_max = math.log(sigma_max)
    log_sigma_min = math.log(sigma_min)
    return torch.exp(log_sigma_max + unit_time * (log_sigma_min - log_sigma_max))


def cosine_sigma_from_unit_time(
    unit_time: torch.Tensor,
    *,
    sigma_max: float,
    sigma_min: float,
) -> torch.Tensor:
    """Map unit time to the cosine EDM sigma path.

    The cosine noise schedule of Nichol and Dhariwal (2021), written as a noise level: sigma = tan(angle), with
    the angle running linearly from atan(sigma_max) to atan(sigma_min). Its offset ``s`` cancels out once the
    path is pinned to sigma_max and sigma_min.
    """
    angle_max = math.atan(sigma_max)
    angle_min = math.atan(sigma_min)
    return torch.tan(angle_max + unit_time * (angle_min - angle_max))


def _validate_condition_shape(shape: dict[str, tuple[int, ...]]) -> tuple[int, int]:
    dataset_names = list(shape)
    if not dataset_names:
        raise ValueError("Condition distribution requires at least one dataset shape.")
    ref_shape = shape[dataset_names[0]]
    if len(ref_shape) != 5:
        raise ValueError("Expected 5D tensor shape (batch, time, ensemble, grid, vars) for transport conditions.")
    batch_size = ref_shape[0]
    ensemble_size = ref_shape[2]
    for dataset_name, shape_x in shape.items():
        if len(shape_x) != 5:
            raise ValueError(f"Expected 5D tensor shape for dataset '{dataset_name}'.")
        if shape_x[0] != batch_size or shape_x[2] != ensemble_size:
            raise ValueError("Batch or ensemble dimension mismatch across datasets when sampling conditions.")
    return batch_size, ensemble_size


SIGMA_SCHEDULES = {
    "karras": KarrasSigmaSchedule,
    "linear": LinearSigmaSchedule,
    "cosine": CosineSigmaSchedule,
    "exponential": ExponentialSigmaSchedule,
    "piecewise": PiecewiseSigmaSchedule,
}

TIME_SCHEDULES = {
    "unit_time": UnitTimeSchedule,
}

SIGMA_TRAINING_DISTRIBUTIONS = {
    "karras": KarrasSigmaTrainingDistribution,
    "linear": LinearSigmaTrainingDistribution,
    "cosine": CosineSigmaTrainingDistribution,
    "exponential": ExponentialSigmaTrainingDistribution,
    "log_normal": LogNormalSigmaTrainingDistribution,
}

TIME_TRAINING_DISTRIBUTIONS = {
    "uniform_time": UniformTimeTrainingDistribution,
}
