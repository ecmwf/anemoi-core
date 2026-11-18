# (C) Copyright 2025 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from abc import ABC
from abc import abstractmethod
from typing import Callable
from typing import Optional

import torch
from torch.distributed.distributed_c10d import ProcessGroup

from anemoi.models.distributed.shapes import DatasetShardSizes


def _expand_sigma(sigma: torch.Tensor, y: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A scalar sigma as a (batch, time, ensemble, 1, 1) tensor per dataset of ``y`` (as EDMHeunSampler builds it)."""
    y0 = next(iter(y.values()))
    batch_size, time_size, ensemble_size = y0.shape[0], y0.shape[1], y0.shape[2]
    expanded = sigma.view(1, 1, 1, 1, 1).expand(batch_size, time_size, ensemble_size, 1, 1).to(y0.dtype)
    return {key: expanded for key in y}


def grid_noise_like(
    y: torch.Tensor,
    shard_sizes: Optional[list[int]] = None,
    model_comm_group: Optional[ProcessGroup] = None,
) -> torch.Tensor:
    """Standard normal noise of the shape of ``y`` that does not depend on how the grid is sharded.

    With several GPUs per model ``y`` holds this rank's shard of the grid (dim -2). A ``randn_like`` of the
    shard would give every rank the same pattern (the ranks share their seed). Here the full grid is drawn on
    every rank, which keeps the ranks' generators in step, and this rank's shard is cut from it: the draw is
    the one-GPU draw. Without sharding it is ``torch.randn_like(y)``.
    """
    if shard_sizes is None or model_comm_group is None or model_comm_group.size() <= 1:
        return torch.randn_like(y)
    from anemoi.models.distributed.graph import shard_tensor

    full = torch.randn((*y.shape[:-2], int(sum(shard_sizes)), y.shape[-1]), device=y.device, dtype=y.dtype)
    out = shard_tensor(full, -2, list(shard_sizes), model_comm_group)
    if out.shape != y.shape:
        raise RuntimeError(f"noise shard {tuple(out.shape)} != state shard {tuple(y.shape)}")
    return out

DenoisingFunction = Callable[
    [
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        Optional[ProcessGroup],
        DatasetShardSizes | None,
    ],
    dict[str, torch.Tensor],
]


class NoiseScheduler(ABC):
    """Base class for noise schedulers."""

    def __init__(self, sigma_max: float, sigma_min: float, num_steps: int):
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.num_steps = num_steps

    @abstractmethod
    def get_schedule(
        self,
        device: torch.device = None,
        dtype_compute: torch.dtype = torch.float64,
        **kwargs,
    ) -> torch.Tensor:
        """Generate noise schedule.

        Parameters
        ----------
        device : torch.device
            Device to create tensors on
        dtype_compute : torch.dtype
            Data type for the noise schedule computation
        **kwargs
            Additional scheduler-specific parameters

        Returns
        -------
        torch.Tensor
            Noise schedule with shape (num_steps + 1,)
        """
        pass


def _karras_segment(
    sigma_start: float,
    sigma_end: float,
    num_points: int,
    *,
    rho: float,
    device: torch.device = None,
    dtype_compute: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Return a positive sigma segment including both endpoints."""
    if num_points <= 1:
        return torch.tensor([sigma_start], device=device, dtype=dtype_compute)

    step_indices = torch.arange(num_points, device=device, dtype=dtype_compute)
    return (
        sigma_start ** (1.0 / rho)
        + step_indices / (num_points - 1.0) * (sigma_end ** (1.0 / rho) - sigma_start ** (1.0 / rho))
    ) ** rho


def _exponential_segment(
    sigma_start: float,
    sigma_end: float,
    num_points: int,
    *,
    device: torch.device = None,
    dtype_compute: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Return a positive sigma segment including both endpoints."""
    if num_points <= 1:
        return torch.tensor([sigma_start], device=device, dtype=dtype_compute)

    log_sigmas = torch.linspace(
        torch.log(torch.tensor(sigma_start, device=device, dtype=dtype_compute)),
        torch.log(torch.tensor(sigma_end, device=device, dtype=dtype_compute)),
        num_points,
        device=device,
        dtype=dtype_compute,
    )
    return torch.exp(log_sigmas)


def _build_segment(
    schedule_type: str,
    sigma_start: float,
    sigma_end: float,
    num_points: int,
    *,
    rho: float = 7.0,
    device: torch.device = None,
    dtype_compute: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Build a positive sigma segment for a supported schedule type."""
    if schedule_type == "karras":
        return _karras_segment(
            sigma_start,
            sigma_end,
            num_points,
            rho=rho,
            device=device,
            dtype_compute=dtype_compute,
        )
    if schedule_type == "exponential":
        return _exponential_segment(
            sigma_start,
            sigma_end,
            num_points,
            device=device,
            dtype_compute=dtype_compute,
        )
    raise ValueError(f"Unsupported schedule_type for piecewise segment: {schedule_type}")


class KarrasScheduler(NoiseScheduler):
    """Karras et al. EDM schedule."""

    def __init__(self, sigma_max: float, sigma_min: float, num_steps: int, rho: float = 7.0, **kwargs):
        super().__init__(sigma_max, sigma_min, num_steps)
        self.rho = rho

    def get_schedule(
        self,
        device: torch.device = None,
        dtype_compute: torch.dtype = torch.float64,
        **kwargs,
    ) -> torch.Tensor:
        step_indices = torch.arange(self.num_steps, device=device, dtype=dtype_compute)
        sigmas = (
            self.sigma_max ** (1.0 / self.rho)
            + step_indices
            / (self.num_steps - 1.0)
            * (self.sigma_min ** (1.0 / self.rho) - self.sigma_max ** (1.0 / self.rho))
        ) ** self.rho
        sigmas = torch.cat([torch.as_tensor(sigmas), torch.zeros_like(sigmas[:1])])
        return sigmas


class LinearScheduler(NoiseScheduler):
    """Linear schedule in sigma space."""

    def __init__(self, sigma_max: float, sigma_min: float, num_steps: int, **kwargs):
        super().__init__(sigma_max, sigma_min, num_steps)

    def get_schedule(
        self,
        device: torch.device = None,
        dtype_compute: torch.dtype = torch.float64,
        **kwargs,
    ) -> torch.Tensor:
        sigmas = torch.linspace(self.sigma_max, self.sigma_min, self.num_steps, device=device, dtype=dtype_compute)

        return sigmas


class CosineScheduler(NoiseScheduler):
    """Cosine schedule."""

    def __init__(self, sigma_max: float, sigma_min: float, num_steps: int, s: float = 0.008, **kwargs):
        super().__init__(sigma_max, sigma_min, num_steps)
        self.s = s  # small offset to prevent singularity

    def get_schedule(
        self,
        device: torch.device = None,
        dtype_compute: torch.dtype = torch.float64,
        **kwargs,
    ) -> torch.Tensor:
        t = torch.linspace(0, 1, self.num_steps, device=device, dtype=dtype_compute)
        alpha_bar = torch.cos((t + self.s) / (1 + self.s) * torch.pi / 2) ** 2
        sigmas = torch.sqrt((1 - alpha_bar) / alpha_bar) * self.sigma_max
        sigmas = torch.clamp(sigmas, min=self.sigma_min, max=self.sigma_max)

        return sigmas


class ExponentialScheduler(NoiseScheduler):
    """Exponential schedule (linear in log space)."""

    def __init__(self, sigma_max: float, sigma_min: float, num_steps: int, **kwargs):
        super().__init__(sigma_max, sigma_min, num_steps)

    def get_schedule(
        self,
        device: torch.device = None,
        dtype_compute: torch.dtype = torch.float64,
        **kwargs,
    ) -> torch.Tensor:
        log_sigmas = torch.linspace(
            torch.log(torch.tensor(self.sigma_max, dtype=dtype_compute)),
            torch.log(torch.tensor(self.sigma_min, dtype=dtype_compute)),
            self.num_steps,
            device=device,
            dtype=dtype_compute,
        )
        sigmas = torch.exp(log_sigmas)

        return sigmas


class ExperimentalSamplerScheduler(NoiseScheduler):
    """Piecewise scheduler for aggressive high-sigma collapse and denser low-sigma refinement.

    The schedule is split into two segments:
    - high segment: typically exponential from ``sigma_max`` to ``sigma_transition``
    - low segment: typically Karras/EDM from ``sigma_transition`` to ``sigma_min``, then terminal zero

    This is exposed through the noise-scheduler registry under ``experimental_sampler`` to match
    the existing inference config plumbing, even though it is semantically a scheduler.
    """

    def __init__(
        self,
        sigma_max: float,
        sigma_min: float,
        num_steps: int,
        sigma_transition: float = 10.0,
        high_schedule_type: str = "exponential",
        low_schedule_type: str = "karras",
        num_steps_high: int | None = None,
        num_steps_low: int | None = None,
        rho: float = 7.0,
        rho_high: float | None = None,
        rho_low: float | None = None,
        **kwargs,
    ):
        super().__init__(sigma_max, sigma_min, num_steps)

        if sigma_transition <= sigma_min:
            raise ValueError(f"sigma_transition must be greater than sigma_min, got {sigma_transition} <= {sigma_min}")
        if sigma_transition >= sigma_max:
            raise ValueError(f"sigma_transition must be smaller than sigma_max, got {sigma_transition} >= {sigma_max}")

        default_low = num_steps // 2
        default_high = num_steps - default_low
        self.num_steps_high = default_high if num_steps_high is None else num_steps_high
        self.num_steps_low = default_low if num_steps_low is None else num_steps_low

        if self.num_steps_high < 1 or self.num_steps_low < 1:
            raise ValueError(
                f"num_steps_high and num_steps_low must both be >= 1, got {self.num_steps_high}, {self.num_steps_low}"
            )
        if self.num_steps_high + self.num_steps_low != num_steps:
            raise ValueError(
                "num_steps_high + num_steps_low must equal num_steps, got "
                f"{self.num_steps_high} + {self.num_steps_low} != {num_steps}"
            )

        self.sigma_transition = sigma_transition
        self.high_schedule_type = high_schedule_type
        self.low_schedule_type = low_schedule_type
        self.rho_high = rho if rho_high is None else rho_high
        self.rho_low = rho if rho_low is None else rho_low

    def get_schedule(
        self,
        device: torch.device = None,
        dtype_compute: torch.dtype = torch.float64,
        **kwargs,
    ) -> torch.Tensor:
        high = _build_segment(
            self.high_schedule_type,
            self.sigma_max,
            self.sigma_transition,
            self.num_steps_high + 1,
            rho=self.rho_high,
            device=device,
            dtype_compute=dtype_compute,
        )
        low = _build_segment(
            self.low_schedule_type,
            self.sigma_transition,
            self.sigma_min,
            self.num_steps_low,
            rho=self.rho_low,
            device=device,
            dtype_compute=dtype_compute,
        )
        sigmas = torch.cat([high, low[1:], torch.zeros(1, device=device, dtype=dtype_compute)])
        return sigmas


class DiffusionSampler(ABC):
    """Base class for diffusion samplers."""

    @abstractmethod
    def sample(
        self,
        x: dict[str, torch.Tensor],
        y: dict[str, torch.Tensor],
        sigmas: torch.Tensor,
        denoising_fn: DenoisingFunction,
        model_comm_group: Optional[ProcessGroup] = None,
        grid_shard_sizes: DatasetShardSizes | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Perform diffusion sampling.

        Parameters
        ----------
        x : dict[str, torch.Tensor]
            Input conditioning data with shape (batch, time, ensemble, grid, vars)
        y : dict[str, torch.Tensor]
            Initial noise tensor with shape (batch, time, ensemble, grid, vars)
        sigmas : torch.Tensor
            Noise schedule with shape (num_steps + 1,)
        denoising_fn : Callable
            Function that performs denoising
        model_comm_group : Optional[ProcessGroup]
            Process group for distributed training
        grid_shard_sizes : DatasetShardSizes, optional
            Per-dataset shard sizes for the grid dimension. ``None`` means the
            corresponding dataset is replicated, not sharded.
        **kwargs
            Additional sampler-specific parameters

        Returns
        -------
        dict[str, torch.Tensor]
            Sampled output with shape (batch, time, ensemble, grid, vars)
        """
        pass


class EDMHeunSampler(DiffusionSampler):
    """EDM Heun sampler with stochastic churn following Karras et al."""

    def __init__(
        self,
        S_churn: float = 0.0,
        S_min: float = 0.0,
        S_max: float = float("inf"),
        S_noise: float = 1.0,
        dtype: torch.dtype = torch.float64,
        eps_prec: float = 1e-10,
        **kwargs,
    ):
        self.S_churn = S_churn
        self.S_min = S_min
        self.S_max = S_max
        self.S_noise = S_noise
        self.dtype = dtype
        self.eps_prec = eps_prec

    def sample(
        self,
        x: dict[str, torch.Tensor],
        y: dict[str, torch.Tensor],
        sigmas: torch.Tensor,
        denoising_fn: DenoisingFunction,
        model_comm_group: Optional[ProcessGroup] = None,
        grid_shard_sizes: DatasetShardSizes | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        # Override instance defaults with any kwargs
        S_churn = kwargs.get("S_churn", self.S_churn)
        S_min = kwargs.get("S_min", self.S_min)
        S_max = kwargs.get("S_max", self.S_max)
        S_noise = kwargs.get("S_noise", self.S_noise)
        dtype = kwargs.get("dtype", self.dtype)
        eps_prec = kwargs.get("eps_prec", self.eps_prec)

        y_shape = next(iter(y.values())).shape
        batch_size, time_size, ensemble_size = y_shape[0], y_shape[1], y_shape[2]
        num_steps = len(sigmas) - 1

        # Use explicit dtype for conversions
        x_dtype = dtype

        # Heun sampling loop
        for i in range(num_steps):
            sigma_i = sigmas[i]
            sigma_next = sigmas[i + 1]

            apply_churn = S_min <= sigma_i <= S_max and S_churn > 0.0
            if apply_churn:
                gamma = min(S_churn / num_steps, torch.sqrt(torch.tensor(2.0, dtype=sigma_i.dtype)) - 1)
                sigma_effective = sigma_i + gamma * sigma_i

                for dataset_name in y:
                    sizes = None if grid_shard_sizes is None else grid_shard_sizes.get(dataset_name)
                    epsilon = grid_noise_like(y[dataset_name], sizes, model_comm_group) * S_noise
                    y[dataset_name] = y[dataset_name] + torch.sqrt(sigma_effective**2 - sigma_i**2) * epsilon
            else:
                sigma_effective = sigma_i

            for dataset_name in y:
                y[dataset_name] = y[dataset_name].to(x_dtype)

            # Wrap sigma as dict matching y's keys for denoising function
            sigma_expanded = (
                sigma_effective.view(1, 1, 1, 1, 1).expand(batch_size, time_size, ensemble_size, 1, 1).to(dtype)
            )
            sigma_dict = {key: sigma_expanded for key in y.keys()}

            D1 = denoising_fn(
                x,
                y,
                sigma_dict,
                model_comm_group,
                grid_shard_sizes,
            )

            for dataset_name in D1:
                D1[dataset_name] = D1[dataset_name].to(dtype)

            d, y_next = {}, {}
            for dataset_name in y:
                d[dataset_name] = (y[dataset_name] - D1[dataset_name]) / (sigma_effective + eps_prec)
                y_next[dataset_name] = y[dataset_name] + (sigma_next - sigma_effective) * d[dataset_name]
                y_next[dataset_name] = y_next[dataset_name].to(x_dtype)

            if sigma_next > eps_prec:
                sigma_next_expanded = (
                    sigma_next.view(1, 1, 1, 1, 1).expand(batch_size, time_size, ensemble_size, 1, 1).to(dtype)
                )
                sigma_next_dict = {key: sigma_next_expanded for key in y.keys()}

                D2 = denoising_fn(
                    x,
                    y_next,
                    sigma_next_dict,
                    model_comm_group,
                    grid_shard_sizes,
                )

                for dataset_name in D2:
                    D2[dataset_name] = D2[dataset_name].to(dtype)

                for dataset_name in y:
                    d_prime = (y_next[dataset_name] - D2[dataset_name]) / (sigma_next + eps_prec)
                    y[dataset_name] = y[dataset_name] + (sigma_next - sigma_effective) * (d[dataset_name] + d_prime) / 2
            else:
                y = y_next

        return y


class DPMpp2MSampler(DiffusionSampler):
    """DPM++ 2M sampler (DPM-Solver++ with 2nd order multistep)."""

    def __init__(self, dtype: torch.dtype = torch.float64, **kwargs):
        self.dtype = dtype
        pass  # No parameters needed for DPM++ 2M

    def sample(
        self,
        x: dict[str, torch.Tensor],
        y: dict[str, torch.Tensor],
        sigmas: torch.Tensor,
        denoising_fn: DenoisingFunction,
        model_comm_group: Optional[ProcessGroup] = None,
        grid_shard_sizes: DatasetShardSizes | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        dtype = kwargs.get("dtype", self.dtype)

        # DPM++ sampler converts to provided dtype
        for dataset_name in y:
            y[dataset_name] = y[dataset_name].to(dtype)
        sigmas = sigmas.to(dtype)

        y_shape = next(iter(y.values())).shape
        batch_size, time_size, ensemble_size = y_shape[0], y_shape[1], y_shape[2]
        num_steps = len(sigmas) - 1

        # Storage for previous denoised predictions
        old_denoised = None

        # DPM++ 2M sampling loop
        for i in range(num_steps):
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1]

            sigma_expanded = _expand_sigma(sigma, y)
            denoised = denoising_fn(x, y, sigma_expanded, model_comm_group, grid_shard_sizes)
            denoised_solver = {dataset_name: den.to(dtype) for dataset_name, den in denoised.items()}

            if sigma_next == 0:
                y = denoised
                break

            t = -torch.log(sigma + 1e-10)
            t_next = -torch.log(sigma_next + 1e-10) if sigma_next > 0 else float("inf")
            h = t_next - t

            if old_denoised is None:
                x0 = denoised
                for dataset_name in y:
                    y[dataset_name] = (sigma_next / sigma) * y[dataset_name] - (torch.exp(-h) - 1) * x0[dataset_name]
            else:
                # Second order multistep
                h_last = -torch.log(sigmas[i - 1] + 1e-10) - t if i > 0 else h
                r = h_last / h

                x0 = denoised
                x0_last = old_denoised

                coeff1 = 1 + 1 / (2 * r)
                coeff2 = -1 / (2 * r)

                for dataset_name in y:
                    D = coeff1 * x0[dataset_name] + coeff2 * x0_last[dataset_name]
                    y[dataset_name] = (sigma_next / sigma) * y[dataset_name] - (torch.exp(-h) - 1) * D

            old_denoised = denoised

        return y


# Registry mappings for string-based selection
NOISE_SCHEDULERS = {
    "karras": KarrasScheduler,
    "linear": LinearScheduler,
    "cosine": CosineScheduler,
    "exponential": ExponentialScheduler,
    "experimental_sampler": ExperimentalSamplerScheduler,
    "experimental_piecewise": ExperimentalSamplerScheduler,
}

DIFFUSION_SAMPLERS = {
    "heun": EDMHeunSampler,
    "dpmpp_2m": DPMpp2MSampler,
}
