# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Date-dependent forcings computed on the device, for rollout steps whose data is not loaded.

The formulas are those of the earthkit-data ``forcings`` source, which anemoi-inference uses for
computed forcings (``earthkit/data/sources/forcings.py``): julian day and local time as there,
insolation through the same ``earthkit.data.utils.meteo.cos_solar_zenith_angle``.
Latitude and longitude come from the ``cos/sin_latitude`` and ``cos/sin_longitude`` forcings
of the input state, so grid sharding and node order match the batch.
"""

from __future__ import annotations

import datetime
import math

import torch
from earthkit.data.utils.meteo import cos_solar_zenith_angle

COMPUTED_FORCINGS = ("cos_julian_day", "sin_julian_day", "cos_local_time", "sin_local_time", "insolation")
LATLON_FORCINGS = ("cos_latitude", "sin_latitude", "cos_longitude", "sin_longitude")

#: Largest absolute difference allowed between a computed forcing and the loaded value at the
#: initial date (checked on every sample).
COMPUTED_FORCING_TOLERANCE = 1e-5  # measured: <= 1.2e-7 against the ERA5 n320 zarr, 40 dates 1979-2024


def _julian_day(date: datetime.datetime) -> float:
    delta = date - datetime.datetime(date.year, 1, 1)
    return delta.days + delta.seconds / 86400.0


def _hours_since_midnight(date: datetime.datetime) -> float:
    delta = date - datetime.datetime(date.year, date.month, date.day)
    return (delta.days + delta.seconds / 86400.0) * 24


def compute_forcing(
    name: str,
    date: datetime.datetime,
    latlon: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Compute one date-dependent forcing at ``date`` (naive datetime, UTC).

    ``latlon`` maps the names in ``LATLON_FORCINGS`` to tensors of equal shape (any shape).
    The result has that shape and dtype.
    """
    ref = latlon["cos_latitude"]
    if name in ("cos_julian_day", "sin_julian_day"):
        radians = _julian_day(date) / 365.25 * math.pi * 2
        value = math.cos(radians) if name == "cos_julian_day" else math.sin(radians)
        return torch.full_like(ref, value)

    lon = torch.rad2deg(torch.atan2(latlon["sin_longitude"].double(), latlon["cos_longitude"].double()))
    if name in ("cos_local_time", "sin_local_time"):
        local_time = (lon / 360.0 * 24.0 + _hours_since_midnight(date)) % 24
        radians = local_time / 24 * math.pi * 2
        out = torch.cos(radians) if name == "cos_local_time" else torch.sin(radians)
        return out.to(ref.dtype)

    if name == "insolation":
        lat = torch.rad2deg(torch.atan2(latlon["sin_latitude"].double(), latlon["cos_latitude"].double()))
        return cos_solar_zenith_angle(date, lat, lon).to(ref.dtype)

    msg = f"Cannot compute forcing '{name}'. Computed forcings: {COMPUTED_FORCINGS}."
    raise ValueError(msg)


def init_time_to_datetime(seconds: int) -> datetime.datetime:
    """Convert ``INIT_TIME_KEY`` seconds since 1970-01-01 UTC to a naive UTC datetime."""
    return datetime.datetime(1970, 1, 1) + datetime.timedelta(seconds=int(seconds))
