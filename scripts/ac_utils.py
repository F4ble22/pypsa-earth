# SPDX-FileCopyrightText:  PyPSA-Earth and PyPSA-Eur Authors
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
import pandas as pd


def local_datetime_index(index, timezone="Europe/Berlin"):
    """Convert naive UTC or timezone-aware snapshots to the requested timezone."""
    datetime_index = pd.DatetimeIndex(index)
    if datetime_index.tz is None:
        datetime_index = datetime_index.tz_localize("UTC")
    return datetime_index.tz_convert(timezone)


def local_hours(index, timezone="Europe/Berlin"):
    """Return hour labels in the requested local timezone."""
    return local_datetime_index(index, timezone).hour


def ac_usage_factors(index, ac):
    """Return configured AC usage multipliers aligned to the snapshots."""
    profile = ac.get("usage_profile") or {}
    if not profile.get("enabled", False):
        return pd.Series(1.0, index=index, dtype=float)

    raw_factors = profile.get("hourly_factors", {})
    factors = np.ones(24, dtype=float)
    if isinstance(raw_factors, dict):
        for hour, value in raw_factors.items():
            hour = int(hour)
            if hour < 0 or hour > 23:
                raise ValueError("AC hourly_factors keys must be between 0 and 23.")
            factors[hour] = float(value)
    elif isinstance(raw_factors, (list, tuple)):
        if len(raw_factors) != 24:
            raise ValueError("AC hourly_factors lists must contain 24 values.")
        factors = np.asarray(raw_factors, dtype=float)
    else:
        raise ValueError("AC hourly_factors must be a mapping or a list of 24 values.")

    if not np.isfinite(factors).all() or (factors < 0).any() or factors.sum() <= 0:
        raise ValueError(
            "AC hourly_factors must be finite, non-negative and not all zero."
        )

    hours = np.asarray(
        local_hours(index, ac.get("timezone", "Europe/Berlin")), dtype=int
    )
    return pd.Series(factors[hours], index=index, dtype=float)
