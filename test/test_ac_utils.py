# SPDX-FileCopyrightText:  PyPSA-Earth and PyPSA-Eur Authors
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from ac_utils import ac_usage_factors, local_hours


class TestACUtils(unittest.TestCase):
    def test_naive_snapshots_are_interpreted_as_utc(self):
        index = pd.to_datetime(["2013-07-01 00:00", "2013-01-01 00:00"])
        self.assertEqual(list(local_hours(index)), [2, 1])

    def test_aware_snapshots_are_converted_to_berlin(self):
        index = pd.DatetimeIndex(["2013-07-01 00:00"], tz="UTC")
        self.assertEqual(list(local_hours(index)), [2])

    def test_disabled_usage_profile_is_neutral(self):
        index = pd.date_range("2013-07-01", periods=3, freq="h")
        factors = ac_usage_factors(index, {"usage_profile": {"enabled": False}})
        np.testing.assert_array_equal(factors.values, np.ones(3))

    def test_usage_profile_uses_local_hours_and_defaults_to_one(self):
        index = pd.date_range("2013-07-01", periods=3, freq="h")
        factors = ac_usage_factors(
            index,
            {
                "timezone": "Europe/Berlin",
                "usage_profile": {
                    "enabled": True,
                    "hourly_factors": {2: 0.5, 4: 2.0},
                },
            },
        )
        np.testing.assert_array_equal(factors.values, [0.5, 1.0, 2.0])

    def test_invalid_usage_profiles_raise(self):
        index = pd.date_range("2013-07-01", periods=3, freq="h")
        invalid_profiles = [
            {"enabled": True, "hourly_factors": [1.0]},
            {"enabled": True, "hourly_factors": {24: 1.0}},
            {"enabled": True, "hourly_factors": {2: -1.0}},
            {"enabled": True, "hourly_factors": {hour: 0.0 for hour in range(24)}},
        ]
        for profile in invalid_profiles:
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                ac_usage_factors(index, {"usage_profile": profile})


if __name__ == "__main__":
    unittest.main()
