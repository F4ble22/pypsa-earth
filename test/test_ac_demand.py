# SPDX-FileCopyrightText:  PyPSA-Earth and PyPSA-Eur Authors
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import importlib
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import xarray as xr
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
build_demand_profiles = importlib.import_module("build_demand_profiles")


class TestACDemand(unittest.TestCase):
    def setUp(self):
        self.index = pd.date_range("2013-06-01", periods=3, freq="h")
        self.bus_i = pd.Index(["DE1", "DE2", "FR1"])
        self.demand = pd.DataFrame(100.0, index=self.index, columns=self.bus_i)
        self.n = SimpleNamespace(
            buses=pd.DataFrame(
                {"x": [0.0, 1.0, 2.0], "y": [0.0, 0.0, 0.0]},
                index=self.bus_i,
            )
        )
        self.regions = pd.DataFrame({"country": ["DE", "DE", "FR"]}, index=self.bus_i)
        self.population = pd.Series([60_000.0, 40_000.0, 1_000_000.0], index=self.bus_i)
        self.ac = {
            "countries": ["DE"],
            "cutout": "unused.nc",
            "t_set": 24.0,
            "target_share": 0.35,
            "baseline_share": 0.19,
            "peak_gw_per_pp": 0.809,
        }

    def run_ac(self, ac, temperatures):
        dataset = xr.Dataset(
            {
                "temperature": (
                    ("time", "y", "x"),
                    np.asarray(temperatures, dtype=float)[:, None, :],
                )
            },
            coords={
                "time": self.index,
                "y": [0.0],
                "x": [0.0, 1.0, 2.0],
            },
        )

        def population(regions, shapes):
            return self.population.reindex(regions.index)

        with (
            patch.object(
                build_demand_profiles.xr, "open_dataset", return_value=dataset
            ),
            patch.object(
                build_demand_profiles, "bus_population", side_effect=population
            ),
        ):
            return build_demand_profiles.add_ac_demand(
                self.demand, self.n, self.regions, None, ac
            )

    def test_calibrated_demand_is_limited_to_germany(self):
        result = self.run_ac(
            self.ac,
            [
                [24.0, 24.0, 40.0],
                [26.0, 28.0, 40.0],
                [30.0, 26.0, 40.0],
            ],
        )
        delta = result - self.demand
        expected_total = pd.Series(
            [0.0, 12_944.0 * 2.8 / 4.4, 12_944.0], index=self.index
        )

        self.assertEqual(list(result.columns), list(self.bus_i))
        pd.testing.assert_series_equal(
            delta["FR1"], pd.Series(0.0, index=self.index, name="FR1")
        )
        pd.testing.assert_series_equal(
            delta[["DE1", "DE2"]].sum(axis=1),
            expected_total,
            check_names=False,
        )
        pd.testing.assert_series_equal(
            delta["DE1"], expected_total * 0.6, check_names=False
        )
        pd.testing.assert_series_equal(
            delta["DE2"], expected_total * 0.4, check_names=False
        )
        self.assertFalse(result.isna().any().any())

    def test_physical_demand_is_limited_to_germany(self):
        ac = {key: value for key, value in self.ac.items() if key != "peak_gw_per_pp"}
        ac.update({"persons_per_hh": 2.0, "p_device": 1.5})
        result = self.run_ac(
            ac,
            [
                [24.0, 24.0, 40.0],
                [26.0, 28.0, 40.0],
                [30.0, 26.0, 40.0],
            ],
        )
        expected = pd.DataFrame(
            {
                "DE1": [0.0, 2.4, 7.2],
                "DE2": [0.0, 4.8, 2.4],
                "FR1": [0.0, 0.0, 0.0],
            },
            index=self.index,
        )

        pd.testing.assert_frame_equal(result - self.demand, expected)

    def test_usage_profile_preserves_calibrated_peak(self):
        ac = self.ac | {
            "timezone": "Europe/Berlin",
            "usage_profile": {
                "enabled": True,
                "hourly_factors": {2: 0.5, 3: 1.0, 4: 2.0},
            },
        }
        result = self.run_ac(
            ac,
            [
                [30.0, 30.0, 40.0],
                [30.0, 30.0, 40.0],
                [30.0, 30.0, 40.0],
            ],
        )
        delta = result - self.demand
        expected_total = 12_944.0 * pd.Series([0.25, 0.5, 1.0], index=self.index)
        pd.testing.assert_series_equal(
            delta[["DE1", "DE2"]].sum(axis=1),
            expected_total,
            check_names=False,
        )
        self.assertEqual(delta["FR1"].sum(), 0.0)
        self.assertAlmostEqual(delta[["DE1", "DE2"]].sum(axis=1).max(), 12_944.0)

    def test_no_cooling_demand_produces_zero_additional_load(self):
        result = self.run_ac(
            self.ac,
            [
                [24.0, 24.0, 24.0],
                [24.0, 24.0, 24.0],
                [24.0, 24.0, 24.0],
            ],
        )

        pd.testing.assert_frame_equal(result, self.demand)

    def test_missing_ac_buses_raise_an_error(self):
        ac = self.ac | {"countries": ["AT"]}

        with self.assertRaisesRegex(ValueError, "No buses found"):
            build_demand_profiles.add_ac_demand(
                self.demand, self.n, self.regions, None, ac
            )

    def test_default_config_contains_complete_german_ac_settings(self):
        with (ROOT / "config.default.yaml").open() as stream:
            config = yaml.safe_load(stream)

        ac = config["load_options"]["ac"]
        self.assertEqual(ac["countries"], ["DE"])
        self.assertEqual(ac["cutout"], "cutouts/cutout-2013-era5.nc")
        self.assertEqual(ac["t_set"], 297.15)
        self.assertEqual(config["scenario"]["opts"], ["Co2L-6h"])
        self.assertEqual(config["ac_workflow"]["shares"], [0.19, 0.35, 0.50])
        self.assertEqual(config["ac_workflow"]["optional_shares"], [0.40, 0.45])


if __name__ == "__main__":
    unittest.main()
