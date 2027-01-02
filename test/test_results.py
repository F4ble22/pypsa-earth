# SPDX-FileCopyrightText:  PyPSA-Earth and PyPSA-Eur Authors
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import sys
import unittest
from pathlib import Path

import pandas as pd
import pypsa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from Own_scripts.results import (
    daily_profile,
    grid_analysis,
    price_metrics,
    renewable_analysis,
)


class TestResults(unittest.TestCase):
    def test_price_metrics_use_berlin_summer_time(self):
        index = pd.date_range("2013-07-01", periods=24, freq="h")
        prices = pd.DataFrame(10.0, index=index, columns=["price_eur_mwh"])
        prices.loc["2013-07-01 09:00", "price_eur_mwh"] = -5.0
        prices.loc["2013-07-01 17:00", "price_eur_mwh"] = 100.0
        hours = pd.Series(1.0, index=index)

        metrics = price_metrics(prices, hours, "Europe/Berlin")

        self.assertEqual(metrics["negative_midday_hours"], 1.0)
        self.assertEqual(metrics["evening_peak_hour"], 19)
        self.assertEqual(metrics["evening_peak_max_eur_mwh"], 100.0)
        profile = daily_profile(prices["price_eur_mwh"].iloc[:3], "Europe/Berlin")
        self.assertEqual(list(profile.index), [2, 3, 4])

    def test_grid_analysis_uses_optimal_capacity_and_weightings(self):
        network = pypsa.Network()
        network.set_snapshots(pd.date_range("2013-07-01", periods=2, freq="h"))
        network.add("Bus", ["b0", "b1"], v_nom=380, country="DE")
        network.add("Carrier", "AC")
        network.add(
            "Line",
            "line",
            bus0="b0",
            bus1="b1",
            carrier="AC",
            x=0.1,
            r=0.01,
            s_nom=100.0,
            s_nom_opt=120.0,
            s_max_pu=1.0,
        )
        network.lines_t.p0 = pd.DataFrame(
            {"line": [50.0, 120.0]}, index=network.snapshots
        )
        hours = pd.Series(1.0, index=network.snapshots)

        metrics, per_line = grid_analysis(network, pd.Index(["b0"]), hours)

        self.assertEqual(metrics["grid_expansion_mw"], 20.0)
        self.assertEqual(metrics["grid_hours_above_90pct"], 1.0)
        self.assertAlmostEqual(metrics["grid_max_line_loading_pct"], 100.0)
        self.assertAlmostEqual(per_line.at["line", "max_loading_pct"], 100.0)

    def test_renewable_analysis_computes_curtailment_and_residual_load(self):
        network = pypsa.Network()
        network.set_snapshots(pd.date_range("2013-07-01", periods=2, freq="h"))
        network.add("Bus", "b0", v_nom=380, country="DE")
        network.add("Carrier", "solar")
        network.add(
            "Generator",
            "pv",
            bus="b0",
            carrier="solar",
            p_nom=100.0,
            p_nom_opt=100.0,
        )
        network.generators_t.p_max_pu = pd.DataFrame(
            {"pv": 0.8}, index=network.snapshots
        )
        network.generators_t.p = pd.DataFrame({"pv": 50.0}, index=network.snapshots)
        hours = pd.Series(1.0, index=network.snapshots)
        load = pd.Series(100.0, index=network.snapshots, name="load_mw")

        metrics, residual, curtailment = renewable_analysis(
            network, pd.Index(["b0"]), hours, load
        )

        self.assertAlmostEqual(metrics["de_renewable_curtailment_pct"], 37.5)
        self.assertEqual(metrics["de_residual_peak_mw"], 50.0)
        self.assertEqual(residual.iloc[0], 50.0)
        self.assertEqual(curtailment.loc["solar"], 60.0)


if __name__ == "__main__":
    unittest.main()
