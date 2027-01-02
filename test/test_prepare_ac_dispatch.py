# SPDX-FileCopyrightText:  PyPSA-Earth and PyPSA-Eur Authors
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pypsa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import solve_network as solve_network_module
from prepare_ac_dispatch import (
    copy_hourly_time_series,
    fix_optimal_capacities,
    prepare_dispatch_network,
    scale_temporal_global_constraints,
    slice_snapshots,
    solve_dispatch_network,
)


def make_network(freq="h", periods=48):
    network = pypsa.Network()
    network.set_snapshots(pd.date_range("2013-01-01", periods=periods, freq=freq))
    network.add("Bus", ["b0", "b1"], v_nom=380, country="DE")
    network.add("Carrier", "AC")
    network.add(
        "Load",
        "load",
        bus="b0",
        p_set=pd.Series(range(periods), index=network.snapshots, dtype=float),
    )
    network.add(
        "Generator",
        "gen",
        bus="b0",
        carrier="AC",
        p_nom=100.0,
        p_nom_extendable=True,
        p_max_pu=pd.Series(range(periods), index=network.snapshots, dtype=float),
    )
    network.add(
        "Line",
        "line",
        bus0="b0",
        bus1="b1",
        x=0.1,
        r=0.01,
        s_nom=100.0,
        s_nom_extendable=True,
    )
    network.add(
        "Store",
        "store",
        bus="b1",
        e_nom=100.0,
        e_nom_extendable=True,
    )
    network.add("GlobalConstraint", "CO2Limit", constant=8760.0, sense="<=")
    return network


class TestPrepareACDispatch(unittest.TestCase):
    def test_hourly_profiles_capacities_and_period_are_prepared(self):
        hourly = make_network()
        prepared = make_network(freq="6h", periods=8)
        solved = prepared.copy()
        solved.generators["p_nom_opt"] = 150.0
        solved.lines["s_nom_opt"] = 180.0
        solved.stores["e_nom_opt"] = 200.0

        prepared = copy_hourly_time_series(prepared, hourly)
        prepared = fix_optimal_capacities(prepared, solved)
        annual_hours = float(prepared.snapshot_weightings.objective.sum())
        prepared = slice_snapshots(
            prepared, "2013-01-02", "2013-01-03", inclusive="left"
        )
        dispatch_hours = float(prepared.snapshot_weightings.objective.sum())
        prepared = scale_temporal_global_constraints(
            prepared, annual_hours, dispatch_hours
        )

        self.assertEqual(len(prepared.snapshots), 24)
        self.assertEqual(prepared.loads_t.p_set.iloc[0, 0], 24.0)
        self.assertEqual(prepared.generators.at["gen", "p_nom"], 150.0)
        self.assertEqual(prepared.lines.at["line", "s_nom"], 180.0)
        self.assertEqual(prepared.stores.at["store", "e_nom"], 200.0)
        self.assertFalse(prepared.generators.at["gen", "p_nom_extendable"])
        self.assertFalse(prepared.lines.at["line", "s_nom_extendable"])
        self.assertFalse(prepared.stores.at["store", "e_nom_extendable"])
        self.assertEqual(prepared.generators.at["gen", "p_nom_min"], 150.0)
        self.assertEqual(prepared.generators.at["gen", "p_nom_max"], 150.0)
        self.assertEqual(prepared.global_constraints.at["CO2Limit", "constant"], 4380.0)

    def test_static_annual_components_do_not_require_hourly_counterparts(self):
        hourly = make_network()
        prepared = make_network(freq="6h", periods=8)
        prepared.add("Carrier", ["H2 electrolysis", "H2 fuel cell"])
        prepared.add("GlobalConstraint", "GasLimit", constant=100.0, sense="<=")

        prepared = copy_hourly_time_series(prepared, hourly)

        self.assertIn("H2 electrolysis", prepared.carriers.index)
        self.assertIn("H2 fuel cell", prepared.carriers.index)
        self.assertIn("GasLimit", prepared.global_constraints.index)
        self.assertTrue(prepared.snapshots.equals(hourly.snapshots))
        self.assertEqual(
            prepared.loads_t.p_set.iloc[0, 0], hourly.loads_t.p_set.iloc[0, 0]
        )

    def test_missing_dynamic_profiles_still_raise(self):
        hourly = make_network()
        prepared = make_network(freq="6h", periods=8)
        prepared.add(
            "Generator",
            "new_gen",
            bus="b0",
            carrier="AC",
            p_nom=50.0,
            p_max_pu=pd.Series(0.5, index=prepared.snapshots),
        )

        with self.assertRaisesRegex(ValueError, "new_gen"):
            copy_hourly_time_series(prepared, hourly)

    def test_netcdf_roundtrip(self):
        hourly = make_network()
        prepared = make_network(freq="6h", periods=8)
        prepared.add("Carrier", ["H2 electrolysis", "H2 fuel cell"])
        prepared.add("GlobalConstraint", "GasLimit", constant=100.0, sense="<=")
        solved = prepared.copy()
        solved.generators["p_nom_opt"] = 150.0
        solved.lines["s_nom_opt"] = 180.0
        solved.stores["e_nom_opt"] = 200.0

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            paths = {
                "hourly": directory / "hourly.nc",
                "prepared": directory / "prepared.nc",
                "solved": directory / "solved.nc",
            }
            hourly.export_to_netcdf(str(paths["hourly"]))
            prepared.export_to_netcdf(str(paths["prepared"]))
            solved.export_to_netcdf(str(paths["solved"]))
            network = prepare_dispatch_network(
                paths["prepared"],
                paths["hourly"],
                paths["solved"],
                "2013-01-02",
                "2013-01-03",
            )

        self.assertEqual(len(network.snapshots), 24)
        self.assertEqual(network.generators.at["gen", "p_nom"], 150.0)
        self.assertTrue(network.meta["ac_dispatch"]["capacities_fixed"])
        self.assertEqual(network.meta["ac_dispatch"]["dispatch_hours"], 24.0)
        self.assertIn("H2 electrolysis", network.carriers.index)
        self.assertIn("H2 fuel cell", network.carriers.index)
        self.assertIn("GasLimit", network.global_constraints.index)

    def test_min_cluster_wildcard_uses_standard_land_use_constraint(self):
        for clusters, move_only_expected in (("min", False), ("20m", True)):
            with self.subTest(clusters=clusters):
                snakemake = SimpleNamespace(
                    wildcards=SimpleNamespace(clusters=clusters)
                )
                with (
                    patch.object(
                        solve_network_module, "snakemake", snakemake, create=True
                    ),
                    patch.object(
                        solve_network_module, "_add_land_use_constraint"
                    ) as standard,
                    patch.object(
                        solve_network_module, "_add_land_use_constraint_m"
                    ) as move_only,
                ):
                    network = object()
                    solve_network_module.add_land_use_constraint(network)
                    self.assertEqual(move_only.called, move_only_expected)
                    self.assertEqual(standard.called, not move_only_expected)

    @unittest.skipUnless(importlib.util.find_spec("highspy"), "HiGHS is not installed")
    def test_small_highs_dispatch(self):
        network = pypsa.Network()
        network.set_snapshots(pd.date_range("2013-07-01", periods=4, freq="h"))
        network.add("Bus", "b0", v_nom=380, country="DE")
        network.add("Carrier", "AC")
        network.add(
            "Load",
            "load",
            bus="b0",
            p_set=pd.Series(50.0, index=network.snapshots),
        )
        network.add(
            "Generator",
            "gen",
            bus="b0",
            carrier="AC",
            p_nom=100.0,
            p_nom_extendable=False,
            p_max_pu=pd.Series(0.8, index=network.snapshots),
            marginal_cost=10.0,
        )
        network.meta = {"ac_dispatch": {}}
        config = {
            "foresight": "overnight",
            "solving": {
                "options": {
                    "load_shedding": False,
                    "noisy_costs": False,
                    "clip_p_max_pu": 0.01,
                    "skip_iterations": True,
                },
                "solver": {"name": "highs", "options": ""},
                "solver_options": {"": {}},
            },
            "electricity": {"operational_reserve": {"activate": False}},
            "policy_config": {
                "hydrogen": {
                    "additionality": False,
                    "is_reference": False,
                    "temporal_matching": "no_temporal_matching",
                }
            },
            "sector": {
                "hydrogen": {
                    "network": False,
                    "network_limit": 0,
                    "set_color_shares": False,
                }
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            network = solve_dispatch_network(
                network, config, Path(directory) / "solver.log"
            )

        self.assertEqual(network.solve_status, "ok")
        self.assertEqual(network.solve_condition, "optimal")
        self.assertAlmostEqual(network.generators_t.p.sum().sum(), 200.0)
        self.assertAlmostEqual(network.buses_t.marginal_price.iloc[0, 0], 10.0)
        self.assertEqual(network.meta["ac_dispatch"]["solve_status"], "ok")


if __name__ == "__main__":
    unittest.main()
