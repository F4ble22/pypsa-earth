# SPDX-FileCopyrightText:  PyPSA-Earth and PyPSA-Eur Authors
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_ac_workflow import (
    build_scenario_config,
    load_base_config,
    network_paths,
    normalize_clusters,
    normalize_shares,
    scenario_label,
    snakemake_command,
    study_paths,
)


class TestRunACWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_config = load_base_config(ROOT, [])
        cls.paths = study_paths(ROOT, "unit")

    def test_baseline_is_first_and_labels_are_stable(self):
        shares = normalize_shares([0.50, 0.19, 0.35], 0.19)
        self.assertEqual(shares, [0.19, 0.35, 0.50])
        self.assertEqual(
            [scenario_label(share, 0.19) for share in shares],
            ["base", "ac35", "ac50"],
        )

    def test_baseline_must_be_included(self):
        with self.assertRaisesRegex(ValueError, "baseline_share"):
            normalize_shares([0.35, 0.50], 0.19)

    def test_non_finite_shares_and_invalid_study_names_raise(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            normalize_shares([0.19, float("nan")], 0.19)
        for name in (".", "..", "a/b", "a\\b", ""):
            with self.subTest(name=name), self.assertRaises(ValueError):
                study_paths(ROOT, name)

    def test_scenario_config_uses_annual_and_dispatch_defaults(self):
        config = build_scenario_config(
            self.base_config,
            0.50,
            self.paths,
            custom_busmap=True,
            solver_threads=8,
        )
        self.assertEqual(config["run"]["name"], "ac-workflow/unit/shared")
        self.assertEqual(config["scenario"]["opts"], ["Co2L-6h"])
        self.assertEqual(config["scenario"]["clusters"], ["min"])
        self.assertEqual(config["snapshots"]["start"], "2013-01-01")
        self.assertEqual(config["load_options"]["ac"]["target_share"], 0.50)
        self.assertTrue(config["enable"]["custom_busmap"])
        self.assertEqual(config["clustering"]["focus_weights"], {"DE": 0.5})
        self.assertEqual(
            config["clustering"]["custom_busmap_path"],
            str(self.paths["busmap"].resolve()),
        )
        self.assertNotIn("custom_busmap_path", config["clustering"]["cluster_network"])
        self.assertEqual(
            config["solving"]["solver_options"]["highs-default"]["threads"], 8
        )
        self.assertEqual(config["ac_workflow"]["dispatch"]["start"], "2013-07-01")

    def test_annual_overrides_cannot_change_workflow_identity(self):
        config = load_base_config(ROOT, [])
        config["ac_workflow"]["annual"]["overrides"] = {
            "scenario": {"clusters": [99]},
            "electricity": {"extendable_carriers": {"Store": ["battery"]}},
            "load_options": {"ac": {"baseline_share": 0.50}},
        }
        scenario = build_scenario_config(config, 0.35, self.paths, False)
        self.assertEqual(scenario["scenario"]["clusters"], ["min"])
        self.assertEqual(scenario["load_options"]["ac"]["baseline_share"], 0.19)
        self.assertEqual(
            scenario["electricity"]["extendable_carriers"]["Store"], ["battery"]
        )

    def test_snakemake_target_is_outside_rerun_triggers(self):
        self.assertEqual(
            snakemake_command("scenario.yaml", 4),
            [
                "snakemake",
                "solve_all_networks",
                "--configfile",
                "scenario.yaml",
                "--cores",
                4,
                "--rerun-triggers",
                "mtime",
                "params",
                "input",
                "code",
            ],
        )

    def test_min_cluster_wildcard_is_preserved(self):
        self.assertEqual(normalize_clusters("min"), "min")
        self.assertEqual(normalize_clusters("20"), 20)
        with self.assertRaisesRegex(ValueError, "positive integer or 'min'"):
            normalize_clusters(0)

        config = build_scenario_config(self.base_config, 0.35, self.paths, False)
        paths = network_paths(ROOT, config)
        self.assertEqual(config["scenario"]["clusters"], ["min"])
        self.assertEqual(paths["hourly"].name, "elec_s_min_ec_2030.nc")
        self.assertEqual(paths["prepared"].name, "elec_s_min_ec_lcopt_Co2L-6h_2030.nc")
        self.assertEqual(paths["busmap"].name, "busmap_elec_s_min.csv")

    def test_network_paths_match_snakemake_outputs(self):
        base_config = load_base_config(ROOT, [])
        base_config["ac_workflow"]["annual"]["clusters"] = 20
        config = build_scenario_config(base_config, 0.35, self.paths, False)
        paths = network_paths(ROOT, config)
        self.assertEqual(paths["hourly"].name, "elec_s_20_ec_2030.nc")
        self.assertEqual(paths["prepared"].name, "elec_s_20_ec_lcopt_Co2L-6h_2030.nc")
        self.assertEqual(paths["solved"].name, paths["prepared"].name)
        self.assertEqual(paths["busmap"].name, "busmap_elec_s_20.csv")
        self.assertIn("ac-workflow/unit/shared", str(paths["solved"]))


if __name__ == "__main__":
    unittest.main()
