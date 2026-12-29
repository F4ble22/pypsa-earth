# SPDX-FileCopyrightText:  PyPSA-Earth and PyPSA-Eur Authors
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "extract_config_snippets",
    ROOT / "doc/assets/scripts/extract_config_snippets.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class TestExtractConfigSnippets(unittest.TestCase):
    def test_top_level_section_wins_over_nested_namesake(self):
        content = (
            "clustering:\n"
            "  aggregation_strategies:\n"
            "    lines:\n"
            "      country: first\n"
            "lines:\n"
            "  s_max_pu: 0.7\n"
            "links:\n"
            "  p_max_pu: 1.0\n"
        )
        section = MODULE.extract_yaml_section(content, "lines")
        self.assertEqual(section, "lines:\n  s_max_pu: 0.7")

    def test_nested_section_keeps_its_indentation(self):
        content = (
            "solving:\n"
            "  solver_options:\n"
            "    highs-default:\n"
            "      threads: 4\n"
            "  solver:\n"
            "    name: highs\n"
        )
        section = MODULE.extract_yaml_section(content, "solver_options")
        self.assertEqual(
            section,
            "  solver_options:\n    highs-default:\n      threads: 4",
        )

    def test_repository_lines_snippet_contains_line_types(self):
        content = (ROOT / "config.default.yaml").read_text()
        section = MODULE.extract_yaml_section(content, "lines")
        self.assertTrue(section.startswith("lines:\n"))
        self.assertIn("ac_types:", section)
        self.assertIn("s_max_pu: 0.7", section)
        self.assertNotIn("country: first", section)

    def test_missing_section_returns_empty_string(self):
        self.assertEqual(MODULE.extract_yaml_section("run: {}\n", "missing"), "")


if __name__ == "__main__":
    unittest.main()
