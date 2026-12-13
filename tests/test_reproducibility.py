"""Safety and corruption checks for reproduction tooling; no model execution."""

import importlib.util
import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from src import config
from src.repro_audit import compare_metrics, compare_table, preflight_inputs, summary_from_rows

spec = importlib.util.spec_from_file_location("reproduce", config.ROOT / "scripts" / "reproduce.py")
reproduce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reproduce)


class ReproducibilityTests(unittest.TestCase):
    def test_complete_plan_has_unique_ids_and_all_seeds(self):
        plan = reproduce.make_plan()
        self.assertEqual(len(plan), 55)
        self.assertEqual(len({r["experiment_id"] for r in plan}), 55)
        self.assertEqual({p: sum(r["part"] == p for r in plan) for p in "ABC"}, {"A": 16, "B": 30, "C": 9})
        for run in plan:
            self.assertTrue(run["experiment_id"].endswith("-final-02"))
            if "src.baseline" not in run["argv"]:
                self.assertEqual(run["argv"][run["argv"].index("--device") + 1], "cpu")
        with self.assertRaises(ValueError):
            reproduce.make_plan(suffix="test")

    def test_c1_selected_rate_updates_only_dropout_variants(self):
        original = reproduce.make_plan()
        revised = reproduce.make_plan(c1_p=0.7)
        self.assertEqual([r["experiment_id"] for r in original], [r["experiment_id"] for r in revised])
        changed = [r for before, r in zip(original, revised) if before != r]
        self.assertEqual(len(changed), 6)
        for run in changed:
            argv = run["argv"]
            self.assertEqual(argv[argv.index("--modality-dropout") + 1], "0.7")

    def test_all_commands_parse_without_execution(self):
        for run in reproduce.make_plan():
            module = importlib.import_module(run["argv"][2])
            with patch.object(sys, "argv", [run["argv"][2], *run["argv"][3:]]):
                args = module.parse_args()
            self.assertEqual(args.exp_id, run["experiment_id"])

    def test_summary_uses_sample_sd_and_validation_median(self):
        rows = pd.DataFrame({"model": ["m"] * 3, "seed": [0, 1, 2],
                             "experiment_id": ["a", "b", "c"], "test_macro_f1": [0.7, 0.8, 0.9]})
        records = {"m": [{"seed": seed, "val_macro_f1": val, "dev": {}}
                          for seed, val in enumerate([0.9, 0.7, 0.8])]}
        table = summary_from_rows(rows, records)
        self.assertAlmostEqual(table.iloc[0]["test_macro_f1_std"], 0.1)
        self.assertEqual(table.iloc[0]["cm_seed"], 2)
        corrupt = table.copy()
        corrupt.loc[0, "test_macro_f1_std"] = 0.08
        self.assertTrue(compare_table(table, corrupt, "model", "test"))

    def test_nested_metric_corruption_is_detected(self):
        expected = {"macro_f1": 0.5, "per_class": {"rare": {"correct": 2}}, "confusion_matrix": [[2, 1], [1, 2]]}
        self.assertEqual(compare_metrics(expected, expected), [])
        actual = dict(expected, confusion_matrix=[[1, 2], [1, 2]])
        self.assertTrue(compare_metrics(actual, expected))
        actual = dict(expected, per_class={"rare": {"correct": 3}})
        self.assertTrue(compare_metrics(actual, expected))

    def test_missing_inputs_fail_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = preflight_inputs(Path(tmp), Path(tmp) / "dataset")
        self.assertEqual(len(report["errors"]), 7)

    def test_execution_requires_explicit_approved_ids(self):
        result = subprocess.run([sys.executable, str(config.ROOT / "scripts" / "reproduce.py"),
                                 "--parts", "C", "--execute"], cwd=config.ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("requires --approved-ids", result.stderr)

    def test_output_root_leaves_inputs_at_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, CRISISMMD_OUTPUT_ROOT=tmp)
            result = subprocess.check_output([sys.executable, "-c",
                "from src import config; print(config.RESULTS_DIR); print(config.IMAGE_FEATURES)"],
                cwd=config.ROOT, env=env, text=True).splitlines()
            self.assertEqual(Path(result[0]), Path(tmp).resolve() / "results")
            self.assertEqual(Path(result[1]), config.ROOT / "features" / "resnet18_imagenet1k_v1.pt")


if __name__ == "__main__":
    unittest.main()
