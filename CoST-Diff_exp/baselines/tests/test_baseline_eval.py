import json
import tempfile
import unittest
from pathlib import Path

import sys

BASELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE_DIR))
from unittest.mock import patch

import baseline_eval
from split_data import OperatorData


class BaselineEvaluationTests(unittest.TestCase):
    def test_paths_resolve_to_checkout_root(self):
        expected_root = Path(__file__).resolve().parents[3]
        self.assertEqual(baseline_eval.ROOT, expected_root)

    def test_report_files_use_existing_cost_table_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = root / "privacy_eval/local/splits/CoST-Diff_exp/CoST-Diff/operator0"
            split.mkdir(parents=True)
            model = root / "CoST-Diff_exp/CoST-Diff/data/operator0/extra_file"
            model.mkdir(parents=True)
            (model / "uli_index_dict.json").write_text(json.dumps({"a": 0, "b": 1}), encoding="utf-8")
            (model / "index_uli_dict.json").write_text(json.dumps({"0": "a", "1": "b"}), encoding="utf-8")
            rows = [
                "c_number,c_day,c_uli,c_timestamp",
                *[f"train,d1,{('a' if i % 2 == 0 else 'b')},{1700000000+i*60}" for i in range(10)],
                *[f"held,d2,{('a' if i % 2 == 0 else 'b')},{1700001000+i*60}" for i in range(10)],
            ]
            (split / "train.csv").write_text("\n".join([rows[0], *rows[1:11]]) + "\n", encoding="utf-8")
            (split / "holdout.csv").write_text("\n".join([rows[0], *rows[11:]]) + "\n", encoding="utf-8")
            data = OperatorData(
                train_sequences=[[i % 2 for i in range(10)]],
                train_times=[[float(i) for i in range(10)]], train_users=["train"],
                train_start_minutes=[0.0], target_lengths={10: 1},
                index_to_station={"0": "a", "1": "b"},
                index_to_areacode={"0": "x", "1": "y"},
                index_to_lat_lon={"0": (1.0, 2.0), "1": (3.0, 4.0)},
            )
            run = root / "run"
            run.mkdir()
            with patch.object(baseline_eval, "ROOT", root):
                baseline_eval.evaluate_run("ertpp", "operator0", run,
                    [([i % 2 for i in range(10)], [float(i) for i in range(10)])], data, "test")
            release = json.loads((root / "CoST-Diff_exp/baseline_ertpp_operator0_release_test.json").read_text())
            self.assertEqual(release["counts"]["generated_trajectories"], 1)
            self.assertIn("black_box_distance_mia_probe", release)
            self.assertTrue((run / "generated.json").is_file())
            self.assertTrue((root / "CoST-Diff_exp/baseline_ertpp_operator0_spatial_near_duplicates_test.json").is_file())
            self.assertTrue((root / "CoST-Diff_exp/baseline_ertpp_operator0_temporal_test.json").is_file())


if __name__ == "__main__":
    unittest.main()
