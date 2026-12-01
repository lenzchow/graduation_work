import csv
import json
import tempfile
import unittest
from pathlib import Path

import sys

BASELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE_DIR))

from split_data import load_operator_data, save_ragged_npz, validate_target_lengths, write_generated


class SplitDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.operator = self.root / "CoST-Diff_exp" / "CoST-Diff" / "data" / "operator0"
        split = self.root / "privacy_eval" / "local" / "splits" / "CoST-Diff_exp" / "CoST-Diff" / "operator0"
        split.mkdir(parents=True)
        extra = self.operator / "extra_file"
        extra.mkdir(parents=True)
        for name, mapping in (
            ("uli_index_dict.json", {"a": 0, "b": 1, "c": 2}),
            ("index_uli_dict.json", {"0": "a", "1": "b", "2": "c"}),
            ("index_areacode_dict.json", {"0": "area-a", "1": "area-b", "2": "area-c"}),
            ("index_lat_lon_dict.json", {"0": [1, 2], "1": [3, 4], "2": [5, 6]}),
        ):
            (extra / name).write_text(json.dumps(mapping), encoding="utf-8")
        self.train = split / "train.csv"
        self.holdout = split / "holdout.csv"
        headers = ["c_number", "c_day", "c_uli", "c_timestamp"]
        with self.train.open("w", newline="") as f:
            w = csv.writer(f); w.writerow(headers)
            for i, station in enumerate(["a", "b", "a"]):
                w.writerow(["train-user", "d1", station, 1_700_000_000 + i * 60])
            for i, station in enumerate(["b", "c"]):
                w.writerow(["train-user", "d2", station, 1_700_100_000 + i * 120])
        with self.holdout.open("w", newline="") as f:
            w = csv.writer(f); w.writerow(headers)
            for i, station in enumerate(["c", "a", "c", "b"]):
                w.writerow(["held-user", "d3", station, 1_700_200_000 + i * 300])

    def tearDown(self):
        self.tmp.cleanup()

    def test_generation_lengths_come_from_training_not_holdout(self):
        data = load_operator_data(self.root, "operator0", min_length=2, max_length=4)
        self.assertEqual(data.train_sequences, [[0, 1, 0], [1, 2]])
        self.assertEqual(data.target_lengths, {2: 1, 3: 1})
        self.assertEqual(data.train_users, ["train-user", "train-user"])
        self.assertEqual(len(data.train_start_minutes), 2)
        self.assertEqual(data.vocabulary_size, 3)

    def test_generated_files_use_cost_six_column_contract_and_exact_count(self):
        output = self.root / "generated"
        data = load_operator_data(self.root, "operator0", min_length=2, max_length=4)
        count = write_generated(output, [([0, 1, 2], [0, 1, 3]), ([2, 0], [0, 2])], data)
        self.assertEqual(count, 2)
        files = list(output.glob("*.txt"))
        self.assertEqual(len(files), 1)
        lines = files[0].read_text().strip().splitlines()
        self.assertEqual(sum(line.startswith("#") for line in lines), 2)
        rows = [line.split(",") for line in lines if not line.startswith("#")]
        self.assertTrue(all(len(row) == 6 for row in rows))
        self.assertEqual([int(row[3]) for row in rows], [0, 1, 2, 2, 0])
        self.assertEqual([float(row[4]) for row in rows], [0, 1, 3, 0, 2])

    def test_ragged_training_artifact_preserves_sequence_boundaries(self):
        output = self.root / "adapted_train.npz"
        save_ragged_npz(output, {
            "stations": [[0, 1, 2], [2, 0]],
            "gaps": [[1.0, 2.0], [3.0]],
        })
        import numpy as np
        with np.load(output) as adapted:
            self.assertEqual(adapted["sequence_count"], 2)
            self.assertEqual(adapted["stations_offsets"].tolist(), [0, 3, 5])
            self.assertEqual(adapted["gaps_offsets"].tolist(), [0, 2, 3])
            self.assertEqual(adapted["stations"].tolist(), [0, 1, 2, 2, 0])

    def test_generation_must_match_training_derived_length_histogram(self):
        generated = [([0, 1], [0.0, 1.0]), ([1, 2, 0], [0.0, 1.0, 2.0])]
        validate_target_lengths(generated, {2: 1, 3: 1})
        with self.assertRaises(RuntimeError):
            validate_target_lengths(generated, {2: 2})


if __name__ == "__main__":
    unittest.main()
