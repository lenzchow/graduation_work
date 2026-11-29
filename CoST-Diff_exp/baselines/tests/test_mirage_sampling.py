import sys
import unittest
from pathlib import Path

import torch

MIRAGE_CODE = Path(__file__).resolve().parents[1] / "mirage" / "MIRAGE-main" / "code"
sys.path.insert(0, str(MIRAGE_CODE))

from dpp.models.MIRAGE import MIRAGE


class MirageSamplingTests(unittest.TestCase):
    def test_exploration_is_finite_when_all_locations_were_seen(self):
        model = MIRAGE(num_marks=3, sequence_count=2, num_locations=4)
        context = torch.zeros(1, 1, model.poi_linear.in_features)
        all_seen = torch.ones(1, 1, model.num_locations, dtype=torch.bool)

        probabilities = model.explore_mechanism(context, all_seen, sample=True)

        self.assertTrue(torch.isfinite(probabilities).all())
        self.assertTrue(torch.allclose(probabilities.sum(-1), torch.ones(1, 1)))
        self.assertTrue(torch.allclose(probabilities, torch.full((1, 1, 3), 1 / 3)))


if __name__ == "__main__":
    unittest.main()
