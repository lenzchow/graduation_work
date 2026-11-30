import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

BASELINE_DIR = Path(__file__).resolve().parents[1]
TRAJSYN_DIR = BASELINE_DIR / "TrajSynVAE"
sys.path[:0] = [str(BASELINE_DIR), str(TRAJSYN_DIR)]

from model import VAE
from run_trajsynvae import CoSTTrainDataset


class TrajSynVAETemporalLikelihoodTests(unittest.TestCase):
    def test_dataset_aligns_waiting_time_to_the_next_event(self):
        data = SimpleNamespace(
            train_sequences=[[0, 1, 2, 3]],
            train_times=[[0.0, 5.0, 5.0, 9.0]],
            train_users=["u1"],
            train_start_minutes=[100.0],
        )

        dataset = CoSTTrainDataset(data, {"u1": 0})

        self.assertEqual(dataset[0]["sta"].tolist(), [5.0, 0.0, 4.0, 0.0])

    def test_time_loss_ignores_zero_and_right_censored_intervals(self):
        model = VAE.__new__(VAE)
        nn.Module.__init__(model)
        model.device = torch.device("cpu")
        model.loc_size = 2
        model.user_indicator = np.ones((2, 2), dtype=np.float32)

        mean = torch.zeros((1, 4, 1), requires_grad=True)
        logstd = torch.zeros((1, 4, 1), requires_grad=True)
        lout = torch.log_softmax(torch.zeros((1, 4, 2)), dim=-1)
        tout = torch.tensor(
            [[math.log(0.2), 1000.0, math.log(0.25), 1000.0]],
            requires_grad=True,
        )
        inseq = {
            "usr": torch.zeros((1, 4), dtype=torch.long),
            "loc": torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
            "tim": torch.tensor([[5.0, 0.0, 4.0, 0.0]]),
            "lengths": [4],
        }

        *_, ll_t, loss, _, ll_t0 = model.loss(
            mean, logstd, lout, tout, inseq, weight=0.0, beta=0.0
        )

        self.assertTrue(torch.isfinite(ll_t))
        self.assertTrue(torch.isfinite(ll_t0))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(tout.grad).all())
        self.assertEqual(tout.grad[0, 1].item(), 0.0)
        self.assertEqual(tout.grad[0, 3].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
