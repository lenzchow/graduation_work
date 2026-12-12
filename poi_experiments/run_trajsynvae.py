#!/usr/bin/env python
"""Smoke-train the Chapter 4 TrajSynVAE core on POI event sequences."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "CoST-Diff_exp" / "baselines"
sys.path.insert(0, str(BASE / "TrajSynVAE"))
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_prepare import mycollatefunc
from model import VAE
from poi_baseline_utils import sample_target_lengths, save_generated
from poi_data import load_prepared


class PoiTrainDataset(Dataset):
    def __init__(self, rows):
        self.items = []
        self.REFORM = {"train": {"shared_poi_cohort": {}}}
        for index, row in enumerate(rows):
            loc = np.asarray(row["poi_indices"], dtype=np.int64)
            pos = np.asarray(row["times_minutes"], dtype=np.float32)
            gaps = np.diff(pos, append=pos[-1]).astype(np.float32)
            item = {"loc": loc, "tim": gaps, "sta": gaps, "usr": np.zeros(len(loc), dtype=np.int64)}
            self.items.append(item)
            self.REFORM["train"]["shared_poi_cohort"][index] = {
                "loc": loc, "tim": gaps, "sta": gaps
            }
        self.dataset = self

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def model_args(vocab, run_dir, args):
    values = {
        "tim_size": 1440, "poi_size": 0, "loc_size": vocab, "usr_size": 1,
        "USERLIST": np.arange(1), "POI": np.zeros((vocab, 1)), "GPS": np.zeros((vocab, 2)),
        "latent_size": args.latent_size, "pos_emb_ban": False, "poi_emb_ban": True,
        "feedback_ban": False, "infer_maxlast": 1440, "first_sample": "New", "ntrajs": 1,
        "max_beta": 0.5, "cycle": 100, "learning_rate": args.learning_rate,
        "L2": 1e-5, "step_size": 10, "gamma": 0.5, "epoches": args.epochs,
        "batchsize": args.batch_size, "tune": False, "tim_only": False, "loc_only": False,
        "tim_emb_type": "Linear", "tim_emb_size": 32, "loc_emb_size": 32,
        "usr_emb_size": 16, "d_model": 32, "encoder_rnn_hidden_size": 64,
        "z_hidden_size_mean": 32, "z_hidden_size_std": 32, "rnn_type": "GRU",
        "rnn_layers": 1, "rnn_bidirectional": False, "dual_rnn": False,
        "layernorm": True, "dropout": 0.1, "decoder_rnn_hidden_size": 64,
        "loc_hidden_size1": 32, "loc_hidden_size2": 32, "cdfpoi": False,
        "poi_weight": 0.1, "poi_weight_dynamic": False, "poi_ban": True,
        "loc_initial": 1e9, "tim_hidden_size1": 32, "tim_hidden_size2": 32,
        "time_initial": 100, "fourier": False, "save_path": str(run_dir) + "/",
        "device": torch.device(args.device),
    }
    return SimpleNamespace(**values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data" / "istanbul_daily" / "costdiff")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-train", type=int, default=8)
    parser.add_argument("--generate", type=int, default=3)
    parser.add_argument("--latent-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    data = load_prepared(args.data)
    train_rows = data.train[:args.max_train] if args.max_train else data.train
    trainset = PoiTrainDataset(train_rows)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(__file__).resolve().parent / "runs" / f"ch4_trajsynvae_istanbul_{stamp}"
    (run_dir / "data").mkdir(parents=True, exist_ok=False)
    param = model_args(len(data.poi_ids), run_dir, args)
    model = VAE(param).to(param.device)

    observed_pois = sorted({poi for row in train_rows for poi in row["poi_indices"]})
    def train_station_constraints(_train_data):
        allowed = np.zeros((2, len(data.poi_ids) + 1), dtype=np.float32)
        weights = np.ones_like(allowed)
        allowed[0, :len(data.poi_ids)] = 1
        allowed[1, observed_pois] = 1
        return allowed, weights

    def poi_logprob_filter(logits, users, training=True):
        if logits.size(-1) != len(data.poi_ids) + 1:
            raise RuntimeError(f"unexpected TrajSynVAE output width {logits.size(-1)}")
        row_ids = users.long() + 1
        allowed = torch.as_tensor(model.user_indicator, device=logits.device).index_select(
            0, row_ids.reshape(-1)
        ).view(*row_ids.shape, -1) > 0
        allowed[..., len(data.poi_ids)] = False
        return torch.log_softmax(logits.masked_fill(~allowed, torch.finfo(logits.dtype).min), dim=-1)

    model.location_constraints = train_station_constraints
    model.locprob_filter = poi_logprob_filter
    loss_record, _ = model.Train(trainset, trainset)
    torch.save(model.state_dict(), run_dir / "model.pt")

    rng = np.random.default_rng(args.seed)
    starts = np.asarray([row["times_minutes"][0] for row in data.train], dtype=float)
    start_hist = np.bincount((starts // 10).astype(int), minlength=144).astype(float)
    start_hist /= start_hist.sum()
    target_lengths = sample_target_lengths(data.train, args.generate, args.seed)
    routes, clocks = [], []
    model.eval()
    with torch.no_grad():
        for length in target_lengths:
            start = float(rng.choice(144, p=start_hist) * 10 + rng.random() * 10)
            current_times = [start]
            route = []
            z = torch.randn(1, length, param.latent_size, device=param.device)
            raw_user = torch.zeros((1, length), dtype=torch.long, device=param.device)
            for step in range(length):
                pos = torch.as_tensor([current_times], dtype=torch.float32, device=param.device)
                user_emb = model.emb_usr0(raw_user[:, :step + 1] + 1)
                position_emb = model.emb_pos0(pos)
                decoder_input = torch.cat((z[:, :step + 1], user_emb, position_emb), dim=-1)
                log_probs, log_rate = model.decoder(decoder_input)
                log_probs = model.locprob_filter(log_probs[:, -1:, :], raw_user[:, step:step + 1], training=False)
                probs = log_probs[:, 0, :].exp()
                probs[:, len(data.poi_ids):] = 0
                route.append(int(torch.multinomial(probs / probs.sum(dim=1, keepdim=True), 1).item()))
                if step + 1 < length:
                    rate = float(log_rate[:, -1].exp().clamp_min(1e-6).item())
                    remaining = length - step - 1
                    max_wait = max(1e-3, (1439.0 - current_times[-1]) / remaining)
                    wait = min(float(rng.exponential(1.0 / rate)), max_wait)
                    current_times.append(current_times[-1] + max(1e-3, wait))
            routes.append(route)
            clocks.append(current_times)

    (run_dir / "training.json").write_text(json.dumps({
        "baseline": "TrajSynVAE", "chapter": 4, "epochs": args.epochs,
        "train_trajectories_seen": len(trainset),
        "last_epoch_loss": float(np.mean(loss_record[max(loss_record)]["LOSS"])),
        "user_condition_adaptation": "Istanbul package has no persistent user ID; all samples share one cohort token. User-specific preference learning is therefore not evaluated in this compatibility smoke run.",
        "time_semantics": "inter-check-in gaps; dwell duration is unavailable",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_generated(data, run_dir, routes, clocks, model="trajsynvae", chapter=4, seed=args.seed,
                   notes={"train_rows": len(train_rows), "user_condition": "single shared cohort token; identity-specific behavior not tested"})
    print(f"TrajSynVAE chapter 4: trained {len(trainset)} trajectories; generated and validated {len(routes)} -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
