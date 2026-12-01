#!/usr/bin/env python3
"""Train TrajSynVAE on the existing CoST-Diff train split and generate holdout-sized output."""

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

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
TRAJSYN = BASE / "TrajSynVAE"
sys.path[:0] = [str(BASE), str(TRAJSYN)]

from data_prepare import mycollatefunc
from model import VAE
from split_data import load_operator_data, save_ragged_npz, validate_target_lengths, write_generated


class CoSTTrainDataset(Dataset):
    def __init__(self, data, uid_to_index):
        self.items = []
        self.REFORM = {"train": {}}
        per_user = {}
        for locations, elapsed, user, start in zip(
            data.train_sequences, data.train_times, data.train_users, data.train_start_minutes
        ):
            uid = uid_to_index[user]
            gaps = np.diff(elapsed, append=elapsed[-1]).astype(np.float32)
            positions = (start + np.asarray(elapsed, dtype=np.float32)).astype(np.float32)
            item = {
                "loc": np.asarray(locations, dtype=np.int64),
                "tim": positions,
                "sta": gaps,
                "usr": np.full(len(locations), uid, dtype=np.int64),
            }
            self.items.append(item)
            per_user.setdefault(user, {})[len(per_user.get(user, {}))] = {
                "loc": item["loc"], "tim": item["tim"], "sta": item["sta"]
            }
        self.REFORM["train"] = per_user
        self.dataset = self

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def make_model_args(vocab_size, user_count, run_dir, args):
    defaults = {
        "tim_size": 1440, "poi_size": 0, "loc_size": vocab_size,
        "usr_size": user_count, "USERLIST": np.arange(user_count),
        "POI": np.zeros((vocab_size, 1)), "GPS": np.zeros((vocab_size, 2)),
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
        "device": torch.device(args.device), "tim_emb_type": "Linear",
    }
    return SimpleNamespace(**defaults)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=("operator0", "operator1", "operator3"), required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--latent-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    data = load_operator_data(ROOT, args.operator)
    user_names = sorted(set(data.train_users))
    uid_to_index = {user: index for index, user in enumerate(user_names)}
    trainset = CoSTTrainDataset(data, uid_to_index)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = BASE / "TrajSynVAE" / "runs" / f"{args.operator}_{stamp}"
    (run_dir / "data").mkdir(parents=True, exist_ok=False)
    save_ragged_npz(run_dir / "adapted_train.npz", {
        "station_indices": [item["loc"] for item in trainset.items],
        "time_of_day_minutes": [item["tim"] for item in trainset.items],
        "sojourn_minutes": [item["sta"] for item in trainset.items],
        "train_user_index": [item["usr"] for item in trainset.items],
    })
    param = make_model_args(data.vocabulary_size, len(user_names), run_dir, args)
    model = VAE(param).to(param.device)
    model.uid2int = uid_to_index

    user_stations = {user: set() for user in user_names}
    for trajectory, user in zip(data.train_sequences, data.train_users):
        user_stations[user].update(trajectory)

    def train_station_constraints(_train_data):
        allowed = np.zeros((len(user_names) + 1, data.vocabulary_size + 1), dtype=np.float32)
        counts = np.ones_like(allowed)
        for user, uid in uid_to_index.items():
            row = uid + 1
            allowed[row, :] = 0
            allowed[row, list(user_stations[user])] = 1
        allowed[0, :data.vocabulary_size] = 1
        return allowed, counts

    model.location_constraints = train_station_constraints

    def filter_station_logits(logits, users, training=True):
        # This implementation's loss targets raw station IDs 0..V-1.
        if logits.size(-1) != data.vocabulary_size + 1:
            raise RuntimeError(f"Unexpected TrajSynVAE output width: {logits.size(-1)}")
        rows = users.long() + 1
        constraints = torch.as_tensor(model.user_indicator, device=logits.device)
        allowed = constraints.index_select(0, rows.reshape(-1)).view(*rows.shape, -1) > 0
        allowed[..., data.vocabulary_size] = False
        logits = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
        return torch.log_softmax(logits, dim=-1)

    model.locprob_filter = filter_station_logits
    loss_record, _ = model.Train(trainset, trainset)
    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "training.json").write_text(json.dumps({
        "baseline": "trajsynvae", "operator": args.operator, "epochs": args.epochs,
        "seed": args.seed, "device": str(param.device),
        "train_trajectories": len(trainset),
        "training_length_targets": sum(data.target_lengths.values()),
        "last_epoch_loss": float(np.mean(loss_record[max(loss_record)]["LOSS"])),
        "validation": "train-set diagnostic only; holdout is excluded from training",
        "length_quota_source": "training trajectory-length histogram",
    }, indent=2) + "\n", encoding="utf-8")

    initial_counts = np.bincount((np.asarray(data.train_start_minutes) // 10).astype(int), minlength=144)
    initial_probs = initial_counts / initial_counts.sum()
    generated = []
    model.eval()
    with torch.no_grad():
        for length, amount in sorted(data.target_lengths.items()):
            for offset in range(0, amount, args.batch_size):
                batch_count = min(args.batch_size, amount - offset)
                user_ids = np.random.choice(len(user_names), size=batch_count)
                starts = np.random.choice(144, size=batch_count, p=initial_probs) * 10 + np.random.rand(batch_count) * 10
                z = torch.randn(batch_count, length, param.latent_size, device=param.device)
                raw_user = torch.as_tensor(user_ids, dtype=torch.long, device=param.device).unsqueeze(1).expand(-1, length)
                absolute_times = [[float(start)] for start in starts]
                sequences = [[] for _ in range(batch_count)]
                for step in range(length):
                    positions = torch.tensor(absolute_times, dtype=torch.float32, device=param.device)
                    user_embedding = model.emb_usr0(raw_user[:, :step + 1] + 1)
                    position_embedding = model.emb_pos0(positions)
                    decoder_input = torch.cat((z[:, :step + 1], user_embedding, position_embedding), dim=-1)
                    log_probs, log_rate = model.decoder(decoder_input)
                    log_probs = model.locprob_filter(log_probs[:, -1:, :], raw_user[:, step:step + 1], training=False)
                    probabilities = log_probs[:, 0, :].exp()
                    probabilities[:, data.vocabulary_size:] = 0
                    stations = torch.multinomial(probabilities / probabilities.sum(dim=1, keepdim=True), 1).squeeze(1)
                    for i, station in enumerate(stations.cpu().tolist()):
                        sequences[i].append(int(station))
                    if step + 1 < length:
                        rates = log_rate[:, -1].exp().clamp_min(1e-6).cpu().numpy()
                        for i, rate in enumerate(rates):
                            max_wait = max(1e-3, (1440.0 - absolute_times[i][-1]) / (length - step - 1))
                            wait = min(float(np.random.exponential(1.0 / float(rate))), max_wait)
                            absolute_times[i].append(min(1439.999, absolute_times[i][-1] + max(1e-3, wait)))
                for stations, times in zip(sequences, absolute_times):
                    origin = times[0]
                    generated.append((stations, [max(0.0, value - origin) for value in times]))
    validate_target_lengths(generated, data.target_lengths)
    generated_dir = run_dir / "generated"
    write_generated(generated_dir, generated, data)
    from baseline_eval import evaluate_run
    evaluate_run("trajsynvae", args.operator, run_dir, generated, data, stamp)
    print(f"TrajSynVAE complete: {len(generated)} trajectories -> {generated_dir}", flush=True)


if __name__ == "__main__":
    main()
