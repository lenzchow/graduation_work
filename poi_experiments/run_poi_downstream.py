#!/usr/bin/env python3
"""Evaluate synthetic POI trajectories in a next-POI prediction task."""

from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from poi_data import load_prepared


PAD, UNK, IGNORE = 0, 1, -100
HERE = Path(__file__).resolve().parent


def encode_sequences(rows: list[dict], vocab_size: int) -> list[list[int]]:
    encoded = []
    for row in rows:
        sequence = [int(value) for value in row["poi_indices"]]
        if len(sequence) < 2:
            continue
        encoded.append([value + 2 if 0 <= value < vocab_size else UNK for value in sequence])
    return encoded


class NextStepDataset(Dataset):
    def __init__(self, sequences: list[list[int]]):
        self.sequences = sequences

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int):
        sequence = self.sequences[index]
        return torch.tensor(sequence[:-1]), torch.tensor(sequence[1:])


def collate(batch):
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
    width = int(lengths.max())
    x = torch.full((len(batch), width), PAD, dtype=torch.long)
    y = torch.full((len(batch), width), IGNORE, dtype=torch.long)
    for index, (source, target) in enumerate(zip(xs, ys)):
        size = len(source)
        x[index, :size] = source
        y[index, :size] = target
    y[y == UNK] = IGNORE
    return x, y, lengths


class LSTMNext(nn.Module):
    def __init__(self, vocabulary_size: int, dimension: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size + 2, dimension, padding_idx=PAD)
        self.lstm = nn.LSTM(dimension, dimension, batch_first=True)
        self.projection = nn.Linear(dimension, vocabulary_size)

    def forward(self, tokens, lengths):
        embedded = self.embedding(tokens)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        output, _ = self.lstm(packed)
        unpacked, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True,
                                                       total_length=tokens.size(1))
        return self.projection(unpacked)


def evaluate_topk(model, loader, device, ks=(1, 5, 10)) -> dict[str, float]:
    hits = np.zeros(len(ks), dtype=np.float64)
    count = 0
    model.eval()
    with torch.no_grad():
        for tokens, targets, lengths in loader:
            tokens, targets = tokens.to(device), targets.to(device)
            logits = model(tokens, lengths)
            valid = targets != IGNORE
            if not valid.any():
                continue
            logits, targets = logits[valid], targets[valid] - 2
            top = logits.topk(max(ks), dim=-1).indices
            for index, k in enumerate(ks):
                hits[index] += (top[:, :k] == targets[:, None]).any(dim=-1).sum().item()
            count += targets.numel()
    return {f"Top{k}_accuracy": float(hits[index] / count) if count else float("nan")
            for index, k in enumerate(ks)} | {"evaluated_events": count}


def fit_one(train_sequences, validation_sequences, test_sequences, vocabulary_size, epochs, batch_size,
            learning_rate, device, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = LSTMNext(vocabulary_size, dimension=128).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE)
    train_loader = DataLoader(NextStepDataset(train_sequences), batch_size=batch_size, shuffle=True,
                              collate_fn=collate)
    validation_loader = DataLoader(NextStepDataset(validation_sequences), batch_size=batch_size,
                                   shuffle=False, collate_fn=collate)
    test_loader = DataLoader(NextStepDataset(test_sequences), batch_size=batch_size,
                             shuffle=False, collate_fn=collate)

    best_top1, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for tokens, targets, lengths in train_loader:
            tokens, targets = tokens.to(device), targets.to(device)
            logits = model(tokens, lengths)
            target_ids = targets.clone()
            valid = target_ids != IGNORE
            target_ids[valid] -= 2
            loss = criterion(logits.reshape(-1, logits.size(-1)), target_ids.reshape(-1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        validation = evaluate_topk(model, validation_loader, device)
        print(f"epoch={epoch}/{epochs} loss={np.mean(losses):.5f} "
              f"val_top1={validation['Top1_accuracy']:.5f}", flush=True)
        if validation["Top1_accuracy"] > best_top1:
            best_top1 = validation["Top1_accuracy"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return evaluate_topk(model, test_loader, device)


def sample_real(train_pool, percentage, seed):
    count = int(round(len(train_pool) * percentage / 100.0))
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(train_pool), size=count, replace=False) if count else []
    return [train_pool[int(index)] for index in indices]


def plot_results(rows: list[dict], output: Path) -> None:
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 12, "axes.linewidth": 0.8})
    rows = [row for row in rows if row["training_source"] == "synthetic_plus_real"]
    ratios = [row["real_data_percentage"] for row in rows]
    fig, ax = plt.subplots(figsize=(6.6, 4.4), constrained_layout=True)
    for k, marker in ((1, "o"), (5, "s"), (10, "^")):
        ax.plot(ratios, [row[f"Top{k}_accuracy"] for row in rows], marker=marker, linewidth=2,
                markersize=6, label=f"Top-{k}")
    ax.set_xlabel("Real training trajectories added (%)")
    ax.set_ylabel("Next-POI prediction accuracy")
    ax.set_xticks(ratios)
    ax.grid(axis="both", color="#dddddd", linewidth=0.6)
    ax.legend(loc="best", frameon=True, framealpha=0.9, facecolor="white", edgecolor="#cccccc")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "istanbul_daily" / "costdiff")
    parser.add_argument("--run-dir", type=Path, required=True, help="CoST-Diff or baseline run containing generated.jsonl")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--proportions", type=int, nargs="+", default=None,
                        help="percentage of the available real training pool added to the generated pool")
    parser.add_argument("--profile", choices=("smoke", "full"), default="full")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-train", type=int, default=None, help="maximum mixed training trajectories; 0 means all")
    parser.add_argument("--max-eval", type=int, default=None, help="maximum validation/test trajectories; 0 means all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.proportions is not None and any(not 0 <= proportion <= 100 for proportion in args.proportions):
        parser.error("proportions must be between 0 and 100")
    if not 0.0 < args.validation_fraction < 1.0:
        parser.error("validation-fraction must be between 0 and 1")
    epochs = args.epochs or (1 if args.profile == "smoke" else 10)
    proportions = args.proportions or ([0, 5] if args.profile == "smoke" else [0, 5, 10, 20, 50, 100])
    data = load_prepared(args.data)
    train_all = encode_sequences(data.train, len(data.poi_ids))
    test = encode_sequences(data.test, len(data.poi_ids))
    generated_path = args.run_dir / "generated.jsonl"
    generated_rows = [json.loads(line) for line in generated_path.read_text(encoding="utf-8").splitlines()
                      if line.strip()]
    generated = encode_sequences(generated_rows, len(data.poi_ids))
    if min(len(train_all), len(test), len(generated)) == 0:
        parser.error("training, test and generated pools must each contain a trajectory with at least two events")

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(train_all))
    validation_count = max(1, int(round(len(train_all) * args.validation_fraction)))
    validation_indices = set(order[:validation_count].tolist())
    train = [sequence for index, sequence in enumerate(train_all) if index not in validation_indices]
    validation = [sequence for index, sequence in enumerate(train_all) if index in validation_indices]
    if not train or not validation:
        parser.error("not enough training trajectories for the requested validation split")
    max_train = args.max_train if args.max_train is not None else (16 if args.profile == "smoke" else 0)
    max_eval = args.max_eval if args.max_eval is not None else (64 if args.profile == "smoke" else 0)
    if max_train:
        train = train[:max_train]
    if max_eval:
        validation, test = validation[:max_eval], test[:max_eval]

    output = args.output or (HERE.parent / "CoST-Diff_exp" / "CoST-Diff" / "results"
                             / "poi_istanbul_downstream" / args.run_dir.name)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    rows = []
    for index, proportion in enumerate(proportions):
        real_subset = sample_real(train, proportion, args.seed + index)
        settings = [("synthetic_plus_real", generated + real_subset)]
        if proportion > 0:
            settings.append(("real_only", real_subset))
        for setting_index, (source, train_sequences) in enumerate(settings):
            if not train_sequences:
                continue
            metrics = fit_one(train_sequences, validation, test, len(data.poi_ids), epochs,
                              args.batch_size, args.learning_rate, device,
                              args.seed + index * 2 + setting_index)
            row = {"real_data_percentage": proportion, "training_source": source,
                   "training_trajectories": len(train_sequences),
                   "generated_training_trajectories": len(generated) if source == "synthetic_plus_real" else 0,
                   "real_training_trajectories": len(real_subset), **metrics}
            rows.append(row)
            print(f"PASS real_data={proportion}% source={source} train={len(train_sequences)} "
                  f"Top1={metrics['Top1_accuracy']:.5f} Top5={metrics['Top5_accuracy']:.5f} "
                  f"Top10={metrics['Top10_accuracy']:.5f}", flush=True)

    csv_path = output / "next_poi_metrics.csv"
    fields = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    plot_path = output / "next_poi_accuracy.png"
    plot_results(rows, plot_path)
    summary = {"task": "next-POI prediction utility under synthetic augmentation and real-only data proportions",
               "source_notebooks": ["paper_work/downstream/signalingtraj/downstream_task.ipynb",
                                   "paper_work/downstream/real_data/downstream_task.ipynb"],
               "data": str(args.data), "generated_run": str(args.run_dir), "device": args.device,
               "seed": args.seed, "epochs": epochs, "batch_size": args.batch_size,
               "training_trajectories_per_ratio": len(train), "validation_trajectories": len(validation),
               "test_trajectories": len(test), "generated_pool_trajectories": len(generated),
               "proportions": proportions,
               "training_design": "all generated sequences plus the selected real-data proportion, compared with real-only training at the same proportion",
               "unknown_poi_encoding": "input UNK; unknown target events excluded from loss and accuracy",
               "metrics_csv": str(csv_path), "plot": str(plot_path), "results": rows}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    print(f"Downstream evaluation summary: {output / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
