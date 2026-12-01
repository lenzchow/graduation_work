#!/usr/bin/env python3
"""Train and generate ERTPP on an existing CoST-Diff split."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "ertpp"))

import ertpp
from split_data import load_operator_data, save_ragged_npz, validate_target_lengths, write_generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=("operator0", "operator1", "operator3"), required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-generate-batch", type=int, default=256)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    ertpp.DEVICE = str(device)
    data = load_operator_data(ROOT, args.operator)
    delta_times = [[max(1e-3, b - a) for a, b in zip(times, times[1:])]
                   for times in data.train_times]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = BASE / "ertpp" / "runs" / f"{args.operator}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    save_ragged_npz(run_dir / "adapted_train.npz", {
        "station_indices": data.train_sequences,
        "inter_event_minutes": delta_times,
        "start_minutes": [[value] for value in data.train_start_minutes],
    })
    dataset = ertpp.VarLenTPP_Sta(data.train_sequences, delta_times)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        collate_fn=ertpp.collate_pack, num_workers=0)
    model = ertpp.ERTPP(data.vocabulary_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    history = []
    for epoch in range(1, args.epochs + 1):
        time_loss, mark_loss = ertpp.train_epoch(model, loader, optimizer)
        history.append({"epoch": epoch, "time_nll": time_loss, "station_nll": mark_loss})
        print(f"epoch={epoch} time_nll={time_loss:.5f} station_nll={mark_loss:.5f}", flush=True)

    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "training.json").write_text(json.dumps({
        "baseline": "ertpp", "operator": args.operator, "epochs": args.epochs,
        "seed": args.seed, "device": str(device), "train_trajectories": len(data.train_sequences),
        "training_length_targets": sum(data.target_lengths.values()), "history": history,
        "length_quota_source": "training trajectory-length histogram",
    }, indent=2) + "\n", encoding="utf-8")

    start_counts = Counter(sequence[0] for sequence in data.train_sequences)
    start_ids = np.asarray(list(start_counts), dtype=np.int64)
    start_probs = np.asarray(list(start_counts.values()), dtype=float)
    start_probs /= start_probs.sum()
    generated: list[tuple[list[int], list[float]]] = []
    model.eval()
    with torch.no_grad():
        for length, amount in sorted(data.target_lengths.items()):
            for offset in range(0, amount, args.max_generate_batch):
                batch_count = min(args.max_generate_batch, amount - offset)
                initial = [int(x) for x in np.random.choice(start_ids, batch_count, p=start_probs)]
                sequences = [[station] for station in initial]
                times = [[0.0] for _ in initial]
                hidden = None
                previous_dt = torch.zeros(batch_count, dtype=torch.float32, device=device)
                for step in range(length - 1):
                    last_marks = torch.tensor([seq[-1] for seq in sequences], dtype=torch.long, device=device)
                    embedded = model.emb(last_marks)
                    recurrent_input = torch.tanh(model.proj(torch.cat(
                        [embedded, torch.log1p(previous_dt).unsqueeze(-1)], dim=-1
                    ))).unsqueeze(1)
                    recurrent_output, hidden = model.gru(recurrent_input, hidden)
                    state = recurrent_output[:, -1, :]
                    params = model.time_head(state)
                    mu, sigma = params[:, 0], params[:, 1].clamp(-5, 5).exp()
                    logits = model.mark_head(state)
                    next_dt = torch.exp(mu + sigma * torch.randn_like(mu)).clamp_min(1e-3)
                    future_steps = length - 2 - step
                    max_gap = torch.tensor([
                        max(1e-3, 1440.0 - trajectory_times[-1] - future_steps * 1e-3)
                        for trajectory_times in times
                    ], dtype=next_dt.dtype, device=device)
                    next_dt = torch.minimum(next_dt, max_gap)
                    next_marks = torch.multinomial(torch.softmax(logits, dim=-1), 1).squeeze(1)
                    for i, (dt, mark) in enumerate(zip(next_dt.cpu().tolist(), next_marks.cpu().tolist())):
                        sequences[i].append(int(mark))
                        times[i].append(times[i][-1] + float(dt))
                    previous_dt = next_dt
                generated.extend((seq, seq_times) for seq, seq_times in zip(sequences, times))

    validate_target_lengths(generated, data.target_lengths)
    generated_dir = run_dir / "generated"
    write_generated(generated_dir, generated, data)
    from baseline_eval import evaluate_run
    evaluate_run("ertpp", args.operator, run_dir, generated, data, stamp)
    print(f"ERTPP complete: {len(generated)} trajectories -> {generated_dir}", flush=True)



if __name__ == "__main__":
    main()
