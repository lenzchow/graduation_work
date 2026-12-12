#!/usr/bin/env python3
"""Train and sample a PyTorch RMTPP adaptation for POI check-in sequences."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from poi_baseline_utils import sample_target_lengths, save_generated
from poi_data import batch_by_length, load_prepared


class RMTPP(nn.Module):
    def __init__(self, vocabulary_size: int, embedding_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_dim)
        self.event_projection = nn.Linear(embedding_dim, hidden_dim, bias=False)
        self.gap_projection = nn.Linear(1, hidden_dim, bias=False)
        self.state_projection = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.mark_head = nn.Linear(hidden_dim, vocabulary_size)
        self.time_head = nn.Linear(hidden_dim, 1)
        self.raw_decay = nn.Parameter(torch.tensor(-2.0))

    def update(self, state: torch.Tensor, mark: torch.Tensor,
               previous_gap_hours: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(mark)
        return torch.tanh(
            self.state_projection(state)
            + self.event_projection(embedded)
            + self.gap_projection(previous_gap_hours.unsqueeze(-1))
        )

    def loss(self, marks: torch.Tensor, gaps_hours: torch.Tensor) -> torch.Tensor:
        batch, length = marks.shape
        state = marks.new_zeros((batch, self.state_projection.out_features), dtype=torch.float32)
        previous_gap = torch.zeros(batch, device=marks.device)
        decay = F.softplus(self.raw_decay).clamp_min(1e-4)
        step_losses = []
        for step in range(length - 1):
            state = self.update(state, marks[:, step], previous_gap)
            gap = gaps_hours[:, step].clamp_min(1e-5)
            base = self.time_head(state).squeeze(-1).clamp(-12.0, 12.0)
            log_intensity = base - decay * gap
            integrated_intensity = torch.exp(base) * (-torch.expm1(-decay * gap)) / decay
            time_log_likelihood = log_intensity - integrated_intensity
            mark_log_likelihood = F.log_softmax(self.mark_head(state), dim=-1).gather(
                1, marks[:, step + 1:step + 2]
            ).squeeze(1)
            step_losses.append(-(time_log_likelihood + mark_log_likelihood))
            previous_gap = gap
        return torch.stack(step_losses, dim=1).mean()

    @torch.no_grad()
    def sample_one(self, first_mark: int, length: int, start_minute: float,
                   rng: np.random.Generator) -> tuple[list[int], list[float]]:
        route = [int(first_mark)]
        clock = [float(start_minute)]
        state = torch.zeros(1, self.state_projection.out_features, device=self.embedding.weight.device)
        previous_gap = torch.zeros(1, device=state.device)
        decay = float(F.softplus(self.raw_decay).clamp_min(1e-4).item())
        for _ in range(length - 1):
            mark = torch.tensor([route[-1]], dtype=torch.long, device=state.device)
            state = self.update(state, mark, previous_gap)
            base = float(self.time_head(state).squeeze().clamp(-12.0, 12.0).item())
            intensity0 = math.exp(base)
            u = max(1e-12, min(float(rng.random()), 1.0 - 1e-12))
            integrated_hazard = -math.log1p(-u)
            integrated = integrated_hazard * decay / intensity0
            if integrated >= 1.0:
                break
            gap_hours = max(1e-5, -math.log1p(-integrated) / decay)
            logits = self.mark_head(state)
            next_mark = int(torch.multinomial(torch.softmax(logits, dim=-1), 1).item())
            route.append(next_mark)
            clock.append(clock[-1] + gap_hours * 60.0)
            previous_gap = torch.tensor([gap_hours], device=state.device)
        return route, clock


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data" / "istanbul_daily" / "costdiff")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-train", type=int, default=0, help="maximum training trajectories; 0 means all")
    parser.add_argument("--generate", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.generate) < 1 or args.max_train < 0:
        parser.error("epochs, batch-size, generate must be positive and max-train nonnegative")

    data = load_prepared(args.data)
    rows = data.train if args.max_train == 0 else data.train[:args.max_train]
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = RMTPP(len(data.poi_ids)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    model.train()
    for epoch in range(1, args.epochs + 1):
        losses = []
        shuffled = list(rows)
        np.random.default_rng(args.seed + epoch).shuffle(shuffled)
        for length, batch_rows in batch_by_length(shuffled, args.batch_size):
            marks = torch.as_tensor([row["poi_indices"] for row in batch_rows], dtype=torch.long, device=device)
            gaps = torch.as_tensor([
                np.diff(np.asarray(row["times_minutes"], dtype=np.float32)) / 60.0
                for row in batch_rows
            ], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(marks, gaps)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite RMTPP loss at epoch {epoch}, length {length}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        if not losses:
            raise ValueError("No train sequences available for RMTPP")
        history.append(float(np.mean(losses)))
        print(f"epoch={epoch}/{args.epochs} mean_nll={history[-1]:.5f}", flush=True)

    rng = np.random.default_rng(args.seed)
    target_lengths = sample_target_lengths(rows, args.generate, args.seed)
    starts = np.asarray([row["times_minutes"][0] for row in rows], dtype=np.float64)
    first_marks = np.asarray([row["poi_indices"][0] for row in rows], dtype=np.int64)
    routes, clocks = [], []
    model.eval()
    with torch.no_grad():
        for length in target_lengths:
            route, clock = model.sample_one(
                int(rng.choice(first_marks)), length, float(rng.choice(starts)), rng
            )
            routes.append(route)
            clocks.append(clock)

    run_dir = Path(__file__).resolve().parent / "runs" / f"ch4_rmtpp_istanbul_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "training.json").write_text(json.dumps({
        "baseline": "rmtpp", "chapter": 4, "implementation": "PyTorch adaptation of the checked-in RMTPP likelihood and recurrent mark process",
        "epochs": args.epochs, "train_trajectories_seen": len(rows), "mean_nll_by_epoch": history,
        "time_semantics": "sampled inter-check-in intervals; not dwell durations",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_generated(data, run_dir, routes, clocks, model="rmtpp", chapter=4, seed=args.seed,
                   notes={"sampler": "inverse cumulative-hazard sampler; out-of-window event suffixes are truncated with matching POIs"})
    print(f"RMTPP: trained {len(rows)} trajectories; generated {len(routes)} -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
