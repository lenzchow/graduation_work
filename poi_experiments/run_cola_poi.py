#!/usr/bin/env python3
"""Train a single-city POI-sequence adaptation using the checked-in COLA model."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "CoST-Diff_exp" / "baselines" / "cola"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cola import COLA, COLAConfig
from poi_baseline_utils import sample_target_lengths, save_generated
from poi_data import load_prepared


def collate_next_poi(rows: list[dict], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_input = max(len(row["poi_indices"]) - 1 for row in rows)
    inputs = torch.zeros((len(rows), max_input), dtype=torch.long, device=device)
    targets = torch.full((len(rows), max_input), -1, dtype=torch.long, device=device)
    for index, row in enumerate(rows):
        sequence = torch.as_tensor(row["poi_indices"], dtype=torch.long, device=device)
        inputs[index, :len(sequence) - 1] = sequence[:-1]
        targets[index, :len(sequence) - 1] = sequence[1:]
    return inputs, targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data" / "istanbul_daily" / "costdiff")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--generate", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.generate) < 1 or args.max_train < 0 or args.temperature <= 0:
        parser.error("epochs, batch-size, generate, and temperature must be positive; max-train must be nonnegative")

    data = load_prepared(args.data)
    rows = data.train if args.max_train == 0 else data.train[:args.max_train]
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    max_len = max(len(row["poi_indices"]) for row in rows)
    config = COLAConfig(
        seed=args.seed, data="Marionette-Istanbul-single-city", device=device,
        use_start_letter=False, block_size=max_len, vocab_size=len(data.poi_ids),
        token_size=len(data.poi_ids), n_layer=2, n_head=2, n_embd=64, dropout=0.1,
    )
    model = COLA(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    rng = np.random.default_rng(args.seed)
    history = []
    for epoch in range(1, args.epochs + 1):
        shuffled = list(rows)
        rng.shuffle(shuffled)
        losses = []
        model.train()
        for start in range(0, len(shuffled), args.batch_size):
            batch = shuffled[start:start + args.batch_size]
            inputs, targets = collate_next_poi(batch, device)
            _, loss = model(inputs, targets=targets)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite COLA POI loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append(float(np.mean(losses)))
        print(f"epoch={epoch}/{args.epochs} next_poi_nll={history[-1]:.5f}", flush=True)

    lengths = sample_target_lengths(rows, args.generate, args.seed)
    starts = np.asarray([row["poi_indices"][0] for row in rows], dtype=np.int64)
    routes = []
    model.eval()
    with torch.no_grad():
        for length in lengths:
            route = [int(rng.choice(starts))]
            while len(route) < length:
                prefix = torch.as_tensor(route, dtype=torch.long, device=device).unsqueeze(0)
                logits, _ = model(prefix)
                probabilities = torch.softmax(logits[0, -1] / args.temperature, dim=-1)
                route.append(int(torch.multinomial(probabilities, 1).item()))
            routes.append(route)

    run_dir = Path(__file__).resolve().parent / "runs" / f"ch4_cola_single_city_istanbul_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "training.json").write_text(json.dumps({
        "baseline": "cola", "chapter": 4,
        "implementation": "single-city next-POI adaptation using the checked-in COLA Transformer; cross-city meta-learning is not evaluated",
        "epochs": args.epochs, "train_trajectories_seen": len(rows), "next_poi_nll_by_epoch": history,
        "temperature": args.temperature,
        "time_semantics": "location-only output; no event-time head",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_generated(data, run_dir, routes, None, model="cola", chapter=4, seed=args.seed,
                   notes={"adaptation": "single-city POI sequence modeling without cross-city transfer"},
                   time_metric_applicable=False,
                   time_metric_note="COLA single-city adaptation generates POI sequences only; it has no event-time output.")
    print(f"COLA single-city POI adaptation: trained {len(rows)} trajectories; generated {len(routes)} -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
