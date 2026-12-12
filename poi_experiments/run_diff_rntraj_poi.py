#!/usr/bin/env python3
"""Train and sample a POI-graph adaptation of the Diff-RNTraj denoiser."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DIFF_RNTRAJ_MODELS = ROOT / "CoST-Diff_exp" / "baselines" / "diff_rntraj" / "models"
sys.path.insert(0, str(DIFF_RNTRAJ_MODELS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from diff_module import Residual_block, diff_CSDI
from poi_baseline_utils import sample_target_lengths, save_generated
from poi_data import batch_by_length, load_prepared


def safe_residual_forward(self, x: torch.Tensor, diffusion_step_embed: torch.Tensor):
    """Preserve the upstream block math without its autograd-breaking in-place add."""
    h = x + self.fc_t(diffusion_step_embed)
    h = self.dilated_conv_layer(h.permute(0, 2, 1))
    out = torch.tanh(h[:, :self.res_channels, :]) * torch.sigmoid(h[:, self.res_channels:, :])
    residual = self.res_conv(out).permute(0, 2, 1)
    skip = self.skip_conv(out).permute(0, 2, 1)
    return (x + residual) * np.sqrt(0.5), skip


def training_tensor(rows: list[dict], embeddings: torch.Tensor, device: torch.device) -> torch.Tensor:
    samples = []
    for row in rows:
        ids = torch.as_tensor(row["poi_indices"], dtype=torch.long, device=device)
        samples.append(embeddings[ids])
    return torch.stack(samples)


def reverse_sample(net, betas: torch.Tensor, batch_size: int, length: int, feature_dim: int,
                   device: torch.device, generator: torch.Generator) -> torch.Tensor:
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    x = torch.randn((batch_size, length, feature_dim), device=device, generator=generator)
    net.eval()
    with torch.no_grad():
        for step in range(len(betas) - 1, -1, -1):
            index = torch.full((batch_size, 1), step, dtype=torch.long, device=device)
            predicted_noise = net(x, index)
            mean = (x - betas[step] / torch.sqrt(1.0 - alpha_bars[step]) * predicted_noise) / torch.sqrt(alphas[step])
            if step:
                x = mean + torch.sqrt(betas[step]) * torch.randn(x.shape, device=device, generator=generator)
            else:
                x = mean
    return x


def decode(sample: torch.Tensor, data) -> list[int]:
    embeddings = torch.as_tensor(data.embeddings, dtype=torch.float32, device=sample.device)
    route: list[int] = []
    for step, vector in enumerate(sample):
        if step and data.transition[route[-1]].sum() > 0:
            candidates = np.flatnonzero(data.transition[route[-1]] > 0)
        else:
            candidates = np.arange(len(data.poi_ids))
        candidate_tensor = torch.as_tensor(candidates, dtype=torch.long, device=sample.device)
        scores = F.normalize(embeddings[candidate_tensor], dim=-1) @ F.normalize(vector, dim=-1)
        route.append(int(candidate_tensor[scores.argmax()].item()))
    return route


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data" / "istanbul_daily" / "costdiff")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--generate", type=int, default=4)
    parser.add_argument("--diffusion-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.generate, args.diffusion_steps) < 1 or args.max_train < 0:
        parser.error("epochs, batch-size, generate, and diffusion-steps must be positive; max-train must be nonnegative")

    data = load_prepared(args.data)
    rows = data.train if args.max_train == 0 else data.train[:args.max_train]
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    Residual_block.forward = safe_residual_forward
    embeddings = torch.as_tensor(data.embeddings, dtype=torch.float32, device=device)
    feature_dim = int(embeddings.shape[1])
    model = diff_CSDI(channels=32, inputdim=feature_dim, num_steps=args.diffusion_steps,
                      embedding_dim=64, pre_dim=feature_dim - 1, rdcl=2).to(device)
    betas = torch.linspace(1e-4, 0.02, args.diffusion_steps, device=device)
    alpha_bars = torch.cumprod(1.0 - betas, dim=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    history = []
    model.train()
    for epoch in range(1, args.epochs + 1):
        losses = []
        for length, batch_rows in batch_by_length(rows, args.batch_size):
            x0 = training_tensor(batch_rows, embeddings, device)
            steps = torch.randint(args.diffusion_steps, (len(batch_rows),), device=device)
            noise = torch.randn_like(x0)
            scale = alpha_bars[steps].view(-1, 1, 1)
            xt = torch.sqrt(scale) * x0 + torch.sqrt(1.0 - scale) * noise
            predicted = model(xt, steps.view(-1, 1))
            loss = F.mse_loss(predicted, noise)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite Diff-RNTraj POI loss at epoch {epoch}, length {length}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        if not losses:
            raise ValueError("No train sequences available for Diff-RNTraj POI adaptation")
        history.append(float(np.mean(losses)))
        print(f"epoch={epoch}/{args.epochs} noise_mse={history[-1]:.5f}", flush=True)

    torch_generator = torch.Generator(device=device).manual_seed(args.seed)
    lengths = sample_target_lengths(rows, args.generate, args.seed)
    routes: list[list[int] | None] = [None] * len(lengths)
    for length in sorted(set(lengths)):
        indices = [index for index, value in enumerate(lengths) if value == length]
        for start in range(0, len(indices), args.batch_size):
            selected = indices[start:start + args.batch_size]
            samples = reverse_sample(model, betas, len(selected), length, feature_dim, device, torch_generator)
            for index, sample in zip(selected, samples):
                routes[index] = decode(sample, data)

    run_dir = Path(__file__).resolve().parent / "runs" / f"ch4_diff_rntraj_poi_istanbul_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "training.json").write_text(json.dumps({
        "baseline": "diff_rntraj", "chapter": 4,
        "implementation": "POI adaptation using the checked-in Diff-RNTraj diffusion denoiser; road segments replaced with POI nodes",
        "epochs": args.epochs, "train_trajectories_seen": len(rows), "noise_mse_by_epoch": history,
        "graph_handling": "train-only directed POI transition graph constrains nearest-embedding decoding",
        "temporal_output": False,
        "time_semantics": "not generated; this adaptation models spatial POI sequences only",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_generated(data, run_dir, routes, None, model="diff_rntraj", chapter=4, seed=args.seed,
                   notes={"adaptation": "spatial-only POI graph; original road-network inputs and road-specific loss are not used"},
                   time_metric_applicable=False,
                   time_metric_note="Diff-RNTraj is evaluated on spatial metrics only, matching the Chapter 4 comparison table.")
    print(f"Diff-RNTraj POI adaptation: trained {len(rows)} trajectories; generated {len(routes)} -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
