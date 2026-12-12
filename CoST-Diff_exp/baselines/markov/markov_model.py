"""CoST-Diff-specific empirical first-order Markov baseline."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MarkovModel:
    initial_stations: np.ndarray
    initial_probabilities: np.ndarray
    transitions: dict[int, tuple[np.ndarray, np.ndarray]]
    fallback_stations: np.ndarray
    fallback_probabilities: np.ndarray
    positive_gaps: np.ndarray


def fit_markov(train_sequences, train_times, vocabulary_size: int) -> MarkovModel:
    if vocabulary_size < 1 or not train_sequences or len(train_sequences) != len(train_times):
        raise ValueError("non-empty, equally sized training sequence and time lists are required")
    starts, station_counts, edges, gaps = Counter(), Counter(), defaultdict(Counter), []
    for sequence, times in zip(train_sequences, train_times):
        if not sequence or len(sequence) != len(times):
            raise ValueError("each non-empty sequence must match its timestamps")
        route = [int(value) for value in sequence]
        if any(value < 0 or value >= vocabulary_size for value in route):
            raise ValueError("training station outside vocabulary")
        clock = np.asarray(times, dtype=float)
        if not np.isfinite(clock).all() or (np.diff(clock) < 0).any():
            raise ValueError("training timestamps must be finite and nondecreasing")
        starts[route[0]] += 1
        station_counts.update(route)
        for source, target in zip(route, route[1:]):
            edges[source][target] += 1
        gaps.extend(float(gap) for gap in np.diff(clock) if gap > 0)
    if not gaps:
        raise ValueError("training data must contain a positive time gap")

    def distribution(counts):
        ids = np.asarray(sorted(counts), dtype=np.int64)
        probs = np.asarray([counts[int(key)] for key in ids], dtype=float)
        return ids, probs / probs.sum()

    transitions = {source: distribution(counts) for source, counts in edges.items()}
    initial_ids, initial_probs = distribution(starts)
    fallback_ids, fallback_probs = distribution(station_counts)
    return MarkovModel(initial_ids, initial_probs, transitions, fallback_ids,
                       fallback_probs, np.asarray(gaps, dtype=float))


def generate_trajectories(model: MarkovModel, target_lengths: dict[int, int], rng):
    generated = []
    for length, count in sorted(target_lengths.items()):
        for _ in range(int(count)):
            route = [int(rng.choice(model.initial_stations, p=model.initial_probabilities))]
            while len(route) < int(length):
                ids, probs = model.transitions.get(
                    route[-1], (model.fallback_stations, model.fallback_probabilities))
                route.append(int(rng.choice(ids, p=probs)))
            gaps = rng.choice(model.positive_gaps, size=max(0, int(length) - 1), replace=True)
            times = [0.0]
            for index, gap in enumerate(gaps):
                remaining = len(gaps) - index
                bounded = min(float(gap), max(1e-3, 1440.0 - times[-1] - (remaining - 1) * 1e-3))
                times.append(times[-1] + max(1e-3, bounded))
            generated.append((route, times))
    return generated
