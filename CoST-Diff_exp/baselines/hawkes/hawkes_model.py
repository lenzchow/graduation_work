"""Sparse marked exponential-Hawkes baseline for CoST-Diff sequences."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HawkesModel:
    baseline_station_ids: np.ndarray
    baseline_station_probabilities: np.ndarray
    transitions: dict[int, tuple[np.ndarray, np.ndarray]]
    event_rate_per_minute: float
    excitation_per_event: float
    decay_per_minute: float
    positive_gaps: np.ndarray


def fit_hawkes(train_sequences, train_times, vocabulary_size: int,
               decay_per_minute: float = 0.1, branching_ratio: float = 0.25) -> HawkesModel:
    if vocabulary_size < 1 or not train_sequences or len(train_sequences) != len(train_times):
        raise ValueError("non-empty, equally sized training sequence and time lists are required")
    if decay_per_minute <= 0 or not 0 <= branching_ratio < 1:
        raise ValueError("decay must be positive and branching_ratio must be in [0, 1)")
    station_counts, edges, gaps = Counter(), defaultdict(Counter), []
    for route_raw, times_raw in zip(train_sequences, train_times):
        route = [int(station) for station in route_raw]
        times = np.asarray(times_raw, dtype=float)
        if not route or len(route) != len(times) or min(route) < 0 or max(route) >= vocabulary_size:
            raise ValueError("invalid training route or route outside station vocabulary")
        if not np.isfinite(times).all() or (np.diff(times) < 0).any():
            raise ValueError("training times must be finite and nondecreasing")
        station_counts.update(route)
        for source, target in zip(route, route[1:]):
            edges[source][target] += 1
        gaps.extend(float(gap) for gap in np.diff(times) if gap > 0)
    if not gaps:
        raise ValueError("training data must contain a positive time gap")

    stations = np.asarray(sorted(station_counts), dtype=np.int64)
    probabilities = np.asarray([station_counts[int(station)] for station in stations], dtype=float)
    probabilities /= probabilities.sum()
    transitions = {}
    for source, counts in edges.items():
        targets = np.asarray(sorted(counts), dtype=np.int64)
        weights = np.asarray([counts[int(target)] for target in targets], dtype=float)
        transitions[source] = (targets, weights / weights.sum())
    # Keep the daily event intensity aligned with the observed mean count. Excitation
    # is constrained by a subcritical branching ratio to avoid explosive simulation.
    event_rate = float(np.mean([len(route) for route in train_sequences]) / 1440.0)
    if event_rate <= 0:
        raise ValueError("could not estimate a positive baseline event rate")
    return HawkesModel(stations, probabilities, transitions, event_rate,
                       branching_ratio * decay_per_minute, decay_per_minute,
                       np.asarray(gaps, dtype=float))


def generate_trajectories(model: HawkesModel, target_lengths: dict[int, int], rng):
    generated = []
    for length, count in sorted(target_lengths.items()):
        for _ in range(int(count)):
            route = [int(rng.choice(model.baseline_station_ids,
                                    p=model.baseline_station_probabilities))]
            times = [0.0]
            decayed_events = []
            while len(route) < int(length):
                elapsed = times[-1]
                decayed_events = [
                    (when, value * np.exp(-model.decay_per_minute * max(0.0, elapsed - when)))
                    for when, value in decayed_events
                ]
                excitation = sum(value for _, value in decayed_events)
                intensity = model.event_rate_per_minute + model.excitation_per_event * excitation
                # Draw inter-event time from the current Hawkes intensity, then cap
                # to the remaining daily window while reserving positive gaps.
                remaining_events = int(length) - len(route)
                max_gap = max(1e-3, 1440.0 - elapsed - (remaining_events - 1) * 1e-3)
                gap = min(float(rng.exponential(1.0 / intensity)), max_gap)
                if gap <= 0:
                    gap = 1e-3
                times.append(elapsed + gap)

                previous = route[-1]
                targets, transition_probs = model.transitions.get(
                    previous, (model.baseline_station_ids, model.baseline_station_probabilities))
                excitation_weight = min(1.0, excitation * model.excitation_per_event /
                                        max(intensity, 1e-12))
                candidate_ids = np.union1d(model.baseline_station_ids, targets)
                baseline = np.zeros(candidate_ids.size, dtype=float)
                target = np.zeros(candidate_ids.size, dtype=float)
                baseline_positions = np.searchsorted(candidate_ids, model.baseline_station_ids)
                target_positions = np.searchsorted(candidate_ids, targets)
                baseline[baseline_positions] = model.baseline_station_probabilities
                target[target_positions] = transition_probs
                mark_probs = (1.0 - excitation_weight) * baseline + excitation_weight * target
                mark_probs /= mark_probs.sum()
                route.append(int(rng.choice(candidate_ids, p=mark_probs)))
                decayed_events.append((times[-1], 1.0))
            generated.append((route, times))
    return generated
