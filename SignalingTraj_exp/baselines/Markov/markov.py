"""Empirical first-order Markov model for station-sequence generation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

import numpy as np

MIN_INTERVAL_MINUTES = 1e-3


@dataclass(frozen=True)
class MarkovModel:
    vocabulary_size: int
    initial_stations: np.ndarray
    initial_probabilities: np.ndarray
    transitions: dict[int, tuple[np.ndarray, np.ndarray]]
    fallback_stations: np.ndarray
    fallback_probabilities: np.ndarray
    gap_pool: np.ndarray


def fit_markov(train_sequences, train_times, vocabulary_size: int) -> MarkovModel:
    """Estimate initial, transition, fallback, and gap distributions from train data."""
    if vocabulary_size < 1:
        raise ValueError("vocabulary_size must be positive")
    if len(train_sequences) != len(train_times) or not train_sequences:
        raise ValueError("train_sequences and train_times must have equal non-zero lengths")

    initial_counts = Counter()
    transition_counts = Counter()
    station_counts = Counter()
    gap_values = []

    for sequence, times in zip(train_sequences, train_times):
        if len(sequence) == 0 or len(sequence) != len(times):
            raise ValueError("each training sequence must be non-empty and match its time sequence")
        stations = []
        for station in sequence:
            try:
                station_id = int(station)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"invalid station ID: {station!r}") from exc
            if station_id != station or not 0 <= station_id < vocabulary_size:
                raise ValueError(f"station ID out of vocabulary: {station!r}")
            stations.append(station_id)

        timestamps = np.asarray(times, dtype=np.float64)
        if not np.all(np.isfinite(timestamps)) or np.any(np.diff(timestamps) < 0):
            raise ValueError("training times must be finite and nondecreasing")

        initial_counts[stations[0]] += 1
        station_counts.update(stations)
        transition_counts.update(zip(stations, stations[1:]))
        gap_values.extend(float(gap) for gap in np.diff(timestamps) if gap > 0)

    if not gap_values:
        raise ValueError("training data contains no positive inter-event gaps")

    transitions = {}
    rows = {}
    for (source, target), count in transition_counts.items():
        rows.setdefault(source, Counter())[target] += count
    for source, counts in rows.items():
        stations = np.asarray(sorted(counts), dtype=np.int64)
        probabilities = np.asarray([counts[station] for station in stations], dtype=np.float64)
        probabilities /= probabilities.sum()
        transitions[source] = (stations, probabilities)

    initial_stations = np.asarray(sorted(initial_counts), dtype=np.int64)
    initial_probabilities = np.asarray(
        [initial_counts[station] for station in initial_stations], dtype=np.float64
    )
    initial_probabilities /= initial_probabilities.sum()

    fallback_stations = np.asarray(sorted(station_counts), dtype=np.int64)
    fallback_probabilities = np.asarray(
        [station_counts[station] for station in fallback_stations], dtype=np.float64
    )
    fallback_probabilities /= fallback_probabilities.sum()

    return MarkovModel(
        vocabulary_size=vocabulary_size,
        initial_stations=initial_stations,
        initial_probabilities=initial_probabilities,
        transitions=transitions,
        fallback_stations=fallback_stations,
        fallback_probabilities=fallback_probabilities,
        gap_pool=np.asarray(gap_values, dtype=np.float64),
    )


def generate_trajectories(
    model: MarkovModel,
    target_lengths: dict[int, int],
    rng: np.random.Generator,
    day_minutes: float = 1440.0,
) -> list[tuple[list[int], list[float]]]:
    """Sample station sequences and inter-event minutes at requested lengths."""
    if not math.isfinite(day_minutes) or day_minutes <= 0:
        raise ValueError("day_minutes must be finite and positive")

    generated = []
    for raw_length, raw_amount in sorted(target_lengths.items()):
        length, amount = int(raw_length), int(raw_amount)
        if length != raw_length or amount != raw_amount or length < 1 or amount < 0:
            raise ValueError("target lengths must be positive integers with nonnegative counts")
        if length > 1 and day_minutes < (length - 1) * MIN_INTERVAL_MINUTES:
            raise ValueError("day_minutes is too short for the requested trajectory length")

        for _ in range(amount):
            first = int(rng.choice(model.initial_stations, p=model.initial_probabilities))
            sequence = [first]
            times = [0.0]

            while len(sequence) < length:
                current = sequence[-1]
                stations, probabilities = model.transitions.get(
                    current, (model.fallback_stations, model.fallback_probabilities)
                )
                sequence.append(int(rng.choice(stations, p=probabilities)))

                remaining_gaps = length - len(sequence)
                max_gap = max(
                    MIN_INTERVAL_MINUTES,
                    day_minutes - times[-1] - remaining_gaps * MIN_INTERVAL_MINUTES,
                )
                gap = min(float(rng.choice(model.gap_pool)), max_gap)
                times.append(times[-1] + gap)

            generated.append((sequence, times))

    return generated
