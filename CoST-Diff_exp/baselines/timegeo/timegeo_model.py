"""CoST-Diff-specific EPR/TimeGeo-style spatial and temporal generator."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TimeGeoModel:
    coordinates: np.ndarray
    initial_stations: np.ndarray
    initial_probabilities: np.ndarray
    home_stations: np.ndarray
    home_probabilities: np.ndarray
    start_minute_samples: np.ndarray
    station_popularity: np.ndarray
    activity_by_slot: np.ndarray
    gaps_by_slot: tuple[np.ndarray, ...]
    rho: float = 0.6
    gamma: float = 0.41
    alpha: float = 1.86


def fit_timegeo(train_sequences, train_times, coordinates, start_minutes,
                rho=0.6, gamma=0.41, alpha=1.86) -> TimeGeoModel:
    n_stations = len(coordinates)
    if n_stations == 0:
        raise ValueError("coordinates must cover a non-empty station vocabulary")
    if not train_sequences or len(train_sequences) != len(train_times) or len(train_sequences) != len(start_minutes):
        raise ValueError("non-empty sequence, time, and start-minute lists must have equal lengths")
    coords = np.asarray(coordinates, dtype=float)
    if coords.shape != (n_stations, 2) or not np.isfinite(coords).all():
        raise ValueError("coordinates must be finite latitude/longitude pairs")

    starts, station_counts, homes = Counter(), Counter(), Counter()
    slot_gaps = [[] for _ in range(144)]
    for route_raw, times_raw, start in zip(train_sequences, train_times, start_minutes):
        route = [int(station) for station in route_raw]
        times = np.asarray(times_raw, dtype=float)
        if not route or len(route) != len(times) or min(route) < 0 or max(route) >= n_stations:
            raise ValueError("invalid training route or route outside station vocabulary")
        if not np.isfinite(times).all() or (np.diff(times) < 0).any():
            raise ValueError("training times must be finite and nondecreasing")
        starts[route[0]] += 1
        station_counts.update(route)
        homes[Counter(route).most_common(1)[0][0]] += 1
        for left, right in zip(times, times[1:]):
            gap = float(right - left)
            if gap <= 0:
                continue
            minute_of_day = (float(start) + float(left)) % 1440
            slot_gaps[min(143, int(minute_of_day // 10))].append(gap)
    if not station_counts or not any(slot_gaps):
        raise ValueError("training routes must contain stations and at least one positive gap")

    def probs(counts):
        indices = np.asarray(sorted(counts), dtype=np.int64)
        weights = np.asarray([counts[int(i)] for i in indices], dtype=float)
        return indices, weights / weights.sum()

    slot_counts = np.asarray([len(values) for values in slot_gaps], dtype=float)
    activity = slot_counts / max(1.0, slot_counts.max())
    overall_gaps = np.asarray([gap for values in slot_gaps for gap in values], dtype=float)
    fitted_gaps = tuple(np.asarray(values if values else overall_gaps, dtype=float) for values in slot_gaps)
    start_ids, start_probs = probs(starts)
    home_ids, home_probs = probs(homes)
    popularity = np.asarray([station_counts.get(i, 0) for i in range(n_stations)], dtype=float)
    popularity /= popularity.sum()
    return TimeGeoModel(coords, start_ids, start_probs, home_ids, home_probs,
                        np.asarray(start_minutes, dtype=float), popularity, activity,
                        fitted_gaps, rho, gamma, alpha)


def _sample_gap(model, minute, rng):
    slot = min(143, int((minute % 1440) // 10))
    return max(1e-3, float(rng.choice(model.gaps_by_slot[slot])))


def _epr_next(model, current, home, visit_counts, minute, rng):
    explored = np.flatnonzero(visit_counts > 0).tolist()
    slot = min(143, int((minute % 1440) // 10))
    rhythm = 0.5 + 0.5 * model.activity_by_slot[slot]
    p_explore = min(1.0, model.rho * (max(1, len(explored)) ** -model.gamma) * rhythm)
    unvisited = [i for i, count in enumerate(visit_counts) if count == 0 and i != home]
    if unvisited and rng.random() < p_explore:
        distances = np.linalg.norm(model.coordinates[unvisited] - model.coordinates[current], axis=1)
        rank = np.argsort(np.argsort(distances)) + 1
        weights = rank.astype(float) ** (-model.alpha)
        weights *= np.maximum(model.station_popularity[unvisited], 1e-12) ** 0.25
        return int(rng.choice(unvisited, p=weights / weights.sum()))
    candidates = [i for i, count in enumerate(visit_counts) if count > 0]
    if not candidates:
        return home
    weights = np.asarray([visit_counts[i] for i in candidates], dtype=float)
    return int(rng.choice(candidates, p=weights / weights.sum()))


def generate_trajectories(model: TimeGeoModel, target_lengths: dict[int, int], rng):
    generated = []
    for length, count in sorted(target_lengths.items()):
        for _ in range(int(count)):
            current = int(rng.choice(model.initial_stations, p=model.initial_probabilities))
            home = int(rng.choice(model.home_stations, p=model.home_probabilities))
            route, times = [current], [0.0]
            visits = np.zeros(len(model.station_popularity), dtype=float)
            visits[current] += 1
            start_minute = float(rng.choice(model.start_minute_samples))
            while len(route) < int(length):
                gap = _sample_gap(model, start_minute + times[-1], rng)
                remaining_events = int(length) - len(route)
                gap = min(gap, max(1e-3, 1440.0 - times[-1] - (remaining_events - 1) * 1e-3))
                # TimeGeo's daily rhythm increases return-to-home probability at night.
                clock = (start_minute + times[-1] + gap) % 1440
                if current != home and (clock >= 20 * 60 or clock < 5 * 60) and rng.random() < 0.5:
                    following = home
                else:
                    following = _epr_next(model, current, home, visits, clock, rng)
                route.append(following)
                times.append(times[-1] + gap)
                visits[following] += 1
                current = following
            generated.append((route, times))
    return generated
