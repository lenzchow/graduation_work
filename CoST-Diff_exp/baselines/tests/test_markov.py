import sys
from pathlib import Path

import numpy as np
import pytest

MARKOV_DIR = Path(__file__).resolve().parents[3] / "SignalingTraj_exp" / "baselines" / "Markov"
sys.path.insert(0, str(MARKOV_DIR))

from markov import fit_markov, generate_trajectories


def test_fit_uses_empirical_initial_and_transition_distributions():
    model = fit_markov([[0, 1, 0], [0, 2]], [[0, 1, 2], [0, 2]], 3)

    assert model.initial_stations.tolist() == [0]
    assert model.initial_probabilities.tolist() == [1.0]
    next_stations, probabilities = model.transitions[0]
    assert next_stations.tolist() == [1, 2]
    assert probabilities.tolist() == [0.5, 0.5]
    assert model.transitions[1][0].tolist() == [0]


def test_dead_end_uses_global_station_frequency_fallback():
    model = fit_markov([[0, 1]], [[0, 1]], 2)
    generated = generate_trajectories(model, {3: 1}, np.random.default_rng(3))

    assert generated[0][0][:2] == [0, 1]
    assert generated[0][0][2] in {0, 1}


def test_generation_matches_requested_lengths_and_is_reproducible():
    model = fit_markov([[0, 1, 0], [0, 2]], [[0, 1, 2], [0, 2]], 3)
    targets = {2: 2, 4: 1}

    first = generate_trajectories(model, targets, np.random.default_rng(42))
    second = generate_trajectories(model, targets, np.random.default_rng(42))

    assert first == second
    assert [len(sequence) for sequence, _ in first] == [2, 2, 4]
    for sequence, times in first:
        assert all(0 <= station < 3 for station in sequence)
        assert times[0] == 0
        assert all(np.isfinite(times))
        assert all(right >= left for left, right in zip(times, times[1:]))
        assert times[-1] <= 1440


@pytest.mark.parametrize(
    "sequences,times,vocabulary_size",
    [
        ([[0, 1]], [], 2),
        ([[0, 2]], [[0, 1]], 2),
        ([[0, 1]], [[0, 0]], 2),
    ],
)
def test_fit_rejects_invalid_training_data(sequences, times, vocabulary_size):
    with pytest.raises(ValueError):
        fit_markov(sequences, times, vocabulary_size)
