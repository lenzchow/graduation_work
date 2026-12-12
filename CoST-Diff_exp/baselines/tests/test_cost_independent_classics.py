from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
for name in ("markov", "timegeo", "hawkes"):
    sys.path.insert(0, str(BASE / name))

from split_data import OperatorData, write_generated, validate_target_lengths
from markov_model import fit_markov, generate_trajectories as generate_markov
from timegeo_model import fit_timegeo, generate_trajectories as generate_timegeo
from hawkes_model import fit_hawkes, generate_trajectories as generate_hawkes


SEQUENCES = [[0, 1, 2, 1], [0, 1, 0, 2], [2, 1, 2, 0], [0, 2, 1, 0]]
TIMES = [[0.0, 5.0, 13.0, 21.0], [0.0, 6.0, 12.0, 19.0],
         [0.0, 4.0, 11.0, 20.0], [0.0, 5.0, 10.0, 18.0]]
TARGETS = {3: 2, 4: 3}


def _assert_release(generator, model):
    generated = generator(model, TARGETS, np.random.default_rng(7))
    validate_target_lengths(generated, TARGETS)
    assert len(generated) == sum(TARGETS.values())
    for route, times in generated:
        assert len(route) == len(times)
        assert all(0 <= station < 3 for station in route)
        assert times[0] == 0
        assert times[-1] <= 1440
        assert all(right >= left for left, right in zip(times, times[1:]))


def test_cost_markov_generates_training_length_quotas():
    model = fit_markov(SEQUENCES, TIMES, vocabulary_size=3)
    _assert_release(generate_markov, model)


def test_cost_timegeo_generates_training_length_quotas():
    coordinates = [(0.0, 0.0), (0.01, 0.0), (0.02, 0.01)]
    model = fit_timegeo(SEQUENCES, TIMES, coordinates, [480, 500, 520, 540])
    _assert_release(generate_timegeo, model)


def test_cost_hawkes_generates_training_length_quotas():
    model = fit_hawkes(SEQUENCES, TIMES, vocabulary_size=3)
    _assert_release(generate_hawkes, model)


def test_cost_classic_release_uses_costdiff_text_format(tmp_path):
    data = OperatorData(
        train_sequences=SEQUENCES, train_times=TIMES, train_users=["u"] * 4,
        train_start_minutes=[480.0] * 4, target_lengths={4: 4},
        index_to_station={"0": "s0", "1": "s1", "2": "s2"},
        index_to_areacode={"0": "A", "1": "B", "2": "A"},
        index_to_lat_lon={"0": (0.0, 0.0), "1": (0.01, 0.0), "2": (0.02, 0.01)},
    )
    count = write_generated(tmp_path, [([0, 1], [0.0, 5.0])], data)
    output = (tmp_path / "0.txt").read_text()
    assert count == 1
    assert "#, trajectory num :0" in output
    assert "A, 0.0, 0.0, 0, 0.0, 5.0" in output
    assert "B, 0.01, 0.0, 1, 5.0, 0.0" in output
