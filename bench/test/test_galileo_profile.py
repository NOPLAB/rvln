"""Check the versioned Galileo route contract and shortest path geometry."""

import json
import math
from pathlib import Path
import runpy

import pytest


BENCH = Path(__file__).resolve().parents[1]


def test_galileo_episode_contract():
    bundle = json.loads((BENCH / "episodes/galileo.json").read_text())
    assert bundle["dataset"]["license"] == "CC BY 4.0"
    episodes = bundle["episodes"]
    assert 4 <= len(episodes) <= 6
    assert len({e["id"] for e in episodes}) == len(episodes)
    for episode in episodes:
        start, goal = episode["start_xyyaw"], episode["goal_xy"]
        assert len(start) == 3 and len(goal) == 2
        assert episode["goal_radius_m"] == 0.5
        assert episode["shortest_m"] >= math.dist(start[:2], goal) - 0.5 - 1e-6
        assert episode["min_straight_clearance_m"] >= bundle["dataset"]["inflation_m"]
        assert episode["text"]


def test_galileo_astar_forbids_corner_cutting():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("yaml")
    fn = runpy.run_path(str(BENCH / "scripts/build_galileo_episodes.py"))["shortest"]
    grid = np.array([[True, False], [False, True]])
    with pytest.raises(ValueError, match="Unreachable"):
        fn(grid, (0.5, 1.5), (1.5, 0.5), 0, 1, (0, 0))
    assert fn(np.ones((2, 2), dtype=bool), (0.5, 1.5), (1.5, 0.5), 0, 1, (0, 0)) == math.sqrt(2)
