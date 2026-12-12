"""Regression tests for the Isaac harness and its scorer without a simulator."""

import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if not SCRIPTS.is_dir():
    SCRIPTS = Path(__file__).parent


def test_failed_primitive_is_unscored(tmp_path):
    """A partial result from a failed container cannot populate score means."""
    d = tmp_path / "runs/cma/c01-0-1"
    d.mkdir(parents=True)
    (d / "result.json").write_text(
        json.dumps(
            dict(
                episode="c01",
                seed=0,
                steps=3,
                success=True,
                spl=0.95,
                path_length_m=2.1,
                final_distance_m=0.25,
                timeout=True,
                latencies_ms=[12],
                stop_reason="timeout",
                error="TimeoutError('primitive motion deadline or stale ground-truth pose')",
            )
        )
    )
    (d / "container_exit.txt").write_text("1\n")
    models = tmp_path / "models.json"
    models.write_text('{"cma":{"label":"CMA"}}')
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "summarize_isaac_galileo.py"),
            str(tmp_path / "runs"),
            str(models),
            str(tmp_path),
            "--jobs",
            "1",
        ],
        check=True,
    )
    data = json.loads((tmp_path / "summary.json").read_text())
    assert data["groups"][0]["n_runs"] == 0
    assert data["groups"][0]["success_rate"] is None
    assert data["runs"][0]["end_reason"] == "harness_error"


def load_runner():
    spec = importlib.util.spec_from_file_location("runner", SCRIPTS / "run_isaac_closed_loop.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


@pytest.mark.parametrize("episode", ["c01", "g01", "g02", "g03", "g04"])
def test_scored_budget_defaults_are_independent_of_scene_and_controller(episode):
    runner = load_runner()
    for controller in ([], ["--waypoint-pd"]):
        args = runner.parse_args(["episodes.json", episode, "world", "robot", "out", *controller])
        assert args.drive_budget
        assert args.max_sim_seconds == 120
        assert args.max_actions == 20
        assert args.wall_seconds == 480


def test_deadlines_use_drive_budget_and_distinguish_stale_pose():
    """Inferred wall delays and episode budget are not primitive errors."""
    runner = load_runner()
    assert runner.motion_end(120, 119, 1.0, 120) is None
    assert runner.motion_end(120, 120, 0.1, 120) == "sim_time_limit"
    with pytest.raises(TimeoutError, match="Ground-truth pose stale"):
        runner.motion_end(12, 5, 2.1, 120)


def test_goal_evaluation_and_calibrated_turn_tolerance():
    """The opt-in protocol accepts a 2.3 degree residual like RaspiCat."""
    runner = load_runner()
    assert runner.primitive_turn_complete(0.04, 0.52, evaluator=True)
    assert not runner.primitive_turn_complete(0.04, 0.52, evaluator=False)
    assert runner.in_goal((2.10, 0.05, 0), (2.35, 0), 0.30)
    assert not runner.in_goal((1.90, 0.05, 0), (2.35, 0), 0.30)


@pytest.mark.parametrize(
    ("target", "finish", "expected"),
    [
        ((1.0, 0.0), (0.525, 0.0, 0.0), False),
        ((1.0, 0.0), (0.970, 0.0, 0.025), True),
        ((1.0, 0.0), (1.060, 0.0, 0.0), False),
        ((0.0, math.pi / 2), (0.0, 0.0, math.radians(88)), True),
        ((0.0, -math.pi / 2), (0.0, 0.0, math.radians(-86)), False),
        ((0.0, -math.pi / 2), (0.0, 0.0, math.radians(-91)), True),
        ((0.0, -math.pi / 2), (0.0, 0.0, math.radians(90)), False),
    ],
)
def test_motion_gate_scores_settled_signed_displacement(target, finish, expected):
    runner = load_runner()
    assert runner.motion_gate((0.0, 0.0, 0.0), finish, *target)["passed"] is expected


def test_motion_gate_uses_start_frame_and_wraps_heading():
    runner = load_runner()
    outcome = runner.motion_gate(
        (3.0, 4.0, math.radians(179)),
        (3.0, 4.0, math.radians(-91)),
        0.0,
        math.pi / 2,
    )
    assert outcome["passed"]
    assert outcome["measured_yaw_deg"] == pytest.approx(90.0)


def test_forward_primitive_requires_distance_and_heading():
    runner = load_runner()
    assert not runner.forward_complete(0.03, 1.0, 0.0)
    assert not runner.forward_complete(0.01, 1.0, math.radians(9))
    assert runner.forward_complete(0.01, 1.0, math.radians(1))


def test_command_cadence_does_not_fill_motor_queue_before_enable():
    runner = load_runner()
    assert not runner.command_due(False, False, False, 10)
    assert not runner.command_due(False, True, False, 10)
    assert runner.command_due(True, True, False, 0.0)
    assert runner.command_due(True, False, True, 0.0)
    assert not runner.command_due(True, True, True, 0.02)
    assert runner.command_due(True, True, True, 0.05)
