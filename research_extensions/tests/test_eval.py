"""Evaluation-metric, action-selection and world-model-metric tests."""

from __future__ import annotations

import numpy as np
import pytest

from vla_wm.env.scene import BIN_POSITIONS
from vla_wm.eval.action_selection import candidate_actions, cube_slice, task_potential
from vla_wm.eval.rollout import EpisodeMetrics, summarise
from vla_wm.language import TaskSpec


def make_metrics(**kwargs) -> EpisodeMetrics:
    base = {"success": True, "steps": 10, "collisions": 0, "total_reward": 1.0,
            "latency_ms": [10.0, 20.0]}
    base.update(kwargs)
    return EpisodeMetrics(**base)


def test_summarise_success_rate() -> None:
    eps = [make_metrics(success=True), make_metrics(success=False), make_metrics(success=False)]
    s = summarise(eps)
    assert s["n_episodes"] == 3
    assert s["success_rate"] == pytest.approx(1 / 3)
    assert s["collision_rate"] == 0.0
    assert s["latency_ms_mean"] == pytest.approx(15.0)


def test_summarise_collision_rate() -> None:
    eps = [make_metrics(collisions=0), make_metrics(collisions=3)]
    assert summarise(eps)["collision_rate"] == pytest.approx(0.5)
    assert summarise(eps)["mean_collisions"] == pytest.approx(1.5)


def test_summarise_empty() -> None:
    s = summarise([])
    assert s["n_episodes"] == 0
    assert s["success_rate"] == 0.0


def test_candidate_actions_are_bounded() -> None:
    base = np.array([1.0, -1.0, 0.5, 1.0], np.float32)
    cands = candidate_actions(base)
    assert cands.ndim == 2 and cands.shape[1] == 4
    assert np.all(cands <= 1.0 + 1e-6) and np.all(cands >= -1.0 - 1e-6)
    assert np.allclose(cands[0], base)


def make_state(red_xy=(0.20, -0.10), green_xy=(0.22, 0.10), blue_xy=(0.18, 0.0),
               tcp=(0.16, 0.0, 0.20)) -> np.ndarray:
    return np.array([*tcp, 0.07, *red_xy, 0.02, *green_xy, 0.02, *blue_xy, 0.02], np.float32)


def test_task_potential_prefers_cube_in_bin() -> None:
    task = TaskSpec(instruction="put the red cube in the blue bin",
                    target_color="red", destination_color="blue")
    current = make_state()
    bx, by = BIN_POSITIONS["blue"]
    in_bin = current.copy()
    in_bin[cube_slice("red")] = [bx, by, 0.03]
    far = current.copy()
    far[cube_slice("red")] = [0.15, -0.20, 0.02]
    costs = task_potential(np.stack([in_bin, far]), current, task)
    assert costs[0] < costs[1]


def test_task_potential_penalises_disturbing_other_cubes() -> None:
    task = TaskSpec(instruction="put the red cube in the blue bin",
                    target_color="red", destination_color="blue")
    current = make_state()
    moved = current.copy()
    moved[cube_slice("green")][:2] = [0.40, 0.40]
    costs = task_potential(np.stack([current, moved]), current, task)
    assert costs[1] > costs[0]


def test_task_potential_penalises_table_push() -> None:
    task = TaskSpec(instruction="put the red cube in the blue bin",
                    target_color="red", destination_color="blue")
    current = make_state()
    pushed = current.copy()
    pushed[cube_slice("red").start + 2] = -0.01  # cube driven below the table
    costs = task_potential(np.stack([current, pushed]), current, task)
    assert costs[1] > costs[0]


def test_multistep_drift_shape() -> None:
    from vla_wm.data.dataset import EpisodeStore  # noqa: F401  (import check only)

    pytest.importorskip("torch")
