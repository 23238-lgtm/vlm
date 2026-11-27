"""Environment, IK and scripted-expert integration tests (short MuJoCo episodes)."""

from __future__ import annotations

import numpy as np
import pytest

from vla_wm.env.expert import ScriptedExpert
from vla_wm.env.tabletop_env import EnvConfig, TabletopEnv
from vla_wm.language import COLORS, TaskSpec, render_instruction


@pytest.fixture(scope="module")
def env():
    e = TabletopEnv(EnvConfig(image_size=32, max_steps=70), seed=0)
    yield e
    e.close()


def make_task(target: str = "red", destination: str = "blue") -> TaskSpec:
    return TaskSpec(instruction=render_instruction(target, destination),
                    target_color=target, destination_color=destination)


def test_observation_shapes(env) -> None:
    obs = env.reset(task=make_task())
    assert obs["image"].shape == (32, 32, 3)
    assert obs["image"].dtype == np.uint8
    assert obs["state"].shape == (8,)
    assert obs["world_state"].shape == (13,)
    assert set(obs["gt_objects"]) == set(COLORS)


def test_action_length_is_enforced(env) -> None:
    env.reset(task=make_task())
    with pytest.raises(ValueError):
        env.step(np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError):
        env.step(np.zeros(5, dtype=np.float32))


def test_reset_determinism_across_envs() -> None:
    a = TabletopEnv(EnvConfig(image_size=16), seed=11)
    b = TabletopEnv(EnvConfig(image_size=16), seed=11)
    c = TabletopEnv(EnvConfig(image_size=16), seed=12)
    task = make_task()
    try:
        oa, ob, oc = a.reset(task=task), b.reset(task=task), c.reset(task=task)
        assert np.array_equal(oa["world_state"], ob["world_state"])
        assert np.array_equal(oa["image"], ob["image"])
        assert not np.array_equal(oa["world_state"], oc["world_state"])
    finally:
        for e in (a, b, c):
            e.close()


def test_cubes_do_not_spawn_inside_bins(env) -> None:
    from vla_wm.env.scene import BIN_POSITIONS

    for _ in range(10):
        env.reset(task=make_task())
        for name, pos in env.cube_positions().items():
            for bin_name, (bx, by) in BIN_POSITIONS.items():
                inside = abs(pos[0] - bx) < 0.045 and abs(pos[1] - by) < 0.045
                assert not inside, f"{name} spawned inside {bin_name} bin"


def test_ik_reaches_cartesian_targets() -> None:
    """The 4-D task (position + tool pitch) must solve the reachable workspace."""
    env = TabletopEnv(EnvConfig(image_size=16, render=False), seed=0)
    try:
        targets = [
            np.array([0.16, 0.0, 0.20]),
            np.array([0.24, -0.12, 0.10]),
            np.array([0.30, 0.17, 0.06]),
            np.array([0.20, 0.20, 0.16]),
        ]
        for target in targets:
            env.ik.solve_ik(target, iterations=300)
            err = np.linalg.norm(env.ik.tcp_pos() - target)
            assert err < 0.01, f"target {target} error {err:.4f}"
            assert env.ik.tool_axis()[2] < -0.95, "tool must point down"
    finally:
        env.close()


def test_scripted_expert_solves_episodes(env) -> None:
    successes = 0
    episodes = 4
    for i in range(episodes):
        task = make_task(COLORS[i % 3], COLORS[(i + 1) % 3])
        env.reset(task=task)
        expert = ScriptedExpert()
        while not expert.done and env.episode.steps < env.config.max_steps:
            action = expert.act(env, task)
            env.step(action)
            if env.episode.success:
                break
        successes += int(env.episode.success)
        assert env.episode.steps > 0
    assert successes >= episodes - 1, f"expert succeeded {successes}/{episodes}"


def test_episode_truncates_at_max_steps(env) -> None:
    env.reset(task=make_task())
    truncated = False
    for _ in range(env.config.max_steps):
        _obs, _r, _term, truncated, _info = env.step(np.zeros(4, dtype=np.float32))
    assert truncated
    assert env.episode.steps == env.config.max_steps


def test_success_requires_released_cube(env) -> None:
    """A cube held above a bin must not count as success until the gripper opens."""
    task = make_task("red", "blue")
    env.reset(task=task)
    env.ik.solve_ik(np.array([0.30, 0.0, 0.10]))
    assert not env.episode.success
