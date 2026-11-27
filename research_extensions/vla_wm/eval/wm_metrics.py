"""World-model accuracy metrics: one-step error and multi-step rollout drift.

The drift measurement replays *recorded* action sequences open-loop through the world
model and compares them with the states MuJoCo actually produced. Because the recorded
states are MuJoCo output, this is a direct simulator comparison rather than a comparison
against a model of a model.
"""

from __future__ import annotations

import numpy as np
import torch

from vla_wm.data.dataset import EpisodeStore
from vla_wm.models.world_model import StateTransitionModel

TCP_SLICE = slice(0, 3)
CUBE_SLICES = [slice(4, 7), slice(7, 10), slice(10, 13)]


def one_step_errors(model: StateTransitionModel, states: np.ndarray, actions: np.ndarray,
                    next_states: np.ndarray) -> dict:
    with torch.no_grad():
        pred = model(torch.from_numpy(states), torch.from_numpy(actions)).numpy()
    err = pred - next_states
    cube_cols = np.concatenate([np.arange(s.start, s.stop) for s in CUBE_SLICES])
    return {
        "n": int(len(states)),
        "tcp_mae_m": float(np.abs(err[:, TCP_SLICE]).mean()),
        "tcp_rmse_m": float(np.sqrt((err[:, TCP_SLICE] ** 2).mean())),
        "cube_mae_m": float(np.abs(err[:, cube_cols]).mean()),
        "cube_rmse_m": float(np.sqrt((err[:, cube_cols] ** 2).mean())),
        "gripper_mae": float(np.abs(err[:, 3]).mean()),
        "max_abs_error_m": float(np.abs(err).max()),
    }


def multistep_drift(
    model: StateTransitionModel,
    store: EpisodeStore,
    episode_ids: np.ndarray,
    horizons: tuple[int, ...] = (1, 3, 5, 10, 20),
    max_episodes: int = 40,
) -> dict:
    """Open-loop rollout error as a function of horizon."""
    results: dict[int, list[float]] = {h: [] for h in horizons}
    cube_results: dict[int, list[float]] = {h: [] for h in horizons}
    used = 0
    for ep in episode_ids:
        if used >= max_episodes:
            break
        start, length = int(store.starts[ep]), int(store.lengths[ep])
        actions = torch.from_numpy(store.actions[start : start + length][None])
        state0 = torch.from_numpy(store.world_state[start][None])
        with torch.no_grad():
            pred = model.rollout(state0, actions)[0].numpy()
        truth = store.world_state_next[start : start + length]
        ep_ok = True
        for h in horizons:
            if h > length:
                continue
            tcp_err = np.linalg.norm(pred[h - 1, :3] - truth[h - 1, :3])
            cube_err = np.mean([
                np.linalg.norm(pred[h - 1, s] - truth[h - 1, s]) for s in CUBE_SLICES
            ])
            results[h].append(float(tcp_err))
            cube_results[h].append(float(cube_err))
        used += 1 if ep_ok else 0
    return {
        "horizons": list(horizons),
        "tcp_drift_m": {h: (float(np.mean(v)) if v else None) for h, v in results.items()},
        "cube_drift_m": {h: (float(np.mean(v)) if v else None) for h, v in cube_results.items()},
        "n_episodes": used,
    }


def replay_consistency(store: EpisodeStore, env, episode_id: int) -> float:
    """Max deviation between recorded states and a fresh MuJoCo replay of the same actions.

    Validates that the stored dataset really is MuJoCo ground truth and that the
    environment is deterministic for a given seed.
    """
    start, length = int(store.starts[episode_id]), int(store.lengths[episode_id])
    from vla_wm.language import COLORS, TaskSpec

    task = TaskSpec(
        instruction=store.episode_instructions[episode_id],
        target_color=COLORS[int(store.target_color[episode_id])],
        destination_color=COLORS[int(store.destination_color[episode_id])],
    )
    env.rng = np.random.default_rng(int(store.meta.get("seed", 0)) + episode_id)
    env.reset(task=task)
    # cube poses are part of the recorded state; re-inject them so the replay starts identically
    for i, color in enumerate(("red", "green", "blue")):
        body = env._cube_body_ids[color]
        adr = env.model.jnt_qposadr[env.model.body_jntadr[body]]
        env.data.qpos[adr : adr + 2] = store.world_state[start, 4 + 3 * i : 6 + 3 * i]
        env.data.qpos[adr + 2] = 0.02
        env.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
        env.data.qvel[:] = 0.0
    import mujoco

    mujoco.mj_forward(env.model, env.data)
    max_dev = 0.0
    for t in range(length):
        env.step(store.actions[start + t])
        state = env.world_state()
        max_dev = max(max_dev, float(np.abs(state - store.world_state_next[start + t]).max()))
    return max_dev
