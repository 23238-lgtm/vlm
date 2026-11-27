"""World-model-assisted action selection (one-step receding horizon).

The VLA policy proposes an action; the world model scores it and a small set of
alternative actions by predicting the next state and evaluating a task potential. The
lowest-cost action is executed. This is deliberately a *one-step* lookahead: it is the
cheapest configuration that can be evaluated on a CPU-only laptop, and the comparison
against the policy alone is reported honestly, whatever the outcome.

Task potential (lower is better) for predicted state ``s'``:

.. math::

    J(s') = &\\; \\lVert \\mathrm{tcp}_{xy} - \\mathrm{cube}_{xy} \\rVert
           + \\lVert \\mathrm{cube}_{xy} - \\mathrm{bin}_{xy} \\rVert
           - \\lambda_z \\, \\mathrm{cube}_z \\\\
           &+ \\lambda_c \\sum_{j \\neq i} \\lVert \\mathrm{cube}_j - \\mathrm{cube}_j^{t} \\rVert
           + \\lambda_t \\max(0, z_{\\min} - \\mathrm{cube}_z)

Term 1 pulls the gripper onto the target cube, term 2 pulls the cube into the correct
bin, term 3 rewards lifting, term 4 penalises disturbing non-target cubes (a proxy for
collisions that the state model can see) and term 5 penalises pushing the cube into
the table. All terms are computed from the predicted state, so the controller needs no
simulator access.
"""

from __future__ import annotations

import numpy as np
import torch

from vla_wm.env.scene import BIN_POSITIONS
from vla_wm.env.tabletop_env import TabletopEnv
from vla_wm.eval.rollout import Actor, LearnedVLAActor
from vla_wm.language import COLORS, TaskSpec
from vla_wm.models.world_model import StateTransitionModel

LAMBDA_LIFT = 1.0
LAMBDA_OTHER = 5.0
LAMBDA_TABLE = 25.0
MIN_CUBE_Z = 0.015


def cube_slice(color: str) -> slice:
    idx = COLORS.index(color)
    return slice(4 + 3 * idx, 7 + 3 * idx)


def task_potential(pred: np.ndarray, current: np.ndarray, task: TaskSpec) -> np.ndarray:
    """Vectorised task potential for a batch of predicted states."""
    tcp = pred[:, 0:2]
    cube = pred[:, cube_slice(task.target_color)][:, :2]
    bx, by = BIN_POSITIONS[task.destination_color]
    target_cube = cube_slice(task.target_color)
    cube_z = pred[:, target_cube.start + 2]
    current_z = current[target_cube.start + 2]

    ee_dist = np.linalg.norm(tcp - cube, axis=1)
    place_dist = np.linalg.norm(cube - np.array([bx, by]), axis=1)
    lifted = np.maximum(cube_z - current_z, 0.0)

    others = [cube_slice(c) for c in COLORS if c != task.target_color]
    disturbance = np.zeros(len(pred))
    for s in others:
        disturbance += np.linalg.norm(pred[:, s.start : s.start + 2] - current[s.start : s.start + 2], axis=1)

    table_push = np.maximum(MIN_CUBE_Z - cube_z, 0.0)
    return ee_dist + place_dist - LAMBDA_LIFT * lifted + LAMBDA_OTHER * disturbance + LAMBDA_TABLE * table_push


def candidate_actions(base: np.ndarray, n_lateral: int = 4) -> np.ndarray:
    """The policy action plus structured perturbations (all in the policy action space)."""
    base = np.clip(np.asarray(base, np.float32), -1, 1)
    cands = [base, 0.5 * base, np.clip(1.6 * base, -1, 1), np.zeros(4, np.float32)]
    angles = np.linspace(0, 2 * np.pi, n_lateral, endpoint=False)
    for ang in angles:
        lateral = np.array([0.6 * np.cos(ang), 0.6 * np.sin(ang), 0.0], np.float32)
        cands.append(np.array([*np.clip(base[:3] + lateral, -1, 1), base[3]], np.float32))
    flipped = base.copy()
    flipped[3] = -flipped[3]
    cands.append(flipped)
    cands.append(np.array([0, 0, -1.0, base[3]], np.float32))
    return np.stack(cands)


class WMAssistedActor:
    """Policy + world model + one-step task-potential arbitration."""

    name = "vla_world_model"

    def __init__(self, policy_actor: LearnedVLAActor, world_model: StateTransitionModel,
                 horizon: int = 1) -> None:
        self.policy = policy_actor
        self.world_model = world_model
        self.world_model.eval()
        self.horizon = horizon
        self.last_candidates = 0

    def reset(self) -> None:
        self.policy.reset()

    def act(self, env: TabletopEnv, obs: dict, task: TaskSpec) -> np.ndarray:
        base = self.policy.act(env, obs, task)
        candidates = candidate_actions(base)
        state = np.repeat(obs["world_state"][None], len(candidates), axis=0)
        with torch.no_grad():
            pred = self.world_model.rollout(
                torch.from_numpy(state), torch.from_numpy(candidates[:, None, :].astype(np.float32))
            )
            states = pred[:, -1].numpy()
        costs = task_potential(states, obs["world_state"], task)
        self.last_candidates = len(candidates)
        return candidates[int(np.argmin(costs))]


def make_actor(actor: Actor, world_model: StateTransitionModel | None) -> Actor:
    """Wrap a learned actor with world-model arbitration when a model is provided."""
    if world_model is None:
        return actor
    if not isinstance(actor, LearnedVLAActor):
        raise TypeError("world-model arbitration expects a LearnedVLAActor")
    return WMAssistedActor(actor, world_model)
