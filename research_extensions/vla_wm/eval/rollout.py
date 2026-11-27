"""Closed-loop evaluation of policies in the MuJoCo environment.

Actors all share ``act(env, obs, task) -> action`` so the scripted baseline, the learned
VLA and the world-model-assisted controller are measured by exactly the same code path.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from vla_wm.env.expert import ScriptedExpert
from vla_wm.env.tabletop_env import TabletopEnv
from vla_wm.language import TaskSpec
from vla_wm.models.vla import VLAPolicy


class Actor(Protocol):
    name: str

    def reset(self) -> None: ...

    def act(self, env: TabletopEnv, obs: dict, task: TaskSpec) -> np.ndarray: ...


@dataclass
class EpisodeMetrics:
    success: bool
    steps: int
    collisions: int
    total_reward: float
    latency_ms: list[float] = field(default_factory=list)
    instruction: str = ""
    target_color: str = ""
    destination_color: str = ""


def run_episode(actor: Actor, env: TabletopEnv, task: TaskSpec,
                max_steps: int | None = None) -> EpisodeMetrics:
    """Run one closed-loop episode and collect task metrics + per-step policy latency."""
    obs = env.reset(task=task)
    actor.reset()
    limit = max_steps or env.config.max_steps
    total_reward = 0.0
    latencies: list[float] = []
    while env.episode.steps < limit:
        t0 = time.perf_counter()
        action = actor.act(env, obs, task)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        obs, reward, terminated, truncated, _info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    return EpisodeMetrics(
        success=bool(env.episode.success),
        steps=int(env.episode.steps),
        collisions=int(env.episode.collisions),
        total_reward=float(total_reward),
        latency_ms=latencies,
        instruction=task.instruction,
        target_color=task.target_color,
        destination_color=task.destination_color,
    )


def summarise(episodes: list[EpisodeMetrics]) -> dict:
    """Aggregate metrics over episodes, including latency percentiles."""
    latencies = [x for e in episodes for x in e.latency_ms]
    return {
        "n_episodes": len(episodes),
        "success_rate": float(np.mean([e.success for e in episodes])) if episodes else 0.0,
        "mean_steps": float(np.mean([e.steps for e in episodes])) if episodes else 0.0,
        "mean_collisions": float(np.mean([e.collisions for e in episodes])) if episodes else 0.0,
        "collision_rate": float(np.mean([e.collisions > 0 for e in episodes])) if episodes else 0.0,
        "latency_ms_mean": float(np.mean(latencies)) if latencies else 0.0,
        "latency_ms_p95": float(np.percentile(latencies, 95)) if latencies else 0.0,
    }


class ExpertActor:
    """Privileged scripted baseline (reads cube poses from the simulator)."""

    name = "scripted_expert"

    def __init__(self) -> None:
        self.expert = ScriptedExpert()

    def reset(self) -> None:
        self.expert.reset()

    def act(self, env: TabletopEnv, obs: dict, task: TaskSpec) -> np.ndarray:
        return self.expert.act(env, task)


class LearnedVLAActor:
    """The trained policy, wrapping the frozen encoders + fusion head."""

    name = "vla_policy"

    def __init__(self, model: VLAPolicy, vision_encoder=None, text_encoder=None,
                 device: str = "cpu") -> None:
        self.model = model
        self.model.eval()
        self.cfg = model.config
        self.vision_encoder = vision_encoder
        self.text_encoder = text_encoder
        self.device = device
        self._text_cache: dict[str, np.ndarray] = {}

    def reset(self) -> None:
        pass

    def _text_vector(self, instruction: str) -> np.ndarray:
        if instruction not in self._text_cache:
            from vla_wm.language import parse_instruction

            if self.text_encoder.name == "task_spec_onehot":
                spec = parse_instruction(instruction)
                self._text_cache[instruction] = self.text_encoder.encode([instruction], [spec])[0]
            else:
                self._text_cache[instruction] = self.text_encoder.encode([instruction])[0]
        return self._text_cache[instruction]

    def act(self, env: TabletopEnv, obs: dict, task: TaskSpec) -> np.ndarray:
        import torch

        kwargs = {}
        if self.cfg.uses_vision:
            feats = self.vision_encoder.encode(obs["image"])[None]
            kwargs["vision"] = torch.from_numpy(feats)
        if self.cfg.uses_language:
            kwargs["text"] = torch.from_numpy(self._text_vector(task.instruction)[None])
        if self.cfg.uses_proprio:
            kwargs["proprio"] = torch.from_numpy(obs["state"][None])
        with torch.no_grad():
            action = self.model(**kwargs).numpy()[0]
        return np.clip(action, -1.0, 1.0).astype(np.float32)


def load_policy_bundle(run_dir: str, text_backend: str = "minilm") -> LearnedVLAActor:
    """Rebuild a :class:`LearnedVLAActor` from a training run directory."""
    from vla_wm.models.encoders import MiniLMTextEncoder, SpecTextEncoder, VisionEncoder

    model = VLAPolicy.load(f"{run_dir}/policy.pt")
    vision = VisionEncoder() if model.config.uses_vision else None
    text = SpecTextEncoder() if text_backend == "spec" else MiniLMTextEncoder()
    return LearnedVLAActor(model, vision, text)
