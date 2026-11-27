"""Configuration objects shared by the data, training and evaluation scripts.

Every experiment is fully described by a JSON config produced from these dataclasses,
and every run writes its resolved config next to its outputs so results can be traced
back to exact hyperparameters.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    """Demonstration collection settings."""

    n_episodes: int = 300
    seed: int = 0
    image_size: int = 64
    max_steps: int = 70
    templates: str = "train"  # "train" | "eval" (unseen paraphrases) | "mixed"
    out_dir: str = "data"
    val_frac: float = 0.15
    test_frac: float = 0.15


@dataclass
class VLAConfig:
    """Vision-language-action policy settings.

    ``modalities`` selects the ablation:

    * ``state``      proprioception only
    * ``vision_state`` image + proprioception
    * ``full``        image + instruction + proprioception
    * ``vision_lang`` image + instruction (no proprioception)
    """

    modalities: str = "full"
    vision_dim: int = 512
    text_dim: int = 384
    proprio_dim: int = 8
    action_dim: int = 4
    hidden: int = 256
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 60
    batch_size: int = 64
    seed: int = 0
    out_dir: str = "runs/vla"
    patience: int = 12
    # The gripper is a binary decision that is 'open' on ~85% of demonstration steps, so a
    # plain MSE over four dimensions lets the policy ignore it and never close. Up-weight
    # the gripper term; this is the difference between 0% and non-zero closed-loop success.
    gripper_weight: float = 5.0

    def __post_init__(self) -> None:
        valid = {"state", "vision_state", "full", "vision_lang"}
        if self.modalities not in valid:
            raise ValueError(f"modalities must be one of {sorted(valid)}")

    @property
    def uses_vision(self) -> bool:
        return self.modalities in {"vision_state", "full", "vision_lang"}

    @property
    def uses_language(self) -> bool:
        return self.modalities in {"full", "vision_lang"}

    @property
    def uses_proprio(self) -> bool:
        return self.modalities in {"state", "vision_state", "full"}


@dataclass
class WorldModelConfig:
    """Action-conditioned state-transition model settings."""

    state_dim: int = 13
    action_dim: int = 4
    hidden: int = 128
    layers: int = 2
    lr: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 120
    batch_size: int = 256
    seed: int = 0
    out_dir: str = "runs/world_model"
    predict_delta: bool = True
    patience: int = 20


@dataclass
class EvalConfig:
    """Rollout / benchmark settings."""

    n_episodes: int = 40
    seeds: tuple[int, ...] = (101, 102, 103)
    max_steps: int = 70
    image_size: int = 64


@dataclass
class ExperimentConfig:
    """Top-level bundle written to disk for each experiment run."""

    name: str = "experiment"
    data: DataConfig = field(default_factory=DataConfig)
    vla: VLAConfig = field(default_factory=VLAConfig)
    world_model: WorldModelConfig = field(default_factory=WorldModelConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> ExperimentConfig:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            name=payload.get("name", "experiment"),
            data=DataConfig(**payload.get("data", {})),
            vla=VLAConfig(**payload.get("vla", {})),
            world_model=WorldModelConfig(**payload.get("world_model", {})),
            eval=EvalConfig(**{**payload.get("eval", {}), "seeds": tuple(payload["eval"].get("seeds", (101, 102, 103)))}),
        )
