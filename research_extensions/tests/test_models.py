"""Model-shape, checkpoint and world-model-rollout tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vla_wm.config import VLAConfig, WorldModelConfig
from vla_wm.models.vla import VLAPolicy
from vla_wm.models.world_model import StateTransitionModel

MODALITIES = ["state", "vision_state", "vision_lang", "full"]


@pytest.mark.parametrize("modalities", MODALITIES)
def test_vla_forward_shapes(modalities: str) -> None:
    cfg = VLAConfig(modalities=modalities, hidden=64)
    model = VLAPolicy(cfg)
    batch = 5
    kwargs = {}
    if cfg.uses_vision:
        kwargs["vision"] = torch.randn(batch, cfg.vision_dim)
    if cfg.uses_language:
        kwargs["text"] = torch.randn(batch, cfg.text_dim)
    if cfg.uses_proprio:
        kwargs["proprio"] = torch.randn(batch, cfg.proprio_dim)
    out = model(**kwargs)
    assert out.shape == (batch, cfg.action_dim)
    assert torch.all(out.abs() <= 1.0), "tanh head must bound actions to [-1, 1]"


def test_vla_missing_modality_raises() -> None:
    model = VLAPolicy(VLAConfig(modalities="full", hidden=32))
    with pytest.raises(ValueError, match="vision input required"):
        model(proprio=torch.zeros(1, 8))


def test_vla_checkpoint_roundtrip(tmp_path) -> None:
    cfg = VLAConfig(modalities="vision_state", hidden=32)
    model = VLAPolicy(cfg).eval()  # dropout must be off to compare outputs
    x = torch.randn(2, cfg.vision_dim)
    p = torch.randn(2, cfg.proprio_dim)
    before = model(vision=x, proprio=p).detach()
    path = tmp_path / "policy.pt"
    model.save(path, extra={"note": "test"})
    loaded = VLAPolicy.load(path)
    after = loaded(vision=x, proprio=p).detach()
    assert torch.allclose(before, after, atol=1e-6)
    assert loaded.config.modalities == "vision_state"


def test_world_model_predicts_delta() -> None:
    cfg = WorldModelConfig(state_dim=13, action_dim=4, hidden=32)
    model = StateTransitionModel(cfg)
    state = torch.zeros(3, 13)
    action = torch.zeros(3, 4)
    out = model(state, action)
    assert out.shape == (3, 13)
    # a model initialised at ~0 delta must return (almost) the input state
    assert torch.allclose(out, state, atol=0.2)


def test_world_model_rollout_shape() -> None:
    cfg = WorldModelConfig(state_dim=13, action_dim=4, hidden=32, layers=1)
    model = StateTransitionModel(cfg)
    state = torch.zeros(2, 13)
    actions = torch.zeros(2, 7, 4)
    traj = model.rollout(state, actions)
    assert traj.shape == (2, 7, 13)


def test_world_model_checkpoint_roundtrip(tmp_path) -> None:
    cfg = WorldModelConfig(state_dim=13, action_dim=4, hidden=16, epochs=1)
    model = StateTransitionModel(cfg)
    state, action = torch.randn(4, 13), torch.randn(4, 4)
    before = model(state, action).detach()
    path = tmp_path / "wm.pt"
    model.save(path)
    loaded = StateTransitionModel.load(path)
    assert torch.allclose(before, loaded(state, action).detach(), atol=1e-6)


def test_world_model_state_dim_mismatch_raises() -> None:
    model = StateTransitionModel(WorldModelConfig(state_dim=13, action_dim=4, hidden=16))
    with pytest.raises(RuntimeError):
        model(torch.zeros(1, 12), torch.zeros(1, 4))


def test_action_head_is_small() -> None:
    """Guard against accidentally training a large model on a 6 GB laptop."""
    model = VLAPolicy(VLAConfig(modalities="full", hidden=256))
    assert model.n_trainable < 500_000, model.n_trainable
    assert np.isfinite(sum(p.abs().sum().item() for p in model.parameters()))
