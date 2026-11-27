"""Behaviour cloning of the scripted expert into the VLA policy.

Trains only the fusion MLP + action head on top of frozen encoders. Splits are made per
episode (never per step), so validation/test scores measure generalisation to unseen
layouts rather than to unseen timesteps of the same trajectory.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from vla_wm.config import VLAConfig
from vla_wm.data.dataset import EpisodeStore, VLADataset, expand_to_samples
from vla_wm.data.features import load_or_build_features
from vla_wm.models.encoders import MiniLMTextEncoder, SpecTextEncoder, VisionEncoder
from vla_wm.models.vla import VLAPolicy, write_model_card


def _tensors(store: EpisodeStore, features: dict, episode_ids: np.ndarray, cfg: VLAConfig):
    """Build (vision, text, proprio, actions) arrays for a set of episode ids."""
    idx = store.sample_indices(episode_ids)
    vision = expand_to_samples(features["vision"], store, episode_ids) if cfg.uses_vision else None
    text = expand_to_samples(features["text"], store, episode_ids) if cfg.uses_language else None
    return vision, text, store.proprio[idx], store.actions[idx]


def train_vla(
    data_dir: str | Path = "data",
    config: VLAConfig | None = None,
    text_backend: str = "minilm",
    out_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict:
    """Train the policy and return its metrics dict (also written to ``out_dir``)."""
    cfg = config or VLAConfig()
    out = Path(out_dir or cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    store = EpisodeStore(data_dir)
    splits = store.split(seed=cfg.seed)
    vision_encoder = VisionEncoder() if cfg.uses_vision else None
    text_encoder = SpecTextEncoder() if text_backend == "spec" else MiniLMTextEncoder()
    features = load_or_build_features(store, data_dir, vision_encoder, text_encoder, verbose=verbose)
    cfg.text_dim = int(features["text"].shape[1]) if cfg.uses_language else cfg.text_dim
    if cfg.uses_vision:
        cfg.vision_dim = int(features["vision"].shape[1])

    data = {name: _tensors(store, features, ids, cfg) for name, ids in splits.items()}
    loaders = {
        name: DataLoader(
            VLADataset(*data[name]), batch_size=cfg.batch_size, shuffle=(name == "train"),
            drop_last=False,
        )
        for name in ("train", "val", "test")
    }

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = VLAPolicy(cfg)
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = torch.nn.MSELoss()

    def action_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """MSE over translation + up-weighted MSE over the single gripper dimension."""
        trans = loss_fn(pred[:, :3], target[:, :3])
        grip = loss_fn(pred[:, 3], target[:, 3])
        return trans + cfg.gripper_weight * grip

    def run_epoch(loader, train: bool) -> float:
        model.train(train)
        total, count = 0.0, 0
        for batch in loader:
            kwargs = {}
            if cfg.uses_vision:
                kwargs["vision"] = batch["vision"]
            if cfg.uses_language:
                kwargs["text"] = batch["text"]
            if cfg.uses_proprio:
                kwargs["proprio"] = batch["proprio"]
            pred = model(**kwargs)
            loss = action_loss(pred, batch["action"])
            if train:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            total += loss.item() * len(batch["action"])
            count += len(batch["action"])
        return total / max(1, count)

    history: dict[str, list[float]] = {"train": [], "val": []}
    best_val, best_state, best_epoch, stale = float("inf"), None, -1, 0
    t0 = time.time()
    for epoch in range(cfg.epochs):
        train_loss = run_epoch(loaders["train"], True)
        with torch.no_grad():
            val_loss = run_epoch(loaders["val"], False)
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val, best_epoch, stale = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if verbose and (epoch % 10 == 0 or epoch == cfg.epochs - 1):
            print(f"  epoch {epoch:3d} train {train_loss:.5f} val {val_loss:.5f} "
                  f"best {best_val:.5f}@{best_epoch}")
        if stale >= cfg.patience:
            if verbose:
                print(f"  early stop at epoch {epoch} (best {best_epoch})")
            break
    elapsed = time.time() - t0

    if best_state is not None:
        model.load_state_dict(best_state)

    metrics: dict[str, Any] = {
        "modalities": cfg.modalities,
        "text_encoder": text_encoder.name,
        "vision_encoder": vision_encoder.name if vision_encoder else None,
        "trainable_parameters": model.n_trainable,
        "n_train_samples": int(len(data["train"][3])),
        "n_val_samples": int(len(data["val"][3])),
        "n_test_samples": int(len(data["test"][3])),
        "n_train_episodes": int(len(splits["train"])),
        "n_val_episodes": int(len(splits["val"])),
        "n_test_episodes": int(len(splits["test"])),
        "best_epoch": int(best_epoch),
        "best_val_mse": float(best_val),
        "train_seconds": round(elapsed, 2),
        "seed": cfg.seed,
        "config": asdict(cfg),
    }
    for name in ("train", "val", "test"):
        with torch.no_grad():
            mse = run_epoch(loaders[name], False)
        metrics[f"{name}_mse"] = float(mse)

    model.save(out / "policy.pt", extra=metrics)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    write_model_card(out / "MODEL_CARD.json", cfg, {
        "best_val_mse": metrics["best_val_mse"],
        "n_train_samples": metrics["n_train_samples"],
        "dataset": str(Path(data_dir)),
    })

    # per-dimension action error, in action units (1.0 = 2 cm of TCP motion)
    with torch.no_grad():
        test_pred = []
        _, _, proprio, actions = data["test"]
        ds = VLADataset(*data["test"])
        for batch in DataLoader(ds, batch_size=512):
            kwargs = {}
            if cfg.uses_vision:
                kwargs["vision"] = batch["vision"]
            if cfg.uses_language:
                kwargs["text"] = batch["text"]
            if cfg.uses_proprio:
                kwargs["proprio"] = batch["proprio"]
            test_pred.append(model(**kwargs))
        pred = torch.cat(test_pred)
        mae = (pred - torch.from_numpy(actions)).abs().mean(0)
    metrics["test_mae_per_dim"] = [float(v) for v in mae]
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if verbose:
        print(f"  test MSE {metrics['test_mse']:.5f}  MAE/dim {np.round(mae.numpy(), 4)}  "
              f"({elapsed:.1f}s)")
    return metrics
