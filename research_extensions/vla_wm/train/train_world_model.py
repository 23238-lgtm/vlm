"""Train the action-conditioned state-transition world model.

Consumes simulation-generated ``(state_t, action_t, state_{t+1})`` triples. Splits are
made by episode, so the reported one-step error is on layouts the model never saw.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from vla_wm.config import WorldModelConfig
from vla_wm.data.dataset import EpisodeStore, TransitionDataset
from vla_wm.models.world_model import StateTransitionModel


def episode_transition_slices(store: EpisodeStore, episode_ids: np.ndarray
                              ) -> list[tuple[int, int]]:
    """[(start, length)] of the transition rows belonging to each episode."""
    return [(int(store.starts[e]), int(store.lengths[e])) for e in episode_ids]


def gather(store: EpisodeStore, episode_ids: np.ndarray) -> tuple[np.ndarray, ...]:
    idx = store.sample_indices(episode_ids)
    return store.world_state[idx], store.actions[idx], store.world_state_next[idx]


def train_world_model(
    data_dir: str | Path = "data",
    config: WorldModelConfig | None = None,
    out_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict:
    cfg = config or WorldModelConfig()
    out = Path(out_dir or cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    store = EpisodeStore(data_dir)
    splits = store.split(seed=cfg.seed)
    data = {name: gather(store, ids) for name, ids in splits.items()}
    cfg.state_dim = int(store.world_state.shape[1])
    cfg.action_dim = int(store.actions.shape[1])
    cfg.out_dir = str(outdir_str(out))

    loaders = {
        name: DataLoader(
            TransitionDataset(*data[name]), batch_size=cfg.batch_size, shuffle=(name == "train")
        )
        for name in ("train", "val", "test")
    }

    torch.manual_seed(cfg.seed)
    model = StateTransitionModel(cfg)
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = torch.nn.MSELoss()

    def run_epoch(loader, train: bool) -> float:
        model.train(train)
        total, count = 0.0, 0
        for batch in loader:
            pred = model(batch["state"], batch["action"])
            loss = loss_fn(pred, batch["next_state"])
            if train:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            total += loss.item() * len(batch["state"])
            count += len(batch["state"])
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
        if val_loss < best_val - 1e-9:
            best_val, best_epoch, stale = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    elapsed = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    # metrics on the held-out test episodes
    with torch.no_grad():
        s, a, sn = data["test"]
        pred = model(torch.from_numpy(s), torch.from_numpy(a)).numpy()
    err = pred - sn
    tcp_mae = float(np.abs(err[:, :3]).mean())
    cube_cols = [4 + 3 * i for i in range(3)]
    cube_mae = float(np.abs(err[:, cube_cols + [c + 1 for c in cube_cols] + [c + 2 for c in cube_cols]]).mean())
    metrics = {
        "n_train": int(len(data["train"][0])),
        "n_val": int(len(data["val"][0])),
        "n_test": int(len(data["test"][0])),
        "trainable_parameters": model.n_trainable,
        "best_epoch": int(best_epoch),
        "best_val_mse": float(best_val),
        "test_mse": float(np.mean(err ** 2)),
        "tcp_mae_m": tcp_mae,
        "cube_mae_m": cube_mae,
        "gripper_mae": float(np.abs(err[:, 3]).mean()),
        "train_seconds": round(elapsed, 2),
        "seed": cfg.seed,
        "config": asdict(cfg),
        "state_layout": store.meta.get("state_layout"),
    }
    model.save(out / "world_model.pt", extra=metrics)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if verbose:
        print(f"  test MSE {metrics['test_mse']:.6f}  TCP MAE {tcp_mae * 1000:.1f} mm  "
              f"cube MAE {cube_mae * 1000:.1f} mm  ({elapsed:.1f}s)")
    return metrics


def outdir_str(path: Path) -> str:
    return str(path)
