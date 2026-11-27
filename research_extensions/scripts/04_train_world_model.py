"""Train the action-conditioned state-transition world model.

Example (from ``research_extensions/``)::

    python scripts/04_train_world_model.py --seed 0 --out runs/wm_s0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vla_wm.config import WorldModelConfig  # noqa: E402
from vla_wm.train.train_world_model import train_world_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default="data")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    out = args.out or f"runs/wm_s{args.seed}"
    cfg = WorldModelConfig(
        seed=args.seed, epochs=args.epochs, hidden=args.hidden, layers=args.layers,
        lr=args.lr, out_dir=out,
    )
    print(f"Training world model: seed={args.seed} hidden={args.hidden} layers={args.layers}")
    metrics = train_world_model(data_dir=args.data, config=cfg, out_dir=out)
    print(f"\nCheckpoint: {Path(out) / 'world_model.pt'}")
    return 0 if metrics["best_val_mse"] < float("inf") else 1


if __name__ == "__main__":
    raise SystemExit(main())
