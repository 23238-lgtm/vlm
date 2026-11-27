"""Train the vision-language-action policy by behaviour cloning.

Examples (from ``research_extensions/``)::

    python scripts/03_train_vla.py --modalities full --seed 0 --out runs/vla_full_s0
    python scripts/03_train_vla.py --modalities state --seed 0 --out runs/vla_state_s0
    python scripts/03_train_vla.py --modalities full --text-encoder spec --out runs/vla_spec_s0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vla_wm.config import VLAConfig  # noqa: E402
from vla_wm.train.train_vla import train_vla  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modalities", choices=["state", "vision_state", "full", "vision_lang"],
                        default="full")
    parser.add_argument("--text-encoder", choices=["minilm", "spec"], default="minilm")
    parser.add_argument("--data", type=str, default="data")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--patience", type=int, default=12)
    args = parser.parse_args()

    out = args.out or f"runs/vla_{args.modalities}_s{args.seed}"
    cfg = VLAConfig(
        modalities=args.modalities,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden=args.hidden,
        patience=args.patience,
        out_dir=out,
    )
    print(f"Training VLA: modalities={args.modalities} text={args.text_encoder} seed={args.seed}")
    metrics = train_vla(data_dir=args.data, config=cfg, text_backend=args.text_encoder, out_dir=out)
    print(f"\nCheckpoint: {Path(out) / 'policy.pt'}")
    print(f"Metrics:    {Path(out) / 'metrics.json'}")
    return 0 if metrics["best_val_mse"] < float("inf") else 1


if __name__ == "__main__":
    raise SystemExit(main())
