"""Collect scripted-expert demonstrations and write ``data/episodes.npz``.

Example (from ``research_extensions/``)::

    python scripts/02_collect_data.py --episodes 300 --seed 0 --out data
    python scripts/02_collect_data.py --episodes 60 --seed 500 --templates eval \
        --out data_paraphrase

``--templates eval`` uses phrasings that never appear in the training set, which is how
the unseen-instruction condition in ``docs/EXPERIMENTS.md`` is built.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vla_wm.data.collect import collect  # noqa: E402
from vla_wm.utils import write_json  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=70)
    parser.add_argument("--templates", choices=["train", "eval", "mixed"], default="train")
    parser.add_argument("--out", type=str, default="data")
    args = parser.parse_args()

    print(f"Collecting {args.episodes} episodes (seed {args.seed}, templates={args.templates})")
    t0 = time.time()
    meta = collect(
        n_episodes=args.episodes,
        seed=args.seed,
        image_size=args.image_size,
        max_steps=args.max_steps,
        templates=args.templates,
        out_dir=args.out,
    )
    elapsed = time.time() - t0
    meta["collection_seconds"] = round(elapsed, 1)
    write_json(meta, Path(args.out) / "meta.json")
    print(f"\nEpisode success rate (expert): {meta['expert_success_rate']:.1%}")
    print(f"Samples: {meta['n_samples']}  mean length {meta['mean_episode_length']:.1f}  "
          f"in {elapsed:.1f}s")
    print(f"Unique instructions: {len(meta['instructions'])}")
    print(f"Written to {Path(args.out).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
