"""Run DAgger on top of the behaviour-cloning dataset.

``data/`` must already contain the expert demonstrations (``02_collect_data.py``).
Round 0 is plain behaviour cloning on that dataset; rounds 1..N roll out the current
policy, label the visited states with the reactive expert, append them and retrain.

Example (from ``research_extensions/``)::

    python scripts/06_dagger.py --iterations 2 --episodes-per-iter 80 --out runs/dagger
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vla_wm.config import VLAConfig  # noqa: E402
from vla_wm.train.dagger import run_dagger  # noqa: E402
from vla_wm.utils import write_json  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default="data")
    parser.add_argument("--out", type=str, default="runs/dagger")
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--episodes-per-iter", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--text-encoder", choices=["minilm", "spec"], default="minilm")
    parser.add_argument("--templates", choices=["train", "eval", "mixed"], default="train")
    args = parser.parse_args()

    cfg = VLAConfig(modalities="full", seed=args.seed, epochs=args.epochs)
    print(f"DAgger: {args.iterations} rounds x {args.episodes_per_iter} episodes")
    result = run_dagger(
        data_dir=args.data,
        out_dir=args.out,
        config=cfg,
        text_backend=args.text_encoder,
        iterations=args.iterations,
        episodes_per_iter=args.episodes_per_iter,
        seed=args.seed,
        templates=args.templates,
    )
    write_json(result, Path(args.out) / "dagger_summary.json")
    print("\nRounds:")
    for r in result["rounds"]:
        print(f"  round {r['round']}: beta={r['beta']:.2f} test_mse={r['test_mse']:.5f}")
    print(f"Final policy: {result['final_run']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
