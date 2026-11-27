"""Evaluate a trained policy (optionally with world-model assistance) in MuJoCo.

Examples (from ``research_extensions/``)::

    python scripts/05_evaluate.py --run runs/vla_full_s0 --episodes 40
    python scripts/05_evaluate.py --run runs/vla_full_s0 --wm runs/wm_s0 --out results/wm_eval
    python scripts/05_evaluate.py --expert --episodes 40          # scripted baseline

Multiple ``--seeds`` produce independent episode batches (different layouts and
instructions) and the summary reports per-seed results as well as the pooled numbers.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from vla_wm.env.tabletop_env import EnvConfig, TabletopEnv  # noqa: E402
from vla_wm.eval.action_selection import WMAssistedActor  # noqa: E402
from vla_wm.eval.rollout import ExpertActor, load_policy_bundle, run_episode, summarise  # noqa: E402
from vla_wm.language import sample_instruction  # noqa: E402
from vla_wm.models.world_model import StateTransitionModel  # noqa: E402
from vla_wm.utils import write_json  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=str, default=None, help="VLA training run directory")
    parser.add_argument("--expert", action="store_true", help="evaluate the scripted baseline")
    parser.add_argument("--wm", type=str, default=None, help="world-model run directory")
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=70)
    parser.add_argument("--text-encoder", choices=["minilm", "spec"], default="minilm")
    parser.add_argument("--templates", choices=["train", "eval", "mixed"], default="train")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.expert:
        actor = ExpertActor()
        label = "scripted_expert"
    elif args.run:
        actor = load_policy_bundle(args.run, text_backend=args.text_encoder)
        label = Path(args.run).name
        if args.wm:
            actor = WMAssistedActor(actor, StateTransitionModel.load(f"{args.wm}/world_model.pt"))
            label = f"{label}+wm"
    else:
        parser.error("pass either --expert or --run")

    env = TabletopEnv(EnvConfig(image_size=args.image_size, max_steps=args.max_steps),
                      seed=args.seeds[0])
    from vla_wm.data.collect import template_group

    templates = template_group(args.templates)
    per_seed = {}
    all_episodes = []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        episodes = []
        for _ in range(args.episodes):
            task = sample_instruction(rng, templates=templates)
            episodes.append(run_episode(actor, env, task, args.max_steps))
        per_seed[str(seed)] = summarise(episodes)
        all_episodes.extend(episodes)
        s = per_seed[str(seed)]
        print(f"  seed {seed}: success {s['success_rate']:.0%}  "
              f"steps {s['mean_steps']:.1f}  collisions {s['mean_collisions']:.1f}  "
              f"latency {s['latency_ms_mean']:.1f} ms")
    env.close()

    pooled = summarise(all_episodes)
    print(f"\n{label}: success {pooled['success_rate']:.1%} over {pooled['n_episodes']} episodes")
    payload = {"actor": label, "pooled": pooled, "per_seed": per_seed,
               "templates": args.templates,
               "episodes": [
                   {"success": e.success, "steps": e.steps, "collisions": e.collisions,
                    "instruction": e.instruction} for e in all_episodes
               ]}
    out = args.out or f"results/eval_{label}"
    write_json(payload, Path(out) / "eval.json")
    print(f"Written to {Path(out) / 'eval.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
