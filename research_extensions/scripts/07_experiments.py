"""Run the reproducible evaluation matrix (experiments A-E) and write results.

Conditions
----------
A  scripted baseline (privileged) vs learned VLA policy
B  state-only vs vision+state vs vision+language+state
C  world model disabled vs enabled for action selection
D  seen instruction templates vs unseen paraphrases
E  world-model one-step error and multi-step drift

Outputs (under ``--out``)::

    results.csv     one row per (experiment, condition, seed)
    results.json    same data plus world-model accuracy metrics
    plots/*.png     bar charts for each experiment

Every number is produced by executing the simulation; nothing is copied from a paper or
from the upstream README.

Example (from ``research_extensions/``)::

    python scripts/07_experiments.py --episodes 20 --seeds 101 102 --out results
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from vla_wm.config import VLAConfig  # noqa: E402
from vla_wm.data.collect import template_group  # noqa: E402
from vla_wm.data.dataset import EpisodeStore  # noqa: E402
from vla_wm.env.reactive_expert import ReactiveExpert  # noqa: E402
from vla_wm.env.tabletop_env import EnvConfig, TabletopEnv  # noqa: E402
from vla_wm.eval.action_selection import WMAssistedActor  # noqa: E402
from vla_wm.eval.rollout import (  # noqa: E402
    ExpertActor,
    load_policy_bundle,
    run_episode,
    summarise,
)
from vla_wm.eval.wm_metrics import multistep_drift, one_step_errors  # noqa: E402
from vla_wm.language import sample_instruction  # noqa: E402
from vla_wm.models.world_model import StateTransitionModel  # noqa: E402
from vla_wm.train.train_vla import train_vla  # noqa: E402
from vla_wm.utils import write_csv, write_json  # noqa: E402


class ReactiveActor:
    """State-feedback scripted baseline (privileged: reads cube poses)."""

    name = "reactive_expert"

    def __init__(self) -> None:
        self.expert = ReactiveExpert()

    def reset(self) -> None:
        pass

    def act(self, env, obs, task):
        return self.expert.act(env, task)


def evaluate_actor(actor, env, episodes: int, seeds: list[int], templates: str) -> dict:
    group = template_group(templates)
    results = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        eps = [run_episode(actor, env, sample_instruction(rng, templates=group))
               for _ in range(episodes)]
        results.extend(eps)
    summary = summarise(results)
    summary["per_seed"] = {
        str(s): summarise(
            results[i * episodes : (i + 1) * episodes]
        )
        for i, s in enumerate(seeds)
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default="data")
    parser.add_argument("--out", type=str, default="results")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102])
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--modalities", nargs="+",
                        default=["state", "vision_state", "full"],
                        help="modality variants to train for experiment B")
    parser.add_argument("--dagger-run", type=str, default="runs/dagger/round2")
    parser.add_argument("--wm-run", type=str, default="runs/world_model")
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    payload: dict = {"generated_by": "scripts/07_experiments.py", "episodes_per_seed": args.episodes,
                     "seeds": args.seeds, "world_model": {}, "experiments": {}}

    env = TabletopEnv(EnvConfig(image_size=64, max_steps=70), seed=args.seeds[0])
    t_start = time.time()

    # ---------------------------------------------------------------- A: baselines
    print("[A] scripted baselines vs learned policy")
    for name, actor in (("phase_expert", ExpertActor()), ("reactive_expert", ReactiveActor())):
        s = evaluate_actor(actor, env, args.episodes, args.seeds, "train")
        rows.append({"experiment": "A", "condition": name, "kind": "scripted", **flatten(s)})
        payload["experiments"].setdefault("A", {})[name] = s
        print(f"    {name}: {s['success_rate']:.0%} success")

    dagger_dir = Path(args.dagger_run)
    full_actor = None
    if (dagger_dir / "policy.pt").exists():
        full_actor = load_policy_bundle(str(dagger_dir))
    elif (Path("runs/vla_full_s0") / "policy.pt").exists():
        full_actor = load_policy_bundle("runs/vla_full_s0")
    if full_actor is not None:
        s = evaluate_actor(full_actor, env, args.episodes, args.seeds, "train")
        rows.append({"experiment": "A", "condition": "vla_policy", "kind": "learned", **flatten(s)})
        payload["experiments"].setdefault("A", {})["vla_policy"] = s
        print(f"    vla_policy: {s['success_rate']:.0%} success")

        # ------------------------------------------------------------ D: paraphrases
        print("[D] seen vs unseen instruction templates")
        s_seen = evaluate_actor(full_actor, env, args.episodes, args.seeds, "train")
        s_unseen = evaluate_actor(full_actor, env, args.episodes, args.seeds, "eval")
        for cond, s in (("seen_templates", s_seen), ("unseen_paraphrases", s_unseen)):
            rows.append({"experiment": "D", "condition": cond, "kind": "learned", **flatten(s)})
            payload["experiments"].setdefault("D", {})[cond] = s
            print(f"    {cond}: {s['success_rate']:.0%} success")

        # ------------------------------------------------------------ C: world model
        wm_path = Path(args.wm_run) / "world_model.pt"
        if wm_path.exists():
            print("[C] world model disabled vs enabled")
            wm = StateTransitionModel.load(str(wm_path))
            for cond, actor in (
                ("wm_disabled", full_actor),
                ("wm_enabled", WMAssistedActor(full_actor, wm)),
            ):
                s = evaluate_actor(actor, env, args.episodes, args.seeds, "train")
                rows.append({"experiment": "C", "condition": cond, "kind": "learned", **flatten(s)})
                payload["experiments"].setdefault("C", {})[cond] = s
                print(f"    {cond}: {s['success_rate']:.0%} success, "
                      f"latency {s['latency_ms_mean']:.1f} ms")
    env.close()

    # ---------------------------------------------------------------- B: modalities
    print("[B] modality ablation")
    for modalities in args.modalities:
        for seed in args.train_seeds:
            run_dir = Path("runs") / f"expB_{modalities}_s{seed}"
            if not args.skip_training or not (run_dir / "policy.pt").exists():
                cfg = VLAConfig(modalities=modalities, seed=seed, out_dir=str(run_dir))
                metrics = train_vla(data_dir=args.data, config=cfg, out_dir=run_dir, verbose=False)
            else:
                metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            env2 = TabletopEnv(EnvConfig(image_size=64, max_steps=70), seed=args.seeds[0])
            try:
                actor = load_policy_bundle(str(run_dir))
                s = evaluate_actor(actor, env2, args.episodes, args.seeds, "train")
            finally:
                env2.close()
            rows.append({
                "experiment": "B", "condition": modalities, "kind": "learned",
                "train_seed": seed, "test_mse": metrics["test_mse"], **flatten(s),
            })
            payload["experiments"].setdefault("B", {}).setdefault(modalities, []).append(
                {"train_seed": seed, "test_mse": metrics["test_mse"], **s}
            )
            print(f"    {modalities} seed {seed}: {s['success_rate']:.0%} success, "
                  f"test MSE {metrics['test_mse']:.4f}")

    # ---------------------------------------------------------------- E: world model accuracy
    wm_path = Path(args.wm_run) / "world_model.pt"
    if wm_path.exists():
        print("[E] world-model one-step error and multi-step drift")
        store = EpisodeStore(args.data)
        wm = StateTransitionModel.load(str(wm_path))
        test_ids = store.split(seed=0)["test"]
        idx = store.sample_indices(test_ids)
        one = one_step_errors(wm, store.world_state[idx], store.actions[idx],
                              store.world_state_next[idx])
        drift = multistep_drift(wm, store, test_ids, horizons=(1, 3, 5, 10, 20))
        payload["world_model"] = {"one_step": one, "multistep": drift}
        rows.append({"experiment": "E", "condition": "one_step",
                     "tcp_mae_mm": one["tcp_mae_m"] * 1000,
                     "cube_mae_mm": one["cube_mae_m"] * 1000, "n": one["n"]})
        for h in drift["horizons"]:
            rows.append({"experiment": "E", "condition": f"drift_h{h}",
                         "tcp_mae_mm": (drift["tcp_drift_m"][str(h)] or 0) * 1000,
                         "cube_mae_mm": (drift["cube_drift_m"][str(h)] or 0) * 1000})
        print(f"    one-step TCP MAE {one['tcp_mae_m'] * 1000:.1f} mm, "
              f"cube MAE {one['cube_mae_m'] * 1000:.1f} mm")
        print(f"    drift h=20 TCP {drift['tcp_drift_m'].get('20')}")
    else:
        print(f"[E] skipped: {wm_path} not found")

    payload["wall_clock_seconds"] = round(time.time() - t_start, 1)
    write_csv(rows, out / "results.csv")
    write_json(payload, out / "results.json")
    make_plots(rows, out / "plots")
    print(f"\nWrote {out / 'results.csv'} and {out / 'results.json'}")
    return 0


def flatten(summary: dict) -> dict:
    keep = ("n_episodes", "success_rate", "mean_steps", "mean_collisions", "collision_rate",
            "latency_ms_mean", "latency_ms_p95")
    return {k: summary.get(k) for k in keep}


def make_plots(rows: list[dict], out_dir: Path) -> None:
    """Bar charts for each experiment (missing experiments are skipped)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for exp in sorted({r["experiment"] for r in rows}):
        if exp == "E":
            continue
        sub = [r for r in rows if r["experiment"] == exp and r.get("success_rate") is not None]
        if not sub:
            continue
        labels = [f"{r['condition']}" for r in sub]
        values = [r["success_rate"] for r in sub]
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(range(len(values)), values, color="#3b7dd8")
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel("task success rate")
        ax.set_title(f"Experiment {exp}")
        fig.tight_layout()
        fig.savefig(out_dir / f"experiment_{exp}.png", dpi=140)
        plt.close(fig)
    drift_rows = [r for r in rows if r["experiment"] == "E" and "drift_h" in r["condition"]]
    if drift_rows:
        horizons = [int(r["condition"].split("h")[1]) for r in drift_rows]
        tcp = [r["tcp_mae_mm"] for r in drift_rows]
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot(horizons, tcp, marker="o")
        ax.set_xlabel("prediction horizon (control steps)")
        ax.set_ylabel("TCP position error (mm)")
        ax.set_title("World-model rollout drift")
        fig.tight_layout()
        fig.savefig(out_dir / "world_model_drift.png", dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
