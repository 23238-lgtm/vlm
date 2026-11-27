"""DAgger (Ross, Gordon & Bagnell, 2011) for the language-conditioned policy.

Plain behaviour cloning failed in closed loop (see ``docs/RESULTS.md``): open-loop
action correlation with the expert was 0.86-0.99, but the policy drifted off the
demonstration distribution and never recovered. DAgger fixes the *distribution* of
training states rather than the loss: each round rolls out the current policy, labels
every state it visits with the reactive expert, appends those states to the dataset and
retrains on the union.

Mixture policy per round: ``pi~ = beta * pi* + (1 - beta) * pi_i`` with
``beta_i = 0.6 ** i``. Labels always come from the expert, including on policy-visited
states, which is exactly the no-regret reduction in the paper.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np

from vla_wm.config import VLAConfig
from vla_wm.data.collect import Episode, append_dataset
from vla_wm.env.reactive_expert import ReactiveExpert
from vla_wm.env.tabletop_env import EnvConfig, TabletopEnv
from vla_wm.eval.rollout import LearnedVLAActor, load_policy_bundle, summarise
from vla_wm.language import TaskSpec, sample_instruction
from vla_wm.train.train_vla import train_vla


def rollout_labelled(
    env: TabletopEnv,
    task: TaskSpec,
    policy_actor: LearnedVLAActor | None,
    beta: float,
    rng: np.random.Generator,
    seed: int,
    max_steps: int,
) -> tuple[Episode, int]:
    """One DAgger episode: execute a mixture policy, label every state with the expert.

    Returns the recorded episode and how many actions came from the expert.
    """
    obs = env.reset(task=task)
    expert = ReactiveExpert()
    images, proprio, actions = [], [], []
    world_states = [env.world_state()]
    mix_expert = 0

    while env.episode.steps < max_steps:
        label = expert.act(env, task)
        images.append(obs["image"])
        proprio.append(obs["state"])
        actions.append(label)

        if policy_actor is None or rng.random() < beta:
            action = label
            mix_expert += 1
        else:
            action = policy_actor.act(env, obs, task)
        obs, _reward, _terminated, _truncated, _info = env.step(action)
        world_states.append(env.world_state())
        if env.episode.success:
            break

    return Episode(
        images=np.asarray(images, dtype=np.uint8),
        proprio=np.asarray(proprio, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        world_state=np.asarray(world_states, dtype=np.float32),
        task=task,
        success=bool(env.episode.success),
        collisions=int(env.episode.collisions),
        seed=seed,
    ), mix_expert


def run_dagger(
    data_dir: str | Path = "data",
    out_dir: str | Path = "runs/dagger",
    config: VLAConfig | None = None,
    text_backend: str = "minilm",
    iterations: int = 2,
    episodes_per_iter: int = 80,
    seed: int = 0,
    image_size: int = 64,
    max_steps: int = 70,
    templates: str = "train",
    verbose: bool = True,
) -> dict:
    """Train with DAgger and return per-round statistics."""
    from vla_wm.data.collect import template_group

    cfg = config or VLAConfig(seed=seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    env = TabletopEnv(EnvConfig(image_size=image_size, max_steps=max_steps), seed=seed)
    rng = np.random.default_rng(seed + 7)
    group = template_group(templates)

    policy_actor = None
    for it in range(iterations + 1):
        beta = 1.0 if it == 0 else max(0.0, 0.6 ** it)
        total_episodes = json.loads((Path(data_dir) / "meta.json").read_text(encoding="utf-8"))["n_episodes"]
        if it > 0:
            new_episodes = []
            expert_steps = 0
            for t in range(episodes_per_iter):
                task = sample_instruction(rng, templates=group)
                ep, mix = rollout_labelled(
                    env, task, policy_actor, beta, rng, seed=seed + 10_000 + t, max_steps=max_steps
                )
                new_episodes.append(ep)
                expert_steps += mix
            # stream the new episodes onto the dataset (chunked, low RAM)
            meta = append_dataset(new_episodes, data_dir)
            total_episodes = int(meta["n_episodes"])
            del new_episodes
            if verbose:
                print(f"  round {it}: added {episodes_per_iter} episodes "
                      f"(beta={beta:.2f}, expert actions {expert_steps}) "
                      f"-> {total_episodes} episodes total")

        # cached frozen features must be rebuilt after the dataset grows
        for stale in Path(data_dir).glob("features_*.npz"):
            stale.unlink()

        metrics = train_vla(
            data_dir=data_dir,
            config=cfg,
            text_backend=text_backend,
            out_dir=out / f"round{it}",
            verbose=verbose,
        )
        policy_actor = load_policy_bundle(str(out / f"round{it}"), text_backend=text_backend)

        round_stats = {
            "round": it,
            "beta": beta,
            "n_episodes": total_episodes,
            "n_samples": int(metrics["n_train_samples"] + metrics["n_val_samples"]
                             + metrics["n_test_samples"]),
            "test_mse": metrics["test_mse"],
            "best_val_mse": metrics["best_val_mse"],
        }
        history.append(round_stats)
        if verbose:
            print(f"  round {it}: test MSE {metrics['test_mse']:.5f}")

    env.close()
    (out / "dagger_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    return {"rounds": history, "final_run": str(out / f"round{iterations}")}


def summarise_round(env: TabletopEnv, actor, tasks: list[TaskSpec]) -> dict:
    """Quick rollout summary used to report DAgger round-over-round progress."""
    from vla_wm.eval.rollout import run_episode

    return summarise([run_episode(actor, env, t) for t in tasks])


def copy_best_round(src: str | Path, dst: str | Path) -> None:
    """Copy a round's checkpoint to a stable location (e.g. ``runs/dagger/final``)."""
    dst = Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
