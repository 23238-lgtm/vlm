"""Verify the environment: hardware, MuJoCo rendering, scene contract, scripted baseline.

This is the Stage-3 gate. It checks, on the actual machine:

1. platform / Python / torch / MuJoCo versions and device availability
2. offscreen MuJoCo rendering (RGB + depth) works
3. observation and action shapes, and rejection of malformed actions
4. reset determinism for a fixed seed
5. the scripted expert completes pick-and-place episodes
6. a demonstration GIF is written

Exits non-zero if any check fails. Every number it prints was measured here.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from vla_wm.env.expert import ScriptedExpert  # noqa: E402
from vla_wm.env.tabletop_env import EnvConfig, TabletopEnv  # noqa: E402
from vla_wm.language import COLORS, TaskSpec, render_instruction  # noqa: E402
from vla_wm.utils import check, hardware_report, save_gif  # noqa: E402


def main() -> int:
    results = []
    print("=" * 72)
    print("VLA + World Model environment verification")
    print("=" * 72)
    print(hardware_report())

    import mujoco

    print(f"  mujoco          {mujoco.__version__}")
    print(f"  torch           {torch.__version__}")
    print(f"  cuda available  {torch.cuda.is_available()}")
    print()

    env = TabletopEnv(EnvConfig(image_size=64, max_steps=70), seed=0)
    task = TaskSpec(
        instruction=render_instruction("red", "blue"), target_color="red", destination_color="blue"
    )

    obs = env.reset(task=task)
    results.append(check("image shape is (64, 64, 3) uint8", obs["image"].shape == (64, 64, 3)
                         and obs["image"].dtype == np.uint8, str(obs["image"].shape)))
    results.append(check("proprio shape is (8,)", obs["state"].shape == (8,), str(obs["state"].shape)))
    results.append(check("world state shape is (13,)", obs["world_state"].shape == (13,),
                         str(obs["world_state"].shape)))
    results.append(check("image is not constant", float(obs["image"].std()) > 1.0,
                         f"std={float(obs['image'].std()):.2f}"))

    # --- reset determinism -------------------------------------------------
    # Two envs built with the same seed must reset to the *same* layout. (Successive
    # resets of one env deliberately draw a new randomised layout each time.)
    env_a = TabletopEnv(EnvConfig(image_size=64), seed=3)
    env_b = TabletopEnv(EnvConfig(image_size=64), seed=3)
    obs_a = env_a.reset(task=task)
    obs_b = env_b.reset(task=task)
    same_state = np.array_equal(obs_a["state"], obs_b["state"])
    same_world = np.array_equal(obs_a["world_state"], obs_b["world_state"])
    same_image = np.array_equal(obs_a["image"], obs_b["image"])
    env_a.close()
    env_b.close()
    results.append(check("reset is deterministic (same seed -> same layout)",
                         same_state and same_world and same_image,
                         f"state={same_state} world={same_world} image={same_image}"))

    # different seeds must produce different layouts
    env_c = TabletopEnv(EnvConfig(image_size=64), seed=4)
    obs_c = env_c.reset(task=task)
    env_c.close()
    results.append(check("different seeds give different layouts",
                         not np.array_equal(obs_a["world_state"], obs_c["world_state"]),
                         "cube poses differ"))

    # --- action validation -------------------------------------------------
    bad_action_rejected = False
    try:
        env.step(np.zeros(3, dtype=np.float32))
    except ValueError:
        bad_action_rejected = True
    results.append(check("malformed action is rejected", bad_action_rejected, "ValueError raised"))

    obs, _reward, _terminated, _truncated, info = env.step(np.array([0.0, 0.0, -0.2, 1.0]))
    results.append(check("step returns a valid observation", obs["image"].shape == (64, 64, 3),
                         f"step={info['step']}"))

    # --- depth rendering ---------------------------------------------------
    env.renderer.enable_depth_rendering()
    env.renderer.update_scene(env.data, camera="agentview")
    depth = env.renderer.render()
    env.renderer.disable_depth_rendering()
    results.append(check("depth rendering works", depth.shape == (64, 64) and float(depth.max()) > 0.1,
                         f"range=({depth.min():.2f}, {depth.max():.2f})"))

    # --- scripted baseline -------------------------------------------------
    n_episodes = 10
    successes = 0
    collisions = 0
    steps = []
    for i in range(n_episodes):
        t = TaskSpec(instruction=render_instruction(COLORS[i % 3], COLORS[(i + 1) % 3]),
                     target_color=COLORS[i % 3], destination_color=COLORS[(i + 1) % 3])
        env.reset(task=t)
        expert = ScriptedExpert()
        while not expert.done and env.episode.steps < env.config.max_steps:
            action = expert.act(env, t)
            env.step(action)
            if env.episode.success:
                break
        successes += int(env.episode.success)
        collisions += env.episode.collisions
        steps.append(env.episode.steps)
    rate = successes / n_episodes
    results.append(check(f"scripted expert succeeds on {successes}/{n_episodes} episodes", rate >= 0.8,
                         f"success={rate:.0%} mean_steps={np.mean(steps):.1f} collision_steps={collisions}"))

    env.close()

    # --- demonstration GIF -------------------------------------------------
    demo_env = TabletopEnv(EnvConfig(image_size=192, max_steps=70), seed=7)
    demo_task = TaskSpec(instruction=render_instruction("red", "blue"),
                         target_color="red", destination_color="blue")
    demo_env.reset(task=demo_task)
    expert = ScriptedExpert()
    frames = [demo_env.render_image()]
    while not expert.done and demo_env.episode.steps < demo_env.config.max_steps:
        a = expert.act(demo_env, demo_task)
        demo_env.step(a)
        frames.append(demo_env.render_image())
        if demo_env.episode.success:
            break
    out = ROOT / "outputs" / "baseline_demo.gif"
    save_gif(frames, out, fps=12)
    demo_env.close()
    results.append(check("demonstration GIF written", out.exists() and out.stat().st_size > 1000,
                         f"{out.relative_to(ROOT)} ({out.stat().st_size / 1024:.0f} KB, "
                         f"{len(frames)} frames, success={demo_env.episode.success})"))

    print()
    failed = [r for r in results if not r]
    print(f"{len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        print("FAILED CHECKS:")
        for r in failed:
            print(f"  - {r}")
        return 1
    print("Environment verification PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
