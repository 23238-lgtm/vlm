# Architecture

A simulation-only, Windows-friendly VLA research stack: **camera + instruction + robot
state → action → MuJoCo → next state**, with an action-conditioned world model that can
score candidate actions.

```
                         ┌──────────────────────────────────────────────┐
                         │            MuJoCo tabletop scene             │
                         │  MuJoCo primitives only, no external meshes  │
                         │  4-DOF arm · parallel-jaw gripper · 3 cubes  │
                         │  3 bins · fixed agentview camera (64×64)     │
                         └──────────────────────────────────────────────┘
                              │ image        │ proprio        │ full state
                              ▼              ▼                ▼
                    ┌─────────────────┐  ┌──────────┐  ┌─────────────────┐
   instruction ───► │ frozen ResNet-18│  │ 8-D      │  │ 13-D simulator  │
                    │ (ImageNet, 512) │  │ TCP+grip │  │ state           │
                    └─────────────────┘  │ +4 joints│  └─────────────────┘
                              │          └──────────┘           │
                    ┌─────────────────┐       │                │
   instruction ───► │ frozen MiniLM   │       │                │
                    │ (384-D sentence)│       │                │
                    └─────────────────┘       │                │
                              └───────────────┴────────────────┘
                                              ▼
                                   ┌────────────────────┐
                                   │  fusion MLP + head │  ← trained (282 k params)
                                   │  action ∈ [-1,1]^4 │
                                   └────────────────────┘
                                              │
                              ┌───────────────┴────────────────┐
                              ▼                                ▼
                    ┌──────────────────┐            ┌────────────────────┐
                    │ resolved-rate IK │            │ world model (MLP)  │
                    │ 4-D task:        │            │ (s, a) → s'        │
                    │ pos + tool pitch │            │ 1-step task cost   │
                    └──────────────────┘            └────────────────────┘
                              │                                │
                              └────────────► MuJoCo ◄──────────┘
```

## Modules

| Path | Responsibility |
|---|---|
| `vla_wm/env/scene.py` | MJCF/MjSpec scene: table, 4-DOF arm, gripper, cubes, bins, camera. All geometry is primitives, so a clean clone compiles with no network. |
| `vla_wm/env/ik.py` | Resolved-rate differential IK. 4-D task = TCP position (3) + tool pitch (1). |
| `vla_wm/env/tabletop_env.py` | `reset`/`step`/observation contract, randomisation, success and collision accounting. |
| `vla_wm/env/expert.py` | Phase-schedule scripted expert (demo/baseline). |
| `vla_wm/env/reactive_expert.py` | State-feedback scripted expert — required for DAgger labelling. |
| `vla_wm/language.py` | Instruction → validated `TaskSpec` (deterministic, unit-tested). |
| `vla_wm/data/collect.py` | Demonstration collection + dataset serialisation. |
| `vla_wm/data/dataset.py` | Episode-level splits, sample alignment, torch datasets. |
| `vla_wm/data/features.py` | One-off caching of frozen encoder outputs. |
| `vla_wm/models/encoders.py` | Frozen ResNet-18 (vision) and MiniLM (language). |
| `vla_wm/models/vla.py` | Fusion policy + action head, checkpointing. |
| `vla_wm/models/world_model.py` | Action-conditioned state-transition model + multi-step rollout. |
| `vla_wm/train/` | Behaviour cloning, DAgger, world-model training. |
| `vla_wm/eval/` | Closed-loop rollouts, WM accuracy metrics, WM-assisted action selection. |

## Schemas

**Action** `a ∈ [-1, 1]^4`: `(dx, dy, dz, gripper)`. Translation is scaled by
`MAX_EE_STEP = 0.02 m` per control step (15 physics substeps of 2 ms); `gripper > 0`
opens, `< 0` closes. The IK controller converts this into four joint position targets.

**Proprioception** (8-D, given to the policy): TCP position (3), gripper aperture (1),
four joint angles (4). No object information — object state must come from the camera.

**World-model state** (13-D): TCP (3), gripper aperture (1), and the three cube centres
(9). Bins are static so they are not part of the state. Layout is recorded in
`data/meta.json → state_layout`.

**Language**: the raw instruction goes to a frozen MiniLM encoder (384-D); a
deterministic parser also produces a validated `TaskSpec(target_color,
destination_color, constraints)`. The `spec` text-encoder ablation substitutes a 6-D
one-hot of that spec.

## Key design decisions

1. **No external model assets.** Upstream `rob_envs/MuJoCo` loads the Franka Panda from a
   gitignored `external/mujoco_menagerie` checkout. This extension builds a 4-DOF arm from
   primitives instead, so `git clone` → `pip install` → run works offline.

2. **4-DOF arm with an exactly-determined IK task.** One yaw joint plus three coplanar
   pitch joints give 4 DOF. Requiring "TCP at `p` with the tool pointing down" is exactly
   4 constraints, because the tool tilt is the single scalar `q2+q3+q4`. A naive 6-D pose
   task is over-constrained and suppresses yaw motion by a factor of ~40 — this was
   measured during development and is covered by `tests/test_environment.py`.

3. **Frozen pretrained encoders + cached features.** ResNet-18 and MiniLM are never
   fine-tuned. Their outputs are computed once per dataset and cached, which is what makes
   a 6 GB / CPU-only laptop sufficient. The trained part is a 282 k-parameter fusion MLP.

4. **Explicit separation of perception, language and control.** The parser is deterministic
   and testable; the encoders are frozen; only the fusion head is learned. That makes
   failures attributable.

5. **State-transition world model, not video generation.** See `docs/LIMITATIONS.md` —
   this is a compact predictive model over simulator state, and it is reported as such.

## Original contributions vs inherited upstream code

**New in `research_extensions/` (all of it written for this task):**

- Self-contained MuJoCo tabletop scene and 4-DOF resolved-rate IK (upstream builds its
  scenes on top of `mujoco_menagerie` model files).
- Deterministic instruction parser with a validated task schema.
- Scripted phase expert **and** state-feedback reactive expert.
- Demonstration collection, episode-level splits, frozen-feature caching.
- VLA fusion policy + behaviour cloning + DAgger.
- Action-conditioned world model, drift metrics, world-model-assisted action selection.
- Test suite, CI, experiment runner, result artifacts, docs.

**Inherited from upstream (not modified):**

- Repository structure and the MIT licence (`LICENSE`, (c) Masoud Jafaripour).
- The *approach* of differential-IK waypoint manipulation used in
  `rob_envs/MuJoCo/jmujoco_jev.py` (this extension re-derives the controller with a
  different, exactly-determined task Jacobian).
- The DAgger idea already present in `src/BC/DAgger_2D_policy.py`, here applied to a
  MuJoCo manipulation task with language conditioning instead of a 2-link planar arm.
