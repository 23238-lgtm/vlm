# research_extensions — simulation-only VLA + action-conditioned world model

A small, reproducible Vision-Language-Action research stack built on top of this
repository, running **entirely in MuJoCo on a CPU-only Windows laptop**.

The robot arm sees a 64×64 camera image, receives an instruction such as
*"put the red cube in the blue bin"*, and predicts a 4-D end-effector action that is
executed in simulation. A second learned model predicts the next simulator state from the
current state and a candidate action, and is used to arbitrate between candidate actions.

> **Scope note.** This is not a fine-tuned VLA foundation model and the world model is not
> a video generator. The encoders are frozen and pretrained; only a 282 k-parameter fusion
> head is trained, and the world model predicts a 13-D state vector. Both statements are
> unpacked in [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Why this exists

An audit of the upstream repository (`docs/REPOSITORY_AUDIT.md`) found that every MuJoCo
entry point:

* loads the Franka Panda from a **gitignored** `external/mujoco_menagerie` checkout,
* requires an **8B-parameter VLM** (Qwen3-VL-8B) that does not fit in 4 GB VRAM,
* needs **hosted API keys** (`TYPESAFE_API_KEY`, `OPENAI_API_KEY`), and
* is documented with `MUJOCO_GL=egl` and POSIX venv paths, which do not work on Windows.

Nothing learned is trained on MuJoCo manipulation upstream, and there is no world model.
This extension adds a self-contained path that actually runs here: MuJoCo primitives
instead of external meshes, frozen small encoders instead of an 8B VLM, CPU training, and
a real action-conditioned world model.

## Quickstart (verified on Windows 11, Python 3.10, CPU)

```powershell
# once, from the parent directory of the clone
python -m venv vla-venv
.\vla-venv\Scripts\python.exe -m pip install mujoco==3.3.7 numpy==2.2.6 pillow
.\vla-venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.\vla-venv\Scripts\python.exe -m pip install transformers==5.6.2 pytest matplotlib pandas
```

```bash
cd research_extensions

# 1. verify the environment (11 checks, writes outputs/baseline_demo.gif)
python scripts/01_verify_environment.py

# 2. collect 200 scripted demonstrations (~2 min)
python scripts/02_collect_data.py --episodes 200 --seed 0 --out data

# 3. train the world model (~25 s)
python scripts/04_train_world_model.py --seed 0 --out runs/world_model

# 4. train the policy (behaviour cloning, ~1 min)
python scripts/03_train_vla.py --modalities full --seed 0 --out runs/vla_full_s0

# 5. train it properly with DAgger (~10 min)
python scripts/06_dagger.py --iterations 2 --episodes-per-iter 80 --out runs/dagger

# 6. evaluate in closed loop
python scripts/05_evaluate.py --run runs/dagger/round2 --episodes 40
python scripts/05_evaluate.py --run runs/dagger/round2 --wm runs/world_model --episodes 40

# 7. the full experiment matrix (A-E) -> results/results.csv
python scripts/07_experiments.py --episodes 20 --seeds 101 102
```

## Results

All numbers below were produced on the machine described in
[docs/ENVIRONMENT.md](docs/ENVIRONMENT.md). Seeds, sample counts and per-seed breakdowns
are in `results/results.json`. No result is copied from the upstream README.

| Component | Metric | Value |
|---|---|---|
| Scripted expert (language-conditioned pick & place) | success | **99.5 %** (199/200 episodes) |
| Reactive state-feedback expert | success | **100 %** (20/20) |
| World model (state transition) | TCP / cube position MAE | **0.3 mm / 0.7 mm** |
| Learned VLA policy, BC (200 ep) | closed-loop success | **0 %** (0/40) |
| Learned VLA policy, DAgger (360 ep, 3 rounds) | closed-loop success | **0 %** (0/40) |
| Inference latency (CPU, batch 1) | per step | 20–27 ms |

**Read this before the table:** the scripted pipeline works end to end, the world model is
accurate, and **the learned policies do not succeed in closed loop**. That is the measured
result, not a missing run — and the report in [docs/RESULTS.md](docs/RESULTS.md) explains
why in detail (the gripper closes on empty space ~2 cm off the cube; the frozen features
cannot resolve the cube's depth coordinate, verified by an independent ridge probe with
R² ≈ 0.0–0.38). Two of the three learned components work; the pixel-to-action policy is an
open problem on this hardware and is reported as such.

## How it works

```
camera (64×64) ──► frozen ResNet-18 ─┐
instruction ─────► frozen MiniLM ────┼─► fusion MLP + head ─► 4-D action ─► resolved-rate IK ─► MuJoCo
proprio (8-D) ───────────────────────┘                                   │
                                                                         ▼
                                          world model (s, a) → s' ─► candidate-action scoring
```

* **Scene** — table, 4-DOF arm (yaw + 3 pitch joints), parallel-jaw gripper, three cubes
  and three bins, all built from MuJoCo primitives. No external model files.
* **Action** — `(dx, dy, dz, gripper)` in `[-1, 1]`; `0.02 m` per control step, via a
  4-D resolved-rate IK task (position + tool pitch).
* **Language** — a deterministic parser turns the sentence into a validated
  `TaskSpec(target_color, destination_color)`; the raw sentence is also embedded by MiniLM.
* **Data** — 200 scripted-expert episodes (8,379 steps) from the state-feedback expert,
  plus DAgger rounds that add policy-visited states labelled by the same expert.
* **Policy** — behaviour cloning with episode-level train/val/test splits.
* **World model** — 2-layer MLP over `(state, action)` predicting the state delta.

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md),
[docs/DATASET.md](docs/DATASET.md), [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Tests and quality

```bash
python -m pytest tests -q        # 65 tests
ruff check vla_wm scripts tests  # lint
mypy vla_wm                      # type check (non-blocking)
```

The suite covers instruction parsing (paraphrases, missing/ambiguous/unsupported
instructions), observation and action contracts, IK accuracy, expert integration, dataset
splitting (no episode leakage), model shapes, checkpoint round-trips, and metric math.
CI runs the tests on Windows and Linux for Python 3.10 and 3.11
(`.github/workflows/research_extensions_ci.yml`).

## What is not here

Hardware, ROS, real sensors, VLA foundation-model fine-tuning, video-generative world
models, and the upstream Qwen3-VL / Jev / Isaac demos (blocked on this hardware — see
[docs/LIMITATIONS.md](docs/LIMITATIONS.md)).

## Attribution

Built on the MIT-licensed `VLM-VLA-Embodied-Agents` repository
(`LICENSE`, © 2026 Masoud Jafaripour). The `LICENSE` file and all upstream code are
unmodified; `docs/ARCHITECTURE.md §Original contributions` lists exactly what is new here.
