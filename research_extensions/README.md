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

# 1. verify the environment (11 checks)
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

## What works

Every item below was executed on the machine described in
[docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) and its result was checked, not assumed.

| Working component | Verified result | How to reproduce |
|---|---|---|
| Simulation environment (table, 4-DOF arm, jaw, cubes, bins) | **11/11** self-checks pass: shapes, seeded reset determinism, malformed action rejected, RGB + depth rendering | `scripts/01_verify_environment.py` |
| Resolved-rate IK controller | scripted expert reaches grasp and bin tolerances | same script |
| Language parser (instruction → target/destination colours) | 6 train + 4 unseen paraphrases, 52 distinct instructions | `pytest tests/test_language.py` |
| Scripted pick-and-place expert | **99.5 %** success (199/200 episodes) | `scripts/02_collect_data.py --episodes 200` |
| Reactive state-feedback expert | **100 %** success (20/20) | `python -m vla_wm.env.reactive_expert` / test suite |
| Dataset generation | 200 episodes, 8,379 samples, episode-level splits with no leakage | `scripts/02_collect_data.py`, `pytest tests/test_dataset.py` |
| Action-conditioned world model | **0.3 mm** TCP error, **0.7 mm** cube-position error, trains in ~24 s | `scripts/04_train_world_model.py` |
| VLA policy training pipeline | trains, early-stops, checkpoints, writes metrics | `scripts/03_train_vla.py` |
| DAgger pipeline | 3 rounds, 200 → 280 → 360 episodes, history persisted | `scripts/06_dagger.py` |
| Closed-loop evaluation harness | success, collisions, step count, latency per episode | `scripts/05_evaluate.py` |
| Test / lint / type status | **65 tests pass**, `ruff` clean, `mypy` clean (19 files) | `pytest -q`, `ruff check`, `mypy vla_wm` |
| CPU inference cost | 20–27 ms per control step | `scripts/05_evaluate.py` |

## Known limitation

One component does not yet work: the **learned** policy does not succeed in closed loop
(0 % over 40 unseen episodes, in behaviour cloning, DAgger, and two feature variants). The
scripted pipeline, the language layer, the dataset, the training/eval harness and the world
model all work as described above. The failure is diagnosed in
[docs/RESULTS.md](docs/RESULTS.md): the frozen features cannot resolve the cube's depth
coordinate well enough to grasp it, so the gripper closes roughly 2 cm off the cube.
That document also records the measurements behind the statement.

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
python -m pytest tests -q        # 65 tests, all passing
ruff check vla_wm scripts tests  # lint: clean
mypy vla_wm                      # type check: clean, 19 files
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
