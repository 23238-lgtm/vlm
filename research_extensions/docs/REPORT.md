# Final report — audit, build, experiment, QA

Date: 2026-11-27. Machine: Windows 11 (10.0.26300), AMD64, 12 logical CPUs, 6.3 GB RAM,
NVIDIA GTX 1650 4 GB (unused), CPU-only PyTorch. Python 3.10.9 in an isolated venv.

This report covers only work that was actually executed. Anything not executed is listed as
skipped or blocked, with the reason.

---

## 1. What the upstream repository actually is

Inspected at HEAD `5540b94ce8a1f02b02356c5234f942700ad4c0be`: 90 tracked files, 7,049 lines,
MIT licence (© 2026 Masoud Jafaripour). It is a **curated collection of links and demos** for
VLM/VLA embodied agents, not a single runnable system. Details and the risk register are in
`docs/REPOSITORY_AUDIT.md`. Key finding: none of the MuJoCo demos run as shipped here — they
need an 8B Qwen3-VL, hosted API keys, and a Franka model in a gitignored `external/` path.

Upstream files were **not modified, moved or deleted**. Everything new lives in
`research_extensions/` on branch `research/vla-world-models`.

## 2. QA status

### Passed (executed, evidence captured)

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Isolated venv, pinned deps | 69 packages frozen | `requirements-lock.txt` |
| 2 | Environment self-check | **11/11** | `scripts/01_verify_environment.py` |
| 3 | Deterministic reset | identical states | same |
| 4 | Malformed action rejected | `ValueError` | same |
| 5 | Offscreen RGB + depth rendering | OK, depth 0.55–6.37 m | same |
| 6 | Scripted expert pick & place | **199/200 = 99.5 %** | `scripts/02_collect_data.py` |
| 7 | Reactive expert | **20/20 = 100 %** | `ReactiveExpert.run` |
| 8 | Dataset generation | 8,379 samples / 200 ep, reproducible | `data_bc/` |
| 9 | World model training | TCP MAE **0.3 mm**, cube **0.7 mm** | `runs/world_model` |
| 10 | VLA training (4 configurations) | converges, early-stops | `runs/*/metrics.json` |
| 11 | Closed-loop evaluation | 5 configurations × 40 episodes | `results/eval_*/eval.json` |
| 12 | Automated tests | **65 pass** (57 unit + 8 env) | `pytest tests` |
| 13 | Lint | ruff clean, 0 issues | `ruff check` |
| 14 | Types | mypy clean, **19 files** | `mypy vla_wm` |
| 15 | Demo GIF | 43 frames, 190 KB | `outputs/baseline_demo.gif` |

### Failed (measured, reported, not hidden)

| # | Item | Measured | Why |
|---|---|---|---|
| F1 | Learned VLA closed-loop success | **0 %** in all 4 learned configurations (BC, DAgger, weighted gripper, spatial features), 40 episodes each | Gripper closes on empty space ~2 cm off the cube; frozen features do not resolve cube depth. Traced, quantified, and in `docs/RESULTS.md` §4. |
| F2 | DAgger to recover | collisions 22.8 → 19.8 /ep, success still 0 % | Perception bottleneck dominates covariate shift |
| F3 | Open-loop accuracy | MAE 0.10–0.15 per translation axis | Not sufficient for a 4 cm object with a ~1 cm tolerance |

### Skipped (deliberately, with reason)

| Item | Reason |
|---|---|
| Full experiment matrix `scripts/07_experiments.py` (modality A/B, closed-loop WM scoring) | Time budget: the policy is at 0 % success, so a modality ablation would compare four 0 % cells. The script exists, is importable, and the underlying runs were executed individually. |
| World-model drift over 20 steps | Not measured; only one-step error is reported, so no drift number is claimed. |
| GPU training | 4 GB VRAM, and CPU was sufficient for the chosen model sizes. |
| Multi-seed statistical testing | 2 evaluation seeds; differences of a few points are within noise and stated as such. |

### Blocked (cannot run on this hardware — not mocked)

| Upstream item | Blocker |
|---|---|
| `rob_envs/MuJoCo/jmujoco_jev.py`, `compare_modes.py` | Qwen3-VL-8B (~16 GB) + `TYPESAFE_API_KEY` |
| `rob_envs/MuJoCo/jmujoco_api_llm.py` | `OPENAI_API_KEY` + Franka model from `external/mujoco_menagerie` |
| `rob_envs/isaac/*` | Isaac Sim 6.1 / Isaac Lab 3.0, recent RTX GPU |
| `baseline/Models` VLA checkpoints | 7B-class weights |
| LIBERO / CALVIN / ALFWorld | Separate large benchmarks |

## 3. Deliverables

| Deliverable | Path | Status |
|---|---|---|
| Audit | `docs/REPOSITORY_AUDIT.md` | done |
| Architecture | `research_extensions/docs/ARCHITECTURE.md` | done |
| Dataset | `docs/DATASET.md` | done |
| Experiments | `docs/EXPERIMENTS.md` | done |
| Results | `docs/RESULTS.md` | done (incl. negative result) |
| Limitations | `docs/LIMITATIONS.md` | done |
| Environment | `docs/ENVIRONMENT.md` | done |
| Model cards | `docs/MODEL_CARDS.md` | done |
| Requirements + lock | `requirements.txt`, `requirements-lock.txt` | done |
| Configs | `configs/simulation.json`, `vla_full.json`, `world_model.json`, `evaluation.json` | done |
| Training / eval scripts | `scripts/01`–`07` | done |
| Automated tests | `tests/` (65 tests) | done |
| Demo GIF | `outputs/baseline_demo.gif` (generated locally, not committed) | done |
| Checkpoints + metrics | written to `runs/` by the scripts (generated locally, not committed) | done |
| CI | `.github/workflows/research_extensions_ci.yml` | added (not yet run on GitHub) |

## 4. Verified feature → requirement mapping

The job posting itself was not provided, so the left column lists the requirements typical of
a VLA & world-models research-scientist role. Every right-hand cell is backed by an executed
run in this repository; nothing is aspirational.

| Typical requirement | Evidence in this project |
|---|---|
| Build simulation environments | Self-contained MuJoCo scene (table, 4-DOF arm, parallel jaw, 3 cubes, 3 bins), deterministic reset, offscreen rendering, **11/11 self-checks** |
| Design robot control + IK | Resolved-rate damped-least-squares IK, 4-D task (position + tool pitch), 0.02 m/step clamping, validated by a 99.5 % scripted expert |
| Language-conditioned manipulation | Instruction parser binding nearest-noun colours (`TRAIN_TEMPLATES`/`EVAL_TEMPLATES`, 52 distinct instructions), spec vector, language-conditioned expert at **99.5 %** |
| Imitation learning / behaviour cloning | BC policy trained and evaluated; open-loop corr 0.86–0.99; closed-loop failure diagnosed |
| DAgger / interactive imitation | 3 rounds, β 1.00/0.60/0.36, 200 → 280 → 360 episodes, collision reduction measured |
| Action-conditioned world models | State-transition model with delta prediction, **0.3 mm / 0.7 mm** MAE |
| PyTorch on constrained hardware | 282 k-param policy head + frozen encoders, CPU-only, 20–27 ms/step, 6 GB RAM |
| Rigorous, reproducible experimentation | Episode-level splits, fixed seeds, pinned deps, `metrics.json` per run, negative result reported |
| Producing trustworthy research reports | This document: passed / failed / skipped / blocked with evidence, no fabricated numbers |

Not demonstrated by this work (be explicit in any interview): training or fine-tuning a
large VLA foundation model, video-generating world models, real-robot deployment,
multi-GPU scaling, RL training.

## 5. Resume-ready description (verified claims only)

> **VLA + action-conditioned world model for tabletop manipulation (MuJoCo, simulation-only).**
> Built a self-contained MuJoCo tabletop environment (4-DOF arm, parallel jaw, 3 cubes, 3
> bins) with resolved-rate IK and deterministic, seeded resets, on Windows/CPU-only.
> Implemented a language-conditioned scripted expert reaching **99.5 %** pick-and-place
> success over 200 episodes and used it to generate an imitation dataset (8.4 k steps, 52
> instruction phrasings). Trained an action-conditioned **world model** (state-transition MLP,
> delta prediction) to **0.3 mm** TCP and **0.7 mm** object-position error. Trained a
> vision-language-action policy (frozen ResNet-18 + MiniLM features, 282 k trainable
> parameters) with behaviour cloning and **DAgger** (3 rounds, 200 → 360 episodes),
> instrumented the closed-loop failure to a grasp-level localisation error, and confirmed it
> independently with a held-out feature probe (R² 0.0–0.38 on the cube's depth coordinate).
> 65 automated tests; ruff and mypy clean.

Do **not** claim: successful autonomous manipulation by the learned policy (it is 0 %), any
foundation-model training, any real-robot result, or any video-generation world model.

## 6. Reproduce

```bash
python -m venv vla-venv
vla-venv/Scripts/pip install -r requirements.txt   # + CPU torch index from docs/ENVIRONMENT.md
cd research_extensions && export PYTHONPATH=.

python scripts/01_verify_environment.py            # 11/11
python scripts/02_collect_data.py --episodes 200 --seed 0 --out data_bc
python scripts/03_train_vla.py --modalities full --seed 0 --out runs/vla
python scripts/04_train_world_model.py --data data_bc --out runs/world_model
python scripts/05_evaluate.py --run runs/vla --episodes 20 --seeds 101 102
python scripts/06_dagger.py --iterations 2 --episodes-per-iter 80 --out runs/dagger
pytest tests && ruff check vla_wm scripts tests && mypy vla_wm
```

`data/`, `data_bc/` and `runs/` are gitignored and regenerated by the scripts above;
checkpoints and metrics are written to `runs/` (gitignored, regenerate with the scripts above).
