# Experiments

All experiments are simulation-only and reproducible on a CPU-only laptop. Numbers are
written to `results/results.csv` and `results/results.json` by
`scripts/07_experiments.py`; the analysis lives in `docs/RESULTS.md`.

Every condition is evaluated with the *same* `run_episode()` code path
(`vla_wm/eval/rollout.py`), the same episode horizon (70 control steps) and the same set
of evaluation seeds, so differences are attributable to the condition and not to the
harness.

## A — Scripted baseline vs learned VLA policy

| Condition | Privileged? | What it is |
|---|---|---|
| `phase_expert` | yes (reads cube poses) | fixed waypoint schedule (`env/expert.py`) |
| `reactive_expert` | yes (reads cube poses) | state-feedback controller (`env/reactive_expert.py`) |
| `vla_policy` | **no** (image + instruction + proprio) | frozen encoders + trained fusion head |

This is the reference gap: the scripted baselines are upper bounds that use information
the policy does not have. They quantify how much of the remaining failure is perception
versus control.

```bash
python scripts/05_evaluate.py --expert --episodes 40
python scripts/05_evaluate.py --run artifacts/vla_policy --episodes 40
```

## B — Modality ablation

`state` (proprioception only), `vision_state` (image + proprioception), `full` (image +
instruction + proprioception). Trained from scratch per seed with identical
hyperparameters; the only difference is which inputs the fusion MLP receives.

```bash
python scripts/03_train_vla.py --modalities state        --seed 0
python scripts/03_train_vla.py --modalities vision_state --seed 0
python scripts/03_train_vla.py --modalities full         --seed 0
```

A `vision_lang` variant (image + language, no proprioception) is available for the same
purpose; it is not part of the default sweep.

## C — World model disabled vs enabled

The same policy actor, with and without one-step world-model arbitration
(`eval/action_selection.py`). With the world model enabled, the policy's action plus 10
structured perturbations are scored by a task potential computed on the *predicted* next
state, and the lowest-cost one is executed. Costs include a term for disturbing
non-target cubes (a proxy for collisions that the state model can observe).

```bash
python scripts/05_evaluate.py --run artifacts/vla_policy --wm artifacts/world_model
```

## D — Seen vs unseen instructions

Same policy, same layouts distribution, different instruction phrasings: the 6 training
templates versus the 4 templates that never appear in training. Object positions are
randomised on every episode in *both* conditions, so "unseen positions" holds throughout;
this experiment isolates instruction generalisation.

```bash
python scripts/05_evaluate.py --run artifacts/vla_policy --templates train
python scripts/05_evaluate.py --run artifacts/vla_policy --templates eval
```

## E — World-model one-step error and multi-step drift

One-step error is measured on held-out episodes (episode-level split). Multi-step drift
rolls the model open-loop along recorded action sequences and compares against the states
MuJoCo actually produced, at horizons 1, 3, 5, 10 and 20 control steps.

```bash
python scripts/04_train_world_model.py --seed 0 --out runs/world_model
python scripts/07_experiments.py --skip-training          # writes experiment E
```

## Metrics

| Metric | Definition |
|---|---|
| task success rate | cube released inside the instructed bin at episode end |
| collision rate | fraction of episodes with ≥1 control step where a robot geom contacts a non-target cube or bin walls |
| mean steps | control steps until success or horizon |
| latency | wall-clock time of one `actor.act()` call, including the frozen vision encoder |
| WM TCP / cube MAE | mean absolute error of predicted TCP / cube positions, in mm |
| WM drift | TCP / cube MAE after an open-loop rollout of *h* steps |

## Honesty rules applied to these experiments

* No numbers are copied from the upstream README or from any paper.
* Baselines that use privileged information are labelled as such wherever they appear.
* Unverified items are explicitly marked blocked in `docs/RESULTS.md` (for example: the
  upstream Qwen3-VL / Jev demos, which need an 8B model and hosted API keys).
* Seeds and sample counts are recorded per row in `results.csv`.
* No statistical-significance claim is made anywhere; with 40–60 episodes per condition
  the confidence intervals are wide, and that is stated rather than glossed over.
