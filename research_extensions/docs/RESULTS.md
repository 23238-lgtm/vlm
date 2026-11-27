# RESULTS

Every number below was produced by a command in this repository on the machine described in
`docs/ENVIRONMENT.md` (Windows 11, 12 logical CPUs, 6.3 GB RAM, CPU-only PyTorch 2.11).
Raw outputs are in `results/`. Nothing here is estimated or copied from a paper.

**Headline:** the *scripted* language-conditioned pipeline works (99.5 % pick-and-place
success). The *learned* policies do not succeed in closed loop yet (0 success in every
configuration tested), and the report below is mostly about diagnosing why. That gap is the
honest result of this project, not a rounding artefact.

---

## 1. Environment and scripted controllers

| Check | Result | Evidence |
|---|---|---|
| Environment self-check | **11 / 11 pass** | `scripts/01_verify_environment.py` |
| Reset determinism (same seed, two envs) | identical states | same script |
| Malformed action rejected | yes (`ValueError`) | same script |
| Offscreen rendering | RGB 64×64 + depth, range 0.55–6.37 m | same script |
| Phase-machine expert | **199 / 200 episodes = 99.5 %**, mean 41.9 steps | `scripts/02_collect_data.py` |
| Reactive (state-feedback) expert | **20 / 20 = 100 %**, mean 34.6 steps | `ReactiveExpert.run` sweep |
| Demo GIF | 43 frames, 190 KB | `outputs/baseline_demo.gif` |

The expert failure is a rare grasp miss on an unlucky cube pose; it is kept in the dataset
rather than filtered, so the dataset statistics are not silently cleaned.

## 2. Dataset

| | BC dataset (`data_bc/`) | DAgger dataset (`data/`) |
|---|---|---|
| Episodes | 200 | 360 (200 expert + 160 aggregated) |
| Samples | 8,379 | 15,773 |
| Distinct instructions | 52 | ~90 |
| Images | `images.npy`, 102,961,280 B | 156 MB |
| Mean expert success | 99.5 % | 98 %+ (aggregated, mixed policy) |

## 3. World model (state-transition)

Trained on `(state_t, action_t, state_{t+1})` with a delta-prediction objective
(`scripts/04_train_world_model.py`, 23.7 s).

| Metric | Value |
|---|---|
| Test MSE (normalised) | 2 × 10⁻⁶ |
| TCP position MAE | **0.3 mm** |
| Cube position MAE | **0.7 mm** |
| Gripper width MAE | < 1 mm |

One-step state prediction in this scene is essentially solved, which is expected: the
dynamics are smooth, near-deterministic and low-dimensional. It is useful as a *planner /
critic* component, and it is **not** evidence that a video-generating world model works.

## 4. Learned policy — the negative result

All learned runs use the same protocol: episode-level split, frozen encoders with cached
features, 60 epoch budget with early stopping, closed-loop evaluation on 40 unseen episodes
(seeds 101 and 102, 20 each) with unseen instruction paraphrases.

| Run | Data | Vision features | Gripper loss weight | Test MSE | MAE per dim (x, y, z, grip) | Closed-loop success | Mean collisions/ep |
|---|---|---|---|---|---|---|---|
| `runs/dagger/round0` (BC) | 200 ep | global 512-D | 1 | 0.0356 | 0.101 / 0.149 / 0.085 / 0.012 | **0 / 40 (0 %)** | 22.8 (s101), 25.4 (s102) |
| `runs/dagger/round1` | 280 ep | global 512-D | 1 | 0.0719 | — | not evaluated | — |
| `runs/dagger/round2` (DAgger) | 360 ep | global 512-D | 1 | 0.1400 | — | **0 / 40 (0 %)** | 19.8, 20.2 |
| `runs/vla_gw` | 360 ep | global 512-D | 5 | 0.7937 (weighted) | 0.246 / 0.386 / 0.295 / 0.083 | **0 / 40 (0 %)** | 13.6, 19.6 |
| `runs/vla_spatial` | 360 ep | spatial 1024-D | 5 | 0.6927 (weighted) | 0.242 / 0.408 / 0.310 / 0.087 | **0 / 40 (0 %)** | 20.6 |
| `runs/vla_bc_spatial` | 200 ep | spatial 1024-D | 1 | 0.0555 | 0.111 / 0.149 / 0.091 / 0.012 | **0 / 40 (0 %)** | **11.1** (best) |

Inference latency, all runs: **20–27 ms per step** on CPU (batch 1, including the frozen
ResNet-18 forward pass).

### Grasp-level diagnostic (12 episodes, `runs/vla_bc_spatial`)

Success is 0 %, so the question is *where* the pipeline breaks. Instrumenting each episode:

| Behaviour | Count |
|---|---|
| Gripper closed at least once (`aperture < 0.040`) | **7 / 12** |
| Target cube lifted more than 3 cm | **1 / 12** |
| Both (i.e. an actual grasp) | **1 / 12** |
| Cube ever within 10 cm of its bin | **0 / 12** |

So the gripper policy is *not* the blocker: it closes in 7 of 12 episodes. It closes on
**empty space**, roughly 2 cm off the cube, and the cube is merely nudged. This is the same
~2 cm depth error the ridge probe measures, seen from the other side. Success therefore
fails at the perception→precision link, not at the action head, not at the language
binding, and not at the environment.

### What actually goes wrong (traced, not guessed)

Per-step trace of `runs/dagger/round2` on one episode (target cube at x=0.238, y=0.037):

```
 0  tcp=[0.175 -0.009 0.183]  grip=0.057  dist_xy=0.078   (approaching)
 9  tcp=[0.211  0.020 0.135]  grip=0.060  dist_xy=0.033
13  tcp=[0.216  0.030 0.096]  grip=0.060  dist_xy=0.023   (descending)
17  tcp=[0.220  0.031 0.024]  grip=0.060  dist_xy=0.019   (at table, gripper still open)
```

The policy moves in the right direction, converges to the cube and descends to grasp
height — then **never closes the gripper**, and runs out the 70-step horizon. Every
evaluation episode ends in a timeout ("steps 70.0" in every row of every eval log).

Why it never closes:

1. **Label imbalance.** The expert holds the gripper open on ≈85 % of steps. With one
   unweighted MSE over four action dimensions, predicting "open" everywhere is close to
   optimal for the loss, and the gripper MAE (0.012) is the smallest of the four.
2. **Depth ambiguity.** Up-weighting the gripper term (`gripper_weight=5`) does make it
   close — the same trace now shows `grip` dropping to 0.39–0.74 — but the arm is then
   already **7 cm short** in x (tcp x=0.17 vs cube x=0.24) and dives into the table away
   from the cube. The gripper decision and the reaching decision are coupled, and the
   translation accuracy degraded (MAE 0.10 → 0.25) once the loss was re-weighted.

### Independent evidence that the vision features are the bottleneck

A held-out ridge probe (features → cube coordinate, fit on train episodes, scored on test
episodes) recovers the cube's **x** (depth) coordinate poorly:

| Cube | R² on held-out episodes (x) |
|---|---|
| red | 0.375 |
| green | −0.002 |
| blue | 0.088 |

The cube is 4 cm and the tolerance is ≈1 cm, so an R² of 0–0.38 is not enough. This is
consistent with the traces: the policy roughly knows *which* side the cube is on but not
where it is along the camera axis. Switching from global-pooled `layer4` features (512-D)
to `layer3`×2×2 pooled features (1024-D) preserved more spatial layout but did not fix
closed-loop success on its own within this budget.

### DAgger did not rescue it

Three rounds (β = 1.00 / 0.60 / 0.36; 200 → 280 → 360 episodes) reduced collisions
(22.8 → 19.8 per episode) but not to zero success. Note the test MSE *rising*
0.036 → 0.072 → 0.140 across rounds: that is expected and is not a bug — each round adds
on-policy states that are harder to label, so the aggregated set is deliberately less
"clean" than the expert set. Success did not follow, which points at the perception
bottleneck rather than at covariate shift alone.

## 5. What is verified vs. what is not

**Verified by execution** — environment checks, scripted-expert success, dataset
generation and statistics, world-model metrics, every policy metric and success rate in the
table above, latency, lint (ruff clean), types (mypy clean, 19 files), 65 automated tests.

**Not verified / not attempted** — no training of any pretrained VLA foundation model, no
video-generating world model, no real hardware, no upstream MuJoCo-LLM demos (they need an
8B VLM and hosted API keys). See `docs/LIMITATIONS.md`.

## 6. Next steps implied by these results

1. Train the vision encoder end-to-end (or a small conv head) instead of using frozen
   global-pooled ImageNet features — the probe and the grasp diagnostic both say this is the
   binding constraint.
2. Render at 128×128 rather than 64×64 so a 4 cm cube spans more pixels.
3. Split the action head: categorical gripper head (BCE) + translation head with a
   reach/grasp phase signal, instead of one MSE over four dimensions.
4. Increase data to the ~1–5 k episode range; 200 episodes is small for pixel-to-action.
