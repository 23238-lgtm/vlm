# Limitations

Written to be defensible in an interview: what this project does **not** do, and why.

## Scope

1. **The world model is a state-transition model, not a video generator.** It predicts a
   13-D vector (TCP, gripper aperture, three cube centres) one action ahead. It does not
   render future frames, does not model contact, and cannot represent appearance,
   deformation or occlusion. Calling it a "world model" is standard in the model-based RL
   sense; it is *not* a Genie/Sora-style generative world model.

2. **No physical robot, no ROS.** Everything runs in MuJoCo. There is no hardware driver,
   no real camera, no latency or calibration from a real system.

3. **No fine-tuning of a VLA foundation model.** The encoders (ResNet-18, MiniLM) are
   frozen and ImageNet/text-pretrained; only a 282 k-parameter fusion head is trained.
   This is *not* OpenVLA/π0/SmolVLA fine-tuning. The upstream repo's `baseline/Models/`
   wrappers for those models are wired but were not executed here (they need multi-GB
   checkpoints and, in some cases, a CUDA GPU).

4. **Language understanding is shallow.** The parser handles a closed colour grammar with
   phrasing variation. It cannot handle negation of the "not white" kind used in the
   upstream demos, spatial relations, or arbitrary nouns. Unknown colours raise a typed
   error rather than silently guessing.

5. **Small scene.** Three cubes, three bins, one camera, one task family
   (pick-and-place between coloured objects). No stacking, no drawers, no articulated
   objects.

## Measured weaknesses

6. **Behaviour cloning alone failed in closed loop.** The frozen global-pooled ResNet-18
   features localise cube depth only weakly (held-out ridge probe: R² 0.38 for the red
   cube's x, ≈0.0 for green and blue), and plain BC drifted off the demonstration
   distribution. This is the textbook covariate-shift failure and the reason DAgger is
   included. The exact BC and DAgger numbers are in `docs/RESULTS.md`.

7. **Gripper is a simplified parallel jaw.** It relies on friction with a box-shaped
   finger pair; it cannot do in-hand manipulation or re-grasping.

8. **No statistical significance testing.** Evaluation uses 20–40 episodes per condition
   per seed across 2–3 seeds. Differences of a few percentage points are within noise and
   are reported as such.

## Blocked items (explicitly not reproduced)

| Upstream item | Why blocked here |
|---|---|
| `rob_envs/MuJoCo/jmujoco_jev.py`, `compare_modes.py` | Needs Qwen3-VL-8B (~16 GB) + a hosted `TYPESAFE_API_KEY`; the model does not fit in 4 GB VRAM / 6 GB RAM |
| `rob_envs/MuJoCo/jmujoco_api_llm.py` | Needs `OPENAI_API_KEY` and the Franka model from `external/mujoco_menagerie` |
| `rob_envs/isaac/*` | Needs Isaac Sim 6.1 / Isaac Lab 3.0 on a recent RTX GPU |
| `baseline/Models` real VLA checkpoints | 7B-class weights; not feasible on this hardware |
| `baseline/ALFWorld`, `LIBERO`, `CALVIN` | Benchmark suites and their data are separate, large downloads |

None of these were replaced by mocks that pretend to run: they are simply out of scope,
and the extension provides a self-contained path that *does* run.

## The headline limitation: the learned policy does not succeed

Stated plainly because it is the most important finding: **every learned policy trained in
this project scored 0 % closed-loop success** (40 unseen episodes per configuration, four
configurations: BC, DAgger, up-weighted gripper loss, spatial features).

What it does do correctly, from instrumentation rather than intuition:

- it binds the instruction to the right colour and moves toward the correct side of the table;
- it converges to within ~2 cm of the target cube and descends to grasp height;
- it closes the gripper in 7 of 12 traced episodes.

What it does not do: close on the cube itself. It lifts the target cube in 1 of 12 episodes.
The error is the cube's **depth** coordinate — precisely the quantity a global-pooled
ImageNet descriptor loses and the quantity a held-out ridge probe recovers worst
(R² 0.375 / −0.002 / 0.088 for red / green / blue).

This is reported, not papered over. Fixing it needs a different perception or action
representation (trained encoder, higher resolution, or a grasp-phase classifier with
geometric supervision), not more of the same. See `docs/RESULTS.md` §4–6.

Consequence for the claim "a working language-conditioned manipulation pipeline": the
*scripted* pipeline is working and reproducible (99.5 %); the *learned* one is a research
prototype that imitates to within ~1 cm open-loop but does not yet close the loop.
