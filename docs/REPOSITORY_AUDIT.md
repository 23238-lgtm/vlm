# Repository Audit — VLM-VLA-Embodied-Agents

Audit performed for the target of building a **simulation-only, Windows-compatible VLA + action-conditioned
World Model** research system. Every claim below is tied to a file path (and line number where useful) in the
upstream tree. Nothing here is inferred from README prose alone.

## 1. Baseline provenance

| Item | Value |
|---|---|
| Repository | https://github.com/Masoudjafaripour/VLM-VLA-Embodied-Agents |
| Baseline commit (HEAD) | `5540b94ce8a1f02b02356c5234f942700ad4c0be` |
| Commit subject | "a simple collaborative task by Franka and Unitree Go1 added" |
| Tracked files | 90 |
| Python files / LOC | 31 files, 7,049 LOC (`git ls-files` + `wc -l` over `*.py`) |
| Working tree at audit time | clean (`git status --short` empty) |
| License | MIT, `Copyright (c) 2026 Masoud Jafaripour` (`LICENSE`) |
| Branch used for this work | `research/vla-world-models` (upstream `main` untouched) |

Original code is never modified by this work. All new code lives in `research_extensions/`; new docs in
`docs/`; every file under `src/`, `rob_envs/`, `baseline/`, `assets/`, `outputs/` is left byte-identical.

## 2. Directory tree (tracked files)

```
.
├── LICENSE
├── README.md
├── .gitignore
├── external/mjctrl                      # placeholder file only (see §5)
├── assets/                              # panda.png, ur5_nullspace_control.png, isaac/*.gif, vqa_sample.png
├── outputs/                             # 6 committed .mp4 demos + ur5_images/
├── src/
│   ├── pick_place_franka_claude.py      # Franka pick-and-place (scripted)
│   ├── pick_place_franka_fake.py        # kinematic "fake" pick-and-place
│   ├── pick_place_franka_fixed_gpt.py   # variant
│   ├── pick_place_nullspace.py          # Franka + null-space control
│   ├── run_mjctrl_panda.py              # thin mjctrl runner
│   ├── BC/
│   │   ├── DAgger_2D_policy.py          # DAgger, 2-link planar arm (cv2 raster obs)
│   │   ├── DAgger_3D_policy.py          # DAgger, 3-DOF spherical arm (cv2 raster obs)
│   │   └── README.md
│   ├── llm_vlm_robot_control/
│   │   ├── llm_control.py               # Qwen2.5-3B planner -> JSON subgoals -> diff-IK
│   │   ├── ur5_diffik.py                # UR5e diff IK + null-space obstacle avoidance
│   │   └── diffik_nullspace_edit.py
│   └── others/                          # test_mujoco.py, test_franka.py, test_franka_video.py, pick_place_franke.py
├── rob_envs/
│   ├── MuJoCo/
│   │   ├── jmujoco_jev.py               # flagship: MjSpec scene + Qwen3-VL-8B + Jev + diff IK
│   │   ├── jmujoco_api_llm.py           # 5-cube sorting, GPT-5.x / Qwen, 2 cameras, memory
│   │   ├── jmujoco_go1_collab.py        # Franka + Unitree Go1 collaboration
│   │   ├── compare_modes.py             # qwen/jev/combined sweep + plots
│   │   └── assets/                      # demo gifs, comparison.png
│   └── isaac/                           # Isaac Lab: franka_sim.py, minimal_sim.py, vqa_data/, h1_*.sh
├── baseline/
│   ├── ALFWorld/alfworld_eval/          # zero-shot Qwen3 on ALFWorld (+AI2-THOR demo)
│   ├── CALVIN/                          # CALVIN env setup + rollout loop
│   ├── LIBERO/                          # LIBERO env setup + rollout loop
│   └── Models/                          # VLAs.py Policy wrappers, eval.py
└── .gitignore
```

## 3. Entry points

| Entry point | CLI | Runs on this machine? |
|---|---|---|
| `rob_envs/MuJoCo/jmujoco_jev.py` | `--mode {qwen,jev,combined} --seed --task` | **No** (see §5, §6) |
| `rob_envs/MuJoCo/compare_modes.py` | `--episodes --modes --seeds` | **No** |
| `rob_envs/MuJoCo/jmujoco_api_llm.py` | `run|sweep|plot` | **No** |
| `rob_envs/MuJoCo/jmujoco_go1_collab.py` | `run|sweep` | **No** |
| `src/BC/DAgger_2D_policy.py` | `--mode {state,vision,both,all}` | Yes (needs cv2+torch; no MuJoCo) |
| `src/BC/DAgger_3D_policy.py` | same | Yes (no MuJoCo) |
| `src/llm_vlm_robot_control/llm_control.py` | script, opens `mujoco.viewer` | **No** (needs 3B LLM + menagerie) |
| `baseline/Models/eval.py` | `--policies --benchmarks` | **No** (needs LIBERO/CALVIN + 7B ckpts) |
| `baseline/ALFWorld/alfworld_eval/eval_zero_shot.py` | `--model` | No (needs `alfworld` package + task data) |
| `rob_envs/isaac/franka_sim.py` | `--record` | **No** (needs Isaac Sim on RTX-class GPU) |

## 4. Module map against VLA / World-Model requirements

| Requirement | Upstream status | Evidence |
|---|---|---|
| Camera observation | Implemented (MuJoCo `Renderer`, RGB + depth) | `jmujoco_jev.py:146-152` |
| Natural-language instruction input | Implemented, but **VLM/LLM API at inference**, no learned conditioning | `jmujoco_jev.py:109-135`, `llm_control.py:60-90` |
| Robot state | Implemented (simulator `qpos`, body `xpos`) | `jmujoco_jev.py:100-107, 392` |
| Action prediction (learned policy) | **Absent for manipulation.** Learning exists only in `src/BC/` on a cv2-drawn 2-link arm, not MuJoCo, not language-conditioned | `src/BC/DAgger_2D_policy.py:30-215` |
| Action execution in simulation | Implemented — differential IK on TCP site, position actuators | `jmujoco_jev.py:339-400` |
| Structured task representation | Partial — free-form JSON subgoals for the LLM planner; no validated task schema | `llm_control.py:48-52` |
| Expert demonstrations from sim | Partial — scripted IK expert, but exported only for Isaac (`collect_franka_vqa.py`), not MuJoCo | `rob_envs/isaac/vqa_data/collect_franka_vqa.py` |
| Behavior cloning / dataset splits | Partial — DAgger with a random 85/15 split; **no episode-level split** (leakage) | `DAgger_2D_policy.py:243-251` |
| **Action-conditioned World Model** | **Absent.** No state-transition model, no video predictor, no model-based action selection anywhere | `grep -ri "world.model\|transition"` → no matches |
| Evaluation metrics / benchmarks | Implemented for VLM decisions (success rate, latency) — not for learned policies | `compare_modes.py`, `rob_envs/MuJoCo/README.md` tables |
| Tests | **Absent.** Only `src/others/test_*.py` demo scripts, no assertions, no pytest | `find . -iname "*test*"` |
| CI | **Absent** — no `.github/` directory | `ls .github` → not found |
| Dependency spec | **Absent for the MuJoCo stack** — only `baseline/ALFWorld/alfworld_eval/requirements.txt` exists; MuJoCo deps described in prose ("use `isaac_venv`") | `find . -name requirements*.txt` |

## 5. Blocking defects for a Windows, 6 GB-RAM, 4 GB-VRAM laptop

1. **Missing model assets (network + gitignored).** Every MuJoCo entry point loads the Franka from
   `external/mujoco_menagerie/...` (`jmujoco_jev.py:39`, `llm_control.py:21`), and `external/` is in
   `.gitignore`. The tracked `external/mjctrl` is a 0-byte placeholder file, not a submodule (no `.gitmodules`).
   → Nothing in `rob_envs/MuJoCo/` runs from a clean clone.
2. **Linux-only rendering.** All documented commands set `MUJOCO_GL=egl` and call `isaac_venv/bin/python`
   (e.g. `rob_envs/MuJoCo/README.md:47,51`; `baseline/Models/eval.py:10`). `egl` is not a Windows MuJoCo
   backend (Windows uses `wgl`), and the venv paths are POSIX-only.
3. **8B-parameter VLM.** `VLM_NAME = "Qwen/Qwen3-VL-8B-Instruct"` (`jmujoco_jev.py:36`) loaded with
   `.to("cuda")` in bf16 — roughly 16 GB of weights. Impossible in 4 GB VRAM / 6 GB RAM.
4. **Hosted-API dependency.** `TYPESAFE_API_KEY` (Jev) and `OPENAI_API_KEY` (GPT-5.x) are required for the
   headline demos (`rob_envs/MuJoCo/README.md:40-60, 155-170`; `compare_modes.py:250`). No offline path.
5. **Isaac Sim.** `rob_envs/isaac/*` requires Isaac Sim 6.1 / Isaac Lab 3.0 in Python 3.12 with a recent
   RTX GPU; not installable on this hardware.
6. **Hard-coded 3B LLM viewer script.** `llm_control.py` loads `Qwen2.5-3B-Instruct` in 4-bit with
   `device_map="auto"` and opens an interactive viewer — headless-hostile and RAM-infeasible here.
7. **Windows CRLF + POSIX shell scripts.** `rob_envs/isaac/*.sh` are bash-only; `.py` files are CRLF
   (cosmetic, but affects patch/diff cleanliness).

## 6. Implemented vs. partial vs. mocked vs. absent

| Category | Items |
|---|---|
| **Implemented and self-contained** | `src/BC/DAgger_2D_policy.py`, `src/BC/DAgger_3D_policy.py` (pure numpy/cv2/torch; no external assets). `jmujoco_jev.py` scene construction via `mujoco.MjSpec` (only the XML it loads is missing). |
| **Implemented but asset/API-blocked** | `rob_envs/MuJoCo/*` (needs menagerie + 8B VLM + keys), `src/llm_vlm_robot_control/*` (needs menagerie + 3B LLM), `baseline/*` (needs benchmark suites, 7B checkpoints). |
| **Partially implemented** | Task representation (free-form JSON, no schema validation); dataset handling (random split, no episode grouping); expert data export for MuJoCo (none — only Isaac). |
| **Wired but never executed here** | `baseline/Models/VLAs.py` wrappers for RT-1/Octo/pi0/RT-2/CoT-VLA (documented as such in `baseline/Models/README.md`). |
| **Absent** | World model; learned manipulation policy; language-conditioned dataset; episode-level splits; podcast-style metrics for learned policies; tests; CI; pinned MuJoCo requirements. |

## 7. Licence and attribution

MIT. The `LICENSE` file is preserved unmodified. Upstream README statements about results are **not** reused
as our results anywhere: `docs/RESULTS.md` will only contain numbers produced by this machine, and every
inherited component is listed in `docs/ARCHITECTURE.md` and the model cards with its original source.

## 8. Risk register (for this engagement)

| Risk | Impact | Mitigation taken |
|---|---|---|
| 6 GB RAM / 4 GB VRAM | Cannot load any VLM ≥ 1B | Small CNN + small text encoder; CPU-first; batch ≤ 64 |
| MuJoCo GL rendering may fail headless on Windows | No camera observations | Verified early (§Stage 2 evidence in `docs/ENVIRONMENT.md`); fall back to off-screen `Renderer` with `MUJOCO_GL=wgl` or a non-rendering state-only mode |
| No upstream test suite | Regressions undetectable | New pytest suite in `research_extensions/tests/`, CI added |
| 38 GB free disk | Limits datasets/checkpoints | Datasets generated on demand as `.npz`, ≤ 100 MB; checkpoints ≤ 5 MB |
| Upstream demos un-runnable here | Cannot reproduce upstream claims | Explicitly documented as *blocked*, not reproduced; our baselines are new and self-contained |

## 9. What this work adds (original contributions)

See `docs/ARCHITECTURE.md §Contributions`. Summary: a self-contained MuJoCo tabletop pick-and-place scene built
entirely with `MjSpec` primitives (no external meshes), a scripted differential-IK expert, a validated
instruction→task-spec parser, a language-conditioned VLA policy trained by behaviour cloning with episode-level
splits, an action-conditioned state-transition world model with one/multi-step rollout evaluation, a
model-based action-selection comparison, a pytest suite, CI, and full experiment/documentation artifacts.
