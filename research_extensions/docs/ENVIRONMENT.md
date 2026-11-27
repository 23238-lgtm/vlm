# Environment and installation

Everything in this file was executed on the target machine. Where something could not be
verified it says so.

## The machine (measured)

| Item | Value | How it was measured |
|---|---|---|
| OS | Windows 11 Home, build 10.0.26300 | `systeminfo` |
| Architecture | AMD64 (x64) | `systeminfo`, `platform.machine()` |
| CPU | 12 logical processors | `os.cpu_count()` |
| RAM | 6.3 GB total, ~0.7 GB free at install time | `GlobalMemoryStatusEx` via `scripts/01_verify_environment.py` |
| GPU | NVIDIA GeForce GTX 1650, 4096 MiB, driver 555.99, CUDA 12.5 driver | `nvidia-smi` |
| Disk free | 38 GB on `C:` | `df -h` |
| System Python | 3.10.9 (`...\Programs\Python\Python310`) | `python --version` |

**The GPU is not used by this project.** PyTorch was installed from the CPU wheel index
on purpose: the models here are a 282 k-parameter MLP head over cached frozen features,
which trains faster on CPU than the GPU setup/transfer overhead would cost, and it keeps
the install to ~250 MB instead of ~2.5 GB. `torch.cuda.is_available()` is `False` in the
project environment and every result in `docs/RESULTS.md` was produced on CPU.

## Environment used

An isolated virtual environment was created *outside* the repository so nothing is added
to the git tree:

```powershell
# PowerShell, from the parent directory of the clone
python -m venv vla-venv
.\vla-venv\Scripts\python.exe -m pip install --upgrade pip
.\vla-venv\Scripts\python.exe -m pip install mujoco==3.3.7 numpy==2.2.6 pillow
.\vla-venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.\vla-venv\Scripts\python.exe -m pip install transformers==5.6.2 pytest matplotlib pandas ruff mypy
```

Installed versions verified by import:

| Package | Version |
|---|---|
| mujoco | 3.3.7 |
| numpy | 2.2.6 |
| torch | 2.11.0+cpu |
| torchvision | 0.26.0+cpu |
| transformers | 5.6.2 |
| pillow | 12.2.0 |

`requirements.txt` pins the direct dependencies; `requirements-lock.txt` is the full
`pip freeze` of the environment that produced the results.

## Rendering on Windows

`rob_envs/MuJoCo` upstream runs its demos with `MUJOCO_GL=egl`, which is a **Linux**
MuJoCo backend. On Windows MuJoCo uses **WGL**, and no `MUJOCO_GL` setting is needed.
This was verified directly:

```
[PASS] image shape is (64, 64, 3) uint8
[PASS] depth rendering works  [range=(0.55, 6.37)]
```

Offscreen rendering works in a normal Windows session without an interactive MuJoCo
viewer. Nothing in this extension opens a GUI window.

## Verifying the install

```bash
cd research_extensions
python scripts/01_verify_environment.py     # 11 checks, exits non-zero on failure
python -m pytest tests -q                   # 65 tests
```

Recorded output of the verification script on this machine:

```
  [PASS] image shape is (64, 64, 3) uint8
  [PASS] proprio shape is (8,)
  [PASS] world state shape is (13,)
  [PASS] image is not constant
  [PASS] reset is deterministic (same seed -> same layout)
  [PASS] different seeds give different layouts
  [PASS] malformed action is rejected
  [PASS] step returns a valid observation
  [PASS] depth rendering works
  [PASS] scripted expert succeeds on 10/10 episodes
  [PASS] demonstration GIF written (outputs/baseline_demo.gif, 190 KB, 43 frames)
11/11 checks passed
```

## Network access

Two small pretrained artifacts are downloaded once and then cached by their libraries:

* `resnet18-f37072fd.pth` — 44.7 MB, `download.pytorch.org`
* `sentence-transformers/all-MiniLM-L6-v2` — ~90 MB, Hugging Face

No API keys are required anywhere in this extension, and no secrets are stored in the
repository. If both downloads are unavailable the vision/text encoders cannot be built;
there is no offline fallback for the pretrained encoders (the deterministic task-spec
encoder is available for language, but the vision encoder has no substitute here).
