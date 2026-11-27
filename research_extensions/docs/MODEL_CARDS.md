# Model cards

Three models are involved. Two are frozen third-party pretrained encoders; one is trained
here. Nothing is fine-tuned from a VLA foundation model.

---

## 1. Vision encoder — frozen ResNet-18

| Field | Value |
|---|---|
| Source | `torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)` |
| Parameters | 11.7 M (of which **0** are trained here) |
| Pretraining data | ImageNet-1k classification (third party, not redistributed) |
| Input | 64×64×3 uint8, ImageNet mean/std normalisation |
| Output | 512-D global-average-pooled feature |
| Trained by this project | **No** — `requires_grad=False`, always in `eval()` mode |
| Where used | `vla_wm/models/encoders.py::VisionEncoder`; features cached via `scripts/` pipeline |
| Known limitation | Global average pooling discards most spatial detail; a held-out ridge probe recovers cube depth only weakly (see `docs/RESULTS.md`). This is the main driver of grasp misses. |

## 2. Text encoder — frozen MiniLM

| Field | Value |
|---|---|
| Source | `sentence-transformers/all-MiniLM-L6-v2` |
| Parameters | 22.7 M (**0** trained here) |
| Pretraining data | Large sentence-pair corpora (third party, not redistributed) |
| Input | instruction string (truncated), mean-pooled and L2-normalised |
| Output | 384-D sentence embedding |
| Trained by this project | **No** |
| Alternative | `SpecTextEncoder` — deterministic 6-D one-hot of the parsed task spec (no pretrained weights, no download) |

## 3. VLA policy head — trained here

| Field | Value |
|---|---|
| Architecture | 3 modality branches (Linear → SiLU → Dropout → LayerNorm) → 2-layer fusion MLP (256) → linear head → `tanh` |
| Trainable parameters | **282,244** with global 512-D vision features; **347,780** with spatial 1024-D features (measured by `VLAPolicy(cfg).n_trainable`) |
| Inputs | 512-D vision feature, 384-D text feature, 8-D proprioception |
| Output | 4-D action `(dx, dy, dz, gripper)` bounded to `[-1, 1]` |
| Training data | Scripted-expert demonstrations in the MuJoCo tabletop scene (see `docs/DATASET.md`); DAgger rounds add policy-visited states labelled by the same expert |
| Objective | Mean squared error to the expert action |
| Splits | Episode-level 70/15/15; no trajectory appears in two splits |
| Seeds | Training seed recorded in `metrics.json`; evaluation seeds in `results.json` |
| Intended use | Research reproduction in simulation only |
| Out-of-scope use | Real robots, safety-critical control, any physical actuation |
| Known limitation | Imitation-learned; degrades on layouts far outside the demonstration distribution. It is a policy head over frozen features, not a foundation model. |

## 4. World model — trained here

| Field | Value |
|---|---|
| Architecture | 2-layer MLP (128) over concatenated `(state, action)`, predicting the state **delta** |
| Trainable parameters | ~38 k |
| State | 13-D: TCP xyz, gripper aperture, three cube centres |
| Input | 13-D state + 4-D action |
| Output | 13-D next state |
| Training data | Same simulation episodes; `(state_t, action_t, state_{t+1})` triples |
| Splits | Episode-level, identical split function as the policy |
| Initialisation | Output layer zeroed, so the untrained model is the identity transition |
| Intended use | One-step prediction, multi-step rollout analysis, candidate-action scoring |
| Not a video model | It does not predict pixels, contacts, appearance or occlusion. See `docs/LIMITATIONS.md`. |
