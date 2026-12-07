---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
  - lora
  - peft
  - gvpo
  - reinforcement-learning
  - tool-use
  - negative-result
  - research
---

# HelioGuard GVPO arm A adapters (3 seeds): no demonstrated improvement

Three LoRA adapters (training seeds 0, 1 and 2) from **GVPO** (Group Variance Policy Optimization) training of the HelioGuard SFT model on a simulated satellite-operations environment.
**The pre-registered verdict is "no demonstrated improvement" over the SFT model.** They are published as a record of a negative result, so others can check it. **Do not use them for operational decisions**; HelioGuard recommends, humans decide.

Code, pre-registration and full outcome: <https://github.com/nithinraj49/helioguard> (`docs/phase6_gvpo_gates.md`, sections 7 and 9).

## What these adapters are
- Arm A of the pre-registered experiment: GVPO with the **step+final reward** (`total_return`, the sum of all step rewards plus the final reward). Arms B (GRPO baseline) and C (GVPO with outcome-only reward) were **not run**, for time and compute reasons.
- Each adapter is a **second** LoRA, trained on top of the SFT model: the HelioGuard SFT adapter (Qwen2.5-1.5B-Instruct + LoRA, `<sft-adapter-repo>`) is merged into the base weights first, and the GVPO adapter is applied to that merged model.
  **They do not work on the plain base model.** Folders: `seed0/`, `seed1/`, `seed2/`, each with `adapter_config.json` and `adapter_model.safetensors`.
- The reference policy used in training was the SFT model (the new adapter disabled), so at step 0 the policy equals the SFT model.

## Intended use
Research on reinforcement learning for tool-using agents in a **simulated** environment, and checking or reproducing this negative result. Not for operations, not as a better model than the SFT adapter (it is not shown to be).

## Training
- Starting point: the registered SFT adapter (200 steps, 800 expert traces; see its card). Training tasks only (never the 50 held-out evaluation tasks).
- Pre-registered budget, fixed before any run: **30 optimizer steps**, each step 2 training tasks x 8 sampled attempts (60 task groups, 480 episodes per seed). Temperature 0.7, top-p 0.95, up to 256 new tokens per turn.
- GVPO: rewards centred within each group of 8 and **never divided by the group standard deviation**; beta 0.1; weights asserted to sum to zero; no replay (updates use only samples from the current policy).
  LoRA rank 16, alpha 32; AdamW, learning rate 5e-5 (3 warm-up steps, then constant), gradient clip 1.0; fp16 on a Colab T4; training seeds 0, 1, 2.
- The hyperparameters were guesses fixed in advance and not tuned on evaluation results.

## Pre-registered gates (applied to arm A; written and committed before any GVPO code or run)
GVPO is said to improve on the SFT model only if **all** of G0 to G5 hold.

| Gate | Rule |
|---|---|
| G0 precheck | at least 40% of 100 precheck groups of 8 attempts have non-identical final rewards |
| G1 format | valid-submission rate at least 0.90 in each seed |
| G2 improvement (primary) | paired mean difference in final reward against SFT, 95% CI lower bound above 0 |
| G3 value | mean final reward, 95% CI lower bound above +0.743 (the no-tool plan) |
| G4 consistency | paired difference against SFT above 0 in each seed taken alone |
| G5 percent optimal | seed-averaged percent optimal above SFT's 24% |

## Results (50 held-out tasks, greedy, one attempt, final step-30 checkpoint)

**Verdict: no demonstrated improvement.** G0, G1 and G3 pass; **G2, G4 and G5 fail.**

| Gate | Measured | Verdict |
|---|---|---|
| G0 | 83 of 100 groups had non-identical final rewards (threshold 40%) | pass |
| G1 | valid rate 1.00, 1.00, 1.00 | pass |
| **G2** | paired difference vs SFT **+0.0405** (95% CI **-0.0177 to +0.1282**) | **fail** |
| G3 | mean final reward +0.8651 (95% CI +0.8031 to +0.9152) | pass |
| **G4** | per seed +0.0643, +0.0680, **-0.0109** | **fail** (seed 2) |
| **G5** | 24.0% optimal (95% CI 14.0% to 34.7%), the same as SFT, not above | **fail** |

**Per seed, against the SFT model (mean final reward +0.825, 24% optimal):**

| Seed | Mean final reward (95% CI) | Paired difference vs SFT (95% CI) | Percent optimal | Tasks better / worse / unchanged | Steps with no gradient |
|---|---|---|---|---|---|
| 0 | +0.8890 (+0.8241 to +0.9398) | **+0.0643** (-0.0051 to +0.1613) | 22% | 3 / 5 / 42 | 8 of 30 |
| 1 | +0.8927 (+0.8298 to +0.9417) | **+0.0680** (+0.0031 to +0.1596) | 26% | 5 / 1 / 44 | 6 of 30 |
| 2 | +0.8137 (+0.7267 to +0.8872) | **-0.0109** (-0.0830 to +0.0847) | 24% | 10 / 19 / 21 | 8 of 30 |

Reference points: SFT +0.825 (95% CI +0.717 to +0.908); scripted no-tool plan +0.743; scripted tool-informed expert +0.948 (arm A's CI lies below the expert's).

What the numbers show, descriptively (post hoc, not gates):
- Seeds 0 and 1 left 42 and 44 of 50 tasks exactly as SFT; seed 2 changed 29 tasks and was net slightly negative.
- The mean gain is accounted for by one or two tasks that SFT got badly wrong (a ground-window rule violation): without `eval_storm_20010512_2` the seed-averaged difference is +0.0045 (CI about -0.024 to +0.040); without it and `eval_storm_20110429_5`, -0.0088 (CI about -0.029 to +0.013).
- Training reward showed no consistent rise; the share of training groups with identical rewards roughly doubled by the last 10 steps (to 50 to 60%), so later steps carried less signal. The policy stayed close to the SFT reference.

## Limitations
- **A short budget.** 30 steps and 60 task groups per seed were registered in advance and accepted; a null result here may reflect the budget and not the method. This is not evidence that GVPO cannot help.
- Three seeds and 50 held-out tasks give wide intervals; the spread between seeds (seed 2 differs from seed 0 on 29 tasks) is as large as the effect tested.
- **No reward covers the decision step** in this environment except the final reward, so the step+final signal adds only tool-call shaping; the planned outcome-only ablation (arm C) and the GRPO baseline (arm B) were not run, so no comparison between GVPO and GRPO exists.
- Seed 0 crashed at step 10 (the gradient scaler cannot step an update with no gradient); this was fixed without changing any gate or hyperparameter and the run resumed from its step-9 checkpoint (`docs/phase6_gvpo_gates.md`, section 10). Its steps 1 to 9 ran on the code before the fix.
- Simulated environment only; spacecraft, fleets and thrust values are illustrative. **Not for operational use; recommend-only.**

## How to load
```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

base_id = "Qwen/Qwen2.5-1.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float16)
model = PeftModel.from_pretrained(model, "<sft-adapter-repo>").merge_and_unload()   # step 1: the SFT adapter, merged
model = PeftModel.from_pretrained(model, "<this-repo>", subfolder="seed0")           # step 2: one GVPO adapter on top
```
Use the HelioGuard harness (strict parser, compact observations) from the GitHub repository. Evaluation used exactly this stack (`--base-adapter` SFT, `--adapter` GVPO).

## Licence and notices
- Adapter weights: Apache-2.0. Base model: Qwen2.5-1.5B-Instruct (Apache-2.0 per its model card), by the Qwen team, Alibaba Cloud.
- **NRLMSIS (non-commercial).** The training and evaluation environment uses an illustrative reference atmosphere, not NRLMSIS. Other HelioGuard code (real-index replays, density-correction experiments) uses **NRLMSIS 2.0 through `pymsis`,
  which the U.S. Naval Research Laboratory licenses for academic, non-commercial use only**; commercial use of those paths needs NRL's permission. Apache-2.0 here does not change that (`THIRD_PARTY.md` in the GitHub repository).
- **Space-Track.** No Space-Track data was used in this training and none is included; raw Space-Track data is not redistributed anywhere in the project, and Space-Track's terms restrict redistributing it.
- Geomagnetic indices: GFZ Potsdam Kp index (Matzka et al. 2021, doi:10.1029/2020SW002641), accessed through CelesTrak.

## Citation
No paper. Please cite the repository: HelioGuard, Nithin Raj, 2026, <https://github.com/nithinraj49/helioguard>. GVPO method: Group Variance Policy Optimization (see the repository's `docs/phase6_gvpo_gates.md` for the exact formulation implemented).
