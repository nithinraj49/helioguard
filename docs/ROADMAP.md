# HelioGuard roadmap (Claude Code)

Build order: HelioGuard first (it creates the shared `verispace_engine`), then the Navigator.
One session per phase. Paste the prompt, review the tests, run them, commit.

| Phase | Deliverable | Done when (planned) | Status (measured) |
|---|---|---|---|
| 0 Setup | pyproject, venv, pytest; tests locking Phase 1 results | Tests pass, physics unchanged | Done |
| 1 Engine core | `verispace_engine`: tool registry, trace + tool-call schema, verifier base, env base | Any tool or rule plugs in via one interface | Done |
| 2 Real physics + data | pymsis density from real F10.7/Ap, sgp4/Orekit, CelesTrak history | Feb 2022 and May 2024 replays use real data | Done |
| 3 Tools | simulate_decay, check_feasibility, min_safe_altitude, qaoa_schedule, qnn_density_correction | Each tested; QAOA vs OR-Tools, QNN vs same-size MLP | Done. QAOA is reported next to OR-Tools (OR-Tools solves every tested instance exactly); the QNN failed its gates and is disabled |
| 4 Multi-turn RL env | scenario generator, tool execution, step verifier, tool-use cost, held-out sets, loophole tests | Thousands of scenarios; wrong answers fail every rule | Done |
| 5 Harness | prompts, strict parser, group rollouts, logging, eval vs rule baseline and base Qwen | One command runs a full evaluation | Done |
| 6 GVPO training | Qwen 1.5B to 4B + LoRA, curriculum, ablations (no quantum tools; outcome-only reward) | Planned criterion (not met): trained agent improves on the base model and the rule-based plan on held-out storms | Criterion NOT met. SFT: format learned, tool calls copied from a scripted expert, Gate B failed (+0.825, CI +0.717 to +0.908), only matches the rule-based plan. GVPO arm A (3 seeds, 30-step budget): no demonstrated improvement (G2, G4, G5 failed). Arms B and C not run |
| 7 Quantum benchmarks | larger QAOA, QNN on real decay, quantum RL sub-policy experiment | Benchmark tables published | Partly done. QAOA scaling (6 to 20 qubits): beats uniform sampling, does not solve the problem, no quantum advantage. QNN on real decay data: failed its gates. Quantum RL sub-policy: not started |
| 8 Product app | FastAPI backend, live NOAA/CelesTrak, console UI from prototype, deployment guardrail | Operator loads a fleet, gets verified recommendations | Not started |
| 9 Release | README, notebooks, preprint draft, LinkedIn | Public repo and first post | Not started (release preparation only: licence, third-party notices, audit) |

The "Done when" column is the original plan. Status is measured results only; the gate documents in `docs/` hold the numbers.

## Compute notes
- Phases 0 to 5 and 7 run on a laptop (QAOA and QNN on PennyLane simulators, `lightning.qubit`).
- Phase 6 needs a GPU. Use LoRA (Unsloth) and a fast rollout engine (vLLM). Start with a 1.5B model.
- Optional later: run QAOA on real quantum hardware through a PennyLane device plugin.

## Session prompts
See `FIRST_PROMPTS.md` in the repository root.
