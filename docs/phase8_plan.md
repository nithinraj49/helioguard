# Phase 8 plan: the storm-response console

Planning document, written 2026-12-08. **Nothing here is built.** It changes no code, gate or result. HelioGuard recommends; humans decide.
Phase 8 has two stages. **8a** is a static replay demo of the February 2022 storm, hosted as a Hugging Face static Space and fed only by precomputed results from this repository's own tools. **8b** is a live FastAPI version; it is listed here so 8a does not close doors, but it is **not scheduled**.

## 1. What 8a is, and what it is not
- **Is:** a read-only web page that replays one storm with the repository's physics tools and verifier: what the orbit does with and without an action, what the physics says about each action, what the tools recommend, a briefing that can be copied, and a collapsed "Under the hood" section.
- **Is not:** an AI decision-maker, a live service, a flight tool, or a place to run models. No language model, adapter, training or GPU is involved. No input from the visitor changes any number.
- **Why static first:** the repository's results are reproducible offline (the Phase 0 tests lock the Feb 2022 numbers), a static Space needs no server, and the licensing questions in section 5 are easier to settle for fixed, labelled results than for a live service.

## 2. What already exists (inventory)
| Need | Existing piece |
|---|---|
| Orbit decay physics, with and without thrust | `helioguard/physics.py` (`simulate`, `can_raise`, `drag_force`), reference atmosphere `helioguard/atmosphere.py` |
| The scenario and the illustrative satellite | `helioguard/scenarios.py` (`STARLINK_LIKE`, `FEB_2022`, `FEB_2022_QUIET`); values are **illustrative** |
| Tools that return plain numbers | `helioguard/tools/physics_tools.py`: `SimulateDecay` (hourly altitudes), `CheckFeasibility` (drag and thrust in mN), `MinSafeAltitude` |
| Ranking of actions, and step-by-step checks of a decision trace | `helioguard/verifier.py` (`best_action`, `verify_trace`); `demo.py` prints the naive (0 of 4) and physics-aware (4 of 4) traces |
| Real storm indices | `helioguard/data/noaa.py` over the committed excerpt `tests/fixtures/sw_feb2022.csv` (CelesTrak SW-All); real Kp series also inside `tasks/eval.jsonl` (`eval_storm_20220203_*`) |
| Real-index replay through NRLMSIS | `helioguard/replays.py` (`build_replay(FEB_2022_REAL, sw_path=...)`), `demo_replays.py`; **NRLMSIS is non-commercial (section 5)** |
| Fleet schedule: exact, OR-Tools, QAOA | `helioguard/tools/qaoa_schedule.py` (`solve_exact`, `solve_ortools`, `solve_qaoa`); benchmark in `results/phase7/summary.json` and `results/phase7/results.md` (`scripts/phase7_report.py`) |
| Measured outcomes for "Under the hood" | `reports/qnn_density_report.json`, `results/phase6/sft_1p5b_eval_summary.json`, `results/phase6/gvpo/outcome_analysis.json`, `tasks/baselines.json` |
| UI starting point | `docs/prototype/helioguard_console.html`: dark storm-response style, Barlow Condensed headings, orange accent, three.js r128 globe, 2D view, copyable briefing, a collapsed "Under the hood" |

**What does not exist:** an export step. `demo.py` and `demo_replays.py` print to the terminal and no script writes the results as files. 8a needs one thin script that calls the existing tools and writes JSON; it must not change any physics (section 4.2).

## 3. Decisions needed from the owner before 8a starts
1. **NRLMSIS output on a public page.** NRLMSIS 2.0 is licensed by the U.S. Naval Research Laboratory for academic, non-commercial use only (`THIRD_PARTY.md`). Showing numbers derived from it on a public Space is a use of the model's output. Options:
   **(a)** keep the page to the reference-atmosphere scenario (no NRLMSIS output at all); **(b)** include the real-index layer, labelled non-commercial, after checking with NRL; **(c)** include it with the note and accept the risk. **Recommendation: (a) for the first release, (b) as a later addition.**
2. **Which Feb 2022 story to tell.** The repository holds two results that differ, and the page must not blur them. With the illustrative x1.5 density multiplier (the "up to 50%" SpaceX figure) raising is infeasible and every in-orbit action loses the satellite (hours 31.8, 35.3 and 13.2). With real indices through NRLMSIS the density rises only about x1.13 (orbit-averaged peak) and raising survives (README, Phase 2: "the Phase 1 result came from the illustrative x1.5 multiplier, not from the model").
   **Recommendation:** present x1.5 as a labelled **stress case**, and state the real-index finding in words (with its number) whatever is decided in item 1.
3. **Fleet-schedule panel (QAOA next to OR-Tools).** Optional. It adds the most "quantum" surface area for the least information. **Recommendation:** leave it to "Under the hood" as the measured benchmark, with no interactive schedule.
4. **Hosting.** Space name and visibility (private first), and whether three.js and the fonts are vendored in the Space (recommended: no third-party requests from the page) or loaded from a CDN.
5. **Release prerequisites.** The repository's own release items (`docs/release_audit.md`, now largely fixed) should be settled before a public link exists.

## 4. Stage 8a: design

### 4.1 The page, in plain language
One page, no sign-in, no inputs that change numbers. Main text in plain words; the tech stack appears only in "Under the hood" (project rule 10).
Style from the prototype: dark console, Barlow Condensed headings, orange accent, the 3D globe (three.js r128) and a 2D view that can be switched on or off, and a copy button for the briefing.

| # | Section (plain-language heading) | What it shows | Data it reads |
|---|---|---|---|
| 0 | Top bar | "February 2022 storm replay", an **ILLUSTRATIVE** badge, "recommendation only; a person decides" | `scenario.json` |
| 1 | What happened | The storm in one paragraph; real Kp bars for 3 to 5 Feb 2022 | `kp_feb2022.json` |
| 2 | The satellite in this replay | Illustrative satellite (mass, area, thrust) and start altitude, each marked illustrative | `scenario.json` |
| 3 | What happens to the orbit | Altitude over 48 h for three actions (raise orbit, edge-on safe mode, hold), calm sky against the storm; 2D chart and 3D globe with a time slider | `decay.json` |
| 4 | What the physics says | Thrust against drag in mN for each action, the lowest altitude at which raising works at x1.5, x2 and x3 | `feasibility.json` |
| 5 | Recommended decision | The action the physics ranking gives under this scenario, why, and the finding that the decision that mattered came before deployment (210 km is below the 218 km at which raising works under x1.5) | `decision.json` |
| 6 | Briefing | Plain-English briefing built from the same numbers, with a **Copy briefing** button | `briefing.json` |
| 7 | Under the hood (collapsed) | How the numbers are made; the tools; the verifier and its step checks (naive 0 of 4, physics-aware 4 of 4); measured benchmarks (QAOA, QNN, language-model experiments, section 6); data sources and licences | `benchmarks.json`, `provenance.json` |
| 8 | Footer | Notices (section 6.3) | static text |

Not in 8a: the prototype's fleet editor, CSV import, launch planner, storm picker, and the in-browser "training" toys. They are live-input features (8b) and several of them make claims the results do not support (section 6.2).

### 4.2 Precomputed data files: what each is and which repository code produces it
All files go in `site/data/` (the Space's `data/` folder). Every file is produced by **one new exporter, `scripts/phase8_export.py`**, which only **calls the existing tools and reads the existing results files**; it adds no physics. Each output carries `"illustrative": true` where it applies.

| File | Contents | Produced by (existing code the exporter calls) | Locked by an existing test or file |
|---|---|---|---|
| `scenario.json` | Satellite (`STARLINK_LIKE`), the storm (`FEB_2022`: 210 km, x1.5, 48 h) and the calm control (`FEB_2022_QUIET`), all flagged illustrative | `helioguard/scenarios.py` | `tests/test_phase1_baseline.py` |
| `decay.json` | Hourly altitude for raise, edge-on and hold, calm and storm; re-entry hour where it happens | `helioguard/tools/physics_tools.py: SimulateDecay.run(action, hours)` (which wraps `physics.simulate(sample_every_s=3600)`) | README Phase 0 table: 31.8 h, 35.3 h, 19.9 h, 13.2 h; about 243 km and 166 km |
| `feasibility.json` | Drag and thrust in mN per action; `min_safe_altitude` at x1.5, x2, x3 | `CheckFeasibility.run`, `MinSafeAltitude.run(storm_multiplier=...)` | 85.1 mN against 70 mN; 218, 228, 243 km (`tests/test_physics_tools.py`) |
| `decision.json` | The ranked actions and the recommended one; the two verifier traces and their step results | `helioguard/verifier.py: best_action`, `verify_trace` (the same calls as `demo.py`) | `tests/test_phase1_baseline.py` (naive 0 of 4, physics-aware 4 of 4) |
| `kp_feb2022.json` | 3-hourly Kp for 3 to 5 Feb 2022, with source and licence fields | `helioguard/data/noaa.py: load_space_weather` over `tests/fixtures/sw_feb2022.csv` | `tests/test_noaa_data.py` |
| `briefing.json` | The briefing text and the copy text, filled from the files above by a fixed template (no free-form text) | exporter template | the data files above |
| `benchmarks.json` | Measured results quoted in "Under the hood": QAOA scaling, QNN gates, SFT and GVPO outcomes, scripted baselines | `results/phase7/summary.json` (`scripts/phase7_report.py` writes `results.md`), `reports/qnn_density_report.json`, `results/phase6/sft_1p5b_eval_summary.json`, `results/phase6/gvpo/outcome_analysis.json`, `tasks/baselines.json`; copied, never recomputed | the gate documents in `docs/` |
| `provenance.json` | Git commit, export date, library versions, SHA-256 of every file above | exporter | determinism test (section 4.4) |
| *Optional* `real_indices.json` | Feb 2022 with real indices through NRLMSIS (survives; peak density x1.13 orbit-averaged) | `helioguard/replays.py: build_replay(FEB_2022_REAL, sw_path=tests/fixtures/sw_feb2022.csv)`, as in `demo_replays.py` | README Phase 2 tables; **only if decision 3.1 allows** |
| *Optional* `fleet_schedule.json` | One 4-asset schedule (`eval_storm_20220203_0`): exact, OR-Tools and QAOA side by side | `helioguard/tools/qaoa_schedule.py` | `tests/test_qaoa_schedule.py`; **only if decision 3.3 says yes** |

No raw Space-Track data, no TLE lines and no element-set file is needed by any of these. The page never reads `.cache/` or `.env`.

### 4.3 Components
`index.html` plus small modules (no build step; plain JavaScript): **StormPanel** (Kp bars), **SatelliteCard**, **DecayChart2D** (altitude against time, calm against storm, re-entry marked at 150 km), **OrbitView3D** (three.js r128: Earth, an orbit ring with the altitude visibly exaggerated, a time slider; drawn from `decay.json` only),
**ViewToggle** (2D and 3D, keyboard operable), **ActionCards** (the three actions and their physics), **DecisionPanel**, **BriefingPanel** with **CopyButton**, **UnderTheHood** (a `<details>` element, closed by default), **Notices** (section 6.3). Every displayed number is rendered from a `data-key` that names the JSON field it came from; the page contains no hand-typed numbers.
The Space is a static folder (`index.html`, `assets/`, `data/`, a `README.md` with `sdk: static`); three.js and the fonts are vendored so the page makes no third-party request. Responsive layout, readable contrast, and no autoplay audio or motion that cannot be paused.

### 4.4 Test plan (numbers on the page must match the repository's results files)
Tests first, as always. All run offline.
1. **Exporter against the tools.** Re-run each tool in the test and compare to the exported JSON value by value (decay series, drag and thrust, min safe altitude, ranking). A change to the physics fails the test.
2. **Locked numbers.** `decay.json` and `feasibility.json` contain the README Phase 0 and Phase 3 numbers (31.8 h, 35.3 h, 19.9 h, 13.2 h; 85.1 mN against 70 mN; 218, 228 and 243 km; about 243 km and 166 km in calm air).
3. **Results consistency.** Every figure in `benchmarks.json` equals the value in its source file (`results/phase7/summary.json`, the QNN report, the SFT and GVPO summaries); the verdict words equal the gate documents' ("Gate B failed", "no demonstrated improvement", "failed its gates", "no quantum advantage").
4. **Page equals data.** A static check that every `data-key` in the built HTML exists in the data, and that the visible text contains no numeric literal outside an allow-list (years, section numbers). A headless-browser test (Playwright; marked slow/optional) loads the page, checks no console errors, that each rendered number equals its JSON value, that the 2D/3D toggle works, and that **Under the hood** is collapsed on load.
5. **Briefing.** The copy button puts exactly `briefing.json`'s text on the clipboard; every number in it appears in the data; it contains "recommendation only".
6. **Claims lint** (section 6.4) over the built site and the JSON files.
7. **Data hygiene.** No file matches a TLE line pattern, no `.env`, `.cache`, adapter or weight file is in `site/`; every file is in an allow-list; total size under a stated budget; `provenance.json` hashes match the files.
8. **Determinism.** Running the exporter twice gives byte-identical files (so the page can be regenerated and reviewed in a diff).
New test files: `tests/test_phase8_export.py`, `tests/test_phase8_site.py`, `tests/test_phase8_claims.py`.

### 4.5 Sessions and effort (estimates, not commitments; plus or minus about 30%)
| Session | Deliverable | Effort |
|---|---|---|
| 1. Decisions and data layer | The section 3 decisions recorded; tests 1 to 3, 7 and 8 written first; `scripts/phase8_export.py` and `site/data/*.json`; provenance file | 0.5 to 1 day |
| 2. Page skeleton and 2D | Layout, style, StormPanel, SatelliteCard, DecayChart2D, ActionCards, DecisionPanel, BriefingPanel and copy; test 4 (static part) and 5 | 1 day |
| 3. 3D view | OrbitView3D, the 2D/3D toggle, time slider, keyboard and reduced-motion handling, responsive pass; browser test | 1 to 1.5 days |
| 4. Under the hood and claims | UnderTheHood content from `benchmarks.json`; Notices; claims lint (test 6); optional fleet panel if approved | 0.5 to 1 day |
| 5. Package and review | Space folder and `README.md`, vendored libraries, fresh-clone build, full test run, visual review in a browser, a release checklist; owner decides on publishing | 0.5 day |

Total about **3.5 to 5 working days** across 5 sessions, one deliverable each, each ending with tests and a commit. Publishing a public link is a separate owner decision after session 5.

## 5. Claims and wording (the page must follow these)

### 5.1 What the page says it is
- **A replay built from physics tools and a verifier.** The numbers come from an orbit-decay model, tools that report drag, thrust and altitude, and a verifier that ranks actions and checks steps. The page may say "the tools recommend" and "the physics ranking gives".
- **Recommend-only.** Every decision text ends with "recommendation only; a person decides". The page never says or implies it controls, commands or acts on a spacecraft.
- **Not an AI decision-maker.** The main page does not say "the AI decided", "trained agent" or "autonomous". The language-model experiments appear only in "Under the hood", as measured results (SFT failed its value gate and only matches the rule-based plan; GVPO showed no demonstrated improvement), never as the source of the recommendation.
- **Illustrative.** The satellite, its altitude, thrust and the x1.5 multiplier are illustrative; the page says so beside every use, and says the x1.5 case is a stress case, not the measured density of the real storm (section 3, item 2).

### 5.2 Quantum wording
No quantum claim beyond the benchmark's measured result, stated only in "Under the hood": on classical simulators QAOA beat uniform random sampling (about 7x to 162x more probability of the optimum) but did not reliably solve the problem beyond about 8 to 12 qubits, exact enumeration and OR-Tools solved every instance in milliseconds, and **no quantum advantage is claimed or seen**. The hybrid quantum neural network failed its gates and is disabled. The words "quantum AI", "quantum-powered", "quantum speed-up" and "better than random" as a headline do not appear.
**Prototype text that must be removed or rewritten** (it conflicts with the measured results): "Training the decision AI", "How HelioGuard decides", the live in-browser training toy, "QAOA over all 64 schedules ... x better than random", and "Hybrid quantum neural network: density correction" as a working feature.

### 5.3 Notices that must be visible (not only in the repository)
- **NRLMSIS (non-commercial):** "Parts of HelioGuard use the NRLMSIS 2.0 atmosphere model (via pymsis), licensed by the U.S. Naval Research Laboratory for academic, non-commercial use only. Commercial use needs NRL's permission." Visible in the footer and in Under the hood, even if no NRLMSIS output is shown.
- **Space-Track:** "No raw Space-Track data is shown or redistributed. Space-Track's terms restrict redistributing raw orbital data; this page uses derived results only."
- **Data credit:** "Geomagnetic Kp index: GFZ Potsdam (Matzka et al. 2021, doi:10.1029/2020SW002641), via CelesTrak."
- **Licence:** code Apache-2.0 with a link to `THIRD_PARTY.md`; "Spacecraft values are illustrative, not operator data."

### 5.4 Automated check (test 6)
Banned in the built site and data files (outside a negation such as "no quantum advantage is claimed"): `quantum advantage`, `quantum AI`, `quantum supremacy`, `speed-up`, `autonomous`, `controls the spacecraft`, `the AI decided`, `trained agent`, `beats`, `outperforms`, `guarantee`. Required: `recommend`, `illustrative`, the NRLMSIS non-commercial sentence, the Space-Track sentence, the Kp credit. Banned in the main page text outside "Under the hood": `Qwen`, `GVPO`, `LoRA`, `QAOA`, `PennyLane`, `PyTorch`, `quantum`, `neural`.

## 6. Stage 8b: a live FastAPI version (listed, not scheduled)
Possible later scope, each item needing its own plan and gates: FastAPI endpoints wrapping the same tools (decay, feasibility, minimum safe altitude, action ranking); a fleet input and the prototype's launch planner; live NOAA and CelesTrak feeds; the verifier as a guardrail on every recommendation shown to a user; request limits and logging; hosting.
Prerequisites and risks that 8a does not remove: the **NRLMSIS non-commercial licence** blocks any commercial hosting of NRLMSIS-based results without NRL's permission; Space-Track and CelesTrak terms for any live data; the risk that a live "recommendation" is read as operational advice (stronger disclaimers, and no operator-specific advice); and cost and maintenance of a server. **No effort estimate and no date**; it is decided only after 8a is reviewed.

## 7. Done when (8a)
- The data files exist, are produced by `scripts/phase8_export.py` from the repository's own tools and results, and are byte-reproducible.
- Every number on the page matches its results file (tests 1 to 5), and the claims lint, data hygiene and determinism tests pass.
- The page shows only physics tools, a verifier and measured results; the three notices are visible; "recommendation only" appears on every decision text.
- The Space folder contains no raw orbital data, credentials, weights or adapters, and works offline from a fresh clone.
- The owner has made decisions 3.1 to 3.5; publishing is a separate, explicit decision.
