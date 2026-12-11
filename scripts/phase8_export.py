"""Phase 8a export: precomputed data files for the static storm-replay demo (docs/phase8_plan.md, section 4.2).

    python scripts/phase8_export.py              # writes demo/data/*.json
    python scripts/phase8_export.py --check      # exits 1 if the files in demo/data/ differ from a fresh export

This script only CALLS existing repository code and READS existing results files; it adds no physics. It uses the reference
atmosphere with an illustrative storm multiplier: no NRLMSIS (pymsis) code is imported and no NRLMSIS-derived number is exported.
No Space-Track data is read or written. Spacecraft values are ILLUSTRATIVE. HelioGuard recommends; humans decide.

Output is deterministic: floats are rounded to 6 decimals, JSON is written with a fixed layout and LF line endings, and the
provenance file records the commit the exporter ran on (not a wall-clock time).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

ROUND = 6
FILES = ("scenario", "decay", "feasibility", "decision", "kp_feb2022", "briefing", "benchmarks", "provenance")
MAIN_FILES = ("scenario", "decay", "feasibility", "decision", "kp_feb2022", "briefing")      # main page text: no stack jargon
SW_FIXTURE = "tests/fixtures/sw_feb2022.csv"
KP_WINDOW = (date(2022, 2, 3), date(2022, 2, 5))
ATMOSPHERE = "reference atmosphere with an illustrative storm multiplier"

REPO_URL = "https://github.com/nithinraj49/helioguard"
REPLAY_STATEMENT = ("This is a model replay for illustration. It is not a prediction, and it is not a statement about the real "
                    "February 2022 satellite losses.")
RECO = "recommendation only; a person decides"
STRESS_LABEL = "illustrative multiplier, not the measured storm"
NOTICE_NRLMSIS = ("Other parts of HelioGuard use the NRLMSIS 2.0 atmosphere model (through pymsis), which the U.S. Naval Research Laboratory "
                  "licenses for academic, non-commercial use only; commercial use needs NRL's permission. This page's numbers come from the "
                  "reference atmosphere, not from NRLMSIS.")
NOTICE_SPACE_TRACK = ("No Space-Track data is shown or redistributed on this page. Space-Track's terms restrict redistributing raw orbital "
                      "data, and no raw data is included.")
NOTICE_KP = "Geomagnetic Kp index: GFZ Potsdam (Matzka et al. 2021, doi:10.1029/2020SW002641), via CelesTrak."
NOTICE_LICENCE = ("Code: Apache License 2.0; third-party terms are listed in THIRD_PARTY.md. Spacecraft values are illustrative, "
                  "not operator data.")

# --- claims lint (docs/phase8_plan.md, section 5.4) -----------------------------------------------------------------------
BANNED = ("quantum advantage", "quantum ai", "quantum supremacy", "speed-up", "speedup", "autonomous", "controls the spacecraft",
          "controls spacecraft", "the ai decided", "trained agent", "beats", "outperform", "guarantee", "would have saved",
          "could have saved", "would have survived", "saved the satellite", "saves the satellite",
          "trained with gvpo", "trained using gvpo", "gvpo-trained", "quantum-powered", "better than random", "beats baselines")
MAIN_JARGON = ("qwen", "gvpo", "lora", "qaoa", "pennylane", "pytorch", "quantum", "neural")
_NEGATION = re.compile(r"no quantum advantage[^.]*\.?")


def lint_text(text: str, main: bool) -> list[str]:
    """Violations in one text field. `main` = text shown on the main page (no stack words outside Under the hood)."""
    low = _NEGATION.sub("", text.lower())
    out = [f"banned phrase: {b!r}" for b in BANNED if b in low]
    if main:
        out += [f"stack word on the main page: {w!r}" for w in MAIN_JARGON if re.search(rf"\b{w}\b", low)]
    return out


def lint_all(files: dict[str, Any]) -> list[str]:
    problems = []

    def walk(o: Any, name: str, path: str) -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, name, f"{path}.{k}" if path else k)
        elif isinstance(o, list):
            for v in o:
                walk(v, name, f"{path}.#")
        elif isinstance(o, str):
            problems.extend(f"{name}.json:{path}: {p}" for p in lint_text(o, name in MAIN_FILES))

    for name, obj in files.items():
        walk(obj, name, "")
    return problems


# --- helpers ----------------------------------------------------------------------------------------------------------
def r6(x: Any) -> Any:
    return round(x, ROUND) if isinstance(x, float) else x


def render(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def _jload(root: Path, rel: str) -> Any:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def _fmt(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def _fact(value: float, decimals: int, source: str) -> dict[str, Any]:
    return {"value": r6(float(value)), "text": _fmt(value, decimals), "source": source}


LABELS = {"raise_orbit": "Raise orbit", "safe_mode_edge_on": "Edge-on safe mode", "hold": "Hold (do nothing)"}


# --- the files -----------------------------------------------------------------------------------------------------------
def build_scenario() -> dict[str, Any]:
    from helioguard.atmosphere import kp_to_g_scale
    from helioguard.physics import REENTRY_ALT_KM
    from helioguard.scenarios import FEB_2022, FEB_2022_QUIET, STARLINK_LIKE as SC
    from helioguard.verifier import ACTIONS
    return {
        "schema_version": 1,
        "title": "February 2022 storm replay",
        "subtitle": "Illustrative stress case: " + STRESS_LABEL,
        "labels": {"illustrative": True, "stress_case": True, "stress_case_label": "Stress case: " + STRESS_LABEL,
                   "recommendation_only": RECO, "replay_statement": REPLAY_STATEMENT,
                   "illustrative_note": "The satellite, its altitude, its thrust and the density multiplier are illustrative, not operator data."},
        "satellite": {"name": SC.name, "mass_kg": r6(SC.mass_kg), "drag_coefficient": r6(SC.cd),
                      "area_m2": {k: r6(v) for k, v in SC.area_m2.items()}, "thrust_mN": r6(SC.thrust_n * 1e3), "illustrative": True},
        "storm": {"id": FEB_2022["id"], "start_altitude_km": r6(FEB_2022["alt_km"]), "density_multiplier": r6(FEB_2022["storm_multiplier"]),
                  "horizon_h": FEB_2022["horizon_h"], "kp": FEB_2022["kp"], "g_scale": kp_to_g_scale(FEB_2022["kp"]),
                  "atmosphere": ATMOSPHERE},
        "calm": {"id": FEB_2022_QUIET["id"], "start_altitude_km": r6(FEB_2022_QUIET["alt_km"]),
                 "density_multiplier": r6(FEB_2022_QUIET["storm_multiplier"]), "horizon_h": FEB_2022_QUIET["horizon_h"],
                 "kp": FEB_2022_QUIET["kp"], "atmosphere": ATMOSPHERE},
        "actions": [{"id": a, "label": LABELS[a], "attitude": att, "thrusting": thr} for a, (att, thr) in ACTIONS.items()],
        "reentry_altitude_km": r6(REENTRY_ALT_KM),
        "links": {"repository": REPO_URL, "licence": REPO_URL + "/blob/main/LICENSE", "third_party": REPO_URL + "/blob/main/THIRD_PARTY.md"},
        "notices": {"nrlmsis": NOTICE_NRLMSIS, "space_track": NOTICE_SPACE_TRACK, "kp_credit": NOTICE_KP, "licence": NOTICE_LICENCE},
    }


def _scenarios() -> dict[str, dict]:
    from helioguard.scenarios import FEB_2022, FEB_2022_QUIET
    return {"calm": FEB_2022_QUIET, "storm": FEB_2022}


def build_decay() -> dict[str, Any]:
    from helioguard.scenarios import STARLINK_LIKE as SC
    from helioguard.tools.physics_tools import SimulateDecay
    from helioguard.verifier import ACTIONS
    out: dict[str, Any] = {}
    for name, scen in _scenarios().items():
        acts = {}
        for a in ACTIONS:
            res = SimulateDecay(SC, scen).run(a, scen["horizon_h"])
            acts[a] = {"times_h": [r6(t) for t in res["times_h"]], "altitudes_km": [r6(x) for x in res["altitudes_km"]],
                       "reentered": res["reentered"], "reentry_hour": r6(res["reentry_hour"]), "final_alt_km": r6(res["final_alt_km"])}
        out[name] = {"density_multiplier": r6(scen["storm_multiplier"]), "actions": acts}
    return {"horizon_h": _scenarios()["storm"]["horizon_h"], "sample_every_h": 1, "rounding_decimals": ROUND,
            "note": "Altitude in km every hour from the start; a series that ends early ends at re-entry (150 km). Illustrative satellite.",
            "scenarios": out}


MULTIPLIERS = (1.0, 1.5, 2.0, 3.0)


def build_feasibility() -> dict[str, Any]:
    from helioguard.scenarios import FEB_2022, STARLINK_LIKE as SC
    from helioguard.tools.physics_tools import CheckFeasibility, MinSafeAltitude
    from helioguard.verifier import ACTIONS
    scen_out = {}
    for name, scen in _scenarios().items():
        acts = {}
        for a in ACTIONS:
            res = CheckFeasibility(SC, scen).run(a)
            acts[a] = {"feasible": res["feasible"], "attitude": res["attitude"], "drag_mN": r6(res["drag_mN"]),
                       "thrust_mN": r6(res["thrust_mN"])}
        scen_out[name] = {"actions": acts}
    rows = []
    for m in MULTIPLIERS:
        res = MinSafeAltitude(SC, FEB_2022).run(storm_multiplier=m)
        rows.append({"density_multiplier": m, "min_alt_km": r6(res["min_alt_km"]), "start_altitude_km": r6(res["scenario_alt_km"]),
                     "start_altitude_feasible": res["scenario_alt_feasible"]})
    return {"note": "Raising the orbit needs thrust greater than drag. Illustrative satellite; reference atmosphere with an illustrative multiplier.",
            "scenarios": scen_out, "min_safe_altitude_km": rows}


def _demo_traces(root: Path) -> dict[str, list[dict]]:
    """The two example traces typed in demo.py, read from its source (importing demo.py would run it)."""
    import ast
    tree = ast.parse((root / "demo.py").read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("naive", "good"):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    if set(out) != {"naive", "good"}:
        raise RuntimeError("could not read the two example traces from demo.py")
    return out


def build_decision(root: Path) -> dict[str, Any]:
    from helioguard.scenarios import FEB_2022, STARLINK_LIKE as SC
    from helioguard.tools.physics_tools import MinSafeAltitude
    from helioguard.verifier import ACTIONS, _outcome, _score, best_action, feasible, group_centered, verify_trace
    rows = []
    for a in ACTIONS:
        out = _outcome(SC, FEB_2022, a)
        rows.append({"action": a, "label": LABELS[a], "feasible": feasible(SC, FEB_2022, a),
                     "outcome": {"reentered": out["reentered"], "reentry_hour": r6(out["reentry_hour"]), "final_alt_km": r6(out["final_alt_km"])},
                     "_score": _score(out)})
    rows.sort(key=lambda r: (r["feasible"], r["_score"]), reverse=True)
    best = best_action(SC, FEB_2022)
    assert rows[0]["action"] == best, "the exported ranking must agree with verifier.best_action"
    for i, r in enumerate(rows, 1):
        r["rank"] = i
        del r["_score"]
    msa = MinSafeAltitude(SC, FEB_2022).run(storm_multiplier=FEB_2022["storm_multiplier"])
    traces, totals, examples = _demo_traces(root), [], []
    for key, name in (("naive", "naive trace (hand-written example)"), ("good", "physics-aware trace (hand-written example)")):
        res = verify_trace(traces[key], SC, FEB_2022)
        totals.append(res["process_reward"])
        examples.append({"name": name, "process_reward": r6(float(res["process_reward"])),
                         "steps": [{"step": s, "reward": r, "reason": why}
                                   for s, r, why in zip(traces[key], res["step_rewards"], res["reasons"])]})
    return {
        "recommended_action": best, "recommended_label": LABELS[best],
        "basis": "Among the actions that are physically possible, the one that survives, or if all are lost the one that lasts longest before re-entry.",
        "ranking": rows,
        "recommended_outcome_reentered": next(r for r in rows if r["action"] == best)["outcome"]["reentered"],
        "decision_that_mattered": {
            "start_altitude_km": r6(FEB_2022["alt_km"]), "min_safe_altitude_km_at_stress_multiplier": r6(msa["min_alt_km"]),
            "shortfall_km": r6(msa["min_alt_km"] - FEB_2022["alt_km"]),
            "scope": "This is a statement about this model and scenario, not about any real satellite or event."},
        "verifier_examples": {
            "note": ("Two example decision traces written by hand (they are in demo.py) to show how the verifier checks each step; "
                     "they were not produced by an AI."),
            "traces": examples, "group_centred_rewards": [r6(float(x)) for x in group_centered(totals)]},
        "recommendation_only": RECO,
    }


def build_kp(root: Path) -> dict[str, Any]:
    from helioguard.data.noaa import load_space_weather, storm_summary
    rows = load_space_weather(root / SW_FIXTURE)
    lo, hi = KP_WINDOW
    win = [r for r in rows if lo <= r.day <= hi]
    s = storm_summary(rows, lo, hi)
    return {"source": "GFZ Potsdam Kp index via the CelesTrak SW-All file (a small excerpt kept in tests/fixtures/sw_feb2022.csv)",
            "credit": NOTICE_KP, "slot_hours": 3,
            "note": "Eight 3-hourly Kp values per day, starting at 00:00 UTC. Real data; only the air-density multiplier used in the replay is illustrative.",
            "days": [{"date": r.day.isoformat(), "kp_3h": list(r.kp_3h)} for r in win], "kp_max": s["kp_max"], "g_scale": s["g_scale"]}


def build_briefing(scenario: dict, decay: dict, feas: dict, decision: dict, kp: dict) -> dict[str, Any]:
    st = decay["scenarios"]["storm"]["actions"]
    cm = decay["scenarios"]["calm"]["actions"]
    sf = feas["scenarios"]["storm"]["actions"]["raise_orbit"]
    msa = next(r for r in feas["min_safe_altitude_km"] if r["density_multiplier"] == scenario["storm"]["density_multiplier"])
    d = decision["decision_that_mattered"]
    F = {
        "start_altitude_km": _fact(scenario["storm"]["start_altitude_km"], 0, "scenario.json:storm.start_altitude_km"),
        "density_multiplier": _fact(scenario["storm"]["density_multiplier"], 1, "scenario.json:storm.density_multiplier"),
        "kp_max": _fact(kp["kp_max"], 1, "kp_feb2022.json:kp_max"),
        "horizon_h": _fact(scenario["storm"]["horizon_h"], 0, "scenario.json:storm.horizon_h"),
        "drag_mN_storm_raise": _fact(sf["drag_mN"], 1, "feasibility.json:scenarios.storm.actions.raise_orbit.drag_mN"),
        "thrust_mN": _fact(sf["thrust_mN"], 0, "feasibility.json:scenarios.storm.actions.raise_orbit.thrust_mN"),
        "reentry_h_storm_raise": _fact(st["raise_orbit"]["reentry_hour"], 1, "decay.json:scenarios.storm.actions.raise_orbit.reentry_hour"),
        "reentry_h_storm_edge_on": _fact(st["safe_mode_edge_on"]["reentry_hour"], 1, "decay.json:scenarios.storm.actions.safe_mode_edge_on.reentry_hour"),
        "reentry_h_storm_hold": _fact(st["hold"]["reentry_hour"], 1, "decay.json:scenarios.storm.actions.hold.reentry_hour"),
        "final_km_calm_raise": _fact(cm["raise_orbit"]["final_alt_km"], 0, "decay.json:scenarios.calm.actions.raise_orbit.final_alt_km"),
        "final_km_calm_edge_on": _fact(cm["safe_mode_edge_on"]["final_alt_km"], 0, "decay.json:scenarios.calm.actions.safe_mode_edge_on.final_alt_km"),
        "reentry_h_calm_hold": _fact(cm["hold"]["reentry_hour"], 1, "decay.json:scenarios.calm.actions.hold.reentry_hour"),
        "min_safe_altitude_km_stress": _fact(msa["min_alt_km"], 0, "feasibility.json:min_safe_altitude_km[density_multiplier=1.5].min_alt_km"),
    }
    assert F["min_safe_altitude_km_stress"]["value"] == d["min_safe_altitude_km_at_stress_multiplier"]
    _ri = ("README.md, real-indices replay results table, storm-time (3-hourly ap) row, 3 to 5 Feb 2022 at 210 km against 2 Feb 2022; "
           "text only, the model's output is not exported")
    F["real_index_peak_point_ratio"] = {"text": "1.34", "source": _ri + " (peak at one grid point, x1.34)"}
    F["real_index_peak_density_ratio"] = {"text": "1.13", "source": _ri + " (peak, orbit-averaged, x1.13)"}
    t = {k: v["text"] for k, v in F.items()}
    reco_label = decision["recommended_label"].lower()
    paras = [
        {"heading": "Situation",
         "text": (f"This replay follows the February 2022 geomagnetic storm (up to Kp {t['kp_max']}, class {kp['g_scale']}) for an illustrative satellite "
                  f"at {t['start_altitude_km']} km over {t['horizon_h']} hours. The satellite and its thrust are illustrative, not operator data.")},
        {"heading": "Stress case",
         "text": (f"The extra air drag here comes from a density multiplier of {t['density_multiplier']}: an {STRESS_LABEL}. "
                  "It stands in for an extreme case and is not what the real storm produced in the physics model.")},
        {"heading": "What the physics says",
         "text": (f"Raising the orbit needs thrust greater than drag. In the stress case drag is {t['drag_mN_storm_raise']} mN and thrust is "
                  f"{t['thrust_mN']} mN, so raising is not possible. Simulated over {t['horizon_h']} hours, the orbit decays to re-entry under every "
                  f"action: raising (if it were possible) after {t['reentry_h_storm_raise']} hours, edge-on safe mode after "
                  f"{t['reentry_h_storm_edge_on']} hours, and holding after {t['reentry_h_storm_hold']} hours. In calm air the same satellite "
                  f"survives: about {t['final_km_calm_raise']} km if it raises, about {t['final_km_calm_edge_on']} km in edge-on mode, while holding "
                  f"is lost after {t['reentry_h_calm_hold']} hours.")},
        {"heading": "What the tools recommend",
         "text": (f"Among the actions that are physically possible, {reco_label} lasts longest ({t['reentry_h_storm_edge_on']} hours) and is the "
                  "recommended action. In this stress case it delays re-entry; it does not prevent it.")},
        {"heading": "The decision that mattered came earlier",
         "text": (f"In the stress case thrust exceeds drag only at or above {t['min_safe_altitude_km_stress']} km, and the replay starts at "
                  f"{t['start_altitude_km']} km. That is a statement about this model and scenario, not about any real satellite or event.")},
        {"heading": "A check with real indices",
         "text": (f"A separate repository run drove an atmosphere model with real space-weather indices for the storm days at "
                  f"{t['start_altitude_km']} km, compared with the quiet day before. In its storm-time mode it found a density rise of about "
                  f"{t['real_index_peak_point_ratio']} times at the peak at one grid point and about {t['real_index_peak_density_ratio']} times at the "
                  f"peak averaged around the orbit, and raising the orbit worked. The details are in the repository: {REPO_URL}. That model's "
                  "output is not used or shown on this page.")},
        {"heading": "Status", "text": "Recommendation only; a person decides."},
    ]
    title = "HelioGuard briefing: February 2022 storm replay (illustrative stress case)"
    copy_text = title + "\n\n" + "\n\n".join(f"{p['heading']}\n{p['text']}" for p in paras) + "\n"
    return {"title": title, "paragraphs": paras, "facts": F, "copy_text": copy_text}


def build_benchmarks(root: Path) -> dict[str, Any]:
    from helioguard.tools.physics_tools import CheckFeasibility, MinSafeAltitude, SimulateDecay
    s7 = _jload(root, "results/phase7/summary.json")
    qnn = _jload(root, "reports/qnn_density_report.json")
    base = _jload(root, "tasks/baselines.json")["eval"]
    sft = _jload(root, "results/phase6/sft_1p5b_eval_summary.json")
    gv = _jload(root, "results/phase6/gvpo/outcome_analysis.json")["gates_G1_to_G5"]
    _steps = {_jload(root, f"results/phase6/gvpo/A_seed{s}_train_summary.json")["steps_total"] for s in gv["G4"]["seeds"]}
    assert len(_steps) == 1, "arm A runs must share one step count"
    steps_per_run = _steps.pop()
    qrows = []
    for n in (6, 8, 10, 12, 14, 16):
        c = s7["cells"][f"engine|B|{n}|p2"]
        qrows.append({"qubits": n, "p_opt": {"mean": c["p_opt"][0], "ci_low": c["p_opt"][1], "ci_high": c["p_opt"][2]},
                      "p_uniform": c["p_uniform"], "top64_hit_mean": c["top64_hit"][0], "shots64_hit_mean": c["shots64_hit"][0],
                      "ortools_optimal_rate": c["ortools_optimal_rate"]})
    g3 = s7["g3"]["engine|B|p2"]
    greedy = sft["greedy"]
    return {
        "how_numbers_are_made": ("The numbers on this page come from an orbit-decay model with a reference atmosphere, from tools that report altitude, "
                                 "drag and thrust, and from a verifier that ranks actions and checks each step of a decision trace. They were computed "
                                 "once from the repository's code and saved as files. Nothing is calculated live, and visitors cannot change any number. "
                                 "Everything is illustrative, and every recommendation is a recommendation only; a person decides."),
        "tools": [{"name": T.name, "description": T.description} for T in (SimulateDecay, CheckFeasibility, MinSafeAltitude)],
        "verifier": ("The verifier checks each step of a decision trace against the physics: a claim about decay, about whether raising is possible, "
                     "or about the chosen action earns a point only if it agrees with the simulation. Two hand-written example traces are shown "
                     "in the decision section."),
        "real_index_finding": {
            "text": ("A separate run with real space-weather indices through an atmosphere model (storm-time mode, the storm days at 210 km against "
                     "the quiet day before) gave a density rise of about 1.34 times at the peak at one grid point and about 1.13 times at the peak "
                     "averaged around the orbit, and the illustrative satellite survived when raising its orbit. This is why the 1.5 multiplier on "
                     "this page is a stress case, not the measured storm. That model's output is not used or shown on this page."),
            "source": "README.md, the real-indices replay results"},
        "qaoa": {
            "summary": ("QAOA, a method that can run on quantum computers, was benchmarked here on classical simulators for scheduling problems of growing "
                        "size, always next to exact methods and OR-Tools. It found the best schedule far more often than uniform random sampling, but "
                        "the chance of finding it in a single run fell as problems grew, and exact enumeration and OR-Tools solved every test instance "
                        "in milliseconds. No quantum advantage is claimed or seen."),
            "source": "results/phase7/summary.json", "family_b_engine_p2": qrows,
            "slope_log10_per_qubit": {"slope": g3["slope"], "ci_low": g3["ci"][0], "ci_high": g3["ci"][1], "verdict": g3["verdict"]},
            "instances": s7["g0"]["instances"], "exact_feasible_all": s7["g0"]["exact_feasible_all"],
            "ortools_within_rounding_all": s7["g0"]["ortools_within_rounding_all"]},
        "qnn": {
            "summary": ("A small hybrid quantum neural network for correcting atmospheric density was tested on real satellite decay data against a "
                        "classical network of similar size. It failed its gates and is disabled."),
            "source": "reports/qnn_density_report.json",
            "may_2024_improvement": qnn["gates"]["heldout"]["may_2024"]["improvement"],
            "leave_one_storm_out_mean_improvement": qnn["gates"]["loso"]["mean_improvement"],
            "min_improvement_needed": qnn["gates"]["min_improvement"], "all_gates_passed": qnn["gates"]["all_passed"],
            "tool_enabled": qnn["tool_enabled"], "qnn_parameters": qnn["qnn_params"], "mlp_parameters": qnn["mlp_params"]},
        "scripted_baselines": [{"name": x["policy"], "mean_final_reward": x["mean_final_reward"]} for x in base
                               if x["policy"] in ("oracle (reads the stored optimum)", "tool-informed (simulate each action)",
                                                  "no tools (rule-based plan)", "rule-based", "random", "always raise")],
        "language_model": {
            "summary": ("A small language model (Qwen2.5-1.5B with a LoRA adapter) was fine-tuned on traces from a scripted expert (SFT). It learned the "
                        "output format, but its mean reward failed the value gate and only matches the rule-based plan. A reinforcement-learning "
                        "follow-up (GVPO) from that model showed no demonstrated improvement over it. These experiments are not the source of any "
                        "recommendation on this page."),
            "sft": {"source": "results/phase6/sft_1p5b_eval_summary.json",
                    "greedy_mean_final_reward": {"mean": greedy["mean_final_reward"]["mean"], "ci_low": greedy["mean_final_reward"]["ci_low"],
                                                 "ci_high": greedy["mean_final_reward"]["ci_high"]},
                    "percent_optimal": greedy["percent_optimal"]["mean"],
                    "valid_submission_rate": greedy["valid_submission_rate"]["mean"],
                    "gate_a_passed": sft["gates"]["gate_A_format"]["pass"], "gate_b_passed": sft["gates"]["gate_B_value"]["pass"],
                    "gate_b_ci_low": sft["gates"]["gate_B_value"]["ci_low"], "gate_b_needed_above": sft["gates"]["gate_B_value"]["needed_above"],
                    "gate_c_statement": sft["gates"]["gate_C_honesty"],
                    "tool_calls_statement": ("Its tool calls were copied from the scripted expert: in all 50 held-out tasks it made exactly the "
                                             "expert's calls in the same order. The model imitated the expert's calls; it did not find a better plan."),
                    "tool_calls_source": "README.md, SFT outcome"},
            "gvpo_arm_a": {"source": "results/phase6/gvpo/outcome_analysis.json",
                           "verdict": "improvement demonstrated" if gv["all_pass"] else "no demonstrated improvement",
                           "gates_passed": {k: gv[k]["pass"] for k in ("G1", "G2", "G3", "G4", "G5")},
                           "mean_final_reward": gv["G3"]["mean_final_reward"]["mean"],
                           "paired_difference_vs_sft": gv["G2"]["paired_vs_sft"]["mean_difference"],
                           "paired_ci_low": gv["G2"]["paired_vs_sft"]["ci_low"], "paired_ci_high": gv["G2"]["paired_vs_sft"]["ci_high"],
                           "seed_count": len(gv["G4"]["seeds"]), "steps_per_run": steps_per_run,
                           "per_seed_paired_difference": gv["G4"]["per_seed"], "percent_optimal": gv["G5"]["percent_optimal"],
                           "arms_not_run": ("Arms B and C were not run: arm A showed no demonstrated improvement; arms B and C were not run at the "
                                            "time of writing, for time and compute reasons (docs/phase6_gvpo_gates.md, section 9).")}},
        "data_and_licences": {"kp_credit": NOTICE_KP, "nrlmsis": NOTICE_NRLMSIS, "space_track": NOTICE_SPACE_TRACK, "licence": NOTICE_LICENCE},
    }


# --- provenance --------------------------------------------------------------------------------------------------------
def _src(file: str, fields: str, kind: str, origin: str, detail: str) -> dict[str, str]:
    return {"file": f"{file}.json", "fields": fields, "kind": kind, "origin": origin, "detail": detail}


def build_sources() -> list[dict[str, str]]:
    ph = "helioguard/tools/physics_tools.py"
    return [
        _src("scenario", "schema_version", "scenario_constant", "scripts/phase8_export.py", "file format version"),
        _src("scenario", "satellite.*", "scenario_constant", "helioguard/scenarios.py:STARLINK_LIKE", "illustrative satellite; thrust_mN = thrust_n x 1000"),
        _src("scenario", "storm.*", "scenario_constant", "helioguard/scenarios.py:FEB_2022", "illustrative density multiplier, altitude, Kp class"),
        _src("scenario", "calm.*", "scenario_constant", "helioguard/scenarios.py:FEB_2022_QUIET", "calm-air control"),
        _src("scenario", "reentry_altitude_km", "scenario_constant", "helioguard/physics.py:REENTRY_ALT_KM", "re-entry altitude"),
        _src("decay", "horizon_h", "scenario_constant", "helioguard/scenarios.py:FEB_2022", "replay length"),
        _src("decay", "sample_every_h", "tool_output", f"{ph}:SimulateDecay.run", "hourly samples (sample_every_s=3600)"),
        _src("decay", "rounding_decimals", "scenario_constant", "scripts/phase8_export.py", "floats rounded to 6 decimals"),
        _src("decay", "scenarios.*.density_multiplier", "scenario_constant", "helioguard/scenarios.py:FEB_2022", "illustrative multiplier (1.0 in calm air)"),
        _src("decay", "scenarios.*.actions.*", "tool_output", f"{ph}:SimulateDecay.run", "times, altitudes, re-entry hour and final altitude per action"),
        _src("feasibility", "scenarios.*.actions.*", "tool_output", f"{ph}:CheckFeasibility.run", "drag and thrust in mN per action"),
        _src("feasibility", "min_safe_altitude_km.#.*", "tool_output", f"{ph}:MinSafeAltitude.run", "lowest altitude at which raising works, per multiplier"),
        _src("decision", "ranking.#.*", "verifier", "helioguard/verifier.py:best_action", "outcome of each action over the replay and its rank"),
        _src("decision", "ranking.#.outcome.*", "verifier", "helioguard/verifier.py:_outcome", "survival, re-entry hour, final altitude"),
        _src("decision", "decision_that_mattered.*", "tool_output", f"{ph}:MinSafeAltitude.run", "start altitude against the minimum safe altitude at the stress multiplier"),
        _src("decision", "verifier_examples.traces.#.process_reward", "verifier", "helioguard/verifier.py:verify_trace", "sum of step rewards"),
        _src("decision", "verifier_examples.traces.#.steps.#.reward", "verifier", "helioguard/verifier.py:verify_trace", "1 if the step agrees with the physics, else 0"),
        _src("decision", "verifier_examples.traces.#.steps.#.step.*", "scenario_constant", "demo.py", "numbers typed by hand inside the example traces"),
        _src("decision", "verifier_examples.group_centred_rewards.#", "verifier", "helioguard/verifier.py:group_centered", "reward minus the group mean"),
        _src("kp_feb2022", "slot_hours", "fixture_file", "helioguard/data/noaa.py", "Kp is 3-hourly"),
        _src("kp_feb2022", "days.#.kp_3h.#", "fixture_file", "tests/fixtures/sw_feb2022.csv", "read with helioguard/data/noaa.py:load_space_weather"),
        _src("kp_feb2022", "kp_max", "fixture_file", "tests/fixtures/sw_feb2022.csv", "helioguard/data/noaa.py:storm_summary"),
        _src("briefing", "facts.*.value", "tool_output", "scripts/phase8_export.py", "each fact is a value read from the data files named in its source field"),
        _src("benchmarks", "qaoa.*", "results_file", "results/phase7/summary.json", "cells engine|B|n|p2, g3 engine|B|p2, g0"),
        _src("benchmarks", "qnn.*", "results_file", "reports/qnn_density_report.json", "gates and parameter counts"),
        _src("benchmarks", "scripted_baselines.#.*", "results_file", "tasks/baselines.json", "eval split, mean final reward"),
        _src("benchmarks", "language_model.sft.*", "results_file", "results/phase6/sft_1p5b_eval_summary.json", "greedy evaluation on the 50 held-out tasks"),
        _src("benchmarks", "language_model.gvpo_arm_a.*", "results_file", "results/phase6/gvpo/outcome_analysis.json", "gates G1 to G5, arm A, 3 seeds"),
        _src("benchmarks", "language_model.gvpo_arm_a.steps_per_run", "results_file", "results/phase6/gvpo/A_seed0_train_summary.json",
             "steps_total; the exporter checks that all three seeds' train summaries agree"),
    ]


TEXT_NUMBERS = [
    {"file": f, "text": txt,
     "source": "README.md, real-indices replay results table (storm-time row: peak at one grid point x1.34, peak orbit-averaged x1.13)",
     "note": "Words only. The figures come from a run through NRLMSIS; no NRLMSIS output is exported as data."}
    for f in ("briefing.json", "benchmarks.json") for txt in ("about 1.34 times at the peak at one grid point",
                                                              "about 1.13 times at the peak averaged around the orbit")
] + [
    {"file": "briefing.json", "text": "numbers in the briefing text", "source": "briefing.json:facts",
     "note": "every other number in the briefing is a fact with a source field; the template contains no hand-typed number except the year 2022"},
]


def _git_commit(root: Path) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=20)
        h = out.stdout.strip()
        return h if re.fullmatch(r"[0-9a-f]{40}", h) else "0" * 40
    except (OSError, subprocess.SubprocessError):
        return "0" * 40


def build_all(root: Path) -> dict[str, Any]:
    root = Path(root)
    scenario, decay, feas = build_scenario(), build_decay(), build_feasibility()
    decision, kp = build_decision(root), build_kp(root)
    out = {"scenario": scenario, "decay": decay, "feasibility": feas, "decision": decision, "kp_feb2022": kp,
           "briefing": build_briefing(scenario, decay, feas, decision, kp), "benchmarks": build_benchmarks(root)}
    problems = lint_all(out)
    if problems:
        raise RuntimeError("claims lint failed:\n" + "\n".join(problems))
    out["provenance"] = {
        "schema_version": 1,
        "purpose": "Where every number in demo/data/*.json comes from. Spacecraft values are illustrative; HelioGuard recommends, a person decides.",
        "exporter": "scripts/phase8_export.py",
        "git_commit": _git_commit(root),
        "commit_note": "the commit the exporter ran on (the commit that adds these files is its child)",
        "atmosphere": ATMOSPHERE,
        "no_nrlmsis_derived_numbers": True, "no_space_track_data": True,
        "rounding": "floats are rounded to 6 decimals",
        "files": {f"{n}.json": {"sha256": hashlib.sha256(render(out[n]).encode("utf-8")).hexdigest()} for n in FILES if n != "provenance"},
        "sources": build_sources(), "text_numbers": TEXT_NUMBERS,
    }
    return out


def write_all(out_dir: Path, root: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, obj in build_all(root).items():
        with open(out_dir / f"{name}.json", "w", encoding="utf-8", newline="\n") as f:
            f.write(render(obj))


def check(out_dir: Path, root: Path) -> list[str]:
    """Names of the files in out_dir that differ from a fresh export (provenance: its files and sources only)."""
    fresh, bad = build_all(root), []
    for name, obj in fresh.items():
        p = Path(out_dir) / f"{name}.json"
        if not p.exists():
            bad.append(f"{name}.json")
        elif name == "provenance":
            old = json.loads(p.read_text(encoding="utf-8"))
            if old.get("files") != obj["files"] or old.get("sources") != obj["sources"]:
                bad.append(f"{name}.json")
        elif p.read_text(encoding="utf-8") != render(obj):
            bad.append(f"{name}.json")
    return bad


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(root / "demo" / "data"))
    p.add_argument("--check", action="store_true", help="compare demo/data with a fresh export; exit 1 if different")
    a = p.parse_args(argv)
    if a.check:
        bad = check(Path(a.out), root)
        print("up to date" if not bad else "differs: " + ", ".join(bad))
        return 1 if bad else 0
    write_all(Path(a.out), root)
    print(f"wrote {len(FILES)} files to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
