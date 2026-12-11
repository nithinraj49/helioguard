"""Phase 8a, session 1: the exported demo data (demo/data/*.json).

Written before scripts/phase8_export.py. Every exported number must equal the live tool output or the results file it comes from
(docs/phase8_plan.md, section 4.2); exports are deterministic; the claims lint (docs/phase8_plan.md, section 5.4) runs on every
exported text field; no raw Space-Track data and no NRLMSIS-derived number is in any file. Offline; nothing touches the network."""
import ast
import fnmatch
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
DATA = ROOT / "demo" / "data"
NAMES = ["scenario", "decay", "feasibility", "decision", "kp_feb2022", "briefing", "benchmarks", "provenance"]
MAIN = ["scenario", "decay", "feasibility", "decision", "kp_feb2022", "briefing"]
ACTIONS = ["raise_orbit", "safe_mode_edge_on", "hold"]


def _load_exporter():
    spec = importlib.util.spec_from_file_location("phase8_export", ROOT / "scripts" / "phase8_export.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["phase8_export"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ex():
    return _load_exporter()


@pytest.fixture(scope="module")
def built(ex):
    return ex.build_all(ROOT)


def jread(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def approx6(x):
    return pytest.approx(x, abs=6e-7)


# --- 1. the files exist and are what the plan lists -----------------------------------------------------------------
def test_the_eight_files_exist_and_parse():
    for n in NAMES:
        assert json.loads((DATA / f"{n}.json").read_text(encoding="utf-8"))
    assert sorted(p.stem for p in DATA.glob("*.json")) == sorted(NAMES)
    assert sum(p.stat().st_size for p in DATA.glob("*")) < 250_000


def test_committed_files_equal_a_fresh_export(ex, built):
    for n in NAMES:
        if n == "provenance":
            continue
        assert (DATA / f"{n}.json").read_text(encoding="utf-8") == ex.render(built[n]), n
    committed, fresh = jread("demo/data/provenance.json"), built["provenance"]
    assert committed["files"] == fresh["files"] and committed["sources"] == fresh["sources"]


# --- 2. every number equals the live tool output --------------------------------------------------------------------
def _live():
    from helioguard.physics import REENTRY_ALT_KM
    from helioguard.scenarios import FEB_2022, FEB_2022_QUIET, STARLINK_LIKE
    from helioguard.tools.physics_tools import CheckFeasibility, MinSafeAltitude, SimulateDecay
    return REENTRY_ALT_KM, FEB_2022, FEB_2022_QUIET, STARLINK_LIKE, CheckFeasibility, MinSafeAltitude, SimulateDecay


def test_scenario_equals_the_repository_scenarios():
    reentry, storm, calm, sc, *_ = _live()
    d = jread("demo/data/scenario.json")
    assert d["storm"]["start_altitude_km"] == storm["alt_km"] and d["storm"]["density_multiplier"] == storm["storm_multiplier"]
    assert d["storm"]["horizon_h"] == storm["horizon_h"] and d["storm"]["kp"] == storm["kp"]
    assert d["calm"]["density_multiplier"] == calm["storm_multiplier"] and d["calm"]["kp"] == calm["kp"]
    assert d["satellite"]["mass_kg"] == sc.mass_kg and d["satellite"]["drag_coefficient"] == sc.cd
    assert d["satellite"]["area_m2"] == sc.area_m2 and d["satellite"]["thrust_mN"] == approx6(sc.thrust_n * 1e3)
    assert d["reentry_altitude_km"] == reentry
    assert [a["id"] for a in d["actions"]] == ACTIONS
    assert d["labels"]["illustrative"] is True and d["labels"]["stress_case"] is True and d["satellite"]["illustrative"] is True


@pytest.mark.parametrize("which", ["calm", "storm"])
@pytest.mark.parametrize("action", ACTIONS)
def test_decay_series_equals_simulate_decay(which, action):
    _, storm, calm, sc, _, _, SimulateDecay = _live()
    scen = {"calm": calm, "storm": storm}[which]
    live = SimulateDecay(sc, scen).run(action, scen["horizon_h"])
    got = jread("demo/data/decay.json")["scenarios"][which]["actions"][action]
    assert len(got["times_h"]) == len(live["times_h"]) == len(got["altitudes_km"])
    assert got["times_h"] == [approx6(t) for t in live["times_h"]]
    assert got["altitudes_km"] == [approx6(a) for a in live["altitudes_km"]]
    assert got["reentered"] == live["reentered"]
    assert got["final_alt_km"] == approx6(live["final_alt_km"])
    if live["reentered"]:
        assert got["reentry_hour"] == approx6(live["reentry_hour"])
    else:
        assert got["reentry_hour"] is None


def test_decay_matches_the_locked_readme_numbers():
    d = jread("demo/data/decay.json")["scenarios"]
    assert d["storm"]["actions"]["raise_orbit"]["reentry_hour"] == pytest.approx(31.8, abs=0.1)
    assert d["storm"]["actions"]["safe_mode_edge_on"]["reentry_hour"] == pytest.approx(35.3, abs=0.1)
    assert d["storm"]["actions"]["hold"]["reentry_hour"] == pytest.approx(13.2, abs=0.1)
    assert d["calm"]["actions"]["hold"]["reentry_hour"] == pytest.approx(19.9, abs=0.1)
    assert d["calm"]["actions"]["raise_orbit"]["final_alt_km"] == pytest.approx(243, abs=1)
    assert d["calm"]["actions"]["safe_mode_edge_on"]["final_alt_km"] == pytest.approx(166, abs=1)
    assert not d["calm"]["actions"]["raise_orbit"]["reentered"] and not d["calm"]["actions"]["safe_mode_edge_on"]["reentered"]


@pytest.mark.parametrize("which", ["calm", "storm"])
@pytest.mark.parametrize("action", ACTIONS)
def test_feasibility_equals_check_feasibility(which, action):
    _, storm, calm, sc, CheckFeasibility, _, _ = _live()
    scen = {"calm": calm, "storm": storm}[which]
    live = CheckFeasibility(sc, scen).run(action)
    got = jread("demo/data/feasibility.json")["scenarios"][which]["actions"][action]
    assert got["feasible"] == live["feasible"] and got["attitude"] == live["attitude"]
    assert got["drag_mN"] == approx6(live["drag_mN"]) and got["thrust_mN"] == approx6(live["thrust_mN"])


def test_min_safe_altitude_equals_the_tool_and_the_locked_values():
    _, storm, _, sc, _, MinSafeAltitude, _ = _live()
    rows = jread("demo/data/feasibility.json")["min_safe_altitude_km"]
    assert [r["density_multiplier"] for r in rows] == [1.0, 1.5, 2.0, 3.0]
    for r in rows:
        live = MinSafeAltitude(sc, storm).run(storm_multiplier=r["density_multiplier"])
        assert r["min_alt_km"] == approx6(live["min_alt_km"])
        assert r["start_altitude_feasible"] == live["scenario_alt_feasible"]
    by = {r["density_multiplier"]: r["min_alt_km"] for r in rows}
    assert by[1.5] == pytest.approx(218, abs=1) and by[2.0] == pytest.approx(228, abs=1) and by[3.0] == pytest.approx(243, abs=1)
    storm_raise = jread("demo/data/feasibility.json")["scenarios"]["storm"]["actions"]["raise_orbit"]
    assert storm_raise["drag_mN"] == pytest.approx(85.1, abs=0.1) and storm_raise["thrust_mN"] == pytest.approx(70.0, abs=0.01)
    assert storm_raise["feasible"] is False


def test_decision_equals_the_verifier_ranking():
    from helioguard.scenarios import FEB_2022, STARLINK_LIKE
    from helioguard.verifier import ACTIONS as VACTIONS, _outcome, _score, best_action, feasible
    d = jread("demo/data/decision.json")
    assert d["recommended_action"] == best_action(STARLINK_LIKE, FEB_2022) == "safe_mode_edge_on"
    assert [r["action"] for r in d["ranking"]][0] == d["recommended_action"]
    assert {r["action"] for r in d["ranking"]} == set(VACTIONS)
    for r in d["ranking"]:
        out = _outcome(STARLINK_LIKE, FEB_2022, r["action"])
        assert r["feasible"] == feasible(STARLINK_LIKE, FEB_2022, r["action"])
        assert r["outcome"]["reentered"] == out["reentered"]
        assert r["outcome"]["final_alt_km"] == approx6(out["final_alt_km"])
        assert (r["outcome"]["reentry_hour"] is None) == (out["reentry_hour"] is None)
        if out["reentry_hour"] is not None:
            assert r["outcome"]["reentry_hour"] == approx6(out["reentry_hour"])
    feas = [r for r in d["ranking"] if r["feasible"]]
    assert feas == sorted(feas, key=lambda r: _score(_outcome(STARLINK_LIKE, FEB_2022, r["action"])), reverse=True)
    assert not [r for r in d["ranking"] if not r["feasible"]][0]["action"] != "raise_orbit"
    assert d["recommended_outcome_reentered"] is True            # the recommended action delays re-entry; it does not prevent it
    assert d["recommendation_only"] == "recommendation only; a person decides"


def test_decision_that_mattered_uses_the_tool_numbers():
    d = jread("demo/data/decision.json")["decision_that_mattered"]
    f = jread("demo/data/feasibility.json")
    m15 = next(r for r in f["min_safe_altitude_km"] if r["density_multiplier"] == 1.5)["min_alt_km"]
    assert d["start_altitude_km"] == 210.0 and d["min_safe_altitude_km_at_stress_multiplier"] == m15
    assert d["start_altitude_km"] < m15
    assert "not about any real satellite" in d["scope"].lower() or "not a statement about any real satellite" in d["scope"].lower()


def _demo_traces():
    """The two traces typed in demo.py, read from its source (importing it would run it)."""
    tree = ast.parse((ROOT / "demo.py").read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("naive", "good"):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def test_verifier_examples_equal_verify_trace_on_the_demo_traces():
    from helioguard.scenarios import FEB_2022, STARLINK_LIKE
    from helioguard.verifier import group_centered, verify_trace
    traces = _demo_traces()
    assert set(traces) == {"naive", "good"}
    ex_ = jread("demo/data/decision.json")["verifier_examples"]
    assert "written by hand" in ex_["note"] and "not produced by an AI" in ex_["note"]
    live_totals = []
    for item in ex_["traces"]:
        key = "naive" if item["name"].startswith("naive") else "good"
        live = verify_trace(traces[key], STARLINK_LIKE, FEB_2022)
        assert [s["step"] for s in item["steps"]] == traces[key]
        assert [s["reward"] for s in item["steps"]] == list(live["step_rewards"])
        assert [s["reason"] for s in item["steps"]] == list(live["reasons"])
        assert item["process_reward"] == approx6(live["process_reward"])
        live_totals.append(live["process_reward"])
    assert [sum(st["reward"] for st in i["steps"]) for i in ex_["traces"]] == [0, 4]        # naive 0 of 4 steps, physics-aware 4 of 4
    assert [i["process_reward"] for i in ex_["traces"]] == [0.0, 1.0] and ex_["group_centred_rewards"] == [-0.5, 0.5]
    assert ex_["group_centred_rewards"] == [approx6(x) for x in group_centered(live_totals)]


def test_kp_series_equals_the_fixture_through_the_repo_reader():
    from helioguard.data.noaa import load_space_weather, storm_summary
    from helioguard.replays import FEB_2022_REAL
    rows = load_space_weather(ROOT / "tests" / "fixtures" / "sw_feb2022.csv")
    d = jread("demo/data/kp_feb2022.json")
    lo, hi = FEB_2022_REAL["window"]
    assert (lo, hi) == (date(2022, 2, 3), date(2022, 2, 5))
    win = [r for r in rows if lo <= r.day <= hi]
    assert [x["date"] for x in d["days"]] == [r.day.isoformat() for r in win]
    assert [x["kp_3h"] for x in d["days"]] == [list(r.kp_3h) for r in win]
    s = storm_summary(rows, lo, hi)
    assert d["kp_max"] == s["kp_max"] == 5.3 and d["g_scale"] == s["g_scale"]
    assert d["slot_hours"] == 3 and "Matzka" in d["credit"] and "celestrak" in d["source"].lower()


# --- 3. the Under-the-hood numbers equal the results files --------------------------------------------------------
def test_benchmarks_equal_their_results_files():
    b = jread("demo/data/benchmarks.json")
    s7 = jread("results/phase7/summary.json")
    rows = b["qaoa"]["family_b_engine_p2"]
    assert [r["qubits"] for r in rows] == [6, 8, 10, 12, 14, 16]
    for r in rows:
        c = s7["cells"][f"engine|B|{r['qubits']}|p2"]
        assert (r["p_opt"]["mean"], r["p_opt"]["ci_low"], r["p_opt"]["ci_high"]) == tuple(c["p_opt"])
        assert r["p_uniform"] == c["p_uniform"] and r["top64_hit_mean"] == c["top64_hit"][0]
        assert r["shots64_hit_mean"] == c["shots64_hit"][0] and r["ortools_optimal_rate"] == c["ortools_optimal_rate"]
    g3 = s7["g3"]["engine|B|p2"]
    assert b["qaoa"]["slope_log10_per_qubit"] == {"slope": g3["slope"], "ci_low": g3["ci"][0], "ci_high": g3["ci"][1], "verdict": g3["verdict"]}
    g0 = s7["g0"]
    assert b["qaoa"]["instances"] == g0["instances"] and b["qaoa"]["exact_feasible_all"] == g0["exact_feasible_all"]
    assert b["qaoa"]["ortools_within_rounding_all"] == g0["ortools_within_rounding_all"]
    q = jread("reports/qnn_density_report.json")
    assert b["qnn"]["may_2024_improvement"] == q["gates"]["heldout"]["may_2024"]["improvement"]
    assert b["qnn"]["leave_one_storm_out_mean_improvement"] == q["gates"]["loso"]["mean_improvement"]
    assert b["qnn"]["min_improvement_needed"] == q["gates"]["min_improvement"] and b["qnn"]["all_gates_passed"] == q["gates"]["all_passed"]
    assert b["qnn"]["tool_enabled"] == q["tool_enabled"] is False
    assert (b["qnn"]["qnn_parameters"], b["qnn"]["mlp_parameters"]) == (q["qnn_params"], q["mlp_params"])
    base = {x["policy"]: x["mean_final_reward"] for x in jread("tasks/baselines.json")["eval"]}
    got = {x["name"]: x["mean_final_reward"] for x in b["scripted_baselines"]}
    assert got["tool-informed (simulate each action)"] == base["tool-informed (simulate each action)"] == 0.948
    assert got["no tools (rule-based plan)"] == base["no tools (rule-based plan)"] == 0.743
    assert got["rule-based"] == base["rule-based"] == 0.727


def test_language_model_results_equal_the_summaries_and_say_the_verdicts():
    b = jread("demo/data/benchmarks.json")["language_model"]
    sft = jread("results/phase6/sft_1p5b_eval_summary.json")
    assert b["sft"]["greedy_mean_final_reward"] == {"mean": sft["greedy"]["mean_final_reward"]["mean"],
                                                    "ci_low": sft["greedy"]["mean_final_reward"]["ci_low"],
                                                    "ci_high": sft["greedy"]["mean_final_reward"]["ci_high"]}
    assert b["sft"]["percent_optimal"] == sft["greedy"]["percent_optimal"]["mean"]
    assert b["sft"]["gate_a_passed"] is sft["gates"]["gate_A_format"]["pass"] is True
    assert b["sft"]["gate_b_passed"] is sft["gates"]["gate_B_value"]["pass"] is False
    assert b["sft"]["gate_b_ci_low"] == sft["gates"]["gate_B_value"]["ci_low"] and b["sft"]["gate_b_needed_above"] == 0.743
    assert b["sft"]["gate_c_statement"] == sft["gates"]["gate_C_honesty"] and "only matches the rule-based plan" in b["sft"]["gate_c_statement"]
    g = jread("results/phase6/gvpo/outcome_analysis.json")["gates_G1_to_G5"]
    gv = b["gvpo_arm_a"]
    assert gv["verdict"] == "no demonstrated improvement" and g["all_pass"] is False
    assert gv["paired_difference_vs_sft"] == g["G2"]["paired_vs_sft"]["mean_difference"] == 0.0405
    assert (gv["paired_ci_low"], gv["paired_ci_high"]) == (g["G2"]["paired_vs_sft"]["ci_low"], g["G2"]["paired_vs_sft"]["ci_high"])
    assert gv["per_seed_paired_difference"] == g["G4"]["per_seed"]
    assert gv["mean_final_reward"] == g["G3"]["mean_final_reward"]["mean"]
    assert gv["gates_passed"] == {k: g[k]["pass"] for k in ("G1", "G2", "G3", "G4", "G5")}
    assert gv["gates_passed"]["G2"] is False and gv["gates_passed"]["G4"] is False and gv["gates_passed"]["G5"] is False
    gates_doc = (ROOT / "docs" / "phase6_gvpo_gates.md").read_text(encoding="utf-8")
    assert "arms B and C were not run" in " ".join(gates_doc.split()) and "arms B and C were not run" in gv["arms_not_run"]


def test_the_real_index_finding_is_words_only_and_matches_the_readme():
    b = jread("demo/data/benchmarks.json")
    text = b["real_index_finding"]["text"]
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    assert "1.13" in text and "x1.13" in readme and "README.md" in b["real_index_finding"]["source"]
    assert "not used or shown" in text
    for n in NAMES:                                              # no numeric leaf anywhere equals the NRLMSIS-derived figure
        for path, v in _numbers(jread(f"demo/data/{n}.json")):
            assert v not in (1.13, 1.34), (n, path)


# --- 4. briefing: every number in the text is a named fact that equals the data ---------------------------------------
def test_every_number_in_the_briefing_is_a_fact_that_equals_the_data():
    br = jread("demo/data/briefing.json")
    facts = br["facts"]
    text = br["copy_text"]
    nums = re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])", text)
    allowed = {f["text"] for f in facts.values() if "text" in f}
    year = {"2022"}
    for n in nums:
        assert n in allowed or n in year, f"number {n} in the briefing is not a declared fact"
    scen, dec, feas = jread("demo/data/scenario.json"), jread("demo/data/decay.json"), jread("demo/data/feasibility.json")
    kp = jread("demo/data/kp_feb2022.json")
    storm = dec["scenarios"]["storm"]["actions"]
    calm = dec["scenarios"]["calm"]["actions"]
    expect = {
        "start_altitude_km": scen["storm"]["start_altitude_km"], "density_multiplier": scen["storm"]["density_multiplier"],
        "kp_max": kp["kp_max"], "horizon_h": scen["storm"]["horizon_h"],
        "drag_mN_storm_raise": feas["scenarios"]["storm"]["actions"]["raise_orbit"]["drag_mN"],
        "thrust_mN": feas["scenarios"]["storm"]["actions"]["raise_orbit"]["thrust_mN"],
        "reentry_h_storm_raise": storm["raise_orbit"]["reentry_hour"], "reentry_h_storm_edge_on": storm["safe_mode_edge_on"]["reentry_hour"],
        "reentry_h_storm_hold": storm["hold"]["reentry_hour"], "final_km_calm_raise": calm["raise_orbit"]["final_alt_km"],
        "final_km_calm_edge_on": calm["safe_mode_edge_on"]["final_alt_km"], "reentry_h_calm_hold": calm["hold"]["reentry_hour"],
        "min_safe_altitude_km_stress": next(r["min_alt_km"] for r in feas["min_safe_altitude_km"] if r["density_multiplier"] == 1.5),
    }
    for k, v in expect.items():
        assert facts[k]["value"] == approx6(v), k
        decimals = len(facts[k]["text"].split(".")[1]) if "." in facts[k]["text"] else 0
        assert facts[k]["text"] == f"{v:.{decimals}f}", k
    assert facts["real_index_peak_density_ratio"]["text"] == "1.13" and "README.md" in facts["real_index_peak_density_ratio"]["source"]
    assert br["copy_text"].rstrip().lower().endswith("recommendation only; a person decides.")


def test_briefing_labels_the_stress_case_and_makes_no_rescue_claim():
    br = jread("demo/data/briefing.json")
    t = " ".join(br["copy_text"].split()).lower()
    assert "illustrative multiplier, not the measured storm" in t
    for banned in ("would have saved", "could have saved", "would have survived", "saved the satellite", "saves the satellite", "saved any"):
        assert banned not in t
    assert "not about any real satellite" in t or "not a statement about any real satellite" in t or "not about any real satellite or event" in t


# --- 5. provenance lists the source of every number ----------------------------------------------------------------
def _walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _walk(v, f"{path}.{k}" if path else k)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v, f"{path}.#")
    else:
        yield path, o


def _numbers(o):
    return [(p, v) for p, v in _walk(o) if isinstance(v, (int, float)) and not isinstance(v, bool)]


def test_provenance_covers_every_numeric_field_and_every_source_exists():
    prov = jread("demo/data/provenance.json")
    for n in NAMES:
        if n == "provenance":
            continue
        pats = [s["fields"] for s in prov["sources"] if s["file"] == f"{n}.json"]
        assert pats, n
        for path, _ in _numbers(jread(f"demo/data/{n}.json")):
            assert any(fnmatch.fnmatchcase(path, p) for p in pats), f"{n}.json: {path} has no listed source"
    for s in prov["sources"]:
        assert s["kind"] in ("tool_output", "results_file", "scenario_constant", "fixture_file", "verifier", "text_from_readme")
        origin_file = s["origin"].split(":")[0].split(" ")[0]
        assert (ROOT / origin_file).exists(), s["origin"]


def test_provenance_hashes_and_flags():
    prov = jread("demo/data/provenance.json")
    for n in NAMES:
        if n == "provenance":
            continue
        raw = (DATA / f"{n}.json").read_bytes()
        assert prov["files"][f"{n}.json"]["sha256"] == hashlib.sha256(raw).hexdigest(), n
    assert re.fullmatch(r"[0-9a-f]{40}", prov["git_commit"])
    assert prov["no_nrlmsis_derived_numbers"] is True and prov["no_space_track_data"] is True
    assert prov["atmosphere"] == "reference atmosphere with an illustrative storm multiplier"
    assert "text_numbers" in prov and any("1.13" in t["text"] for t in prov["text_numbers"])


# --- 6. determinism ----------------------------------------------------------------------------------------------------
def test_exports_are_deterministic(ex, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    ex.write_all(a, ROOT)
    ex.write_all(b, ROOT)
    for n in NAMES:
        assert (a / f"{n}.json").read_bytes() == (b / f"{n}.json").read_bytes(), n
    assert b"\r\n" not in (a / "decay.json").read_bytes()


def test_check_mode_passes_on_the_committed_files_and_fails_on_a_changed_one(ex, tmp_path):
    ex.write_all(tmp_path, ROOT)
    assert ex.check(tmp_path, ROOT) == []
    (tmp_path / "decay.json").write_text("{}\n", encoding="utf-8")
    assert "decay.json" in ex.check(tmp_path, ROOT)


# --- 7. claims lint on every exported text field -----------------------------------------------------------------------
def _strings(o):
    return [v for _, v in _walk(o) if isinstance(v, str)]


def test_lint_flags_banned_phrases_and_allows_negations(ex):
    bad = ["This shows quantum advantage.", "The AI decided to raise.", "an autonomous system", "a trained agent", "It beats the baseline",
           "This would have saved the satellite", "a guarantee", "controls the spacecraft", "quantum AI", "outperforms OR-Tools", "a speed-up"]
    for s in bad:
        assert ex.lint_text(s, main=False), s
    assert ex.lint_text("No quantum advantage is claimed or seen.", main=False) == []
    assert ex.lint_text("Qwen and GVPO and QAOA", main=True) and ex.lint_text("a neural network", main=True)
    assert ex.lint_text("Qwen and GVPO and QAOA", main=False) == []
    assert ex.lint_text("Raising needs thrust greater than drag.", main=True) == []


@pytest.mark.parametrize("name", NAMES)
def test_every_exported_text_field_passes_the_claims_lint(ex, name):
    obj = jread(f"demo/data/{name}.json")
    for s in _strings(obj):
        assert ex.lint_text(s, main=name in MAIN) == [], (name, s[:80])


def test_required_phrases_and_notices_are_present(ex):
    allt = " ".join(" ".join(_strings(jread(f"demo/data/{n}.json"))) for n in NAMES).lower()
    for needle in ("recommend", "illustrative", "academic, non-commercial use only", "space-track", "matzka et al. 2021",
                   "doi:10.1029/2020sw002641", "recommendation only; a person decides", "illustrative multiplier, not the measured storm",
                   "no quantum advantage is claimed or seen", "no demonstrated improvement", "failed its gates", "only matches the rule-based plan"):
        assert needle in allt, needle
    sc = jread("demo/data/scenario.json")["notices"]
    assert ex.NOTICE_NRLMSIS == sc["nrlmsis"] and ex.NOTICE_SPACE_TRACK == sc["space_track"] and ex.NOTICE_KP == sc["kp_credit"]
    assert "Apache License 2.0" in sc["licence"] and "not operator data" in sc["licence"]


def test_main_page_files_have_no_stack_jargon():
    for n in MAIN:
        text = " ".join(_strings(jread(f"demo/data/{n}.json"))).lower()
        for w in ("qwen", "gvpo", "lora", "qaoa", "pennylane", "pytorch", "quantum", "neural"):
            assert w not in text, (n, w)


# --- 8. no raw Space-Track data, no NRLMSIS-derived data, no network --------------------------------------------------
def test_no_raw_orbital_data_or_credentials_in_any_exported_file():
    tle1 = re.compile(r"^1 \d{5}[UCS] ", re.M)
    tle2 = re.compile(r"^2 \d{5} ", re.M)
    for n in NAMES:
        raw = (DATA / f"{n}.json").read_text(encoding="utf-8")
        assert not tle1.search(raw) and not tle2.search(raw), n
        for banned in ("NORAD", "SPACETRACK_", "identity=", "password", ".3le", "TLE_LINE"):
            assert banned.lower() not in raw.lower(), (n, banned)
        assert not re.search(r"STARLINK-\d", raw, re.I), n          # a real object name such as STARLINK-3181
        for obj_id in ("51456", "51461", "51470", "99001", "99002"):
            assert obj_id not in raw, (n, obj_id)
    assert not list(DATA.glob("*.3le")) and not list(DATA.glob("*.tle")) and not list(DATA.glob("*.csv"))


def test_the_exporter_never_loads_nrlmsis_or_the_network():
    code = ("import runpy, sys, tempfile, pathlib\n"
            "mod = runpy.run_path('scripts/phase8_export.py', run_name='phase8_export')\n"
            "mod['write_all'](pathlib.Path(tempfile.mkdtemp()), pathlib.Path('.'))\n"
            "bad = [m for m in ('pymsis', 'requests', 'urllib3', 'socket') if m in sys.modules and m == 'pymsis']\n"
            "assert 'pymsis' not in sys.modules, 'pymsis was imported'\n"
            "assert not any(m.startswith('helioguard.atmosphere_msis') or m == 'helioguard.replays' for m in sys.modules)\n"
            "print('ok')\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-800:]
    src = (ROOT / "scripts" / "phase8_export.py").read_text(encoding="utf-8")
    for forbidden in ("import pymsis", "atmosphere_msis", "helioguard.replays", "density_fn", "build_replay", "spacetrack", "import requests"):
        assert forbidden not in src, forbidden


def test_the_data_use_the_reference_atmosphere_only():
    for n in ("decay", "feasibility", "decision"):
        raw = (DATA / f"{n}.json").read_text(encoding="utf-8").lower()
        assert "msis" not in raw
    sc = jread("demo/data/scenario.json")
    assert sc["storm"]["atmosphere"] == "reference atmosphere with an illustrative storm multiplier"


# --- 9. the plan's other fixed points -------------------------------------------------------------------------------------
def test_no_fleet_schedule_file_and_qaoa_only_as_the_measured_benchmark():
    assert not (DATA / "fleet_schedule.json").exists() and not (DATA / "real_indices.json").exists()
    for n in MAIN:
        assert "qaoa" not in (DATA / f"{n}.json").read_text(encoding="utf-8").lower()
    b = jread("demo/data/benchmarks.json")
    assert "No quantum advantage is claimed or seen" in b["qaoa"]["summary"]
