"""Phase 8a session 4: the real-index sentence, the first-screen statement, "Under the hood", footer notices and links.

Written before the content. Every number on the page must equal demo/data (and, for the measured results, the results file
that demo/data cites). The claims lint covers the new text. Browser tests skip without Playwright or a Chromium-family browser.
"""
from __future__ import annotations

import json
import re

import pytest

from test_phase8_globe import Session, WEBGL_ARGS, pw  # noqa: F401  (pw is a fixture)
from test_phase8_page import (DEMO, RECO, ROOT, Node, _data, _find_browser, _fmt, _page_text, _resolve, browser_run, ex, no_view_names, parse,  # noqa: F401
                              visible_text)


def _norm(s: str) -> str:
    return " ".join(s.split())


def _jr(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def split_hood(root: Node) -> tuple[str, str]:
    """(text outside Under the hood, text inside it)."""
    hood = next((n for n in root.walk() if n.tag == "details" and n.attrs.get("id") == "hood"), None)
    assert hood is not None, "no <details id=hood> on the page"
    return visible_text(root), visible_text(hood, include_hood=True)


# --- 1. the real-index sentence ----------------------------------------------------------------------------------------------
def test_readme_real_index_numbers_are_what_the_fix_relies_on():
    """The README table: storm-time mode, peak at one grid point x1.34, orbit-averaged peak x1.13."""
    readme = _norm((ROOT / "README.md").read_text(encoding="utf-8"))
    assert "| Storm-time (3-hourly ap) | x1.34 | x1.13 | x1.07 |" in readme
    assert "Peak at one grid point | Peak, orbit-averaged" in readme


def test_briefing_real_index_sentence_does_not_mix_peak_and_average():
    br = json.loads((DEMO / "data" / "briefing.json").read_text(encoding="utf-8"))
    para = next(p["text"] for p in br["paragraphs"] if p["heading"] == "A check with real indices")
    t = _norm(para)
    assert "1.34 times at the peak at one grid point" in t
    assert "1.13 times at the peak averaged around the orbit" in t
    assert "1.13 times at its peak" not in t
    assert "storm-time" in t.lower() and "not used or shown" in t
    facts = br["facts"]
    assert facts["real_index_peak_point_ratio"]["text"] == "1.34" and facts["real_index_peak_density_ratio"]["text"] == "1.13"
    for f in ("real_index_peak_point_ratio", "real_index_peak_density_ratio"):
        assert "value" not in facts[f]                                     # words only: no NRLMSIS-derived number is exported as data


def test_benchmarks_real_index_finding_uses_the_same_two_numbers():
    b = json.loads((DEMO / "data" / "benchmarks.json").read_text(encoding="utf-8"))
    t = _norm(b["real_index_finding"]["text"])
    assert "1.34" in t and "1.13" in t and "1.13 times at its peak" not in t


def test_no_public_text_points_to_the_readme():
    for name in ("scenario", "briefing", "benchmarks", "decision", "feasibility", "kp_feb2022"):
        data = json.loads((DEMO / "data" / f"{name}.json").read_text(encoding="utf-8"))

        def walk(o, path=""):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k in ("source", "origin", "detail") or k.endswith("_source"):      # provenance fields name files; they are not page text
                        continue
                    yield from walk(v, f"{path}.{k}")
            elif isinstance(o, list):
                for i, v in enumerate(o):
                    yield from walk(v, f"{path}.{i}")
            elif isinstance(o, str):
                yield path, o

        for path, s in walk(data):
            assert "README" not in s and "see README" not in s, (name, path)


def test_the_repository_link_is_in_the_data_and_the_briefing_text():
    sc = json.loads((DEMO / "data" / "scenario.json").read_text(encoding="utf-8"))
    links = sc["links"]
    repo = links["repository"]
    assert re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+", repo)
    assert links["licence"] == repo + "/blob/main/LICENSE" and links["third_party"] == repo + "/blob/main/THIRD_PARTY.md"
    br = json.loads((DEMO / "data" / "briefing.json").read_text(encoding="utf-8"))
    assert repo in br["copy_text"]
    import subprocess
    origin = subprocess.run(["git", "remote", "get-url", "origin"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    assert repo == origin.removesuffix(".git"), "the link must be the repository's own origin"


# --- 2. first-screen statement -----------------------------------------------------------------------------------------------
def test_the_first_screen_says_it_is_an_illustration_not_a_prediction():
    sc = json.loads((DEMO / "data" / "scenario.json").read_text(encoding="utf-8"))
    s = _norm(sc["labels"]["replay_statement"]).lower()
    assert "model replay" in s and "illustration" in s and "not a prediction" in s
    assert "not a statement about the real" in s and "satellite losses" in s


def test_the_statement_is_in_the_header_of_the_rendered_page(browser_run):
    root = browser_run["dom"]
    header = next(n for n in root.walk() if n.tag == "header")
    sc = _data()["scenario"]["labels"]["replay_statement"]
    assert _norm(sc) in _norm(header.text())
    node = next(n for n in header.walk() if n.attrs.get("data-text-key") == "scenario:labels.replay_statement")
    assert node is not None


def test_statement_is_visible_without_scrolling(webgl_free_session):
    page = webgl_free_session.page
    box = page.locator("[data-text-key='scenario:labels.replay_statement']").bounding_box()
    assert box is not None and box["y"] + box["height"] < 900, box


# --- 3. stress labels: one banner per stress panel, the short tag elsewhere --------------------------------------------------
def test_stress_banner_once_per_panel_and_short_tags_elsewhere(browser_run):
    root = browser_run["dom"]
    per_section = {}
    for sec in (n for n in root.walk() if n.tag == "section"):
        per_section[sec.attrs["id"]] = [n for n in sec.walk() if "data-stress" in n.attrs]
    assert len(per_section["satellite"]) == 1
    assert len(per_section["physics"]) == 1
    assert len(per_section["decision"]) == 1
    assert 1 <= len(per_section["orbit"]) <= 2             # the storm chart panel, plus the globe banner once the globe has been opened
    tags = [n for n in root.walk() if "stress-tag" in n.attrs.get("class", "").split()]
    assert len(tags) >= 3
    for t in tags:
        assert _norm(t.text()).lower() == "stress case", t.text()
    for n in (n for n in root.walk() if "data-stress" in n.attrs):
        assert ex.STRESS_LABEL in n.text().lower()
    assert ex.STRESS_LABEL in visible_text(root).lower()


# --- 4. Under the hood -------------------------------------------------------------------------------------------------------
def test_hood_is_a_collapsed_details_element():
    html = _page_text("index.html")
    m = re.search(r"<details[^>]*id=\"hood\"[^>]*>", html)
    assert m and " open" not in m.group(0)
    assert re.search(r"<summary[^>]*>\s*Under the hood\s*</summary>", html)


def test_hood_is_collapsed_after_load_and_holds_the_stack_words(browser_run):
    root = browser_run["dom"]
    hood = next(n for n in root.walk() if n.tag == "details" and n.attrs.get("id") == "hood")
    assert "open" not in hood.attrs
    outside, inside = split_hood(parse(browser_run["html"]))
    for w in ex.MAIN_JARGON:
        assert not re.search(rf"\b{w}\b", outside.lower()), w
    low = inside.lower()
    for w in ("qaoa", "gvpo", "lora", "qwen"):
        assert w in low, w


def test_hood_text_has_every_required_statement(browser_run):
    _, inside = split_hood(parse(browser_run["html"]))
    t = _norm(inside).lower()
    required = [
        "simulate_decay", "check_feasibility", "min_safe_altitude",                          # the tools
        "verifier",
        "learned the output format", "gate b", "failed", "only matches the rule-based plan",  # SFT
        "copied from the scripted expert",
        "no demonstrated improvement", "g2", "g4", "g5",                                      # GVPO arm A
        "random sampling", "no quantum advantage",                                            # QAOA
        "failed its gates", "disabled",                                                       # hybrid QNN
    ]
    for r in required:
        assert r in t, r


def test_hood_claims_lint_and_banned_phrases(browser_run):
    outside, inside = split_hood(parse(browser_run["html"]))
    assert ex.lint_text(outside, main=True) == []
    assert ex.lint_text(inside, main=False) == []
    low = re.sub(r"no quantum advantage[^.]*\.?", "", _norm(inside).lower())
    for banned in ("quantum ai", "beats baselines", "beats the baseline", "trained with gvpo", "trained using gvpo", "gvpo-trained",
                   "quantum advantage", "quantum-powered", "better than random", "outperform"):
        assert banned not in low, banned
    # GVPO is described as a run that showed no demonstrated improvement, never as how the page's recommendation was made
    assert "not the source of any recommendation" in _norm(inside).lower()


def test_every_hood_number_equals_the_data(browser_run):
    data = _data()
    hood = next(n for n in browser_run["dom"].walk() if n.tag == "details" and n.attrs.get("id") == "hood")
    keyed = [n for n in hood.walk() if "data-key" in n.attrs and "data-decimals" in n.attrs]
    assert len(keyed) >= 40, len(keyed)
    for n in keyed:
        assert n.attrs["data-key"].startswith(("benchmarks:", "decision:")), n.attrs["data-key"]
        scale = float(n.attrs.get("data-scale", "1"))
        assert n.text().strip().replace("+", "") == _fmt(_resolve(data, n.attrs["data-key"]) * scale, int(n.attrs["data-decimals"])).replace("+", ""), n.attrs["data-key"]
    texts = [n for n in hood.walk() if "data-text-key" in n.attrs]
    assert len(texts) >= 8
    for n in texts:
        assert _norm(n.text()) == _norm(_resolve(data, n.attrs["data-text-key"])), n.attrs["data-text-key"]


def test_no_hand_typed_number_in_the_hood(browser_run):
    root = parse(browser_run["html"])
    hood = next(n for n in root.walk() if n.tag == "details" and n.attrs.get("id") == "hood")
    for n in list(hood.walk()):
        if any(k in n.attrs for k in ("data-key", "data-text-key")):
            n.children, n.text_parts = [], []
    left = re.sub(r"G[1-5]", "", no_view_names(visible_text(hood, include_hood=True)))   # gate names are identifiers, not results
    assert not re.search(r"\d", left), re.findall(r".{0,25}\d.{0,25}", left)[:5]


def test_hood_numbers_equal_the_results_files_they_cite(browser_run):
    """The page shows benchmarks.json; benchmarks.json is a copy of these files. Check the displayed values against the files directly."""
    s7, qnn = _jr("results/phase7/summary.json"), _jr("reports/qnn_density_report.json")
    sft, gv = _jr("results/phase6/sft_1p5b_eval_summary.json"), _jr("results/phase6/gvpo/outcome_analysis.json")["gates_G1_to_G5"]
    base = {x["policy"]: x["mean_final_reward"] for x in _jr("tasks/baselines.json")["eval"]}
    greedy = sft["greedy"]
    expect = {
        "benchmarks:language_model.sft.greedy_mean_final_reward.mean": (greedy["mean_final_reward"]["mean"], 3),
        "benchmarks:language_model.sft.greedy_mean_final_reward.ci_low": (greedy["mean_final_reward"]["ci_low"], 3),
        "benchmarks:language_model.sft.greedy_mean_final_reward.ci_high": (greedy["mean_final_reward"]["ci_high"], 3),
        "benchmarks:language_model.sft.gate_b_needed_above": (sft["gates"]["gate_B_value"]["needed_above"], 3),
        "benchmarks:language_model.gvpo_arm_a.paired_difference_vs_sft": (gv["G2"]["paired_vs_sft"]["mean_difference"], 3),
        "benchmarks:language_model.gvpo_arm_a.paired_ci_low": (gv["G2"]["paired_vs_sft"]["ci_low"], 3),
        "benchmarks:language_model.gvpo_arm_a.paired_ci_high": (gv["G2"]["paired_vs_sft"]["ci_high"], 3),
        "benchmarks:qaoa.instances": (s7["g0"]["instances"], 0),
        "benchmarks:qnn.qnn_parameters": (qnn["qnn_params"], 0),
        "benchmarks:qnn.mlp_parameters": (qnn["mlp_params"], 0),
        "benchmarks:scripted_baselines.1.mean_final_reward": (base["rule-based"], 3),
    }
    for n in range(6):
        c = s7["cells"][f"engine|B|{6 + 2 * n}|p2"]
        expect[f"benchmarks:qaoa.family_b_engine_p2.{n}.p_opt.mean"] = (c["p_opt"][0], 3)
        expect[f"benchmarks:qaoa.family_b_engine_p2.{n}.p_uniform"] = (c["p_uniform"], 5)
    hood = next(n for n in browser_run["dom"].walk() if n.tag == "details" and n.attrs.get("id") == "hood")
    shown = {n.attrs["data-key"]: n.text().strip() for n in hood.walk() if "data-key" in n.attrs}
    missing = [k for k in expect if k not in shown]
    assert not missing, missing
    for k, (v, dec) in expect.items():
        assert shown[k].replace("+", "") == _fmt(v, dec).replace("+", ""), (k, shown[k], v)
    qshown = {k: n for k, n in ((n.attrs["data-key"], n) for n in hood.walk() if "data-key" in n.attrs)}
    may = qshown["benchmarks:qnn.may_2024_improvement"]
    assert may.attrs.get("data-scale") == "100" and may.text().strip().replace("+", "") == _fmt(qnn["gates"]["heldout"]["may_2024"]["improvement"] * 100, 1).replace("+", "")
    loso = qshown["benchmarks:qnn.leave_one_storm_out_mean_improvement"]
    assert loso.text().strip().replace("+", "") == _fmt(qnn["gates"]["loso"]["mean_improvement"] * 100, 1).replace("+", "")


def test_gvpo_gate_table_matches_the_outcome_file(browser_run):
    gv = _jr("results/phase6/gvpo/outcome_analysis.json")["gates_G1_to_G5"]
    hood = next(n for n in browser_run["dom"].walk() if n.tag == "details" and n.attrs.get("id") == "hood")
    rows = {n.attrs["data-gate"]: n for n in hood.walk() if "data-gate" in n.attrs}
    assert set(rows) == {"G1", "G2", "G3", "G4", "G5"}
    for g, row in rows.items():
        assert row.attrs["data-pass"] == ("true" if gv[g]["pass"] else "false"), g
        assert ("passed" if gv[g]["pass"] else "failed") in row.text().lower(), g
    assert [g for g, r in rows.items() if r.attrs["data-pass"] == "false"] == ["G2", "G4", "G5"]


def test_gvpo_seed_and_step_counts_come_from_the_train_summaries():
    b = json.loads((DEMO / "data" / "benchmarks.json").read_text(encoding="utf-8"))["language_model"]["gvpo_arm_a"]
    steps = {_jr(f"results/phase6/gvpo/A_seed{s}_train_summary.json")["steps_total"] for s in range(3)}
    assert steps == {b["steps_per_run"]} == {30} and b["seed_count"] == 3


# --- 5. footer notices and links ---------------------------------------------------------------------------------------------
def test_footer_notices_and_links(browser_run):
    root = browser_run["dom"]
    footer = next(n for n in root.walk() if n.tag == "footer")
    t = _norm(footer.text())
    sc = _data()["scenario"]
    for k in ("nrlmsis", "space_track", "kp_credit", "licence"):
        assert _norm(sc["notices"][k]) in t, k
    low = t.lower()
    assert "non-commercial" in low and "not from nrlmsis" in low
    assert "other parts of helioguard" in low or "other helioguard code" in low
    assert "gfz potsdam" in low and "matzka et al. 2021" in low
    assert "space-track" in low and "no raw data" in low
    links = {a.attrs["href"]: _norm(a.text()) for a in footer.walk() if a.tag == "a"}
    L = sc["links"]
    assert set(links) >= {L["repository"], L["licence"], L["third_party"]}
    assert "licence" in links[L["licence"]].lower() and "third-party" in links[L["third_party"]].lower().replace("third party", "third-party")
    for a in (a for a in footer.walk() if a.tag == "a"):
        assert "noopener" in a.attrs.get("rel", "")


def test_notice_says_nrlmsis_applies_to_other_code_not_this_pages_atmosphere():
    n = _norm(json.loads((DEMO / "data" / "scenario.json").read_text(encoding="utf-8"))["notices"]["nrlmsis"]).lower()
    assert "other parts of helioguard" in n and "academic, non-commercial" in n
    assert "this page" in n and "reference atmosphere" in n and "not from nrlmsis" in n


# --- 6. no network, no console errors, with the hood open --------------------------------------------------------------------
@pytest.fixture(scope="module")
def webgl_free_session(pw):
    s = Session(pw, _find_browser(), WEBGL_ARGS)
    yield s
    s.close()


def test_opening_the_hood_adds_no_requests_and_no_errors(webgl_free_session):
    s = webgl_free_session
    s.page.click("#hood > summary")
    assert s.page.get_attribute("#hood", "open") is not None
    s.page.wait_for_timeout(300)
    assert [u for u in s.seen if not u.startswith("http://127.0.0.1")] == []
    assert s.errors == [], s.errors
    fetched = {u.split("?")[0].split("127.0.0.1:")[1].split("/", 1)[1] for u in s.seen}
    data_fetched = {p for p in fetched if p.startswith("data/")}
    assert data_fetched == {f"data/{n}.json" for n in ("scenario", "decay", "feasibility", "decision", "kp_feb2022", "briefing", "benchmarks")}
    assert RECO in _norm(s.page.inner_text("body")).lower()
