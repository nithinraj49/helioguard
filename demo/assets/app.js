/* HelioGuard storm replay page. Reads only data/*.json; it draws and formats, and adds no physics and no numbers.
   Every number on the page is a <span data-key="file:path" data-decimals="n">; every sentence taken from the data is a
   <span data-text-key="file:path">. Tests compare both against the JSON files. */
"use strict";

const FILES = ["scenario", "decay", "feasibility", "decision", "kp_feb2022", "briefing", "benchmarks"];
const SVGNS = "http://www.w3.org/2000/svg";
const COLORS = { raise_orbit: "#5aa9ff", safe_mode_edge_on: "#ff8a2a", hold: "#b9c0ca" };
const RECO_LINE = "Recommendation only; a person decides.";
let D = {};

// ---- helpers -------------------------------------------------------------------------------------------------------------
function get(key) {
  const [file, path] = key.split(":");
  return path.split(".").reduce((o, p) => o[Array.isArray(o) ? Number(p) : p], D[file]);
}

// Round half to even on exact ties so the text matches a Python format of the same value (an exact half goes to the even digit).
function fmt(value, decimals) {
  // Exact decimal expansion of the stored number: a true tie ends in 5 followed by zeros only. Anything else rounds as toFixed does.
  const long = Math.abs(value).toFixed(Math.min(100, decimals + 40)), dot = long.indexOf(".");
  const tail = long.slice(dot + 1 + decimals);
  if (/^50*$/.test(tail)) {
    const kept = long.slice(0, decimals === 0 ? dot : dot + 1 + decimals);
    const lastDigit = Number(kept[kept.length - 1]);
    if (lastDigit % 2 === 0) return (value < 0 ? "-" : "") + kept;
    return (value < 0 ? -1 : 1) * (Number(kept) + 10 ** -decimals) === 0 ? kept : ((value < 0 ? -1 : 1) * (Number(kept) + 10 ** -decimals)).toFixed(decimals);
  }
  return value.toFixed(decimals);
}

function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v !== null && v !== undefined) e.setAttribute(k, v);
  for (const k of kids.flat()) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return e;
}
function svg(tag, attrs, ...kids) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  for (const k of kids.flat()) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return e;
}
// scale is for values stored as fractions and shown as percentages (data-scale says so in the DOM)
const num = (key, decimals, scale) => el("span", { "data-key": key, "data-decimals": decimals, "data-scale": scale || null }, fmt(get(key) * (scale || 1), decimals));
const txt = (key, attrs) => el("span", { "data-text-key": key, ...(attrs || {}) }, get(key));
const stressLabel = () => txt("scenario:labels.stress_case_label", { "data-stress": "1", class: "stress" });
const stressTag = () => el("span", { class: "tag stress-tag" }, "stress case");
const reco = () => el("p", { class: "reco-line" }, RECO_LINE);

// ---- Kp bars -------------------------------------------------------------------------------------------------------------
function renderKp() {
  const grid = document.getElementById("kp-grid");
  const kp = D.kp_feb2022, top = 9;       // Kp scale runs 0..9
  kp.days.forEach((day, di) => {
    const bars = el("div", { class: "kp-bars" });
    day.kp_3h.forEach((v, i) => {
      const key = `kp_feb2022:days.${di}.kp_3h.${i}`;
      const storm = v >= 5;
      bars.append(el("div", { class: "kp-cell" },
        el("span", { class: "kp-val" }, num(key, 1)),
        el("div", { class: "kp-bar" + (storm ? " storm" : ""), style: `height:${(v / top) * 80}%`, role: "img",
          "aria-label": `Kp ${fmt(v, 1)}` })));
    });
    grid.append(el("div", { class: "kp-day" }, el("div", { class: "kp-date" }, txt(`kp_feb2022:days.${di}.date`)), bars));
  });
  document.getElementById("kp-summary").append("Highest value: ", num("kp_feb2022:kp_max", 1), ", storm class ",
    txt("kp_feb2022:g_scale"), ". Orange bars mark the storm level.");
  document.getElementById("kp-credit").append(txt("kp_feb2022:credit"));
}

// ---- satellite -----------------------------------------------------------------------------------------------------------
function renderSpec() {
  const rows = [
    ["Mass", "scenario:satellite.mass_kg", 0, "kg", false],
    ["Drag coefficient", "scenario:satellite.drag_coefficient", 1, "", false],
    ["Area when raising", "scenario:satellite.area_m2.raise", 1, "square metres", false],
    ["Area when edge-on", "scenario:satellite.area_m2.edge_on", 1, "square metres", false],
    ["Thrust", "scenario:satellite.thrust_mN", 0, "mN", false],
    ["Starting altitude", "scenario:storm.start_altitude_km", 0, "km", false],
    ["Replay length", "scenario:storm.horizon_h", 0, "hours", false],
    ["Density multiplier, calm sky", "scenario:calm.density_multiplier", 1, "", false],
    ["Density multiplier, stress case", "scenario:storm.density_multiplier", 1, "", true],
  ];
  const dl = document.getElementById("spec");
  for (const [label, key, dec, unit, stress] of rows) {
    const dd = el("dd", {}, stress || key.includes("multiplier") ? "×" : "", num(key, dec), unit ? el("span", { class: "unit" }, unit) : "");
    const dt = el("dt", {}, label, el("span", { class: "tag" }, "illustrative"));
    const box = el("div", {}, dt, dd);
    if (stress) box.append(el("div", { class: "note" }, stressLabel()));
    dl.append(box);
  }
  dl.append(el("div", {}, el("dt", {}, "Atmosphere"), el("dd", { style: "font-size:1.05rem;font-family:var(--body);font-weight:400" }, txt("scenario:storm.atmosphere"))));
}

// ---- 2D chart ------------------------------------------------------------------------------------------------------------
const W = 560, H = 330, M = { l: 48, r: 16, t: 14, b: 40 };
const Y0 = 145, Y1 = 250, XMAX_KEY = "scenario:storm.horizon_h";

function chart(scen, title, extra) {
  const horizon = get(XMAX_KEY);
  const x = (h) => M.l + (h / horizon) * (W - M.l - M.r);
  const top = M.t, bottom = H - M.b;
  const y = (a) => bottom - ((a - Y0) / (Y1 - Y0)) * (bottom - top);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "data-scenario": scen, "data-y-min": Y0, "data-y-max": Y1,
    "data-plot-top": top, "data-plot-bottom": bottom,
    "aria-label": `Altitude in kilometres against hours for ${scen === "calm" ? "calm sky" : "the stress case"}, three actions` });
  for (const a of [150, 175, 200, 225, 250]) {
    s.append(svg("line", { class: "gridline", x1: M.l, x2: W - M.r, y1: y(a), y2: y(a) }));
    s.append(svg("text", { class: "axis", x: M.l - 6, y: y(a) + 4, "text-anchor": "end" }, String(a)));
  }
  for (const h of [0, 12, 24, 36, 48]) {
    s.append(svg("text", { class: "axis", x: x(h), y: bottom + 16, "text-anchor": "middle" }, String(h)));
  }
  s.append(svg("text", { class: "axis-title", x: (M.l + W - M.r) / 2, y: H - 6, "text-anchor": "middle" }, "Hours from the start"));
  s.append(svg("text", { class: "axis-title", transform: `translate(12 ${(top + bottom) / 2}) rotate(-90)`, "text-anchor": "middle" }, "Altitude (km)"));
  // re-entry level, from the data
  const re = get("scenario:reentry_altitude_km");
  s.append(svg("line", { class: "reentry-line", x1: M.l, x2: W - M.r, y1: y(re), y2: y(re) }));
  s.append(svg("text", { class: "reentry-label", x: W - M.r - 4, y: y(re) - 5, "text-anchor": "end" }, "Re-entry level"));
  const acts = D.scenario.actions;
  acts.forEach((act) => {
    const ser = D.decay.scenarios[scen].actions[act.id];
    const pts = ser.times_h.map((h, i) => `${i === 0 ? "M" : "L"}${x(h).toFixed(2)} ${y(ser.altitudes_km[i]).toFixed(2)}`).join("");
    const dash = act.id === "hold" ? "7 4" : (scen === "storm" && act.id === "raise_orbit" ? "1 5" : null);
    s.append(svg("path", { class: "series", d: pts, stroke: COLORS[act.id], "stroke-dasharray": dash,
      "data-series": `${scen}/${act.id}`, "data-n": ser.altitudes_km.length }));
    if (ser.reentered) {
      const k = ser.times_h.length - 1;
      s.append(svg("circle", { class: "marker", cx: x(ser.times_h[k]), cy: y(ser.altitudes_km[k]), r: 4.5, fill: COLORS[act.id] }));
    }
  });
  return el("div", { class: "chart" }, el("h3", {}, title, extra || ""), s);
}

function renderCharts() {
  document.getElementById("legend").append(...D.scenario.actions.map((a) => {
    const line = svg("svg", { viewBox: "0 0 34 10" }, svg("line", { x1: 1, x2: 33, y1: 5, y2: 5, stroke: COLORS[a.id], "stroke-width": 3,
      "stroke-dasharray": a.id === "hold" ? "7 4" : null, "stroke-linecap": "round" }));
    return el("span", {}, line, txt(`scenario:actions.${D.scenario.actions.indexOf(a)}.label`));
  }));
  const box = document.getElementById("charts");
  box.append(chart("calm", "Calm sky"), chart("storm", "Storm: stress case", stressLabel()));
}

function outcomeCell(ser, base) {
  if (ser.reentered) return el("td", {}, el("span", { class: "bad" }, "Re-enters"), " after ", num(`${base}.reentry_hour`, 1), " hours");
  return el("td", {}, el("span", { class: "ok" }, "Stays up"), ", ending at ", num(`${base}.final_alt_km`, 0), " km");
}
function renderOutcomes() {
  const tb = document.querySelector("#outcomes tbody");
  D.scenario.actions.forEach((a, i) => {
    const row = el("tr", {}, el("th", { scope: "row" }, el("span", { class: "sw", style: `background:${COLORS[a.id]}` }), txt(`scenario:actions.${i}.label`)));
    for (const scen of ["calm", "storm"]) {
      const base = `decay:scenarios.${scen}.actions.${a.id}`;
      const cell = outcomeCell(get(base), base);
      if (scen === "storm" && a.id === "raise_orbit") cell.append(el("div", { class: "note" }, "Not possible here (see the next section); shown for comparison."));
      row.append(cell);
    }
    tb.append(row);
  });
}

// ---- physics -------------------------------------------------------------------------------------------------------------
function renderPhysics() {
  const box = document.getElementById("thrust-tables");
  for (const [scen, title] of [["calm", "Calm sky"], ["storm", "Stress case"]]) {
    const body = el("tbody");
    D.scenario.actions.forEach((a, i) => {
      const base = `feasibility:scenarios.${scen}.actions.${a.id}`;
      const ok = get(`${base}.feasible`);
      body.append(el("tr", {}, el("th", { scope: "row" }, txt(`scenario:actions.${i}.label`)),
        el("td", {}, num(`${base}.drag_mN`, 1), " mN"), el("td", {}, num(`${base}.thrust_mN`, 0), " mN"),
        el("td", {}, el("span", { class: ok ? "ok" : "bad" }, ok ? "Possible" : "Not possible"))));
    });
    const caption = el("caption", {}, title);
    if (scen === "storm") caption.append(" (", stressLabel(), ")");
    box.append(el("div", { class: "table-wrap" }, el("table", {}, caption,
      el("thead", {}, el("tr", {}, ...["Action", "Drag", "Thrust", "Thrust above drag?"].map((h) => el("th", { scope: "col" }, h)))), body)));
  }
  const tb = document.querySelector("#minalt tbody");
  [1, 2, 3].forEach((idx) => {
    const base = `feasibility:min_safe_altitude_km.${idx}`;
    const feasible = get(`${base}.start_altitude_feasible`);
    const row = el("tr", {}, el("th", { scope: "row" }, "×", num(`${base}.density_multiplier`, 1)),
      el("td", {}, num(`${base}.min_alt_km`, 0), " km"),
      el("td", {}, num(`${base}.start_altitude_km`, 0), " km: ", el("span", { class: feasible ? "ok" : "bad" }, feasible ? "high enough" : "too low")));
    if (idx === 1) row.firstElementChild.append(" ", stressTag());
    tb.append(row);
  });
}

// ---- decision ------------------------------------------------------------------------------------------------------------
function renderDecision() {
  const d = D.decision, body = document.getElementById("decision-body");
  const first = d.ranking[0];
  const lasts = first.outcome.reentered;
  const recoCard = el("div", { class: "card reco decision-text", "data-recommended": d.recommended_action },
    el("h3", {}, "Recommended action"),
    el("p", { class: "big" }, txt("decision:recommended_label")),
    el("p", {}, txt("decision:basis")),
    el("p", {}, lasts ? "In the stress case it still re-enters, after " : "In the stress case it survives, ending at ",
      lasts ? num("decision:ranking.0.outcome.reentry_hour", 1) : num("decision:ranking.0.outcome.final_alt_km", 0),
      lasts ? " hours, so it delays re-entry but does not prevent it." : " km."),
    el("p", { class: "note" }, "This is the ranking the physics tools give for this replay's stress case."),
    reco());
  const list = el("ol", { class: "rank" });
  d.ranking.forEach((r, i) => {
    const base = `decision:ranking.${i}`;
    const out = r.outcome.reentered
      ? ["re-enters after ", num(`${base}.outcome.reentry_hour`, 1), " hours"]
      : ["survives, ending at ", num(`${base}.outcome.final_alt_km`, 0), " km"];
    list.append(el("li", { class: i === 0 ? "first" : "", "data-rank": r.rank, "data-action": r.action },
      el("span", { class: "n" }, num(`${base}.rank`, 0)),
      el("div", {}, el("strong", {}, txt(`${base}.label`)),
        el("div", {}, r.feasible ? "Possible; " : "Not possible, because thrust is below drag; ", ...out))));
  });
  const rankCard = el("div", { class: "card decision-text" }, el("h3", {}, "How the actions rank ", stressTag()),
    el("p", {}, "Actions that are not physically possible rank last, whatever a simulation of them would show."), list, reco());
  const m = d.decision_that_mattered;
  const mattered = el("div", { class: "card decision-text" }, el("h3", {}, "The decision that mattered came earlier"),
    el("p", {}, "The replay starts at ", num("decision:decision_that_mattered.start_altitude_km", 0), " km. In the stress case, raising the orbit works only from ",
      num("decision:decision_that_mattered.min_safe_altitude_km_at_stress_multiplier", 0), " km, which is ",
      num("decision:decision_that_mattered.shortfall_km", 1), " km higher. ", stressTag()),
    el("p", {}, txt("decision:decision_that_mattered.scope")), reco());
  body.append(el("p", { class: "note" }, stressLabel()), recoCard, rankCard, mattered);
}

// ---- briefing and notices ------------------------------------------------------------------------------------------------
function renderBriefing() {
  const pre = document.getElementById("briefing-text");
  pre.setAttribute("data-text-key", "briefing:copy_text");
  pre.textContent = D.briefing.copy_text;
  const btn = document.getElementById("copy-briefing"), status = document.getElementById("copy-status");
  btn.addEventListener("click", async () => {
    const text = pre.textContent;
    try {
      await navigator.clipboard.writeText(text);
    } catch (e) {
      const ta = el("textarea", { "aria-hidden": "true", style: "position:fixed;left:-999px" }); ta.value = text;
      document.body.append(ta); ta.select(); document.execCommand("copy"); ta.remove();
    }
    status.textContent = "Copied.";
    setTimeout(() => { status.textContent = ""; }, 2500);
  });
}
function renderNotices() {
  const box = document.getElementById("notices");
  for (const k of ["nrlmsis", "space_track", "kp_credit", "licence"]) box.append(el("p", {}, txt(`scenario:notices.${k}`)));
  const link = (key, label) => el("a", { href: get(`scenario:links.${key}`), rel: "noopener noreferrer", target: "_blank" }, label);
  document.getElementById("footer-links").append("In the repository: ", link("repository", "source code"), " · ", link("licence", "licence"),
    " · ", link("third_party", "third-party notices"));
}

// ---- Under the hood (collapsed; measured results only, copied from benchmarks.json) -------------------------------------------
function renderHood() {
  const body = document.getElementById("hood-body"), B = "benchmarks:";
  const sec = (title, ...kids) => el("div", { class: "hood-sec" }, el("h3", {}, title), ...kids);
  const p = (...k) => el("p", {}, ...k);
  const table = (head, rows, cls) => el("div", { class: "table-wrap" }, el("table", { class: cls || null },
    el("thead", {}, el("tr", {}, ...head.map((h) => el("th", { scope: "col" }, h)))), el("tbody", {}, ...rows)));

  body.append(sec("How the numbers are made", p(txt(B + "how_numbers_are_made"))));

  // tools and verifier
  const tools = el("ul", {}, ...D.benchmarks.tools.map((t, i) => el("li", {}, el("code", {}, txt(`${B}tools.${i}.name`)), ": ", txt(`${B}tools.${i}.description`))));
  const traces = D.decision.verifier_examples.traces.map((tr, i) => {
    const base = `decision:verifier_examples.traces.${i}`;
    const rows = tr.steps.map((s, j) => el("tr", {}, el("td", {}, el("code", {}, txt(`${base}.steps.${j}.step.type`))),
      el("td", {}, num(`${base}.steps.${j}.reward`, 0)), el("td", {}, txt(`${base}.steps.${j}.reason`))));
    return el("div", {}, el("h4", {}, txt(`${base}.name`)), p("Process reward: ", num(`${base}.process_reward`, 1)),
      table(["Step", "Reward", "Check"], rows));
  });
  body.append(sec("Tools and verifier", p("The tools the replay calls:"), tools, p(txt(B + "verifier")),
    p(txt("decision:verifier_examples.note")), ...traces));

  // language-model experiments
  const L = D.benchmarks.language_model, sft = `${B}language_model.sft`, gv = `${B}language_model.gvpo_arm_a`;
  const gateInfo = [
    ["G1", "Answers stay valid in every seed"],
    ["G2", "Improvement over the SFT model is clearly above zero (paired, confidence interval)"],
    ["G3", "Mean reward stays above the no-tool plan"],
    ["G4", "Improvement is above zero in every seed taken alone"],
    ["G5", "Share of optimal answers rises above the SFT model's"],
  ];
  const gateRows = gateInfo.map(([g, what]) => {
    const ok = L.gvpo_arm_a.gates_passed[g];
    return el("tr", { "data-gate": g, "data-pass": ok ? "true" : "false" }, el("th", { scope: "row" }, g), el("td", {}, what),
      el("td", {}, el("span", { class: ok ? "ok" : "bad" }, ok ? "passed" : "failed")));
  });
  body.append(sec("Language-model experiments", p(txt(B + "language_model.summary")),
    el("h4", {}, "SFT (fine-tuning on a scripted expert's traces)"),
    el("ul", {},
      el("li", {}, "Valid-submission rate: ", num(`${sft}.valid_submission_rate`, 1), ". The output format was learned (gate A ", L.sft.gate_a_passed ? "passed" : "failed", ")."),
      el("li", {}, "Gate B ", el("span", { class: L.sft.gate_b_passed ? "ok" : "bad" }, L.sft.gate_b_passed ? "passed" : "failed"), ": mean final reward ",
        num(`${sft}.greedy_mean_final_reward.mean`, 3), " (confidence interval ", num(`${sft}.greedy_mean_final_reward.ci_low`, 3), " to ",
        num(`${sft}.greedy_mean_final_reward.ci_high`, 3), "); the lower end had to be above ", num(`${sft}.gate_b_needed_above`, 3), "."),
      el("li", {}, txt(`${sft}.gate_c_statement`)),
      el("li", {}, txt(`${sft}.tool_calls_statement`))),
    el("h4", {}, "GVPO, arm A (a reinforcement-learning run that starts from the SFT model)"),
    p(num(`${gv}.seed_count`, 0), " seeds, ", num(`${gv}.steps_per_run`, 0), " steps each. Result: ", el("strong", {}, txt(`${gv}.verdict`)),
      ". Mean final reward ", num(`${gv}.mean_final_reward`, 3), "; paired difference from the SFT model ", num(`${gv}.paired_difference_vs_sft`, 3),
      " (confidence interval ", num(`${gv}.paired_ci_low`, 3), " to ", num(`${gv}.paired_ci_high`, 3), ")."),
    table(["Gate", "What it asks", "Outcome"], gateRows, "gates"),
    p(txt(`${gv}.arms_not_run`)),
    p("These experiments are not the source of any recommendation on this page.")));

  // QAOA
  const q = `${B}qaoa`;
  const qrows = D.benchmarks.qaoa.family_b_engine_p2.map((r, i) => el("tr", {}, el("th", { scope: "row" }, num(`${q}.family_b_engine_p2.${i}.qubits`, 0)),
    el("td", {}, num(`${q}.family_b_engine_p2.${i}.p_opt.mean`, 3)), el("td", {}, num(`${q}.family_b_engine_p2.${i}.p_uniform`, 5))));
  body.append(sec("QAOA scheduling benchmark", p(txt(`${q}.summary`)),
    table(["Qubits", "QAOA: chance of the best schedule in one run", "Random sampling: same chance"], qrows),
    p("On a log scale the QAOA chance changed by about ", num(`${q}.slope_log10_per_qubit.slope`, 2), " per added qubit (confidence interval ",
      num(`${q}.slope_log10_per_qubit.ci_low`, 2), " to ", num(`${q}.slope_log10_per_qubit.ci_high`, 2), "): ", txt(`${q}.slope_log10_per_qubit.verdict`),
      ". Instances tested: ", num(`${q}.instances`, 0), ".")));

  // hybrid QNN
  const n = `${B}qnn`;
  body.append(sec("Hybrid quantum density correction", p(txt(`${n}.summary`)),
    el("ul", {},
      el("li", {}, "Held-out storm: ", num(`${n}.may_2024_improvement`, 1, 100), "% against the ", num(`${n}.min_improvement_needed`, 0, 100), "% needed."),
      el("li", {}, "Leave-one-storm-out mean: ", num(`${n}.leave_one_storm_out_mean_improvement`, 1, 100), "%."),
      el("li", {}, "Parameters: ", num(`${n}.qnn_parameters`, 0), " in the quantum network, ", num(`${n}.mlp_parameters`, 0), " in the classical network of similar size."),
      el("li", {}, D.benchmarks.qnn.tool_enabled ? "The tool is enabled." : "The tool is disabled: it failed its gates."))));

  // scripted baselines and the real-index check
  const brow = D.benchmarks.scripted_baselines.map((b, i) => el("tr", {}, el("th", { scope: "row" }, txt(`${B}scripted_baselines.${i}.name`)),
    el("td", {}, num(`${B}scripted_baselines.${i}.mean_final_reward`, 3))));
  body.append(sec("Scripted baselines", p("Mean final reward on the held-out planning tasks."), table(["Policy", "Mean final reward"], brow)),
    sec("The real-index check", p(txt(`${B}real_index_finding.text`))),
    sec("Data and licences", p("The data sources and licence notices are listed at the foot of the page.")));
}

// ---- 2D / 3D switch ------------------------------------------------------------------------------------------------------
function setupViews() {
  const b2 = document.getElementById("view-2d"), b3 = document.getElementById("view-3d");
  const chartView = document.getElementById("chart-view"), globeView = document.getElementById("globe-view");
  const note = document.getElementById("globe-note");
  let globeReady = false;
  const show = (three) => {
    chartView.hidden = three; globeView.hidden = !three;
    b2.setAttribute("aria-pressed", three ? "false" : "true");
    b3.setAttribute("aria-pressed", three ? "true" : "false");
  };
  const fallback = () => {
    b3.disabled = true; b3.setAttribute("aria-disabled", "true");
    note.textContent = "This browser cannot draw the 3D globe, so only the 2D chart is shown.";
    note.hidden = false;
    show(false);
  };
  if (!window.HGGlobe || !window.HGGlobe.webglAvailable()) { fallback(); b2.addEventListener("click", () => show(false)); return; }
  b2.addEventListener("click", () => show(false));
  b3.addEventListener("click", () => {
    if (!globeReady) {
      try {
        globeReady = window.HGGlobe.init({ data: D, colors: COLORS, reentryColor: "#ff6b6b", el, num, txt, stressLabel });
      } catch (e) { fallback(); return; }
    }
    show(true);
    window.dispatchEvent(new Event("resize"));
  });
}

// ---- boot ----------------------------------------------------------------------------------------------------------------
function fail(msg) {
  document.body.dataset.errors = ((document.body.dataset.errors || "") + " " + msg).trim();
}
window.addEventListener("error", (e) => fail(e.message || "error"));
window.addEventListener("unhandledrejection", (e) => fail(String(e.reason)));

async function main() {
  const loaded = await Promise.all(FILES.map((f) => fetch(`data/${f}.json`).then((r) => {
    if (!r.ok) throw new Error(`could not load data/${f}.json`);
    return r.json();
  })));
  FILES.forEach((f, i) => { D[f] = loaded[i]; });
  for (const n of document.querySelectorAll("[data-text-key]")) n.textContent = get(n.getAttribute("data-text-key"));
  renderKp(); renderSpec(); renderCharts(); renderOutcomes(); renderPhysics(); renderDecision(); renderBriefing(); renderNotices(); renderHood(); setupViews();
  document.body.dataset.ready = "1";
}
main().catch((e) => fail(String(e.message || e)));
