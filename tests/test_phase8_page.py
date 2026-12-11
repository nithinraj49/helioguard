"""Phase 8a session 2: the static page (demo/index.html) reads only demo/data/*.json.

Written before the page. The DOM checks load the page in a headless Chromium-family browser (Edge or Chrome, driven by Playwright; no browser download is needed) served from a
local HTTP server, then parse the serialized DOM. They skip if Playwright or a browser is missing (HELIOGUARD_BROWSER sets the path).
Nothing here touches physics: it checks that what the page shows is what the data files hold.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from functools import partial
from html.parser import HTMLParser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
sys.path.insert(0, str(ROOT / "scripts"))
import phase8_export as ex  # noqa: E402

RECO = "recommendation only; a person decides"
STRESS = "illustrative multiplier, not the measured storm"
DATA_FILES = ("scenario", "decay", "feasibility", "decision", "kp_feb2022", "briefing", "benchmarks")


def _data() -> dict:
    return {n: json.loads((DEMO / "data" / f"{n}.json").read_text(encoding="utf-8")) for n in DATA_FILES}


def _resolve(data: dict, key: str):
    """'decay:scenarios.storm.actions.hold.reentry_hour' -> the value (list indexes are plain integers)."""
    file, _, path = key.partition(":")
    cur = data[file]
    for part in path.split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def _fmt(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


# --- a tiny DOM tree from the serialized page ------------------------------------------------------------------------------
class Node:
    def __init__(self, tag: str, attrs: dict, parent: "Node | None"):
        self.tag, self.attrs, self.parent, self.children, self.text_parts = tag, attrs, parent, [], []

    def text(self) -> str:
        out = []
        for part in self.text_parts:
            out.append(part if isinstance(part, str) else part.text())
        return "".join(out)

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()

    def ancestors(self):
        n = self.parent
        while n is not None:
            yield n
            n = n.parent


VOID = {"meta", "link", "br", "img", "input", "hr", "col", "source", "path_void"}


class _Builder(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("#root", {}, None)
        self.cur = self.root

    def handle_starttag(self, tag, attrs):
        n = Node(tag, dict(attrs), self.cur)
        self.cur.children.append(n)
        self.cur.text_parts.append(n)
        if tag not in VOID:
            self.cur = n

    def handle_startendtag(self, tag, attrs):
        n = Node(tag, dict(attrs), self.cur)
        self.cur.children.append(n)
        self.cur.text_parts.append(n)

    def handle_endtag(self, tag):
        n = self.cur
        while n is not self.root and n.tag != tag:
            n = n.parent
        if n is not self.root:
            self.cur = n.parent

    def handle_data(self, data):
        self.cur.text_parts.append(data)


def parse(html: str) -> Node:
    b = _Builder()
    b.feed(html)
    return b.root


def no_view_names(text: str) -> str:
    """The only digits allowed outside the data are the view names '2D' and '3D'."""
    return re.sub(r"\b[23]D\b", "", text)


def visible_text(root: Node, include_hood: bool = False) -> str:
    """Text a reader sees: no script, style, or title; the <pre> briefing counts. The collapsed "Under the hood" section (where stack
    words are allowed) is left out unless asked for, so the main-page checks apply to everything else."""
    skip = {"script", "style", "title", "head"}
    out: list[str] = []

    def rec(n: Node) -> None:
        if n.tag in skip or (not include_hood and n.attrs.get("id") == "hood"):
            return
        for part in n.text_parts:
            if isinstance(part, str):
                out.append(part)
            else:
                rec(part)
        if n.tag in {"p", "div", "li", "h1", "h2", "h3", "tr", "section", "pre", "details", "summary", "header", "footer"}:
            out.append("\n")

    rec(root)
    return re.sub(r"[ \t]+", " ", "".join(out))


# --- static checks (no browser needed) -------------------------------------------------------------------------------------
PAGE_FILES = ["index.html", "assets/style.css", "assets/app.js", "assets/globe.js"]


def _page_text(rel: str) -> str:
    return (DEMO / rel).read_text(encoding="utf-8")


def test_page_files_exist():
    for rel in PAGE_FILES:
        assert (DEMO / rel).is_file(), rel


@pytest.mark.parametrize("rel", PAGE_FILES)
def test_no_external_urls_in_page_source(rel):
    """No CDN, no web fonts, no remote scripts. The only allowed 'http' text is the SVG namespace identifier."""
    text = _page_text(rel)
    found = [u for u in re.findall(r"""(?:https?:)?//[^\s"'<>)]+""", text) if u != "http://www.w3.org/2000/svg"]
    # '//' also appears in JS comments; only protocol-bearing or protocol-relative urls with a dot-host count
    found = [u for u in found if re.match(r"(https?:)?//[A-Za-z0-9-]+\.[A-Za-z]{2,}", u)]
    assert not found, found


def test_vendored_assets_present_and_licensed():
    three = DEMO / "vendor" / "three" / "three.min.js"
    assert three.is_file() and (DEMO / "vendor" / "three" / "LICENSE.txt").is_file()
    assert re.search(r'REVISION\s*[:=]\s*"128"|="128"', three.read_text(encoding="utf-8", errors="ignore")), "three.js must be r128"
    fonts = sorted((DEMO / "vendor" / "fonts").glob("barlow-condensed-*.woff2"))
    assert len(fonts) >= 2 and (DEMO / "vendor" / "fonts" / "OFL.txt").is_file()
    css = _page_text("assets/style.css")
    for f in re.findall(r"url\(([^)]+)\)", css):
        f = f.strip("'\"")
        assert not f.startswith(("http", "//")), f
        assert (DEMO / "assets" / f).resolve().is_file(), f


def test_third_party_lists_vendored_files():
    tp = (ROOT / "THIRD_PARTY.md").read_text(encoding="utf-8")
    assert "three.js" in tp and "r128" in tp and "Barlow Condensed" in tp


def test_static_html_has_no_hand_typed_numbers():
    """Every number on the page comes from the data files, so the static HTML itself has no digits in visible text."""
    root = parse(_page_text("index.html"))
    text = no_view_names(visible_text(root))
    assert not re.search(r"\d", text), re.findall(r".{0,20}\d.{0,20}", text)[:5]


def test_static_html_claims_lint():
    root = parse(_page_text("index.html"))
    assert ex.lint_text(visible_text(root), main=True) == []


def test_js_does_not_hardcode_data_values():
    """The script formats and draws; it must not carry the numbers (a typed 85.1 or 35.3 would be a hand-typed result)."""
    js = _page_text("assets/app.js")
    for token in ("85.1", "35.3", "31.8", "13.2", "217", "243", "166", "19.9"):
        assert token not in js, token


# --- browser checks --------------------------------------------------------------------------------------------------------
def _find_browser() -> str | None:
    env = os.environ.get("HELIOGUARD_BROWSER")
    if env and Path(env).is_file():
        return env
    for name in ("msedge", "chrome", "chromium", "google-chrome"):
        p = shutil.which(name)
        if p:
            return p
    for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe", "/usr/bin/chromium", "/usr/bin/google-chrome"):
        if Path(p).is_file():
            return p
    return None


class _Log(SimpleHTTPRequestHandler):
    requests: list[tuple[str, int]] = []

    def log_message(self, fmt, *args):  # noqa: D401
        pass

    def send_response(self, code, message=None):
        type(self).requests.append((self.path, code))
        super().send_response(code, message)


@pytest.fixture(scope="module")
def browser_run():
    sync_api = pytest.importorskip("playwright.sync_api", reason="playwright is not installed (pip install playwright)")
    browser_path = _find_browser()
    if browser_path is None:
        pytest.skip("no Chromium-family browser found (set HELIOGUARD_BROWSER)")
    _Log.requests = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(_Log, directory=str(DEMO)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    seen: list[str] = []
    console_errors: list[str] = []
    try:
        with sync_api.sync_playwright() as p:
            browser = p.chromium.launch(executable_path=browser_path, headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.on("request", lambda r: seen.append(r.url))
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: console_errors.append(str(e)))
            page.route(re.compile(r"^(?!http://127\.0\.0\.1)"), lambda route: route.abort())   # nothing leaves the machine
            page.goto(f"http://127.0.0.1:{port}/index.html")
            page.wait_for_function("document.body.dataset.ready === '1' || !!document.body.dataset.errors", timeout=30000)
            html = page.content()
            browser.close()
    finally:
        srv.shutdown()
    return {"dom": parse(html), "html": html, "seen": seen, "console_errors": console_errors, "requests": list(_Log.requests)}


def test_page_finished_rendering_without_script_errors(browser_run):
    body = next(n for n in browser_run["dom"].walk() if n.tag == "body")
    assert body.attrs.get("data-ready") == "1", "page did not finish rendering"
    assert body.attrs.get("data-errors", "") == "", body.attrs.get("data-errors")


def test_every_data_key_number_equals_the_data(browser_run):
    data = _data()
    keyed = [n for n in browser_run["dom"].walk() if "data-key" in n.attrs and "data-decimals" in n.attrs]
    assert len(keyed) >= 60, len(keyed)
    for n in keyed:
        value = _resolve(data, n.attrs["data-key"])
        assert n.text().strip() == _fmt(value * float(n.attrs.get("data-scale", "1")), int(n.attrs["data-decimals"])), (n.attrs["data-key"], n.text(), value)


def test_every_text_key_equals_the_json_string(browser_run):
    data = _data()
    keyed = [n for n in browser_run["dom"].walk() if "data-text-key" in n.attrs]
    assert len(keyed) >= 8
    for n in keyed:
        assert " ".join(n.text().split()) == " ".join(_resolve(data, n.attrs["data-text-key"]).split()), n.attrs["data-text-key"]


def test_no_number_on_the_page_that_is_not_from_the_data(browser_run):
    """Strip every element that is keyed to the data (or is a chart axis label), and no digit may remain."""
    root = parse(browser_run["html"])      # a private copy: this test edits the tree
    for n in list(root.walk()):
        if any(k in n.attrs for k in ("data-key", "data-text-key")) or "axis" in n.attrs.get("class", "").split():
            n.text_parts = [p for p in n.text_parts if not isinstance(p, str)]
            n.children = []
            n.text_parts = []
    text = no_view_names(visible_text(root))
    assert not re.search(r"\d", text), re.findall(r".{0,25}\d.{0,25}", text)[:5]


def test_stress_label_and_illustrative_marks(browser_run):
    text = visible_text(browser_run["dom"]).lower()
    assert STRESS in text
    assert "illustrative" in text
    data = _data()
    # the multiplier is always shown next to the stress label
    stress_nodes = [n for n in browser_run["dom"].walk() if "data-stress" in n.attrs]
    assert stress_nodes and all(STRESS in n.text().lower() for n in stress_nodes)
    assert data["scenario"]["storm"]["density_multiplier"] == 1.5


def test_every_decision_text_says_recommendation_only(browser_run):
    root = browser_run["dom"]
    blocks = [n for n in root.walk() if "decision-text" in n.attrs.get("class", "").split()]
    assert len(blocks) >= 3
    for b in blocks:
        assert RECO in b.text().lower(), b.text()[:80]
    top = next(n for n in root.walk() if n.tag == "header")
    assert RECO in top.text().lower()


def test_decision_ranking_matches_data(browser_run):
    data = _data()
    rows = [n for n in browser_run["dom"].walk() if "data-rank" in n.attrs]
    assert [r.attrs["data-action"] for r in sorted(rows, key=lambda r: int(r.attrs["data-rank"]))] == [x["action"] for x in data["decision"]["ranking"]]
    rec = next(n for n in browser_run["dom"].walk() if "data-recommended" in n.attrs)
    assert rec.attrs["data-recommended"] == data["decision"]["recommended_action"]


def test_chart_series_have_one_point_per_data_sample(browser_run):
    data = _data()
    paths = [n for n in browser_run["dom"].walk() if n.tag == "path" and "data-series" in n.attrs]
    assert len(paths) == 6   # calm and storm, three actions
    for p in paths:
        scen, action = p.attrs["data-series"].split("/")
        series = data["decay"]["scenarios"][scen]["actions"][action]["altitudes_km"]
        commands = re.findall(r"[ML]", p.attrs["d"])
        assert len(commands) == len(series), p.attrs["data-series"]
        assert int(p.attrs["data-n"]) == len(series)


def test_chart_y_positions_follow_the_data(browser_run):
    """Each path's last point y must map back to the series' last altitude through the chart's own declared scale."""
    data = _data()
    svgs = {n.attrs["data-scenario"]: n for n in browser_run["dom"].walk() if n.tag == "svg" and "data-scenario" in n.attrs}
    assert set(svgs) == {"calm", "storm"}
    for scen, svg in svgs.items():
        y0, y1 = float(svg.attrs["data-y-min"]), float(svg.attrs["data-y-max"])
        top, bottom = float(svg.attrs["data-plot-top"]), float(svg.attrs["data-plot-bottom"])
        for p in (n for n in svg.walk() if n.tag == "path" and "data-series" in n.attrs):
            action = p.attrs["data-series"].split("/")[1]
            series = data["decay"]["scenarios"][scen]["actions"][action]["altitudes_km"]
            pts = re.findall(r"[ML]\s*([-\d.]+)[ ,]([-\d.]+)", p.attrs["d"])
            for i in (0, len(series) // 2, len(series) - 1):
                y = float(pts[i][1])
                alt = y0 + (bottom - y) / (bottom - top) * (y1 - y0)
                assert alt == pytest.approx(series[i], abs=0.2), (scen, action, i)


def test_notices_are_shown(browser_run):
    text = " ".join(visible_text(browser_run["dom"]).split())
    for k in ("nrlmsis", "space_track", "kp_credit", "licence"):
        assert " ".join(_data()["scenario"]["notices"][k].split()) in text, k


def test_briefing_text_is_exactly_the_exported_copy_text(browser_run):
    pre = next(n for n in browser_run["dom"].walk() if n.tag == "pre" and n.attrs.get("id") == "briefing-text")
    assert pre.text() == _data()["briefing"]["copy_text"]
    assert any(n.tag == "button" and n.attrs.get("id") == "copy-briefing" for n in browser_run["dom"].walk())


def test_page_text_claims_lint_in_the_browser(browser_run):
    text = visible_text(browser_run["dom"])
    assert ex.lint_text(text, main=True) == []


def test_page_makes_no_network_requests_beyond_local_files(browser_run):
    # 1) everything the local server was asked for is a file of the demo folder or one of the data files, and all succeeded
    allowed_prefix = ("/index.html", "/assets/", "/data/", "/vendor/", "/favicon")
    for path, code in browser_run["requests"]:
        p = path.split("?")[0]
        assert p == "/" or p.startswith(allowed_prefix), path
        if not p.startswith("/favicon"):
            assert code == 200, (path, code)
    fetched = {p.split("?")[0] for p, _ in browser_run["requests"]}
    for n in DATA_FILES:
        assert f"/data/{n}.json" in fetched, n
    assert not any(p.startswith("/data/") and p[6:-5] not in DATA_FILES for p in fetched), fetched
    # 2) every request the browser itself made was to the local server (an external one would have been aborted, but is still listed)
    outside = [u for u in browser_run["seen"] if not u.startswith("http://127.0.0.1")]
    assert not outside, outside
    assert not browser_run["console_errors"], browser_run["console_errors"]
