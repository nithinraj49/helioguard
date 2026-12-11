"""Phase 8a session 3: the 3D globe (demo/assets/globe.js, three.js r128 vendored).

Written before the globe. The globe is a visual aid driven only by demo/data/decay.json. These tests read the numbers back
out of the live three.js scene (satellite positions and trail vertices) and compare them with the data file, check the
play/pause and 2D/3D controls, the labels, the no-network and no-console-error rules, and the no-WebGL fallback.
They skip if Playwright or a Chromium-family browser is missing.
"""
from __future__ import annotations

import re
import threading
import time
from functools import partial
from http.server import ThreadingHTTPServer

import pytest

from test_phase8_page import (DEMO, RECO, STRESS, _Log, _data, _find_browser, _fmt, _page_text, _resolve, ex, no_view_names, parse,
                              visible_text)

WEBGL_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--enable-webgl"]
NO_WEBGL_ARGS = ["--disable-3d-apis", "--disable-gpu"]
ACTIONS = ["raise_orbit", "safe_mode_edge_on", "hold"]


# --- static checks ---------------------------------------------------------------------------------------------------------
def test_globe_script_exists_and_uses_the_vendored_three():
    assert (DEMO / "assets" / "globe.js").is_file()
    html = _page_text("index.html")
    i_three, i_globe, i_app = (html.index(s) for s in ("vendor/three/three.min.js", "assets/globe.js", "assets/app.js"))
    assert i_three < i_globe < i_app, "three.js, then the globe, then the page script"


def test_globe_script_carries_no_data_values():
    js = _page_text("assets/globe.js")
    for token in ("85.1", "35.3", "31.8", "13.25", "217", "243", "166", "19.9", "242.7", "210"):
        assert token not in js, token


def test_globe_source_has_no_network_calls():
    js = _page_text("assets/globe.js")
    for token in ("fetch(", "XMLHttpRequest", "WebSocket", "sendBeacon", "importScripts", "TextureLoader", "ImageLoader", "FileLoader"):
        assert token not in js, token


# --- a live session ---------------------------------------------------------------------------------------------------------
class Session:
    def __init__(self, pw, browser_path, args):
        self.browser = pw.chromium.launch(executable_path=browser_path, headless=True, args=args)
        _Log.requests = []
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(_Log, directory=str(DEMO)))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.seen: list[str] = []
        self.errors: list[str] = []
        self.page = self.browser.new_page(viewport={"width": 1280, "height": 900})
        self.page.on("request", lambda r: self.seen.append(r.url))
        self.page.on("console", lambda m: self.errors.append(m.text) if m.type == "error" else None)
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.route(re.compile(r"^(?!http://127\.0\.0\.1)"), lambda route: route.abort())
        self.page.goto(f"http://127.0.0.1:{self.srv.server_address[1]}/index.html")
        self.page.wait_for_function("document.body.dataset.ready === '1' || !!document.body.dataset.errors", timeout=30000)

    def close(self):
        self.browser.close()
        self.srv.shutdown()

    def open_globe(self):
        self.page.click("#view-3d")
        self.page.wait_for_function("window.__hgGlobe && window.__hgGlobe.ready === true", timeout=30000)

    def set_hour(self, h: int):
        self.page.evaluate("h => { const s = document.getElementById('globe-hour'); s.value = h; s.dispatchEvent(new Event('input', {bubbles: true})); }", h)

    def scenario(self, name: str):
        self.page.check(f"input[name=globe-scen][value={name}]")

    def state(self) -> dict:
        return self.page.evaluate("window.__hgGlobe.state()")

    def dom(self):
        return parse(self.page.content())


@pytest.fixture(scope="module")
def pw():
    sync_api = pytest.importorskip("playwright.sync_api", reason="playwright is not installed")
    if _find_browser() is None:
        pytest.skip("no Chromium-family browser found")
    p = sync_api.sync_playwright().start()      # one Playwright per process: both browsers below share it
    yield p
    p.stop()


@pytest.fixture(scope="module")
def webgl(pw):
    s = Session(pw, _find_browser(), WEBGL_ARGS)
    if not s.page.evaluate("(() => { try { return !!document.createElement('canvas').getContext('webgl'); } catch (e) { return false; } })()"):
        s.close()
        pytest.skip("this browser has no WebGL (software rendering unavailable)")
    s.open_globe()
    yield s
    s.close()


@pytest.fixture(scope="module")
def nowebgl(pw):
    s = Session(pw, _find_browser(), NO_WEBGL_ARGS)
    yield s
    s.close()


# --- the globe is driven by decay.json -------------------------------------------------------------------------------------
@pytest.mark.parametrize("scen", ["calm", "storm"])
def test_satellite_altitudes_in_the_scene_equal_decay_json(webgl, scen):
    decay = _data()["decay"]["scenarios"][scen]["actions"]
    webgl.scenario(scen)
    for hour in (0, 1, 5, 12, 13, 14, 20, 31, 32, 35, 36, 47, 48):
        webgl.set_hour(hour)
        st = webgl.state()
        assert st["scenario"] == scen and st["hour"] == hour
        for a in ACTIONS:
            series, sat = decay[a], st["satellites"][a]
            if hour >= series["times_h"][-1] and series["reentered"]:
                assert sat["reentered"] is True and sat["visible"] is False, (scen, a, hour)
            else:
                assert sat["reentered"] is False and sat["visible"] is True, (scen, a, hour)
                assert sat["altitudeKm"] == pytest.approx(series["altitudes_km"][hour], abs=0.01), (scen, a, hour)


@pytest.mark.parametrize("scen", ["calm", "storm"])
def test_trail_vertices_in_the_scene_equal_decay_json(webgl, scen):
    decay = _data()["decay"]["scenarios"][scen]["actions"]
    st = webgl.state()
    sub = st["subdivisions"]
    for a in ACTIONS:
        series = decay[a]["altitudes_km"]
        radii = st["trails"][scen][a]["altitudeKm"]
        assert len(radii) == (len(series) - 1) * sub + 1, (scen, a)
        for i, v in enumerate(series):                      # the vertices at the sample times are exactly the data
            assert radii[i * sub] == pytest.approx(v, abs=0.01), (scen, a, i)


def test_trail_is_drawn_up_to_the_current_hour_only(webgl):
    webgl.scenario("calm")
    webgl.set_hour(10)
    st = webgl.state()
    assert st["trails"]["calm"]["raise_orbit"]["drawn"] == 10 * st["subdivisions"] + 1
    webgl.set_hour(0)
    assert webgl.state()["trails"]["calm"]["raise_orbit"]["drawn"] == 1


def test_globe_colours_match_the_2d_chart(webgl):
    dom = webgl.dom()
    chart_colours = {p.attrs["data-series"].split("/")[1]: p.attrs["stroke"].lower() for p in dom.walk() if p.tag == "path" and "data-series" in p.attrs}
    assert set(chart_colours) == set(ACTIONS)
    sats = webgl.state()["satellites"]
    for a in ACTIONS:
        assert sats[a]["color"].lower() == chart_colours[a], a
    swatches = [n for n in dom.walk() if n.tag == "span" and "data-globe-action" in n.attrs]
    assert {n.attrs["data-globe-action"] for n in swatches} == set(ACTIONS)
    for n in swatches:
        assert chart_colours[n.attrs["data-globe-action"]] in n.attrs.get("style", "").lower()


def test_globe_labels_come_from_the_data_and_match_the_chart(webgl):
    data = _data()
    labels = {a["id"]: a["label"] for a in data["scenario"]["actions"]}
    dom = webgl.dom()
    rows = {n.attrs["data-globe-action"]: n for n in dom.walk() if n.tag == "li" and "data-globe-action" in n.attrs}
    assert set(rows) == set(ACTIONS)
    for a in ACTIONS:
        assert labels[a] in rows[a].text()


def test_readouts_are_data_samples_and_equal_decay_json(webgl):
    data = _data()
    webgl.scenario("storm")
    for hour in (0, 7, 13, 20, 33, 40):
        webgl.set_hour(hour)
        dom = webgl.dom()
        box = next(n for n in dom.walk() if n.attrs.get("id") == "globe-readouts")
        keyed = [n for n in box.walk() if "data-key" in n.attrs]
        assert keyed
        for n in keyed:
            assert n.text().strip() == _fmt(_resolve(data, n.attrs["data-key"]), int(n.attrs["data-decimals"])), (hour, n.attrs["data-key"])
        hold = next(n for n in box.walk() if n.attrs.get("data-globe-action") == "hold")
        series = data["decay"]["scenarios"]["storm"]["actions"]["hold"]
        if hour >= series["times_h"][-1]:
            assert "re-entered" in hold.text().lower()
        else:
            assert "re-entered" not in hold.text().lower()
    hour_label = next(n for n in webgl.dom().walk() if n.attrs.get("id") == "globe-hour-label")
    assert [n for n in hour_label.walk() if "data-key" in n.attrs]


def test_stress_label_shows_on_the_stress_view_only(webgl):
    webgl.scenario("storm")
    assert webgl.page.is_visible("#globe-stress")
    assert STRESS in webgl.page.inner_text("#globe-stress").lower()
    webgl.scenario("calm")
    assert not webgl.page.is_visible("#globe-stress")


def test_altitude_exaggeration_is_labelled(webgl):
    assert webgl.page.is_visible("#globe-exaggeration")
    text = webgl.page.inner_text("#globe-exaggeration").lower()
    assert "exaggerated" in text and "not to scale" in text and "visual aid" in text
    assert webgl.state()["exaggeration"] > 1          # if it is exaggerated, the label must be there (it is)


def test_play_and_pause(webgl):
    webgl.scenario("calm")
    webgl.set_hour(0)
    assert webgl.page.get_attribute("#globe-play", "aria-pressed") == "false"
    webgl.page.click("#globe-play")
    assert webgl.page.get_attribute("#globe-play", "aria-pressed") == "true"
    webgl.page.wait_for_function("window.__hgGlobe.state().hour >= 3", timeout=10000)
    webgl.page.click("#globe-play")
    assert webgl.page.get_attribute("#globe-play", "aria-pressed") == "false"
    h1 = webgl.state()["hour"]
    time.sleep(1.0)
    assert webgl.state()["hour"] == h1, "pause must stop time"
    assert int(webgl.page.input_value("#globe-hour")) == h1


def test_switch_between_2d_and_3d_keeps_the_chart_working(webgl):
    page = webgl.page
    page.click("#view-2d")
    assert page.is_visible("#chart-view") and not page.is_visible("#globe-view")
    assert page.get_attribute("#view-2d", "aria-pressed") == "true" and page.get_attribute("#view-3d", "aria-pressed") == "false"
    assert page.locator("#chart-view svg path[data-series]").count() == 6
    page.click("#view-3d")
    assert page.is_visible("#globe-view") and not page.is_visible("#chart-view")
    page.click("#view-2d")
    dom = webgl.dom()
    data = _data()
    for p in (n for n in dom.walk() if n.tag == "path" and "data-series" in n.attrs):
        scen, action = p.attrs["data-series"].split("/")
        assert int(p.attrs["data-n"]) == len(data["decay"]["scenarios"][scen]["actions"][action]["altitudes_km"])
    page.click("#view-3d")   # leave it on the globe for the later tests


def test_legend_stays_visible_in_both_views(webgl):
    assert webgl.page.is_visible("#legend")
    webgl.page.click("#view-2d")
    assert webgl.page.is_visible("#legend")
    webgl.page.click("#view-3d")


def test_keyboard_can_operate_the_controls(webgl):
    page = webgl.page
    page.focus("#globe-hour")
    page.keyboard.press("Home")
    page.keyboard.press("ArrowRight")
    assert webgl.state()["hour"] == 1
    page.focus("#globe-play")
    page.keyboard.press("Space")
    assert page.get_attribute("#globe-play", "aria-pressed") == "true"
    page.keyboard.press("Space")
    assert page.get_attribute("#globe-play", "aria-pressed") == "false"


def test_globe_page_text_passes_the_claims_lint_and_has_no_stray_numbers(webgl):
    dom = webgl.dom()
    text = visible_text(dom)
    assert ex.lint_text(text, main=True) == []
    assert RECO in text.lower()
    root = parse(webgl.page.content())
    for n in list(root.walk()):
        if any(k in n.attrs for k in ("data-key", "data-text-key")) or "axis" in n.attrs.get("class", "").split():
            n.children, n.text_parts = [], []
    left = no_view_names(visible_text(root))
    assert not re.search(r"\d", left), re.findall(r".{0,25}\d.{0,25}", left)[:5]


def test_no_network_requests_and_no_console_errors_with_the_globe(webgl):
    assert [u for u in webgl.seen if not u.startswith("http://127.0.0.1")] == []
    assert webgl.errors == [], webgl.errors
    for path, code in _Log.requests:
        assert code == 200 or path.startswith("/favicon"), (path, code)
    fetched = {p.split("?")[0] for p, _ in _Log.requests}
    assert "/vendor/three/three.min.js" in fetched and "/assets/globe.js" in fetched
    assert not any(p.startswith("/data/") and p[6:-5] not in ("scenario", "decay", "feasibility", "decision", "kp_feb2022", "briefing", "benchmarks") for p in fetched)


# --- no WebGL: the page still works, with a one-line note ------------------------------------------------------------------
def test_without_webgl_the_chart_works_and_a_note_explains(nowebgl):
    page = nowebgl.page
    assert page.evaluate("document.body.dataset.ready") == "1"
    assert page.is_visible("#chart-view") and page.locator("#chart-view svg path[data-series]").count() == 6
    assert page.is_visible("#globe-note")
    note = page.inner_text("#globe-note")
    assert "\n" not in note.strip() and "2D chart" in note and "3D" in note
    assert page.is_disabled("#view-3d") or page.get_attribute("#view-3d", "aria-disabled") == "true"
    assert not page.is_visible("#globe-view")


def test_without_webgl_clicking_the_3d_switch_changes_nothing_and_logs_nothing(nowebgl):
    page = nowebgl.page
    page.click("#view-3d", force=True)
    assert page.is_visible("#chart-view") and not page.is_visible("#globe-view")
    assert page.evaluate("typeof window.__hgGlobe === 'undefined' || window.__hgGlobe.ready !== true")
    assert nowebgl.errors == [], nowebgl.errors
    assert [u for u in nowebgl.seen if not u.startswith("http://127.0.0.1")] == []


def test_without_webgl_numbers_and_text_still_equal_the_data(nowebgl):
    data = _data()
    dom = nowebgl.dom()
    keyed = [n for n in dom.walk() if "data-key" in n.attrs and "data-decimals" in n.attrs]
    assert len(keyed) >= 60
    for n in keyed:
        assert n.text().strip() == _fmt(_resolve(data, n.attrs["data-key"]) * float(n.attrs.get("data-scale", "1")), int(n.attrs["data-decimals"]))
    assert ex.lint_text(visible_text(dom), main=True) == []
