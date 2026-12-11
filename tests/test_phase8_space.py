"""Phase 8a session 5: final audit of the Hugging Face Space package (space/), built by scripts/build_space.py.

Nothing here changes a number: it checks that the folder that would be uploaded is a faithful copy of demo/, is safe to publish, makes no
network requests, and that every link in it points to the repository (read from git origin), LICENSE or THIRD_PARTY.md.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from test_phase8_globe import Session, WEBGL_ARGS, pw  # noqa: F401  (pw is a fixture)
from test_phase8_page import DEMO, ROOT, _find_browser, ex, parse, visible_text

sys.path.insert(0, str(ROOT / "scripts"))
import build_space as bs  # noqa: E402

SPACE = ROOT / "space"
TEXT_SUFFIXES = {".html", ".js", ".css", ".json", ".md", ".txt"}
VENDOR_PREFIX = "vendor/"


def _files() -> list[Path]:
    return sorted(p for p in SPACE.rglob("*") if p.is_file())


def _rel(p: Path) -> str:
    return p.relative_to(SPACE).as_posix()


def _text(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore")


def _own_text_files() -> list[Path]:
    """The Space's own text files (the vendored libraries are third-party code, checked separately)."""
    return [p for p in _files() if p.suffix in TEXT_SUFFIXES and not _rel(p).startswith(VENDOR_PREFIX)]


# --- the package is a faithful copy ----------------------------------------------------------------------------------------
def test_space_exists_and_is_what_a_fresh_build_gives():
    assert SPACE.is_dir(), "run: python scripts/build_space.py"
    assert bs.check(ROOT) == []


def test_space_has_exactly_the_expected_top_level():
    names = {p.name for p in SPACE.iterdir()}
    assert names == {"index.html", "assets", "data", "vendor", "README.md"}


def test_data_files_are_byte_identical_to_demo_data():
    for p in (DEMO / "data").glob("*.json"):
        assert (SPACE / "data" / p.name).read_bytes() == p.read_bytes(), p.name
    assert sorted(q.name for q in (SPACE / "data").iterdir()) == sorted(p.name for p in (DEMO / "data").iterdir())


def test_readme_has_the_hugging_face_front_matter():
    t = (SPACE / "README.md").read_text(encoding="utf-8")
    m = re.match(r"---\n(.*?)\n---\n", t, re.S)
    assert m, "front matter missing"
    fm = dict(line.split(": ", 1) for line in m.group(1).splitlines())
    assert fm["title"] == "HelioGuard storm replay" and fm["sdk"] == "static" and fm["app_file"] == "index.html" and fm["license"] == "apache-2.0"
    assert (SPACE / fm["app_file"]).is_file()


def _front_matter() -> dict[str, str]:
    t = (SPACE / "README.md").read_text(encoding="utf-8")
    m = re.match(r"---\n(.*?)\n---\n", t, re.S)
    assert m, "front matter missing"
    return dict(line.split(": ", 1) for line in m.group(1).splitlines())


def test_front_matter_short_description_is_at_most_sixty_characters():
    """Hugging Face rejects a longer one: 'short_description length must be less than or equal to 60 characters long'."""
    fm = _front_matter()
    assert fm["short_description"] == "Illustrative storm replay of orbit decay and the physics"
    assert 0 < len(fm["short_description"]) <= 60, len(fm["short_description"])
    assert 0 < len(bs.SHORT_DESCRIPTION) <= 60


def test_front_matter_fields_fit_hugging_face_limits():
    """Limits as far as I know them (checked against the Spaces configuration reference when this was written, not by an upload)."""
    fm = _front_matter()
    assert set(fm) <= {"title", "emoji", "colorFrom", "colorTo", "sdk", "app_file", "license", "pinned", "short_description"}, set(fm)
    assert {"title", "sdk", "app_file", "license"} <= set(fm)
    assert 0 < len(fm["title"]) <= 48, "keep the title short (the Hub shows it as a heading)"
    assert fm["sdk"] in {"gradio", "streamlit", "docker", "static"} and fm["sdk"] == "static"
    assert fm["license"] in {"apache-2.0", "mit", "cc-by-4.0", "cc-by-nc-4.0", "openrail", "other"} and fm["license"] == "apache-2.0"
    assert fm["app_file"] == "index.html" and (SPACE / fm["app_file"]).is_file()
    allowed_colours = {"red", "yellow", "green", "blue", "indigo", "purple", "pink", "gray"}
    assert fm["colorFrom"] in allowed_colours and fm["colorTo"] in allowed_colours
    assert fm["pinned"] in {"true", "false"}
    assert len(fm["emoji"]) <= 2 and not fm["emoji"].isascii()            # one emoji (two code units at most)
    for v in fm.values():
        assert "\n" not in v and v == v.strip() and ": " not in v.replace("title: ", ""), v      # plain one-line scalars, no YAML surprises


def test_readme_carries_the_required_notices_and_wording():
    t = " ".join((SPACE / "README.md").read_text(encoding="utf-8").split())
    sc = json.loads((SPACE / "data" / "scenario.json").read_text(encoding="utf-8"))
    for k in ("nrlmsis", "space_track", "kp_credit", "licence"):
        assert " ".join(sc["notices"][k].split()) in t, k
    low = t.lower()
    assert "recommendation only; a person decides" in low
    assert "illustrative" in low and ex.STRESS_LABEL in low
    assert " ".join(sc["labels"]["replay_statement"].split()) in t


# --- size, secrets, paths, orbital data ---------------------------------------------------------------------------------------
def test_no_file_over_five_megabytes():
    for p in _files():
        assert p.stat().st_size <= 5 * 1024 * 1024, (_rel(p), p.stat().st_size)


def test_no_hidden_files_credentials_or_weights():
    for p in _files():
        r = _rel(p)
        assert not any(part.startswith(".") for part in r.split("/")), r
        assert not re.search(r"(^|/)\.env|\.pem$|\.key$|\.pt$|\.pth$|\.bin$|\.ckpt$|\.safetensors$|\.jsonl$|\.csv$|\.3le$|\.tle$", r), r
    pats = [r"hf_[A-Za-z0-9]{20,}", r"ghp_[A-Za-z0-9]{20,}", r"github_pat_[A-Za-z0-9_]{20,}", r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
            r"(?i)\b(password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)\b\s*[:=]\s*[\"']?[A-Za-z0-9/+_.-]{6,}",
            r"(?i)SPACETRACK_(USER|PASS)", r"(?i)identity=[^&\s]+&password="]
    for p in _files():
        if p.suffix in {".woff2"}:
            continue
        text = _text(p)
        for pat in pats:
            assert not re.search(pat, text), (_rel(p), pat)


def test_no_windows_paths_or_user_names():
    repo = bs.origin_url(ROOT)             # the public repository URL carries the owner's handle on purpose
    for p in _files():
        if p.suffix == ".woff2":
            continue
        text = _text(p).replace(repo, "<repo>")
        for pat in (r"[A-Za-z]:\\\\", r"[A-Za-z]:\\[A-Za-z]", r"(?i)c:/users", r"/Users/\w", r"/home/\w", r"(?i)periasamy", r"(?i)accenture",
                    r"(?i)nithinraj", r"(?i)\bnithin2999\b", r"(?i)@gmail\.com", r"(?i)AppData"):
            m = re.search(pat, text)
            assert not m, (_rel(p), pat, text[max(0, m.start() - 30): m.end() + 30])


def test_no_tle_lines_or_norad_ids():
    for p in _files():
        if p.suffix == ".woff2":
            continue
        text = _text(p)
        assert not re.search(r"(?m)^1 \d{5}[A-Z]? +\d{5}[A-Z]* ", text), _rel(p)
        assert not re.search(r"(?m)^2 \d{5} +[\d.]+ +[\d.]+ ", text), _rel(p)
        for pat in (r"(?i)\bNORAD\b", r"(?i)\bnorad_cat_id\b", r"(?i)\bcatnr\b", r"STARLINK-\d", r"\b(51461|99001|99002)\b", r"(?i)\bspace-track\.org\b"):
            m = re.search(pat, text)
            if m:
                raise AssertionError((_rel(p), pat, text[max(0, m.start() - 30): m.end() + 30]))


# --- licences and third-party notices ----------------------------------------------------------------------------------------
def test_every_vendored_file_has_its_licence_file():
    vendor = SPACE / "vendor"
    dirs = {p.parent for p in vendor.rglob("*") if p.is_file()}
    assert dirs
    for d in dirs:
        names = {p.name for p in d.iterdir()}
        assert names & {"LICENSE.txt", "OFL.txt", "LICENSE", "LICENSE.md"}, (d.relative_to(SPACE).as_posix(), sorted(names))
    assert "MIT" in (vendor / "three" / "LICENSE.txt").read_text(encoding="utf-8")
    assert "SIL Open Font License" in (vendor / "fonts" / "OFL.txt").read_text(encoding="utf-8")
    three = (vendor / "three" / "three.min.js").read_text(encoding="utf-8", errors="ignore")
    assert "REVISION" in three and '"128"' in three, "the vendored three.js must be r128"


def test_third_party_covers_three_js_and_barlow():
    tp = (ROOT / "THIRD_PARTY.md").read_text(encoding="utf-8")
    assert "three.js" in tp and "r128" in tp and "MIT" in tp
    assert "Barlow Condensed" in tp and "SIL Open Font License" in tp
    assert "demo/vendor" in tp
    for p in (SPACE / "vendor").rglob("*"):
        if p.suffix == ".woff2":
            assert "Barlow Condensed" in tp and "latin" in tp.lower()


def test_licence_and_third_party_exist_in_the_repository_the_space_links_to():
    assert (ROOT / "LICENSE").is_file() and (ROOT / "THIRD_PARTY.md").is_file()
    assert "Apache License" in (ROOT / "LICENSE").read_text(encoding="utf-8")


# --- claims lint over every text -----------------------------------------------------------------------------------------------
def _strings(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k in ("source", "origin", "detail") or str(k).endswith("_source"):
                continue
            yield from _strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from _strings(v)
    elif isinstance(o, str):
        yield o


def test_claims_lint_passes_on_all_space_text():
    problems = []
    html = parse((SPACE / "index.html").read_text(encoding="utf-8"))
    problems += ex.lint_text(visible_text(html), main=True)
    readme = (SPACE / "README.md").read_text(encoding="utf-8").split("---", 2)[2]
    problems += ex.lint_text(readme, main=True)
    for p in (SPACE / "assets").glob("*.js"):
        problems += [f"{p.name}: {x}" for x in ex.lint_text(_text(p), main=False)]
    for name in ex.FILES:
        if name == "provenance":
            continue
        data = json.loads((SPACE / "data" / f"{name}.json").read_text(encoding="utf-8"))
        for s in _strings(data):
            problems += [f"{name}.json: {x}" for x in ex.lint_text(s, main=name in ex.MAIN_FILES)]
    assert problems == []


# --- links ---------------------------------------------------------------------------------------------------------------------
def test_every_link_points_to_the_repository_licence_or_third_party_notices(capsys):
    links, bad = bs.check_links(SPACE, ROOT)
    repo = bs.origin_url(ROOT)
    with capsys.disabled():
        print(f"\nrepository (git origin): {repo}")
        for u, where in sorted(links.items()):
            print(f"  link: {u}   <- {', '.join(sorted(set(where)))}")
    assert re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+", repo)
    assert links, "expected at least the footer links"
    assert bad == [], bad
    assert {repo, repo + "/blob/main/LICENSE", repo + "/blob/main/THIRD_PARTY.md"} <= set(links)


# --- the served Space: no network, no console errors, rendered links ---------------------------------------------------------
@pytest.fixture(scope="module")
def served(pw):
    """Serve space/ itself (not demo/) and drive it through the whole page: both views, play, the hood, the copy button."""
    import threading
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    class Quiet(SimpleHTTPRequestHandler):
        requests: list = []

        def log_message(self, *a):
            pass

        def send_response(self, code, message=None):
            type(self).requests.append((self.path, code))
            super().send_response(code, message)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(SPACE)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    browser = pw.chromium.launch(executable_path=_find_browser(), headless=True, args=WEBGL_ARGS)
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    seen, errors = [], []
    page.on("request", lambda r: seen.append(r.url))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.route(re.compile(r"^(?!http://127\.0\.0\.1)"), lambda route: route.abort())
    page.goto(f"http://127.0.0.1:{srv.server_address[1]}/index.html")
    page.wait_for_function("document.body.dataset.ready === '1' || !!document.body.dataset.errors", timeout=30000)
    yield {"page": page, "seen": seen, "errors": errors, "requests": Quiet.requests}
    browser.close()
    srv.shutdown()


def test_served_space_renders_and_exercises_every_control_without_errors(served):
    page = served["page"]
    assert page.evaluate("document.body.dataset.ready") == "1" and not page.evaluate("document.body.dataset.errors")
    page.click("#hood > summary")
    page.click("#view-3d")
    page.wait_for_function("window.__hgGlobe && window.__hgGlobe.ready === true", timeout=30000)
    page.check("input[name=globe-scen][value=storm]")
    page.click("#globe-play")
    page.wait_for_function("window.__hgGlobe.state().hour >= 2", timeout=10000)
    page.click("#globe-play")
    page.click("#view-2d")
    page.click("#copy-briefing")
    page.wait_for_timeout(400)
    assert served["errors"] == [], served["errors"]


def test_served_space_makes_no_network_requests_beyond_its_own_files(served):
    assert [u for u in served["seen"] if not u.startswith("http://127.0.0.1")] == []
    for path, code in served["requests"]:
        p = path.split("?")[0]
        assert p == "/" or p.startswith(("/index.html", "/assets/", "/data/", "/vendor/", "/favicon")), path
        assert code == 200 or p.startswith("/favicon"), (path, code)
    fetched = {p.split("?")[0] for p, _ in served["requests"]}
    assert "/vendor/three/three.min.js" in fetched and "/data/benchmarks.json" in fetched


def test_rendered_links_are_only_repository_licence_or_third_party(served, capsys):
    repo = bs.origin_url(ROOT)
    allowed = {repo, repo + "/blob/main/LICENSE", repo + "/blob/main/THIRD_PARTY.md"}
    hrefs = served["page"].eval_on_selector_all("a[href]", "els => els.map(e => e.getAttribute('href')).filter(h => !h.startsWith('#'))")
    with capsys.disabled():
        print("\nrendered <a href> links:")
        for h in hrefs:
            print("  " + h)
    assert hrefs and set(hrefs) <= allowed, set(hrefs) - allowed
    rels = served["page"].eval_on_selector_all("a[href]", "els => els.filter(e => !e.getAttribute('href').startsWith('#')).map(e => e.rel)")
    assert all("noopener" in r for r in rels)
