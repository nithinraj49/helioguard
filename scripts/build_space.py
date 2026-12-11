"""Build the static Hugging Face Space folder (space/) from demo/. Nothing is uploaded; this only copies files.

    python scripts/build_space.py            # rebuild space/ from demo/
    python scripts/build_space.py --check    # exit 1 if space/ is not what a fresh build would give
    python scripts/build_space.py --links    # print every link the Space contains and check each one against the repository

space/ gets: index.html, assets/, data/, vendor/ (with the licence files of the vendored libraries) and a README.md with the Hugging
Face front matter. It adds no number, no physics and no result: the data files are copied byte for byte.
HelioGuard recommends; a person decides. Everything on the page is illustrative.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import phase8_export as ex  # noqa: E402  (the claims lint and the notice texts live there)

COPY = ("index.html", "assets", "data", "vendor")
TITLE = "HelioGuard storm replay"
SHORT_DESCRIPTION = "Illustrative storm replay of orbit decay and the physics"   # Hugging Face allows at most 60 characters
assert len(SHORT_DESCRIPTION) <= 60


def _scenario(root: Path) -> dict:
    return json.loads((root / "demo" / "data" / "scenario.json").read_text(encoding="utf-8"))


def readme_text(root: Path = ROOT) -> str:
    sc = _scenario(root)
    n, lab, links = sc["notices"], sc["labels"], sc["links"]
    front = "\n".join([
        "---",
        f"title: {TITLE}",
        "emoji: 🛰️",
        "colorFrom: gray",
        "colorTo: yellow",
        "sdk: static",
        "app_file: index.html",
        "license: apache-2.0",
        "pinned: false",
        f"short_description: {SHORT_DESCRIPTION}",
        "---",
    ])
    body = f"""
# {TITLE}

A static page that replays a geomagnetic storm for an **illustrative** satellite and shows what a set of physics tools recommend.
Every number on the page was computed once and saved as a file; nothing is calculated live and nothing you click changes a number.

{lab['replay_statement']}

## What you can see
- the storm (the real Kp index for the storm days),
- the satellite (illustrative mass, area and thrust),
- what happens to its orbit for three actions, in calm air and in a stress case, as a 2D chart or a 3D globe,
- what the physics says about thrust against drag,
- the recommended action, and a briefing you can copy,
- a collapsed "Under the hood" section with the measured results of the experiments behind the project, including the ones that did not work.

## Please read
- **Recommendation only; a person decides.** HelioGuard does not command or control any spacecraft.
- **Illustrative only.** The satellite, its altitude, its thrust and the density multiplier are illustrative, not operator data. The x1.5 case is a
  stress case: {ex.STRESS_LABEL}.
- **{n['nrlmsis']}**
- **{n['space_track']}**
- **{n['kp_credit']}**
- {n['licence']}

## Source
Code, licence and third-party notices: {links['repository']} ({links['licence']}, {links['third_party']}).
"""
    return front + "\n" + body.lstrip("\n")


def build(root: Path = ROOT, out: Path | None = None) -> list[str]:
    """Write the Space folder; returns the relative paths written. The old contents of `out` are replaced."""
    out = out or root / "space"
    demo = root / "demo"
    problems = ex.lint_text(readme_text(root).split("---", 2)[2], main=True)
    if problems:
        raise SystemExit("claims lint failed on the Space README: " + "; ".join(problems))
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    written: list[str] = []
    for name in COPY:
        src = demo / name
        if src.is_dir():
            shutil.copytree(src, out / name)
        else:
            shutil.copy2(src, out / name)
    (out / "README.md").write_text(readme_text(root), encoding="utf-8", newline="\n")
    for p in sorted(out.rglob("*")):
        if p.is_file():
            written.append(p.relative_to(out).as_posix())
    return written


def _tree(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def check(root: Path = ROOT) -> list[str]:
    """Differences between space/ and a fresh build (empty list = up to date)."""
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        fresh = Path(t) / "space"
        build(root, fresh)
        want, have = _tree(fresh), (_tree(root / "space") if (root / "space").exists() else {})
    return ([f"missing: {k}" for k in want if k not in have] + [f"extra: {k}" for k in have if k not in want]
            + [f"differs: {k}" for k in want if k in have and want[k] != have[k]])


def origin_url(root: Path = ROOT) -> str:
    out = subprocess.run(["git", "remote", "get-url", "origin"], cwd=root, capture_output=True, text=True, timeout=20).stdout.strip()
    return out.removesuffix(".git")


URL = re.compile(r"https?://[^\s\"'<>)\]]+")


def find_links(space: Path) -> dict[str, list[str]]:
    """Every http(s) URL in the Space's own text files (not the vendored libraries), with where it was found."""
    found: dict[str, list[str]] = {}
    for p in sorted(space.rglob("*")):
        rel = p.relative_to(space).as_posix()
        if not p.is_file() or rel.startswith("vendor/") or p.suffix not in {".html", ".js", ".css", ".json", ".md"}:
            continue
        for u in URL.findall(p.read_text(encoding="utf-8", errors="ignore")):
            u = u.rstrip(".,;")
            if u == "http://www.w3.org/2000/svg":        # an XML namespace identifier, not a link
                continue
            found.setdefault(u, []).append(rel)
    return found


def check_links(space: Path, root: Path = ROOT) -> tuple[dict[str, list[str]], list[str]]:
    repo = origin_url(root)
    allowed = {repo, repo + "/blob/main/LICENSE", repo + "/blob/main/THIRD_PARTY.md"}
    links = find_links(space)
    return links, [f"{u} (in {', '.join(sorted(set(w)))})" for u, w in links.items() if u not in allowed]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--links", action="store_true")
    a = ap.parse_args(argv)
    space = ROOT / "space"
    if a.links:
        links, bad = check_links(space)
        print(f"repository (git origin): {origin_url()}")
        for u, where in sorted(links.items()):
            print(f"  {u}   <- {', '.join(sorted(set(where)))}")
        print("links that are not the repository, LICENSE or THIRD_PARTY.md:", bad or "none")
        return 1 if bad else 0
    if a.check:
        diff = check()
        print("up to date" if not diff else "\n".join(diff))
        return 1 if diff else 0
    files = build()
    print(f"wrote {len(files)} files to {space}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
