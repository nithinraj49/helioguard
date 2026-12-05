"""Release hygiene (docs/release_audit.md): licence, no personal paths, ignore rules, third-party notices, and wording that states
measured results only. Pure file checks; no network."""
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def read(p):
    return (ROOT / p).read_text(encoding="utf-8")


def flat(p):
    return " ".join(read(p).split())


def tracked():
    out = subprocess.run(["git", "ls-files"], capture_output=True, text=True, cwd=ROOT)
    if out.returncode != 0:
        pytest.skip("not a git checkout")
    return [f for f in out.stdout.split("\n") if f]


def test_licence_is_apache_2_with_the_owner_named():
    text = read("LICENSE")
    assert "Apache License" in text and "Version 2.0, January 2004" in text
    assert "Copyright 2026 Nithin Raj" in text and "[yyyy]" not in text
    meta = tomllib.loads(read("pyproject.toml"))["project"]
    assert meta["license"] == "Apache-2.0" and meta["license-files"] == ["LICENSE"]


def test_no_tracked_file_carries_a_windows_user_name_or_local_project_path():
    user = "peria" + "samy"
    local = "spx" + "_projects"
    users = "Users" + chr(92) + "nithin"
    bad = []
    for f in tracked():
        if f.endswith((".ipynb", ".json", ".log", ".md", ".py", ".toml", ".jsonl", ".txt", ".csv", ".html", ".yml")):
            text = (ROOT / f).read_text(encoding="utf-8", errors="ignore")
            if user in text or local in text or users in text:
                bad.append(f)
    assert bad == []


def test_phase7_logs_use_neutral_placeholders():
    for f in ("results/phase7/run.log", "results/phase7/timing.log"):
        text = read(f)
        assert "<python-env>" in text or "<user-home>" in text or "Python313" not in text


@pytest.mark.parametrize("path", ["x.safetensors", "a/b.pt", "m.bin", "k.bsp", "k.bpc", "k.tls", "k.tpc", "raw.3le", ".env", ".env.local",
                                  ".env.production", "results/phase6/gvpo_1p5b/train_log.jsonl", "results/phase6/gvpo_smoke_0p5b/x"])
def test_gitignore_covers_secrets_weights_kernels_and_run_folders(path):
    r = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT)
    assert r.returncode == 0, path


@pytest.mark.parametrize("path", [".env.example", "results/phase6/gvpo/outcome_analysis.json", "results/phase7/summary.json",
                                  "tests/fixtures/spacetrack_synthetic_3le.txt"])
def test_gitignore_does_not_hide_files_that_must_stay_tracked(path):
    assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 1, path


def test_nothing_secret_or_heavy_is_tracked():
    for f in tracked():
        low = f.lower()
        assert not low.endswith((".safetensors", ".pt", ".pth", ".bin", ".ckpt", ".bsp", ".bpc", ".tls", ".tpc", ".3le")), f
        assert not (low == ".env" or low.startswith(".env.") and low != ".env.example"), f
        assert (ROOT / f).stat().st_size < 5_000_000, f


def test_third_party_notices_cover_the_required_items():
    t = flat("THIRD_PARTY.md")
    for needle in ("NRLMSIS", "academic, non-commercial, purposes only", "pymsis", "MIT", "PennyLane", "Apache-2.0", "Qwen2.5",
                   "CC BY 4.0", "Matzka", "doi:10.1029/2020SW002641", "10.5880/Kp.0001", "fetched 2026-10-19", "STARLINK-3181",
                   "Raw Space-Track data is not redistributed", "synthetic", "OR-Tools", "transformers", "peft", "torchao"):
        assert needle in t, needle


@pytest.mark.parametrize("path", ["README.md", "CLAUDE.md", "docs/ROADMAP.md", "docs/PROJECT.md"])
def test_no_overclaiming_phrases_remain(path):
    t = flat(path)
    for banned in ("quantum-augmented", "quantum AI", "trained with **GVPO**", "LLM policy trained with", "quantum supremacy"):
        assert banned not in t, banned
    assert "Trained agent beats" not in t and "beats base model" not in t



def test_readme_states_the_measured_results():
    t = flat("README.md")
    for needle in ("Gate B failed", "only matches the rule-based plan", "copied from the scripted expert", "No demonstrated improvement",
                   "G2, G4 and G5 failed", "+0.865", "+0.0405", "-0.0177 to +0.1282", "+0.825", "+0.717 to +0.908",
                   "No quantum advantage is claimed or seen", "Failed its gates", "not run", "THIRD_PARTY.md", "non-commercial",
                   "Apache License 2.0"):
        assert needle in t or needle.lower() in t.lower(), needle


def test_other_docs_state_the_same_outcome():
    assert "AI decision system with quantum tools (simulated)" in flat("CLAUDE.md")
    road = flat("docs/ROADMAP.md")
    assert "Criterion NOT met" in road and "no demonstrated improvement" in road and "failed its gates" in road
    proj = flat("docs/PROJECT.md")
    for needle in ("no demonstrated improvement", "failed Gate B", "NOT MET", "+0.0405", "no quantum advantage is claimed or seen"):
        assert needle in proj, needle
    assert "AI decision system with quantum tools (simulated)" in proj
