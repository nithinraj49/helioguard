"""GVPO precheck on Colab: adapter restore and size check, Hub folder download, resume from the Hub, reporting (identical groups,
step time, GPU memory, G0 verdict, split by SFT trace set), the notebook, and loud failures. The Hub is mocked."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_robust_saving import FakeApi, hub
from verispace_engine.hub import HubSync, HubVerifyError

ROOT = Path(__file__).parent.parent
WEIGHTS = b"w" * 1234


def sft_repo(**kw):
    h = hub(**kw)
    h.upload({"adapter/adapter_model.safetensors": WEIGHTS, "adapter/adapter_config.json": b"{}",
              "adapter/README.md": b"x", "checkpoint/state.pt": b"s", "eval/x.jsonl": b"e"}, "seed", verbose=False)
    return h


# --- Hub folder download, sizes checked ----------------------------------------------------------------------
def test_download_prefix_gets_only_that_folder_with_sizes(tmp_path):
    h = sft_repo()
    got = h.download_prefix("adapter", tmp_path / "ad")
    assert got == {"adapter_model.safetensors": 1234, "adapter_config.json": 2, "README.md": 1}
    assert (tmp_path / "ad" / "adapter_model.safetensors").read_bytes() == WEIGHTS
    assert not (tmp_path / "ad" / "state.pt").exists()


def test_download_prefix_fails_loudly_when_the_folder_is_missing_or_truncated(tmp_path):
    with pytest.raises(FileNotFoundError, match="no files under adapter/"):
        hub().download_prefix("adapter", tmp_path / "a")

    class Truncating(FakeApi):
        def hf_hub_download(self, repo_id, filename, repo_type=None, local_dir=None):
            out = Path(super().hf_hub_download(repo_id, filename, repo_type, local_dir))
            out.write_bytes(out.read_bytes()[:-1])
            return str(out)
    h = HubSync("me/x", api=Truncating())
    h.upload({"adapter/adapter_model.safetensors": WEIGHTS}, "m", verbose=False)
    with pytest.raises(HubVerifyError, match="downloaded"):
        h.download_prefix("adapter", tmp_path / "b")


# --- adapter restore and verification ------------------------------------------------------------------------
def test_registered_adapter_size_constant():
    from helioguard.gvpo_precheck import PRECHECK_REPO, SFT_ADAPTER_BYTES, SFT_ADAPTER_REPO
    assert SFT_ADAPTER_BYTES == 73911112
    assert (SFT_ADAPTER_REPO, PRECHECK_REPO) == ("Nithin2999/helioguard-sft-1p5b", "Nithin2999/helioguard-gvpo-1p5b")


def test_restore_sft_adapter_verifies_the_size(tmp_path, capsys):
    from helioguard.gvpo_precheck import restore_sft_adapter
    files = restore_sft_adapter("me/sft", tmp_path / "ad", expected_bytes=1234, hub=sft_repo())
    assert "adapter_model.safetensors" in files and "1,234 B" in capsys.readouterr().out
    with pytest.raises(ValueError, match="expected 73,911,112 B"):
        restore_sft_adapter("me/sft", tmp_path / "ad2", hub=sft_repo())            # default expectation is the registered size


def test_restore_sft_adapter_fails_without_weights_or_config(tmp_path):
    from helioguard.gvpo_precheck import restore_sft_adapter
    h = hub()
    h.upload({"adapter/adapter_config.json": b"{}"}, "m", verbose=False)
    with pytest.raises(FileNotFoundError, match="adapter_model.safetensors"):
        restore_sft_adapter("me/sft", tmp_path / "ad", expected_bytes=None, hub=h)
    with pytest.raises(FileNotFoundError, match="no files under adapter/"):
        restore_sft_adapter("me/sft", tmp_path / "ad2", expected_bytes=None, hub=hub())


def test_verify_adapter_loud_failures(tmp_path):
    from helioguard.gvpo_precheck import verify_adapter
    with pytest.raises(FileNotFoundError):
        verify_adapter(tmp_path / "nothing")
    (tmp_path / "adapter_config.json").write_text("{}")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"123")
    assert verify_adapter(tmp_path) == 3 and verify_adapter(tmp_path, 3) == 3
    with pytest.raises(ValueError, match="wrong or partial"):
        verify_adapter(tmp_path, 4)


# --- resume across runtimes ----------------------------------------------------------------------------------
def _group(tid, rewards=(0.5, 1.0), secs=3.0):
    return {"task_id": tid, "final_reward": list(rewards), "total_return": [r + 0.3 for r in rewards],
            "valid": [True] * len(rewards), "seconds": secs}


def _write(path, groups):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(g) + "\n" for g in groups), encoding="utf-8")


def test_a_fresh_runtime_resumes_from_the_hub_and_never_loses_local_progress(tmp_path):
    from helioguard.gvpo_precheck import load_groups, restore_precheck_progress
    h = hub()
    assert restore_precheck_progress(h, tmp_path / "a" / "precheck_groups.jsonl") == 0          # nothing anywhere: fine
    remote = tmp_path / "remote" / "precheck_groups.jsonl"
    _write(remote, [_group("train_1"), _group("train_2"), _group("train_3")])
    h.upload({"precheck/precheck_groups.jsonl": remote}, "m", verbose=False)
    fresh = tmp_path / "fresh" / "precheck_groups.jsonl"
    assert restore_precheck_progress(h, fresh) == 3 and len(load_groups(fresh)) == 3
    ahead = tmp_path / "ahead" / "precheck_groups.jsonl"
    _write(ahead, [_group(f"train_{i}") for i in range(5)])
    assert restore_precheck_progress(h, ahead) == 5 and len(load_groups(ahead)) == 5          # local was ahead: kept


def test_run_precheck_records_seconds_uploads_and_verifies(tmp_path):
    from helioguard.gvpo_precheck import load_groups, run_precheck
    from verispace_engine.gvpo import Episode
    h = hub()
    sample = lambda tid, k: [Episode(messages=[], final_reward=float(i % 2), total_return=i % 2 + 0.3, valid=True) for i in range(k)]
    ids = [f"train_{i}" for i in range(4)]
    s = run_precheck(sample, ids, tmp_path / "precheck_groups.jsonl", 8, h, upload_every=2)
    assert all("seconds" in g for g in load_groups(tmp_path / "precheck_groups.jsonl"))
    assert set(h.list_files("precheck")) == {"precheck/precheck_groups.jsonl", "precheck/summary.json"}
    assert s["groups"] == 4 and s["gate_G0_pass"] is True
    with pytest.raises(HubVerifyError):
        run_precheck(sample, ids, tmp_path / "other" / "precheck_groups.jsonl", 8,
                     hub(lose={"precheck/precheck_groups.jsonl"}), upload_every=2)


# --- the report ----------------------------------------------------------------------------------------------------
TRAIN = [f"train_{i}" for i in range(10)]
KEPT = {f"train_{i}" for i in range(8)}                    # train_8 and train_9 are the dropped tasks


def _groups():
    return [_group("train_0", (0.5,) * 8), _group("train_1", (0.5, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5)),
            _group("train_2", (-0.5, 0.2, 0.3, 0.1, 0.9, 0.5, 0.4, 0.0), secs=9.0),
            _group("train_8", (0.5,) * 8), _group("train_9", (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8), secs=6.0)]


def test_split_by_sft_trace_membership_is_descriptive_and_counts_each_side():
    from helioguard.gvpo_precheck import split_by_trace_membership
    sp = split_by_trace_membership(_groups(), KEPT, TRAIN)
    assert sp["in_sft_traces"]["groups"] == 3 and sp["in_sft_traces"]["identical_final_reward"] == 1
    assert sp["dropped_from_sft_traces"]["groups"] == 2 and sp["dropped_from_sft_traces"]["identical_final_reward"] == 1
    assert sp["dropped_from_sft_traces"]["share_identical"] == 0.5
    assert (sp["kept_tasks"], sp["dropped_tasks"]) == (8, 2) and sp["matches_expected_800_200"] is False
    empty = split_by_trace_membership([_group("train_0")], KEPT, TRAIN)
    assert empty["dropped_from_sft_traces"]["groups"] == 0 and empty["dropped_from_sft_traces"]["share_identical"] is None


def test_report_has_step_time_memory_identical_groups_split_and_the_verdict():
    from helioguard.gvpo_precheck import build_report, format_report
    r = build_report(_groups(), KEPT, TRAIN, peak_gpu_gb=7.123, session_seconds=100.0, fresh_groups=5)
    assert r["timing"]["seconds_per_group_mean"] == pytest.approx((3 + 3 + 9 + 3 + 6) / 5)
    assert r["peak_gpu_memory_gb_this_session"] == 7.12
    text = format_report(r)
    for needle in ("step time: 4.8 s per group", "peak GPU memory (this session): 7.12 GB",
                   "groups with identical final rewards: 2 of 5 (40.0%)", "in the SFT traces: 3 groups",
                   "dropped tasks:     2 groups", "DOES NOT MATCH the expected 800 / 200", "G0 (>= 40%", "PASS"):
        assert needle in text, needle
    bad = format_report(build_report([_group("train_0", (0.5,) * 8)] * 3, KEPT, TRAIN, None, 1.0, 3))
    assert "FAIL" in bad and "do not start training" in bad and "peak GPU memory (this session): n/a" in bad


def test_g0_verdict_in_the_report_uses_the_registered_threshold():
    from helioguard.gvpo_gates import G0_MIN_INFORMATIVE
    from helioguard.gvpo_precheck import summarize_groups
    ten = [_group(f"train_{i}", (0.5,) * 8) for i in range(6)] + [_group(f"train_{i}") for i in range(6, 10)]
    assert summarize_groups(ten)["fraction_informative_final_reward"] == pytest.approx(0.4) and G0_MIN_INFORMATIVE == 0.40
    assert summarize_groups(ten)["gate_G0_pass"] is True
    assert summarize_groups(ten[1:])["gate_G0_pass"] is True                   # 4 of 9 = 44%
    assert summarize_groups(ten[:9])["gate_G0_pass"] is False                  # 3 of 9 = 33%


def test_kept_task_ids_come_from_the_trace_file_and_a_missing_file_is_loud(tmp_path):
    from helioguard.gvpo_precheck import load_kept_task_ids
    f = tmp_path / "t.jsonl"
    f.write_text('{"task_id": "train_1"}\n{"task_id": "train_2"}\n')
    assert load_kept_task_ids(f) == {"train_1", "train_2"}
    with pytest.raises(FileNotFoundError, match="SFT trace file"):
        load_kept_task_ids(tmp_path / "missing.jsonl")


def test_the_local_trace_set_splits_800_and_200():
    from helioguard.gvpo_precheck import load_kept_task_ids, split_by_trace_membership
    from helioguard.sft_traces import train_tasks
    traces = ROOT / "data" / "sft" / "train_traces.jsonl"
    if not traces.exists():
        pytest.skip("trace file not generated locally")
    sp = split_by_trace_membership([], load_kept_task_ids(traces), [t["id"] for t in train_tasks()])
    assert (sp["kept_tasks"], sp["dropped_tasks"]) == (800, 200) and sp["matches_expected_800_200"]


# --- the script fails loudly ----------------------------------------------------------------------------------------
def _run_script(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "gvpo_precheck.py"), *args], capture_output=True,
                          text=True, cwd=ROOT)


def test_script_requires_the_hub_repo_and_the_traces():
    r = _run_script("--adapter", "x", "--out", "y")
    assert r.returncode == 2 and "--hub-repo" in r.stderr and "--traces" in r.stderr


def test_script_stops_without_a_gpu_before_touching_anything():
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("this machine has a GPU")
    r = _run_script("--adapter", "x", "--out", "y", "--traces", "z", "--hub-repo", "me/none")
    assert r.returncode != 0 and "no GPU" in r.stderr


# --- the notebook -----------------------------------------------------------------------------------------------------
def _nb():
    raw = (ROOT / "notebooks" / "phase6_gvpo_colab.ipynb").read_text(encoding="utf-8")
    nb = json.loads(raw)
    return raw, nb, ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_is_valid_clean_and_has_no_secrets():
    raw, nb, code = _nb()
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in nb["cells"] if c["cell_type"] == "code")
    for pattern in ("ghp_", "github_pat_", "hf_", "sk-", "Bearer "):
        assert pattern not in raw
    assert 'userdata.get("HF_TOKEN")' in "\n".join(code) and "https://github.com/nithinraj49/helioguard" in raw
    assert nb["nbformat"] == 4


def test_notebook_clones_fresh_after_cd_content():
    _, _, code = _nb()
    first = code[0]
    assert first.index("%cd /content\n") < first.index("rm -rf /content/helioguard") < first.index('"git", "clone"')
    assert first.index('"git", "clone"') < first.index("%cd /content/helioguard")


def test_notebook_pins_and_prints_versions():
    _, _, code = _nb()
    install = next(c for c in code if "pip" in c and "install" in c and "peft" in c)
    for pin in ("transformers==5.22.0", "peft==0.21.2", "accelerate==1.15.0", "torchao>=0.16.0", "huggingface_hub"):
        assert pin in install, pin
    check = next(c for c in code if "importlib.metadata" in c)
    for pkg in ("torch", "transformers", "peft", "accelerate", "torchao", "huggingface_hub"):
        assert pkg in check
    assert "cuda.is_available()" in check


def test_notebook_restores_and_verifies_the_adapter_then_runs_the_precheck_with_the_hub():
    _, _, code = _nb()
    restore = next(c for c in code if "restore_sft_adapter" in c and "ADAPTER" in c)
    assert "SFT_ADAPTER_REPO" in restore and "SFT_ADAPTER_BYTES" in restore and "73,911,112" in restore
    run = next(c for c in code if "scripts/gvpo_precheck.py" in c)
    assert "--hub-repo Nithin2999/helioguard-gvpo-1p5b" in run and "--expect-adapter-bytes 73911112" in run
    assert "--traces" in run and "/content/sft_adapter" in run
    assert code.index(restore) < code.index(run)
    token = next(c for c in code if "HF_TOKEN" in c)
    assert code.index(token) < code.index(restore)
    from helioguard.gvpo_precheck import PRECHECK_REPO, SFT_ADAPTER_BYTES, SFT_ADAPTER_REPO
    assert SFT_ADAPTER_BYTES == 73911112 and SFT_ADAPTER_REPO == "Nithin2999/helioguard-sft-1p5b"
    assert PRECHECK_REPO == "Nithin2999/helioguard-gvpo-1p5b"


def test_notebook_mentions_resume_and_no_training():
    raw, nb, _ = _nb()
    text = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown").lower()
    assert "resumable" in text and "no training happens here" in text and "g0" in text


# --- the dated line in the pre-registration ------------------------------------------------------------------------------
def test_section_10_records_the_expert_figure_check_and_the_numbers_match_the_diagnosis():
    gates = (ROOT / "docs" / "phase6_gvpo_gates.md").read_text(encoding="utf-8")
    diag = (ROOT / "docs" / "phase6_diagnosis.md").read_text(encoding="utf-8")
    sec10 = gates[gates.index("## 10."):]
    assert "Expert optimality figure, checked (2026-11-16)" in sec10 and "16 plans identical" in sec10
    assert "| Expert plan identical to the stored optimum | 16 (expert reward >= 0.999 on 18) |" in diag
    assert "optimal on only 18 of 50 eval tasks" in gates
