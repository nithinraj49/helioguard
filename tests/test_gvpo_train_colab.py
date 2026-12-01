"""GVPO training on Colab: arm and seed plan, per-step reporting, nan guards, the timing pilot, final-adapter checks,
Hub folders per run, the notebook, and the script's argument rules. The Hub is mocked."""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from test_gvpo import TASKS, fake_sampler, make_episode, tiny_cfg
from test_robust_saving import FakeApi, hub
from test_sft import tiny_build
from verispace_engine.hub import HubSync

ROOT = Path(__file__).parent.parent


# --- arms, seeds, folders ------------------------------------------------------------------------------------
def test_arms_map_to_the_preregistered_algorithm_and_reward():
    from helioguard.gvpo_run import ARMS
    assert ARMS == {"A": {"algo": "gvpo", "reward": "total_return"}, "B": {"algo": "grpo", "reward": "total_return"},
                    "C": {"algo": "gvpo", "reward": "final_reward"}}
    text = (ROOT / "docs" / "phase6_gvpo_gates.md").read_text(encoding="utf-8")
    for row in ("| A | GVPO | `total_return` (step+final) | primary |", "| B | GRPO | `total_return` (step+final) | baseline for the algorithm |",
                "| C | GVPO | `final_reward` (outcome-only) | ablation (section 2) |"):
        assert row in text, row


@pytest.mark.parametrize("arm", "ABC")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_plan_has_one_folder_per_arm_and_seed(arm, seed):
    from helioguard.gvpo_run import RESULT_REPO, run_plan
    p = run_plan(arm, seed)
    assert p["name"] == f"{arm}_seed{seed}" and p["hub_subdir"] == f"runs/{arm}_seed{seed}"
    assert p["out_dir"].endswith(f"/{arm}_seed{seed}") and p["checkpoint_dir"] == p["out_dir"] + "/checkpoints"
    assert p["steps"] == 30 and p["counts_as_result"] is True and RESULT_REPO == "Nithin2999/helioguard-gvpo-1p5b"
    t = p["train_args"]
    assert t[t.index("--arm") + 1] == arm and t[t.index("--seed") + 1] == str(seed) and "--scratch" not in t
    assert t[t.index("--hub-repo") + 1] == RESULT_REPO and t[t.index("--hub-subdir") + 1] == f"runs/{arm}_seed{seed}"
    e = p["eval_args"]
    assert e[e.index("--base-adapter") + 1] == "/content/sft_adapter" and e[e.index("--adapter") + 1] == p["out_dir"] + "/adapter"
    assert "--greedy-only" in e and e[e.index("--hub-subdir") + 1] == f"runs/{arm}_seed{seed}"


def test_plan_rejects_unknown_arms_seeds_and_pilots_other_than_a0():
    from helioguard.gvpo_run import run_plan
    for args in (("D", 0), ("A", 3), ("a", 0)):
        with pytest.raises(ValueError):
            run_plan(*args)
    for args in (("B", 0), ("A", 1)):
        with pytest.raises(ValueError, match="arm A, seed 0 only"):
            run_plan(*args, scratch=True)


def test_scratch_pilot_writes_elsewhere_and_is_marked_not_a_result():
    from helioguard.gvpo_run import run_plan
    real, pilot = run_plan("A", 0), run_plan("A", 0, scratch=True)
    assert pilot["steps"] == 2 and pilot["counts_as_result"] is False and "--scratch" in pilot["train_args"]
    for key in ("out_dir", "checkpoint_dir", "eval_dir", "hub_subdir"):
        assert "scratch" in pilot[key] and "scratch" not in real[key]
    assert not pilot["out_dir"].startswith(real["out_dir"]) and pilot["hub_subdir"].startswith("scratch/")


# --- the Hub subfolder -------------------------------------------------------------------------------------------
def test_hub_subdir_keeps_runs_apart_in_one_repo(tmp_path):
    api = FakeApi()
    a, b = HubSync("me/x", api=api, subdir="runs/A_seed0"), HubSync("me/x", api=api, subdir="runs/A_seed1")
    step = b'{"step": 3, "cfg_hash": "h"}'
    a.upload({"train_summary.json": b"{}", "checkpoint/STEP.json": step}, "m", verbose=False)
    assert set(api.files) == {"runs/A_seed0/train_summary.json", "runs/A_seed0/checkpoint/STEP.json"}
    assert a.list_files() == {"train_summary.json": 2, "checkpoint/STEP.json": len(step)}
    assert b.list_files() == {} and b.latest_meta() is None            # the other run's folder is empty, no 404 problem
    assert a.latest_meta() == {"step": 3, "cfg_hash": "h"}


def test_checkpoint_round_trip_inside_a_subfolder(tmp_path):
    api = FakeApi()
    h = HubSync("me/x", api=api, subdir="runs/B_seed2")
    latest = tmp_path / "latest"
    (latest / "adapter").mkdir(parents=True)
    (latest / "state.pt").write_bytes(b"state")
    (latest / "adapter" / "adapter_model.safetensors").write_bytes(b"weights")
    h.upload_checkpoint(latest, 7, "hh")
    assert "runs/B_seed2/checkpoint/state.pt" in api.files
    dest = tmp_path / "fresh" / "latest"
    assert h.download_checkpoint(dest) == 7
    assert (dest / "state.pt").read_bytes() == b"state" and (dest / "adapter" / "adapter_model.safetensors").read_bytes() == b"weights"
    got = h.download_prefix("checkpoint/adapter", tmp_path / "ad")
    assert got == {"adapter_model.safetensors": 7}


def test_training_resumes_from_its_own_hub_folder_only(tmp_path):
    pytest.importorskip("torch")
    from verispace_engine.gvpo import train_gvpo
    api = FakeApi()
    h0 = HubSync("me/x", api=api, subdir="runs/A_seed0")
    train_gvpo(tiny_cfg(tmp_path, "a"), TASKS, fake_sampler(), tiny_build, stop_after_steps=3, hub=h0)
    assert h0.latest_meta()["step"] == 3
    other = train_gvpo(tiny_cfg(tmp_path, "other"), TASKS, fake_sampler(), tiny_build, stop_after_steps=1,
                       hub=HubSync("me/x", api=api, subdir="runs/A_seed1"))
    assert other["resumed_from"] == 0                                   # did not pick up seed 0's checkpoint
    fresh = train_gvpo(tiny_cfg(tmp_path, "fresh"), TASKS, fake_sampler(), tiny_build, hub=h0)
    assert fresh["resumed_from"] == 3 and fresh["finished"]


# --- per-step reporting ----------------------------------------------------------------------------------------------
def test_each_step_reports_times_memory_reward_identical_groups_log_ratio_and_grad_norm(tmp_path, capsys):
    pytest.importorskip("torch")
    from verispace_engine.gvpo import train_gvpo
    train_gvpo(tiny_cfg(tmp_path, "a", steps=2), TASKS, fake_sampler(), tiny_build)
    out = capsys.readouterr().out
    log = [json.loads(x) for x in (tmp_path / "a" / "train_log.jsonl").read_text().splitlines()]
    for r in log:
        for k in ("sampling_s", "update_s", "peak_gpu_gb", "mean_reward", "fraction_identical_groups", "degenerate_groups",
                  "mean_log_ratio", "grad_norm"):
            assert k in r
        assert r["sampling_s"] >= 0 and r["update_s"] > 0 and r["peak_gpu_gb"] is None        # CPU: no GPU memory to report
        assert 0 <= r["fraction_identical_groups"] <= 1
    line = next(x for x in out.splitlines() if x.startswith("step 1/2"))
    for needle in ("sampling", "update", "peak GPU n/a", "mean reward", "identical groups", "mean log-ratio", "grad norm"):
        assert needle in line, needle


def test_step_line_format():
    from verispace_engine.gvpo import step_line
    rec = {"step": 4, "sampling_s": 61.234, "update_s": 40.05, "peak_gpu_gb": 9.8123, "mean_reward": 0.5123,
           "degenerate_groups": 1, "groups": 2, "fraction_identical_groups": 0.5, "mean_log_ratio": 0.31, "grad_norm": 2.4}
    assert step_line(rec, 30) == ("step 4/30 | sampling 61.2s | update 40.0s | peak GPU 9.81 GB | mean reward +0.512 | "
                                  "identical groups 1/2 (50%) | mean log-ratio +0.310 | grad norm 2.400")


def test_peak_memory_is_measured_per_step_not_at_load(tmp_path, monkeypatch):
    """With a (faked) GPU the peak counter is reset at the start of every step and read at its end."""
    torch = pytest.importorskip("torch")
    import verispace_engine.gvpo as g
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: calls.append("reset"))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: (calls.append("read") or 3_500_000_000))
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(g, "_rng_state", lambda: {"python": random_state(), "numpy": numpy_state(), "torch": torch.get_rng_state()})
    monkeypatch.setattr(g, "_set_rng_state", lambda s: None)
    g.train_gvpo(tiny_cfg(tmp_path, "a", steps=3), TASKS, fake_sampler(), tiny_build)
    assert calls == ["reset", "read"] * 3
    log = [json.loads(x) for x in (tmp_path / "a" / "train_log.jsonl").read_text().splitlines()]
    assert [r["peak_gpu_gb"] for r in log] == [3.5, 3.5, 3.5]


def random_state():
    import random
    return random.getstate()


def numpy_state():
    import numpy as np
    return np.random.get_state()


# --- nan guards -------------------------------------------------------------------------------------------------------
def test_a_nan_reward_stops_the_run_before_any_update(tmp_path):
    pytest.importorskip("torch")
    from verispace_engine.gvpo import train_gvpo

    def nan_sampler(model, tok, device, task_id, group_size, seed, cfg):
        eps = [make_episode(i, reward=0.5) for i in range(group_size)]
        eps[1].final_reward = float("nan")
        return eps
    with pytest.raises(FloatingPointError, match="non-finite episode rewards"):
        train_gvpo(tiny_cfg(tmp_path, "a"), TASKS, nan_sampler, tiny_build)
    assert not (tmp_path / "a" / "ckpt" / "latest").exists()


def test_a_nan_gradient_norm_stops_the_run_and_saves_nothing(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from verispace_engine.gvpo import train_gvpo
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a, **k: torch.tensor(float("nan")))
    with pytest.raises(FloatingPointError, match="non-finite gradient norm"):
        train_gvpo(tiny_cfg(tmp_path, "a"), TASKS, fake_sampler(), tiny_build)
    assert not (tmp_path / "a" / "ckpt" / "latest").exists() and not (tmp_path / "a" / "train_log.jsonl").exists()


def test_a_nan_in_the_policy_log_probabilities_stops_the_run(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import verispace_engine.gvpo as g
    monkeypatch.setattr(g, "sequence_logprob", lambda *a, **k: (__import__("torch").tensor(float("nan")), None))
    with pytest.raises(FloatingPointError, match="non-finite log-probabilities"):
        g.train_gvpo(tiny_cfg(tmp_path, "a"), TASKS, fake_sampler(), tiny_build)


def test_a_nan_parameter_after_the_update_is_caught(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import verispace_engine.gvpo as g
    real = torch.optim.AdamW.step

    def poison(self, *a, **k):
        real(self, *a, **k)
        next(p for grp in self.param_groups for p in grp["params"]).data.fill_(float("nan"))
    monkeypatch.setattr(torch.optim.AdamW, "step", poison)
    with pytest.raises(FloatingPointError, match="non-finite trainable parameters"):
        g.train_gvpo(tiny_cfg(tmp_path, "a"), TASKS, fake_sampler(), tiny_build)


def test_the_guards_do_not_change_the_training_maths(tmp_path):
    """Same rewards and weights as before the guards: the straight run still equals the resumed one and learns."""
    pytest.importorskip("torch")
    from verispace_engine.gvpo import train_gvpo
    a = train_gvpo(tiny_cfg(tmp_path, "s"), TASKS, fake_sampler(), tiny_build)
    b1 = train_gvpo(tiny_cfg(tmp_path, "r"), TASKS, fake_sampler(), tiny_build, stop_after_steps=3)
    b2 = train_gvpo(tiny_cfg(tmp_path, "r"), TASKS, fake_sampler(), tiny_build)
    assert a["finished"] and b2["resumed_from"] == 3
    la = [json.loads(x)["loss_proxy"] for x in (tmp_path / "s" / "train_log.jsonl").read_text().splitlines()]
    lb = [json.loads(x)["loss_proxy"] for x in (tmp_path / "r" / "train_log.jsonl").read_text().splitlines()]
    assert la == pytest.approx(lb, rel=1e-4, abs=1e-6)


# --- pilot ------------------------------------------------------------------------------------------------------------
def test_scratch_summary_is_marked_and_registered_runs_are_counted(tmp_path):
    pytest.importorskip("torch")
    from verispace_engine.gvpo import train_gvpo
    s = train_gvpo(tiny_cfg(tmp_path, "scratch_a", steps=2, extra={"scratch": True}), TASKS, fake_sampler(), tiny_build)
    assert s["scratch"] is True and s["counts_as_result"] is False and s["steps_done"] == 2
    r = train_gvpo(tiny_cfg(tmp_path, "real", steps=2), TASKS, fake_sampler(), tiny_build)
    assert r["scratch"] is False and r["counts_as_result"] is True


def test_pilot_projection_extrapolates_30_steps_and_says_it_is_illustrative():
    from helioguard.gvpo_run import pilot_projection
    log = [{"sampling_s": 100.0, "update_s": 140.0, "peak_gpu_gb": 9.0}, {"sampling_s": 120.0, "update_s": 120.0, "peak_gpu_gb": 10.5}]
    p = pilot_projection(log)
    assert p["seconds_per_step"] == 240.0 and p["projected_hours_30_steps"] == 2.0 and p["peak_gpu_gb"] == 10.5
    assert "ILLUSTRATIVE" in p["note"] and "never counted" in p["note"]
    with pytest.raises(ValueError):
        pilot_projection([])


# --- final adapter checks ------------------------------------------------------------------------------------------------
def _finished_run(root, **over):
    out = Path(root)
    (out / "adapter").mkdir(parents=True, exist_ok=True)
    (out / "adapter" / "adapter_model.safetensors").write_bytes(b"w" * 10)
    (out / "adapter" / "adapter_config.json").write_text("{}")
    summary = {"finished": True, "steps_done": 30, "steps_total": 30, "scratch": False, "counts_as_result": True, **over}
    (out / "train_summary.json").write_text(json.dumps(summary))
    return out


def test_final_adapter_check_accepts_a_finished_run(tmp_path):
    from helioguard.gvpo_run import ensure_final_adapter
    assert ensure_final_adapter(_finished_run(tmp_path / "A_seed0"))["steps_done"] == 30


def test_final_adapter_check_refuses_pilots_unfinished_runs_and_missing_files(tmp_path):
    from helioguard.gvpo_run import ensure_final_adapter
    with pytest.raises(ValueError, match="timing pilot"):
        ensure_final_adapter(_finished_run(tmp_path / "p", scratch=True, counts_as_result=False))
    with pytest.raises(ValueError, match="not finished: 12 of 30"):
        ensure_final_adapter(_finished_run(tmp_path / "u", finished=False, steps_done=12))
    with pytest.raises(ValueError, match="not finished"):
        ensure_final_adapter(_finished_run(tmp_path / "short", steps_done=2, steps_total=2))
    with pytest.raises(FileNotFoundError, match="no train_summary.json"):
        ensure_final_adapter(tmp_path / "nothing")
    run = _finished_run(tmp_path / "noadapter")
    (run / "adapter" / "adapter_model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="final adapter missing"):
        ensure_final_adapter(run)


def test_a_fresh_runtime_takes_the_summary_and_final_adapter_from_the_hub_folder(tmp_path):
    from helioguard.gvpo_run import ensure_final_adapter
    h = HubSync("me/x", api=FakeApi(), subdir="runs/A_seed0")
    h.upload({"train_summary.json": json.dumps({"finished": True, "steps_done": 30, "steps_total": 30, "scratch": False,
                                                "counts_as_result": True}).encode(),
              "adapter/adapter_model.safetensors": b"w" * 10, "adapter/adapter_config.json": b"{}"}, "m", verbose=False)
    s = ensure_final_adapter(tmp_path / "fresh", h)
    assert s["finished"] and (tmp_path / "fresh" / "adapter" / "adapter_model.safetensors").read_bytes() == b"w" * 10


# --- the evaluation command is the pre-registered one ---------------------------------------------------------------------------
def test_eval_cli_accepts_base_adapter_and_hub_subdir():
    src = (ROOT / "helioguard" / "sft_eval.py").read_text(encoding="utf-8")
    assert '"--base-adapter"' in src and '"--hub-subdir"' in src and "HubSync(a.hub_repo, subdir=a.hub_subdir)" in src
    assert "base_adapter=a.base_adapter" in src


# --- the script's argument rules --------------------------------------------------------------------------------------------------
def _run(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "train_gvpo.py"), *args], capture_output=True, text=True, cwd=ROOT)


CFG = "configs/gvpo_1p5b.json"


def test_script_rejects_arm_with_algo_or_reward_and_has_no_steps_flag():
    assert "do not combine" in _run(CFG, "--arm", "A", "--algo", "grpo").stderr
    r = _run(CFG, "--arm", "A", "--steps", "5")
    assert r.returncode == 2 and "unrecognized arguments: --steps" in r.stderr


def test_script_pilot_rules():
    ok = ["--out-dir", "/x/scratch_pilot_A_seed0", "--checkpoint-dir", "/x/scratch_pilot_A_seed0/checkpoints",
          "--hub-subdir", "scratch/pilot_A_seed0"]
    assert "arm A, seed 0 only" in _run(CFG, "--arm", "B", "--seed", "0", "--scratch", *ok).stderr
    assert "arm A, seed 0 only" in _run(CFG, "--arm", "A", "--seed", "1", "--scratch", *ok).stderr
    bad = _run(CFG, "--arm", "A", "--seed", "0", "--scratch", "--out-dir", "/x/A_seed0", "--checkpoint-dir", "/x/A_seed0/c",
               "--hub-subdir", "runs/A_seed0")
    assert bad.returncode == 2 and "'scratch'" in bad.stderr
    reg = _run(CFG, "--arm", "A", "--seed", "0", "--hub-subdir", "scratch/pilot_A_seed0")
    assert reg.returncode == 2 and "registered run cannot write to the scratch folder" in reg.stderr


# --- the notebook -------------------------------------------------------------------------------------------------------------------
def _nb():
    raw = (ROOT / "notebooks" / "phase6_gvpo_train_colab.ipynb").read_text(encoding="utf-8")
    nb = json.loads(raw)
    return raw, nb, ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_is_valid_clean_and_has_no_secrets():
    raw, nb, code = _nb()
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in nb["cells"] if c["cell_type"] == "code")
    for pattern in ("ghp_", "github_pat_", "hf_", "sk-", "Bearer "):
        assert pattern not in raw
    assert 'userdata.get("HF_TOKEN")' in "\n".join(code)


def test_notebook_clone_pins_and_versions():
    _, _, code = _nb()
    first = code[0]
    assert first.index("%cd /content\n") < first.index("rm -rf /content/helioguard") < first.index('"git", "clone"') < first.index("%cd /content/helioguard")
    install = next(c for c in code if "pip" in c and "peft" in c)
    for pin in ("transformers==5.22.0", "peft==0.21.2", "accelerate==1.15.0", "torchao>=0.16.0", "huggingface_hub"):
        assert pin in install, pin
    check = next(c for c in code if "importlib.metadata" in c)
    for pkg in ("torch", "transformers", "peft", "accelerate", "torchao", "huggingface_hub"):
        assert pkg in check
    assert "cuda.is_available()" in check


def test_arm_and_seed_are_set_in_exactly_one_cell():
    _, _, code = _nb()
    setters = [c for c in code if "ARM, SEED, SCRATCH =" in c]
    assert len(setters) == 1
    assert 'ARM, SEED, SCRATCH = "A", 0, False' in setters[0] and "run_plan(ARM, SEED, SCRATCH)" in setters[0]
    other = "\n".join(c for c in code if c is not setters[0])
    for hardcoded in ('"A_seed', "A_seed0", "--arm A", "--seed 0"):
        assert hardcoded not in other, hardcoded


def test_notebook_order_restore_then_train_then_eval():
    _, _, code = _nb()
    setter = next(c for c in code if "ARM, SEED, SCRATCH =" in c)
    restore = next(c for c in code if "restore_sft_adapter" in c)
    train = next(c for c in code if "scripts/train_gvpo.py" in c)
    evalc = next(c for c in code if "helioguard.sft_eval" in c)
    assert code.index(setter) < code.index(restore) < code.index(train) < code.index(evalc)
    assert "SFT_ADAPTER_BYTES" in restore and "73,911,112" in restore and "expected_bytes=SFT_ADAPTER_BYTES" in restore
    assert "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" in train and '$TRAIN_ARGS' in train
    assert "drive.mount" in next(c for c in code if "HF_TOKEN" in c)
    assert "HubSync(RESULT_REPO, subdir=plan[\"hub_subdir\"])" in setter
    assert "if SCRATCH:" in evalc and "ensure_final_adapter" in evalc and "$EVAL_ARGS" in evalc
    assert evalc.index("if SCRATCH:") < evalc.index("sft_eval")


def test_notebook_mentions_resume_pilot_and_per_step_report():
    _, nb, _ = _nb()
    text = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown").lower()
    for needle in ("resumable", "timing pilot", "never counted as a result", "peak gpu memory", "nan", "runs/<arm>_seed<seed>"):
        assert needle in text, needle


def test_registered_steps_match_the_config_and_the_preregistration():
    from helioguard.gvpo_run import PILOT_STEPS, REGISTERED_STEPS
    from verispace_engine.gvpo import load_gvpo_config
    assert REGISTERED_STEPS == load_gvpo_config(ROOT / "configs" / "gvpo_1p5b.json").steps == 30 and PILOT_STEPS == 2
