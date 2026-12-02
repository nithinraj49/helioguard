"""Colab crash at step 10 of A seed 0: `scaler.step(optimizer)` -> AssertionError "No inf checks were recorded for this optimizer".

Cause (found from the code): a step can end with no gradient at all. In `gvpo_group_backward` an episode whose weight is ~0 gets no backward
(weight w_i = centred reward - beta * (d_i - mean d)); when a group's 8 samples are identical (same rewards and the same
log-probability shift, e.g. the SFT policy repeating one transcript) every weight is 0, and the same happens when a group is left out
(`len(eps) < 2`). If that holds for every group of the step, no backward ran, `scaler.unscale_` records no inf-check and `scaler.step`
asserts. Without a scaler (CPU) the same step silently did nothing. These tests use the real `torch.amp.GradScaler("cpu")`, which has the
same bookkeeping as the CUDA one, so they reproduce the crash without a GPU.
"""
import json
from pathlib import Path

import pytest

from test_gvpo import TASKS, fake_sampler, make_episode, tiny_cfg
from test_sft import tiny_build

# Values recorded from the code BEFORE the fix (commit f27d8db), tiny model, fake_sampler, 5 steps, no scaler.
GOLDEN = {
    "gvpo": {"loss_proxy": [0.05579375, 0.2402253525041044, 0.08773241211986169, 0.07717336660444271, 0.10831868608098012],
             "mean_log_ratio": [0.0, 19.6390380859375, 5.8967437744140625, -7.421455383300781, -11.065010070800781],
             "grad_norm": [0.35335761308670044, 3.441420555114746, 0.9409095644950867, 1.0517890453338623, 1.1508197784423828],
             "mean_reward": [0.8025, 0.6225, 0.6112500000000001, 0.29875, 0.61875],
             "weight_abs_sum": 217.15635681152344, "weight_sq_sum": 11.226632118225098},
    "grpo": {"loss_proxy": [-0.000824272632598877, 9.801611304283142e-05, 0.0013965219259262085, -0.002741396427154541, 0.006291525438427925],
             "mean_log_ratio": [0.0, 6.381500244140625, 7.160881042480469, 5.609794616699219, 2.8437728881835938],
             "grad_norm": [0.04640846326947212, 0.044589683413505554, 0.044326964765787125, 0.03873830288648605, 0.05318310111761093],
             "mean_reward": [0.8025, 0.6225, 0.6112500000000001, 0.29875, 0.61875],
             "weight_abs_sum": 229.97007751464844, "weight_sq_sum": 12.04758071899414},
}


def cpu_scaler(monkeypatch):
    torch = pytest.importorskip("torch")
    import verispace_engine.gvpo as g
    monkeypatch.setattr(g, "_make_scaler", lambda device, model: torch.amp.GradScaler("cpu"))
    return g


def repeating_group(model, tok, device, task_id, group_size, seed, cfg):
    """Eight identical samples: identical rewards and identical log-probabilities, so every GVPO weight is 0."""
    return [make_episode(0, reward=0.5) for _ in range(group_size)]


def step_of(seed, cfg):
    return (seed - cfg.seed * 1_000_003) // 101


def sampler_with_dead_steps(dead):
    """Normal groups, except that the steps in `dead` get repeating groups (no gradient)."""
    normal = fake_sampler()

    def sample(model, tok, device, task_id, group_size, seed, cfg):
        if step_of(seed, cfg) in dead:
            return repeating_group(model, tok, device, task_id, group_size, seed, cfg)
        return normal(model, tok, device, task_id, group_size, seed, cfg)
    return sample


def weights_of(path):
    from safetensors.torch import load_file
    return load_file(str(Path(path) / "adapter_model.safetensors"))


# --- 1. reproduce the crash (this test fails on the code of f27d8db) -------------------------------------------------
def test_a_step_with_no_gradient_after_live_steps_no_longer_crashes_the_scaler(tmp_path, monkeypatch):
    """Exactly the Colab sequence: steps with gradients (the scaler is initialised), then a step with none."""
    g = cpu_scaler(monkeypatch)
    s = g.train_gvpo(tiny_cfg(tmp_path, "a", steps=4), TASKS, sampler_with_dead_steps({2}), tiny_build)
    # before the fix: AssertionError: No inf checks were recorded for this optimizer.
    assert s["finished"] and s["steps_done"] == 4 and s["no_update_steps"] == 1


def test_a_run_whose_every_step_has_no_gradient_also_completes(tmp_path, monkeypatch):
    g = cpu_scaler(monkeypatch)
    s = g.train_gvpo(tiny_cfg(tmp_path, "a", steps=3), TASKS, repeating_group, tiny_build)
    assert s["finished"] and s["steps_done"] == 3 and s["no_update_steps"] == 3


def test_the_scaler_really_asserts_when_nothing_was_scaled():
    """The underlying cause, shown directly on the real GradScaler: unscale_ with no gradients records no inf-check, step asserts."""
    torch = pytest.importorskip("torch")
    p = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.AdamW([p], lr=1e-3)
    scaler = torch.amp.GradScaler("cpu")
    scaler.scale(torch.tensor(1.0))                     # earlier steps of the run had scaled their losses
    scaler.unscale_(opt)
    with pytest.raises(AssertionError, match="No inf checks were recorded"):
        scaler.step(opt)


def test_every_weight_is_zero_when_the_samples_of_a_group_are_identical(tmp_path):
    """Why no backward ran: identical rewards and identical log-prob shifts give weights of exactly (or below 1e-12) zero."""
    pytest.importorskip("torch")
    from verispace_engine.gvpo import episode_tensors, gvpo_weights, ref_logprob, sequence_logprob
    model, tok, dev = tiny_build(type("C", (), {"seed": 3})())
    eps = repeating_group(None, None, None, "t", 8, 0, None)
    lp, ref = [], []
    for e in eps:
        ids, labels = episode_tensors(e.messages, tok, dev)
        lp.append(float(sequence_logprob(model, ids, labels, grad=False)[0]))
        ref.append(float(ref_logprob(model, ids, labels)))
    w = gvpo_weights([e.final_reward for e in eps], lp, ref, 0.1)
    assert max(abs(x) for x in w) < 1e-12


# --- 2. the no-update step is explicit, counted and printed -------------------------------------------------------------
def test_a_no_update_step_is_skipped_explicitly_counted_and_printed(tmp_path, monkeypatch, capsys):
    g = cpu_scaler(monkeypatch)
    s = g.train_gvpo(tiny_cfg(tmp_path, "a", steps=5), TASKS, sampler_with_dead_steps({1, 3}), tiny_build)
    out = capsys.readouterr().out
    log = [json.loads(x) for x in (tmp_path / "a" / "train_log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == [1, 2, 3, 4, 5]                          # the step counter advances through them
    assert [r["no_update"] for r in log] == [False, True, False, True, False]
    assert all(r["grad_norm"] == 0.0 for r in log if r["no_update"]) and all(r["grad_norm"] > 0 for r in log if not r["no_update"])
    assert s["no_update_steps"] == 2 and s["finished"]
    lines = [x for x in out.splitlines() if x.startswith("step ")]
    assert [("NO UPDATE" in x) for x in lines] == [False, True, False, True, False]
    assert "optimizer step skipped" in lines[1]


def test_a_no_update_step_changes_nothing_and_the_lr_schedule_still_advances(tmp_path, monkeypatch):
    g = cpu_scaler(monkeypatch)
    cfg = tiny_cfg(tmp_path, "a", steps=4, warmup_steps=3, lr=3e-3)
    g.train_gvpo(cfg, TASKS, sampler_with_dead_steps({1}), tiny_build, stop_after_steps=1)
    before = weights_of(tmp_path / "a" / "ckpt" / "latest" / "adapter")
    state_before = _opt_state(tmp_path / "a" / "ckpt" / "latest" / "state.pt")
    g.train_gvpo(cfg, TASKS, sampler_with_dead_steps({1}), tiny_build, stop_after_steps=1)            # step 2: the dead one
    after = weights_of(tmp_path / "a" / "ckpt" / "latest" / "adapter")
    state_after = _opt_state(tmp_path / "a" / "ckpt" / "latest" / "state.pt")
    import torch
    assert all(torch.equal(before[k], after[k]) for k in before)                    # no parameter moved
    assert state_before == state_after                                              # Adam moments and step counts untouched
    g.train_gvpo(cfg, TASKS, sampler_with_dead_steps({1}), tiny_build)
    log = [json.loads(x) for x in (tmp_path / "a" / "train_log.jsonl").read_text().splitlines()]
    assert [r["lr"] for r in log] == pytest.approx([3e-3 / 3, 2 * 3e-3 / 3, 3e-3, 3e-3])             # schedule follows the step index


def _opt_state(path):
    import torch
    st = torch.load(path, weights_only=False, map_location="cpu")["optimizer"]["state"]
    return {k: {n: (v.tolist() if hasattr(v, "tolist") else v) for n, v in d.items()} for k, d in st.items()}


# --- 3. steps WITH gradients are unchanged by the fix -------------------------------------------------------------------------
@pytest.mark.parametrize("algo", ["gvpo", "grpo"])
def test_steps_with_gradients_match_the_values_recorded_before_the_fix(tmp_path, algo):
    pytest.importorskip("torch")
    from verispace_engine.gvpo import train_gvpo
    train_gvpo(tiny_cfg(tmp_path, "g", algo=algo, steps=5), TASKS, fake_sampler(), tiny_build)
    log = [json.loads(x) for x in (tmp_path / "g" / "train_log.jsonl").read_text().splitlines()]
    gold = GOLDEN[algo]
    assert not any(r["no_update"] for r in log)
    for key in ("loss_proxy", "mean_log_ratio", "grad_norm", "mean_reward"):
        assert [r[key] for r in log] == pytest.approx(gold[key], rel=1e-5, abs=1e-9), key
    w = weights_of(tmp_path / "g" / "adapter")
    assert float(sum(v.abs().sum() for v in w.values())) == pytest.approx(gold["weight_abs_sum"], rel=1e-5)
    assert float(sum((v ** 2).sum() for v in w.values())) == pytest.approx(gold["weight_sq_sum"], rel=1e-5)


def test_with_a_scaler_the_gradient_steps_equal_the_scaler_free_run(tmp_path, monkeypatch):
    """The scaler path (which runs on the T4) gives the same numbers as no scaler when no overflow occurs."""
    g = cpu_scaler(monkeypatch)
    g.train_gvpo(tiny_cfg(tmp_path, "s", steps=4), TASKS, fake_sampler(), tiny_build)
    monkeypatch.setattr(g, "_make_scaler", lambda device, model: None)
    g.train_gvpo(tiny_cfg(tmp_path, "n", steps=4), TASKS, fake_sampler(), tiny_build)
    a = [json.loads(x) for x in (tmp_path / "s" / "train_log.jsonl").read_text().splitlines()]
    b = [json.loads(x) for x in (tmp_path / "n" / "train_log.jsonl").read_text().splitlines()]
    for key in ("loss_proxy", "mean_log_ratio", "grad_norm"):
        assert [r[key] for r in a] == pytest.approx([r[key] for r in b], rel=1e-4, abs=1e-6), key


# --- 4. resume across a no-update step ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("stop", [1, 2, 3])
def test_resuming_around_a_no_update_step_equals_an_uninterrupted_run(tmp_path, monkeypatch, stop):
    """Dead step is step 2 (index 1). Stopping before it, right after it, or later must all give the same run."""
    g = cpu_scaler(monkeypatch)
    dead = {1}
    g.train_gvpo(tiny_cfg(tmp_path, "straight", steps=5), TASKS, sampler_with_dead_steps(dead), tiny_build)
    first = g.train_gvpo(tiny_cfg(tmp_path, "resumed", steps=5), TASKS, sampler_with_dead_steps(dead), tiny_build, stop_after_steps=stop)
    assert first["steps_done"] == stop and not first["finished"]
    second = g.train_gvpo(tiny_cfg(tmp_path, "resumed", steps=5), TASKS, sampler_with_dead_steps(dead), tiny_build)
    assert second["resumed_from"] == stop and second["finished"] and second["no_update_steps"] == 1
    a = [json.loads(x) for x in (tmp_path / "straight" / "train_log.jsonl").read_text().splitlines()]
    b = [json.loads(x) for x in (tmp_path / "resumed" / "train_log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in b] == [1, 2, 3, 4, 5] and [r["no_update"] for r in a] == [r["no_update"] for r in b]
    for key in ("loss_proxy", "mean_log_ratio", "grad_norm", "lr", "mean_reward"):
        assert [r[key] for r in a] == pytest.approx([r[key] for r in b], rel=1e-5, abs=1e-8), key
    import torch
    wa, wb = weights_of(tmp_path / "straight" / "adapter"), weights_of(tmp_path / "resumed" / "adapter")
    assert wa.keys() == wb.keys() and all(torch.allclose(wa[k], wb[k], atol=1e-6) for k in wa)


def test_the_colab_case_resume_from_a_checkpoint_then_hit_the_dead_step(tmp_path, monkeypatch):
    """What happened on Colab: checkpoint at step 9, step 10 had no gradient. After the fix the resumed run passes step 10."""
    g = cpu_scaler(monkeypatch)
    dead = {4}                                         # the 5th step has no gradient (index 4)
    first = g.train_gvpo(tiny_cfg(tmp_path, "a", steps=7), TASKS, sampler_with_dead_steps(dead), tiny_build, stop_after_steps=4)
    assert first["steps_done"] == 4 and first["no_update_steps"] == 0
    second = g.train_gvpo(tiny_cfg(tmp_path, "a", steps=7), TASKS, sampler_with_dead_steps(dead), tiny_build)
    assert second["resumed_from"] == 4 and second["finished"] and second["steps_done"] == 7 and second["no_update_steps"] == 1


def test_no_update_steps_are_mirrored_and_a_hub_resume_keeps_the_count(tmp_path, monkeypatch):
    from test_robust_saving import hub
    g = cpu_scaler(monkeypatch)
    h = hub()
    g.train_gvpo(tiny_cfg(tmp_path, "a", steps=4), TASKS, sampler_with_dead_steps({1}), tiny_build, stop_after_steps=2, hub=h)
    assert json.loads(h.api.files["train_summary.json"])["no_update_steps"] == 1
    s = g.train_gvpo(tiny_cfg(tmp_path, "fresh", steps=4), TASKS, sampler_with_dead_steps({1}), tiny_build, hub=h)
    assert s["resumed_from"] == 2 and s["no_update_steps"] == 1 and s["finished"]


def test_a_group_left_out_for_length_also_yields_a_clean_no_update_step(tmp_path, monkeypatch):
    """The other route to 'no gradient': both groups are too long to train on (counted in skipped_too_long)."""
    g = cpu_scaler(monkeypatch)
    cfg = tiny_cfg(tmp_path, "a", steps=2, max_seq_len=10)                          # every episode is over 10 tokens
    s = g.train_gvpo(cfg, TASKS, fake_sampler(), tiny_build)
    log = [json.loads(x) for x in (tmp_path / "a" / "train_log.jsonl").read_text().splitlines()]
    assert s["no_update_steps"] == 2 and all(r["skipped_too_long"] == cfg.group_size * cfg.tasks_per_step for r in log)
