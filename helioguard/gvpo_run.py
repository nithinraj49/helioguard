"""HelioGuard's plug-in for GVPO training: group sampling on the real environment, and the run entry point.

Sampling uses the harness pieces unchanged (strict parser, environment, rewards, compact observation view); only the
model calls of the 8 attempts of a task are batched (`verispace_engine.harness.group_rollout`). Train tasks only.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from verispace_engine.gvpo import Episode, GVPOConfig, train_gvpo
from verispace_engine.harness.group_rollout import HFBatchGenerator, rollout_group
from verispace_engine.harness.rollout import RolloutConfig

from .env import HelioGuardEnv
from .harness_env import ALLOWED_TYPES, EXTRA_ACTIONS, compact_observation
from .sft_traces import train_tasks


def rollout_config(cfg: GVPOConfig) -> RolloutConfig:
    return RolloutConfig(attempts=1, max_new_tokens=cfg.max_new_tokens, temperature=cfg.temperature, seed=cfg.seed,
                         allowed_types=tuple(ALLOWED_TYPES), extra_actions=tuple(EXTRA_ACTIONS),
                         compactor=compact_observation)


def make_sampler(cfg: GVPOConfig):
    """sample_fn(model, tokenizer, device, task_id, group_size, seed, cfg) -> list[Episode], on the train tasks."""
    tasks = train_tasks()                                    # refuses eval tasks and eval storms
    envs: list[HelioGuardEnv] = []

    def sample(model: Any, tok: Any, device: str, task_id: str, group_size: int, seed: int, _cfg: GVPOConfig):
        while len(envs) < group_size:
            envs.append(HelioGuardEnv(tasks, max_tool_calls=10, max_turns=20))
        gen = HFBatchGenerator(model, tok, device, top_p=cfg.top_p)
        group = rollout_group(envs[:group_size], task_id, gen, rollout_config(cfg), seed=seed)
        return [Episode(messages=g.messages, final_reward=g.result.final_reward, total_return=g.result.total_return,
                        valid=g.result.valid_submission, info={"failure": g.result.failure, "tool_calls": g.result.tool_calls})
                for g in group]
    return sample


def run_training(cfg: GVPOConfig, hub=None, stop_after_steps: int | None = None) -> dict:
    ids = [t["id"] for t in train_tasks()]
    return train_gvpo(cfg, ids, make_sampler(cfg), hub=hub, stop_after_steps=stop_after_steps)


# --- arms, run folders, final-adapter checks and the timing pilot (used by the Colab training notebook) -------------------
ARMS = {"A": {"algo": "gvpo", "reward": "total_return"},        # primary
        "B": {"algo": "grpo", "reward": "total_return"},        # baseline
        "C": {"algo": "gvpo", "reward": "final_reward"}}        # outcome-only ablation
SEEDS = (0, 1, 2)
REGISTERED_STEPS = 30                                           # docs/phase6_gvpo_gates.md, section 5
PILOT_STEPS = 2
RESULT_REPO = "Nithin2999/helioguard-gvpo-1p5b"
DRIVE_ROOT = "/content/drive/MyDrive/helioguard/gvpo"


def run_name(arm: str, seed: int, scratch: bool = False) -> str:
    return f"scratch_pilot_{arm}_seed{seed}" if scratch else f"{arm}_seed{seed}"


def hub_subdir(arm: str, seed: int, scratch: bool = False) -> str:
    """A folder per arm and seed in the result repo; the timing pilot lives apart, under scratch/."""
    return f"scratch/pilot_{arm}_seed{seed}" if scratch else f"runs/{arm}_seed{seed}"


def run_plan(arm: str, seed: int, scratch: bool = False, drive_root: str = DRIVE_ROOT,
             adapter: str = "/content/sft_adapter") -> dict:
    """Everything the notebook needs for one run: names, folders, and the train and eval command lines."""
    if arm not in ARMS:
        raise ValueError(f"ARM must be one of {sorted(ARMS)}, got {arm!r}")
    if seed not in SEEDS:
        raise ValueError(f"SEED must be one of {SEEDS}, got {seed!r}")
    if scratch and (arm, seed) != ("A", 0):
        raise ValueError("the timing pilot is arm A, seed 0 only")
    name = run_name(arm, seed, scratch)
    out, ckpt = f"{drive_root}/{name}", f"{drive_root}/{name}/checkpoints"
    sub = hub_subdir(arm, seed, scratch)
    train = ["configs/gvpo_1p5b.json", "--arm", arm, "--seed", str(seed), "--init-adapter", adapter,
             "--checkpoint-dir", ckpt, "--out-dir", out, "--hub-repo", RESULT_REPO, "--hub-subdir", sub]
    if scratch:
        train.append("--scratch")
    evaluate = ["--model", "Qwen/Qwen2.5-1.5B-Instruct", "--base-adapter", adapter, "--adapter", f"{out}/adapter",
                "--out", f"{out}/eval", "--tag", name, "--greedy-only", "--hub-repo", RESULT_REPO,
                "--hub-subdir", sub, "--upload-every", "10"]
    return {"arm": arm, "seed": seed, "scratch": scratch, "name": name, "out_dir": out, "checkpoint_dir": ckpt,
            "eval_dir": f"{out}/eval", "hub_subdir": sub, **ARMS[arm], "steps": PILOT_STEPS if scratch else REGISTERED_STEPS,
            "train_args": train, "eval_args": evaluate, "counts_as_result": not scratch}


def ensure_final_adapter(out_dir: str | Path, hub=None, steps: int = REGISTERED_STEPS) -> dict:
    """The final (step 30) adapter of a finished, non-pilot run must be on disk before it is evaluated. A fresh runtime
    takes the summary and the adapter from the run's Hub folder. Returns the training summary."""
    import json
    import tempfile
    out = Path(out_dir)
    summary_path = out / "train_summary.json"
    if not summary_path.exists() and hub is not None:
        with tempfile.TemporaryDirectory() as tmp:
            got = hub.api.hf_hub_download(hub.repo_id, hub.remote_path("train_summary.json"), repo_type="model", local_dir=tmp)
            out.mkdir(parents=True, exist_ok=True)
            summary_path.write_bytes(Path(got).read_bytes())
    if not summary_path.exists():
        raise FileNotFoundError(f"no train_summary.json in {out} (train the run first)")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("scratch") or summary.get("counts_as_result") is False:
        raise ValueError("this is a timing pilot: it is never evaluated and never counted as a result")
    if not summary.get("finished") or summary.get("steps_done") != steps:
        raise ValueError(f"run is not finished: {summary.get('steps_done')} of {steps} steps; train again to resume it")
    weights = out / "adapter" / "adapter_model.safetensors"
    if not weights.exists() and hub is not None:
        hub.download_prefix("adapter", out / "adapter")
    if not weights.exists() or not (out / "adapter" / "adapter_config.json").exists():
        raise FileNotFoundError(f"final adapter missing in {out / 'adapter'}")
    return summary


def pilot_projection(log: list[dict], steps: int = REGISTERED_STEPS) -> dict:
    """Extrapolate a 30-step run from the pilot's step times. Illustrative only: two steps, and it is not a result."""
    if not log:
        raise ValueError("empty log")
    per_step = sum(r["sampling_s"] + r["update_s"] for r in log) / len(log)
    peaks = [r["peak_gpu_gb"] for r in log if r.get("peak_gpu_gb") is not None]
    return {"steps_timed": len(log), "mean_sampling_s": round(sum(r["sampling_s"] for r in log) / len(log), 1),
            "mean_update_s": round(sum(r["update_s"] for r in log) / len(log), 1), "seconds_per_step": round(per_step, 1),
            "peak_gpu_gb": max(peaks) if peaks else None, "projected_hours_30_steps": round(per_step * steps / 3600, 2),
            "note": "ILLUSTRATIVE extrapolation from the timing pilot; the pilot is never counted as a result"}
