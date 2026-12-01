"""Precheck for GVPO: how often does a group of 8 sampled attempts have identical rewards? (docs/phase6_gvpo_gates.md, section 4)

GVPO and GRPO both need groups whose rewards differ. This samples `attempts` episodes at temperature 0.7 for each of
100 fixed train tasks with the SFT model, appends every finished group to a JSONL file at once (resumable: finished
groups are skipped), and summarises. Gate G0: at least 40% of groups must have non-identical final rewards.
Run on Colab:  python scripts/gvpo_precheck.py --adapter <SFT adapter folder> --out <dir> [--hub-repo user/name]
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Callable, Sequence

from verispace_engine.gvpo import Episode

from .gvpo_gates import G0_MIN_INFORMATIVE

TOL = 1e-9
SFT_ADAPTER_BYTES = 73_911_112                 # adapter_model.safetensors of the registered SFT run (checked on restore)
SFT_ADAPTER_REPO = "Nithin2999/helioguard-sft-1p5b"
PRECHECK_REPO = "Nithin2999/helioguard-gvpo-1p5b"
EXPECTED_KEPT, EXPECTED_DROPPED = 800, 200     # SFT trace set and the tasks the expert got below 0.90 on (data card)


def select_tasks(task_ids: Sequence[str], n: int = 100, seed: int = 0) -> list[str]:
    """A fixed sample of train tasks (refuses anything that is not a train task id)."""
    bad = [t for t in task_ids if not t.startswith("train")]
    if bad:
        raise ValueError(f"not train tasks: {bad[:3]}")
    return sorted(random.Random(seed).sample(list(task_ids), n))


def load_groups(path: str | Path) -> list[dict]:
    p = Path(path)
    out = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:         # a half-written last line
                continue
    return out


def _spread(values: Sequence[float]) -> float:
    return max(values) - min(values)


def _std(values: Sequence[float]) -> float:
    m = sum(values) / len(values)
    return (sum((v - m) ** 2 for v in values) / len(values)) ** 0.5


def summarize_groups(groups: Sequence[dict]) -> dict:
    n = len(groups)
    if n == 0:
        raise ValueError("no groups")
    ident_final = [_spread(g["final_reward"]) < TOL for g in groups]
    ident_total = [_spread(g["total_return"]) < TOL for g in groups]
    only_step = [f and not t for f, t in zip(ident_final, ident_total)]
    samples = sum(len(g["final_reward"]) for g in groups)
    informative = 1 - sum(ident_final) / n
    # does step+final centre a group differently from outcome-only? (largest per-member difference of centred rewards)
    centre_diff = []
    for g in groups:
        cf = [x - sum(g["final_reward"]) / len(g["final_reward"]) for x in g["final_reward"]]
        ct = [x - sum(g["total_return"]) / len(g["total_return"]) for x in g["total_return"]]
        centre_diff.append(max(abs(a - b) for a, b in zip(cf, ct)))
    return {
        "groups": n, "samples": samples, "attempts_per_group": samples // n,
        "identical_final_reward": sum(ident_final), "fraction_identical_final_reward": sum(ident_final) / n,
        "fraction_informative_final_reward": informative,
        "identical_total_return": sum(ident_total), "fraction_identical_total_return": sum(ident_total) / n,
        "groups_where_only_step_rewards_differ": sum(only_step),
        "mean_within_group_std_final_reward": round(sum(_std(g["final_reward"]) for g in groups) / n, 4),
        "mean_within_group_std_total_return": round(sum(_std(g["total_return"]) for g in groups) / n, 4),
        "mean_final_reward": round(sum(sum(g["final_reward"]) for g in groups) / samples, 4),
        "valid_submission_rate": sum(sum(g["valid"]) for g in groups) / samples,
        "groups_where_centred_rewards_differ_by_over_0.05": sum(c > 0.05 for c in centre_diff),
        "gate_G0_threshold": G0_MIN_INFORMATIVE, "gate_G0_pass": bool(informative >= G0_MIN_INFORMATIVE),
    }


def _append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run_precheck(sample: Callable[[str, int], Sequence[Episode]], task_ids: Sequence[str], path: str | Path,
                 attempts: int = 8, hub=None, upload_every: int = 10) -> dict:
    """Sample every group not yet in `path`, append each as it finishes, upload every `upload_every` groups, summarise."""
    path = Path(path)
    done = {g["task_id"] for g in load_groups(path)}
    fresh = 0
    for tid in task_ids:
        if tid in done:
            continue
        t0 = time.time()
        eps = sample(tid, attempts)
        _append(path, {"task_id": tid, "final_reward": [e.final_reward for e in eps],
                       "total_return": [e.total_return for e in eps], "valid": [bool(e.valid) for e in eps],
                       "seconds": round(time.time() - t0, 2)})
        fresh += 1
        print(f"[precheck] {tid}: final rewards {[round(e.final_reward, 2) for e in eps]} "
              f"({len(done) + fresh}/{len(task_ids)} groups saved)", flush=True)
        if hub is not None and fresh % upload_every == 0:
            hub.upload({f"precheck/{path.name}": path}, f"precheck {len(done) + fresh}/{len(task_ids)}")
    summary = summarize_groups(load_groups(path))
    (path.parent / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if hub is not None:
        hub.upload({f"precheck/{path.name}": path, "precheck/summary.json": path.parent / "summary.json"}, "precheck summary")
    return summary


# --- adapter, resume and reporting (used by the Colab notebook and scripts/gvpo_precheck.py) --------------------
def verify_adapter(folder: str | Path, expected_bytes: int | None = None) -> int:
    """The SFT adapter must be on disk: config and weights present, weights of the expected size. Returns the size."""
    d = Path(folder)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not (d / name).is_file():
            raise FileNotFoundError(f"SFT adapter file missing: {d / name}")
    size = (d / "adapter_model.safetensors").stat().st_size
    if expected_bytes is not None and size != expected_bytes:
        raise ValueError(f"adapter_model.safetensors is {size:,} B, expected {expected_bytes:,} B: wrong or partial adapter")
    return size


def restore_sft_adapter(repo_id: str, dest: str | Path, expected_bytes: int | None = SFT_ADAPTER_BYTES, hub=None) -> dict:
    """Download the adapter/ folder of the SFT Hub repo into `dest`, then verify it (files present, size as expected)."""
    if hub is None:
        from verispace_engine.hub import HubSync
        hub = HubSync(repo_id, create=False)               # read only: never creates or changes the SFT repo
    files = hub.download_prefix("adapter", dest)
    size = verify_adapter(dest, expected_bytes)
    print(f"restored SFT adapter from {repo_id}: {len(files)} files, adapter_model.safetensors {size:,} B", flush=True)
    return files


def restore_precheck_progress(hub, path: str | Path) -> int:
    """On a fresh runtime, fetch the groups file from the Hub if the Hub has more finished groups than the local one."""
    path = Path(path)
    remote_name = f"precheck/{path.name}"
    if remote_name not in hub.list_files("precheck"):
        return len(load_groups(path))
    local_n = len(load_groups(path))
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        got = Path(hub.api.hf_hub_download(hub.repo_id, hub.remote_path(remote_name), repo_type="model", local_dir=tmp))
        remote_n = len(load_groups(got))
        if remote_n > local_n:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(got.read_bytes())
            print(f"resume: took {remote_n} finished groups from Hub {hub.repo_id} (local had {local_n})", flush=True)
            return remote_n
    return local_n


def load_kept_task_ids(traces_path: str | Path) -> set[str]:
    p = Path(traces_path)
    if not p.is_file():
        raise FileNotFoundError(f"SFT trace file not found: {p} (the notebook regenerates it)")
    return {json.loads(line)["task_id"] for line in p.read_text(encoding="utf-8").splitlines() if line.strip()}


def _brief(groups: Sequence[dict]) -> dict:
    n = len(groups)
    ident = sum(_spread(g["final_reward"]) < TOL for g in groups)
    return {"groups": n, "identical_final_reward": ident,
            "share_identical": None if n == 0 else round(ident / n, 4),
            "share_informative": None if n == 0 else round(1 - ident / n, 4),
            "mean_final_reward": None if n == 0 else round(sum(sum(g["final_reward"]) for g in groups)
                                                           / sum(len(g["final_reward"]) for g in groups), 4)}


def split_by_trace_membership(groups: Sequence[dict], kept_ids: set[str], all_train_ids: Sequence[str]) -> dict:
    """Descriptive only (G0 is unchanged): groups of tasks that were in the SFT trace set versus the tasks dropped from it."""
    dropped_ids = set(all_train_ids) - kept_ids
    return {"in_sft_traces": _brief([g for g in groups if g["task_id"] in kept_ids]),
            "dropped_from_sft_traces": _brief([g for g in groups if g["task_id"] in dropped_ids]),
            "kept_tasks": len(kept_ids & set(all_train_ids)), "dropped_tasks": len(dropped_ids),
            "matches_expected_800_200": len(kept_ids & set(all_train_ids)) == EXPECTED_KEPT
            and len(dropped_ids) == EXPECTED_DROPPED}


def build_report(groups: Sequence[dict], kept_ids: set[str], all_train_ids: Sequence[str],
                 peak_gpu_gb: float | None, session_seconds: float, fresh_groups: int) -> dict:
    summary = summarize_groups(groups)
    secs = [g["seconds"] for g in groups if "seconds" in g]
    return {"summary": summary, "split_descriptive": split_by_trace_membership(groups, kept_ids, all_train_ids),
            "timing": {"seconds_per_group_mean": round(sum(secs) / len(secs), 2) if secs else None,
                       "seconds_per_group_max": round(max(secs), 2) if secs else None,
                       "groups_timed": len(secs), "this_session_seconds": round(session_seconds, 1),
                       "groups_this_session": fresh_groups},
            "peak_gpu_memory_gb_this_session": None if peak_gpu_gb is None else round(peak_gpu_gb, 2)}


def format_report(r: dict) -> str:
    s, t, sp = r["summary"], r["timing"], r["split_descriptive"]
    gpu = r["peak_gpu_memory_gb_this_session"]
    lines = [
        "=== GVPO precheck report ===",
        f"groups: {s['groups']} x {s['attempts_per_group']} attempts ({s['samples']} episodes), valid-submission rate {s['valid_submission_rate']:.3f}",
        f"step time: {t['seconds_per_group_mean']} s per group (8 attempts, mean over {t['groups_timed']} groups; max {t['seconds_per_group_max']} s); "
        f"this session {t['this_session_seconds']} s for {t['groups_this_session']} new groups",
        f"peak GPU memory (this session): {'n/a' if gpu is None else f'{gpu} GB'}",
        f"groups with identical final rewards: {s['identical_final_reward']} of {s['groups']} ({s['fraction_identical_final_reward']:.1%}); "
        f"informative {s['fraction_informative_final_reward']:.1%}",
        f"groups with identical total_return: {s['identical_total_return']} of {s['groups']}; "
        f"outcome identical but step rewards differ: {s['groups_where_only_step_rewards_differ']}",
        f"mean within-group std: final reward {s['mean_within_group_std_final_reward']}, total_return {s['mean_within_group_std_total_return']}",
        f"split by SFT trace set (descriptive, not a gate; {sp['kept_tasks']} kept / {sp['dropped_tasks']} dropped train tasks"
        f"{'' if sp['matches_expected_800_200'] else ' - DOES NOT MATCH the expected 800 / 200'}):",
        f"  in the SFT traces: {sp['in_sft_traces']['groups']} groups, {sp['in_sft_traces']['identical_final_reward']} identical "
        f"(share {sp['in_sft_traces']['share_identical']}), mean final reward {sp['in_sft_traces']['mean_final_reward']}",
        f"  dropped tasks:     {sp['dropped_from_sft_traces']['groups']} groups, {sp['dropped_from_sft_traces']['identical_final_reward']} identical "
        f"(share {sp['dropped_from_sft_traces']['share_identical']}), mean final reward {sp['dropped_from_sft_traces']['mean_final_reward']}",
        f"G0 (>= {s['gate_G0_threshold']:.0%} of groups with non-identical final rewards): "
        f"{'PASS' if s['gate_G0_pass'] else 'FAIL'}  (informative share {s['fraction_informative_final_reward']:.1%})",
    ]
    if not s["gate_G0_pass"]:
        lines.append("G0 FAILED: do not start training. Report this result; a redesign needs a new dated section.")
    return "\n".join(lines)
