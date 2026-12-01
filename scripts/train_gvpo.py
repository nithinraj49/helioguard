"""GVPO / GRPO training from the SFT model. Resumable: run the same command again to continue.

    python scripts/train_gvpo.py configs/gvpo_smoke_0p5b.json                      # CPU smoke test
    python scripts/train_gvpo.py configs/gvpo_1p5b.json --arm A --seed 0           # arm A (GVPO, step+final), seed 0
    python scripts/train_gvpo.py configs/gvpo_1p5b.json --arm B --seed 1           # arm B (GRPO baseline)
    python scripts/train_gvpo.py configs/gvpo_1p5b.json --arm C --seed 2           # arm C (GVPO, outcome-only)
    ... --hub-repo user/repo --hub-subdir runs/A_seed0   (private; token from HF_TOKEN; one folder per arm and seed)
    python scripts/train_gvpo.py configs/gvpo_1p5b.json --arm A --seed 0 --scratch ...   # 2-step timing pilot, never a result

The steps, group size, learning rate and beta are pre-registered (docs/phase6_gvpo_gates.md); they cannot be changed here.
The timing pilot (--scratch) is arm A, seed 0 only, must write under 'scratch' folders locally and on the Hub, runs 2 steps,
is marked counts_as_result=false in its summary, and is refused by the evaluation step.
"""
import argparse
import json
from pathlib import Path

from helioguard.gvpo_run import ARMS, PILOT_STEPS, pilot_projection, run_training
from verispace_engine.gvpo import load_gvpo_config

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--arm", choices=sorted(ARMS), help="A: GVPO step+final, B: GRPO step+final, C: GVPO outcome-only")
    p.add_argument("--algo", choices=["gvpo", "grpo"], help="smoke tests only; use --arm for registered runs")
    p.add_argument("--reward", choices=["total_return", "final_reward"], help="smoke tests only; use --arm for registered runs")
    p.add_argument("--seed", type=int)
    p.add_argument("--init-adapter", help="SFT adapter folder (merged into the base; it is the reference policy)")
    p.add_argument("--checkpoint-dir")
    p.add_argument("--out-dir")
    p.add_argument("--scratch", action="store_true", help="2-step timing pilot (arm A, seed 0); separate folders; not a result")
    p.add_argument("--hub-repo", help="private Hub repo: mirror checkpoints, resume from it (token from HF_TOKEN)")
    p.add_argument("--hub-subdir", default="", help="folder inside the Hub repo, one per arm and seed (e.g. runs/A_seed0)")
    a = p.parse_args()

    if a.arm and (a.algo or a.reward):
        p.error("--arm already sets the algorithm and the reward; do not combine it with --algo or --reward")
    over = {k: v for k, v in (("seed", a.seed), ("init_adapter", a.init_adapter), ("checkpoint_dir", a.checkpoint_dir),
                              ("out_dir", a.out_dir)) if v is not None}
    if a.arm:
        over.update(ARMS[a.arm])
    else:
        over.update({k: v for k, v in (("algo", a.algo), ("reward", a.reward)) if v is not None})
    if a.scratch:
        seed = a.seed if a.seed is not None else 0
        if (a.arm, seed) != ("A", 0):
            p.error("the timing pilot is arm A, seed 0 only")
        folders = [over.get("out_dir", ""), over.get("checkpoint_dir", "")]
        if not all("scratch" in f for f in folders) or not a.hub_subdir.startswith("scratch/"):
            p.error("the timing pilot must write to folders with 'scratch' in the name and to a Hub folder under scratch/")
        over.update(steps=PILOT_STEPS, extra={"scratch": True})
    elif a.hub_subdir.startswith("scratch"):
        p.error("a registered run cannot write to the scratch folder")
    cfg = load_gvpo_config(a.config, **over)
    hub = None
    if a.hub_repo:
        from verispace_engine.hub import HubSync
        hub = HubSync(a.hub_repo, subdir=a.hub_subdir)        # fails here, not 25 minutes in, if the token or repo is wrong
    s = run_training(cfg, hub=hub)
    print(json.dumps({k: s[k] for k in ("algo", "reward", "training_seed", "steps_done", "steps_total", "resumed_from",
                                        "first_mean_reward", "last_mean_reward", "finished", "counts_as_result")}, indent=2))
    if a.scratch:
        log = [json.loads(x) for x in (Path(cfg.out_dir) / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
        print("TIMING PILOT (not a result):", json.dumps(pilot_projection(log), indent=2))
