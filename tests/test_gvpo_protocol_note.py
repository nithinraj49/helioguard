"""The dated protocol-event note for the Colab crash is in the pre-registration, and no gate text was touched by it."""
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_gates_doc_records_the_crash_and_the_fix_without_changing_a_gate():
    text = (ROOT / "docs" / "phase6_gvpo_gates.md").read_text(encoding="utf-8")
    sec = " ".join(text[text.index("## 10."):].split())
    for needle in ("Protocol event", "step 10", "arm A, seed 0", "step-9 checkpoint", "No inf checks were recorded", "No gate",
                   "no_update_steps"):
        assert needle in sec, needle


def test_gates_and_hyperparameters_are_unchanged_by_the_fix():
    from verispace_engine.gvpo import load_gvpo_config
    cfg = load_gvpo_config(ROOT / "configs" / "gvpo_1p5b.json")
    assert (cfg.group_size, cfg.tasks_per_step, cfg.steps, cfg.lr, cfg.warmup_steps, cfg.beta, cfg.kl_coef) == (8, 2, 30, 5e-5, 3, 0.1, 0.04)
    text = (ROOT / "docs" / "phase6_gvpo_gates.md").read_text(encoding="utf-8")
    gates = text[text.index("## 7. Gates"):text.index("## 8.")]
    for needle in ("at least 40%", "0.90", "+0.743", "24%", "G0 to G5 all hold"):
        assert needle in gates or needle in text, needle
