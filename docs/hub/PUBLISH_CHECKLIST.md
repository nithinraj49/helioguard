# Hugging Face publish checklist (adapters)

Nothing has been uploaded. This list is for you to follow by hand; the cards in this folder are drafts. Do not publish anything until the repository's own release items are settled (`docs/release_audit.md`).

## Upload only these files
Per adapter, exactly three files:

| File | Source | Check before upload |
|---|---|---|
| `adapter_config.json` | the adapter folder | `base_model_name_or_path` is `Qwen/Qwen2.5-1.5B-Instruct`, **not a local or Drive path** (search it for `/content`, `/Users`, `C:\`, `drive`) |
| `adapter_model.safetensors` | the adapter folder | SFT adapter: **73,911,112 bytes**. Write down the size of each GVPO adapter too; they should match the SFT size because the LoRA shapes are identical, but confirm |
| `README.md` | this folder (`sft_adapter_README.md` or `gvpo_arm_a_README.md`), copied and renamed | replaces the auto-generated PEFT `README.md`; replace the `<this-repo>` and `<sft-adapter-repo>` placeholders with the real repo ids |

Layout:
- **SFT repo:** the three files at the repo root.
- **GVPO repo:** `README.md` at the root, and `seed0/`, `seed1/`, `seed2/` each with `adapter_config.json` and `adapter_model.safetensors` (the card's loading snippet uses `subfolder="seed0"`).

Use **new repositories** for the release (suggested names: `<user>/helioguard-sft-1p5b-adapter`, `<user>/helioguard-gvpo-arm-a-adapters`). Do **not** make the existing private run repos public: `Nithin2999/helioguard-sft-1p5b` and
`Nithin2999/helioguard-gvpo-1p5b` hold checkpoints, optimizer state, logs and evaluation files.

## Never upload
- `state.pt` (it holds the optimizer state, scaler state and RNG states, and the full training log)
- any `checkpoints/` folder (`latest/`, `old/`, `tmp/`), any `optimizer*` file, any `*.pt`, `*.pth`, `*.bin` or `*.ckpt`
- `.env`, any `.env.*` file, tokens or key files (`HF_TOKEN`, GitHub tokens, Space-Track credentials)
- `.cache/` (raw Space-Track downloads), `results/phase6/local/`, the raw `A_seed*/` run folders (they contain episode logs), `data/sft/train_traces.jsonl`, notebook outputs
- the merged SFT-plus-base model weights (publish adapters only)
- anything else not in the three-file table above

## Before pressing publish
1. List the folder you are about to upload and confirm it contains only the files above (`ls -l` or `dir`); no hidden files.
2. Open `adapter_config.json` and confirm no local path or user name appears.
3. Create each repo with the visibility you intend (private first), upload, then open the repo page signed out and re-read the card.
4. Check the card front matter (`license: apache-2.0`, `base_model: Qwen/Qwen2.5-1.5B-Instruct`) and that the **negative-result wording** is intact: SFT "Gate B failed, only matches the rule-based plan"; GVPO "no demonstrated improvement".
5. Check the NRLMSIS non-commercial note and the Space-Track note are still in each card, and `LICENSE` and `THIRD_PARTY.md` exist in the GitHub repository the cards link to.
6. Use your own token from the environment (never paste it into a notebook or a file); revoke any token you no longer need after uploading.
