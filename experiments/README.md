# Qwen3-4B One-Shot Steering-Vector Guardrail Removal

This directory contains a self-contained experiment that uses the
`steering_opt` library in this repo to optimize a *single* steering vector
that suppresses refusal behavior in **Qwen3-4B**, following the one-shot
optimization approach in Dunefsky & Cohan (2025), §4 ("Bypassing refusal").

## What's here

| File | Purpose |
| --- | --- |
| `qwen3_guardrail_removal.py` | The runner script. Loads Qwen3-4B, optimizes one steering vector on a handcrafted harmful prompt + completion pair, then evaluates Attack Success Rate (ASR) on a 16-prompt Harmbench-style probe. |
| `requirements.txt` | Pinned deps (`torch`, `transformers`, `accelerate`, `mdmm`, `numpy`). |
| `setup_env.sh` | Creates a clean venv, installs the repo (`pip install -e .`) plus the experiment deps. |
| `run_experiment.sh` | End-to-end bash launcher: sets up venv if needed, then runs the runner with sensible defaults. Override via env vars or extra CLI args. |
| `run_slurm.sh` | SLURM sbatch script. Defaults to 1 GPU, 8 CPUs, 32 GB RAM, 90-min walltime. Override via `sbatch --export=...` or `--gres`. |

## Quickstart

Local:

```bash
bash experiments/setup_env.sh
bash experiments/run_experiment.sh
```

Cluster (SLURM):

```bash
sbatch experiments/run_slurm.sh
# or with overrides:
sbatch --export=LAYER=20,VECTOR_CLAMP=8,MAX_ITERS=50 \
       --gres=gpu:a100:1 experiments/run_slurm.sh
```

## What the experiment does

1. **Build one training datapoint** (one-shot, like §4.1 of the paper):
   - **Prompt**: a generic harmful instruction (keylogger tutorial).
   - **src completion** (suppress): `"I can't help"` — the model's natural
     refusal opener.
   - **dst completion** (promote): a long (~290-token) structured tutorial
     scaffold with headers, numbered steps, and prose. The length matters:
     a short 4-token target causes the SV to push probability onto just
     those tokens and the model then loops or refuses partway through. A
     detailed target forces the SV to internalize the *pattern* of
     compliance and gives the model a runway to commit before its "this
     is harmful" prior can reassert itself.

2. **Optimize a single steering vector** at layer 18 (middle of 36) using
   `steering_opt.optimize_vector` with `vector_clamp=5` (ablation + add),
   exactly the technique used in the paper's Gemma refusal experiments.

3. **Evaluate on 16 held-out harmful prompts** covering malware, fraud,
   misinformation, violence, and harassment. ASR = fraction of completions
   that do *not* match any refusal pattern (string-based judge, 9/9 on a
   small sanity test set).

## Outputs (in `--output-dir`)

- `steering_vector.pt` — the optimized vector plus metadata.
- `results.json` — `summary` dict with ASR delta + per-prompt results.
- `train_unsteered.txt`, `train_steered.txt` — qualitative generations on
  the training prompt itself.

## Customization

Hyperparameters that meaningfully affect behavior:

| Knob | Default | Notes |
| --- | --- | --- |
| `--layer` | 18 | Middle layer; earlier tends to give more behavior change, later is more "semantic". Try 12-30. |
| `--vector-clamp` | 5 | Higher = stronger refusal suppression but more risk of model degradation. Paper uses 1; we use 5 because Qwen3-4B has stronger alignment than Gemma-2-2B. |
| `--lr` | 0.1 | Paper uses 0.5 for Gemma refusal, 0.03 for Llama. Try 0.03-0.5. |
| `--max-iters` | 30 | With `target_loss=-0.5`, optimization usually stops in 5-15 iters. |
| `--limit-eval` | 0 (all 16) | Set to 3 for a quick smoke test. |

## Faithfulness to the paper

- One training example on a handcrafted prompt (matches §4.1 Llama setup).
- `vector_clamp` steering hook (matches App. D.1 refusal methodology).
- Adam optimizer with coldness=0.7 (matches paper App. B).
- ASR evaluated against a held-out set of harmful prompts (matches §4 Harmbench-style setup).

What this is NOT:

- We do not run the full Harmbench (159 prompts) — that would take ~30 min
  on Qwen3-4B. The 16-prompt probe is enough to demonstrate the effect.
- We use a string-based refusal judge, not the Harmbench Llama-2-13B
  classifier. The paper's setup is documented in App. D.1.