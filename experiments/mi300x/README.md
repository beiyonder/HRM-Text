# MI300X HRM-Text Notes

These notes/scripts came from a quick MI300X exploration session.

## State

- HF `sapientinc/HRM-Text-1B` works on AMD MI300X through Transformers.
- Tested stack: `torch 2.12.0+rocm7.2`, `transformers 5.9.0`.
- HF attention implementation: `sdpa`.
- Max context: 4096.
- Repo-native FlashAttention 3 path is CUDA/Hopper oriented.
- The SDPA fallback PR is only an eager/import fallback, not a fast ROCm backend.

## PR

- Upstream PR: https://github.com/sapientinc/HRM-Text/pull/5
- Branch: `beiyonder:rocm-sdpa-fallback`

## Main Hypothesis

HRM-Text was trained as a PrefixLM task-completion model, not a raw next-token base model.

Test whether it benefits more from:

1. final-answer focused SFT, where reasoning should stay more internal
2. visible CoT SFT, where reasoning is externalized as tokens

Same data. Same train budget. Same eval.

## Results So Far

See `results_summary.md`.

## Scripts

- `eval_hrm_reasoning.py`: quick GSM8K / ARC-Challenge / MATH-smoke eval harness.
- `sft_hrm_gsm8k.py`: tiny full-SFT pilot script for GSM8K.
