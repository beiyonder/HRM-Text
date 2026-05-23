# Next Actions

Current rebuilt instance status, 2026-05-23:

- ROCm: `7.0.51831`
- PyTorch: `2.10.0+rocm7.0`
- Transformers: `5.9.0`
- HF smoke, tiny eval, and tiny SFT pass.
- 200-step SFT pair also completed. Results: base direct `69/100`, direct-final SFT `67/100`, base CoT `75/100`, CoT SFT `77/100`.

## Zoomed-Out Plan

Treat the GSM8K SFT work as practical checkpoint tuning, not as a clean architecture test. The architecture question needs matched from-scratch ablations.

Two tracks now:

- Practical MI300X track: make HRM-Text inference, eval, and SFT reproducible on AMD; collect speed/memory; improve prompt/SFT recipes.
- Scientific HRM track: reproduce or design small symbolic from-scratch tests with HRM vs matched Transformer baselines.

## Next Practical Hypothesis Check

The first crude GSM8K run favors visible CoT. Need test if direct-final failed because of the idea or because of setup.

Try:

- Direct-final with lower lr, e.g. `3e-6`.
- Direct-final with `synth_cot` condition but final-only target.
- More than 200 steps with validation checkpoints.
- A non-GSM8K symbolic/reasoning dataset where final answers are easy to verify.

## Architecture Test Later

Use tasks like Sudoku, maze pathfinding, ARC-style grids, graph traversal, synthetic arithmetic, program execution traces, or toy formal proof tasks. Keep data, objective, tokens, compute, and eval matched across HRM and Transformer.

## Larger Cheap SFT Pilots

```bash
/root/hrm-venv/bin/python /root/HRM-Text/experiments/mi300x/sft_hrm_gsm8k.py \
  --mode direct_final \
  --train-limit 1024 \
  --max-length 384 \
  --batch-size 8 \
  --steps 200 \
  --lr 1e-5 \
  --out-dir /root/hrm-sft/gsm8k_direct_200

/root/hrm-venv/bin/python /root/HRM-Text/experiments/mi300x/sft_hrm_gsm8k.py \
  --mode cot \
  --train-limit 1024 \
  --max-length 768 \
  --batch-size 4 \
  --steps 200 \
  --lr 1e-5 \
  --out-dir /root/hrm-sft/gsm8k_cot_200
```

## Eval

```bash
/root/hrm-venv/bin/python /root/HRM-Text/experiments/mi300x/eval_hrm_reasoning.py \
  --model /root/hrm-sft/gsm8k_direct_200 \
  --task gsm8k \
  --condition direct \
  --limit 100 \
  --max-new-tokens 64 \
  --out /root/hrm-results/gsm8k_direct_sft200_100.json

/root/hrm-venv/bin/python /root/HRM-Text/experiments/mi300x/eval_hrm_reasoning.py \
  --model /root/hrm-sft/gsm8k_cot_200 \
  --task gsm8k \
  --condition cot \
  --limit 100 \
  --max-new-tokens 192 \
  --out /root/hrm-results/gsm8k_cot_sft200_100.json
```

## Fix Before Bigger Runs

- Better held-out MATH dataset.
- Multi-condition eval with one model load.
- Better fraction and boxed-LaTeX answer extraction.
- Result summarizer.
