# Next Actions

Current rebuilt instance status, 2026-05-23:

- ROCm: `7.0.51831`
- PyTorch: `2.10.0+rocm7.0`
- Transformers: `5.9.0`
- HF smoke, tiny eval, and tiny SFT pass.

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
