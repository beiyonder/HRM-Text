# Results Summary

## Inference

Warmed HF generation on MI300X:

| Case | Input Tokens | New Tokens | Batch | Speed | Peak Alloc |
| --- | ---: | ---: | ---: | ---: | ---: |
| short | 68 | 32 | 1 | 15.3 tok/s | 2.35 GB |
| medium | 516 | 32 | 1 | 15.46 tok/s | 2.71 GB |
| long | 2052 | 32 | 1 | 14.72 tok/s | 3.87 GB |
| near max | 3588 | 16 | 1 | 12.77 tok/s | 5.08 GB |
| short batch | 68 | 32 | 4 | 61.43 tok/s | 2.61 GB |
| short batch | 68 | 32 | 8 | 124.12 tok/s | 2.86 GB |

## Training Probe

| Case | Tokens | Peak Alloc |
| --- | ---: | ---: |
| backward `512 x batch 1` | 516 | 6.09 GB |
| backward `512 x batch 4` | 2064 | 15.12 GB |
| backward `2048 x batch 1` | 2052 | 15.52 GB |
| AdamW step `512 x batch 4` | 2064 | 15.05 GB |
| AdamW step `2048 x batch 1` | 2052 | 19.95 GB |

Full SFT is feasible on one MI300X. LoRA is trivial. From-scratch pretraining is not realistic on one GPU.

## Baseline Eval

- GSM8K `synth_cot`, first 25 test examples, `max_new_tokens=256`: `17/25`, `68%` after parser fix.
- ARC-Challenge `synth_cot`, first 25 test examples, `max_new_tokens=64`: `12/25`, `48%`.
- MATH train smoke `synth_cot`, first 10 train examples, `max_new_tokens=256`: `6/10`. Not a benchmark.
- GSM8K condition check on first 10 test examples: `direct=5/10`, `cot=6/10`, `synth_cot=6/10`.

## Tiny SFT Pilots

- Direct-final SFT: 20 steps, train-limit 256, batch 4, max length 384, lr `1e-5`, elapsed `9.0s`, loss `0.50 -> 0.37`. Eval first 10 GSM8K direct stayed `5/10`.
- CoT SFT: 20 steps, train-limit 256, batch 2, max length 768, lr `1e-5`, elapsed `8.9s`, loss `1.05 -> 1.03`. Eval first 10 GSM8K cot stayed `6/10`.

These were pipeline tests. Too small to judge quality.

## 2026-05-23 Rebuild Smoke

New image had ROCm `7.0.51831`. Working stack:

- `torch 2.10.0+rocm7.0`
- `transformers 5.9.0`
- GPU: `AMD Instinct MI300X VF`

Smoke results:

- HF inference passed with `sapientinc/HRM-Text-1B`, `attn_impl=sdpa`.
- GSM8K `synth_cot`, first 5 test examples, `max_new_tokens=128`: `3/5`.
- Direct-final SFT smoke, 5 steps, train-limit 64: loss `0.501 -> 0.156`.

## 200-Step GSM8K SFT Pair

Same first 100 GSM8K test examples.

| Model | Prompt | Accuracy |
| --- | --- | ---: |
| Base | direct | 69/100 |
| Direct-final SFT 200 | direct | 67/100 |
| Base | cot | 75/100 |
| CoT SFT 200 | cot | 77/100 |

Training runs:

- Direct-final SFT: 200 steps, train-limit 1024, batch 8, max length 384, lr `1e-5`, loss `0.367 -> 0.103`, elapsed `49.5s`.
- CoT SFT: 200 steps, train-limit 1024, batch 4, max length 768, lr `1e-5`, loss `1.433 -> 0.524`, elapsed `50.6s`.

Early read: CoT SFT helped a bit on GSM8K. Direct-final SFT hurt a bit. This does not kill the latent-answer idea, but the first crude direct-final setup is not enough.
