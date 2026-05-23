# Tomorrow Setup

Fresh MI300X instance setup. Do not store the public IP here. Use the provider UI.

## 1. SSH

```bash
ssh -o StrictHostKeyChecking=accept-new root@<PUBLIC_IP>
```

Check:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 root@<PUBLIC_IP> "uname -a"
```

## 2. Update And Reboot

```bash
DEBIAN_FRONTEND=noninteractive apt-get update
DEBIAN_FRONTEND=noninteractive apt-get upgrade -y
reboot
```

Wait:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 root@<PUBLIC_IP> "echo ready"
```

## 3. GPU Checks

```bash
rocm-smi
/opt/rocm/bin/hipcc --version
python3 --version
```

Expected: MI300X visible, Python 3.12 on Ubuntu 24.04 image. ROCm may be 7.0 or 7.2 depending on the image.

## 4. Venv

```bash
DEBIAN_FRONTEND=noninteractive apt-get install -y python3.12-venv
python3 -m venv --clear /root/hrm-venv
/root/hrm-venv/bin/python -m pip install --upgrade pip setuptools wheel
```

## 5. PyTorch ROCm And HF Stack

Pick the PyTorch wheel that matches `/opt/rocm/bin/hipcc --version`.

For ROCm 7.2:

```bash
/root/hrm-venv/bin/python -m pip install torch==2.12.0+rocm7.2 --index-url https://download.pytorch.org/whl/rocm7.2
```

For ROCm 7.0:

```bash
/root/hrm-venv/bin/python -m pip install torch==2.10.0+rocm7.0 --index-url https://download.pytorch.org/whl/rocm7.0
```

Then install the HF stack:

```bash
/root/hrm-venv/bin/python -m pip install transformers==5.9.0 accelerate safetensors datasets
```

Verify:

```bash
/root/hrm-venv/bin/python - <<'PY'
import torch
print('torch', torch.__version__)
print('hip', torch.version.hip)
print('cuda_available', torch.cuda.is_available())
print('device_count', torch.cuda.device_count())
if torch.cuda.is_available():
    print('device', torch.cuda.get_device_name(0))
    x = torch.ones((2, 2), device='cuda', dtype=torch.bfloat16)
    print('bf16_sum', x.sum().item())
PY
```

## 6. Clone And Branches

```bash
git clone https://github.com/sapientinc/HRM-Text.git /root/HRM-Text
cd /root/HRM-Text
git remote add fork https://github.com/beiyonder/HRM-Text.git || true
git fetch fork
```

For experiment notes/scripts:

```bash
git switch mi300x-experiments || git switch -c mi300x-experiments fork/mi300x-experiments
```

For the ROCm fallback PR branch:

```bash
git switch rocm-sdpa-fallback || git switch -c rocm-sdpa-fallback fork/rocm-sdpa-fallback
```

## 7. HF Smoke Test

```bash
/root/hrm-venv/bin/python - <<'PY'
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_id = 'sapientinc/HRM-Text-1B'
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).cuda().eval()

prompt = '<|im_start|><|quad_end|><|object_ref_end|>What is 2+2?<|im_end|>'
inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
inputs['token_type_ids'] = torch.ones_like(inputs['input_ids'])

with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
print(tokenizer.decode(out[0], skip_special_tokens=False))
PY
```

## 8. Baseline Eval

```bash
mkdir -p /root/hrm-results
/root/hrm-venv/bin/python /root/HRM-Text/experiments/mi300x/eval_hrm_reasoning.py \
  --task gsm8k \
  --condition synth_cot \
  --limit 25 \
  --max-new-tokens 256 \
  --out /root/hrm-results/gsm8k_synth_cot_25.json
```

## 9. Tiny SFT Smoke

```bash
mkdir -p /root/hrm-sft
/root/hrm-venv/bin/python /root/HRM-Text/experiments/mi300x/sft_hrm_gsm8k.py \
  --mode direct_final \
  --train-limit 256 \
  --max-length 384 \
  --batch-size 4 \
  --steps 20 \
  --lr 1e-5 \
  --out-dir /root/hrm-sft/gsm8k_direct_20
```

## Gotchas

- Use `openai/gsm8k`, not old `gsm8k`.
- `eulalp/MATH` exposed only `train` in this env. Do not treat it as held-out.
- Always pass `token_type_ids` during HRM-Text prompt prefill.
- Use HF Transformers for real work on AMD.
