import argparse
import json
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer


CONDITIONS = {
    "direct_final": "<|object_ref_start|>",
    "cot": "<|object_ref_end|>",
    "synth_cot": "<|quad_end|><|object_ref_end|>",
}


def extract_answer(text: str) -> str:
    tail = text.split("####")[-1]
    matches = re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", tail)
    if not matches:
        raise ValueError(f"no numeric answer in: {text[:200]}")
    return matches[-1].replace(",", "")


def build_response(mode: str, answer: str) -> str:
    final = extract_answer(answer)
    if mode == "direct_final":
        return final
    solution = answer.replace("####", "Final answer:").strip()
    if "Final answer:" not in solution:
        solution = f"{solution}\nFinal answer: {final}"
    return solution


def encode_example(tokenizer, mode: str, item: dict, max_length: int):
    condition = CONDITIONS[mode]
    prompt = f"<|im_start|>{condition}{item['question'].strip()}\nAnswer the problem.<|im_end|>"
    response = build_response(mode, item["answer"]) + tokenizer.eos_token

    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    response_ids = tokenizer(response, add_special_tokens=False)["input_ids"]
    input_ids = (prompt_ids + response_ids)[:max_length]

    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = [-100] * prompt_len + input_ids[prompt_len:]
    token_type_ids = [1] * prompt_len + [0] * (len(input_ids) - prompt_len)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "token_type_ids": token_type_ids,
        "attention_mask": [1] * len(input_ids),
    }


def collate(batch, pad_token_id: int):
    max_len = max(len(x["input_ids"]) for x in batch)
    out = {"input_ids": [], "labels": [], "token_type_ids": [], "attention_mask": []}
    for item in batch:
        pad = max_len - len(item["input_ids"])
        out["input_ids"].append(item["input_ids"] + [pad_token_id] * pad)
        out["labels"].append(item["labels"] + [-100] * pad)
        out["token_type_ids"].append(item["token_type_ids"] + [0] * pad)
        out["attention_mask"].append(item["attention_mask"] + [0] * pad)
    return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="sapientinc/HRM-Text-1B")
    parser.add_argument("--mode", choices=sorted(CONDITIONS), required=True)
    parser.add_argument("--train-limit", type=int, default=512)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw = load_dataset("openai/gsm8k", "main", split="train")
    raw = raw.select(range(min(args.train_limit, len(raw))))
    encoded = [encode_example(tokenizer, args.mode, x, args.max_length) for x in raw]
    loader = DataLoader(
        encoded,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
    )

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    step = 0
    losses = []
    while step < args.steps:
        for batch in loader:
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            losses.append(float(loss.detach().cpu()))
            if step == 1 or step % 10 == 0:
                print(json.dumps({"step": step, "loss": losses[-1]}))
            if step >= args.steps:
                break

    elapsed = time.perf_counter() - started
    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    summary = {
        "mode": args.mode,
        "steps": step,
        "train_limit": len(encoded),
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "lr": args.lr,
        "elapsed_sec": elapsed,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
    }
    (args.out_dir / "sft_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary}))


if __name__ == "__main__":
    main()
