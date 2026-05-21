import argparse
import json
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


CONDITIONS = {
    "direct": "<|object_ref_start|>",
    "cot": "<|object_ref_end|>",
    "synth_cot": "<|quad_end|><|object_ref_end|>",
}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def extract_last_number(text: str) -> str | None:
    matches = re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", text)
    if not matches:
        return None
    return matches[-1].replace(",", "")


def extract_boxed_text(text: str) -> str | None:
    matches = re.findall(r"\\boxed\{([^}]*)\}", text)
    if not matches:
        return None
    return matches[-1].strip()


def extract_numeric_answer(text: str) -> str | None:
    boxed = extract_boxed_text(text)
    if boxed is not None:
        boxed_number = extract_last_number(boxed)
        return boxed_number or normalize_text(boxed)
    return extract_last_number(text)


def gsm8k_answer(text: str) -> str | None:
    if "####" in text:
        return extract_last_number(text.split("####")[-1])
    return extract_last_number(text)


def math_answer(text: str) -> str | None:
    boxed = extract_boxed_text(text)
    if boxed is not None:
        return normalize_text(boxed)
    return extract_last_number(text) or normalize_text(text)


def arc_answer(text: str) -> str | None:
    boxed = extract_boxed_text(text)
    if boxed is not None:
        match = re.search(r"\b([A-D])\b", boxed.upper())
        if match:
            return match.group(1)

    upper = text.upper()
    for pattern in (
        r"(?:CORRECT ANSWER IS|ANSWER IS|ANSWER:)\s*(?:\*\*)?([A-D])\b",
        r"\*\*([A-D])\s*[\.)]",
        r"(?:^|\n)\s*([A-D])\s*[\.)]",
    ):
        match = re.search(pattern, upper)
        if match:
            return match.group(1)

    match = re.search(r"\b([A-D])\s*[\.)]", upper)
    return match.group(1) if match else None


def make_prompt(condition: str, task: str, item: dict) -> tuple[str, str | None]:
    if task == "gsm8k":
        query = item["question"].strip() + "\nAnswer with the final number."
        gold = gsm8k_answer(item["answer"])
    elif task == "math":
        query = item["problem"].strip() + "\nAnswer with the final result."
        gold = math_answer(item["solution"])
    elif task == "arc_challenge":
        labels = item["choices"]["label"]
        texts = item["choices"]["text"]
        choices = "\n".join(f"{label}. {text}" for label, text in zip(labels, texts))
        query = f"{item['question'].strip()}\n{choices}\nAnswer with only the letter."
        gold = item["answerKey"].strip().upper()
    else:
        raise ValueError(f"unsupported task: {task}")

    prompt = f"<|im_start|>{CONDITIONS[condition]}{query}<|im_end|>"
    return prompt, gold


def load_items(task: str, limit: int, split: str):
    if task == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split=split)
    elif task == "math":
        ds = load_dataset("eulalp/MATH", split=split)
    elif task == "arc_challenge":
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=split)
    else:
        raise ValueError(f"unsupported task: {task}")
    return list(ds.select(range(min(limit, len(ds)))))


def is_correct(task: str, pred: str, gold: str | None) -> bool:
    if gold is None:
        return False
    if task == "arc_challenge":
        return arc_answer(pred) == gold
    if task == "gsm8k":
        return extract_numeric_answer(pred) == gold
    if task == "math":
        pred_answer = math_answer(pred)
        return pred_answer == gold or normalize_text(str(gold)) in normalize_text(pred)
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="sapientinc/HRM-Text-1B")
    parser.add_argument("--task", choices=["gsm8k", "math", "arc_challenge"], required=True)
    parser.add_argument("--condition", choices=sorted(CONDITIONS), default="synth_cot")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    items = load_items(args.task, args.limit, args.split)

    results = []
    correct = 0
    started = time.perf_counter()
    for idx, item in enumerate(items):
        prompt, gold = make_prompt(args.condition, args.task, item)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        inputs["token_type_ids"] = torch.ones_like(inputs["input_ids"])
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        generated = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        ok = is_correct(args.task, generated, gold)
        correct += int(ok)
        row = {"idx": idx, "gold": gold, "correct": ok, "prediction": generated}
        results.append(row)
        print(json.dumps(row, ensure_ascii=False))

    elapsed = time.perf_counter() - started
    summary = {
        "model": args.model,
        "task": args.task,
        "condition": args.condition,
        "split": args.split,
        "limit": len(items),
        "correct": correct,
        "accuracy": correct / len(items) if items else 0.0,
        "elapsed_sec": elapsed,
    }
    print(json.dumps({"summary": summary}, ensure_ascii=False))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
