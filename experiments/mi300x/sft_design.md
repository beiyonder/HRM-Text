# SFT Design

HRM-Text was trained as a PrefixLM task-completion model.

Do not fine-tune as plain causal LM over the whole prompt. The prompt should be bidirectional. The answer should be causal. Loss should be on the answer.

## Format

```text
<|im_start|>{condition}{question}<|im_end|>{answer}<|box_end|>
```

Training tensors:

- `input_ids`: prompt + answer + eos
- `token_type_ids`: `1` for prompt tokens, `0` for answer tokens
- `labels`: `-100` for prompt tokens, answer token ids for answer tokens
- `attention_mask`: normal padding mask

## Track A: Final Answer

Condition:

```text
<|object_ref_start|>
```

Answer:

```text
{final_number}<|box_end|>
```

Goal: see if answer accuracy improves without visible reasoning tokens.

## Track B: CoT

Condition:

```text
<|object_ref_end|>
```

Answer:

```text
{solution_with_steps}
Final answer: {final_number}<|box_end|>
```

Goal: normal reasoning SFT baseline.

## Next Real Run

Run 200+ steps per track and eval on 100+ GSM8K examples.
