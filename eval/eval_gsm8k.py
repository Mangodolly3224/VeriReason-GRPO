import argparse
import copy
import json
import os
import re
from typing import Dict, List

from src.prompts import SYSTEM_PROMPT, format_chat_prompt, parse_gsm8k_solution
from src.verifiers.math_verifier import (
    answers_match,
    extract_answer_with_source,
    format_reward_func,
)

PROSE_CUE_RE = re.compile(
    r"(?:final answer(?:\s+is)?|answer(?:\s+is)?|makes a total of|"
    r"total(?:\s+\w+){0,2}\s+(?:is|of)|spent|paid|sold|left|equals|=)"
    r"\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*%?",
    re.IGNORECASE,
)
LAST_NUM_RE = re.compile(r"[+-]?\d[\d,]*(?:\.\d+)?")


def diagnostic_extract_answer(text: str) -> str:
    pred, src = extract_answer_with_source(text, allow_boxed_fallback=True)
    if src != "none":
        return pred
    cue_matches = PROSE_CUE_RE.findall(text)
    if cue_matches:
        return cue_matches[-1]
    num_matches = LAST_NUM_RE.findall(text)
    return num_matches[-1] if num_matches else ""


def _dtype_kwarg(dtype):
    import transformers

    major = int(transformers.__version__.split(".")[0])
    return {"dtype": dtype} if major >= 5 else {"torch_dtype": dtype}


def load_model_and_tokenizer(
    model_name: str,
    adapter_path: str = "",
    sft_adapter_path: str = "",
    load_in_4bit: bool = False,
):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if load_in_4bit and sft_adapter_path and adapter_path:
        raise ValueError(
            "Do not stack --sft-adapter and --adapter with --load-in-4bit merge. "
            "Pass a pre-merged model instead."
        )

    load_kwargs = {"device_map": "auto"}
    if load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        load_kwargs.update(_dtype_kwarg(torch.float16))

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    if sft_adapter_path:
        model = PeftModel.from_pretrained(model, sft_adapter_path).merge_and_unload()
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tokenizer


def main():
    import torch
    from datasets import load_dataset

    parser = argparse.ArgumentParser(description="Evaluate model on GSM8K")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--sft-adapter", default="")
    parser.add_argument("--split", default="test")
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--out-dir", default="outputs/eval")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    tag = args.tag or args.model.split("/")[-1].lower()
    os.makedirs(args.out_dir, exist_ok=True)

    split_spec = args.split if args.n_samples <= 0 else f"{args.split}[:{args.n_samples}]"
    ds = load_dataset("openai/gsm8k", "main", split=split_spec)
    print(f"Loaded {len(ds)} GSM8K examples from {split_spec} for tag={tag}")

    model, tokenizer = load_model_and_tokenizer(
        model_name=args.model,
        adapter_path=args.adapter,
        sft_adapter_path=args.sft_adapter,
        load_in_4bit=args.load_in_4bit,
    )

    gen_cfg = copy.deepcopy(model.generation_config)
    gen_cfg.do_sample = False
    gen_cfg.temperature = None
    gen_cfg.top_p = None
    gen_cfg.top_k = None
    gen_cfg.max_new_tokens = args.max_new_tokens
    gen_cfg.pad_token_id = tokenizer.pad_token_id

    eos_ids = set()
    raw_eos = gen_cfg.eos_token_id
    if isinstance(raw_eos, (list, tuple, set)):
        eos_ids.update(raw_eos)
    elif raw_eos is not None:
        eos_ids.add(raw_eos)
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)

    rows: List[Dict] = []
    src_counts = {"xml": 0, "boxed": 0, "none": 0}
    strict_hits = 0
    boxed_hits = 0
    diag_hits = 0
    full_fmt_hits = 0
    trunc_hits = 0
    fmt_sum = 0.0
    len_sum = 0

    for start in range(0, len(ds), args.batch_size):
        end = min(start + args.batch_size, len(ds))
        batch = [ds[i] for i in range(start, end)]
        prompts = [format_chat_prompt(tokenizer, ex["question"], SYSTEM_PROMPT) for ex in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(**inputs, generation_config=gen_cfg)

        for j, ex in enumerate(batch):
            gen_row = outputs[j, input_len:].tolist()
            eos_pos = next((k for k, tid in enumerate(gen_row) if tid in eos_ids), None)
            if eos_pos is not None:
                trimmed = gen_row[:eos_pos]
                gen_len = eos_pos + 1
                truncated = False
            else:
                trimmed = gen_row
                gen_len = len(gen_row)
                truncated = gen_len >= args.max_new_tokens

            completion = tokenizer.decode(trimmed, skip_special_tokens=True)
            _, gt = parse_gsm8k_solution(ex["answer"])

            pred_strict, src_strict = extract_answer_with_source(
                completion, allow_boxed_fallback=False
            )
            pred_any, src_any = extract_answer_with_source(
                completion, allow_boxed_fallback=True
            )
            diag_pred = diagnostic_extract_answer(completion)

            fmt_score = format_reward_func([completion])[0]
            strict_ok = src_strict != "none" and answers_match(pred_strict, gt)
            any_ok = src_any != "none" and answers_match(pred_any, gt)
            diag_ok = any_ok or (bool(diag_pred) and answers_match(diag_pred, gt))

            src_counts[src_any] += 1
            strict_hits += int(strict_ok)
            boxed_hits += int(any_ok)
            diag_hits += int(diag_ok)
            full_fmt_hits += int(fmt_score >= 0.5)
            trunc_hits += int(truncated)
            fmt_sum += fmt_score
            len_sum += gen_len

            rows.append(
                {
                    "idx": start + j,
                    "question": ex["question"],
                    "gt": gt,
                    "completion": completion,
                    "gen_tokens": gen_len,
                    "truncated": truncated,
                    "src": src_any,
                    "pred": pred_any,
                    "diagnostic_pred": diag_pred,
                    "format_reward": fmt_score,
                    "strict_xml_correct": strict_ok,
                    "xml_or_boxed_correct": any_ok,
                    "diagnostic_prose_correct": diag_ok,
                }
            )
        print(f"Evaluated {end}/{len(ds)}...")

    n = len(rows)
    summary = {
        "tag": tag,
        "model": args.model,
        "sft_adapter": args.sft_adapter,
        "adapter": args.adapter,
        "split": split_spec,
        "n_samples": n,
        "max_new_tokens": args.max_new_tokens,
        "strict_xml_acc": round(strict_hits / n, 4),
        "xml_or_boxed_acc": round(boxed_hits / n, 4),
        "diagnostic_prose_acc": round(diag_hits / n, 4),
        "diagnostic_only_note": "diagnostic_prose_acc is for error analysis only, never for RL rewards.",
        "full_xml_format_rate": round(full_fmt_hits / n, 4),
        "mean_format_reward": round(fmt_sum / n, 4),
        "truncated_rate": round(trunc_hits / n, 4),
        "mean_gen_tokens": round(len_sum / n, 1),
        "src_counts": src_counts,
    }

    summary_path = os.path.join(args.out_dir, f"{tag}_summary.json")
    preds_path = os.path.join(args.out_dir, f"{tag}_predictions.jsonl")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    with open(preds_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    print("\n=== EVAL SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {summary_path}\nSaved: {preds_path}")


if __name__ == "__main__":
    main()
