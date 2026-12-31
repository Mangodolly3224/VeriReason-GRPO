import json
from pathlib import Path
from typing import Dict, List

from datasets import load_dataset

from src.prompts import SYSTEM_PROMPT, build_xml_completion, parse_gsm8k_solution


def save_jsonl(rows: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} rows -> {path}")


def format_row(question: str, raw_answer: str) -> Dict:
    reasoning, final_ans = parse_gsm8k_solution(raw_answer)
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question.strip()},
        ],
        "question": question.strip(),
        "ground_truth": final_ans,
        "reasoning": reasoning,
        "xml_completion": build_xml_completion(reasoning, final_ans),
    }


def main() -> None:
    ds = load_dataset("openai/gsm8k", "main")

    train_rows = [
        format_row(r["question"], r["answer"])
        for r in ds["train"]
    ]
    test_rows = [
        format_row(r["question"], r["answer"])
        for r in ds["test"]
    ]

    # Exact split boundaries aligned with team training scripts
    sft_warmup = train_rows[:200]
    grpo_train = train_rows[200:]

    save_jsonl(sft_warmup, Path("data/processed/sft_warmup.jsonl"))
    save_jsonl(grpo_train, Path("data/processed/grpo_train.jsonl"))
    save_jsonl(test_rows, Path("data/processed/test.jsonl"))

    # Tiny 5-row sample file for teammates / PR schema visibility
    save_jsonl(sft_warmup[:5], Path("data/sample_processed.jsonl"))


if __name__ == "__main__":
    main()