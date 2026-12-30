import re
from typing import Tuple

SYSTEM_PROMPT = (
    "Respond in the following exact format:\n"
    "<reasoning>\nStep-by-step reasoning here.\n</reasoning>\n"
    "<answer>\nFinal numeric answer only.\n</answer>"
)

CALC_ANNOT_RE = re.compile(r"<<[^>]*>>")


def parse_gsm8k_solution(raw_answer: str) -> Tuple[str, str]:
    if "####" in raw_answer:
        reasoning, final_ans = raw_answer.rsplit("####", 1)
    else:
        reasoning, final_ans = "", raw_answer
    reasoning = CALC_ANNOT_RE.sub("", reasoning).strip()
    final_ans = final_ans.strip().replace(",", "")
    return reasoning, final_ans


def format_chat_prompt(
    tokenizer,
    question: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def build_xml_completion(
    reasoning: str,
    answer: str,
    eos_token: str = "",
) -> str:
    body = (
        f"<reasoning>\n{reasoning.strip()}\n</reasoning>\n"
        f"<answer>\n{answer.strip()}\n</answer>"
    )
    return f"{body}{eos_token}" if eos_token else body
