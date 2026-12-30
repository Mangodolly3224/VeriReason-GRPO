import re
from typing import List, Any

def _extract_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and len(completion) > 0 and isinstance(completion[0], dict):
        return completion[0].get("content", "")
    return str(completion)

def extract_xml_answer(text: str) -> str:
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL)
    if not match:
        return ""
    return match.group(1).strip().replace(",", "").rstrip(".")

def format_reward_func(completions: List[Any], **kwargs) -> List[float]:
    pattern = r"^\s*<reasoning>.*?</reasoning>\s*<answer>.*?</answer>\s*$"
    return [0.5 if re.match(pattern, _extract_text(c), re.DOTALL) else 0.0 for c in completions]

def correctness_reward_func(completions: List[Any], answer: List[str], **kwargs) -> List[float]:
    rewards = []
    for c, gt in zip(completions, answer):
        pred = extract_xml_answer(_extract_text(c))
        gt_clean = str(gt).strip().replace(",", "")
        try:
            is_correct = float(pred) == float(gt_clean)
        except ValueError:
            is_correct = (pred == gt_clean) and (pred != "")
        rewards.append(2.0 if is_correct else 0.0)
    return rewards
