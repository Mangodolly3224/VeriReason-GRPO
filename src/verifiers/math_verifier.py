from fractions import Fraction
import math
import re
from typing import Any, List, Optional, Tuple

STRICT_XML_RE = re.compile(
    r"^\s*<reasoning>(.*?)</reasoning>\s*<answer>(.*?)</answer>\s*$",
    re.DOTALL,
)
ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)
BOXED_START_RE = re.compile(r"\\boxed\s*\{")
UNIT_CMD_RE = re.compile(r"\\(?:text|mathrm|textbf|mathbf)\s*\{\s*([^{}]*)\s*\}")
LATEX_FRAC_RE = re.compile(
    r"^([+-]?)\\(?:d|t)?frac\s*\{\s*([+-]?\d+(?:\.\d+)?)\s*\}\s*\{\s*([+-]?\d+(?:\.\d+)?)\s*\}$"
)
PLAIN_FRAC_RE = re.compile(r"^([+-]?\d+)\s*/\s*([+-]?\d+)$")
GROUPED_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
NUMBER_WITH_UNIT_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)(?:\s+[a-zA-Z]{2,20})?$")

XML_TAGS = ("<reasoning>", "</reasoning>", "<answer>", "</answer>")


def _extract_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[-1], dict):
        return str(completion[-1].get("content", ""))
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


def _find_matching_brace(text: str, open_end: int) -> int:
    depth = 1
    i = open_end
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return i - 1 if depth == 0 else -1


def _unwrap_outer_boxed(text: str) -> str:
    s = text.strip()
    while True:
        match = re.match(r"^\\boxed\s*\{", s)
        if not match:
            return s
        close_idx = _find_matching_brace(s, match.end())
        if close_idx == len(s) - 1:
            s = s[match.end() : close_idx].strip()
        else:
            return s


def extract_xml_answer(text: str) -> str:
    matches = ANSWER_TAG_RE.findall(text)
    return matches[-1].strip() if matches else ""


def extract_boxed_answer(text: str) -> str:
    matches = list(BOXED_START_RE.finditer(text))
    if not matches:
        return ""
    last = matches[-1]
    close_idx = _find_matching_brace(text, last.end())
    if close_idx == -1:
        return ""
    return text[last.end() : close_idx].strip()


def extract_answer_with_source(
    text: str,
    allow_boxed_fallback: bool = True,
) -> Tuple[str, str]:
    xml_ans = extract_xml_answer(text)
    if xml_ans:
        return xml_ans, "xml"
    if allow_boxed_fallback:
        boxed_ans = extract_boxed_answer(text)
        if boxed_ans:
            return boxed_ans, "boxed"
    return "", "none"


def normalize_answer(raw: str) -> str:
    s = _unwrap_outer_boxed(str(raw))
    if not s:
        return ""

    def _replace_unit_cmd(match: re.Match) -> str:
        inner = match.group(1)
        return inner if any(ch.isdigit() for ch in inner) else ""

    s = UNIT_CMD_RE.sub(_replace_unit_cmd, s)
    s = (
        s.replace("$", "")
        .replace("£", "")
        .replace("€", "")
        .replace(r"\%", "%")
        .replace(r"\,", "")
        .replace(r"\!", "")
        .replace(r"\ ", " ")
    )
    s = s.strip().rstrip(".")
    if s.endswith("%"):
        s = s[:-1].strip()
    s = GROUPED_COMMA_RE.sub("", s)
    return s.strip()


def parse_numeric(raw: str) -> Optional[float]:
    s = normalize_answer(raw)
    if not s:
        return None

    try:
        val = float(s)
        return val if math.isfinite(val) else None
    except ValueError:
        pass

    latex_match = LATEX_FRAC_RE.match(s)
    if latex_match:
        sign = -1.0 if latex_match.group(1) == "-" else 1.0
        num = float(latex_match.group(2))
        den = float(latex_match.group(3))
        if den == 0.0:
            return None
        val = sign * (num / den)
        return val if math.isfinite(val) else None

    plain_match = PLAIN_FRAC_RE.match(s)
    if plain_match:
        num_i = int(plain_match.group(1))
        den_i = int(plain_match.group(2))
        if den_i == 0:
            return None
        val = float(Fraction(num_i, den_i))
        return val if math.isfinite(val) else None

    unit_match = NUMBER_WITH_UNIT_RE.match(s)
    if unit_match:
        val = float(unit_match.group(1))
        return val if math.isfinite(val) else None

    return None


def answers_match(pred: str, ground_truth: str, rel_tol: float = 1e-6) -> bool:
    pred_norm = normalize_answer(pred)
    gt_norm = normalize_answer(ground_truth)
    if not pred_norm or not gt_norm:
        return False

    pred_num = parse_numeric(pred_norm)
    gt_num = parse_numeric(gt_norm)
    if pred_num is not None and gt_num is not None:
        return math.isclose(pred_num, gt_num, rel_tol=rel_tol, abs_tol=rel_tol)

    return pred_norm == gt_norm


def _score_format(text: str) -> float:
    score = 0.0
    counts = {tag: text.count(tag) for tag in XML_TAGS}
    for tag in XML_TAGS:
        if counts[tag] == 1:
            score += 0.05

    if all(counts[tag] == 1 for tag in XML_TAGS):
        r_open = text.index("<reasoning>")
        r_close = text.index("</reasoning>")
        a_open = text.index("<answer>")
        a_close = text.index("</answer>")
        if r_open < r_close < a_open < a_close:
            score += 0.10
            reasoning_body = text[r_open + len("<reasoning>") : r_close].strip()
            answer_body = text[a_open + len("<answer>") : a_close].strip()
            if reasoning_body and answer_body:
                score += 0.10
                if STRICT_XML_RE.match(text):
                    score += 0.10

    return round(score, 4)


def format_reward_func(completions: List[Any], **kwargs) -> List[float]:
    return [_score_format(_extract_text(c)) for c in completions]


def correctness_reward_func(
    completions: List[Any],
    answer: List[str],
    allow_boxed_fallback: bool = True,
    xml_correct_reward: float = 2.0,
    boxed_correct_reward: float = 1.5,
    **kwargs,
) -> List[float]:
    if len(completions) != len(answer):
        raise ValueError(
            f"Length mismatch: {len(completions)} completions vs {len(answer)} answers."
        )

    rewards: List[float] = []
    for c, gt in zip(completions, answer):
        pred, source = extract_answer_with_source(
            _extract_text(c),
            allow_boxed_fallback=allow_boxed_fallback,
        )
        if source != "none" and answers_match(pred, str(gt)):
            rewards.append(xml_correct_reward if source == "xml" else boxed_correct_reward)
        else:
            rewards.append(0.0)
    return rewards


def strict_correctness_reward_func(
    completions: List[Any],
    answer: List[str],
    **kwargs,
) -> List[float]:
    return correctness_reward_func(
        completions=completions,
        answer=answer,
        allow_boxed_fallback=False,
        **kwargs,
    )
