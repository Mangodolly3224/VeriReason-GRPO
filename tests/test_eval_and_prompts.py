from eval.eval_gsm8k import diagnostic_extract_answer
from src.prompts import build_xml_completion, parse_gsm8k_solution
from src.verifiers.math_verifier import format_reward_func, strict_correctness_reward_func


def test_parse_gsm8k_strips_calc_annotations_and_commas():
    raw = "He buys 3*12=<<3*12=36>>36 eggs.\nTotal is 36+<<36+1164=1200>>1164.\n#### 1,200"
    reasoning, final_ans = parse_gsm8k_solution(raw)
    assert "<<" not in reasoning and ">>" not in reasoning
    assert "3*12=36" in reasoning
    assert final_ans == "1200"


def test_sft_xml_completion_passes_strict_verifier():
    raw = "Ramesh buys 3*12=<<3*12=36>>36 eggs.\nRemaining: 36-6=30.\nSold: 30/2=15.\n#### 15"
    reasoning, final_ans = parse_gsm8k_solution(raw)
    with_eos = build_xml_completion(reasoning, final_ans, eos_token="<|im_end|>")
    assert with_eos.endswith("</answer><|im_end|>")
    stripped = with_eos.removesuffix("<|im_end|>")
    assert format_reward_func([stripped]) == [0.5]
    assert strict_correctness_reward_func([stripped], [final_ans]) == [2.0]


def test_diagnostic_extract_answer_prefers_xml_and_boxed():
    assert diagnostic_extract_answer("<reasoning>x</reasoning><answer>42</answer>") == "42"
    assert diagnostic_extract_answer(r"Final weight is \(\boxed{8}\) pounds.") == "8"


def test_diagnostic_extract_answer_prose_cues():
    sample_8 = "Amount spent on shoes = $143 - $16 = $127\n\nTherefore, Alexis paid $127 for the shoes."
    sample_9 = (
        "Total earnings = $180.00 + $189.00\n"
        "Total earnings = $369.00\n\n"
        "Therefore, Tina makes a total of $369.00 from working 10 hours every day for 5 days."
    )
    assert diagnostic_extract_answer(sample_8) == "127"
    assert diagnostic_extract_answer(sample_9) == "369.00"
    assert diagnostic_extract_answer("Just 99") == "99"
