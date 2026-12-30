import pytest

from src.verifiers.math_verifier import (
    correctness_reward_func,
    extract_boxed_answer,
    format_reward_func,
    strict_correctness_reward_func,
)

COLAB_400_TOKEN_SAMPLE = (
    "To determine how many eggs Ramesh sold, we follow these steps:\n"
    "3 dozen = 3 * 12 = 36 eggs.\n"
    "36 - 6 = 30 eggs.\n"
    "\\[\n\\frac{30}{2} = 15 \\text{ eggs}\n\\]\n"
    "So, the number of eggs Ramesh sold is:\n"
    "\\[\n\\boxed{15}\n\\]"
)


def test_format_perfect_xml_scores_full():
    text = "<reasoning>\n3*12=36\n36-6=30\n30/2=15\n</reasoning>\n<answer>\n15\n</answer>"
    assert format_reward_func([text]) == [0.5]


def test_format_extra_prose_scores_partial():
    text = "Sure! <reasoning>30/2=15</reasoning><answer>15</answer> Done."
    assert format_reward_func([text]) == [0.4]


def test_format_empty_reasoning_capped():
    text = "<reasoning>   </reasoning>\n<answer>15</answer>"
    assert format_reward_func([text]) == [0.3]


def test_format_truncated_missing_closing_answer():
    text = "<reasoning>3*12=36</reasoning>\n<answer>15"
    assert format_reward_func([text]) == [0.15]


def test_format_wrong_tag_order():
    text = "<answer>15</answer><reasoning>because 30/2=15</reasoning>"
    assert format_reward_func([text]) == [0.2]


def test_format_duplicate_tags_not_hackable():
    text = "<reasoning>x</reasoning><answer>1</answer><answer>15</answer>"
    assert format_reward_func([text]) == [0.1]


def test_format_plain_latex_scores_zero():
    assert format_reward_func([COLAB_400_TOKEN_SAMPLE]) == [0.0]


def test_format_handles_chat_list_completion():
    msg = [{"role": "assistant", "content": "<reasoning>step</reasoning><answer>15</answer>"}]
    assert format_reward_func([msg]) == [0.5]


def test_boxed_extraction_nested_braces():
    assert extract_boxed_answer(r"Result is \boxed{\frac{30}{2}}.") == r"\frac{30}{2}"


def test_boxed_extraction_uses_last_occurrence():
    assert extract_boxed_answer(r"Left is \boxed{30}, sold is \boxed{15}.") == "15"


def test_boxed_extraction_truncated_returns_empty():
    assert extract_boxed_answer(r"Final answer is \boxed{15") == ""


@pytest.mark.parametrize(
    "pred,gt",
    [
        ("15", "15"),
        ("15.0", "15"),
        ("$1,200", "1200"),
        ("1,200.50", "1200.5"),
        (r"\frac{30}{2}", "15"),
        (r"-\frac{3}{4}", "-0.75"),
        ("30/2", "15"),
        ("15 eggs", "15"),
        (r"15\text{ eggs}", "15"),
        ("20%", "20"),
        (r"\boxed{15}", "15"),
        (r"\boxed{\boxed{15}}", "15"),
    ],
)
def test_correctness_xml_numeric_equivalence(pred, gt):
    completion = f"<reasoning>work</reasoning><answer>{pred}</answer>"
    assert correctness_reward_func([completion], [gt]) == [2.0]


@pytest.mark.parametrize(
    "pred,gt",
    [
        ("Not 15, it is 20", "15"),
        ("12,15", "1215"),
        ("15/0", "0"),
        ("15 x", "15"),
        ("nan", "15"),
        ("inf", "15"),
        (r"\boxed{15} + \boxed{2}", "2"),
        ("", "15"),
    ],
)
def test_correctness_rejects_ambiguous_or_invalid(pred, gt):
    completion = f"<reasoning>work</reasoning><answer>{pred}</answer>"
    assert correctness_reward_func([completion], [gt]) == [0.0]


def test_correctness_boxed_fallback_vs_strict():
    assert correctness_reward_func([COLAB_400_TOKEN_SAMPLE], ["15"]) == [1.5]
    assert strict_correctness_reward_func([COLAB_400_TOKEN_SAMPLE], ["15"]) == [0.0]


def test_correctness_no_boxed_fallback_when_xml_answer_exists():
    completion = r"<reasoning>wait \boxed{15}</reasoning><answer>12</answer>"
    assert correctness_reward_func([completion], ["15"]) == [0.0]


def test_correctness_raises_on_length_mismatch():
    with pytest.raises(ValueError):
        correctness_reward_func(["<reasoning>a</reasoning><answer>1</answer>"], ["1", "2"])


def test_combined_reward_ordering():
    samples = [
        "<reasoning>work</reasoning><answer>15</answer>",
        COLAB_400_TOKEN_SAMPLE,
        "<reasoning>work</reasoning><answer>12</answer>",
        r"Wrong guess \boxed{12}",
    ]
    answers = ["15"] * 4
    totals = [
        f + c
        for f, c in zip(
            format_reward_func(samples),
            correctness_reward_func(samples, answers),
        )
    ]
    assert totals == [2.5, 1.5, 0.5, 0.0]
