from mra.format import answers_match, extract_answer, gsm8k_gold, is_strict_format, normalize_number
from mra.rewards import (
    ALL_REWARDS,
    anti_hacking_penalty,
    correctness_reward,
    format_reward,
    integer_answer_reward,
)

GOOD = "<think>\n3 notebooks cost 135 and 2 pens cost 24, so the total is 159.\n</think>\n<answer>159</answer>"
WRONG = "<think>\n3 notebooks cost 135 and 2 pens cost 24, so the total is 150.\n</think>\n<answer>150</answer>"
NO_FORMAT = "The answer is 159."


def test_normalize_number_handles_money_commas_fractions():
    assert normalize_number("$1,200.00") == "1200"
    assert normalize_number("2400/2") == "1200"
    assert normalize_number("0.250") == "0.25"
    assert normalize_number("no number") is None


def test_gsm8k_gold_reads_after_hashes():
    assert gsm8k_gold("She sold 48/2 = 24 clips.\n#### 72") == "72"


def test_extract_last_answer_and_strict_format():
    assert extract_answer("<answer>1</answer> ... <answer>2</answer>") == "2"
    assert is_strict_format(GOOD)
    assert not is_strict_format(NO_FORMAT)
    assert answers_match("159 rupees", "159")


def test_correctness_reward():
    # untagged but right -> partial credit 1.0; untagged and wrong -> 0
    assert correctness_reward(None, [GOOD, WRONG, NO_FORMAT], answer=["159"] * 3) == [2.0, 0.0, 1.0]
    assert correctness_reward(None, ["The answer is 7."], answer=["159"]) == [0.0]


def test_format_reward_levels():
    loose = "<think>short</think> text <answer>159</answer>"
    assert format_reward(None, [GOOD, loose, NO_FORMAT]) == [0.5, 0.25, 0.0]
    assert format_reward(None, ["so 159 <answer>159</answer>", "<think>x</think> 159"]) == [0.15, 0.05]


def test_rewards_accept_chat_style_completions():
    chat = [[{"role": "assistant", "content": GOOD}]]
    assert correctness_reward(None, chat, answer=["159"]) == [2.0]
    assert integer_answer_reward(None, chat) == [0.25]


def test_anti_hacking_penalty_punishes_empty_reasoning():
    hacked = "<think>ok</think><answer>159</answer>"
    assert anti_hacking_penalty(None, [GOOD, hacked]) == [0.0, -0.5]


def test_correct_answer_always_beats_hacked_answer():
    """The total reward must prefer honest reasoning over a lucky guess with no reasoning."""
    hacked = "<think>ok</think><answer>159</answer>"

    def total(text):
        return sum(fn(None, [text], answer=["159"])[0] for fn in ALL_REWARDS)

    assert total(GOOD) > total(hacked) > total(WRONG)


def test_bf16_only_on_ampere_or_newer():
    from mra.train_grpo import gpu_supports_bf16

    assert not gpu_supports_bf16(7)   # T4 (free Colab): emulated bf16 -> use fp16
    assert gpu_supports_bf16(8)       # A100 / L4


def test_latest_checkpoint_picks_highest_step(tmp_path):
    from mra.train_grpo import latest_checkpoint

    assert latest_checkpoint(str(tmp_path)) is None
    for n in (5, 20, 10):
        (tmp_path / f"checkpoint-{n}").mkdir()
    assert latest_checkpoint(str(tmp_path)).endswith("checkpoint-20")
