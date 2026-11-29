import unittest

from training.data_schema import render_prompt
from training.finetune_instructions import build_sft_sample


class SftTokenAlignmentTests(unittest.TestCase):
    def test_prompt_tokens_are_masked_but_answer_and_eos_are_targets(self):
        input_ids, labels = build_sft_sample(
            prompt_ids=[11, 12, 13, 14],
            answer_ids=[21, 22],
            eos_id=99,
            block_size=32,
        )
        self.assertEqual(input_ids, [11, 12, 13, 14, 21, 22])
        self.assertEqual(labels, [-100, -100, -100, 21, 22, 99])

    def test_long_prompt_is_truncated_from_the_left_and_keeps_answer(self):
        input_ids, labels = build_sft_sample(
            prompt_ids=list(range(1, 21)),
            answer_ids=[100, 101],
            eos_id=99,
            block_size=16,
        )
        self.assertEqual(input_ids, list(range(7, 21)) + [100, 101])
        self.assertEqual(labels[-3:], [100, 101, 99])
        self.assertEqual(len(input_ids), 16)
        self.assertEqual(len(labels), 16)

    def test_empty_prompt_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "prompt tokenization is empty"):
            build_sft_sample([], [21], 99, 32)

    def test_answer_that_leaves_no_prompt_budget_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "answer exceeds"):
            build_sft_sample([1, 2], list(range(20)), 99, 24)

    def test_python_training_prompt_has_the_same_contract_as_android_generation(self):
        record = {
            "level": 1,
            "topic": "general-conversation",
            "type": "dialogue",
            "language": "ru",
            "instruction": "Привет, как у тебя дела?",
            "output": "Привет! Всё хорошо.",
            "license": "original",
        }
        self.assertEqual(
            render_prompt(record),
            "### Level: 1\\n"
            "### Topic: general-conversation\\n"
            "### Task type: dialogue\\n"
            "### Language: ru\\n"
            "### Task\\n"
            "Привет, как у тебя дела?\\n"
            "### Solution\\n",
        )


if __name__ == "__main__":
    unittest.main()
