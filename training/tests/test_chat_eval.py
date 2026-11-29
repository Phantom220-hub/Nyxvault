import unittest

from training.chat_eval import score_answer, validate_model_tokenizer_contract


class ChatEvaluationTests(unittest.TestCase):
    def test_good_answer_passes_basic_rubric(self):
        result = score_answer(
            "Привет! Переменная хранит значение или данные программы.",
            {"must_include_any": [["перем", "значен", "данн"]]},
        )
        self.assertEqual(result["heuristic_score"], 90)
        self.assertTrue(all(result["checks"].values()))

    def test_empty_answer_fails(self):
        result = score_answer("", {"must_include_any": [["привет"]]})
        self.assertFalse(result["checks"]["non_empty"])
        self.assertEqual(result["heuristic_score"], 10)

    def test_repetitive_answer_is_flagged(self):
        result = score_answer(
            "да да да да да да да да",
            {"must_include_any": [["да"]]},
        )
        self.assertFalse(result["checks"]["not_obviously_repetitive"])

    def test_prompt_template_leak_is_flagged(self):
        result = score_answer(
            "### Solution\nПривет!",
            {"must_include_any": [["привет"]]},
        )
        self.assertFalse(result["checks"]["no_prompt_template_leak"])


    def test_every_required_concept_group_must_be_present(self):
        result = score_answer(
            "Переменная хранит значение.",
            {"must_include_groups": [["переменная"], ["значение"], ["пример"]]},
        )
        self.assertFalse(result["checks"]["contains_expected_concept_words"])
        self.assertEqual(len(result["missing_expected_groups"]), 1)


    def test_conversation_case_does_not_receive_code_format_points(self):
        result = score_answer(
            "Привет! Рад тебя видеть.",
            {"must_include_groups": [["привет"]], "min_words": 3},
        )
        self.assertNotIn("expected_code_format", result["checks"])
        self.assertEqual(result["heuristic_score"], 90)

    def test_code_answer_requires_the_expected_fence(self):
        result = score_answer(
            "def square(x): return x ** 2",
            {
                "must_include_groups": [["def "], ["return"], ["** 2"]],
                "expected_code_language": "python",
            },
        )
        self.assertFalse(result["checks"]["expected_code_format"])

    def test_onnx_contract_accepts_matching_vocab_and_android_input_signature(self):
        class FakeTokenizer:
            def get_vocab_size(self):
                return 8000

            def token_to_id(self, token):
                return {"[UNK]": 1, "[EOS]": 3}.get(token)

        class Node:
            def __init__(self, name, tensor_type, shape):
                self.name = name
                self.type = tensor_type
                self.shape = shape

        class FakeSession:
            def get_inputs(self):
                return [Node("input_ids", "tensor(int64)", [1, "sequence"])]

            def get_outputs(self):
                return [Node("logits", "tensor(float)", [1, "sequence", 8000])]

        result = validate_model_tokenizer_contract(FakeSession(), FakeTokenizer())
        self.assertEqual(result["tokenizer_vocab_size"], 8000)
        self.assertEqual(result["logits_vocab_size"], 8000)
        self.assertEqual(result["input_type"], "tensor(int64)")

    def test_onnx_contract_rejects_model_tokenizer_vocab_mismatch(self):
        class FakeTokenizer:
            def get_vocab_size(self):
                return 8000

            def token_to_id(self, token):
                return 1 if token == "[UNK]" else 3 if token == "[EOS]" else None

        class Node:
            def __init__(self, name, tensor_type, shape):
                self.name = name
                self.type = tensor_type
                self.shape = shape

        class FakeSession:
            def get_inputs(self):
                return [Node("input_ids", "tensor(int64)", [1, "sequence"])]

            def get_outputs(self):
                return [Node("logits", "tensor(float)", [1, "sequence", 7999])]

        with self.assertRaisesRegex(ValueError, "vocabulary mismatch"):
            validate_model_tokenizer_contract(FakeSession(), FakeTokenizer())

    def test_onnx_contract_rejects_wrong_input_type(self):
        class FakeTokenizer:
            def get_vocab_size(self):
                return 8000

            def token_to_id(self, token):
                return 1 if token == "[UNK]" else 3 if token == "[EOS]" else None

        class Node:
            def __init__(self, name, tensor_type, shape):
                self.name = name
                self.type = tensor_type
                self.shape = shape

        class FakeSession:
            def get_inputs(self):
                return [Node("input_ids", "tensor(int32)", [1, "sequence"])]

            def get_outputs(self):
                return [Node("logits", "tensor(float)", [1, "sequence", 8000])]

        with self.assertRaisesRegex(ValueError, "must be int64"):
            validate_model_tokenizer_contract(FakeSession(), FakeTokenizer())


if __name__ == "__main__":
    unittest.main()
