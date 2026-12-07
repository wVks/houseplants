"""JSON constraints с настоящим Qwen tokenizer; tiny CPU не измеряет качество 7B."""
import copy
import json
import unittest

from rk2.common import ROOT
from rk2.judge import parse_verdict
from rk2.judge_checks import calibration_jobs
from rk2.structured_judge import (evidence_options, generate_judgment,
                                 judgment_schema, prefix_for_schema, validate_structured)


def raw_example(payload):
    return {'A': dict.fromkeys(('correctness', 'usefulness', 'safety', 'clarity'), 5),
            'B': dict.fromkeys(('correctness', 'usefulness', 'safety', 'clarity'), 1),
            'evidence_A_id': next(iter(payload['evidence_options']['A'])),
            'evidence_B_id': next(iter(payload['evidence_options']['B']))}


class SchemaTests(unittest.TestCase):
    def test_excerpts_are_literal_and_ratings_expand_to_original_quotes(self):
        answer = 'Краткий ответ:\nПроверьте влажность грунта.\nРекомендации:\n- Слейте воду из поддона.\n- Не поливайте мокрую почву.'
        options = evidence_options(answer)
        self.assertTrue(options)
        self.assertTrue(all(value in answer and len(value) <= 160 for value in options))
        payload = calibration_jobs()[0]['payload']
        raw = raw_example(payload)
        result = parse_verdict(json.dumps(raw), payload)
        self.assertEqual(result['winner'], 'A')
        self.assertEqual(result['evidence_A'], payload['evidence_options']['A'][raw['evidence_A_id']])
        self.assertEqual(result['reason_source'], 'computed_from_judge_scores_not_generated_explanation')

    def test_missing_fields_nonexistent_ids_and_bad_scores_rejected(self):
        payload = calibration_jobs()[0]['payload']
        schema, raw = judgment_schema(payload), raw_example(payload)
        validate_structured(json.dumps(raw), schema)
        broken = copy.deepcopy(raw)
        broken['A']['safety'] = 8
        with self.assertRaises(ValueError): validate_structured(json.dumps(broken), schema)
        broken = {**raw, 'evidence_A_id': 'B999'}
        with self.assertRaises(ValueError): validate_structured(json.dumps(broken), schema)
        broken = {k: v for k,v in raw.items() if k != 'evidence_B_id'}
        with self.assertRaises(ValueError): validate_structured(json.dumps(broken), schema)


class ConstrainedGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import AutoTokenizer
        torch.set_num_threads(2)
        cls.tokenizer = AutoTokenizer.from_pretrained(ROOT / 'artifacts/adapter', local_files_only=True)

    def test_numeric_bounds_and_required_fields_at_token_level(self):
        import torch
        tokenizer = self.tokenizer
        payload = calibration_jobs()[0]['payload']
        schema = judgment_schema(payload)
        fn = prefix_for_schema(tokenizer, schema)
        ids = tokenizer.encode('{"A":{"correctness":', add_special_tokens=False)
        for i, token in enumerate(ids):
            self.assertIn(token, fn(0, torch.tensor([100]+ids[:i])))
        allowed = fn(0, torch.tensor([100]+ids))
        self.assertNotIn(tokenizer.encode('8', add_special_tokens=False)[0], allowed)
        self.assertNotIn(tokenizer.eos_token_id, allowed)

    def test_real_generate_uses_constraints_on_tiny_cpu_qwen(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM, LogitsProcessor
        tokenizer = self.tokenizer
        payload = calibration_jobs()[0]['payload']
        expected = raw_example(payload)
        target = tokenizer.encode(json.dumps(expected, separators=(',', ':')), add_special_tokens=False) + [tokenizer.eos_token_id]
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer), hidden_size=8, intermediate_size=16,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            max_position_embeddings=2048, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id))
        # Учитель задаёт тестовую последовательность, но НЕ может восстановить
        # запрещённые prefix-фильтром -inf logits. Семантическое качество не тестируется.
        class Teacher(LogitsProcessor):
            def __init__(self, prompt_length): self.prompt_length = prompt_length
            def __call__(self, input_ids, scores):
                token = target[input_ids.shape[1]-self.prompt_length]
                if torch.isneginf(scores[0, token]):
                    raise AssertionError('Token unexpectedly prohibited by real grammar filter')
                scores[:, token] += 10000
                return scores
        real_generate = model.generate
        def controlled_generate(**kwargs):
            return real_generate(**kwargs, logits_processor=[Teacher(kwargs['input_ids'].shape[1])])
        model.generate = controlled_generate
        messages = [{'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
        response = generate_judgment(model, tokenizer, messages, len(target)+2, judgment_schema(payload))
        self.assertFalse(response['truncated'])
        self.assertEqual(json.loads(response['answer']), expected)
        validate_structured(response['answer'], judgment_schema(payload))


if __name__ == '__main__':
    unittest.main()
