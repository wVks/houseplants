"""Плохой judge должен остановиться до долгого ранжирования, без GPU."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rk2.common import prompts, read_json, read_jsonl, write_jsonl
from rk2.judge import CRITERIA, judge
from rk2.judge_checks import calibration_jobs


class JudgeFlowTests(unittest.TestCase):
    def candidates(self, run):
        write_jsonl(run / 'candidates.jsonl', [
            {'job_id': f"{split}:{row['id']}:{i}", 'answer': f'TEST FIXTURE candidate {i}', 'truncated': False}
            for split in ('train', 'validation') for row in prompts(split) for i in range(2)])

    def response(self, payload, scores):
        verdict = {**scores,
                   'evidence_A_id': next(iter(payload['evidence_options']['A'])),
                   'evidence_B_id': next(iter(payload['evidence_options']['B']))}
        return {'answer': json.dumps(verdict, ensure_ascii=False), 'truncated': False,
                'output_tokens': 100, 'input_tokens': 100}

    def test_constant_scores_stop_after_six_calibration_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            self.candidates(run)
            def constant(model, tokenizer, messages, limit, schema):
                payload = json.loads(messages[1]['content'])
                return self.response(payload, {s: dict.fromkeys(CRITERIA, 1) for s in ('A', 'B')})
            with patch('rk2.judge.load_model', return_value=(None, None)), patch('rk2.judge.generate_judgment', side_effect=constant) as generate:
                with self.assertRaisesRegex(RuntimeError, 'контроль качества'):
                    judge(run, 'preferences')
                self.assertEqual(generate.call_count, 6)
            self.assertFalse((run / 'judge_preferences.jsonl').exists())
            self.assertFalse(read_json(run / 'judge_calibration.json')['passed'])

    def test_pilot_all_ties_stops_after_eighteen_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            self.candidates(run)
            calibration = {json.dumps(job['payload'], ensure_ascii=False): job for job in calibration_jobs()}
            def calibrated_but_useless(model, tokenizer, messages, limit, schema):
                payload = json.loads(messages[1]['content'])
                job = calibration.get(messages[1]['content'])
                scores = {s: dict.fromkeys(CRITERIA, 5 if n == 'good' else 1) for s, n in job['assignment'].items()} if job else {s: dict.fromkeys(CRITERIA, 3) for s in ('A', 'B')}
                return self.response(payload, scores)
            with patch('rk2.judge.load_model', return_value=(None, None)), patch('rk2.judge.generate_judgment', side_effect=calibrated_but_useless) as generate:
                with self.assertRaisesRegex(RuntimeError, 'Пилот'):
                    judge(run, 'preferences')
                self.assertEqual(generate.call_count, 18)
            self.assertTrue(read_json(run / 'judge_calibration.json')['passed'])
            self.assertFalse(read_json(run / 'judge_pilot.json')['passed'])
            self.assertEqual(len(read_jsonl(run / 'judge_preferences.jsonl')), 12)

    def test_failed_auxiliary_test_judge_preserves_outputs_and_reports_missing_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            for variant in ('sft', 'dpo'):
                write_jsonl(run/f'{variant}_test.jsonl', [{'id': r['id'], 'answer': variant+' TEST FIXTURE ONLY'} for r in prompts('test')])
            sentinel = run/'existing_dpo_artifact.txt'; sentinel.write_text('TEST FIXTURE saved training output')
            def constant(model, tokenizer, messages, limit, schema):
                return self.response(json.loads(messages[1]['content']), {s: dict.fromkeys(CRITERIA,1) for s in ('A','B')})
            with patch('rk2.judge.load_model',return_value=(None,None)),patch('rk2.judge.generate_judgment',side_effect=constant):
                judge(run,'test')
            rows=read_jsonl(run/'judge_test.jsonl')
            self.assertEqual(len(rows),72)
            self.assertTrue(all(r['verdict'] is None and r['unavailable_reason']=='auxiliary_judge_calibration_failed' for r in rows))
            self.assertEqual(sentinel.read_text(),'TEST FIXTURE saved training output')


if __name__ == '__main__':
    unittest.main()
