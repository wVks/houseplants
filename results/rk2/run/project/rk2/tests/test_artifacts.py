"""Интеграция на ЯВНО ИСКУССТВЕННЫХ fixture-данных в TemporaryDirectory."""
import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from rk2.common import ROOT, config, digest, now, prompt_messages, prompts, seed_for, sha256, write_json, write_jsonl
from rk2.evaluate import evaluate
from rk2.judge import CRITERIA, make_orders, pair_jobs, parse_verdict
from rk2.structured_judge import judgment_schema
from rk2.judge_checks import calibration_jobs, calibration_audit, pilot_audit
from rk2.pipeline import package_results, pipeline
from rk2.preferences import build
from rk2.report import build_report
from rk2.train import select
from rk2.verify_results import verify
from rk2.reviewed_preferences import REVIEW, validate as validate_review


def fake_judgments(jobs, preference=False):
    rows = []
    for job in jobs:
        # Fixture: для preference всегда выигрывает candidate0.
        # На test чередуем DPO win / SFT win / tie / disagreement.
        if 'expected' in job:
            desired = job['expected']
        elif preference:
            desired = '0'
        else:
            number = next(i for i, r in enumerate(prompts('test')) if r['id'] == job['pair_id'])
            desired = ('dpo', 'sft', 'tie', 'disagreement')[number % 4]
        winner = 'tie' if desired == 'tie' else 'A' if desired == 'disagreement' else next(side for side, name in job['assignment'].items() if name == desired)
        raw = {'A': dict.fromkeys(CRITERIA, 5 if winner == 'A' else 3 if winner == 'tie' else 1),
                   'B': dict.fromkeys(CRITERIA, 5 if winner == 'B' else 3 if winner == 'tie' else 1),
                   'evidence_A_id': next(iter(job['payload']['evidence_options']['A'])),
                   'evidence_B_id': next(iter(job['payload']['evidence_options']['B']))}
        raw_text = json.dumps(raw, ensure_ascii=False)
        verdict = parse_verdict(raw_text, job['payload'])
        assert verdict['winner'] == winner
        system = (ROOT / 'rk2/pair_judge.txt').read_text().strip()
        messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': json.dumps(job['payload'], ensure_ascii=False)}]
        rows.append({**job, 'verdict': verdict, 'judge_revision': config()['judge_revision'],
                     'judge_protocol': config()['judge_protocol'], 'system_hash': digest(system),
                     'schema': judgment_schema(job['payload']),
                     'attempts': [{'messages': messages, 'answer': raw_text, 'truncated': False, 'format_enforced': 'lm-format-enforcer/0.11.3'}]})
    return rows


class ArtifactTests(unittest.TestCase):
    def test_no_gpu_produces_diagnostic_archive(self):
        with tempfile.TemporaryDirectory(prefix='rk2-no-gpu-') as directory:
            run = Path(directory)
            with patch('torch.cuda.is_available', return_value=False):
                with self.assertRaisesRegex(RuntimeError, 'T4 GPU'):
                    pipeline(run)
            state = json.loads((run / 'state.json').read_text())
            self.assertEqual(state['status'], 'interrupted')
            with zipfile.ZipFile(run / 'houseplants_rk2_results.zip') as archive:
                self.assertIsNone(archive.testzip())
                self.assertIn('state.json', archive.namelist())
                self.assertIn('manifest.json', archive.namelist())

    def test_preferences_metrics_report_manifest_and_verifier(self):
        with tempfile.TemporaryDirectory(prefix='rk2-FAKE-fixture-') as directory:
            run = Path(directory)
            import shutil
            shutil.copy2(REVIEW / 'source_candidates.jsonl', run / 'candidates.jsonl')
            write_json(run / 'review_validation.json', validate_review(run))
            calibration = fake_judgments(calibration_jobs())
            write_jsonl(run / 'judge_calibration.jsonl', calibration)
            write_json(run / 'judge_calibration.json', calibration_audit(calibration))
            build(run)
            audit = json.loads((run / 'preferences/audit.json').read_text())
            self.assertEqual(audit['train']['accepted'], 34)
            self.assertEqual(audit['validation']['accepted'], 5)
            for index, trial in enumerate(config()['trials']):
                folder = run / 'trials' / trial['name']
                metrics = {'eval_loss': .6-index*.01, 'eval_rewards/accuracies': .5+index*.1, 'eval_rewards/margins': .1}
                write_json(folder / 'training.json', {'trial': trial, 'initial_metrics': {'eval_loss': .693},
                    'validation_metrics': metrics, 'reference_unchanged': True, 'policy_changed': True,
                    'initial_adapter_digest': 'FAKE', 'final_reference_digest': 'FAKE',
                    'numerics': {'optimizer_updates':4,'amp_skipped_steps':0},
                    'sft_sha256': config()['sft_sha256'], 'peak_gpu_memory_gib': 0, 'steps': 4})
                write_json(folder / 'log_history.json', [{'step': i, 'loss': .693-i*.01, 'rewards/chosen': i*.1,
                    'rewards/rejected': -i*.1, 'rewards/margins': i*.2} for i in range(1, 5)])
                (folder / 'adapter').mkdir()
                (folder / 'adapter/adapter_model.safetensors').write_bytes(b'NOT REAL WEIGHTS - TEST FIXTURE ONLY')
            select(run)
            self.assertEqual(json.loads((run / 'selection.json').read_text())['selected'], config()['trials'][1]['name'])
            for variant in ('sft', 'dpo'):
                if variant=='sft' and config().get('reuse_rk1_sft_test'):
                    from rk2.baseline import reuse
                    reuse(run)
                    continue
                write_jsonl(run / f'{variant}_test.jsonl', [{'id': row['id'], 'answer': variant + ' TEST FIXTURE ' + row['reference_answer'],
                    'truncated': False, 'messages': prompt_messages(row), 'sampling': {'do_sample': False}} for row in prompts('test')])
            write_jsonl(run / 'judge_test.jsonl', fake_judgments(pair_jobs(run, 'test')))
            evaluate(run)
            summary = json.loads((run / 'evaluation/summary.json').read_text())
            self.assertEqual(summary['outcomes'], {'dpo': 9, 'sft': 9, 'tie': 9, 'order_disagreement': 9, 'invalid': 0})
            self.assertEqual(summary['dpo_win_rate_all_questions'], .25)
            self.assertEqual(summary['tie_adjusted_rate_all_questions'], .375)
            build_report(run)
            self.assertEqual(len(re.findall(rb'/Type\s*/Page\b', (run / 'report/report.pdf').read_bytes())), 8)
            self.assertIn('TEST FIXTURE', (run / 'report/appendix_answers.md').read_text())
            write_json(run / 'state.json', {'status': 'computed', 'completed': [str(i) for i in range(15)]})
            archive = package_results(run)
            with zipfile.ZipFile(archive) as z:
                self.assertIsNone(z.testzip())
                self.assertIn('adapter/adapter_model.safetensors', z.namelist())
                self.assertFalse(any('/trials/' in n and '/adapter/' in n for n in z.namelist()))
                unpacked = run / 'unpacked'
                z.extractall(unpacked)
            verified = verify(unpacked, skip_weights=True)
            self.assertTrue(verified['metrics_recomputed'])
            # Коррупция исходных записей должна обнаруживаться.
            with (unpacked / 'candidates.jsonl').open('a') as stream:
                stream.write('{}\n')
            with self.assertRaises(ValueError):
                verify(unpacked, skip_weights=True)


if __name__ == '__main__':
    unittest.main()
