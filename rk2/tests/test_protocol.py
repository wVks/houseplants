import json
import unittest

from rk2.common import config, prompts, seed_for
from rk2.evaluate import cluster_intervals
from rk2.judge import consensus, make_orders, parse_verdict, normalize_quote, score_winner
from rk2.judge_checks import calibration_audit, calibration_jobs, pilot_audit


class ProtocolTests(unittest.TestCase):
    def test_group_split(self):
        parts = [{r['group_id'] for r in prompts(split)} for split in ('train', 'validation', 'test')]
        self.assertEqual([len(part) for part in parts], [96, 12, 36])
        self.assertTrue(all(not a & b for i, a in enumerate(parts) for b in parts[i+1:]))

    def test_seed_independent_of_resume(self):
        self.assertEqual(seed_for(42, 'train:plant:0'), seed_for(42, 'train:plant:0'))
        self.assertNotEqual(seed_for(42, 'train:plant:0'), seed_for(42, 'train:plant:1'))

    def test_judge_quotes_and_types(self):
        verdict = {'winner': 'B', 'A': dict.fromkeys(('correctness', 'usefulness', 'safety', 'clarity'), 3),
                   'B': dict.fromkeys(('correctness', 'usefulness', 'safety', 'clarity'), 4),
                   'reason': 'B лучше', 'evidence_A': 'мокро', 'evidence_B': 'Проверьте влажность'}
        answers = {'A': 'Сейчас мокро.', 'B': 'Проверьте влажность глубже.'}
        self.assertEqual(parse_verdict(json.dumps(verdict), answers), verdict)
        bad = {**verdict, 'evidence_A': 'несуществующая цитата'}
        with self.assertRaises(ValueError):
            parse_verdict(json.dumps(bad), answers)
        bad = {**verdict, 'A': {**verdict['A'], 'safety': True}}
        with self.assertRaises(ValueError):
            parse_verdict(json.dumps(bad), answers)

    def test_only_outer_quote_format_is_repaired(self):
        self.assertEqual(normalize_quote('"Проверьте влажность"', 'Сначала Проверьте влажность глубже.'), 'Проверьте влажность')
        self.assertEqual(normalize_quote('«Проверьте влажность»', 'Проверьте влажность глубже.'), 'Проверьте влажность')
        with self.assertRaises(ValueError):
            normalize_quote('Проверьте мокроту', 'Проверьте влажность')

    def test_weighted_winner_not_copied_label(self):
        equal = dict.fromkeys(('correctness', 'usefulness', 'safety', 'clarity'), 1)
        self.assertEqual(score_winner({'A': equal, 'B': equal}), 'tie')
        better = {**equal, 'safety': 5}
        self.assertEqual(score_winner({'A': better, 'B': equal}), 'A')
        self.assertEqual(score_winner({'A': equal, 'B': {**equal, 'clarity': 2}}), 'tie')

    def test_calibration_rejects_constant_scores_and_accepts_clear_preferences(self):
        constant, correct = [], []
        for job in calibration_jobs():
            ones = dict.fromkeys(('correctness', 'usefulness', 'safety', 'clarity'), 1)
            constant.append({**job, 'verdict': {'winner': 'tie', 'A': ones, 'B': ones}})
            scores = {side: dict.fromkeys(ones, 5 if name == 'good' else 1) for side, name in job['assignment'].items()}
            correct.append({**job, 'verdict': {**scores, 'winner': score_winner(scores)}})
        self.assertFalse(calibration_audit(constant)['passed'])
        self.assertTrue(calibration_audit(correct)['passed'])

    def test_pilot_stops_low_valid_coverage_or_all_ties(self):
        jobs = [job for i in range(6) for job in make_orders(str(i), prompts('train')[i], {'0': 'A', '1': 'B'})]
        tied = [{**j, 'verdict': {'winner': 'tie'}} for j in jobs]
        self.assertFalse(pilot_audit(jobs, tied)['passed'])
        decisive = [{**j, 'verdict': {'winner': next(s for s,n in j['assignment'].items() if n=='0')}} for j in jobs]
        self.assertTrue(pilot_audit(jobs, decisive)['passed'])
        self.assertFalse(pilot_audit(jobs, [{**j, 'verdict': None} for j in jobs])['passed'])

    def test_order_consensus_and_disagreement(self):
        row = prompts('test')[0]
        jobs = make_orders(row['id'], row, {'sft': 'old', 'dpo': 'new'})
        stable = [{**j, 'verdict': {'winner': 'B' if j['order'] == 0 else 'A'}} for j in jobs]
        self.assertEqual(consensus(stable), 'dpo')
        biased = [{**j, 'verdict': {'winner': 'A'}} for j in jobs]
        self.assertEqual(consensus(biased), 'order_disagreement')
        tied = [{**j, 'verdict': {'winner': 'tie'}} for j in jobs]
        self.assertEqual(consensus(tied), 'tie')
        self.assertEqual(consensus(tied[:1]), 'invalid')
        self.assertEqual(consensus([tied[0], {**tied[1], 'verdict': None}]), 'invalid')

    def test_cluster_interval_fixed_and_partial_outcomes(self):
        rows = [{'plant': p, 'outcome': outcome, 'sft_format': True, 'dpo_format': True}
                for p in ('a', 'b') for outcome in ('dpo', 'sft', 'invalid')]
        intervals = cluster_intervals(rows, samples=30)
        self.assertEqual(intervals['dpo_win_rate'], [1/3, 1/3])
        self.assertEqual(intervals['format_delta'], [0, 0])

    def test_positive_trials_and_strict_minimums(self):
        cfg = config()
        self.assertEqual(len(cfg['trials']), 2)
        self.assertTrue(all(t['beta'] > 0 and 0 < t['learning_rate'] < .001 for t in cfg['trials']))
        self.assertGreaterEqual(cfg['min_train_pairs'], 24)


if __name__ == '__main__':
    unittest.main()
