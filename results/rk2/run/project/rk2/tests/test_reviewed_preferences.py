import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rk2.common import read_jsonl
from rk2.reviewed_preferences import REVIEW, build, validate


class ReviewedPreferenceTests(unittest.TestCase):
    def test_real_source_compiles_exact_frozen_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            shutil.copy2(REVIEW/'source_candidates.jsonl', run/'candidates.jsonl')
            audit = build(run)
            self.assertEqual(audit['train']['accepted'], 34)
            self.assertEqual(audit['validation']['accepted'], 5)
            self.assertFalse(audit['independent_human_expert'])
            self.assertEqual(audit['reviewed_pairs'], 60)
            for split in ('train', 'validation'):
                self.assertEqual(read_jsonl(run/f'preferences/{split}.jsonl'), read_jsonl(REVIEW/f'preferences_{split}.jsonl'))
            train = {r['group_id'] for r in read_jsonl(run/'preferences/train.jsonl')}
            valid = {r['group_id'] for r in read_jsonl(run/'preferences/validation.jsonl')}
            self.assertFalse(train & valid)

    def test_wrong_source_and_invented_evidence_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run, copy = root/'run', root/'review'
            run.mkdir(); shutil.copytree(REVIEW, copy)
            shutil.copy2(REVIEW/'source_candidates.jsonl', run/'candidates.jsonl')
            rows = read_jsonl(copy/'annotations.jsonl')
            rows[0]['evidence_0'] = 'This quote is absent from the actual source.'
            (copy/'annotations.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
            with patch('rk2.reviewed_preferences.REVIEW', copy):
                with self.assertRaisesRegex(ValueError, 'цитата'):
                    validate(run)
            with (run/'candidates.jsonl').open('a') as stream: stream.write('\n')
            with self.assertRaisesRegex(ValueError, 'другим'):
                validate(run)


if __name__ == '__main__':
    unittest.main()
