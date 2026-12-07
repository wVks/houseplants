import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rk2.baseline import reuse,verified_rows
from rk2.common import config,read_jsonl


class BaselineTests(unittest.TestCase):
    def test_all_36_real_answers_are_reused_exactly_and_audited(self):
        rows,manifest,_=verified_rows()
        self.assertEqual(len(rows),36)
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory)
            audit=reuse(run)
            self.assertEqual(read_jsonl(run/'sft_test.jsonl'),rows)
            self.assertFalse(audit['independent_new_sft_generation_performed'])
            self.assertEqual(audit['source_sha256'],manifest['files']['results/experiment/sft_test.jsonl'])
            self.assertEqual(reuse(run),audit)

    def test_different_decoding_cannot_reuse_old_baseline(self):
        cfg={**config(),'max_new_tokens':192}
        with patch('rk2.baseline.config',return_value=cfg):
            with self.assertRaisesRegex(ValueError,'длина генерации'):
                verified_rows()


if __name__=='__main__':unittest.main()
