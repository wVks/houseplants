"""Проверки границы офлайн-режима: неверный commit, повреждение и отсутствие сети."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rk2 import modeling


class OfflineBoundaryTests(unittest.TestCase):
    def local_fixture(self, root):
        cfg = {'model_id': 'fixture/base', 'model_revision': 'base-commit',
               'judge_model_id': 'fixture/judge', 'judge_revision': 'judge-commit', 'local_models': {}}
        manifest = {'models': {}}
        for role in ('base','judge'):
            folder = root/'models'/role
            folder.mkdir(parents=True)
            (folder/'model-01.safetensors').write_bytes(b'LOCAL TEST FIXTURE; NOT REAL WEIGHTS')
            (folder/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'a':'model-01.safetensors'}}))
            files = {p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
                     for p in folder.iterdir()}
            manifest['models'][role] = {'repo_id':'fixture/'+role,'revision':role+'-commit','files':files}
            cfg['local_models']['fixture/'+role] = {'path':'models/'+role,'revision':role+'-commit'}
        (root/'model_manifest.json').write_text(json.dumps(manifest))
        cfg['local_model_manifest_sha256'] = hashlib.sha256((root/'model_manifest.json').read_bytes()).hexdigest()
        return cfg

    def test_reject_corrupt_local_weights_and_wrong_revision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg = self.local_fixture(root)
            with patch.object(modeling,'ROOT',root), patch.object(modeling,'config',return_value=cfg):
                self.assertTrue(modeling.validate_local_models(full_hashes=True)['full_sha256_checked'])
                with self.assertRaisesRegex(ValueError,'commit'):
                    modeling.local_model_path('fixture/base','wrong-revision')
                with self.assertRaises(ValueError):
                    modeling.local_model_path('some/remote-model','some-revision')
                path = root/'models/base/model-01.safetensors'
                path.write_bytes(b'X'*path.stat().st_size)
                with self.assertRaisesRegex(ValueError,'SHA256'):
                    modeling.validate_local_models(full_hashes=True)

    def test_local_prefetch_never_calls_network_downloader(self):
        from rk2.pipeline import prefetch
        with patch('rk2.pipeline.config', return_value={'local_models':{'fixture':{}}}), \
             patch.object(modeling,'validate_local_models', return_value={'models':['fixture']}) as checked, \
             patch('scripts.model_downloads.download_snapshot', side_effect=AssertionError('Network attempted')):
            prefetch()
            checked.assert_called_once_with()


if __name__ == '__main__': unittest.main()
