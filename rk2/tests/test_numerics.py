import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from rk2.numerics import TrainingNumerics


class NumericsTests(unittest.TestCase):
    def callback(self,path,skipped=False,max_skips=3):
        callback=TrainingNumerics(path,max_skips)
        callback.accelerator=SimpleNamespace(optimizer_step_was_skipped=skipped,
            scaler=SimpleNamespace(get_scale=lambda:16.0))
        return callback

    def test_expected_amp_skip_is_audited_and_does_not_hide_bad_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'numerics.json';c=self.callback(p,skipped=True)
            state=SimpleNamespace(global_step=1,log_history=[{'step':1,'grad_norm':float('inf')}])
            c.on_step_end(None,state,None)
            logs={'loss':.693,'rewards/chosen':0.0,'grad_norm':float('inf')}
            c.on_log(None,state,None,logs)
            self.assertIsNone(logs['grad_norm'])
            self.assertEqual(c.snapshot()['optimizer_updates'],0)
            self.assertEqual(json.loads(p.read_text())['last_logs']['grad_norm'],'inf')
            self.assertIsNone(state.log_history[-1]['grad_norm'])
            with self.assertRaisesRegex(RuntimeError,'loss'):
                c.on_log(None,state,None,{'loss':float('nan'),'grad_norm':float('inf')})
            c.accelerator.optimizer_step_was_skipped=False
            state.global_step=2;c.on_step_end(None,state,None)
            c.on_log(None,state,None,{'loss':.69,'grad_norm':.7})
            self.assertEqual(c.snapshot()['optimizer_updates'],1)

    def test_inf_grad_without_skipped_update_is_fatal(self):
        with tempfile.TemporaryDirectory() as directory:
            c=self.callback(Path(directory)/'n.json')
            with self.assertRaisesRegex(RuntimeError,'grad_norm'):
                c.on_log(None,SimpleNamespace(global_step=1),None,{'loss':.69,'grad_norm':float('inf')})

    def test_repeated_overflow_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            c=self.callback(Path(directory)/'n.json',skipped=True,max_skips=1)
            c.on_step_end(None,SimpleNamespace(global_step=1),None)
            with self.assertRaisesRegex(RuntimeError,'Повторяющиеся'):
                c.on_step_end(None,SimpleNamespace(global_step=2),None)

    def test_resume_audit_discards_steps_after_saved_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'n.json';c=self.callback(p)
            for n in range(1,4):c.on_step_end(None,SimpleNamespace(global_step=n),None)
            resumed=self.callback(p)
            resumed.on_train_begin(None,SimpleNamespace(global_step=2),None)
            self.assertEqual([e['step'] for e in resumed.events],[1,2])


if __name__=='__main__':unittest.main()
