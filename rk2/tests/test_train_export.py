"""Полный train-wrapper на tiny CPU: экспорт Column и восстановление без train."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock,patch

from datasets import Dataset
import torch
from transformers import AutoTokenizer,Qwen2Config,Qwen2ForCausalLM
from peft import LoraConfig,get_peft_model

from rk2.common import ROOT,config,read_json,read_jsonl,sha256,write_json,write_jsonl
import rk2.train as training


class TrainExportTests(unittest.TestCase):
    def test_actual_datasets_column_exports_as_native_finite_float_lists(self):
        dataset=Dataset.from_list([{'ref_chosen_logps':-1.25,'ref_rejected_logps':-2.5}])
        self.assertEqual(type(dataset['ref_chosen_logps']).__name__,'Column')
        with self.assertRaises(TypeError):json.dumps(dataset['ref_chosen_logps'])
        self.assertEqual(json.loads(json.dumps(training.reference_columns(dataset),allow_nan=False)),
                         {'ref_chosen_logps':[-1.25],'ref_rejected_logps':[-2.5]})
        bad=Dataset.from_list([{'ref_chosen_logps':float('nan'),'ref_rejected_logps':-2.5}])
        with self.assertRaises(ValueError):training.reference_columns(bad)

    def test_train_exports_and_finished_adapter_is_not_trained_again(self):
        torch.set_num_threads(2)
        tokenizer=AutoTokenizer.from_pretrained(ROOT/'artifacts/adapter',local_files_only=True)
        model_cfg=Qwen2Config(vocab_size=len(tokenizer),hidden_size=16,intermediate_size=32,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,tie_word_embeddings=True,
            max_position_embeddings=1024,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
        with tempfile.TemporaryDirectory(prefix='rk2-FAKE-wrapper-') as directory:
            root=Path(directory);sft=root/'fake_sft';run=root/'fake_run'
            base=Qwen2ForCausalLM(model_cfg);base_state={k:v.detach().clone() for k,v in base.state_dict().items()}
            adapter=get_peft_model(base,LoraConfig(r=2,lora_alpha=4,lora_dropout=0,
                target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
            for n,p in adapter.named_parameters():
                if 'lora_B' in n:torch.nn.init.normal_(p,std=.01)
            adapter.save_pretrained(sft)
            for n in ('BASE_MODEL_LICENSE.txt','Notice.txt'):shutil.copy2(ROOT/'artifacts/adapter'/n,sft/n)
            for split in ('train','validation'):
                write_jsonl(run/f'preferences/{split}.jsonl',read_jsonl(ROOT/f'rk2/review/preferences_{split}.jsonl'))
            cfg={**config(),'sft_sha256':sha256(sft/'adapter_model.safetensors'),
                 'trials':[{'name':'tiny_cpu_fixture_only','beta':.1,'learning_rate':.001}]}
            real_make=training.make_trainer;forbid_training=[False];train_calls=[]
            def loader(*args,**kwargs):
                model=Qwen2ForCausalLM(model_cfg);model.load_state_dict(base_state)
                return model,tokenizer
            def make(*args,**kwargs):
                trainer=real_make(*args,**kwargs,cpu=True)
                if forbid_training[0]:trainer.train=Mock(side_effect=AssertionError('Completed adapter must not train again'))
                else:
                    original=trainer.train
                    def train(*a,**kw):train_calls.append(True);return original(*a,**kw)
                    trainer.train=train
                return trainer
            with patch.object(training,'SFT',sft),patch.object(training,'config',return_value=cfg), \
                 patch.object(training,'make_trainer',side_effect=make), \
                 patch('rk2.modeling.load_model',side_effect=loader), \
                 patch('torch.cuda.reset_peak_memory_stats'),patch('torch.cuda.max_memory_allocated',return_value=0):
                training.train(run,'tiny_cpu_fixture_only',smoke=True)
                dest=run/'trials/smoke';weight=dest/'adapter/adapter_model.safetensors'
                original_sha=sha256(weight);record=read_json(dest/'training.json')
                self.assertEqual(record['steps'],2)
                self.assertEqual(record['numerics']['optimizer_updates'],2)
                for split,size in (('train',8),('validation',4)):
                    self.assertEqual(len(read_json(dest/f'reference_logps_{split}.json')['ref_chosen_logps']),size)
                    (dest/f'reference_logps_{split}.json').unlink()
                # Точное состояние ошибки v5: веса, training.json и log_history
                # уже записаны, экспорт log-probs отсутствует.
                forbid_training[0]=True
                training.train(run,'tiny_cpu_fixture_only',smoke=True)
                self.assertEqual(len(train_calls),1)
                self.assertEqual(sha256(weight),original_sha)
                self.assertEqual(read_json(dest/'training.json')['steps'],2)
                self.assertIn('reference_export_recovered_at',read_json(dest/'training.json'))
                for split in ('train','validation'):
                    self.assertTrue((dest/f'reference_logps_{split}.json').is_file())
                # Реальный trained tiny-adapter проходит тот же путь переноса,
                # что и сохранённый smoke из полученного архива v5.
                import rk2.recover as recovery
                legacy=root/'legacy_runs';old=legacy/recovery.V5_FINGERPRINT[:12]
                shutil.copytree(run,old)
                write_json(old/'state.json',{'fingerprint':recovery.V5_FINGERPRINT})
                write_json(old/'config.json',cfg)
                destination=root/'new_run'
                with patch.object(recovery,'SFT',sft),patch.object(recovery,'config',return_value=cfg):
                    self.assertTrue(recovery.reuse_v5_smoke(destination,legacy))
                    self.assertTrue(recovery.reuse_v5_smoke(destination,legacy))
                copied=destination/'trials/smoke'
                self.assertEqual(sha256(copied/'adapter/adapter_model.safetensors'),original_sha)
                self.assertFalse((copied/'checkpoints').exists())
                self.assertEqual(read_json(copied/'training.json')['numerics']['optimizer_updates'],2)


if __name__=='__main__':unittest.main()
