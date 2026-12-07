import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer
from rk2.common import ROOT,config,prompts,prompt_messages,read_jsonl
from rk2.generate import generate_batched


class BatchedGenerationTests(unittest.TestCase):
    def test_left_padding_input_lengths_and_eos_trimming(self):
        tokenizer=AutoTokenizer.from_pretrained(ROOT/'artifacts/adapter',local_files_only=True)
        captured={}
        def generate(**kwargs):
            captured.update(kwargs)
            suffix=torch.tensor([[1000,tokenizer.eos_token_id,tokenizer.pad_token_id,tokenizer.pad_token_id],
                                 [1001,1002,1003,1004]])
            return torch.cat([kwargs['input_ids'],suffix],dim=1)
        model=SimpleNamespace(device=torch.device('cpu'),generate=generate)
        refs=[prompts('test')[0],prompts('test')[-1]]
        jobs=[(r['id'],'test',r,0) for r in refs]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'fixture.jsonl'
            generate_batched(model,tokenizer,jobs,path,'dpo',{**config(),'max_new_tokens':4,'test_generation_batch_size':2})
            rows=read_jsonl(path)
            self.assertEqual(tokenizer.padding_side,'left')
            self.assertFalse(captured['do_sample'])
            self.assertEqual(rows[0]['output_tokens'],2)
            self.assertFalse(rows[0]['truncated'])
            self.assertEqual(rows[1]['output_tokens'],4)
            self.assertTrue(rows[1]['truncated'])
            for row,ref in zip(rows,refs):
                self.assertEqual(row['input_tokens'],len(tokenizer.apply_chat_template(prompt_messages(ref),tokenize=True,add_generation_prompt=True)))
                self.assertEqual(row['messages'],prompt_messages(ref))


if __name__=='__main__':unittest.main()
