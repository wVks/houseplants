"""Все preference-кандидаты получаются именно из сохранённой SFT-модели РК1."""
from __future__ import annotations

import argparse
from pathlib import Path

from .modeling import load_model
from .common import SFT, append_jsonl, config, digest, latest, now, prompt_messages, prompts, seed_for


def generate(run_dir, mode):
    import torch
    from transformers import set_seed
    cfg = config()
    if mode=='sft' and cfg.get('reuse_rk1_sft_test'):
        from .baseline import reuse
        reuse(run_dir)
        return
    jobs = []
    if mode == "candidates":
        for split in ("train", "validation"):
            for row in prompts(split):
                for index in range(cfg["candidates_per_prompt"]):
                    jobs.append((f"{split}:{row['id']}:{index}", split, row, index))
        output, adapter = run_dir / "candidates.jsonl", SFT
    else:
        jobs = [(row["id"], "test", row, 0) for row in prompts("test")]
        output = run_dir / f"{mode}_test.jsonl"
        adapter = SFT if mode == "sft" else run_dir / "adapter"
    done = latest(output, "job_id")
    jobs = [job for job in jobs if job[0] not in done]
    if not jobs:
        return
    model, tokenizer = load_model(cfg["model_id"], cfg["model_revision"], adapter)
    model.eval()
    if mode!='candidates' and cfg.get('test_generation_batch_size',1)>1:
        generate_batched(model,tokenizer,jobs,output,mode,cfg)
        return
    for number, (job_id, split, row, index) in enumerate(jobs, 1):
        seed = seed_for(cfg["seed"], job_id)
        set_seed(seed)
        messages = prompt_messages(row)
        inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_tensors="pt", return_dict=True).to(model.device)
        sampling = {"do_sample": True, "temperature": cfg["temperature"], "top_p": cfg["top_p"]} if mode == "candidates" else {"do_sample": False}
        with torch.inference_mode():
            tokens = model.generate(**inputs, max_new_tokens=cfg["max_new_tokens"],
                                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                                    use_cache=True, **sampling)[0, inputs["input_ids"].shape[1]:].tolist()
        append_jsonl(output, {"job_id": job_id, "id": row["id"], "group_id": row["group_id"],
            "split": split, "candidate": index, "variant": "sft" if mode == "candidates" else mode,
            "answer": tokenizer.decode(tokens, skip_special_tokens=True).strip(), "output_tokens": len(tokens),
            "input_tokens": inputs["input_ids"].shape[1], "truncated": not tokens or tokens[-1] != tokenizer.eos_token_id,
            "seed": seed, "sampling": sampling, "messages": messages, "prompt_hash": digest(messages),
            "model_revision": cfg["model_revision"], "at": now()})
        print(f"{mode}: {number}/{len(jobs)} {job_id}", flush=True)


def generate_batched(model,tokenizer,jobs,output,mode,cfg):
    import torch
    from transformers import set_seed
    batch_size=cfg['test_generation_batch_size']
    tokenizer.padding_side='left'
    for offset in range(0,len(jobs),batch_size):
        batch=jobs[offset:offset+batch_size]
        messages=[prompt_messages(job[2]) for job in batch]
        texts=[tokenizer.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in messages]
        inputs=tokenizer(texts,padding=True,add_special_tokens=False,return_tensors='pt').to(model.device)
        set_seed(cfg['seed'])
        with torch.inference_mode():
            answers=model.generate(**inputs,max_new_tokens=cfg['max_new_tokens'],do_sample=False,
                pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id,use_cache=True)
        for i,(job_id,split,row,index) in enumerate(batch):
            tokens=answers[i,inputs['input_ids'].shape[1]:].tolist()
            # После EOS generate дополняет завершённые строки PAD до длины batch.
            if tokenizer.eos_token_id in tokens:tokens=tokens[:tokens.index(tokenizer.eos_token_id)+1]
            append_jsonl(output,{'job_id':job_id,'id':row['id'],'group_id':row['group_id'],'split':split,
                'candidate':index,'variant':mode,'answer':tokenizer.decode(tokens,skip_special_tokens=True).strip(),
                'output_tokens':len(tokens),'input_tokens':int(inputs['attention_mask'][i].sum().item()),
                'truncated':not tokens or tokens[-1]!=tokenizer.eos_token_id,'seed':cfg['seed'],
                'sampling':{'do_sample':False},'messages':messages[i],'prompt_hash':digest(messages[i]),
                'model_revision':cfg['model_revision'],'generation_batch_size':len(batch),'at':now()})
            print(f'{mode}: {offset+i+1}/{len(jobs)} {job_id} (batch={len(batch)})',flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--mode", choices=("candidates", "sft", "dpo"), required=True)
    args = parser.parse_args()
    generate(args.run_dir, args.mode)
