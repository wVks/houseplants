"""Две DPO-итерации на реальных строках датасета, но tiny случайной CPU-модели."""
from pathlib import Path
import tempfile


def main():
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM, set_seed
    from rk2.common import ROOT, read_jsonl, write_json
    from rk2.train import two_adapters, make_trainer, adapter_digest
    torch.set_num_threads(2); set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(ROOT/'artifacts/adapter', local_files_only=True)
    cfg = Qwen2Config(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=1024,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id, tie_word_embeddings=True)
    with tempfile.TemporaryDirectory(prefix='rk2-real-pairs-cpu-') as directory:
        folder = Path(directory)
        base = Qwen2ForCausalLM(cfg)
        state = {k:v.detach().clone() for k,v in base.state_dict().items()}
        adapter = get_peft_model(base, LoraConfig(r=2,lora_alpha=4,lora_dropout=0,
            target_modules=['q_proj','v_proj'], task_type='CAUSAL_LM'))
        for name, parameter in adapter.named_parameters():
            if 'lora_B' in name: torch.nn.init.normal_(parameter, std=.1)
        adapter.save_pretrained(folder/'sft', safe_serialization=True)
        fresh = Qwen2ForCausalLM(cfg); fresh.load_state_dict(state)
        model = two_adapters(fresh, folder/'sft'); model.config.use_cache=False
        before = adapter_digest(model, 'default')
        train = read_jsonl(ROOT/'rk2/review/preferences_train.jsonl')[:4]
        valid = read_jsonl(ROOT/'rk2/review/preferences_validation.jsonl')[:2]
        trainer = make_trainer(model, tokenizer, train, valid, folder/'checkpoints',
            {'name':'tiny_CPU_test_only','beta':.1,'learning_rate':.001}, cpu=True, smoke=True)
        initial = trainer.evaluate()
        trainer.train()
        final = trainer.evaluate()
        assert adapter_digest(model, 'reference')==before
        assert adapter_digest(model, 'default')!=before
        model.save_pretrained(folder/'final', selected_adapters=['default'], safe_serialization=True)
        model.eval(); inputs=tokenizer('Проверка загрузки',return_tensors='pt')
        with torch.no_grad(): expected=model(**inputs).logits
        base_reload=Qwen2ForCausalLM(cfg);base_reload.load_state_dict(state)
        reload=PeftModel.from_pretrained(base_reload,folder/'final').eval()
        with torch.no_grad(): actual=reload(**inputs).logits
        assert torch.allclose(expected,actual,atol=1e-6)
        result={'test':'tiny_random_CPU_model_with_actual_preference_rows_not_3B_T4_training',
            'steps':trainer.state.global_step,'actual_train_pairs_used':len(train),'actual_validation_pairs_used':len(valid),
            'reference_unchanged':True,'policy_changed':True,'reload_logits_match':True,
            'initial_loss':initial['eval_loss'],'final_validation_loss':final['eval_loss'],
            'semantic_improvement_claimed':False}
        write_json(ROOT/'rk2/local_checks/cpu_actual_preferences.json',result)
        print(result)


if __name__ == '__main__':main()
