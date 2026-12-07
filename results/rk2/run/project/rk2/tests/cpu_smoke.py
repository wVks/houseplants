"""Настоящие DPO steps и reload на tiny Qwen2, не результат эксперимента РК2."""
from __future__ import annotations

import tempfile
from pathlib import Path


def main():
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM, set_seed
    from rk2.common import ROOT, config, write_json
    from rk2.train import adapter_digest, make_trainer, two_adapters
    set_seed(42)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / 'artifacts/adapter', local_files_only=True)
    # Тот же tokenizer и Qwen2 forward/logits_to_keep, но случайные веса в 1 маленьком слое.
    tiny = Qwen2Config(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
                       num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                       max_position_embeddings=1024, eos_token_id=tokenizer.eos_token_id,
                       pad_token_id=tokenizer.pad_token_id, tie_word_embeddings=True)
    with tempfile.TemporaryDirectory(prefix='rk2-cpu-') as directory:
        folder = Path(directory)
        base = Qwen2ForCausalLM(tiny)
        base_state = {k: v.detach().clone() for k, v in base.state_dict().items()}
        sft = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, lora_dropout=0,
                            target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
        # Ненулевой SFT: отличаем reference от базы с отключённым адаптером.
        for name, parameter in sft.named_parameters():
            if 'lora_B' in name:
                torch.nn.init.normal_(parameter, std=.1)
        sft.save_pretrained(folder / 'sft', safe_serialization=True)
        fresh = Qwen2ForCausalLM(tiny)
        fresh.load_state_dict(base_state)
        model = two_adapters(fresh, folder / 'sft')
        model.config.use_cache = False
        initial = adapter_digest(model, 'default')
        assert initial == adapter_digest(model, 'reference')
        rows = [{'id': str(i), 'prompt': [{'role': 'user', 'content': f'Полить растение {i}?'}],
                 'chosen': [{'role': 'assistant', 'content': 'Сначала проверьте влажность грунта.'}],
                 'rejected': [{'role': 'assistant', 'content': 'Поливайте каждый час.'}]} for i in range(4)]
        trial = {'name': 'cpu', 'beta': .1, 'learning_rate': .001}
        trainer = make_trainer(model, tokenizer, rows, rows[:2], folder / 'checkpoints', trial, cpu=True, smoke=True)
        before = trainer.evaluate()
        assert abs(before['eval_rewards/margins']) < 1e-6, before
        trainer.get_train_dataloader()
        # Precomputed reference действительно совпадает с SFT и отличается от отключённых адаптеров.
        batch = trainer.data_collator([trainer.train_dataset[0]])
        ref_chosen, ref_rejected = trainer.compute_ref_log_probs(batch)
        with model.disable_adapter(), torch.no_grad():
            base_forward = trainer.concatenated_forward(model, batch, is_ref_model=True)
        assert not torch.allclose(ref_chosen, base_forward['chosen_logps'], atol=1e-5)
        trainer.train()
        after = trainer.evaluate()
        assert adapter_digest(model, 'reference') == initial
        assert adapter_digest(model, 'default') != initial
        assert after['eval_rewards/margins'] > before['eval_rewards/margins']
        assert after['eval_loss'] < before['eval_loss']
        # Trainer masks только prompt: отдельно проверяем EOS и отсутствие обрезания.
        encoded = trainer.train_dataset[0]
        assert encoded['chosen_input_ids'][-1] == tokenizer.eos_token_id
        assert encoded['chosen_input_ids'].count(tokenizer.eos_token_id) == 1
        model.eval()
        inputs = tokenizer('Проверка', return_tensors='pt')
        with torch.no_grad():
            expected = model(**inputs).logits
        model.save_pretrained(folder / 'final', selected_adapters=['default'], safe_serialization=True)
        reloaded_base = Qwen2ForCausalLM(tiny)
        reloaded_base.load_state_dict(base_state)
        reloaded = PeftModel.from_pretrained(reloaded_base, folder / 'final').eval()
        with torch.no_grad():
            actual = reloaded(**inputs).logits
        assert torch.allclose(expected, actual, atol=1e-6)
        # Проверяем реальный resume: default должен восстановиться из корня,
        # reference — остаться исходным SFT. В pinned Trainer это требует
        # отсутствия копии reference/subdir внутри policy checkpoints.
        checkpoint = folder / 'checkpoints/checkpoint-2'
        assert not (checkpoint / 'reference').exists()
        fresh_for_resume = Qwen2ForCausalLM(tiny)
        fresh_for_resume.load_state_dict(base_state)
        resumed_model = two_adapters(fresh_for_resume, folder / 'sft')
        resumed_model.config.use_cache = False
        resumed_trainer = make_trainer(resumed_model, tokenizer, rows, rows[:2], folder / 'resumed', trial, cpu=True, smoke=True)
        resumed_trainer._load_from_checkpoint(str(checkpoint))
        assert adapter_digest(resumed_model, 'default') == adapter_digest(model, 'default')
        assert adapter_digest(resumed_model, 'reference') == initial
        resumed_trainer.args.max_steps = 4
        resumed_trainer.train(resume_from_checkpoint=str(checkpoint))
        assert resumed_trainer.state.global_step == 4
        assert adapter_digest(resumed_model, 'reference') == initial
        result = {'test': 'tiny_random_CPU_Qwen2_not_real_3B_experiment', 'steps': trainer.state.global_step,
                  'before': before, 'after': after, 'sft_reference_distinct_from_base': True,
                  'reference_unchanged': True, 'policy_changed': True, 'reload_logits_match': True,
                  'checkpoint_policy_restored': True, 'resumed_to_step': resumed_trainer.state.global_step}
        write_json(ROOT / 'rk2/local_checks/cpu_smoke.json', result)
        print(result)


if __name__ == '__main__':
    main()
