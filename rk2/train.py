"""DPOTrainer: одна NF4-база, два адаптера из одного SFT checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import math
import shutil
import time
from pathlib import Path

from .common import ROOT, SFT, config, now, read_json, read_jsonl, sha256, write_json


def two_adapters(base, path):
    from peft import PeftModel
    model = PeftModel.from_pretrained(base, str(path), adapter_name="default", is_trainable=True)
    model.load_adapter(str(path), adapter_name="reference", is_trainable=False)
    model.set_adapter("default")
    return model


def adapter_digest(model, name):
    from peft import get_peft_model_state_dict
    return state_dict_digest(get_peft_model_state_dict(model,adapter_name=name))


def state_dict_digest(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().float().contiguous().numpy().tobytes())
    return digest.hexdigest()


def reference_columns(dataset):
    """datasets>=4 возвращает Column; JSON нужны обычные списки чисел."""
    result={key:[float(value) for value in dataset[key]]
            for key in ('ref_chosen_logps','ref_rejected_logps')}
    if any(len(values)!=len(dataset) or not all(math.isfinite(v) for v in values) for values in result.values()):
        raise ValueError('Неполные или неконечные reference log-probs')
    return result


def export_reference_logps(trainer,destination):
    for split,dataset in (('train',trainer.train_dataset),('validation',trainer.eval_dataset)):
        write_json(destination/f'reference_logps_{split}.json',reference_columns(dataset))


def saved_training_record(destination,cfg,trial,smoke,train_count,val_count,reference_digest):
    marker=next((destination/name for name in ('training.json','training_pending.json') if (destination/name).is_file()),None)
    if marker is None:return None
    result=read_json(marker)
    expected_steps=2 if smoke else math.ceil(cfg['epochs']*math.ceil(train_count/cfg['gradient_accumulation_steps']))
    valid=(result['trial']==trial and result['smoke']==smoke
           and result['train_pairs']==train_count and result['validation_pairs']==val_count
           and result['model_revision']==cfg['model_revision'] and result['sft_sha256']==cfg['sft_sha256']
           and result['reference_unchanged'] and result['policy_changed']
           and result['initial_adapter_digest']==result['final_reference_digest']==reference_digest
           and result['steps']==expected_steps and result.get('numerics',{}).get('optimizer_updates',0)>0
           and result['numerics']['amp_skipped_steps']<=cfg.get('max_amp_skips',3)
           and sha256(destination/'adapter/adapter_model.safetensors')==result['adapter_sha256']
           and (destination/'log_history.json').is_file())
    if not valid:raise ValueError('Не подтверждено завершённое обучение: '+str(destination))
    return result


def finish_saved_training(trainer,destination,cfg,trial,smoke,reference_digest):
    result=saved_training_record(destination,cfg,trial,smoke,len(trainer.train_dataset),len(trainer.eval_dataset),reference_digest)
    if result is None:return False
    print('Обученный адаптер и реальные обновления проверены. Завершаем экспорт без optimizer.step.',flush=True)
    trainer.get_train_dataloader()
    trainer.get_eval_dataloader()
    if adapter_digest(trainer.model,'reference')!=reference_digest:
        raise ValueError('Reference изменился при восстановлении экспорта')
    export_reference_logps(trainer,destination)
    result['reference_export_recovered_at']=now()
    write_json(destination/'training.json',result)
    print('Reference JSON восстановлены; сохранённые веса не изменены.',flush=True)
    return True


def training_rows(rows, tokenizer, max_length):
    """Экспорт conversational; для Trainer явно фиксируем prompt + completion + один EOS."""
    result = []
    for row in rows:
        prompt = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
        pair = {"prompt": prompt, **{side: row[side][0]["content"] for side in ("chosen", "rejected")}}
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        for side in ("chosen", "rejected"):
            completion_ids = tokenizer(pair[side], add_special_tokens=False)["input_ids"]
            if tokenizer.eos_token_id in completion_ids:
                raise ValueError("В тексте ответа уже есть специальный EOS")
            # TRL 0.23.1 добавляет EOS самостоятельно, max_* ниже отключены.
            if len(prompt_ids) + len(completion_ids) + 1 > max_length:
                raise ValueError("Запрещено молча обрезать пару " + row["id"])
        result.append(pair)
    return result


def make_trainer(model, tokenizer, train_rows, validation_rows, output, trial, *, cpu=False, smoke=False):
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer
    from .numerics import TrainingNumerics
    cfg = config()

    class PolicyCheckpointDPOTrainer(DPOTrainer):
        def create_accelerator_and_postprocess(self):
            super().create_accelerator_and_postprocess()
            scaler=self.accelerator.scaler
            if scaler is not None and not cpu:
                state=scaler.state_dict()
                state.update(scale=float(cfg.get('fp16_init_scale',32)),_growth_tracker=0)
                scaler.load_state_dict(state)
                print('FP16 GradScaler initial scale:',scaler.get_scale(),flush=True)

        def compute_ref_log_probs(self, batch):
            # При precompute Trainer может ещё не обернуть model.forward в AMP.
            # Reference и policy должны считаться в одинаковой FP16-среде на T4.
            with self.accelerator.autocast():
                return super().compute_ref_log_probs(batch)

        def _save(self, output_dir=None, state_dict=None):
            super()._save(output_dir, state_dict)
            # Transformers 4.56.2 при наличии adapter-subdirs загружает только их,
            # пропуская default в корне checkpoint. Reference восстанавливается из
            # исходного SFT отдельно; сохраняем в checkpoints только policy/default.
            reference_copy = Path(output_dir or self.args.output_dir) / "reference"
            if reference_copy.is_dir():
                shutil.rmtree(reference_copy)

    args = DPOConfig(
        output_dir=str(output), num_train_epochs=cfg["epochs"], max_steps=2 if smoke else -1,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=1 if smoke else cfg["gradient_accumulation_steps"],
        learning_rate=trial["learning_rate"], beta=trial["beta"], loss_type="sigmoid",
        model_adapter_name="default", ref_adapter_name="reference",
        precompute_ref_log_probs=True, precompute_ref_batch_size=1,
        max_length=cfg["max_length"], max_prompt_length=None, max_completion_length=None,
        use_logits_to_keep=True, disable_dropout=True, reference_free=False,
        fp16=not cpu, bf16=False, use_cpu=cpu,
        optim="adamw_torch" if cpu else "paged_adamw_8bit", max_grad_norm=0.3,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        warmup_ratio=0.0 if smoke else 0.1, lr_scheduler_type="cosine",
        eval_strategy="steps" if smoke else "epoch", eval_steps=2 if smoke else None,
        save_strategy="steps" if smoke else "epoch", save_steps=2 if smoke else 500,
        save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_rewards/accuracies", greater_is_better=True,
        logging_steps=1, logging_nan_inf_filter=False, report_to="none",
        seed=cfg["seed"], data_seed=cfg["seed"], dataloader_num_workers=0,
        eval_accumulation_steps=1, remove_unused_columns=False, save_safetensors=True,
        dataloader_pin_memory=not cpu,
    )
    numerics=TrainingNumerics(Path(output).parent/'numerics.json',cfg.get('max_amp_skips',3))
    trainer = PolicyCheckpointDPOTrainer(model=model, ref_model=None, args=args, processing_class=tokenizer,
        train_dataset=Dataset.from_list(training_rows(train_rows, tokenizer, cfg["max_length"])),
        eval_dataset=Dataset.from_list(training_rows(validation_rows, tokenizer, cfg["max_length"])),
        callbacks=[numerics])
    numerics.accelerator=trainer.accelerator
    trainer.rk2_numerics=numerics
    return trainer


def train(run_dir, trial_name, smoke=False):
    import torch
    from peft import prepare_model_for_kbit_training
    from transformers import set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from .modeling import load_model
    cfg = config()
    trial = next(t for t in cfg["trials"] if t["name"] == trial_name)
    name = "smoke" if smoke else trial_name
    destination = run_dir / "trials" / name
    destination.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    base, tokenizer = load_model(cfg["model_id"], cfg["model_revision"])
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                         gradient_checkpointing_kwargs={"use_reentrant": False})
    model = two_adapters(base, SFT)
    model.config.use_cache = False
    initial_policy, initial_ref = adapter_digest(model, "default"), adapter_digest(model, "reference")
    if initial_policy != initial_ref:
        raise RuntimeError("Policy и reference должны начинаться с одного SFT-адаптера")
    train_data = read_jsonl(run_dir / "preferences/train.jsonl")
    val_data = read_jsonl(run_dir / "preferences/validation.jsonl")
    if smoke:
        train_data, val_data = train_data[:8], val_data[:4]
    trainer = make_trainer(model, tokenizer, train_data, val_data, destination / "checkpoints", trial, smoke=smoke)
    if finish_saved_training(trainer,destination,cfg,trial,smoke,initial_ref):
        return
    checkpoint = get_last_checkpoint(str(destination / "checkpoints"))
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    if not checkpoint:
        before = trainer.evaluate()
        write_json(destination / "initial_metrics.json", before)
        if abs(before["eval_rewards/margins"]) > 0.02:
            raise RuntimeError("Начальный reward margin должен быть близок к нулю: проверьте SFT-reference")
    training = trainer.train(resume_from_checkpoint=checkpoint)
    numerical_audit=trainer.rk2_numerics.snapshot()
    if numerical_audit['optimizer_updates']<1:
        raise RuntimeError('Не было ни одного действительного обновления optimizer')
    metrics = trainer.evaluate()
    ref_unchanged = adapter_digest(model, "reference") == initial_ref
    policy_changed = adapter_digest(model, "default") != initial_policy
    if not ref_unchanged or not policy_changed:
        raise RuntimeError("Reference изменился или DPO policy не обучилась")
    target = destination / "adapter"
    model.save_pretrained(target, selected_adapters=["default"], safe_serialization=True)
    tokenizer.save_pretrained(target)
    for filename in ("BASE_MODEL_LICENSE.txt", "Notice.txt"):
        shutil.copy2(SFT / filename, target / filename)
    (target / "Notice.txt").write_text((SFT / "Notice.txt").read_text() +
        "\nFurther modified: preference alignment with DPO for Рубежный контроль 2. Built with Qwen.\n", encoding="utf-8")
    result={"trial": trial, "smoke": smoke,
        "train_pairs": len(train_data), "validation_pairs": len(val_data),
        "sft_sha256": cfg["sft_sha256"], "model_revision": cfg["model_revision"],
        "reference": "frozen RK1 SFT adapter, NOT base model with adapters disabled",
        "reference_unchanged": ref_unchanged, "policy_changed": policy_changed,
        "initial_adapter_digest": initial_ref, "final_reference_digest": adapter_digest(model, "reference"),
        "initial_metrics": read_json(destination / "initial_metrics.json"),
        "validation_metrics": metrics, "training_metrics": training.metrics,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "steps": trainer.state.global_step, "elapsed_seconds_this_attempt": time.monotonic()-start,
        "numerics": numerical_audit,
        "peak_gpu_memory_gib": torch.cuda.max_memory_allocated()/2**30,
        "adapter_sha256": sha256(target / "adapter_model.safetensors")}
    write_json(destination / "log_history.json", trainer.state.log_history)
    write_json(destination/'training_pending.json',result)
    export_reference_logps(trainer,destination)
    # Маркер завершения записывается после всех обязательных JSON-артефактов.
    write_json(destination/'training.json',result)
    print("DPO сохранён:", target, flush=True)


def select(run_dir):
    cfg = config()
    scored = []
    for trial in cfg["trials"]:
        result = read_json(run_dir / "trials" / trial["name"] / "training.json")
        metrics = result["validation_metrics"]
        scored.append({**trial, "validation_accuracy": metrics["eval_rewards/accuracies"],
                       "validation_margin_unscaled": metrics["eval_rewards/margins"] / trial["beta"],
                       "validation_loss": metrics["eval_loss"]})
    # Loss с разными beta несопоставим напрямую. Test не читается при выборе.
    best = max(scored, key=lambda t: (t["validation_accuracy"], t["validation_margin_unscaled"], -t["learning_rate"]))
    shutil.copytree(run_dir / "trials" / best["name"] / "adapter", run_dir / "adapter", dirs_exist_ok=True)
    write_json(run_dir / "selection.json", {"criterion": "validation accuracy, then margin / beta, then lower learning rate",
        "test_used": False, "trials": scored, "selected": best["name"],
        "adapter_sha256": sha256(run_dir / "adapter/adapter_model.safetensors")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--trial")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()
    if args.select:
        select(args.run_dir)
    else:
        train(args.run_dir, args.trial or config()["trials"][0]["name"], args.smoke)
