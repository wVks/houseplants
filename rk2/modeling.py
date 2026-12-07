"""Загрузка Qwen из локального офлайн-пакета или прежний Colab loader."""
from __future__ import annotations

from pathlib import Path
import hashlib

from .common import ROOT, config, read_json, sha256


def local_model_path(model_id, revision):
    cfg = config()
    mapping = cfg.get('local_models')
    if not mapping:
        return None
    entry = mapping.get(model_id)
    if not entry or entry['revision'] != revision:
        raise ValueError('Модель/commit не соответствуют офлайн-пакету: ' + model_id)
    directory = (ROOT / entry['path']).resolve()
    if not directory.is_relative_to(ROOT.resolve()) or not directory.is_dir():
        raise FileNotFoundError('Не найдена локальная модель: ' + str(directory))
    return directory


def validate_local_models(full_hashes=False):
    cfg = config()
    manifest_path = ROOT / 'model_manifest.json'
    if sha256(manifest_path) != cfg['local_model_manifest_sha256']:
        raise ValueError('Изменён манифест локальных моделей')
    manifest = read_json(manifest_path)
    checked = []
    for model_id, revision in ((cfg['model_id'], cfg['model_revision']), (cfg['judge_model_id'], cfg['judge_revision'])):
        directory = local_model_path(model_id, revision)
        entry = next((m for m in manifest['models'].values() if m['repo_id'] == model_id), None)
        if entry is None or entry['revision'] != revision or directory is None:
            raise ValueError('Не совпадает происхождение локальной модели ' + model_id)
        for name, spec in entry['files'].items():
            path = (directory / name).resolve()
            if not path.is_relative_to(directory) or not path.is_file() or path.stat().st_size != spec['bytes']:
                raise ValueError('Отсутствует/неполный файл модели: ' + str(path))
            if not spec.get('sha256'):
                raise ValueError('Нет контрольной суммы файла модели ' + name)
            if full_hashes:
                print('Проверка SHA256:', model_id, name, flush=True)
                h = hashlib.sha256()
                with path.open('rb') as stream:
                    while chunk := stream.read(8*1024*1024): h.update(chunk)
                if h.hexdigest() != spec['sha256']:
                    raise ValueError('Неверный SHA256 модели ' + name)
        index = read_json(directory / 'model.safetensors.index.json')
        if not set(index['weight_map'].values()) <= set(entry['files']):
            raise ValueError('В пакете отсутствуют shards из index модели')
        checked.append({'model_id': model_id, 'revision': revision, 'path': str(directory), 'files': len(entry['files'])})
    return {'models': checked, 'full_sha256_checked': full_hashes}


def load_model(model_id, revision, adapter=None):
    directory = local_model_path(model_id, revision)
    if directory is None:
        from src.modeling import load_model as online_load
        return online_load(model_id, revision, adapter)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA недоступна. Проверьте выдачу NVIDIA GPU и совместимость PyTorch/драйвера.')
    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False,
        torch_dtype=torch.float16, quantization_config=BitsAndBytesConfig(load_in_4bit=True,
        bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16),
        device_map={'': 0}, attn_implementation='sdpa', low_cpu_mem_usage=True)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(Path(adapter).resolve()), is_trainable=False, local_files_only=True)
    return model, tokenizer
