"""Новый протокол судьи с проверенным переиспользованием SFT-кандидатов v1."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from .common import (ROOT,SFT,config, fingerprint, latest, now, prompt_messages, prompts,
                     read_json,read_jsonl, seed_for, sha256, verify_inputs, write_json)

SOURCE_FINGERPRINT = '370352876e1a4326e45140429d3310021b008b484fe5e242c133f08b640c61fa'
CANDIDATES_SHA256 = '60d46577ecb419be63914d45dcb8863811e4f52972935ce55b0b6466d1f105e0'
V2_FINGERPRINT = '66791099839726c408e6ae79ac84d262a90c70a4a70915095ba60aee2f08222e'
V3_FINGERPRINT = '6a555a59dff85fa843b44cbea575bbc03fec18efa65042101e02d22397b71848'
V4_FINGERPRINT = '40ebecac18e5072408d367dddd067af0a0b4534db48f8b14a85e679063fb1b29'
V5_FINGERPRINT = 'e93964e706e490a45df0baa0057e38c5bc5680d99bc31f3cc26124c67e0b6185'
GENERATION_KEYS = ('model_id', 'model_revision', 'sft_sha256', 'seed', 'candidates_per_prompt',
                   'temperature', 'top_p', 'max_new_tokens')


def reuse_v5_smoke(destination,run_root):
    previous=run_root/V5_FINGERPRINT[:12]
    marker=previous/'trials/smoke/training.json'
    if not marker.is_file():return False
    if read_json(previous/'state.json')['fingerprint']!=V5_FINGERPRINT:
        raise ValueError('Не совпал исходный v5 fingerprint')
    if read_json(previous/'config.json')!=config():
        raise ValueError('Параметры обучения изменились; v5 smoke нельзя переносить')
    for split in ('train','validation'):
        if read_jsonl(previous/f'preferences/{split}.jsonl')!=read_jsonl(ROOT/f'rk2/review/preferences_{split}.jsonl'):
            raise ValueError('Изменились preference-данные v5')
    from safetensors.torch import load_file
    from .train import saved_training_record,state_dict_digest
    reference=state_dict_digest(load_file(str(SFT/'adapter_model.safetensors')))
    source=marker.parent;target=destination/'trials/smoke'
    record=saved_training_record(source,config(),config()['trials'][0],True,8,4,reference)
    if (target/'training.json').exists():
        saved_training_record(target,config(),config()['trials'][0],True,8,4,reference)
        return True
    # Только завершённый адаптер и журналы. Optimizer/checkpoint копировать не надо:
    # в новом процессе восстанавливается JSON-экспорт, без ещё одного train шага.
    target.mkdir(parents=True,exist_ok=True)
    for path in sorted((source/'adapter').rglob('*')):
        if path.is_file():
            dest=target/path.relative_to(source);dest.parent.mkdir(parents=True,exist_ok=True)
            temporary=dest.with_suffix(dest.suffix+'.copying');shutil.copy2(path,temporary);temporary.replace(dest)
    for name in ('log_history.json','initial_metrics.json','numerics.json'):
        if (source/name).is_file():shutil.copy2(source/name,target/name)
    write_json(destination/'migration/v5_smoke_reuse.json',{'source_fingerprint':V5_FINGERPRINT,
        'source':str(source),'adapter_sha256':record['adapter_sha256'],'optimizer_updates':record['numerics']['optimizer_updates'],
        'reference_digest':reference,'checkpoints_copied':False,'reason':'v5 optimizer completed; only Column-to-JSON export failed'})
    write_json(target/'training.json',record)
    print('Сохранённый v5 smoke перенесён: 2 реальных обновления; повторное обучение не нужно.',file=sys.stderr,flush=True)
    return True


def validate_source(source):
    cfg = config()
    state, old_cfg = read_json(source / 'state.json'), read_json(source / 'config.json')
    if state['fingerprint'] != SOURCE_FINGERPRINT:
        raise ValueError('Это не исходный запуск из полученной диагностики')
    if set(state['completed']) != {'01_downloads', '02_sft_candidates'}:
        raise ValueError('Состояние исходного запуска изменилось. Нужна проверка перед переносом.')
    if any(cfg[key] != old_cfg[key] for key in GENERATION_KEYS):
        raise ValueError('Изменились настройки генерации: переиспользование запрещено')
    path = source / 'candidates.jsonl'
    if sha256(path) != CANDIDATES_SHA256:
        raise ValueError('Кандидаты отличаются от проверенного диагностического архива')
    candidates = latest(path, 'job_id')
    expected = {f"{split}:{row['id']}:{i}": row for split in ('train', 'validation')
                for row in prompts(split) for i in range(cfg['candidates_per_prompt'])}
    if candidates.keys() != expected.keys():
        raise ValueError('Нужны все 216 исходных кандидатов')
    for key, row in candidates.items():
        if (row['messages'] != prompt_messages(expected[key]) or row['variant'] != 'sft'
                or row['model_revision'] != cfg['model_revision'] or row['seed'] != seed_for(cfg['seed'], key)
                or row['sampling'] != {'do_sample': True, 'temperature': cfg['temperature'], 'top_p': cfg['top_p']}):
            raise ValueError('Не совпадает происхождение кандидата ' + key)
    return state


def migrate(source, run_root):
    verify_inputs()
    state = validate_source(source)
    if config().get('preference_protocol') == 'assistant_review_v4':
        from .reviewed_preferences import validate
        validate(source)
    identifier = fingerprint()
    destination = run_root / identifier[:12]
    if destination.exists():
        saved = read_json(destination / 'state.json')
        provenance = read_json(destination / 'migration/provenance.json')
        if (saved['fingerprint'] != identifier or sha256(destination / 'candidates.jsonl') != CANDIDATES_SHA256
                or provenance['source_fingerprint'] != SOURCE_FINGERPRINT):
            raise ValueError('Папка назначения уже содержит другие или неполные результаты')
        reuse_v5_smoke(destination,run_root)
        return destination
    destination.mkdir(parents=True)
    # Сначала сохраняем неизменяемую историю: ни одной старой оценки в актуальном judge JSONL.
    history = destination / 'migration/v1'
    history.mkdir(parents=True)
    for name in ('state.json', 'config.json', 'environment.json', 'input_audit.json', 'judge_preferences.jsonl'):
        if (source / name).is_file():
            shutil.copy2(source / name, history / name)
    if (source / 'logs').is_dir():
        shutil.copytree(source / 'logs', history / 'logs')
    for version, previous_fingerprint in (('v2', V2_FINGERPRINT), ('v3', V3_FINGERPRINT), ('v4', V4_FINGERPRINT), ('v5',V5_FINGERPRINT)):
        previous = run_root / previous_fingerprint[:12]
        if (previous / 'state.json').is_file():
            previous_state = read_json(previous / 'state.json')
            if previous_state['fingerprint'] == previous_fingerprint:
                old_history = destination / 'migration' / version
                old_history.mkdir(parents=True)
                for name in ('state.json', 'config.json', 'environment.json', 'judge_calibration.jsonl', 'judge_calibration.json', 'judge_pilot.json', 'judge_preferences.jsonl'):
                    if (previous / name).is_file():
                        shutil.copy2(previous / name, old_history / name)
                if (previous / 'logs').is_dir():
                    shutil.copytree(previous / 'logs', old_history / 'logs')
                if version=='v4' and (previous/'trials/smoke/initial_metrics.json').is_file():
                    shutil.copy2(previous/'trials/smoke/initial_metrics.json',old_history/'smoke_initial_metrics.json')
    shutil.copy2(source / 'candidates.jsonl', destination / 'candidates.jsonl')
    write_json(destination / 'migration/provenance.json', {
        'source_run': str(source), 'source_fingerprint': SOURCE_FINGERPRINT,
        'source_candidates_sha256': CANDIDATES_SHA256, 'destination_fingerprint': identifier,
        'migrated_at': now(), 'reused': ['candidates.jsonl'],
        'old_judgments_used_for_training': False,
        'reason': 'v1/v2 judge format failures, v3 uninformative pilot, v4 FP16 callback, v5 trained smoke successfully but failed exporting a datasets.Column. v6 converts columns to native float lists, finalizes existing trained adapters without optimizer steps and writes completion marker last. Same 34+5 preferences and two complete trials.',
        'original_candidate_generation_seconds': state.get('durations_seconds', {}).get('02_sft_candidates'),
    })
    write_json(destination / 'state.json', {'fingerprint': identifier, 'created_at': now(),
        'completed': ['01_downloads', '02_sft_candidates'],
        'reused_stages': {'02_sft_candidates': {'source_fingerprint': SOURCE_FINGERPRINT, 'sha256': CANDIDATES_SHA256}},
        'note': 'Downloads are checked again each session; 216 original SFT candidates reused with exact byte hash.'})
    reuse_v5_smoke(destination,run_root)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-run-dir', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    args = parser.parse_args()
    print(migrate(args.source_run_dir, args.run_root))
