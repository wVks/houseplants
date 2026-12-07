"""Переиспользование 36 фактических SFT-ответов РК1 с проверкой происхождения."""
from .common import ROOT,SFT,config,digest,latest,prompt_messages,prompts,read_json,read_jsonl,sha256,write_json,write_jsonl


def verified_rows():
    cfg=config();manifest=read_json(ROOT/'rk2/baseline_manifest.json')
    for name,checksum in manifest['files'].items():
        if sha256(ROOT/name)!=checksum:raise ValueError('Изменён источник SFT baseline: '+name)
    if cfg['sft_sha256']!=manifest['sft_sha256'] or sha256(SFT/'adapter_model.safetensors')!=manifest['sft_sha256']:
        raise ValueError('Другой SFT-адаптер; старые ответы переиспользовать нельзя')
    state=read_json(ROOT/'results/experiment/state.json')
    training=read_json(ROOT/'results/experiment/training.json')
    environment=read_json(ROOT/'results/experiment/environment.json')
    if state['fingerprint']!=manifest['source_run'] or state['status']!='computed' or training['status']!='completed':
        raise ValueError('Источник baseline не подтверждён завершённым РК1')
    if training['model_revision']!=cfg['model_revision'] or training['config']['max_new_tokens']!=cfg['max_new_tokens']:
        raise ValueError('Не совпали модель или длина генерации baseline')
    if environment['gpu']!='Tesla T4':raise ValueError('Исходный baseline получен на другой GPU')
    rows=read_jsonl(ROOT/'results/experiment/sft_test.jsonl');test={r['id']:r for r in prompts('test')}
    if len(rows)!=36 or {r['id'] for r in rows}!=set(test):raise ValueError('Нужны все 36 исходных test-ответов')
    result=[]
    for row in rows:
        ref=test[row['id']]
        if (row['messages']!=prompt_messages(ref) or row['group_id']!=ref['group_id'] or row['split']!='test'
            or row['variant']!='sft' or row['model_id']!=cfg['model_id'] or row['revision']!=cfg['model_revision']
            or row['generation']!={'do_sample':False,'max_new_tokens':cfg['max_new_tokens']}):
            raise ValueError('Несопоставимый SFT test: '+row['id'])
        if not row['answer'] or not 0<row['output_tokens']<=cfg['max_new_tokens']:
            raise ValueError('Пустой/некорректный baseline '+row['id'])
        result.append({**row,'job_id':row['id'],'candidate':0,'model_revision':row['revision'],
            'sampling':{'do_sample':False},'prompt_hash':digest(row['messages']),
            'reused_from':'RK1 frozen SFT test','source_sha256':manifest['files']['results/experiment/sft_test.jsonl']})
    return result,manifest,environment


def reuse(run_dir):
    rows,manifest,environment=verified_rows()
    path=run_dir/'sft_test.jsonl'
    existing=latest(path,'id')
    if not set(existing)<={r['id'] for r in rows}:raise ValueError('В baseline присутствуют посторонние test ID')
    if existing and any(existing[k]!=r for r in rows if (k:=r['id']) in existing):
        raise ValueError('В run уже другие SFT-ответы. Смешивать или подменять baseline нельзя.')
    write_jsonl(path,rows)
    audit={'reused':True,'n':36,'source_run':manifest['source_run'],
           'source_sha256':manifest['files']['results/experiment/sft_test.jsonl'],
           'sft_sha256':manifest['sft_sha256'],'all_prompts_and_decoding_checked':True,
           'source_environment':environment,'original_source_seconds':sum(r['seconds'] for r in rows),
           'independent_new_sft_generation_performed':False,
           'comparison_note':'Cached RK1 SFT vs new DPO; same model revision, adapter, prompts and greedy limit. DPO batch size recorded separately; floating-point batch/run variation remains a limitation.'}
    write_json(run_dir/'sft_reuse.json',audit)
    print('SFT baseline: все 36 проверенных ответов РК1 переиспользованы; GPU-генерация пропущена.',flush=True)
    return audit
