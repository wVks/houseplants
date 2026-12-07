"""Замороженная содержательная разметка LLM-ассистента, с проверкой происхождения."""
from __future__ import annotations

from collections import Counter
import shutil

from .common import (ROOT, config, digest, latest, prompt_messages, prompts,
                     read_json, read_jsonl, sha256, write_json, write_jsonl)

REVIEW = ROOT / 'rk2/review'


def validate(run_dir):
    protocol = read_json(REVIEW / 'protocol.json')
    source_hash = protocol['source_candidates_sha256']
    if sha256(run_dir / 'candidates.jsonl') != source_hash or sha256(REVIEW / 'source_candidates.jsonl') != source_hash:
        raise ValueError('Разметка относится к другим исходным SFT-кандидатам')
    candidates = latest(run_dir / 'candidates.jsonl', 'job_id')
    refs = {f"{split}:{row['id']}": row for split in ('train', 'validation') for row in prompts(split)}
    expected = {f'{split}:{ident}' for split in ('train', 'validation') for ident in protocol[f'selected_{split}_ids']}
    annotations = read_jsonl(REVIEW / 'annotations.jsonl')
    if len(annotations) != len(expected) or {r['pair_id'] for r in annotations} != expected:
        raise ValueError('Не все отобранные пары имеют ровно одно решение')
    for record in annotations:
        pair_id, decision = record['pair_id'], record['decision']
        if pair_id not in refs or decision not in ('0', '1', 'tie', 'exclude_both'):
            raise ValueError('Недопустимое решение или раздел разметки')
        ref = refs[pair_id]
        pair = [candidates[pair_id+f':{i}'] for i in range(2)]
        answers = [p['answer'] for p in pair]
        if record['input_hash'] != digest({'question': ref['question'], 'reference_facts': ref['reference_facts'], 'answers': answers}):
            raise ValueError('Изменился контекст рассмотренной пары ' + pair_id)
        if not record['rationale'].strip() or record['confidence'] not in ('high', 'medium'):
            raise ValueError('Нет обоснования или уверенности ' + pair_id)
        for i in range(2):
            quote = record[f'evidence_{i}']
            if not quote or quote not in answers[i]:
                raise ValueError('Недословная цитата разметки ' + pair_id)
        if decision in ('0', '1'):
            if any(p['truncated'] or not p['answer'] for p in pair) or answers[0] == answers[1]:
                raise ValueError('Обрезанная, пустая или одинаковая пара не может обучать DPO')
            if record['chosen_quality'] != 'partial' or not record['chosen_limitations'].strip():
                raise ValueError('Нужно явно сохранить недостатки выбранного ответа')
    counts = {split: dict(Counter(r['decision'] for r in annotations if r['pair_id'].startswith(split+':')))
              for split in ('train', 'validation')}
    for split, minimum in (('train', config()['min_train_pairs']), ('validation', config()['min_validation_pairs'])):
        accepted = counts[split].get('0', 0)+counts[split].get('1', 0)
        if accepted < minimum:
            raise ValueError(f'Недостаточно обоснованных {split}-пар: {accepted} < {minimum}')
    return {'protocol': config()['preference_protocol'], 'source_candidates_sha256': source_hash,
            'reviewer_type': protocol['reviewer_type'], 'independent_human_expert': False,
            'reviewed_pairs': len(annotations), 'decisions': counts,
            'all_quotes_literal': True, 'test_used': False,
            'annotations_sha256': sha256(REVIEW / 'annotations.jsonl')}


def build(run_dir):
    audit = validate(run_dir)
    candidates = latest(run_dir / 'candidates.jsonl', 'job_id')
    annotations = {r['pair_id']: r for r in read_jsonl(REVIEW / 'annotations.jsonl')}
    for split in ('train', 'validation'):
        rows, outcomes = [], Counter()
        for ref in prompts(split):
            pair_id = f"{split}:{ref['id']}"
            record = annotations.get(pair_id)
            outcome = record['decision'] if record else 'not_selected_for_review'
            outcomes[outcome] += 1
            if outcome not in ('0', '1'):
                continue
            chosen = int(outcome)
            rows.append({'id': ref['id'], 'group_id': ref['group_id'], 'plant': ref['plant'], 'topic': ref['topic'],
                'prompt': prompt_messages(ref),
                'chosen': [{'role': 'assistant', 'content': candidates[pair_id+f':{chosen}']['answer']}],
                'rejected': [{'role': 'assistant', 'content': candidates[pair_id+f':{1-chosen}']['answer']}],
                'chosen_job_id': pair_id+f':{chosen}', 'rejected_job_id': pair_id+f':{1-chosen}',
                'preference_protocol': config()['preference_protocol'], 'review_id': pair_id,
                'origin': 'actual_rk1_sft_candidates_reviewed_by_codex_llm_assistant',
                'rationale': record['rationale'], 'chosen_limitations': record['chosen_limitations'],
                'chosen_quality': record['chosen_quality'], 'confidence': record['confidence']})
        frozen = REVIEW / f'preferences_{split}.jsonl'
        if frozen.is_file() and read_jsonl(frozen) != rows:
            raise ValueError('Экспортированные предпочтения не соответствуют исходной разметке ' + split)
        write_jsonl(run_dir / f'preferences/{split}.jsonl', rows)
        audit[split] = {'source_prompts': len(prompts(split)), 'accepted': len(rows), 'outcomes': dict(outcomes)}
    write_json(run_dir / 'preferences/audit.json', audit)
    shutil.copytree(REVIEW, run_dir / 'preference_review', dirs_exist_ok=True)
    print('Готовая разметка проверена:', {s: audit[s]['accepted'] for s in ('train', 'validation')}, flush=True)
    return audit
