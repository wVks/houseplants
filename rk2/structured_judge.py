"""Ограничение токенов JSON-схемой; цитаты выбираются из точных фрагментов."""
from __future__ import annotations

from functools import lru_cache
import json
import re

from .common import config

CRITERIA = ('correctness', 'usefulness', 'safety', 'clarity')


def evidence_options(answer):
    maximum = config()['judge_quote_max_chars']
    options = []
    for match in re.finditer(r'[^.!?\n]+[.!?]?', answer):
        sentence = match.group().strip()
        if sentence.rstrip(':').strip('*# ') in ('Краткий ответ', 'Рекомендации', 'Что уточнить'):
            continue
        words = list(re.finditer(r'\S+', sentence))
        for start in range(0, len(words), 8):
            end = min(start+10, len(words))
            while end > start and words[end-1].end()-words[start].start() > maximum:
                end -= 1
            if end > start and (end-start >= 2 or len(words) == 1):
                options.append(sentence[words[start].start():words[end-1].end()])
    if not options and answer.strip():
        options = [answer.strip()[:maximum].rstrip()]
    options = list(dict.fromkeys(options))
    if not options or any(not option or option not in answer for option in options):
        raise ValueError('Не удалось выделить дословные фрагменты')
    return options


def judgment_schema(payload):
    scores = {'type': 'object', 'properties': {c: {'type': 'integer', 'enum': [1, 2, 3, 4, 5]} for c in CRITERIA},
              'required': list(CRITERIA), 'additionalProperties': False}
    options = payload['evidence_options']
    return {'type': 'object', 'properties': {
        'A': scores, 'B': scores,
        'evidence_A_id': {'type': 'string', 'enum': list(options['A'])},
        'evidence_B_id': {'type': 'string', 'enum': list(options['B'])},
    }, 'required': ['A', 'B', 'evidence_A_id', 'evidence_B_id'], 'additionalProperties': False}


def validate_structured(text, schema):
    value = json.loads(text)
    if not isinstance(value, dict) or set(value) != set(schema['required']):
        raise ValueError('Отсутствуют обязательные поля JSON или появились лишние')
    for side in ('A', 'B'):
        if not isinstance(value[side], dict) or set(value[side]) != set(CRITERIA):
            raise ValueError('Неверные поля оценок ' + side)
        if any(type(value[side][c]) is not int or value[side][c] not in (1, 2, 3, 4, 5) for c in CRITERIA):
            raise ValueError('Неверные оценки ' + side)
        if value['evidence_' + side + '_id'] not in schema['properties']['evidence_' + side + '_id']['enum']:
            raise ValueError('ID цитаты не из разрешённых дословных фрагментов')
    return value


@lru_cache(maxsize=2)
def tokenizer_data(tokenizer):
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
    return build_token_enforcer_tokenizer_data(tokenizer)


def prefix_for_schema(tokenizer, schema):
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.characterlevelparser import CharacterLevelParserConfig
    from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
    data = tokenizer_data(tokenizer)
    settings = CharacterLevelParserConfig(alphabet=data.tokenizer_alphabet,
        max_consecutive_whitespaces=2, force_json_field_order=True)
    # В 0.11.3 context.alphabet_without_quotes фиксируется при создании parser,
    # а TokenEnforcer затем сбрасывает остальные настройки. Инициализируем сразу
    # полным алфавитом Qwen (включая кириллицу) и восстанавливаем свои ограничения.
    parser = JsonSchemaParser(schema, config=settings)
    prefix = build_transformers_prefix_allowed_tokens_fn(data, parser)
    parser.config = settings
    return prefix


def generate_judgment(model, tokenizer, messages, max_new_tokens, schema):
    import torch
    prefix = prefix_for_schema(tokenizer, schema)
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
        return_tensors='pt', return_dict=True).to(model.device)
    model.eval()
    with torch.inference_mode():
        tokens = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            prefix_allowed_tokens_fn=prefix, use_cache=True)[0, inputs['input_ids'].shape[1]:].tolist()
    return {'answer': tokenizer.decode(tokens, skip_special_tokens=True), 'output_tokens': len(tokens),
            'input_tokens': inputs['input_ids'].shape[1],
            'truncated': not tokens or tokens[-1] != tokenizer.eos_token_id,
            'format_enforced': 'lm-format-enforcer/0.11.3'}
