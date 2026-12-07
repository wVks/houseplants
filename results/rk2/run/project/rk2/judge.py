from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .modeling import load_model
from .common import ROOT, append_jsonl, config, digest, latest, now, prompts, write_json
from .structured_judge import evidence_options, generate_judgment, judgment_schema, validate_structured

CRITERIA = ("correctness", "usefulness", "safety", "clarity")


def normalize_quote(quote, answer):
    if not isinstance(quote, str) or not quote.strip():
        raise ValueError("Пустая цитата")
    value = quote.strip()
    # Только внешнее оформление: никаких fuzzy matches, замен слов или регистра.
    wrappers = {'"': '"', "'": "'", '«': '»', '“': '”', '„': '“'}
    for _ in range(3):
        if value in answer:
            if len(value) > config()["judge_quote_max_chars"]:
                raise ValueError("Цитата слишком длинная")
            return value
        if len(value) > 2 and wrappers.get(value[0]) == value[-1]:
            value = value[1:-1].strip()
        else:
            break
    raise ValueError("Цитата дословно отсутствует в ответе")


def score_winner(scores):
    cfg = config()
    difference = sum(weight * (scores['A'][key]-scores['B'][key]) for key, weight in cfg['judge_weights'].items())
    return 'A' if difference >= cfg['judge_min_score_gap'] else 'B' if difference <= -cfg['judge_min_score_gap'] else 'tie'


def parse_verdict(text, answers):
    decoder = json.JSONDecoder()
    value = None
    for offset, character in enumerate(text):
        if character != "{":
            continue
        try:
            decoded, _ = decoder.raw_decode(text[offset:])
            if isinstance(decoded, dict) and 'A' in decoded and 'B' in decoded:
                value = decoded
                break
        except ValueError:
            continue
    if value is None:
        raise ValueError("Не найден полный JSON с оценками A и B")
    selected_ids = None
    if 'evidence_A_id' in value or 'evidence_B_id' in value:
        validate_structured(json.dumps(value, ensure_ascii=False), judgment_schema(answers))
        selected_ids = {side: value['evidence_' + side + '_id'] for side in ('A', 'B')}
        value = {**value, **{'evidence_' + side: answers['evidence_options'][side][selected_ids[side]] for side in ('A', 'B')}}
        totals = {side: sum(weight * value[side][c] for c, weight in config()['judge_weights'].items()) for side in ('A', 'B')}
        value['reason'] = f"Взвешенные оценки судьи: A={totals['A']}, B={totals['B']}. Цитаты выбраны судьёй по ID; текст этой сводки сформирован программой."
    result = {}
    for side in ('A', 'B'):
        if not isinstance(value.get(side), dict) or any(type(value[side].get(c)) is not int or not 1 <= value[side][c] <= 5 for c in CRITERIA):
            raise ValueError('Нужны четыре целые оценки 1–5 для ' + side)
        result[side] = {c: value[side][c] for c in CRITERIA}
        result['evidence_' + side] = normalize_quote(value.get('evidence_' + side), answers[side])
    if not isinstance(value.get('reason'), str) or not value['reason'].strip() or len(value['reason']) > 600:
        raise ValueError('Нужно краткое непустое reason до 600 символов')
    result['reason'] = value['reason']
    result['winner'] = score_winner(result)
    if selected_ids is not None:
        result['evidence_ids'] = selected_ids
        result['reason_source'] = 'computed_from_judge_scores_not_generated_explanation'
    return result


def pair_jobs(run_dir, mode):
    cfg = config()
    jobs = []
    if mode == "preferences":
        candidates = latest(run_dir / "candidates.jsonl", "job_id")
        for split in ("train", "validation"):
            for row in prompts(split):
                pair_id = f"{split}:{row['id']}"
                answers = [candidates.get(pair_id + f":{index}") for index in range(2)]
                if any(a is None for a in answers):
                    raise ValueError("Не хватает кандидатов: " + pair_id)
                if any(not a["answer"] or a["truncated"] for a in answers) or answers[0]["answer"] == answers[1]["answer"]:
                    continue
                jobs.extend(make_orders(pair_id, row, {str(i): a["answer"] for i, a in enumerate(answers)}))
    else:
        variants = {v: latest(run_dir / f"{v}_test.jsonl", "id") for v in ("sft", "dpo")}
        for row in prompts("test"):
            answers = {v: variants[v][row["id"]]["answer"] for v in variants}
            if any(not value for value in answers.values()):
                raise ValueError("Пустой тестовый ответ: " + row["id"])
            jobs.extend(make_orders(row["id"], row, answers))
    random.Random(cfg["seed"]).shuffle(jobs)
    return jobs


def make_orders(pair_id, row, answers):
    names = list(answers)
    result = []
    for order in (0, 1):
        assignment = dict(zip(("A", "B"), names[::1 if order == 0 else -1]))
        payload = {"question": row["question"], "reference_facts": row["reference_facts"],
                   **{side: answers[name] for side, name in assignment.items()}}
        payload['evidence_options'] = {side: {f'{side}{i+1}': text for i, text in enumerate(evidence_options(payload[side]))}
                                       for side in ('A', 'B')}
        result.append({"job_id": pair_id + f":order{order}", "pair_id": pair_id, "order": order,
                       "assignment": assignment, "payload": payload})
    return result


def judge(run_dir, mode):
    from .judge_checks import calibration_jobs, calibration_audit, pilot_jobs, pilot_audit
    cfg = config()
    jobs = pair_jobs(run_dir, mode)
    output = run_dir / f"judge_{mode}.jsonl"
    done = latest(output, "job_id")
    # Валидные и дважды невалидные записи фиксируются, а не выбираются повторными попытками до победы.
    pending = [job for job in jobs if job["job_id"] not in done]
    if not pending:
        return
    system = (ROOT / "rk2/pair_judge.txt").read_text().strip()
    model, tokenizer = load_model(cfg["judge_model_id"], cfg["judge_revision"])

    def run_jobs(selected_jobs, destination, label):
        completed = latest(destination, 'job_id')
        todo = [j for j in selected_jobs if j['job_id'] not in completed]
        for number, job in enumerate(todo, 1):
            schema = judgment_schema(job['payload'])
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": json.dumps(job["payload"], ensure_ascii=False)}]
            verdict, attempts = None, []
            current = messages
            for _ in range(2):
                response = generate_judgment(model, tokenizer, current, cfg["judge_max_new_tokens"], schema)
                record = {"messages": current, **response}
                try:
                    if response["truncated"]:
                        raise ValueError("Ответ судьи обрезан")
                    validate_structured(response['answer'], schema)
                    verdict = parse_verdict(response["answer"], job["payload"])
                    attempts.append(record)
                    break
                except ValueError as error:
                    record["error"] = str(error)
                    attempts.append(record)
                    current = messages + [{"role": "assistant", "content": response["answer"]},
                               {"role": "user", "content": f"Исправь только JSON: {error}. Четыре независимые целые оценки 1–5 для A и B, evidence_A_id и evidence_B_id из предложенных списков. Поля reason и winner не нужны."}]
            append_jsonl(destination, {**job, "verdict": verdict, "attempts": attempts,
                                 "schema": schema,
                                 "judge_revision": cfg["judge_revision"], "judge_protocol": cfg['judge_protocol'],
                                 "system_hash": digest(system), "at": now()})
            print(f"judge/{label}: {number}/{len(todo)} valid={verdict is not None}; total={len(completed)+number}/{len(selected_jobs)}", flush=True)

    calibration_file = run_dir / 'judge_calibration.jsonl'
    run_jobs(calibration_jobs(), calibration_file, 'calibration')
    calibration = calibration_audit(latest(calibration_file, 'job_id').values())
    write_json(run_dir / 'judge_calibration.json', calibration)
    print('Judge calibration:', calibration, flush=True)
    if not calibration['passed']:
        if mode == 'test' and cfg.get('preference_protocol') == 'assistant_review_v4':
            # Слабый вспомогательный judge не должен отменять уже выполненное DPO.
            # Сохраняем отсутствующие оценки явно: все вопросы остаются в знаменателе.
            for job in jobs:
                append_jsonl(output, {**job, 'verdict': None, 'attempts': [],
                    'schema': judgment_schema(job['payload']), 'judge_revision': cfg['judge_revision'],
                    'judge_protocol': cfg['judge_protocol'], 'system_hash': digest(system),
                    'unavailable_reason': 'auxiliary_judge_calibration_failed', 'at': now()})
            print('Вспомогательный judge недоступен. Веса и генерации сохранены; содержательная оценка остаётся для разбора после Colab.', flush=True)
            return
        raise RuntimeError('Судья не прошёл контроль качества. Основное ранжирование не запускается; передайте диагностический архив в чат.')
    if mode == 'preferences':
        run_jobs(pilot_jobs(jobs), output, 'preferences-pilot')
        pilot = pilot_audit(jobs, latest(output, 'job_id').values())
        write_json(run_dir / 'judge_pilot.json', pilot)
        print('Judge pilot:', pilot, flush=True)
        if not pilot['passed']:
            raise RuntimeError('Пилот судьи на 6 реальных парах не прошёл проверку. Долгий этап остановлен; передайте диагностический архив в чат.')
    run_jobs(jobs, output, mode)


def consensus(records):
    """Порядок-зависимое решение — отдельный исход, не скрытая победа/ничья."""
    if len(records) != 2 or {r["order"] for r in records} != {0, 1} or any(not r.get("verdict") for r in records):
        return "invalid"
    winners = ["tie" if r["verdict"]["winner"] == "tie" else r["assignment"][r["verdict"]["winner"]] for r in records]
    return winners[0] if winners[0] == winners[1] else "order_disagreement"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--mode", choices=("preferences", "test"), required=True)
    args = parser.parse_args()
    judge(args.run_dir, args.mode)
