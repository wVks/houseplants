"""Независимые проверки результатов и пересчёт из сырых записей."""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from .common import ROOT, config, digest, latest, prompt_messages, prompts, read_json, read_jsonl, seed_for, sha256
from .evaluate import evaluate
from .judge import pair_jobs, parse_verdict
from .judge_checks import calibration_jobs, calibration_audit, pilot_audit
from .preferences import build
from .structured_judge import judgment_schema, validate_structured


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(run_dir, skip_weights=False):
    cfg = config()
    manifest = read_json(run_dir / "manifest.json")
    for relative, entry in manifest.items():
        path = (run_dir / relative).resolve()
        require(path.is_relative_to(run_dir.resolve()), "Некорректный путь в manifest")
        require(path.is_file() and path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"],
                "Повреждён файл " + relative)
    state = read_json(run_dir / "state.json")
    require(state["status"] == "computed" and len(state["completed"]) == 15, "Запуск не завершён")
    if (run_dir / 'migration/provenance.json').is_file():
        from .recover import CANDIDATES_SHA256, SOURCE_FINGERPRINT
        migration = read_json(run_dir / 'migration/provenance.json')
        require(sha256(run_dir / 'candidates.jsonl') == CANDIDATES_SHA256 == migration['source_candidates_sha256'], 'Перенесённые кандидаты изменились')
        require(migration['source_fingerprint'] == SOURCE_FINGERPRINT and migration['old_judgments_used_for_training'] is False,
                'Не совпала история переноса')
    candidates = latest(run_dir / "candidates.jsonl", "job_id")
    expected = {}
    for split in ("train", "validation"):
        for row in prompts(split):
            for index in range(2):
                key = f"{split}:{row['id']}:{index}"
                expected[key] = row
    require(set(candidates) == set(expected), "Неполный набор из 216 SFT-кандидатов")
    for key, row in candidates.items():
        require(row["messages"] == prompt_messages(expected[key]), "Изменён prompt кандидата")
        require(row["variant"] == "sft" and row["model_revision"] == cfg["model_revision"], "Кандидат не из SFT")
        require(row["seed"] == seed_for(cfg["seed"], key), "Неверный seed")
        require(row["sampling"] == {"do_sample": True, "temperature": cfg["temperature"], "top_p": cfg["top_p"]}, "Иные параметры sampling")
    system = (ROOT / 'rk2/pair_judge.txt').read_text().strip()
    reviewed = cfg.get('preference_protocol') == 'assistant_review_v4'
    if reviewed:
        from .reviewed_preferences import validate
        require(validate(run_dir) == read_json(run_dir / 'review_validation.json'), 'Не совпал аудит разметки ассистента')
    for mode in (("calibration", "test") if reviewed else ("calibration", "preferences", "test")):
        wanted = {r["job_id"]: r for r in (calibration_jobs() if mode == 'calibration' else pair_jobs(run_dir, mode))}
        actual = latest(run_dir / f"judge_{mode}.jsonl", "job_id")
        require(set(wanted) == set(actual), "Не все перестановки judge: " + mode)
        for key, row in actual.items():
            for field in ("pair_id", "order", "assignment", "payload"):
                require(row[field] == wanted[key][field], "Искажён judge payload: " + key)
            require(row["judge_revision"] == cfg["judge_revision"], "Другая ревизия судьи")
            require(row.get('judge_protocol') == cfg['judge_protocol'] and row.get('system_hash') == digest(system), 'Другой протокол судьи')
            require(row.get('schema') == judgment_schema(row['payload']), 'Изменена JSON-схема/допустимые цитаты')
            if row.get('unavailable_reason') == 'auxiliary_judge_calibration_failed':
                require(reviewed and mode == 'test' and row['verdict'] is None and not row['attempts'], 'Неверная запись об отсутствии judge')
                require(not read_json(run_dir / 'judge_calibration.json')['passed'], 'Judge помечен отсутствующим при успешном контроле')
                continue
            require(row['attempts'][0]['messages'] == [{'role': 'system', 'content': system},
                {'role': 'user', 'content': json.dumps(row['payload'], ensure_ascii=False)}], 'Изменён исходный prompt судьи')
            require(1 <= len(row["attempts"]) <= 2, "Неверное число попыток judge")
            if row["verdict"]:
                attempt = row["attempts"][-1]
                require(not attempt["truncated"], "Обрезанный вердикт")
                require(attempt.get('format_enforced') == 'lm-format-enforcer/0.11.3', 'Не указан механизм ограничения формата')
                validate_structured(attempt['answer'], row['schema'])
                require(parse_verdict(attempt["answer"], row["payload"]) == row["verdict"], "Вердикт не совпадает с raw JSON")
    calibration = calibration_audit(latest(run_dir / 'judge_calibration.jsonl', 'job_id').values())
    require(calibration == read_json(run_dir / 'judge_calibration.json'), 'Не подтверждён контроль качества судьи')
    if not reviewed:
        require(calibration['passed'], 'Контроль судьи не пройден')
        pilot = pilot_audit(pair_jobs(run_dir, 'preferences'), latest(run_dir / 'judge_preferences.jsonl', 'job_id').values())
        require(pilot['passed'] and pilot == read_json(run_dir / 'judge_pilot.json'), 'Не подтверждён пилот судьи')
    for variant in ("sft", "dpo"):
        rows = latest(run_dir / f"{variant}_test.jsonl", "id")
        require(set(rows) == {r["id"] for r in prompts("test")}, "Неполные test-ответы")
        for ref in prompts("test"):
            row = rows[ref["id"]]
            require(row["messages"] == prompt_messages(ref) and row["sampling"] == {"do_sample": False}, "Несопоставимые test-prompts/decoding")
    if cfg.get('reuse_rk1_sft_test'):
        from .baseline import verified_rows,reuse
        expected,_,_=verified_rows()
        require(read_jsonl(run_dir/'sft_test.jsonl')==expected,'Изменён переиспользованный SFT baseline')
        with tempfile.TemporaryDirectory() as temporary:
            require(reuse(Path(temporary))==read_json(run_dir/'sft_reuse.json'),'Не подтверждён аудит SFT baseline')
    selection = read_json(run_dir / "selection.json")
    require(selection["test_used"] is False, "Test использован для выбора")
    trial_scores = []
    for trial in cfg["trials"]:
        result = read_json(run_dir / "trials" / trial["name"] / "training.json")
        require(result["reference_unchanged"] and result["policy_changed"], "Некорректное обучение")
        require(result["initial_adapter_digest"] == result["final_reference_digest"], "Reference изменился")
        require(result["sft_sha256"] == cfg["sft_sha256"] and result["trial"] == trial, "Другая основа/настройка обучения")
        if cfg.get('fp16_init_scale'):
            numerics=result.get('numerics',{})
            require(numerics.get('optimizer_updates',0)>0,'Нет подтверждённых optimizer updates')
            require(numerics.get('amp_skipped_steps',999)<=cfg['max_amp_skips'],'Слишком много AMP overflow')
        val = result["validation_metrics"]
        trial_scores.append((val["eval_rewards/accuracies"], val["eval_rewards/margins"]/trial["beta"], -trial["learning_rate"], trial["name"]))
    require(selection["selected"] == max(trial_scores)[-1], "Неверный выбор validation")
    adapter = run_dir / "adapter/adapter_model.safetensors"
    require(sha256(adapter) == selection["adapter_sha256"], "Изменились DPO-веса")
    with tempfile.TemporaryDirectory(prefix="rk2-verification-") as temporary:
        scratch = Path(temporary)
        for name in ("candidates.jsonl", "judge_preferences.jsonl", "sft_test.jsonl", "dpo_test.jsonl", "judge_test.jsonl", "selection.json"):
            if (run_dir / name).exists():
                shutil.copy2(run_dir / name, scratch / name)
        build(scratch)
        for split in ("train", "validation"):
            require(read_jsonl(scratch / f"preferences/{split}.jsonl") == read_jsonl(run_dir / f"preferences/{split}.jsonl"), "Изменены preference-метки")
        require(read_json(scratch / "preferences/audit.json") == read_json(run_dir / "preferences/audit.json"), "Не совпал аудит пар")
        evaluate(scratch)
        require(read_json(scratch / "evaluation/summary.json") == read_json(run_dir / "evaluation/summary.json"), "Не совпал пересчёт метрик")
    if not skip_weights:
        import torch
        from safetensors.torch import load_file
        tensors = load_file(str(adapter))
        require(len(tensors) == 504 and sum(t.numel() for t in tensors.values()) == 29933568, "Неверная структура LoRA")
        require(all(torch.isfinite(t).all().item() for t in tensors.values()), "NaN/Inf в весах")
    result = {"verified": True, "manifest_files": len(manifest), "preference_provenance": True,
              "raw_judgments_match": True, "metrics_recomputed": True, "weights_checked": not skip_weights}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--skip-weights", action="store_true")
    args = parser.parse_args()
    verify(args.run_dir.resolve(), args.skip_weights)
