"""Отбор только согласованных пар, без подстановки эталонов вместо генераций."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from .common import config, latest, prompt_messages, prompts, write_json, write_jsonl
from .judge import consensus


def build(run_dir):
    cfg = config()
    if cfg.get('preference_protocol') == 'assistant_review_v4':
        from .reviewed_preferences import build as build_reviewed
        return build_reviewed(run_dir)
    candidates = latest(run_dir / "candidates.jsonl", "job_id")
    judged = list(latest(run_dir / "judge_preferences.jsonl", "job_id").values())
    audit = {}
    for split in ("train", "validation"):
        rows, outcomes = [], Counter()
        for row in prompts(split):
            pair_id = f"{split}:{row['id']}"
            pair = [candidates[pair_id + f":{index}"] for index in range(2)]
            if any(p["truncated"] or not p["answer"] for p in pair):
                outcome = "truncated_or_empty"
            elif pair[0]["answer"] == pair[1]["answer"]:
                outcome = "identical"
            else:
                outcome = consensus([r for r in judged if r["pair_id"] == pair_id])
            outcomes[outcome] += 1
            if outcome in ("0", "1"):
                chosen = int(outcome)
                rows.append({"id": row["id"], "group_id": row["group_id"], "plant": row["plant"],
                    "topic": row["topic"], "prompt": prompt_messages(row),
                    "chosen": [{"role": "assistant", "content": pair[chosen]["answer"]}],
                    "rejected": [{"role": "assistant", "content": pair[1-chosen]["answer"]}],
                    "chosen_job_id": pair[chosen]["job_id"], "rejected_job_id": pair[1-chosen]["job_id"],
                    "judge_job_ids": [pair_id + f":order{order}" for order in (0, 1)],
                    "judge_protocol": cfg['judge_protocol'],
                    "origin": "rk1_sft_sampled_both_order_consensus"})
        write_jsonl(run_dir / f"preferences/{split}.jsonl", rows)
        audit[split] = {"source_prompts": len(prompts(split)), "accepted": len(rows), "outcomes": dict(outcomes)}
    write_json(run_dir / "preferences/audit.json", audit)
    print(audit, flush=True)
    for split, minimum in (("train", cfg["min_train_pairs"]), ("validation", cfg["min_validation_pairs"])):
        if audit[split]["accepted"] < minimum:
            raise RuntimeError(f"Слишком мало качественных {split}-пар: {audit[split]['accepted']} < {minimum}. "
                               "Скачайте диагностический архив: протокол не будет автоматически ослаблен ради обучения.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument('--audit-review-only', action='store_true')
    args = parser.parse_args()
    if args.audit_review_only:
        from .reviewed_preferences import validate
        result = validate(args.run_dir)
        write_json(args.run_dir / 'review_validation.json', result)
        print(result, flush=True)
    else:
        build(args.run_dir)
