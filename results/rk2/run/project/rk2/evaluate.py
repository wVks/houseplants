from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from src.checks import validate_format
from .common import ROOT, config, latest, prompts, read_json, write_json, write_jsonl
from .judge import CRITERIA, consensus


def quantile(values, p):
    values = sorted(values)
    index = (len(values)-1)*p
    lower = int(index)
    upper = min(lower+1, len(values)-1)
    return values[lower] + (values[upper]-values[lower])*(index-lower)


def cluster_intervals(rows, samples=2000, seed=42):
    clusters = sorted({row["plant"] for row in rows})
    by_plant = {plant: [r for r in rows if r["plant"] == plant] for plant in clusters}
    rng, distributions = random.Random(seed), {"dpo_win_rate": [], "format_delta": []}
    for _ in range(samples):
        sample = [row for plant in rng.choices(clusters, k=len(clusters)) for row in by_plant[plant]]
        distributions["dpo_win_rate"].append(mean(row["outcome"] == "dpo" for row in sample))
        distributions["format_delta"].append(mean(int(row["dpo_format"])-int(row["sft_format"]) for row in sample))
    return {key: [quantile(values, .025), quantile(values, .975)] for key, values in distributions.items()}


def evaluate(run_dir):
    cfg = config()
    test = prompts("test")
    variants = {variant: latest(run_dir / f"{variant}_test.jsonl", "id") for variant in ("sft", "dpo")}
    if any(set(rows) != {r["id"] for r in test} for rows in variants.values()):
        raise ValueError("Оценка требует все 36 пар, без пропусков")
    judges = list(latest(run_dir / "judge_test.jsonl", "job_id").values())
    rows = []
    for row in test:
        pair = [j for j in judges if j["pair_id"] == row["id"]]
        record = {"id": row["id"], "group_id": row["group_id"], "plant": row["plant"], "topic": row["topic"],
                  "question": row["question"], "outcome": consensus(pair)}
        for variant in variants:
            answer = variants[variant][row["id"]]
            record[variant + "_answer"] = answer["answer"]
            record[variant + "_format"] = validate_format(answer["answer"])["passed"]
            record[variant + "_truncated"] = answer["truncated"]
            record[variant + "_words"] = len(answer["answer"].split())
            scores = [j["verdict"][side] for j in pair if j.get("verdict")
                      for side, name in j["assignment"].items() if name == variant]
            record[variant + "_scores"] = {c: mean(s[c] for s in scores) for c in CRITERIA} if scores else None
        rows.append(record)
    counts, n = Counter(r["outcome"] for r in rows), len(rows)
    legacy = latest(ROOT / "results/experiment/sft_test.jsonl", "id")
    legacy_matches = sum(legacy.get(r["id"], {}).get("answer", "").strip() == r["sft_answer"] for r in rows)
    summary = {"n": n, "judge_protocol": cfg['judge_protocol'], "judge_weights": cfg['judge_weights'],
        "preference_protocol": cfg.get('preference_protocol'), "judge_role": cfg.get('test_judge_role'),
        "judge_min_score_gap": cfg['judge_min_score_gap'],
        "outcomes": {key: counts[key] for key in ("dpo", "sft", "tie", "order_disagreement", "invalid")},
        "dpo_win_rate_all_questions": counts["dpo"]/n,
        "tie_adjusted_rate_all_questions": (counts["dpo"] + .5*counts["tie"])/n,
        "resolved_coverage": (counts["dpo"]+counts["sft"]+counts["tie"])/n,
        "valid_judge_calls": sum(j.get("verdict") is not None for j in judges), "expected_judge_calls": 2*n,
        "bootstrap_95_ci": cluster_intervals(rows, cfg["bootstrap_samples"], cfg["seed"]),
        "sft_exact_matches_to_rk1": legacy_matches,
        "automatic": {v: {"format_pass_rate": mean(r[v+"_format"] for r in rows),
                           "truncated_count": sum(r[v+"_truncated"] for r in rows),
                           "mean_words": mean(r[v+"_words"] for r in rows)} for v in variants},
        "judge_scores": {v: {c: mean(r[v+"_scores"][c] for r in rows if r[v+"_scores"] is not None)
                              if any(r[v+"_scores"] is not None for r in rows) else None for c in CRITERIA} for v in variants},
        "selection": read_json(run_dir / "selection.json"),
        "interpretation": "7B judge is an auxiliary proxy with known semantic weaknesses, not independent botanical expertise. It does not supply v4 training labels. Disagreements and invalids remain in denominator; substantive review is pending after Colab."}
    write_json(run_dir / "evaluation/summary.json", summary)
    write_jsonl(run_dir / "evaluation/paired_answers.jsonl", rows)
    with (run_dir / "evaluation/metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "SFT", "DPO"])
        for key in ("format_pass_rate", "truncated_count", "mean_words"):
            writer.writerow([key, *(summary["automatic"][v][key] for v in variants)])
        for key in CRITERIA:
            writer.writerow([key, *(summary["judge_scores"][v][key] for v in variants)])
        writer.writerow(["DPO wins / all questions", "", summary["dpo_win_rate_all_questions"]])
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    evaluate(parser.parse_args().run_dir)
