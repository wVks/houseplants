from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.common import append_jsonl, digest, now, read_json, read_jsonl, sha256, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
SFT = ROOT / "artifacts/adapter"


def config():
    return read_json(ROOT / "rk2/config.json")


def fingerprint():
    files = [p for folder in ("rk2", "src", "data", "prompts", "artifacts/adapter")
             for p in (ROOT / folder).rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
             and not any(part in ("local_checks", "tests") for part in p.relative_to(ROOT).parts)]
    return digest({str(p.relative_to(ROOT)): sha256(p) for p in sorted(files)})


def seed_for(*parts):
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def latest(path, key):
    return {row[key]: row for row in read_jsonl(path)}


def prompts(split):
    rows = read_jsonl(ROOT / f"data/{split}.jsonl")
    # Одна исходная формулировка на ситуацию: 96 / 12 / 36.
    return [row for row in rows if split != "train" or row["id"].endswith("_v0")]


def prompt_messages(row):
    return [{"role": "system", "content": (ROOT / "prompts/system.txt").read_text().strip()},
            {"role": "user", "content": row["question"]}]


def verify_inputs():
    cfg = config()
    if sha256(SFT / "adapter_model.safetensors") != cfg["sft_sha256"]:
        raise ValueError("Нужен полный проверенный SFT-адаптер РК1, а не LFS-указатель.")
    groups = {}
    for split, expected in (("train", 96), ("validation", 12), ("test", 36)):
        rows = prompts(split)
        if len(rows) != expected or len({r["group_id"] for r in rows}) != expected:
            raise ValueError("Неверное число уникальных ситуаций: " + split)
        for row in rows:
            if row["group_id"] in groups:
                raise ValueError("Утечка ситуации между частями")
            groups[row["group_id"]] = split
    return {"sft_sha256": cfg["sft_sha256"], "situations": {s: len(prompts(s)) for s in ("train", "validation", "test")}}
