"""Собрать ZIP для сдачи и воспроизведения проверенного РК2."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PREFIX = "houseplants_rk2_submission"


def build(output: Path) -> None:
    results = ROOT / "results/rk2"
    final_manifest = results / "final_manifest.json"
    result_names = sorted(json.loads(final_manifest.read_text(encoding="utf-8")))
    paths = {
        name.removeprefix("run/project/"): results / name
        for name in result_names
        if name.startswith("run/project/")
    }
    paths.update({
        f"results/rk2/{name}": results / name
        for name in [*result_names, "final_manifest.json"]
    })
    for name in (
        ".gitattributes",
        "RK2_SUBMISSION.md",
        "RK2_MODEL_CARD.md",
        "rk2/README.md",
        "rk2/finalize.py",
        "rk2/final_review.json",
        "notebooks/colab_dpo_reproduce.ipynb",
        "scripts/colab_dpo_reproduce_cell.py",
        "scripts/build_rk2_submission.py",
        "artifacts/adapter/adapter_model.safetensors",
    ):
        paths[name] = ROOT / name
    for name in ("artifacts/adapter/adapter_model.safetensors", "results/rk2/run/adapter/adapter_model.safetensors"):
        if paths[name].stat().st_size < 1_000_000:
            raise ValueError(f"Нужны полные веса: {name}. Выполните git lfs pull.")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".zip.tmp")
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            for name, path in sorted(paths.items()):
                archive.write(path, f"{PREFIX}/{name}")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{output} ({output.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / f"{PREFIX}.zip")
    build(parser.parse_args().output)
