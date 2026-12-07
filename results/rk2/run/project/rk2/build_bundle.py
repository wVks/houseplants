"""Обычная папка + ZIP + короткий notebook, без встроенных данных."""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

from .common import ROOT, sha256, verify_inputs, write_json


def cell(kind, source, index):
    result = {"cell_type": kind, "id": f"rk2-{index}", "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def build():
    verify_inputs()
    sources = [
      ("markdown", '''# Рубежный контроль 2: DPO на T4

1. Загрузите **houseplants_rk2.zip** в корень «Моего диска» (распаковывать не нужно). Можно вместо ZIP загрузить папку **houseplants_rk2**.
2. Выберите **Среда выполнения → Сменить среду выполнения → T4 GPU**.
3. Нажмите **Выполнить все**, подтвердите доступ к Drive и дождитесь вычислений. API-ключи не нужны. Загрузка моделей превышает 20 GB, полный запуск может занять несколько часов.

Этот ноутбук продолжает реальный SFT из РК1: собирает предпочтения, запускает DPOTrainer с двумя настройками, выбирает модель на validation и сравнивает с SFT на 36 вопросах. Прогресс и checkpoints сохраняются в Drive. При обрыве повторите «Выполнить все». Архив результатов создаётся также при ошибке; передайте его в чат для анализа и завершения отчёта.
'''),
      ("code", '''# @title Подключить Drive и подготовить обычные файлы
PROJECT_SOURCE = "/content/drive/MyDrive/houseplants_rk2.zip" # @param {type:"string"}
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import hashlib, shutil, tempfile, zipfile

source = Path(PROJECT_SOURCE)
if not source.exists() and source.suffix == '.zip' and source.with_suffix('').is_dir():
    source = source.with_suffix('')
if not source.exists():
    raise FileNotFoundError(f'Загрузите houseplants_rk2.zip в Мой диск или исправьте PROJECT_SOURCE: {source}')
local = Path(tempfile.mkdtemp(prefix='houseplants_rk2_', dir='/content'))
if source.is_file():
    with zipfile.ZipFile(source) as archive:
        for member in archive.infolist():
            target = (local / member.filename).resolve()
            if not target.is_relative_to(local.resolve()):
                raise ValueError('Некорректный путь в ZIP')
        archive.extractall(local)
    PROJECT = local / 'houseplants_rk2'
else:
    PROJECT = local / 'houseplants_rk2'
    shutil.copytree(source, PROJECT, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
required = ['rk2/pipeline.py', 'rk2/requirements-colab.txt', 'data/test.jsonl',
            'artifacts/adapter/adapter_model.safetensors']
missing = [name for name in required if not (PROJECT / name).is_file()]
if missing:
    raise FileNotFoundError(f'Неполная папка: {missing}')
print('Проект:', PROJECT)
'''),
      ("code", '''# @title Установить фиксированные зависимости
import os, subprocess, sys
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '120'
os.environ['HF_HUB_ETAG_TIMEOUT'] = '30'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y',
                'torchvision', 'torchaudio', 'torchtext', 'librosa'], check=False)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                '-r', str(PROJECT / 'rk2/requirements-colab.txt')], check=True)
# Модели и обучение запускаются в новых процессах, использующих установленные версии.
print('Зависимости установлены')
'''),
      ("code", '''# @title Папка результатов и проверка GPU
import subprocess, sys
identifier = subprocess.check_output([sys.executable, '-c',
    'from rk2.common import fingerprint, verify_inputs; verify_inputs(); print(fingerprint()[:12])'],
    cwd=PROJECT, text=True).strip()
RUN_DIR = Path('/content/drive/MyDrive/houseplants_rk2_runs') / identifier
RUN_DIR.mkdir(parents=True, exist_ok=True)
print('Результаты и checkpoints:', RUN_DIR)
subprocess.run(['nvidia-smi'], check=True)
'''),
      ("code", (ROOT / 'scripts/colab_dpo_run_cell.py').read_text()),
      ("code", '''# @title Скачать результаты или диагностический архив
from google.colab import files
archive = RUN_DIR / 'houseplants_rk2_results.zip'
if archive.is_file():
    files.download(str(archive))
else:
    print('Архив не найден. Передайте в чат текст ошибки выше. Папка:', RUN_DIR)
'''),
    ]
    notebook = {"nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                     "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"name": "colab_dpo.ipynb"}},
        "cells": [cell(kind, source, i) for i, (kind, source) in enumerate(sources)]}
    notebook_path = ROOT / "notebooks/colab_dpo.ipynb"
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
    bundle = ROOT / "dist/houseplants_rk2"
    bundle.mkdir(parents=True, exist_ok=True)
    paths = [path for directory in ("rk2", "src", "data", "prompts", "artifacts/adapter")
             for path in (ROOT / directory).rglob("*")
             if path.is_file() and "__pycache__" not in path.parts and "local_checks" not in path.parts and path.suffix != ".pyc"]
    paths += [ROOT / name for name in ("scripts/model_downloads.py", "scripts/colab_dpo_run_cell.py", "results/experiment/sft_test.jsonl",
              "results/experiment/evaluation/summary.json", "results/experiment/training.json",
              "results/experiment/environment.json", "results/experiment/state.json", "notebooks/colab_dpo.ipynb")]
    expected = {p.relative_to(ROOT).as_posix() for p in paths} | {"README.md", "colab_dpo.ipynb", "upload_manifest.json"}
    for old in bundle.rglob("*"):
        if old.is_file() and old.relative_to(bundle).as_posix() not in expected:
            old.unlink()
    for source in paths:
        target = bundle / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    shutil.copy2(notebook_path, bundle / "colab_dpo.ipynb")
    shutil.copy2(ROOT / "rk2/README.md", bundle / "README.md")
    write_json(bundle / "upload_manifest.json", {p.relative_to(bundle).as_posix(): sha256(p)
        for p in sorted(bundle.rglob("*")) if p.is_file() and p.name != "upload_manifest.json"})
    archive_path = ROOT / "dist/houseplants_rk2.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(bundle.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(bundle.parent))
    print("Ноутбук:", notebook_path, notebook_path.stat().st_size, "bytes")
    print("Папка:", bundle)
    print("Архив:", archive_path, f"{archive_path.stat().st_size/2**20:.1f} MiB")


if __name__ == "__main__":
    build()
