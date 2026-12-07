"""Последовательные GPU-процессы; Drive checkpoints; архив даже при ошибке."""
from __future__ import annotations

import argparse
import fcntl
import importlib.metadata
import os
import platform
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from .common import ROOT, config, digest, fingerprint, now, read_json, sha256, verify_inputs, write_json


def prefetch():
    cfg = config()
    if cfg.get('local_models'):
        from .modeling import validate_local_models
        print('Локальные модели проверены, внешние загрузки отключены:', validate_local_models(), flush=True)
        return
    from scripts.model_downloads import download_snapshot
    for model_id, revision in ((cfg["model_id"], cfg["model_revision"]), (cfg["judge_model_id"], cfg["judge_revision"])):
        print("Подготовка модели:", model_id, revision, flush=True)
        download_snapshot(model_id, revision)


def package_results(run_dir):
    target = run_dir / "houseplants_rk2_results.zip"
    temporary = target.with_suffix(".zip.tmp")
    files = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file() or path in (target, temporary) or path.name == "manifest.json":
            continue
        rel = path.relative_to(run_dir)
        if "checkpoints" in rel.parts or (rel.parts[0] == "trials" and "adapter" in rel.parts):
            continue
        files.append((path, rel.as_posix()))
    for directory in ("rk2", "src", "data", "prompts"):
        for path in sorted((ROOT / directory).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and "local_checks" not in path.parts and path.suffix != ".pyc":
                files.append((path, "project/" + path.relative_to(ROOT).as_posix()))
    for name in ("scripts/model_downloads.py", "scripts/colab_dpo_run_cell.py", "results/experiment/sft_test.jsonl", "results/experiment/evaluation/summary.json"):
        path = ROOT / name
        files.append((path, "project/" + name))
    if config().get('reuse_rk1_sft_test'):
        for name in ('training.json','environment.json','state.json'):
            path=ROOT/'results/experiment'/name
            files.append((path,'project/results/experiment/'+name))
    notebook = ROOT / "notebooks/colab_dpo.ipynb"
    if notebook.is_file():
        files.append((notebook, "project/notebooks/colab_dpo.ipynb"))
    if config().get('local_models'):
        # Воспроизводимость офлайн-профиля: метаданные и launcher, без второй
        # копии 20 ГиБ моделей и Linux wheels в архиве результатов.
        for name in ('requirements-offline.txt', 'requirements-lock.txt', 'model_manifest.json',
                     'wheel_manifest.json', 'bundle_profile.json', 'offline_run.py', 'setup_offline.py',
                     'run.sh', 'README.md', 'start.ipynb'):
            files.append((ROOT / name, 'project/' + name))
    # Исходный SFT доступен по неизменяемой ссылке в README; метаданные кладём
    # в снимок, а вторую копию больших исходных весов не добавляем в results.zip.
    for path in sorted((ROOT / "artifacts/adapter").glob("*")):
        if path.is_file() and path.suffix != ".safetensors":
            files.append((path, "project/" + path.relative_to(ROOT).as_posix()))
    manifest = {relative: {"sha256": sha256(path), "bytes": path.stat().st_size} for path, relative in files}
    write_json(run_dir / "manifest.json", manifest)
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, relative in files:
            archive.write(path, relative)
        archive.write(run_dir / "manifest.json", "manifest.json")
    os.replace(temporary, target)
    return target


def pipeline(run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = Path(tempfile.gettempdir()) / ("houseplants-rk2-" + digest(str(run_dir.resolve()))[:16] + ".lock")
    lock = lock_path.open("a")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock.close()
        raise RuntimeError("Этот эксперимент уже запущен") from error
    state = {"fingerprint": fingerprint(), "completed": [], "created_at": now()}
    if (run_dir / "state.json").exists():
        saved = read_json(run_dir / "state.json")
        if saved["fingerprint"] != state["fingerprint"]:
            lock.close()
            raise RuntimeError("Изменились входные файлы. Нужна новая папка результатов.")
        state = saved
    write_json(run_dir / "state.json", state)
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_XET="1", PYTHONUNBUFFERED="1",
               HF_HUB_DOWNLOAD_TIMEOUT="120", HF_HUB_ETAG_TIMEOUT="30", WANDB_DISABLED="true",USE_TF="0",USE_FLAX="0")
    logs = run_dir / "logs"
    logs.mkdir(exist_ok=True)

    def stage(name, module, *arguments, expected=(), always=False):
        if name in state["completed"] and not always:
            if any(not (run_dir / p).is_file() for p in expected):
                raise RuntimeError("Удалены результаты завершённого этапа " + name + ". Восстановите их или начните новую папку запуска.")
            print("Уже выполнено:", name, flush=True)
            return
        start = time.monotonic()
        command = [sys.executable, "-m", module, "--run-dir", str(run_dir), *map(str, arguments)]
        print("\nЭтап:", name, flush=True)
        with (logs / f"{name}.log").open("a", encoding="utf-8") as log:
            log.write(f"\n{now()} {command!r}\n")
            with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                code = process.wait()
            if code:
                raise RuntimeError(f"Этап {name}, код {code}. Лог: {logs / (name+'.log')}")
        if any(not (run_dir / p).is_file() for p in expected):
            raise RuntimeError("Не созданы ожидаемые результаты: " + name)
        if name not in state["completed"]:
            state["completed"].append(name)
        state.setdefault("durations_seconds", {})[name] = time.monotonic()-start
        write_json(run_dir / "state.json", state)
        print(f"Завершён {name}: {state['durations_seconds'][name]/60:.1f} мин",flush=True)

    try:
        audit = verify_inputs()
        write_json(run_dir / "input_audit.json", audit)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Нужна CUDA GPU. В Colab выберите T4 GPU; на сервере проверьте nvidia-smi и сборку PyTorch с CUDA.")
        packages = {name: importlib.metadata.version(name) for name in
                    ("torch", "transformers", "peft", "accelerate", "datasets", "trl", "bitsandbytes", "safetensors", "numpy", "matplotlib", "reportlab", "lm-format-enforcer", "interegular")}
        for line in (ROOT / config().get('requirements_file', 'rk2/requirements-colab.txt')).read_text().splitlines():
            if "==" in line and not line.startswith("#"):
                name, version = line.split("==")
                actual = packages[name] if '+' in version else packages[name].split('+')[0]
                if actual != version:
                    raise RuntimeError(f"Нужно {name}=={version}, установлено {packages[name]}. Выполните ячейку установки.")
        write_json(run_dir / "environment.json", {"at": now(), "python": sys.version, "platform": platform.platform(),
            "packages": packages, "gpu": torch.cuda.get_device_name(0),
            "gpu_total_memory_gib": torch.cuda.get_device_properties(0).total_memory/2**30})
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
        (run_dir / "pip-freeze.txt").write_text(freeze.stdout, encoding="utf-8")
        write_json(run_dir / "config.json", config())
        # В новой Colab-сессии Drive сохраняется, а локальный HF cache — нет.
        # Проверяем/докачиваем модели и при возобновлении завершённых этапов.
        stage("01_downloads", "rk2.pipeline", "--prefetch", always=True)
        stage("02_sft_candidates", "rk2.generate", "--mode", "candidates", expected=("candidates.jsonl",))
        if config().get('preference_protocol') == 'assistant_review_v4':
            stage('03_review_audit', 'rk2.preferences', '--audit-review-only', expected=('review_validation.json',))
        else:
            stage("03_rank_candidates", "rk2.judge", "--mode", "preferences", expected=("judge_preferences.jsonl",))
        stage("04_preferences", "rk2.preferences", expected=("preferences/audit.json", "preferences/train.jsonl", "preferences/validation.jsonl"))
        stage("05_smoke_dpo", "rk2.train", "--smoke", expected=("trials/smoke/training.json",))
        stage("06_smoke_reload", "rk2.verify_adapter", "--smoke", expected=("smoke_reload.json",))
        for index, trial in enumerate(config()["trials"], 7):
            stage(f"{index:02d}_{trial['name']}", "rk2.train", "--trial", trial["name"], expected=(f"trials/{trial['name']}/training.json",))
        stage("09_validation_selection", "rk2.train", "--select", expected=("selection.json", "adapter/adapter_model.safetensors"))
        stage("10_final_reload", "rk2.verify_adapter", expected=("adapter_reload.json",))
        stage("11_sft_test", "rk2.generate", "--mode", "sft", expected=("sft_test.jsonl",))
        stage("12_dpo_test", "rk2.generate", "--mode", "dpo", expected=("dpo_test.jsonl",))
        stage("13_pairwise_test_judge", "rk2.judge", "--mode", "test", expected=("judge_test.jsonl",))
        stage("14_evaluation", "rk2.evaluate", expected=("evaluation/summary.json",))
        stage("15_report", "rk2.report", expected=("report/report.pdf", "report/report.md"))
        state.update(status="computed", finished_at=now())
        state.pop("error", None)
        print("Вычисления завершены. Передайте архив в чат для окончательного разбора результатов.", flush=True)
    except BaseException as error:
        state.update(status="interrupted", error={"type": type(error).__name__, "message": str(error), "at": now()})
        raise
    finally:
        write_json(run_dir / "state.json", state)
        try:
            print("Результаты и диагностика:", package_results(run_dir), flush=True)
        finally:
            lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prefetch", action="store_true")
    args = parser.parse_args()
    if args.prefetch:
        prefetch()
    else:
        pipeline(args.run_dir.resolve())
