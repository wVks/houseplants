# @title Полный DPO-эксперимент и автоматическое возобновление
# Заменяет только ячейку запуска; исходный ZIP и хеш эксперимента сохраняются.
import os
import signal
import subprocess
import sys

print('Запускаем DPO. Вывод этапов будет появляться ниже.', flush=True)
print('Папка результатов:', RUN_DIR, flush=True)
process = None
try:
    process = subprocess.Popen(
        [sys.executable, '-u', '-m', 'rk2.pipeline', '--run-dir', str(RUN_DIR)],
        cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, start_new_session=True,
        env=dict(os.environ, PYTHONUNBUFFERED='1'),
    )
    for line in process.stdout:
        print(line, end='', flush=True)
    returncode = process.wait()
    if returncode:
        raise subprocess.CalledProcessError(returncode, process.args)
except KeyboardInterrupt:
    if process is not None and process.poll() is None:
        # SIGINT получает также текущий дочерний этап; pipeline может сохранить диагностику.
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
    raise
finally:
    if process is not None and process.stdout is not None:
        process.stdout.close()
    print('\nРезультаты и логи:', RUN_DIR, flush=True)
    archive = RUN_DIR / 'houseplants_rk2_results.zip'
    if archive.exists():
        from IPython.display import FileLink, display
        print('Найден архив; при прерывании он может относиться к предыдущей попытке.')
        display(FileLink(str(archive)))
