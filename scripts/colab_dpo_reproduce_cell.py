# @title РК2 — воспроизведение на T4 из комплекта
from pathlib import Path, PurePosixPath
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

from google.colab import drive

drive.mount('/content/drive')
drive_root = Path('/content/drive/MyDrive')
bundle = drive_root / 'houseplants_rk2_submission.zip'
if not shutil.which('nvidia-smi'):
    raise RuntimeError('Выберите T4 GPU в настройках среды выполнения и повторите запуск.')
if not bundle.is_file():
    raise FileNotFoundError(f'Загрузите комплект в корень «Моего диска»: {bundle.name}')

workspace = Path(tempfile.mkdtemp(prefix='houseplants_rk2_', dir='/content'))
PROJECT = workspace / 'project'
source_run = workspace / 'seed'
prefix = 'houseplants_rk2_submission/'
snapshot = 'results/rk2/run/project/'
history = 'results/rk2/run/migration/v1/'
candidate_file = 'results/rk2/run/candidates.jsonl'
sft_weight = 'artifacts/adapter/adapter_model.safetensors'

print('Извлекаем снимок эксперимента, SFT-адаптер и 216 сохранённых кандидатов.', flush=True)
with zipfile.ZipFile(bundle) as archive:
    for member in archive.infolist():
        if member.is_dir() or not member.filename.startswith(prefix):
            continue
        relative = member.filename.removeprefix(prefix)
        if relative.startswith(snapshot):
            target_root, name = PROJECT, relative.removeprefix(snapshot)
        elif relative.startswith(history):
            target_root, name = source_run, relative.removeprefix(history)
        elif relative == candidate_file:
            target_root, name = source_run, 'candidates.jsonl'
        elif relative == sft_weight:
            target_root, name = PROJECT, sft_weight
        else:
            continue
        path = PurePosixPath(name)
        target = (target_root / path).resolve()
        if path.is_absolute() or '..' in path.parts or not target.is_relative_to(target_root.resolve()):
            raise ValueError(f'Некорректный путь в архиве: {member.filename}')
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, target.open('xb') as output:
            shutil.copyfileobj(source, output)

expected = '0938a6edffe1179be417c7cfabaf4f3f91e9892d50c0669bf898c84d51a45325'
fingerprint = subprocess.check_output(
    [sys.executable, '-c', 'from rk2.common import fingerprint, verify_inputs; verify_inputs(); print(fingerprint())'],
    cwd=PROJECT, text=True,
).strip()
if fingerprint != expected:
    raise ValueError('Хеш вычислительного снимка отличается от хеша завершённого эксперимента.')

os.environ.update(
    HF_HUB_DISABLE_XET='1', HF_HUB_DOWNLOAD_TIMEOUT='120', HF_HUB_ETAG_TIMEOUT='30',
    TOKENIZERS_PARALLELISM='false', USE_TF='0', USE_FLAX='0',
)
requirements = PROJECT / 'rk2/requirements-colab.txt'
probe = """
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

for line in Path(sys.argv[1]).read_text().splitlines():
    if not line or line.startswith('#'):
        continue
    name, wanted = line.split('==')
    try:
        actual = version(name).split('+')[0]
    except PackageNotFoundError:
        actual = None
    if actual != wanted:
        print(f'{name}: {actual} → {wanted}')
"""
mismatches = subprocess.check_output([sys.executable, '-c', probe, str(requirements)], text=True)
if mismatches:
    print(mismatches, flush=True)
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y',
                    'torchvision', 'torchaudio', 'torchtext', 'librosa'], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                    '-r', str(requirements)], check=True)
subprocess.run([sys.executable, '-c', 'import torch; assert torch.cuda.is_available(), '
                '"CUDA недоступна в текущей сессии"; print("GPU:", torch.cuda.get_device_name(0))'], check=True)

run_root = drive_root / 'houseplants_rk2_reproductions'
destination = subprocess.check_output([
    sys.executable, '-m', 'rk2.recover', '--source-run-dir', str(source_run), '--run-root', str(run_root),
], cwd=PROJECT, text=True).strip()
RUN_DIR = Path(destination)
launcher = PROJECT / 'scripts/colab_dpo_run_cell.py'
exec(compile(launcher.read_text(encoding='utf-8'), str(launcher), 'exec'), globals())
