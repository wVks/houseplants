# Рубежный контроль 2 — DPO

На Tesla T4 завершились 15 этапов за 38 минут 27 секунд с моделями в кэше. Обе настройки прошли по 3 эпохи и 15 обновлений. По validation выбран checkpoint первой эпохи с `beta=0.1`, `learning_rate=5e-6`.

На 36 тестовых вопросах судья присудил 0 побед DPO, 1 победу SFT и 30 ничьих. В пяти случаях результат зависел от порядка ответов. Train loss снизился, а validation loss вырос. Общего улучшения качества относительно SFT эксперимент не подтвердил.

## Материалы

| Материал | Файл или папка |
| --- | --- |
| Итоговый отчёт, 9 страниц | [PDF](results/rk2/report.pdf), [Markdown](results/rk2/report.md) |
| 39 пар предпочтений и протокол | [Train, 34](results/rk2/run/preferences/train.jsonl), [validation, 5](results/rk2/run/preferences/validation.jsonl), [протокол и разметка](results/rk2/run/preference_review/) |
| DPO LoRA | [Веса и конфигурация](results/rk2/run/adapter/), [скачать safetensors](https://media.githubusercontent.com/media/wVks/houseplants/main/results/rk2/run/adapter/adapter_model.safetensors), [описание адаптера](RK2_MODEL_CARD.md) |
| Ответы и содержательный разбор | [Все 36 пар](results/rk2/appendix_answers.md) |
| Числа и кривые | [Метрики CSV](results/rk2/run/evaluation/metrics.csv), [динамика обучения](results/rk2/figures/), [логи](results/rk2/run/logs/) |
| Снимок кода с T4 и результаты проверки | [Код](results/rk2/run/project/), [проверка](results/rk2/verification.json) |

В `results/rk2/run/` хранится оригинальный архив вычислений в распакованном виде. Его автоматический отчёт фиксирует состояние на момент завершения Colab. Для сдачи используется итоговый `results/rk2/report.pdf` с последующим анализом.

## Проверка сохранённых результатов

Из корня распакованного комплекта, в окружении с зависимостями из `rk2/requirements-colab.txt`:

```bash
python -m rk2.verify_results --run-dir results/rk2/run
```

Команда проверяет 205 исходных записей manifest, происхождение пар, сырые решения судьи и целостность LoRA. Она пересчитывает метрики из сохранённых ответов и выполняется на CPU. Пары загружаются в `datasets` напрямую:

```python
from datasets import load_dataset

pairs = load_dataset("json", data_files={
    "train": "results/rk2/run/preferences/train.jsonl",
    "validation": "results/rk2/run/preferences/validation.jsonl",
})
```

## Воспроизведение на T4 в Colab

Чтобы собрать архив из репозитория, клонируйте проект с Git LFS и выполните сборщик ZIP. Сборка использует только файлы репозитория и стандартную библиотеку Python.

```bash
git lfs install
git clone https://github.com/wVks/houseplants.git
cd houseplants
git lfs pull
python3 scripts/build_rk2_submission.py
```

1. Загрузите `dist/houseplants_rk2_submission.zip` в корень «Моего диска». Откройте [ноутбук](notebooks/colab_dpo_reproduce.ipynb) через **Файл → Открыть блокнот → Загрузить** или скопируйте [ячейку](scripts/colab_dpo_reproduce_cell.py) в открытый ноутбук.
2. Выберите T4 GPU, выполните все ячейки и подтвердите подключение Google Drive. Ячейка извлечёт вычислительный снимок, исходный SFT-адаптер и 216 кандидатов. Версии пакетов и контрольная сумма вычислительного снимка проверяются перед запуском.
3. Пайплайн проверит разметку, выполнит smoke с нуля, обе настройки DPO и сравнение на 36 вопросах. Для SFT используется сохранённый тестовый baseline РК1. Результаты и архив появятся в `MyDrive/houseplants_rk2_reproductions/0938a6edffe1/`. При отключении повторный запуск продолжает с сохранённого состояния.

При холодном старте Colab загружает более 20 ГБ базовых моделей. Время зависит от сети и доступных ресурсов. Замер 38 минут 27 секунд относится к завершённому запуску с кэшем и восстановленным результатом первого smoke-обучения. Для воспроизведения предусмотрено новое smoke-обучение. Исторический код генерации 216 кандидатов находится в `results/rk2/run/project/rk2/generate.py`, а зафиксированные оценки 60 сравнений — в `results/rk2/run/preference_review/`.

## Сдача

Для LMS нужны ссылка на репозиторий и файл [report.pdf](results/rk2/report.pdf). Веса хранятся через Git LFS. [Репозиторий houseplants](https://github.com/wVks/houseplants).
