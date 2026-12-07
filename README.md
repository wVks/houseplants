# Домашние растения — рубежные контроли 1 и 2

## Рубежный контроль 1 — SFT

Дообучение Qwen2.5-3B на T4. На 36 тестовых вопросах соблюдение формата выросло с 86,1% до 100%.

- [Отчёт PDF](report/report.pdf) · [Метрики](results/experiment/evaluation/metrics.csv) · [Логи](results/experiment/logs/)
- [Датасет SFT](data/) · [Веса LoRA](artifacts/adapter/) · [Ноутбук Colab](notebooks/colab_pipeline.ipynb)

**Запуск.** Выполните `python3 scripts/build_notebook.py`, загрузите папку `dist/houseplants` на Google Drive и выполните ячейки ноутбука на T4.

## Рубежный контроль 2 — DPO

Обучение на 39 парах предпочтений и сравнение двух настроек DPO на T4. На 36 тестовых вопросах улучшение качества относительно SFT не подтвердилось.

- [Отчёт PDF](results/rk2/report.pdf) · [Метрики](results/rk2/run/evaluation/metrics.csv) · [Графики](results/rk2/figures/) · [Логи](results/rk2/run/logs/)
- [Датасет предпочтений](results/rk2/run/preferences/) · [Веса LoRA](results/rk2/run/adapter/) · [Ноутбук Colab](notebooks/colab_dpo_reproduce.ipynb) · [Инструкция по запуску](RK2_SUBMISSION.md)

Веса обоих этапов хранятся в Git LFS. После клонирования выполните `git lfs pull`.

Для каждого задания в LMS используйте ссылку на этот репозиторий и PDF из соответствующего раздела.
