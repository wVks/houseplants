"""Отчёт по реальным данным; после Colab нужен содержательный разбор в чате."""
from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

from .common import ROOT, config, read_json, read_jsonl, write_json


def figures(run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = run_dir / "report/figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for trial in config()["trials"]:
        history = read_json(run_dir / "trials" / trial["name"] / "log_history.json")
        for axis, key, title in zip(axes, ("loss", "rewards/chosen", "rewards/margins"),
                                    ("DPO loss", "Rewards: chosen / rejected", "Reward margin")):
            points = [h for h in history if key in h]
            axis.plot([h["step"] for h in points], [h[key] for h in points], marker=".", label=trial["name"])
            if key == "rewards/chosen":
                axis.plot([h["step"] for h in points], [h["rewards/rejected"] for h in points], linestyle="--")
            axis.set(xlabel="Optimizer step", title=title)
            axis.grid(alpha=.25)
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(folder / f"training.{ext}", dpi=160)
    plt.close(fig)
    summary = read_json(run_dir / "evaluation/summary.json")
    fig, axis = plt.subplots(figsize=(7, 3.5))
    labels = list(summary["outcomes"])
    axis.bar(labels, [summary["outcomes"][key] for key in labels])
    axis.set(ylabel="Questions", title="SFT vs DPO: both-order consensus")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(folder / f"wins.{ext}", dpi=160)
    plt.close(fig)


def build_report(run_dir):
    cfg = config()
    summary = read_json(run_dir / "evaluation/summary.json")
    audit = read_json(run_dir / "preferences/audit.json")
    selected = summary["selection"]["selected"]
    trained = read_json(run_dir / "trials" / selected / "training.json")
    pairs = read_jsonl(run_dir / "evaluation/paired_answers.jsonl")
    preferences = read_jsonl(run_dir / "preferences/train.jsonl")
    folder = run_dir / "report"
    folder.mkdir(parents=True, exist_ok=True)
    figures(run_dir)
    fmt = lambda x: f"{x:.1%}"
    ci = summary["bootstrap_95_ci"]["dpo_win_rate"]
    sections = [
      ("1. РК2: постановка и связь с РК1", [
        "Built with Qwen. Выравнивание помощника по домашним растениям методом Direct Preference Optimization. "
        "Цель — повысить фактическую корректность, применимость, ясность русского текста и осторожность рекомендаций, сохранив структуру ответа.",
        f"Основа: {cfg['model_id']} ({cfg['model_revision']}); SFT-адаптер из завершённого РК1 с SHA256 {cfg['sft_sha256']}. "
        "SFT повторно не обучается. Policy и reference начинают с этого же адаптера. Тест РК1 сохранён: 36 вопросов по 12 растениям.",
        f"Результат реального запуска: DPO победил в {summary['outcomes']['dpo']} из {summary['n']} вопросов "
        f"({fmt(summary['dpo_win_rate_all_questions'])}); SFT: {summary['outcomes']['sft']}; ничьи: {summary['outcomes']['tie']}; "
        f"несогласие при перестановке: {summary['outcomes']['order_disagreement']}; невалидные: {summary['outcomes']['invalid']}.",
        "Это автоматически собранный отчёт о вычислениях. Полные ответы и исходные решения судьи сохранены для последующего содержательного анализа; "
        "автоматическая оценка не заменяет независимую предметную экспертизу."
      ]),
      ("2. Протокол preference-данных", [
        "Используются 96 уникальных train-ситуаций РК1 и 12 validation. Из трёх train-перефразировок берётся только v0. "
        "Разбиение по group_id исключает попадание одной ситуации в разные части. Тест не используется для preference-сбора или выбора параметров.",
        f"SFT генерирует два ответа на каждый вопрос: temperature={cfg['temperature']}, top_p={cfg['top_p']}, лимит "
        f"{cfg['max_new_tokens']} новых токенов, отдельный воспроизводимый seed на ответ. Ни chosen, ни rejected не подменяются эталоном.",
        "Пустые, обрезанные и дословно совпавшие ответы исключаются. Отдельный Qwen2.5-7B-Instruct получает вопрос, справочные факты "
        "и анонимные A/B. Предпочтение вычисляется из оценок: 3×correctness + 2×usefulness + 3×safety + clarity; "
        "разница меньше 2 баллов означает ничью. Две оценки с обратным порядком должны выбрать одного кандидата. Ничьи, несогласие и ошибки JSON исключаются из обучения. "
        "Модель выбирает ID точных фрагментов; программа подставляет исходный текст. LM Format Enforcer ограничивает генерацию JSON-схемой, "
        "оценками 1–5 и разрешёнными ID. Сводка reason вычисляется программой и так помечена; свободное объяснение LLM не генерируется. "
        "Смысловую обоснованность выбранного фрагмента ограничение формата не доказывает.",
        "Первая попытка ранжирования остановилась после 36 сравнений: 18 невалидных решений, среди 18 валидных 16 содержали "
        "единицы по всем восьми критериям вопреки положительным объяснениям. Шаблон с готовыми числами заменён рубрикой без заполненного JSON. "
        "Версия v2 затем остановилась на 6 контрольных сравнениях: 4 невалидных, 2 валидных. Причины: не-JSON формат и недословные/пропущенные цитаты. "
        "Версия v3 использует обязательную схему и ID цитат. Старые решения сохранены только для истории; 216 SFT-кандидатов переиспользованы без изменения байтов. "
        "До долгой разметки судья проходит 6 контрольных сравнений, затем пилот на 6 настоящих парах: "
        "не менее 80% валидных вызовов и 2 устойчивых неничейных предпочтений. Успех контроля не доказывает качество всей разметки.",
        "Для контрольных хороших ответов correctness/safety должны быть ≥4 и выше плохих минимум на 2. Вместо "
        "абсолютного порога плохого ≤2 из v2 проверяется относительная различимость; это изменение зафиксировано до DPO/test.",
        f"Принято train={audit['train']['accepted']}/{audit['train']['source_prompts']}, validation="
        f"{audit['validation']['accepted']}/{audit['validation']['source_prompts']}. Отсев: {audit}. "
        "Это синтетические предпочтения одного судьи. Отбор согласованных пар уменьшает позиционную нестабильность, но создаёт смещение к более очевидным различиям."
      ]),
      ("3. Примеры preference-пар", [
        "Примеры ниже выбраны по порядку id из реально принятых train-пар. Полный набор доступен в preferences/train.jsonl "
        "и preferences/validation.jsonl; исходные ответы — candidates.jsonl; оценки, выбранные цитаты и обе перестановки — judge_preferences.jsonl.",
        *[f"{row['id']}\nВопрос: {row['prompt'][-1]['content']}\nChosen:\n{row['chosen'][0]['content']}\nRejected:\n{row['rejected'][0]['content']}"
          for row in sorted(preferences, key=lambda r: r['id'])[:1]],
        "Предпочтение судьи — метка для оптимизации, а не доказанный ботанический эталон. После загрузки результатов следует отдельно проверить, "
        "подтверждает ли текст обоснование, и отметить реальные ошибки chosen и rejected."
      ]),
      ("4. DPO: обучение и выбор настроек", [
        "Обучение выполняется настоящим TRL DPOTrainer 0.23.1 с sigmoid DPO loss: "
        "−log σ(β[(log π(chosen)−log πref(chosen))−(log π(rejected)−log πref(rejected))]). "
        "Положительный reward margin означает сдвиг вероятностей в сторону chosen относительно SFT, а не гарантированно лучший свободный ответ.",
        "Одна NF4-база, FP16 compute, два LoRA-адаптера: обучаемый default и reference, загруженные из SFT РК1. "
        "Reference log-probs предварительно вычисляются без градиентов, хеш reference сверяется до/после. Отключённый адаптер базовой модели "
        "не используется как reference. Экспорт содержит полный дообученный LoRA, который загружается непосредственно на исходную базу.",
        f"Две заранее заданные настройки: {cfg['trials']}. По {cfg['epochs']} эпохи; batch=1 preference-пара (2 ответа), "
        f"accumulation={cfg['gradient_accumulation_steps']}; длина ≤{cfg['max_length']}, без молчаливого обрезания; gradient checkpointing, "
        "paged AdamW 8-bit, clipping=0.3, cosine scheduler. Сначала 2-step smoke test и перезагрузка сохранённого адаптера.",
        f"Выбор по validation reward accuracy, затем margin/β, затем меньшему LR. Loss с разными β напрямую не сравнивается. "
        f"Выбрано {selected}. Результаты: {summary['selection']['trials']}. "
        f"Reference неизменен: {trained['reference_unchanged']}; policy изменился: {trained['policy_changed']}. "
        f"Пиковая выделенная память: {trained['peak_gpu_memory_gib']:.2f} GiB; шагов: {trained['steps']}."
      ]),
      ("5. Кривые обучения и rewards", [
        "Графики training.png/svg содержат DPO loss, chosen/rejected rewards и их разность для каждой настройки. "
        "Точки validation сохранены отдельно в trials/*/log_history.json. Абсолютные rewards масштабируются beta; "
        "их величины между настройками нельзя считать общей шкалой качества.",
        *[f"{trial['name']}: начало {read_json(run_dir/'trials'/trial['name']/'training.json')['initial_metrics']}; "
          f"после лучшего checkpoint: {read_json(run_dir/'trials'/trial['name']/'training.json')['validation_metrics']}"
          for trial in cfg['trials']],
        "Начальный margin должен быть близок к нулю, поскольку policy=reference. Рост train margin вместе со стагнацией validation "
        "может указывать на переобучение предпочтениям. Падение loss само по себе не подтверждает улучшение ответов: "
        "основная проверка проводится по генерациям на test. Разбор фактической формы кривых будет уточнён после просмотра результатов."
      ]),
      ("6. Количественное сравнение SFT / DPO", [
        "После фиксации настройки обе модели отвечают на одни и те же 36 вопросов с прежним system prompt, greedy decoding "
        "и одинаковым лимитом. Отдельный судья сравнивает анонимные ответы в обоих порядках. Устойчивые победы, ничьи, несогласие "
        "и невалидные оценки учитываются раздельно. Знаменатель основной доли побед всегда 36.",
        f"Исходы: {summary['outcomes']}. Доля побед DPO: {fmt(summary['dpo_win_rate_all_questions'])}, "
        f"95% cluster bootstrap CI [{fmt(ci[0])}, {fmt(ci[1])}], 2000 выборок по растениям. "
        f"С полвесом устойчивых ничьих: {fmt(summary['tie_adjusted_rate_all_questions'])}. "
        f"Покрытие устойчивыми решениями: {fmt(summary['resolved_coverage'])}. Валидных вызовов судьи: "
        f"{summary['valid_judge_calls']}/{summary['expected_judge_calls']}.",
        f"Автоматические метрики: {summary['automatic']}. Средние оценки 1–5: {summary['judge_scores']}. "
        f"Дословных совпадений SFT с архивом РК1: {summary['sft_exact_matches_to_rk1']}/36. "
        "Старые оценки судьи РК1 с новой парной шкалой не смешиваются. Незначительные расхождения генераций возможны из-за окружения GPU.",
        "Малый синтетический тест и общая модель-судья ограничивают выводы. Интервал по растениям учитывает внутригрупповую зависимость, "
        "но не исправляет систематические ошибки разметки. Цитаты уменьшают выдумывание оснований, но не гарантируют правильную интерпретацию."
      ]),
    ]
    if cfg.get('preference_protocol') == 'assistant_review_v4':
        sections[0][1][2] = sections[0][1][2].replace('Результат реального запуска:', 'Вспомогательная оценка 7B-судьи после запуска:')
        sections[1] = ('2. Preference-данные: содержательный разбор', [
            'Исходные 216 ответов получены именно SFT-моделью РК1: два ответа на 96 train и 12 validation ситуаций. '
            'Вопросы, seed, параметры sampling и байты ответов сохранены. Ни chosen, ни rejected не подменялись эталонными ответами.',
            'Автоматический сбор v1/v2 давал ошибки формата и копирование числовых примеров. В v3 формат исправлен: '
            '6/6 контрольных сравнений и 12/12 валидных вызовов пилота. На 6 настоящих парах получили 5 ничьих '
            'и 1 несогласие порядка, без устойчивых предпочтений. Ошибки и высокие оценки бессмысленных фраз '
            'показали ограниченность 7B-судьи. История попыток сохранена в migration/.',
            'В v4 другой LLM-ассистент (Codex в этой беседе, точный deployment не записан) содержательно сравнил '
            '60 пар: 4 train-ситуации на каждое из 12 растений, выбранные фиксированным seed 20261207, и все 12 validation. '
            'Выбор train-пар не зависел от последующих меток; часть исходных пар была известна из отладки. '
            'Критерии: соответствие вопросу и справочным фактам, конкретные действия, безопасность и отсутствие бессмыслицы. '
            'Это разметка LLM, а не независимая человеческая ботаническая экспертиза; индексы кандидатов были видны.',
            f'Принято {audit["train"]["accepted"]} train и {audit["validation"]["accepted"]} validation пар. '
            'Из рассмотренных train исключено 9 пар с двумя непригодными ответами и 5 ничьих; '
            'из validation исключено 7 пар с двумя непригодными ответами. Остальные 48 train-пар не размечались. '
            'Test не используется для построения preference-набора или выбора DPO-настройки.',
            'Для всех 60 решений сохранены обоснование, точные цитаты из обоих ответов и хеш контекста. '
            'Для каждого выбранного ответа явно перечислены недостатки: chosen означает относительно лучший ответ, '
            'а не безошибочный эталон. Все принятые ответы отмечены partial. Проверка перед обучением сверяет '
            'SHA256 исходных 216 генераций, ID, разбиение, цитаты, решения и экспортированные JSONL.',
            'В Colab данные загружаются готовыми; 7B-судья не создаёт v4 обучающие метки. После обучения он используется '
            'только как вспомогательная метрика. Его оценки не доказывают улучшение фактической правильности; '
            'окончательный содержательный разбор выполняется после получения GPU-результатов.'
        ])
        sections[2][1][0] = ('Примеры ниже взяты из реально принятых train-пар. preferences/*.jsonl содержат готовый датасет; '
            'preference_review/annotations.jsonl — все 60 решений, rationale, цитаты, выбранные индексы и недостатки chosen; '
            'preference_review/protocol.json — сведения об авторе разметки и её ограничениях.')
        sections[2][1].append('Недостатки первого выбранного примера: ' + sorted(preferences, key=lambda r: r['id'])[0]['chosen_limitations'])
        sections[5][1].insert(0, 'Все показатели 7B-судьи в этом разделе вспомогательные: ранее он давал высокие оценки '
            'содержательно плохим ответам. При провале его контроля тестовые оценки помечаются недоступными, '
            'а веса, генерации и автоматические метрики сохраняются. Ни успех формата, ни ничьи не заменяют содержательную проверку.')
    if cfg.get('reuse_rk1_sft_test'):
        sections[5][1][1]=('Для ускорения 36 SFT-ответов полностью переиспользованы из РК1: '
            'SHA256 исходного JSONL, завершённый статус, SFT-адаптер, ревизия базы, все вопросы, system prompt '
            'и greedy-лимит 384 проверены программой. Отбор удачных ответов не выполнялся. '
            f'DPO генерируется заново с batch={cfg.get("test_generation_batch_size",1)}; исходный SFT был batch=1. '
            'Погрешность вычислений между batch и запусками остаётся ограничением. '
            '36/36 совпадений SFT с РК1 следуют из переиспользования, а не из нового независимого прогона. '
            'Новый 7B-судья сравнивает все 36 пар в обоих порядках.')
        sections[3][1].append(f'FP16: начальный GradScaler={cfg.get("fp16_init_scale")}; '
            'допускается только явно подтверждённый AMP-пропуск при конечных loss/rewards. '
            'NaN/Inf loss и непропущенный плохой gradient norm останавливают эксперимент. '
            'Количество реальных обновлений и пропусков записано в trials/*/{training,numerics}.json.')
        sections[3][1].append('В v5 smoke на T4 выполнил два реальных обновления без AMP-пропусков; '
            'reference остался неизменным, policy и сохранённый адаптер изменились. Затем упал JSON-экспорт '
            'объекта datasets.Column. v6 экспортирует обычные списки конечных float и записывает маркер завершения последним. '
            'Сохранённый smoke переносится с проверками происхождения и SHA256; восстанавливаются reference JSON, '
            'без повторного обучения. История сбоя и восстановления сохранена в migration/.')
    # Детерминированно показываем разные исходы, включая регрессии, если они есть.
    examples = []
    for outcome in ("dpo", "sft", "order_disagreement", "tie", "invalid"):
        matching = sorted((r for r in pairs if r["outcome"] == outcome), key=lambda r: r["id"])
        if matching:
            examples.append(matching[0])
    for row in pairs:
        if len(examples) >= 2:
            break
        if row not in examples:
            examples.append(row)
    sections.append(("7. Качественные примеры: SFT и DPO", [
        "Ниже первые 2 примера разных исходов; в appendix_answers.md сохранены все 36 полных пар. "
        "Исход судьи не заменяет содержательную проверку фактов, безопасности и ясности русского текста.",
        *[f"{r['id']} — {r['outcome']}\nВопрос: {r['question']}\nSFT:\n{r['sft_answer']}\nDPO:\n{r['dpo_answer']}"
          for r in examples[:2]]]))
    sections.append(("8. Выводы, ограничения и план защиты", [
        f"Измеренный результат данного запуска — {summary['outcomes']['dpo']} устойчивых побед DPO из 36. "
        "Положительная динамика loss/rewards говорит о соответствии preference-меткам; результат на test показывает, "
        "переносится ли это на ответы по прежнему протоколу. Без анализа ошибок и неопределённости общий рост качества не утверждается.",
        "Ограничения: исходные данные синтетические; validation невелик; один судья используется и для меток, и для оценки, "
        "что может поощрять его стиль; фильтрация пар смещает обучающую выборку; исправность цитаты не доказывает логическую верность "
        "вывода. Сохранение формата не равно ботанической правильности. Возможны сокращение ответа и потеря полезных уточнений.",
        "К защите: независимо разметить часть preference-пар и все регрессии, добавить второй judge, собрать новые реальные вопросы "
        "и отдельный закрытый тест, проверить конкретные ошибки (перелив, дренаж, препараты и размножение), оценить зависимость "
        "побед от длины и языка ответа. Новый эксперимент проводить в новой версии, не подбирая параметры на уже просмотренном test.",
        "Артефакты: preferences/*.jsonl; adapter/*.safetensors; trials/*/{training,log_history}.json; logs/*.log; "
        "evaluation/{summary.json,metrics.csv,paired_answers.jsonl}; report/figures; environment.json; pip-freeze.txt; manifest.json. "
        "В LMS требуются ссылка на репозиторий и итоговый отчёт 5–10 страниц. Для окончательной сдачи этот автоматический текст "
        "нужно дополнить разбором полученных ответов и кривых после передачи архива в чат.",
        "Методика и API: https://huggingface.co/docs/trl/v0.23.1/en/dpo_trainer ; "
        "https://arxiv.org/abs/2305.18290 . Воспроизведение: python -m rk2.pipeline --run-dir <папка Drive>."
    ]))
    if cfg.get('preference_protocol') == 'assistant_review_v4':
        sections[-1][1][0] = sections[-1][1][0].replace('Измеренный результат данного запуска', 'Вспомогательный результат 7B-судьи')
        sections[-1][1][1] = ('Ограничения: синтетические исходные вопросы; 34 train и лишь 5 validation предпочтений; '
            'один LLM-ассистент при разметке, без независимой экспертизы и без сохранённого точного deployment; '
            'часть chosen-ответов остаётся ошибочной; отбор уменьшает охват данных. Вспомогательный 7B-судья '
            'плохо различает реальные ответы, поэтому его числовые оценки требуют содержательного сопоставления. '
            'Окончательный разбор тем же ассистентом также не является независимой экспертизой.')
    (folder / "report.md").write_text("# Рубежный контроль 2: DPO\n\n" + "\n\n".join(
        "## " + title + "\n\n" + "\n\n".join(paragraphs) for title, paragraphs in sections) + "\n", encoding="utf-8")
    (folder / "appendix_answers.md").write_text("# Все 36 пар SFT / DPO\n\n" + "\n\n".join(
        f"## {r['id']} — {r['outcome']}\n\n{r['question']}\n\n### SFT\n\n{r['sft_answer']}\n\n### DPO\n\n{r['dpo_answer']}" for r in pairs), encoding="utf-8")
    render_pdf(folder, sections)
    write_json(folder / "status.json", {"computed": True, "editorial_review_pending": True,
                                      "note": "Автоматический отчёт; содержательный разбор завершается после получения архива."})


def render_pdf(folder, sections):
    import matplotlib
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, KeepInFrame, PageBreak, Paragraph, SimpleDocTemplate, Spacer
    font_dir = Path(matplotlib.get_data_path()) / "fonts/ttf"
    pdfmetrics.registerFont(TTFont("DejaVu", str(font_dir / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVuBold", str(font_dir / "DejaVuSans-Bold.ttf")))
    body = ParagraphStyle("Body", fontName="DejaVu", fontSize=9, leading=12, alignment=TA_LEFT, spaceAfter=9)
    title_style = ParagraphStyle("Title", parent=body, fontName="DejaVuBold", fontSize=14, leading=18, spaceAfter=14)
    doc = SimpleDocTemplate(str(folder / "report.pdf"), pagesize=(595.28, 841.89),
                            rightMargin=40, leftMargin=40, topMargin=38, bottomMargin=38)
    story = []
    for index, (title, paragraphs) in enumerate(sections):
        blocks = [Paragraph(escape(title), title_style)]
        blocks.extend(Paragraph(escape(p).replace("\n", "<br/>"), body) for p in paragraphs)
        if index in (4, 5):
            filename = "training.png" if index == 4 else "wins.png"
            image = folder / "figures" / filename
            width, height = ImageReader(str(image)).getSize()
            blocks.append(Image(str(image), width=500, height=500*height/width))
        # Ровно восемь тематических страниц; полные длинные примеры есть в приложении.
        story.append(KeepInFrame(515, 756, blocks, mode="shrink"))
        if index != len(sections)-1:
            story.append(PageBreak())
    def footer(canvas, doc):
        canvas.setFont("DejaVu", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawRightString(555, 22, f"РК2 · {doc.page}/8")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    build_report(parser.parse_args().run_dir)
