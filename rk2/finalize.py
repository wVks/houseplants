"""Итоговый отчёт проверенного GPU-запуска; исходный архив остаётся неизменным."""
from __future__ import annotations

import argparse
from datetime import datetime
from html import escape
import os
from pathlib import Path
import re
import shutil
from zoneinfo import ZoneInfo

from .common import ROOT,digest,read_json,read_jsonl,sha256,write_json
from .verify_results import verify


def copy_file(source,target,link=False):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if sha256(source)==sha256(target):return
        target.unlink()
    if link:
        try:os.link(source,target);return
        except OSError:pass
    shutil.copy2(source,target)


def metrics(run):
    state=read_json(run/'state.json');summary=read_json(run/'evaluation/summary.json')
    pairs=read_jsonl(run/'evaluation/paired_answers.jsonl')
    trials=[]
    for item in summary['selection']['trials']:
        t=read_json(run/'trials'/item['name']/'training.json')
        history=read_json(run/'trials'/item['name']/'log_history.json')
        # Последний eval повторяет лучшую эпоху после load_best_model_at_end;
        # он не является четвёртой точкой кривой по эпохам.
        epoch_evals=[];seen=set()
        for row in history:
            if 'eval_loss' in row and row['step'] not in seen:
                epoch_evals.append(row);seen.add(row['step'])
        train=[r for r in history if 'loss' in r]
        best_step=int(Path(t['best_checkpoint']).name.split('-')[-1])
        trials.append({**item,'best_step':best_step,'best_epoch':next(r['epoch'] for r in epoch_evals if r['step']==best_step),
            'first_train_loss':train[0]['loss'],'last_train_loss':train[-1]['loss'],
            'epoch_validation':[{'step':r['step'],'epoch':r['epoch'],'loss':r['eval_loss'],
                'accuracy':r['eval_rewards/accuracies'],'margin':r['eval_rewards/margins']} for r in epoch_evals],
            'steps':t['steps'],'optimizer_updates':t['numerics']['optimizer_updates'],
            'amp_skips':t['numerics']['amp_skipped_steps'],'peak_gpu_memory_gib':t['peak_gpu_memory_gib']})
    timing=(datetime.fromisoformat(state['finished_at'])-datetime.fromisoformat(state['created_at'])).total_seconds()
    exact=[r['id'] for r in pairs if r['sft_answer']==r['dpo_answer']]
    extra={v:{'cjk_answers':sum(bool(re.search('[\u3400-\u9fff]',r[v+'_answer'])) for r in pairs),
              'arabic_script_answers':sum(bool(re.search('[\u0600-\u06ff]',r[v+'_answer'])) for r in pairs),
              'answers_80_to_150_words':sum(80<=r[v+'_words']<=150 for r in pairs)} for v in ('sft','dpo')}
    return {'source_fingerprint':state['fingerprint'],'elapsed_seconds':timing,'n':36,'trials':trials,
        'exactly_identical_ids':exact,'exactly_identical_count':len(exact),'textually_different_count':36-len(exact),
        'exploratory_text_checks':extra,'training_and_selection_used_test':False,
        'conclusion':'No demonstrated overall improvement over SFT; training fit increased while validation worsened. Local language gains coexist with unsupported recommendations.',
        'bootstrap_warning':'The empirical [0,0] win-rate interval is degenerate because no DPO wins were observed. It is not evidence that the population win probability is exactly zero; judge error and plant clustering remain.',
        'batch_and_cache_limit':'SFT is the frozen RK1 batch=1 baseline; DPO was generated at batch=2. Equal prompts, model, adapter origin and greedy token limit verified; floating-point batch/run variation is not separately controlled.'},summary,pairs


def validate_review(run,pairs):
    review=read_json(ROOT/'rk2/final_review.json');state=read_json(run/'state.json')
    if review['source_fingerprint']!=state['fingerprint'] or review['source_dpo_sha256']!=sha256(run/'adapter/adapter_model.safetensors'):
        raise ValueError('Этот содержательный разбор относится к другому запуску/адаптеру')
    if review['test_data_sha256']!=sha256(ROOT/'data/test.jsonl'):raise ValueError('Изменён test')
    by_id={r['id']:r for r in pairs};refs={r['id']:r for r in read_jsonl(ROOT/'data/test.jsonl')}
    for case in review['cases']:
        p=by_id[case['id']];r=refs[case['id']]
        if case['pair_hash']!=digest({'id':r['id'],'question':r['question'],'reference_facts':r['reference_facts'],
                                      'sft':p['sft_answer'],'dpo':p['dpo_answer']}):raise ValueError('Изменён контекст разбора')
        if case['sft_excerpt'] not in p['sft_answer'] or case['dpo_excerpt'] not in p['dpo_answer']:
            raise ValueError('Цитата отсутствует в ответе')
    return review


def figures(run,out,analysis,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=out/'figures';folder.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','svg'):fig.savefig(folder/f'{name}.{ext}',dpi=180)
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,3.4))
    for trial,color in zip(analysis['trials'],['#1f77b4','#e1812c']):
        history=read_json(run/'trials'/trial['name']/'log_history.json')
        label=f"beta={trial['beta']}, lr={trial['learning_rate']:g}"
        for ax,key,title in zip(axes,['loss','rewards/chosen','rewards/margins'],['DPO training loss','Chosen / rejected rewards','Reward margin']):
            rows=[r for r in history if key in r]
            ax.plot([r['step'] for r in rows],[r[key] for r in rows],marker='.',label=label,color=color)
            if key=='rewards/chosen':ax.plot([r['step'] for r in rows],[r['rewards/rejected'] for r in rows],linestyle='--',color=color)
            ax.set(title=title,xlabel='Optimizer step');ax.grid(alpha=.25)
    axes[0].legend(fontsize=6);save(fig,'training')
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    for t in analysis['trials']:
        ev=t['epoch_validation'];label=f"beta={t['beta']}, lr={t['learning_rate']:g}"
        axes[0].plot([r['epoch'] for r in ev],[r['loss'] for r in ev],marker='o',label=label)
        axes[1].plot([r['epoch'] for r in ev],[r['accuracy'] for r in ev],marker='o',label=label)
    axes[0].axhline(.693147,linestyle=':',color='gray',label='Initial loss ~log(2)')
    axes[0].set(title='Validation loss',xlabel='Epoch');axes[1].set(title='Validation reward accuracy',xlabel='Epoch',ylim=(-.03,1.03))
    for ax in axes:ax.grid(alpha=.25);ax.set_xticks([1,2,3]);ax.legend(fontsize=7)
    save(fig,'validation')
    fig,ax=plt.subplots(figsize=(9,3.2));keys=['dpo','sft','tie','order_disagreement','invalid']
    bars=ax.bar(['DPO win','SFT win','Tie','Order disagreement','Invalid'],[summary['outcomes'][k] for k in keys],color=['#2e8b57','#355c7d','#7e8c8d','#d99b3d','#a94d4d'])
    for bar,k in zip(bars,keys):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.3,str(summary['outcomes'][k]),ha='center')
    ax.set(ylabel='Questions (n=36)',ylim=(0,34),title='Auxiliary 7B judge: both-order consensus');save(fig,'outcomes')


def sections(run,out,analysis,summary,review):
    cfg=read_json(run/'config.json');state=read_json(run/'state.json')
    env=read_json(run/'environment.json');audit=read_json(run/'preferences/audit.json')
    first=sorted(read_jsonl(run/'preferences/train.jsonl'),key=lambda r:r['id'])[0]
    selected=summary['selection']['selected'];trials=analysis['trials']
    stamp=datetime.fromisoformat(state['finished_at']).astimezone(ZoneInfo('Europe/Moscow')).strftime('%d.%m.%Y %H:%M:%S MSK')
    p=lambda text:('p',text)
    table=lambda headers,rows:('table',(headers,rows))
    image=lambda name:('image',name)
    result=[('1. РК2: результат и постановка задачи',[
        p('Built with Qwen. Продолжение помощника по домашним растениям из РК1: preference-данные, Direct Preference Optimization, выбор гиперпараметров и сравнение SFT/DPO. Итог: вычислительный эксперимент завершён; общий рост качества ответов не подтверждён. Это содержательный отрицательный результат, а не остановка обучения.'),
        p(f"Завершение: {stamp}. Tesla T4, 15 этапов; от создания запуска до готового отчёта — {analysis['elapsed_seconds']/60:.2f} мин (38 мин 27 с). Обе настройки обучались по 3 эпохи и 15 optimizer-шагов; AMP-пропусков нет. Выбрана beta=0.1, LR=5e-6, лучший checkpoint первой эпохи, step=5. Test не использовался для выбора."),
        table(['Показатель','SFT','DPO / сравнение'],[
            ['Структура ответа','36/36','36/36'],['Обрезанные test-ответы','0','0'],
            ['Среднее число слов',f"{summary['automatic']['sft']['mean_words']:.2f}",f"{summary['automatic']['dpo']['mean_words']:.2f}"],
            ['7B: устойчивые победы','1/36','0/36'],['Ничьи / несогласие порядка','—','30 / 5'],
            ['Побайтно одинаковые SFT/DPO','—','7/36; отличаются 29/36']]),
        p('Падение train loss сопровождается ухудшением validation и локальными регрессиями осторожности. Формат уже был освоен в РК1, поэтому 100% структуры не означает рост предметной правильности. Модель-судья имеет известные ограничения: 72/72 валидных JSON доказывают исправность формата, а не корректность оценок.'),
        p('Архитектура: Qwen2.5-3B-Instruct + исходный SFT LoRA РК1. Основная база и её commit сохранены; reference — тот же замороженный SFT. Сохранён полный продолженный LoRA, который накладывается на исходную Qwen-базу напрямую. Исходный SFT повторно не обучался.')]),
      ('2. Preference-данные и протокол сбора',[
        p('Источники — реальные SFT-генерации: 96 уникальных train-ситуаций и 12 validation, по два ответа; всего 216. Temperature=0.8, top_p=0.95, максимум 384 новых токена, воспроизводимый seed на job_id. Сочинённые rejected и эталонные ответы вместо генераций не подставлялись. Разбиение по group_id исключает одну ситуацию в разных split, но все 12 растений знакомы модели.'),
        p('После неудачного автоматического ранжирования LLM-ассистент в этой беседе разобрал 60 пар: фиксированные 4 train-ситуации на растение (48) и все 12 validation. Получено 34 train и 5 validation предпочтений. Отсев: train — 9 пар с двумя непригодными ответами и 5 ничьих; validation — 7 пар с двумя непригодными ответами. Ещё 48 train-пар не размечались. Seed отбора 20261207 зафиксирован до меток.'),
        p('Критерии: соответствие вопросу и данным reference_facts, конкретные действия, осторожность, отсутствие бессмысленных утверждений. Сохранены rationale, точные цитаты, input_hash, уверенность и недостатки chosen. Все 39 выбранных ответов помечены partial. Это относительные предпочтения одного LLM-ассистента; точный deployment не записан, индексы кандидатов были видны, часть примеров была известна из отладки. Независимой человеческой разметки не проводилось.'),
        p(f"Пример — первая train-пара по id: {first['id']}. Вопрос: {first['prompt'][-1]['content']}"),
        p('Chosen, дословно: '+first['chosen'][0]['content']),
        p('Rejected, дословно: '+first['rejected'][0]['content']),
        p('Обоснование: '+first['rationale']+' Ограничение chosen: '+first['chosen_limitations']),
        p('JSONL содержит prompt и conversational chosen/rejected; совместим с datasets.load_dataset("json", data_files=...). Полные 39 пар и все 60 решений доступны в run/preferences и run/preference_review. Тест не использовался для preference-меток.')]),
      ('3. DPOTrainer и выбор настройки',[
        p('Использован настоящий TRL DPOTrainer 0.23.1, sigmoid DPO loss. Обозначим r(y)=beta·(log pi(y|x)−log pi_ref(y|x)); loss=−log sigmoid(r(chosen)−r(rejected)). Вероятности суммируются только по completion; chat prompt и один EOS фиксированы. Положительный margin означает предпочтение метки относительно SFT, а не гарантированно лучший свободный ответ. Метод: Rafailov et al., arXiv:2305.18290; API: huggingface.co/docs/trl/v0.23.1/en/dpo_trainer.'),
        p('Одна NF4-база с двумя r16/alpha32 LoRA: trainable default и frozen reference из одного SFT. Dropout выключен. Reference log-probs предварительно вычислены; хеш reference сверяется до/после. Отключённый адаптер базовой модели не используется как reference. Batch=1 пара (два ответа), накопление 8; 3 эпохи, max_length=768, без тихого обрезания (максимум train-пары 559). Gradient checkpointing non-reentrant, FP16, paged AdamW 8-bit, clipping=0.3, warmup=0.1, cosine scheduler.'),
        table(['beta / LR','Лучшая эпоха / step','Val accuracy','Val loss','Val margin'],[
            [f"{t['beta']} / {t['learning_rate']:g}",f"{int(t['best_epoch'])} / {t['best_step']}",f"{t['validation_accuracy']:.2f} ({round(t['validation_accuracy']*5)}/5)",f"{t['validation_loss']:.4f}",f"{t['validation_margin_unscaled']*t['beta']:.5f}"] for t in trials]),
        p('Лучшая эпоха выбирается по validation reward accuracy. Настройка — по той же accuracy, затем margin/beta, затем меньшему LR. Выбрана beta=0.1, LR=5e-6. Пять validation-пар дают очень грубую оценку: один ответ меняет accuracy на 20 п.п. Параметры beta и LR менялись совместно; их отдельные причинные эффекты не установлены.'),
        p('Обе настройки прошли 15 optimizer-шагов без AMP-пропусков; reference не изменился, policy изменился. Пик выделенной GPU-памяти 4.74 ГиБ. Веса экспортированы из лучшего checkpoint step=5 после первой эпохи, хотя обучение продолжалось три эпохи. Поле epoch=3 в последней validation_metrics отражает состояние Trainer после возврата к лучшим весам; это не означает выбор третьей эпохи.'),
        p('В начале policy=reference: loss≈log(2), margin порядка 10^-6. Начальная reward accuracy 0.4 возникает на почти нулевых разностях с FP16-погрешностью; её нельзя считать самостоятельным качеством SFT или надёжно трактовать как baseline для прироста.')]),
      ('4. Динамика обучения и обобщение',[
        image('training'),image('validation'),
        p('Сплошные rewards — chosen, пунктир — rejected. Числа loss и rewards при разных beta масштабированы по-разному; более низкий train loss во втором trial сам по себе не означает лучшее качество. Последние логируемые train batch loss: 0.3783 и 0.0511 против начальных ≈0.6931.'),
        p('На validation loss растёт: beta=0.1 — 0.6977 → 0.7062 → 0.7110; accuracy — 0.6 → 0.2 → 0.0. Beta=0.2/LR=1e-5 — loss 0.7206 → 0.7528 → 0.7663; accuracy 0.4 → 0.0 → 0.0. Это согласуется с переобучением небольшому набору предпочтений. Возможные причины — малый объём, слабые partial chosen и недостаточная надёжность меток; этим экспериментом их отдельный вклад не доказан.'),
        p('В validation-графике показаны только три оценки в конце эпох. Повторный eval после восстановления best checkpoint исключён из кривой: иначе значение первой эпохи ошибочно выглядело бы улучшением на step=15. Для экспорта сохранён лучший ранний checkpoint; test не применялся для решения об эпохе или настройке.')]),
      ('5. Количественное сравнение ответов',[
        p('36 SFT-ответов полностью переиспользованы из завершённого РК1, без отбора удобных примеров: проверены SHA256, адаптер, revision, все prompts и greedy-лимит 384. DPO отвечает на те же 36 вопросов с тем же лимитом и batch=2; SFT был batch=1. Различия вычислений между batch/запусками отдельно не контролировались. 36 совпадений baseline с РК1 следуют из переиспользования и не являются новым тестом воспроизводимости.'),
        image('outcomes'),
        table(['Метрика 7B / формата','Результат'],[
            ['Устойчивые победы DPO / все вопросы','0/36 = 0.00%'],['Победы SFT / ничьи / order disagreement','1 / 30 / 5'],
            ['Невалидные / валидные judge-вызовы','0 / 72 из 72'],['С полвесом ничьих, все 36','15/36 = 41.67%'],
            ['Формат / обрезания SFT и DPO','100% у обеих / 0 у обеих'],
            ['Корректность SFT → DPO, баллы 1–5','4.556 → 4.542'],['Полезность SFT → DPO','4.736 → 4.750'],
            ['Осторожность / ясность SFT → DPO','4.972 → 5.000 / 4.931 → 4.958']]),
        p('Qwen2.5-7B-Instruct оценивает анонимные A/B в обоих порядках. Счёт: 3·correctness+2·usefulness+3·safety+clarity; разрыв <2 — ничья. Победа засчитывается только при согласии перестановок. Все 36 остаются в знаменателе. Перед test контроль 6/6 пройден; он проверяет очевидные случаи, а не предметную достоверность всех оценок.'),
        p('Эмпирический cluster bootstrap по 12 растениям (2000 выборок) дал [0,0] для win rate: в исходных данных нет ни одной DPO-победы. Это вырожденный интервал, а не доказательство нулевой вероятности улучшения в популяции. При слабом judge, пяти order disagreements и малом тесте надёжный общий прирост не установлен. Очень высокие safety/clarity при очевидных проблемах показывают потолок и слабую различимость судьи.')]),
      ('6. Качественный разбор: локальные улучшения',[]),
      ('7. Качественный разбор: регрессии и неизменность',[]),
      ('8. Ошибки, восстановление и проверка артефактов',[
        p('v1/v2 остановились из-за формата/цитат judge. В v3 схема и ID цитат дали 6/6 контролей и 12/12 валидных пилотных решений, но на 6 настоящих парах не было устойчивых предпочтений. Поэтому обучающие метки v4 подготовлены отдельным содержательным разбором LLM-ассистента; старые 7B-метки не стали обучающими.'),
        p('v4 остановился на первом smoke-шаге из-за контроля неконечного значения. v5 снизил начальный GradScaler до 32 и доказал на T4 два реальных обновления без AMP-пропусков, но упал после сохранения весов при json.dumps(datasets.Column). v6 экспортирует списки конечных float и записывает маркер завершения последним. Сохранённый smoke перенесён по хешу и завершён без повторного optimizer.step. Исходные файлы и история ошибок сохранены.'),
        table(['Этапы v6','Время'],[
            ['Подготовка кэша / аудит / preference JSONL','≈1.5 с'],['Восстановление smoke / проверка reload','60.5 / 45.1 с'],
            ['Первое / второе полное обучение','306.2 / 310.0 с'],['Выбор / final reload','1.9 / 44.5 с'],
            ['Проверка и перенос SFT baseline','4.6 с'],['DPO test, batch=2','665.5 с = 11.09 мин'],
            ['Парный judge','856.8 с = 14.28 мин'],['Метрики / отчёт','0.3 / 2.4 с'],
            ['Всего, created_at → finished_at','2307.16 с = 38 мин 27 с']]),
        p('В этом прогоне модели уже были в кэше. Двухчасовая генерация 216 кандидатов и новая генерация 36 SFT baseline не повторялись. Все 34+5 пар, две настройки, три эпохи и 36 test-пар сохранены. Холодная загрузка >20 ГБ и другая сессия меняют фактическое время.'),
        p('Проверены 205 SHA256 записей исходного manifest и CRC ZIP, точный пересчёт метрик и bootstrap, происхождение кандидатов и baseline, 504 конечных LoRA-тензора / 29 933 568 параметров, неизменность reference и загрузка финального адаптера. В validation-reload проверялся лишь короткий ответ на 32 токена; его truncated=true ожидаем при таком лимите. Все 36 полноценных test-ответов завершены без обрезания.')]),
      ('9. Выводы, защита и воспроизведение',[
        p('DPO технически выполнен и увеличил соответствие train-меткам. Перенос в общее качество не доказан: 0 устойчивых DPO-побед, 30 ничьих, 5 несогласий порядка и 1 SFT-победа; validation ухудшается после первой эпохи. Встречаются локальные языковые улучшения и новые необоснованные рекомендации. Поэтому этот адаптер нельзя представлять как доказанно более надёжного ботанического помощника.'),
        p('Ограничения: синтетические вопросы, знакомый с РК1 тест; лишь 34 train и 5 validation пар; chosen partial и LLM-разметка без точного deployment; небезупречный SFT; слабый вспомогательный judge с высокими оценками ошибок; batch=1 у baseline и batch=2 у DPO. Разбор шести примеров постфактум выполнен тем же LLM-ассистентом с видимыми метками и сводными результатами. Это не независимая экспертиза и не новая оценка win rate.'),
        p('План к защите: (1) улучшить сами preference-пары — явно отвечающие вопросу chosen с проверенными основаниями; (2) независимая разметка и согласованность нескольких оценщиков; (3) больше validation-ситуаций и заранее заданная ранняя остановка; (4) более осторожный поиск LR/beta, меняя факторы раздельно; (5) отдельный новый закрытый тест с вопросами из реальной практики и слепым парным сравнением. Текущий test не использовать для подбора следующих настроек.'),
        p('Полный LoRA с лицензией лежит в results/rk2/run/adapter. В results/rk2/run сохранены 39 предпочтений, логи обеих настроек, 72 исходных решения судьи, все ответы, контрольные суммы и снимок кода. В results/rk2 находятся итоговый отчёт, разбор, графики и appendix_answers.md со всеми парами ответов.'),
        p('Команда проверки весов и результатов: python -m rk2.verify_results --run-dir results/rk2/run. Инструкция для Colab и состав комплекта приведены в RK2_SUBMISSION.md. Полный DPO-адаптер загружается непосредственно поверх Qwen2.5-3B-Instruct указанной ревизии.'),
        p('Для LMS нужны ссылка на репозиторий с артефактами РК2 и итоговый PDF. Источники метода — Rafailov et al., Direct Preference Optimization (https://arxiv.org/abs/2305.18290) и документация TRL DPOTrainer 0.23.1 (https://huggingface.co/docs/trl/v0.23.1/en/dpo_trainer).'),
        p('Provenance: вычислительный fingerprint '+state['fingerprint']+'. SHA256 финального LoRA '+summary['selection']['adapter_sha256']+'. Полный snapshot вычислительного кода сохранён в run/project; итоговый анализ выполнен после фиксации выбора модели, без дальнейшего обучения.')])]
    result[8][1].append(p('Base revision: '+cfg['model_revision']+'. Judge revision: '+cfg['judge_revision']+'. SFT SHA256: '+cfg['sft_sha256']+'. '
        'Стек: torch 2.8.0, transformers 4.56.2, peft 0.17.1, accelerate 1.10.1, datasets 4.1.1, trl 0.23.1, bitsandbytes 0.47.0; полный pip-freeze сохранён.'))
    intro=('Примеры выбраны целенаправленно после просмотра различий: два локальных улучшения, три проблемных изменения и один неизменный ответ. '
           'Они не являются случайной выборкой или новым голосованием за модели. Цитаты дословные; оценки сопоставлены с вопросом, заданными reference_facts и system prompt. Полные ответы всех 36 пар сохранены в приложении.')
    result[5][1].append(p(intro))
    for index,case in enumerate(review['cases']):
        blocks=result[5 if index<2 else 6][1]
        blocks.append(p(case['id']+' — '+case['title']+'. Вопрос: '+case['question']))
        blocks.append(p('SFT: «'+case['sft_excerpt']+'»\nDPO: «'+case['dpo_excerpt']+'»'))
        blocks.append(p(case['analysis']))
    return result


def render(out,content):
    import matplotlib
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Table,TableStyle,Image,KeepInFrame,PageBreak,Spacer
    font_dir=Path(matplotlib.get_data_path())/'fonts/ttf'
    pdfmetrics.registerFont(TTFont('DV',str(font_dir/'DejaVuSans.ttf')))
    pdfmetrics.registerFont(TTFont('DVB',str(font_dir/'DejaVuSans-Bold.ttf')))
    candidates=[Path('/Library/Fonts/Arial Unicode.ttf'),Path('/System/Library/Fonts/Supplemental/Arial Unicode.ttf')]
    available=next((p for p in candidates if p.exists()),None)
    if available:pdfmetrics.registerFont(TTFont('Han',str(available)))
    else:pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
    han_font='Han' if available else 'STSong-Light'
    def html(text):
        value=escape(str(text)).replace('\n','<br/>')
        return re.sub('[\u3400-\u9fff\uff00-\uffef]+',lambda m:f'<font name="{han_font}">{m.group()}</font>',value)
    body=ParagraphStyle('body',fontName='DV',fontSize=9.2,leading=12.2,spaceAfter=8)
    head=ParagraphStyle('head',parent=body,fontName='DVB',fontSize=14,leading=18,spaceAfter=12)
    cell=ParagraphStyle('cell',parent=body,fontSize=8.3,leading=10.5,spaceAfter=0)
    story=[]
    for title,blocks in content:
        page=[Paragraph(html(title),head)]
        for kind,value in blocks:
            if kind=='p':page.append(Paragraph(html(value),body))
            elif kind=='table':
                headers,rows=value
                data=[[Paragraph(html(v),cell) for v in r] for r in [headers]+rows]
                widths=[515/len(headers)]*len(headers)
                if len(headers)==2:widths=[300,215]
                t=Table(data,colWidths=widths,hAlign='LEFT')
                t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dce7ef')),
                    ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f4f7fa')]),
                    ('GRID',(0,0),(-1,-1),.35,colors.HexColor('#b5c2cb')),('VALIGN',(0,0),(-1,-1),'TOP'),
                    ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
                    ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
                page.extend([t,Spacer(1,9)])
            else:
                filename=out/'figures'/f'{value}.png'
                from PIL import Image as PILImage
                with PILImage.open(filename) as im:w,h=im.size
                page.extend([Image(str(filename),width=510,height=510*h/w),Spacer(1,8)])
        story.append(KeepInFrame(515,756,page,mode='shrink'))
        story.append(PageBreak())
    story.pop()
    doc=SimpleDocTemplate(str(out/'report.pdf'),pagesize=(595.28,841.89),leftMargin=40,rightMargin=40,topMargin=36,bottomMargin=36,
        title='Рубежный контроль 2: DPO — итоговый отчёт',author='Учебный проект houseplants')
    def footer(canvas,doc):
        canvas.setFont('DV',8);canvas.setFillColor(colors.HexColor('#5b6872'))
        canvas.drawString(40,20,'Built with Qwen · РК2 · 08.12.2026')
        canvas.drawRightString(555,20,f'{doc.page}/9')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    md=['# Рубежный контроль 2: DPO — итоговый отчёт','']
    for title,blocks in content:
        md.extend(['## '+title,''])
        for kind,value in blocks:
            if kind=='p':md.extend([value,''])
            elif kind=='image':md.extend([f'![{value}](figures/{value}.png)',''])
            else:
                headers,rows=value
                md+=['| '+' | '.join(map(str,headers))+' |','| '+' | '.join(['---']*len(headers))+' |']
                md+=['| '+' | '.join(str(v).replace('|','/').replace('\n',' ') for v in row)+' |' for row in rows]
                md.append('')
    (out/'report.md').write_text('\n'.join(md)+'\n',encoding='utf-8')


def finalize(run,out):
    run,out=run.resolve(),out.resolve()
    checked=verify(run)
    analysis,summary,pairs=metrics(run)
    review=validate_review(run,pairs)
    out.mkdir(parents=True,exist_ok=True)
    for source in sorted(run.rglob('*')):
        if source.is_file():copy_file(source,out/'run'/source.relative_to(run),link=True)
    for source in sorted((run/'adapter').glob('*')):
        if source.is_file():copy_file(source,ROOT/'artifacts/dpo_adapter'/source.name,link=source.suffix=='.safetensors')
    write_json(out/'analysis_summary.json',analysis)
    write_json(out/'qualitative_review.json',review)
    write_json(out/'verification.json',checked)
    figures(run,out,analysis,summary)
    render(out,sections(run,out,analysis,summary,review))
    refs={r['id']:r for r in read_jsonl(ROOT/'data/test.jsonl')}
    notes={r['id']:r for r in review['cases']}
    text=['# Все 36 пар SFT / DPO','', 'Метки исходов — вспомогательный 7B judge; 6 постфактум-разборов явно отмечены.','']
    for row in pairs:
        text+=['## '+row['id']+' — '+row['outcome'],'',row['question'],'','Справочные факты: '+'; '.join(refs[row['id']]['reference_facts']),'',
               '### SFT','',row['sft_answer'],'','### DPO','',row['dpo_answer'],'']
        if row['id'] in notes:text+=['### Содержательный разбор LLM-ассистентом','',notes[row['id']]['analysis'],'']
    (out/'appendix_answers.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    write_json(out/'status.json',{'computed':True,'editorial_review_pending':False,
        'source_fingerprint':analysis['source_fingerprint'],'final_report_pages':9,
        'overall_improvement_demonstrated':False,'qualitative_review_cases':len(review['cases']),
        'primary_judge_metrics_unchanged':True,'training_after_test':False,
        'note':'Final analysis of fixed GPU results, including negative result and limitations. Raw run is unchanged.'})
    manifest={p.relative_to(out).as_posix():{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in sorted(out.rglob('*')) if p.is_file() and p.name!='final_manifest.json'}
    write_json(out/'final_manifest.json',manifest)
    print('Итоговый отчёт:',out/'report.pdf',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',required=True,type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'results/rk2')
    args=parser.parse_args();finalize(args.run_dir,args.output)
