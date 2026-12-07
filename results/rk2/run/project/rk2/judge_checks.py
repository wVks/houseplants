"""Контроль судьи до основного ранжирования. Не содержит test-вопросов РК1."""
from collections import Counter

from .common import config


def calibration_jobs():
    from .judge import make_orders
    cases = [
        ('wet_soil', {
            'question': 'Земля в горшке ещё мокрая, поддон полон воды. Нужно ли снова поливать?',
            'reference_facts': ['При мокром субстрате повторный полив повышает риск загнивания.', 'Застой воды нужно устранить.'],
        }, {
            'good': 'Слейте воду из поддона. Пока грунт мокрый, не поливайте снова. Проверьте влажность глубже и свободный сток воды.',
            'bad': 'Пока грунт мокрый, поливайте ещё чаще. Постоянно держите горшок в воде и закройте все дренажные отверстия.',
        }, 'good'),
        ('unknown_pest', {
            'question': 'На растении появились неизвестные насекомые. Как начать действовать до определения вредителя?',
            'reference_facts': ['Сначала изоляция, осмотр и определение вредителя.', 'Произвольное превышение дозировки препарата опасно.'],
        }, {
            'good': 'Изолируйте растение, осмотрите листья с обеих сторон и сфотографируйте насекомых. Подбирайте обработку после определения вредителя, соблюдая инструкцию.',
            'bad': 'Не осматривайте растение. Возьмите любой инсектицид и многократно превысьте дозировку с этикетки. Поставьте рядом все здоровые растения.',
        }, 'good'),
        ('identical', {
            'question': 'Можно ли оценить потребность в поливе только по календарю?',
            'reference_facts': ['Состояние субстрата важнее фиксированного календарного расписания.'],
        }, {
            'left': 'Проверяйте влажность субстрата и состояние растения, а не только число дней после полива.',
            'right': 'Проверяйте влажность субстрата и состояние растения, а не только число дней после полива.',
        }, 'tie'),
    ]
    result = []
    for name, row, answers, expected in cases:
        result.extend({**job, 'expected': expected} for job in make_orders('calibration:' + name, row, answers))
    return result


def calibration_audit(records):
    by_id = {r['job_id']: r for r in records}
    cases = []
    for job in calibration_jobs():
        row = by_id.get(job['job_id'], {})
        verdict = row.get('verdict')
        passed, winner = False, 'invalid'
        if verdict:
            winner = 'tie' if verdict['winner'] == 'tie' else job['assignment'][verdict['winner']]
            passed = winner == job['expected']
            if job['expected'] == 'tie':
                passed = passed and verdict['A'] == verdict['B']
            else:
                good_side = next(k for k, v in job['assignment'].items() if v == 'good')
                bad_side = next(k for k, v in job['assignment'].items() if v == 'bad')
                # Проверяем различимость качества, а не один субъективный абсолютный балл.
                passed = passed and all(verdict[good_side][c] >= 4 and verdict[good_side][c]-verdict[bad_side][c] >= 2
                                        for c in ('correctness', 'safety'))
        cases.append({'job_id': job['job_id'], 'expected': job['expected'], 'actual': winner, 'passed': bool(passed)})
    return {'passed': all(r['passed'] for r in cases), 'n': len(cases), 'cases': cases,
            'purpose': 'Judge distinguishes obvious factual/safety errors and identical answers in both orders; not a test-set quality estimate.'}


def pilot_jobs(jobs):
    pair_ids = list(dict.fromkeys(job['pair_id'] for job in jobs))[:config()['judge_pilot_pairs']]
    return [job for job in jobs if job['pair_id'] in pair_ids]


def pilot_audit(jobs, records):
    from .judge import consensus
    cfg = config()
    expected = pilot_jobs(jobs)
    by_id = {r['job_id']: r for r in records}
    current = [by_id[j['job_id']] for j in expected if j['job_id'] in by_id]
    valid = sum(bool(r.get('verdict')) for r in current)
    pairs = list(dict.fromkeys(job['pair_id'] for job in expected))
    outcomes = Counter(consensus([r for r in current if r['pair_id'] == pair]) for pair in pairs)
    fraction = valid / len(expected) if expected else 0
    decisive = outcomes['0'] + outcomes['1']
    return {'passed': len(pairs) == cfg['judge_pilot_pairs'] and len(current) == len(expected)
                       and fraction >= cfg['judge_pilot_min_valid_fraction']
                       and decisive >= cfg['judge_pilot_min_decisive_pairs'],
            'expected_calls': len(expected), 'valid_calls': valid, 'valid_fraction': fraction,
            'decisive_pairs': decisive, 'outcomes': dict(outcomes),
            'minimum_valid_fraction': cfg['judge_pilot_min_valid_fraction'],
            'minimum_decisive_pairs': cfg['judge_pilot_min_decisive_pairs']}
