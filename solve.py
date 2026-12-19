"""Обучение на train.csv, оценка на val.csv и получение answer.csv."""

import argparse
from pathlib import Path

from dataset import metric, read, split_train, write_answer
from model import fit, predict


def validate_folds(training, *, light=False):
    """Каждая строка ровно один раз попадает в проверочную часть."""
    checked, answers = [], []
    for k in range(5):
        train, check = split_train(training, k)
        if not train or not check:
            raise ValueError('Для проверки нужны пять непустых частей train')
        models = fit(train, use_bert=not light)
        prices = predict(models, check)
        del models
        print(f'Часть {k+1}: {metric(check, prices):.6f}', flush=True)
        checked.extend(check)
        answers.extend(prices)
    print('Все проверочные части train:')
    return metric(checked, answers, report=True)


def run(data=Path('data'), *, validate_only=False, light=False, cross_validate=False):
    data = Path(data)
    training = read(data / 'train.csv', labeled=True, allow_repeated_ids=True)
    if cross_validate:
        return validate_folds(training, light=light)

    val = read(data / 'val.csv', labeled=True)
    print(f'Обучение: {len(training)} диалогов', flush=True)
    models = fit(training, use_bert=not light)
    prices = predict(models, val)
    print(f'Валидация: {len(val)} диалогов')
    score = metric(val, prices, report=True)

    def buyer(row):
        return tuple(text for seller, text in row.chat.messages if not seller)

    seen = {buyer(row) for row in training}
    fresh = [i for i, row in enumerate(val) if buyer(row) not in seen]
    if 0 < len(fresh) < len(val):
        print(f'Без повторов из train: {len(fresh)} диалогов')
        metric([val[i] for i in fresh], [prices[i] for i in fresh], report=True)
    if not validate_only:
        test = read(data / 'test.csv', labeled=False)
        path = Path('answer_light.csv' if light else 'answer.csv')
        write_answer(test, predict(models, test), path)
        print(f'{path}: {len(test)} строк')
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, nargs='?', default=Path('data'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--validate-only', action='store_true', help='Оценить на val без чтения test')
    mode.add_argument('--cross-validate', action='store_true', help='Только проверка на пяти частях train')
    parser.add_argument('--light', action='store_true', help='Проверка без трансформеров, файл answer_light.csv')
    run(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
