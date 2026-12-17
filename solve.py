"""Обучение на train.csv, проверка на val.csv и запись ответов."""

import argparse
from pathlib import Path

from dataset import metric, read, write_answer
from model import fit, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=Path("data"))
    parser.add_argument("--validate-only", action="store_true",
                        help="Проверить качество без чтения test.csv и записи ответов")
    parser.add_argument("--light", action="store_true",
                        help="Использовать символьную модель вместо RuBERT")
    args = parser.parse_args()
    training = read(args.data / "train.csv", labeled=True, allow_repeated_ids=True)
    val = read(args.data / "val.csv", labeled=True)
    print(f"Обучение на {len(training)} диалогах", flush=True)
    models = fit(training, use_bert=not args.light)
    metric(val, predict(models, val), report=True)
    if not args.validate_only:
        test = read(args.data / "test.csv", labeled=False)
        path = Path("answer_light.csv" if args.light else "answer.csv")
        write_answer(test, predict(models, test), path)
        print(f"{path}, {len(test)} диалогов")


if __name__ == "__main__":
    main()
