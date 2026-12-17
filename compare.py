"""Сравнение на отложенной части train. Файлы val и test не читаются."""

import argparse
from pathlib import Path

from dataset import metric, read, split_train
from model import Batch, fit, select


def search(rows, batch, scores):
    best = (-1, None, None)
    for threshold in (0.15, 0.20, 0.25, 0.30, 0.35, 0.4, 0.45, 0.5):
        for ratio in (0.0, 0.5, 0.8, 1.0):
            predictions = select(batch, scores, threshold, ratio)
            result = metric(rows, predictions)
            if result > best[0]:
                best = result, threshold, ratio
    return best


def compare(rows, batch, tree, text, bert=None):
    variants = {
        "CatBoost": tree,
        "TF-IDF": text,
        "CatBoost + TF-IDF": 0.75 * tree + 0.25 * text,
    }
    if bert is not None:
        variants.update({
            "RuBERT": bert,
            "CatBoost + RuBERT": (tree + bert) / 2,
            "RuBERT + CatBoost + TF-IDF": 0.6 * bert + 0.3 * tree + 0.1 * text,
        })
    for name, scores in variants.items():
        result, threshold, ratio = search(rows, batch, scores)
        print(f"{name:28} F1={result:.6f} threshold={threshold} ratio={ratio}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, nargs="?", default=Path("data"))
    parser.add_argument("--bert", action="store_true")
    args = parser.parse_args()
    rows = read(args.data / "train.csv", labeled=True, allow_repeated_ids=True)
    training, check = split_train(rows)
    print(f"Train {len(training)}, check {len(check)}", flush=True)
    dev = Batch.build(check)
    if not any(dev.groups):
        raise ValueError("В проверочной части нет сумм для сравнения моделей")
    models = fit(training, use_bert=args.bert, compare=True)
    bert = models["bert"](dev) if args.bert else None
    compare(check, dev, models["tree"](dev), models["text"](dev), bert)


if __name__ == "__main__":
    main()
