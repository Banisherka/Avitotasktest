"""Отдельная оценка уместности суммы и выбор самого высокого предложения."""

from dataclasses import dataclass

import numpy as np

from dataset import NONE
from features import Offer, offers


@dataclass
class Batch:
    groups: list[list[Offer]]

    @classmethod
    def build(cls, rows):
        return cls([offers(row.chat) for row in rows])

    def labels(self, rows):
        if any(row.target is None for row in rows):
            raise ValueError("Обучение требует размеченных диалогов")
        return [int(item.text == row.target)
                for group, row in zip(self.groups, rows, strict=True) for item in group]

    def flatten(self, attr):
        return [getattr(item, attr) for group in self.groups for item in group]


def fit_tree(train, labels):
    from catboost import CatBoostClassifier

    model = CatBoostClassifier(iterations=480, depth=6, learning_rate=0.075,
                               l2_leaf_reg=4, loss_function="Logloss",
                               random_seed=42, thread_count=4, verbose=False,
                               allow_writing_files=False)
    model.fit(np.asarray(train.flatten("numeric"), dtype=np.float32), labels)
    return model


def fit_text(train, labels):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=5,
                                 sublinear_tf=True, max_features=120_000)
    model = make_pipeline(vectorizer, LogisticRegression(C=15, solver="liblinear", random_state=42))
    return model.fit(train.flatten("lexical"), labels)


def fit(train_rows, *, use_bert=False, compare=False):
    """Здесь доступны только обучающие строки. Возвращаем функции оценки новых диалогов."""
    train = Batch.build(train_rows)
    labels = train.labels(train_rows)
    if len(set(labels)) < 2:
        raise ValueError("Для обучения нужны примеры с ценой и без неё")
    tree = fit_tree(train, labels)
    models = {"tree": lambda b: tree.predict_proba(
        np.asarray(b.flatten("numeric"), dtype=np.float32), thread_count=4)[:, 1]}
    if not use_bert or compare:
        text = fit_text(train, labels)
        models["text"] = lambda b: text.predict_proba(b.flatten("lexical"))[:, 1]
    if use_bert:
        import encoder
        net = encoder.fit(train.flatten("context"), labels)
        models["bert"] = lambda b: encoder.predict(net, b.flatten("context"))
    return models


def predict(models, rows):
    batch = Batch.build(rows)
    if not any(batch.groups):
        return [NONE] * len(rows)
    tree = models["tree"](batch)
    if "bert" in models:
        scores = (tree + models["bert"](batch)) / 2
        return select(batch, scores, threshold=0.40, ratio=0.8)
    scores = 0.75 * tree + 0.25 * models["text"](batch)
    return select(batch, scores, threshold=0.30, ratio=0.8)


def alternatives(group, scores):
    """Обе границы относятся к одному предложению, в том числе для скидки."""
    if len(group) != len(scores):
        raise ValueError("Число оценок отличается от числа кандидатов")
    start = 0
    while start < len(group):
        end = start + 1
        while end < len(group) and group[end].joins_previous:
            end += 1
        bounds = group[start:end]
        if not any(item.excluded for item in bounds):
            top = max(bounds, key=lambda x: (x.amount, x.explicit))
            yield top, max(scores[start:end]), any(item.direct for item in bounds)
        start = end


def choose(group, scores, threshold, ratio):
    available = list(alternatives(group, scores))
    if not available:
        return NONE
    # Явные предложения сравниваем по сумме. Для остальных учитываем,
    # насколько уверенно модель отличает их от соседних упоминаний.
    cutoff = ratio * max(score for _, score, _ in available)
    eligible = [(item.amount, score, item.explicit, item.text)
                for item, score, direct in available
                if item.clear_bid or (score >= threshold and (direct or score >= cutoff))]
    if not eligible:
        return NONE
    return max(eligible, key=lambda x: x[:3])[3]


def select(batch, scores, threshold, ratio):
    if not np.isfinite(scores).all():
        raise ValueError("Получена некорректная оценка модели")
    predictions = []
    start = 0
    for group in batch.groups:
        stop = start + len(group)
        predictions.append(choose(group, scores[start:stop], threshold, ratio))
        start = stop
    if start != len(scores):
        raise ValueError("Число оценок отличается от числа кандидатов")
    return predictions
