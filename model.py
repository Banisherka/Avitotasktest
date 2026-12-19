"""Отдельная оценка уместности суммы и выбор самого высокого предложения."""

from dataclasses import dataclass, replace

import numpy as np

from dataset import NONE
from features import Offer, offers
from service_model import fit_services, measurement_reply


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

    numeric = np.asarray(train.flatten("numeric"), dtype=np.float32)
    trees = []
    for seed in (42, 123, 2026):
        model = CatBoostClassifier(iterations=480, depth=6, learning_rate=0.075,
                                   l2_leaf_reg=4, loss_function="Logloss",
                                   random_seed=seed, thread_count=4, verbose=False,
                                   allow_writing_files=False)
        model.fit(numeric, labels)
        trees.append(model)

    def score(batch):
        data = np.asarray(batch.flatten("numeric"), dtype=np.float32)
        return sum(m.predict_proba(data, thread_count=4)[:, 1] for m in trees) / len(trees)

    return score


def fit_text(train, labels):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=5,
                                 sublinear_tf=True, max_features=120_000)
    model = make_pipeline(vectorizer, LogisticRegression(C=15, solver="liblinear", random_state=42))
    return model.fit(train.flatten("lexical"), labels)


def fit(train_rows, *, use_bert=False):
    """Здесь доступны только обучающие строки. Возвращаем функции оценки новых диалогов."""
    return fit_batch(train_rows, Batch.build(train_rows), use_bert=use_bert)


def fit_batch(train_rows, batch, *, use_bert=False):
    """Признаки одного диалога можно переиспользовать между частями train."""
    train = Batch([])
    rows = []
    for row, group in zip(train_rows, batch.groups, strict=True):
        # Пропущенный при извлечении эталон не означает, что все суммы неверны.
        if row.target not in (None, NONE) and not any(item.text == row.target for item in group):
            continue
        train.groups.append(group)
        rows.append(row)
    labels = train.labels(rows)
    if len(set(labels)) < 2:
        raise ValueError("Для обучения нужны примеры с ценой и без неё")
    models = {"tree": fit_tree(train, labels)}
    text = fit_text(train, labels)
    models["text"] = lambda b: text.predict_proba(b.flatten("lexical"))[:, 1]
    if use_bert:
        import encoder
        net = encoder.fit(train.flatten("context"), labels)
        models["bert"] = lambda b: encoder.predict(net, b.flatten("context"))
        service = fit_services(rows, train)
        if service is not None:
            models["service"] = service
    return models


def predict(models, rows):
    batch = Batch.build(rows)
    if not any(batch.groups):
        return [NONE] * len(rows)
    scores, thresholds = candidate_scores(models, rows, batch)
    return select(batch, scores, threshold=thresholds, ratio=1.0)


def candidate_scores(models, rows, batch):
    tree = models["tree"](batch)
    text = models["text"](batch)
    if "bert" in models:
        return main_scores(rows, batch, tree, text, models["bert"](batch), models.get("service"))
    return 0.75 * tree + 0.25 * text, [0.35] * len(rows)


def select_main(rows, batch, tree, text, bert, service=None):
    scores, thresholds = main_scores(rows, batch, tree, text, bert, service)
    return select(batch, scores, threshold=thresholds, ratio=1.0)


def main_scores(rows, batch, tree, text, bert, service=None):
    scores = 0.60 * tree + 0.30 * bert + 0.10 * text
    service_threshold = .35
    if service is not None:
        indices, estimates = service(rows, batch)
        if indices:
            scores[indices] = (scores[indices] + estimates) / 2
        offset = 0
        for row, group in zip(rows, batch.groups, strict=True):
            if row.chat.vertical == "Services":
                for j, item in enumerate(group):
                    if measurement_reply(row.chat, item):
                        scores[offset + j] = 0
            offset += len(group)
        service_threshold = .30
    thresholds = [service_threshold if row.chat.vertical == "Services" else .45 for row in rows]
    return scores, thresholds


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
            if not top.clear_bid and any(item.clear_bid for item in bounds):
                top = replace(top, clear_bid=True)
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
    for i, group in enumerate(batch.groups):
        stop = start + len(group)
        cutoff = threshold[i] if isinstance(threshold, list) else threshold
        predictions.append(choose(group, scores[start:stop], cutoff, ratio))
        start = stop
    if start != len(scores):
        raise ValueError("Число оценок отличается от числа кандидатов")
    return predictions
