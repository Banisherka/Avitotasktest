"""Дополнительная оценка предложений в услугах по смыслу реплик."""

import os
import re

import numpy as np

from features import clean, normalize


E5_BASE = "intfloat/multilingual-e5-small"
E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"

MEASUREMENT_QUESTION = re.compile(
    r"\b(?:вес|высота|длина|ширина|размеры?|площадь|метраж|пробег|возраст|объ[её]м|"
    r"количество|сколько (?:кг|штук|тонн|метров|человек|часов|дней|лет|гостей))\b"
)
PRICE_QUESTION = re.compile(r"цен[ауые]|стоимост|бюдж|сумм|денег|плат|руб|предлож|сколько хотите|расс?чит|₽")


def measurement_reply(chat, item):
    """Ответ одним числом на прямой вопрос о характеристике заказа."""
    if item.turn == 0 or item.phrase.strip() != "СУММА":
        return False
    seller, question = chat.messages[item.turn - 1]
    if not seller or not re.fullmatch(r"\d+(?:[.,]\d+)?\s*[тм]?", item.text, re.I):
        return False
    question = clean(question)
    return bool(MEASUREMENT_QUESTION.search(question) and not PRICE_QUESTION.search(question))


def service_views(chat, group):
    turns = [(side, clean(text)) for side, text in chat.messages]
    for item in group:
        i = item.turn
        before = " ".join(t for side, t in turns[:i] if side and t)[-160:]
        after = " ".join(t for side, t in turns[i+1:] if side and t)[:160]
        bid = item.phrase
        exchange = before + " Покупатель: " + bid + " Продавец: " + after
        yield (normalize(bid).replace("N", "число"), before, after,
               normalize(exchange).replace("N", "число"))


def load_e5():
    import torch
    from transformers import AutoModel, AutoTokenizer

    folder = os.environ.get("E5_PATH")
    options = {"local_files_only": True} if folder else {"revision": E5_REVISION, "token": False}
    tokenizer = AutoTokenizer.from_pretrained(folder or E5_BASE, **options)
    net = AutoModel.from_pretrained(folder or E5_BASE, use_safetensors=True, **options)
    return tokenizer, net.to("cuda" if torch.cuda.is_available() else "cpu").eval()


def embeddings(texts, tokenizer, net):
    import torch

    # https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3
    ordered = sorted(set(texts), key=lambda text: (len(text), text))
    vectors = {}
    with torch.inference_mode():
        for start in range(0, len(ordered), 64):
            parts = ordered[start:start+64]
            batch = tokenizer(["query: " + x for x in parts], padding=True, truncation=True,
                              max_length=192, return_tensors="pt")
            tokens = {k: v.to(net.device) for k, v in batch.items()}
            hidden = net(**tokens).last_hidden_state
            mask = tokens["attention_mask"]
            total = hidden.masked_fill(~mask[..., None].bool(), 0.).sum(dim=1)
            pooled = total / mask.sum(dim=1)[..., None]
            result = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()
            vectors.update(zip(parts, result))
    return np.stack([vectors[t] for t in texts])


def service_data(rows, batch, encoder):
    """Номера кандидатов нужны только для возврата оценок на свои места."""
    indices, numeric, texts = [], [], []
    start = 0
    for row, group in zip(rows, batch.groups, strict=True):
        if group and row.chat.vertical == "Services":
            indices.extend(range(start, start + len(group)))
            numeric.extend(o.numeric for o in group)
            texts.extend(service_views(row.chat, group))
        start += len(group)
    if not texts:
        return [], []
    values = np.log1p(np.asarray(numeric, dtype=np.float32))
    return indices, [values, *(embeddings(col, *encoder) for col in zip(*texts))]


def service_kernel(left, right):
    """Сравниваем числа и каждую сторону разговора в отдельности."""
    from sklearn.metrics.pairwise import rbf_kernel

    result = None
    for weight, x, y in zip((2, 1, 1, 1), left, right, strict=True):
        similarity = rbf_kernel(x, y, gamma=1 / x.shape[1])
        if result is None:
            result = weight * similarity
        else:
            result += weight * similarity
    return result / 5


def fit_service_classifier(data, labels):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    # Для линейной модели вся переписка вокруг суммы идёт одним фрагментом.
    joint = make_pipeline(StandardScaler(), LogisticRegression(
        C=.01, solver="liblinear", random_state=42, max_iter=250))
    joint.fit(np.hstack((data[-1], data[0])), labels)
    scalers = [StandardScaler().fit(x) for x in data[:-1]]

    def scaled(parts):
        return [sc.transform(x).clip(-4, 4) for sc, x in zip(scalers, parts, strict=True)]

    support = scaled(data[:-1])
    separate = SVC(C=5, kernel="precomputed")
    separate.fit(service_kernel(support, support), labels)

    def score(parts):
        joint_score = joint.predict_proba(np.hstack((parts[-1], parts[0])))[:, 1]
        query = scaled(parts[:-1])
        margins = []
        for start in range(0, len(joint_score), 256):
            block = [x[start:start+256] for x in query]
            margins.append(separate.decision_function(service_kernel(block, support)))
        # Переводим расстояние до границы в оценку для смешивания с остальными моделями.
        split_score = 1 / (1 + np.exp(.5 - 2 * np.concatenate(margins)))
        return (joint_score + split_score) / 2

    return score


def fit_services(rows, batch):
    targets = [int(o.text == row.target) for row, group in zip(rows, batch.groups, strict=True)
               if row.chat.vertical == "Services" for o in group]
    if len(set(targets)) < 2:
        return None
    encoder = load_e5()
    _, data = service_data(rows, batch, encoder)
    classify = fit_service_classifier(data, targets)

    def score(new_rows, new_batch):
        positions, parts = service_data(new_rows, new_batch, encoder)
        return (positions, classify(parts)) if positions else ([], [])

    return score
