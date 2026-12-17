"""Исходный вариант без ручной проверки для сравнения на val.csv."""

import argparse
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from dataset import metric, read


PRICE = re.compile(
    r"\d+(?:[.,]\d+|[ \xa0]\d{3})*"
    r"(?:[ \xa0]?(?:тысяч[аиу]?|тыс|тр|т\.р\.?|т|млн|миллион(?:а|ов)?|лям(?:а|ов)?|[кk])\b)?"
    r"(?:[ \xa0]?(?:рублей|рубля|рубль|руб|р)\b|[ \xa0]?₽)?",
    re.I,
)
MARKUP = re.compile(r"<[^>]+>|\\u[0-9a-fA-F]{4}")
THRESHOLD = 0.4


def normalize(text):
    return re.sub(r"\d+", "N", " ".join(text.split()))


def candidates(rows):
    for i, row in enumerate(rows):
        for seller, text in row.chat.messages:
            if seller:
                continue
            # В служебных метках тоже встречаются числа.
            clean = MARKUP.sub(" ", text)
            for match in PRICE.finditer(clean):
                price = match[0]
                left = normalize(clean[:match.start()])
                right = normalize(clean[match.end():])
                features = [
                    row.chat.vertical, re.sub(r"\d", "D", price),
                    f"^{left[-40:]}@{right[:40]}$", f"{left[-8:]}@{right[:8]}",
                    price[-1], f"{len(left)//10}L", f"{len(right)//10}R",
                    "round" if "0" in price else "odd",
                    "unit" if re.search("[а-я₽]", price.lower()) else "bare",
                ]
                yield i, price, " ".join(features)


def train(rows):
    examples = list(candidates(rows))
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 6),
                                 min_df=4, sublinear_tf=True)
    x = vectorizer.fit_transform([features for _, _, features in examples])
    y = [price == rows[i].target for i, price, _ in examples]
    model = LogisticRegression(C=18, solver="liblinear", random_state=42)
    model.fit(x, y)
    return vectorizer, model


def predict(rows, vectorizer, model):
    examples = list(candidates(rows))
    best = [(0, "NONE")] * len(rows)
    if examples:
        x = vectorizer.transform([features for _, _, features in examples])
        scores = model.predict_proba(x)[:, 1]
        for (i, price, _), score in zip(examples, scores):
            best[i] = max(best[i], (score, price))
    return [price if score >= THRESHOLD else "NONE" for score, price in best]


def main():
    parser = argparse.ArgumentParser(description="Базовая модель на символьных признаках")
    parser.add_argument("data", type=Path, nargs="?", default=Path("data"))
    args = parser.parse_args()
    pipeline = train(read(args.data / "train.csv", labeled=True, allow_repeated_ids=True))
    val = read(args.data / "val.csv", labeled=True)
    metric(val, predict(val, *pipeline), report=True)


if __name__ == "__main__":
    main()
