"""Чтение диалогов, разбиение train и метрика Stepik."""

import csv
import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


@dataclass(frozen=True, slots=True)
class Chat:
    vertical: str
    messages: tuple[tuple[bool, str], ...]


@dataclass(frozen=True, slots=True)
class Row:
    chat_id: str
    chat: Chat
    target: str | None


def read(path: Path, *, labeled: bool, allow_repeated_ids=False) -> list[Row]:
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = {"chat_id", "vertical", "payload"}
        if labeled:
            fields.add("target")
        if sorted(reader.fieldnames or []) != sorted(fields):
            raise ValueError(f"Проверьте заголовок {path.name}")
        for number, item in enumerate(reader, 2):
            cid = item["chat_id"]
            if None in item or not all(item.values()) or not cid.strip():
                raise ValueError(f"{path.name}, запись {number}, нарушен формат CSV")
            if not allow_repeated_ids and cid in seen:
                raise ValueError(f"{path.name}, запись {number}, повтор chat_id")
            seen.add(cid)
            messages = json.loads(item["payload"])
            if (item["vertical"] not in VERTICALS or not isinstance(messages, list)
                    or any(not isinstance(m, dict) or type(m.get("side")) is not bool
                           or not isinstance(m.get("text"), str) for m in messages)):
                raise ValueError(f"{path.name}, запись {number}, неверный диалог")
            chat = Chat(item["vertical"], tuple((m["side"], m["text"]) for m in messages))
            rows.append(Row(cid, chat, item.get("target")))
    if not rows:
        raise ValueError(f"{path.name} пуст")
    return rows


def buyer_fold(chat):
    buyer = [text for seller, text in chat.messages if not seller]
    key = json.dumps(buyer, ensure_ascii=False).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 5


def split_train(rows, fold=0):
    """Одинаковые сообщения покупателя остаются в одной группе."""
    if fold not in range(5):
        raise ValueError("Номер части должен быть от 0 до 4")
    fit, check = [], []
    for row in rows:
        (check if buyer_fold(row.chat) == fold else fit).append(row)
    if {r.chat_id for r in fit} & {r.chat_id for r in check}:
        raise ValueError("Один chat_id попал в обе части train")
    return fit, check


def metric(rows, predictions, *, report=False):
    totals = {v: Counter() for v in VERTICALS}
    for row, price in zip(rows, predictions, strict=True):
        if row.target is None:
            raise ValueError("Нет разметки для оценки")
        count = totals[row.chat.vertical]
        count["P"] += price != NONE
        count["T"] += row.target != NONE
        count["C"] += price == row.target != NONE
    scores = []
    for name, count in totals.items():
        p, t, c = count["P"], count["T"], count["C"]
        scores.append(2 * c / (p + t) if p + t else 0.0)
        if report:
            print(f"{name:10} P={p:4} T={t:4} C={c:4} F1={scores[-1]:.6f}")
    macro = sum(scores) / len(scores)
    if report:
        print(f"Macro F1 = {macro:.6f}")
    return macro


def write_answer(rows, prices, path: Path):
    """Публикуем файл только после проверки всех строк и повторного чтения."""
    pairs = []
    for row, price in zip(rows, prices, strict=True):
        if not price or price.strip() != price or (
            price != NONE and not any(not side and price in text for side, text in row.chat.messages)
        ):
            raise ValueError(f"Неверный фрагмент для записи {len(pairs) + 1}")
        pairs.append([row.chat_id, price])
    if not pairs or len(set(cid for cid, _ in pairs)) != len(pairs):
        raise ValueError("Пустая выгрузка или повтор chat_id")
    header = ["chat_id", "target_price"]
    tmp = None
    try:
        with NamedTemporaryFile(mode="w+", encoding="utf-8", newline="",
                                dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            csv.writer(stream).writerows([header, *pairs])
            stream.seek(0)
            if list(csv.reader(stream, strict=True)) != [header, *pairs]:
                raise ValueError("Ошибка повторного чтения CSV")
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
