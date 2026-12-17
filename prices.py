"""Выделение кандидатов на цену в исходной реплике без оценки намерения."""
import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    value: float
    scale: int


_WORDS = {
    1: "один одна одну одного одной", 2: "два две двух двоих",
    3: "три трех", 4: "четыре четырех", 5: "пять пяти", 6: "шесть шести",
    7: "семь семи", 8: "восемь восьми", 9: "девять девяти", 10: "десять десяти",
    11: "одиннадцать", 12: "двенадцать", 13: "тринадцать", 14: "четырнадцать",
    15: "пятнадцать", 16: "шестнадцать", 17: "семнадцать", 18: "восемнадцать",
    19: "девятнадцать", 20: "двадцать двадцати", 30: "тридцать тридцати",
    40: "сорок сорока", 50: "пятьдесят пятидесяти писят пятьсят", 60: "шестьдесят",
    70: "семьдесят", 80: "восемьдесят", 90: "девяносто", 100: "сто ста",
    200: "двести двухсот", 300: "триста трехсот", 400: "четыреста четырехсот",
    500: "пятьсот пятисот", 600: "шестьсот шестисот", 700: "семьсот семисот",
    800: "восемьсот восьмисот", 900: "девятьсот девятисот",
}
_CARDINAL = {word: n for n, forms in _WORDS.items() for word in forms.split()}
# В переписке сотни и десятки иногда пишут слитно.
_CARDINAL.update({
    hundred + ten: h + t
    for hundred, h in _CARDINAL.items() if h >= 100
    for ten, t in _CARDINAL.items() if 20 <= t < 100
})
_SLANG = {
    "полтора": 1.5, "полторы": 1.5, "полутора": 1.5, "полсотни": 50,
    "полтинник": 50, "сотка": 100, "сотку": 100, "сотню": 100, "сотня": 100,
    "десятку": 10, "пятерку": 5, "единичку": 1, "пару": 2,
}
# Пробелы внутри суммы допустимы, перенос строки завершает фрагмент.
_H = r"[^\S\r\n]*"
# После запятой с пробелом обычно идёт следующее число, например плата за доставку.
_NUM = rf"\d+(?:(?:{_H}[.:'’]{_H}|,|[^\S\r\n]+)\d{{3}}(?!\d))*(?:{_H}[.,]\d+(?!\d))?"
_TOKEN = re.compile(rf"(?P<skip><[^<>\n]+>|\\u[0-9a-fA-F]{{4}})|{_NUM}|[а-яёa-z]+", re.I)
_NEXT = re.compile(rf"{_H}({_NUM}|[а-яёa-z]+)", re.I)
_FOR = re.compile(r"[^\S\r\n]+за\b", re.I)
_HALF = re.compile(r"[^\S\r\n]+с[^\S\r\n]+половиной\b", re.I)
_MILLION = r"мил(?:л|ь)?ион(?:а|ов)?|мильон|лям(?:он|а|ов)?|лимон(?:а|ов)?|млн|миль|мил|мл|[кk]{2}"
_THOUSAND = r"тыс(?:яч(?:а|и|у|е)?|ч)?|тыщ[аиу]?|тисяч|тисич|тис|тсч|тыр|тр|тыч"
_UNIT = re.compile(
    rf"{_H}(?:\.{_H})?(?:(?P<m>{_MILLION}|[мл])|(?P<t>{_THOUSAND}|[ткk])"
    r"|(?P<h>сотен|сотни|сот)|десятка)(?![а-яёa-z])", re.I
)
_ALONE = re.compile(rf"(?P<m>{_MILLION})|тыс(?:яч[аиуе]?)?|тыщ[аиу]?", re.I)
_CURRENCY = re.compile(
    rf"{_H}(?:\.{_H})?(?:[₽$€]|(?:рубл(?:ей|я|ь|и|е)|руб|рэ|р|rub|usd|eur|"
    r"доллар(?:а|ов)?|евро|дирхам(?:а|ов)?)(?![а-яёa-z]))", re.I
)


def _quantity(text, token, end):
    """Число или группа числительных до следующего разряда."""
    if token[0].isdigit():
        compact = re.sub("[,:’']", ".", "".join(token.split()))
        groups = compact.split(".")
        if len(groups) > 1 and len(groups[-1]) != 3:
            return float("".join(groups[:-1]) + "." + groups[-1]), end
        return float("".join(groups)), end
    if token in _SLANG:
        return _SLANG[token], end
    last = _CARDINAL.get(token)
    if last is None:
        return None, end
    value = last
    while last >= 20 and (match := _NEXT.match(text, end)):
        n = _CARDINAL.get(match[1].lower().replace("ё", "е"))
        if n is None or not (last >= 100 > n or 100 > last >= 20 and n < 10):
            break
        value += n
        end, last = match.end(), n
    return value, end


def _unit(text, end):
    match = _UNIT.match(text, end)
    if not match:
        return 1, end
    if match["m"]:
        scale = 1_000_000
    elif match["t"]:
        scale = 1000
    else:
        scale = 100 if match["h"] else 10
    return scale, match.end()


def _amount(text, match):
    token = match[0].lower().replace("ё", "е")
    end = match.end()
    alone = _ALONE.fullmatch(token)
    if alone or token in ("полмиллиона", "полтысячи"):
        scale = 1_000_000 if (alone and alone["m"]) or token == "полмиллиона" else 1000
        n = 1 if alone else .5
        # Обратный порядок в выражениях вроде «тысяч за десять».
        if token in ("тысяч", "тысячи", "тыс", "тыщ"):
            prefix = _FOR.match(text, end)
            after = _NEXT.match(text, prefix.end() if prefix else end)
            if after:
                count, stop = _quantity(text, after[1].lower(), after.end())
                if count and count < 1000:
                    n, end = count, stop
    else:
        n, end = _quantity(text, token, end)
        if n is None:
            return None
        if half := _HALF.match(text, end):
            n, end = n + .5, half.end()
        scale, end = _unit(text, end)
        # В «3,500 млн» разделитель отделяет доли миллиона.
        if scale == 1_000_000 and re.fullmatch(r"\d+[.,]\d{3}", token):
            n /= 1000
        if token == "пару" and scale == 1:
            return None
    value = n * scale
    # В «миллион двести» подразумеваются две сотни тысяч.
    remaining = scale
    while remaining >= 1000 and (after := _NEXT.match(text, end)):
        tail, stop = _quantity(text, after[1].lower().replace("ё", "е"), after.end())
        if not tail or tail >= remaining or (remaining == 1000 and tail < 100):
            break
        smaller, stop = _unit(text, stop)
        if smaller >= remaining:
            break
        if remaining == 1_000_000 and smaller == 1 and tail < 1000:
            smaller = 1000
        value += tail * smaller
        end, remaining = stop, smaller
    if currency := _CURRENCY.match(text, end):
        end = currency.end()
        # Последняя точка двойного сокращения входит в «т.р.».
        double = scale > 1 and re.fullmatch(r"\s*\.\s*р(?:уб)?", currency[0], re.I)
        if double and text.startswith(".", end) and not text.startswith("..", end):
            end += 1
    elif text.startswith(".,", end) and scale > 1:
        end += 1
    return Span(match.start(), end, round(float(value), 6), scale if scale >= 1000 else 1)


def extract(text: str) -> list[Span]:
    """Вернуть непересекающиеся кандидаты. Границы диапазона идут отдельно."""
    spans = []
    for match in _TOKEN.finditer(text):
        if match["skip"] or spans and match.start() < spans[-1].end:
            continue
        span = _amount(text, match)
        if span is not None and 0 < span.value and math.isfinite(span.value):
            spans.append(span)
    return spans
