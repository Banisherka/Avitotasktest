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
# Пробел после десятичного знака допускаем только при явном разряде.
# Иначе «10 000, 500 за доставку» должно остаться двумя суммами.
_SPACED = rf"\d+[.,][^\S\r\n]+\d(?=[мтк]\b|{_H}(?:млн|тыс)\b)"
_NUM = rf"\d+(?:(?:{_H}[.:'’]{_H}|,|[^\S\r\n]+)\d{{3}}(?!\d))*(?:{_H}[.,]\d+(?!\d))?"
# Время и полную дату поглощаем целиком, иначе минуты и год станут ценами.
# Три цифры после двоеточия по-прежнему могут обозначать разряд суммы.
_CLOCK = r"(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?!\d)"
_DATE = r"(?:0?[1-9]|[12]\d|3[01])\.(?:0?[1-9]|1[0-2])\.(?:\d{4}|\d{2})(?!\d)"
_MONTH = r"января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря"
_MEASURE = r"[мm][23²³]"
# Явные единицы после голого числа. «700 ₽/кг» и «700 ₽ кг» остаются ценами.
_NOT_MONEY = (
    rf"{_H}(?:{_MONTH}|{_MEASURE}|кв\.?{_H}м|квадратов|соток|метров|кг|мм|"
    r"[гт]б|[gt]b|процент(?:а|ов)?|лет|года|дней|месяцев|часов|человека?)\b"
)
_WORD_SUFFIX = re.compile(_NOT_MONEY, re.I)
# У «40–55 м²» обе границы относятся к площади. Минус перед процентом
# не объединяем с суммой: «10000-5%» содержит цену до скидки.
_NON_PRICE = rf"(?:[-–—]\d+(?:[.,]\d+)?)?{_NOT_MONEY}|{_H}%|-(?:й|я|е|го|му|ая|ой)\b"
_TOKEN = re.compile(
    rf"(?P<skip><[^<>\n]+>|\\u[0-9a-fA-F]{{4}}|{_CLOCK}|{_DATE}|{_MEASURE}\b)|"
    rf"(?:{_SPACED}|{_NUM})(?P<non_price>{_NON_PRICE})?|[а-яёa-z]+", re.I
)
_SPACE = re.compile(_H)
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
# Слитные обозначения тарифа и коммунальных платежей — часть цены.
_RATE = re.compile(
    rf"/{_H}(?:мес(?:яц)?|ч(?:ас)?|сут(?:ки)?|день|{_MEASURE}|кг|км|шт)\b|"
    rf"[^\S\r\n]+за[^\S\r\n]+(?:1{_H})?(?:кв\.?{_H}м|{_MEASURE}|куб)\b|"
    rf"(?:\+{_H}|\.?{_H}с[^\S\r\n]+)(?:ж?ку|коммуналка)\b", re.I
)
_CASH = re.compile(rf"{_H}нал\b", re.I)
_ZEROS = re.compile(r"[оo]{1,3}\b|[^\S\r\n]+[оo]{3}\b", re.I)


def _next(text, end):
    # Хвост составной цены подчиняется тем же ограничениям, что и начало.
    match = _TOKEN.match(text, _SPACE.match(text, end).end())
    if match and not match["skip"] and not match["non_price"]:
        return match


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
    # Разговорное «три пятьсот» читаем как «3 500», без догадки о валюте.
    if last < 10 and (match := _next(text, end)):
        hundred = _CARDINAL.get(match[0].lower())
        if hundred and hundred >= 100 and hundred % 100 == 0:
            value, last, end = value * 1000 + hundred, hundred, match.end()
    while last >= 20 and (match := _next(text, end)):
        n = _CARDINAL.get(match[0].lower().replace("ё", "е"))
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
            after = _next(text, prefix.end() if prefix else end)
            if after:
                count, stop = _quantity(text, after[0].lower().replace("ё", "е"), after.end())
                if count and count < 1000:
                    n, end = count, stop
    else:
        n, end = _quantity(text, token, end)
        if n is None or (token[0].isalpha() and _WORD_SUFFIX.match(text, end)):
            return None
        # Буква «о» вместо нуля. Отдельное «ООО» без валюты может быть организацией.
        if token.isdecimal() and (zeros := _ZEROS.match(text, end)):
            if not zeros[0][0].isspace() or _CURRENCY.match(text, zeros.end()):
                n, end = n * 10 ** len(zeros[0].strip()), zeros.end()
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
    while remaining >= 1000 and (after := _next(text, end)):
        tail, stop = _quantity(text, after[0].lower().replace("ё", "е"), after.end())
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
        # В «т.р.» точка часть сокращения, в слитном «млн.руб» завершает фразу.
        double = scale > 1 and re.fullmatch(r"\s*\.(?:\s*р|\s+руб)", currency[0], re.I)
        if double and text.startswith(".", end) and not text.startswith("..", end):
            end += 1
    # В короткой записи без разряда «нал» может быть единственным маркером денег.
    elif scale == 1 and re.fullmatch(r"\d|\d+[.,]\d+", token) and (cash := _CASH.match(text, end)):
        # Отдельное слово после целой суммы с разделителем тысяч указывает на способ оплаты.
        if not cash[0][0].isspace() or not re.fullmatch(r"\d+[.,]\d{3}", token):
            end = cash.end()
    elif text.startswith(".,", end) and scale > 1:
        end += 1
    if rate := _RATE.match(text, end):
        end = rate.end()
    return Span(match.start(), end, round(float(value), 6), scale if scale >= 1000 else 1)


def extract(text: str) -> list[Span]:
    """Вернуть непересекающиеся кандидаты. Границы диапазона идут отдельно."""
    spans = []
    for match in _TOKEN.finditer(text):
        if match["skip"] or match["non_price"] or spans and match.start() < spans[-1].end:
            continue
        span = _amount(text, match)
        if span is not None and 0 < span.value and math.isfinite(span.value):
            spans.append(span)
    return spans
