"""Признаки для отдельных упоминаний цены. ID и эталон сюда не передаются."""

import math
import re
from dataclasses import dataclass

from dataset import Chat, VERTICALS
from prices import extract

MARKUP = re.compile(r"<[^>]+>|\\u[\da-fA-F]{4}")
DIGITS = re.compile(r"\d+")
CATEGORIES = dict(zip(VERTICALS, ("товар", "транспорт", "недвижимость", "услуга")))
PURCHASE = re.compile(
    r"заб[еи]р|возьм|куп[илю]|готов|отда[йдшт]|отдат|отдаш|продад|продаш|уступи|"
    r"предл[оа]г|предлож|рассмотр|договор|сойд[её]м|по рукам|забр|беру|выкуп|прие[хд]"
)
BUDGET = re.compile(
    r"бюдж|макс|потолок|на руках|в предел|располага|рассчитыва|расчитыва|"
    r"не больше|не более|устроит|хватит|собрал|налич|наскр[её]б|потяну|есть только"
)
OTHER = re.compile(r"доплат|обмен|бартер|скидк|скин|сброс|достав|переплат|дешевле на")
UNITS = re.compile(
    r"^\s*(?:%|шт|год|г\.в|км|кг|час|мин|метр|см|мм|кв|м[²2]|дн|сут|л\.с|"
    r"гб|gb|пробег|класс|литр|комн|чел|размер|дюйм|месяц|лет|этаж|марта|апрел|мая)"
)
REJECT = re.compile(r"дорог|не потян|не устра|нет таких|не готов|откаж|не интерес")
SELLER_ASK = re.compile(r"бюдж|рассчит|расчит|предл|сколько|ваша цена|вашу цену|на какую")
SELLER_REPLY = re.compile(r"мало|дешев|нет|готов|отдам|не интерес|низк|торг|не отдам|соглас|не продам")
MONEY = re.compile(r"[₽$€]|руб|тыс|млн|лям|(?:\d|\s)[рткk]\b")
RANGE = re.compile(r"\.?\s*(?:[-\u2013\u2014…]+|\.{2,}|до)\s*", re.I)
FIXED_UNIT = re.compile(r"[₽$€]|(?:руб\w*|доллар\w*|евро|usd|eur)\b|(?:\s|\d)р\b", re.I)
NOT_PRICE_LEFT = re.compile(
    r"(?:скидк[ауи]|доплат(?:[ауые]|ой)|доплачу|скин(?:ете|уть|ь)|доставк[аиу]|пробег)"
    r"(?:\s+(?:при обмене|в|на|за|стоит|будет|около|размере|ещ[её]))*\s*[=:]?$"
)
NOT_PRICE_RIGHT = re.compile(
    r"^(?:%|(?:шт|км|кг|см|мм|метров|гб|gb|год[ау]?|лет|часов)\b|"
    r"(?:это\s+)?(?:очень\s+)?дорог(?:о|овато)\b|не (?:готов|потяну|осилю)\b|"
    r"(?:за |на )?(?:доставк[ауи]|доплат[ауые]|скидк[ауи])\b)"
)
OFFER_LEFT = re.compile(
    r"(?:\bза|предлагаю|предложу|могу дать|готов дать|возьму|дам|заберу|"
    r"готов заплатить|бюджет|максимум|на руках|потолок|в пределах|край)"
    r"(?:\s+(?:до|за|только|у меня|всего))*\s*[=:]?$"
)
OFFER_RIGHT = re.compile(
    r"^(?:и |я |сразу |сегодня |завтра |готов )*(?:куплю|заберу|возьму|отдадите|"
    r"уступите|максимум|по рукам|договоримся|могу дать)\b"
)
PERSONAL = re.compile(
    r"\b(?:дам|даю|предлагаю|предложу|(?:готова?|могу) (?:дать|заплатить|предложить)|"
    r"готова? (?:купить|забрать) за|по карману|могу себе позволить|мой бюджет|"
    r"у меня бюджет|могу потратить|готова? потратить)(?: только| до| максимум| не более)?$"
)
ASKING = re.compile(r"(?:у вас|вы (?:прода[её]те|отда[её]те)|в объявлении) (?:цена |стоит )?(?:за)?$")
ACTION = re.compile(r"^(?:(?:сразу|сегодня|завтра|я|готова?) )*(?:заберу|возьму|куплю)\b")
SCALE_GAP = 100


@dataclass(frozen=True, slots=True)
class Offer:
    text: str
    amount: float
    explicit: bool
    lexical: str
    context: str
    numeric: tuple
    excluded: bool
    direct: bool
    joins_previous: bool
    clear_bid: bool


def clean(text):
    return " ".join(MARKUP.sub(" ", text.lower().replace("[", "(").replace("]", ")")).split())


def normalize(text):
    return DIGITS.sub("N", text)


def mixed_intent(chat, found, sides, excluded):
    """Отделяем личное предложение от цены в вопросе или расхода в той же реплике."""
    bids = set()
    questions = set()
    for k, ((i, span), (left, right)) in enumerate(zip(found, sides)):
        if excluded[k]:
            continue
        if ASKING.search(left) and right.startswith("?"):
            questions.add(k)
            continue
        price = chat.messages[i][1][span.start:span.end]
        if not DIGITS.search(price) and not MONEY.search(price.lower()):
            continue
        if re.search(r"\bне (?:дам|даю|предлагаю|предложу|готова?|могу|за)\b", left[-27:]):
            continue
        if PERSONAL.search(left) or (re.search(r"\bза$", left) and ACTION.search(right)):
            bids.add(k)
    other_messages = {i for k, (i, _) in enumerate(found) if k in questions or excluded[k]}
    clear = {k for k in bids if found[k][0] in other_messages}
    messages_with_bid = {found[k][0] for k in clear}
    for k in questions:
        if found[k][0] in messages_with_bid:
            excluded[k] = True
    return clear


def relative_amount(value: float, reference: float):
    """В торге часто опускают разрядность, например 120 тысяч и затем 130."""
    if 0 < value < 10_000 and reference >= SCALE_GAP * value:
        for multiplier in (1000, 1_000_000):
            if 0.35 <= value * multiplier / reference <= 3:
                return round(value * multiplier, 6)
    return value


def range_links(chat, found):
    links = [False]
    for (i, first), (j, second) in zip(found, found[1:]):
        gap = chat.messages[i][1][first.end:second.start]
        links.append(i == j and bool(RANGE.fullmatch(gap)))
    return links + [False]


def amounts(chat, found, links, excluded):
    values = []
    reference = max((s.value for k, (_, s) in enumerate(found) if not excluded[k]), default=0)
    for k, (i, span) in enumerate(found):
        value = span.value
        price = chat.messages[i][1][span.start:span.end]
        if not excluded[k] and span.scale == 1 and not FIXED_UNIT.search(price):
            # Разрядность второй границы надёжнее постороннего числа из диалога.
            adjacent = [found[j][1] for j in (k - 1, k + 1)
                        if links[max(k, j)] and found[j][1].scale > 1]
            if adjacent:
                other = adjacent[0]
                if other.value / 100 <= value * other.scale <= other.value * 100:
                    value = round(value * other.scale, 6)
                else:
                    value = relative_amount(value, other.value)
            else:
                value = relative_amount(value, reference)
        values.append(value)
    return values


def neighbor(messages, index, direction):
    for j in range(index + direction, len(messages) if direction > 0 else -1, direction):
        seller, text = messages[j]
        if text:
            return ("Продавец" if seller else "Покупатель") + " " + text
    return ""


def offers(chat: Chat) -> list[Offer]:
    messages = [(seller, clean(text)) for seller, text in chat.messages]
    found = [(i, span) for i, (seller, text) in enumerate(chat.messages)
             if not seller for span in extract(text)]
    if not found:
        return []
    links = range_links(chat, found)
    sides = [(clean(chat.messages[i][1][:s.start]), clean(chat.messages[i][1][s.end:]))
             for i, s in found]
    excluded = [bool(NOT_PRICE_LEFT.search(left) or NOT_PRICE_RIGHT.search(right))
                for left, right in sides]
    values = amounts(chat, found, links, excluded)
    clear = mixed_intent(chat, found, sides, excluded)
    out = []
    for k, (i, span) in enumerate(found):
        raw = chat.messages[i][1]
        price = raw[span.start:span.end]
        left, right = sides[k]
        before, after = neighbor(messages, i, -1), neighbor(messages, i, 1)
        prev = before.removeprefix("Продавец ") if before.startswith("Продавец ") else ""
        reply = after.removeprefix("Продавец ") if after.startswith("Продавец ") else ""
        around = left[-42:] + " @ " + right[:42]
        short = left[-15:] + " @ " + right[:15]
        low = price.lower()
        explicit = bool(MONEY.search(low)) or span.scale > 1
        v = values[k]
        others = values[:k] + values[k + 1:]
        upper, lower = links[k:k + 2]
        flags = (
            *(chat.vertical == name for name in VERTICALS),
            len(found), k, len(found)-k-1, i, len(messages)-i-1, len(messages),
            len(left), len(right), len(raw), len(price), len(prev), len(reply),
            sum(j == i for j, _ in found), len(set(values)), values.count(v),
            math.log1p(v), math.log1p(span.value), math.log1p(span.scale),
            len(DIGITS.findall(price)), sum(c.isdigit() for c in price),
            explicit, v % 10 == 0, v % 100 == 0, v % 1000 == 0,
            v == max(values), v == min(values), v > max(others, default=0),
            v / max(max(values), 1), v / max(max(others, default=0), 1),
            k > 0 and values[k-1] < v, k+1 < len(values) and values[k+1] > v,
            1950 <= span.value <= 2035, upper, lower,
            "." in price, "," in price, "₽" in price, " " in price,
            "?" in right, right.startswith("?"), right.startswith("%"),
            right.startswith(":"), left.endswith(":"), bool(UNITS.search(right)),
            bool(re.search(r"\bза$", left)), bool(re.search(r"\bдо$", left)),
            bool(re.search(r"\bпо$", left)), bool(re.search(r"\bна$", left)),
            bool(re.search(r"(^| )от$", left)), bool(re.search(r"\bцен[ауые]?$", left)),
            bool(re.search(r"можно|может|возможно", around)),
            bool(re.search(r"сегодня|завтра|сейчас|сразу", around)),
            bool(re.search(r"дадите|дашь|отда|заб|возьм|куплю|беру|готов|предл|нал", right[:15])),
            bool(re.search(r"пробег|площад|памят|размер|колич|модел|сколько стоит", around)),
            bool(re.search(r"год|года|месяц|час|минут|завтра к", short)),
            bool(re.search(r"рассроч|взнос|в месяц|аванс|залог|предоплат", around)),
            bool(re.search(r"наш[её]л|предложили|у других|другие|стоит|брал за|покупал", around)),
            bool(re.search(r"торг|подвин|скину|уступ", around)),
            bool(SELLER_ASK.search(prev)), bool(SELLER_REPLY.search(reply)),
            bool(re.search(r"доплат|обмен|бартер", prev)),
            bool(re.search(r"метр|какой год|площад|пробег|размер|когда|сколько лет", prev)),
            bool(DIGITS.search(prev)), bool(DIGITS.search(reply)),
            bool(re.search(r"обмен|доплат|бартер", " ".join(t for _, t in messages[:i]))),
            *(bool(pattern.search(part)) for pattern in (PURCHASE, BUDGET, OTHER, REJECT)
              for part in (short, around, left[-35:], right[:35], messages[i][1])),
        )
        lex = " ".join([
            chat.vertical, re.sub(r"\d", "D", low),
            "^" + normalize(left)[-45:] + "@" + normalize(right)[:45] + "$",
            normalize(left)[-9:] + "@" + normalize(right)[:9], low[-1],
            "prev=" + normalize(prev)[-35:], "next=" + normalize(reply)[:38],
        ])
        context = (f"{CATEGORIES[chat.vertical]}. Покупатель {left[-96:]} [ {price} ] {right[:96]}"
                   f" | До {before[-70:]} | Далее {after[:70]}")
        direct = bool(OFFER_LEFT.search(left) or OFFER_RIGHT.search(right))
        out.append(Offer(price, v, explicit, lex, context, tuple(map(float, flags)),
                         excluded[k], direct or k in clear, upper, k in clear))
    return out
