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
SELLER_ASK = re.compile(
    r"бюдж|расс?чит|предл|сколько хотите|поч[её]м|за сколько|по ч[её]м|ваш[ау] цен|"
    r"какая (?:у вас )?цен|какую сумм|по цене|сумм[ау] (?:какая|хотите)|ценник|ориентир по сумме"
)
NEGOTIATE = re.compile(r"торг|скидк|уступ|скин|дорог|дешев|край|согласе?н|договорим|по рукам|бюдж|цен[ау]|стоимост")
LIMIT = re.compile(
    r"\b(?:до|не выше|не больше|максимум|минимум|край|в районе|порядка|на руках|"
    r"хотя бы|хочу|расс?читыва\w* на|(?:желаемая |моя )?цена|бюджет|потолок)\s*[:=]?\s*$"
)
SERVICE = re.compile(r"сдела|выполн|уложи|уложит|сможете|сможешь|справит|получит|соглас|заказа|возьм[её]т|поедете|отвез")
QUANTITY = re.compile(r"сколько (?:штук|нужно|надо|человек|метров|дней|часов)|размер|объ[её]м|количеств|площадь|модель|характеристик")
SELLER_REPLY = re.compile(r"мало|дешев|нет|готов|отдам|не интерес|низк|торг|не отдам|соглас|не продам")
MONEY = re.compile(r"[₽$€]|руб|тыс|млн|лям|(?:\d|\s)[рткk]\b")
RANGE = re.compile(r"\.?\s*(?:[-\u2013\u2014…]+|\.{2,}|до)\s*", re.I)
FIXED_UNIT = re.compile(r"[₽$€]|(?:руб\w*|доллар\w*|евро|дирхам\w*|rub|usd|eur)\b|(?:\s|\d)р\b", re.I)
NOT_PRICE_LEFT = re.compile(
    r"\b(?:скидк[ауи]|доплат(?:[ауые]|ой)|доплачу|скин(?:ете|уть|ь)|доставк[аиу]|пробег)"
    r"(?:\s+(?:при обмене|в|на|за|стоит|будет|около|размере|ещ[её]|предлагаю|предложу|дам|могу дать))*\s*[=:]?$"
)
MEASURE = re.compile(
    r"^(?:шт|км|кг|см|мм|метр(?:а|ов)?|куб(?:а|ов)?|гб|gb|год[ау]?|лет|час(?:а|ов)?|минут[аыу]?|"
    r"день|дня|дней|недел[юияь]|месяц(?:а|ев)?|человек(?:а)?|этаж(?:а|ей)?|комнат[аыу]?)\b"
)
NOT_PRICE_RIGHT = re.compile(
    r"^(?:%|(?:это\s+)?(?:очень\s+)?дорог(?:о|овато)\b|"
    r"(?:точно |я |уже )?не (?:готова?|потяну|осилю|возьму|куплю|заберу|дам)\b|"
    r"(?:за |на |в качестве )?(?:доставк[ауи]|доплат[ауые]|скидк[ауи])\b)"
)
REFUSAL = re.compile(
    r"\b(?:а не|но не|вместо|не (?:за|дам|заплачу|потяну|осилю|куплю за|возьму за|"
    r"готова?(?: (?:дать|платить|заплатить|за))?))$"
)
LISTED = re.compile(r"\bв объявлении(?: цена| указано| стоит)?$")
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
    r"у меня бюджет|могу потратить|готова? потратить|готова?)(?: за (?:работу|услугу|ремонт))?"
    r"(?: только| до| максимум| не более)?$"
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
    turn: int
    phrase: str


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


def seller_comparison(value, references):
    """Повтор цены продавца и встречная ставка дают разный контекст торга."""
    if not references:
        return (0,) * 6
    ratios = (relative_amount(value, ref) / relative_amount(ref, value) for ref in references)
    closest = min(ratios, key=lambda ratio: abs(math.log(max(ratio, 1e-300))))
    return (1, min(closest, 1e6), closest == 1, .45 <= closest < 1,
            1 < closest <= 2, value in references)


def range_links(chat, found):
    links = [False]
    for (i, first), (j, second) in zip(found, found[1:]):
        gap = chat.messages[i][1][first.end:second.start]
        links.append(i == j and bool(RANGE.fullmatch(gap)))
    return links + [False]


def is_excluded(price, left, right):
    if NOT_PRICE_LEFT.search(left) or REFUSAL.search(left) or LISTED.search(left):
        return True
    # У габаритов вроде «50 × 70» единица измерения часто не указана.
    if (re.search(r"\d\s*[xх×*]$", left) or re.match(r"^[xх×*]\s*\d", right)) and re.fullmatch(
        r"\d+(?:[.,]\d+)?\s*[мm]?", price, re.I
    ):
        return True
    if (match := re.match(r"^(?:[-–—]|до)\s*(\d+)(?:[.,]\d+)?\s*%", right)) and price.isdecimal():
        return float(price) <= float(match[1]) <= 100
    if re.fullmatch(r"тыс(?:яч[аиу]?)?|тыщ[аиу]?|млн", price, re.I) and left[-1:].isdigit():
        return True
    if MEASURE.search(right) and not (FIXED_UNIT.search(price) or right.startswith("день добрый")):
        if re.match(r"^(?:час|месяц|год|день)\b", right) and re.search(r"\b(?:дам|заплачу|предлагаю)$", left):
            return False
        return True
    # «Больше 3000 не дам» обозначает потолок, «3000 не дам» означает отказ.
    if re.search(r"\b(?:больше|выше|дороже|свыше)$", left) and re.match(r"(?:точно |я |уже )?не ", right):
        return False
    return bool(NOT_PRICE_RIGHT.search(right))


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


def neighbors(messages, index, direction):
    """Сохраняем роль собеседника, даже если покупатель разбил ответ на части."""
    turns = []
    seller_text = ""
    for j in range(index + direction, len(messages) if direction > 0 else -1, direction):
        seller, text = messages[j]
        if not text:
            continue
        if seller:
            seller_text = text
        piece = text[-72:] if direction < 0 else text[:72]
        turns.append(("Продавец " if seller else "Покупатель ") + piece)
        if seller or len(turns) == 3:
            break
    if direction < 0:
        turns.reverse()
    return " | ".join(turns), seller_text


def offers(chat: Chat) -> list[Offer]:
    messages = [(seller, clean(text)) for seller, text in chat.messages]
    found = [(i, span) for i, (seller, text) in enumerate(chat.messages)
             if not seller for span in extract(text)]
    if not found:
        return []
    links = range_links(chat, found)
    sides = [(clean(chat.messages[i][1][:s.start]), clean(chat.messages[i][1][s.end:]))
             for i, s in found]
    excluded = [is_excluded(chat.messages[i][1][s.start:s.end], left, right)
                for (i, s), (left, right) in zip(found, sides)]
    for k in range(len(found) - 1, 0, -1):
        if links[k] and excluded[k]:
            excluded[k - 1] = True
    values = amounts(chat, found, links, excluded)
    clear = mixed_intent(chat, found, sides, excluded)
    buyer_text = " ".join(t for seller, t in messages if not seller)
    seller_text = " ".join(t for seller, t in messages if seller)
    quotes = [(j, span.value) for j, (seller, text) in enumerate(chat.messages)
              if seller for span in extract(text)]
    dialog_flags = (bool(NEGOTIATE.search(buyer_text)), bool(BUDGET.search(buyer_text)),
                    bool(SELLER_ASK.search(seller_text)), bool(NEGOTIATE.search(seller_text)))
    context_by_turn = {i: (*neighbors(messages, i, -1), *neighbors(messages, i, 1))
                       for i in {j for j, _ in found}}
    out = []
    for k, (i, span) in enumerate(found):
        raw = chat.messages[i][1]
        price = raw[span.start:span.end]
        left, right = sides[k]
        before, prev, after, reply = context_by_turn[i]
        around = left[-42:] + " @ " + right[:42]
        short = left[-15:] + " @ " + right[:15]
        low = price.lower()
        explicit = bool(MONEY.search(low) or FIXED_UNIT.search(low)) or span.scale > 1
        v = values[k]
        earlier = [x for j, x in quotes if j < i]
        later = [x for j, x in quotes if j > i]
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
            *dialog_flags, bool(QUANTITY.search(prev)), bool(SELLER_ASK.search(before)),
            bool(NEGOTIATE.search(before)), bool(NEGOTIATE.search(after)),
            bool(LIMIT.search(left)), bool(SERVICE.search(around)),
            bool(re.search(r"^(?:край|за вс[её]|с торгом|торг|устроит|максимум|за работу)\b", right)),
            bool(re.search(r"(?:за|по|до|в|на)\s*$", left)) and bool(SERVICE.search(around)),
            bool(re.search(r"(?:цен[ауые]|стоит|стоимость|сумм[ау]|рублей|бюджет)\s*[:=]?$", left)),
            bool(re.search(r"(?:\d|[a-zа-я])$", raw[:span.start].lower())),
            bool(re.match(r"[a-zа-я]", raw[span.end:].lower())),
            bool(re.search(r"\b(?:отдам|отдал бы|продам|забирайте|выкупите|продать)\b", around)),
            bool(re.search(r"комплект|детал|материал|за работ|за вс[её]|под ключ|за (?:шт|час|метр)", around)),
            bool(re.search(r"\b(?:у меня|мне бы|могу|смогу|соглас|готов|давайте|дам|хотел|хочу)", left[-35:])),
            *(bool(pattern.search(part)) for pattern in (PURCHASE, BUDGET, OTHER, REJECT)
              for part in (short, around, left[-35:], right[:35], messages[i][1])),
            *(flag for refs in (earlier, later, earlier[-2:], later[:2])
              for flag in seller_comparison(v, refs)),
        )
        lex = " ".join([
            chat.vertical, re.sub(r"\d", "D", low),
            "^" + normalize(left)[-45:] + "@" + normalize(right)[:45] + "$",
            normalize(left)[-9:] + "@" + normalize(right)[:9], low[-1],
            "prev=" + normalize(prev)[-35:], "next=" + normalize(reply)[:38],
        ])
        context = (f"{CATEGORIES[chat.vertical]}. Покупатель {left[-96:]} [ {price} ] {right[:96]}"
                   f" | До {before} | Далее {after}")
        direct = bool(OFFER_LEFT.search(left) or OFFER_RIGHT.search(right) or PERSONAL.search(left))
        phrase = (left + " ")[-70:] + " СУММА " + (" " + right)[:70]
        out.append(Offer(price, v, explicit, lex, context, tuple(map(float, flags)),
                         excluded[k], direct or k in clear, upper, k in clear, i, phrase))
    return out
