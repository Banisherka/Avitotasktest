import unittest

from prices import Span, extract


class SpanTests(unittest.TestCase):
    def check(self, text, *expected):
        # Проверяем и позицию, и нормализацию, в том числе у повторяющихся сумм.
        spans = []
        offset = 0
        for fragment, value, scale in expected:
            start = text.index(fragment, offset)
            offset = start + len(fragment)
            spans.append(Span(start, offset, value, scale))
        self.assertEqual(extract(text), spans)

    def test_rates_use_original_boundaries(self):
        self.check("От 32 до 37 тыс/ МеСяЦ, залог 8000.",
                   ("32", 32, 1), ("37 тыс/ МеСяЦ", 37000, 1000), ("8000", 8000, 1))
        for unit in ("/час", "/м2", "/м²", " за 1 кв. м", " за куб"):
            with self.subTest(unit=unit):
                self.check(f"Дам 850 ₽{unit}?", (f"850 ₽{unit}", 850, 1))
        self.check("900 в месяц, 900 / месяц или 900/1200?",
                   ("900", 900, 1), ("900", 900, 1), ("900", 900, 1), ("1200", 1200, 1))

    def test_utilities_are_not_arithmetic(self):
        self.check("42тыс.с КУ или 39 тыс+\u00a0ку?",
                   ("42тыс.с КУ", 42000, 1000), ("39 тыс+\u00a0ку", 39000, 1000))
        self.check("27+коммуналка, 27 + 600, 27+залог",
                   ("27+коммуналка", 27, 1), ("27", 27, 1), ("600", 600, 1), ("27", 27, 1))
        self.check("36 тыс\n+ КУ, 43 тыс с кухней", ("36 тыс", 36000, 1000), ("43 тыс", 43000, 1000))
        self.check("32 тыс + ЖКУ", ("32 тыс", 32000, 1000))

    def test_abbreviation_vs_sentence_period(self):
        self.check("До 8,25 млн.руб. Или 950 т.р.?",
                   ("8,25 млн.руб", 8250000, 1000000), ("950 т.р.", 950000, 1000))
        self.check("Дам 3 млн. руб., остальное позже", ("3 млн. руб.", 3000000, 1000000))

    def test_colloquial_hundreds(self):
        self.check("Могу ТРИ восемьсот сорок пять рублей.", ("ТРИ восемьсот сорок пять рублей", 3845, 1))
        self.check("два семьсот тысяч", ("два семьсот тысяч", 2700000, 1000))
        self.check("два, семьсот или три\nдевятьсот", ("два", 2, 1), ("семьсот", 700, 1),
                   ("три", 3, 1), ("девятьсот", 900, 1))

    def test_letter_zero_needs_a_boundary(self):
        self.check("За 75о руб или 12 ООО ₽?", ("75о руб", 750, 1), ("12 ООО ₽", 12000, 1))
        self.check("2 ООО работают, 6 оригиналов", ("2", 2, 1), ("6", 6, 1))

    def test_decimal_and_cash_marker(self):
        self.check("Есть 7. 5м и 2,4 НАЛ", ("7. 5м", 7500000, 1000000), ("2,4 НАЛ", 2.4, 1))
        self.check("5,2 наличными, 7к нал, 5,2\nнал", ("5,2", 5.2, 1),
                   ("7к", 7000, 1000), ("5,2", 5.2, 1))
        self.check("10 000, 500 за доставку", ("10 000", 10000, 1), ("500", 500, 1))
        self.check("Дам 35.000 нал", ("35.000", 35000, 1))

    def test_dates_and_times_do_not_become_amounts(self):
        self.check("В 9:05 и 22:40:15, 17.03.2026 или 7.04.27, 8 мая, с 6-го числа.")
        self.check("За 12:500₽ встречаемся в 12:50", ("12:500₽", 12500, 1))
        self.check("Дам 2 млн 15 марта в 14:30, 15% сразу", ("2 млн", 2000000, 1000000))

    def test_measurements_do_not_swallow_prices(self):
        self.check("70 м², 120м2, 9 кв. м, 3 м³. За м2 750 р", ("750 р", 750, 1))
        self.check("Три м2 или 15–20 м², на два года. За 30–35 тыс?",
                   ("30", 30, 1), ("35 тыс", 35000, 1000))
        self.check("Могу 18000-5%", ("18000", 18000, 1))
        self.check("512GB, 85%, 3 года, 2-го заберу за 45к", ("45к", 45000, 1000))
        self.check("1м 250т.р. за 35 м2", ("1м 250т.р.", 1250000, 1000000))
        self.check("5 кг по 520 ₽/кг", ("520 ₽/кг", 520, 1))
