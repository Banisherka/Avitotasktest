import unittest

from prices import Span, extract


class PriceTests(unittest.TestCase):
    def check(self, text, *expected):
        spans = extract(text)
        actual = [(text[s.start:s.end], s.value, s.scale) for s in spans]
        self.assertEqual(actual, list(expected))
        for previous, following in zip(spans, spans[1:]):
            self.assertLessEqual(previous.end, following.start)

    def test_exact_offsets(self):
        self.assertEqual(extract("За 12,5к заберу?"), [Span(3, 8, 12500, 1000)])
        self.check("Максимум 13 ТыСяЧ рублей?", ("13 ТыСяЧ рублей", 13000, 1000))

    def test_grouped(self):
        for amount in ("1 250 000", "1.250.000", "1\xa0250\xa0000\xa0₽",
                       "1,250,000 руб", "1'250'000", "1’250’000", "1\u202f250\u202f000"):
            with self.subTest(amount=amount):
                self.check(f"Дам {amount}.", (amount, 1250000, 1))

    def test_ranges(self):
        self.check("10-12 тыс?", ("10", 10, 1), ("12 тыс", 12000, 1000))
        self.check("от 1.3 до 1,5 млн", ("1.3", 1.3, 1), ("1,5 млн", 1500000, 1000000))

    def test_words(self):
        self.check("Шесть сотен", ("Шесть сотен", 600, 1))
        self.check("две с половиной тысячи", ("две с половиной тысячи", 2500, 1000))
        self.check("семьсот сорок пять руб", ("семьсот сорок пять руб", 745, 1))
        self.check("за полмиллиона рублей", ("полмиллиона рублей", 500000, 1000000))

    def test_composite(self):
        self.check("Миллион двести", ("Миллион двести", 1200000, 1000000))
        self.check("1 млн 100 тыс. рублей.", ("1 млн 100 тыс. рублей", 1100000, 1000000))
        self.check("1м 400т.р.", ("1м 400т.р.", 1400000, 1000000))
        self.check("3,500 млн", ("3,500 млн", 3500000, 1000000))

    def test_no_placeholders(self):
        self.check(r"<PERSON_NAME-#0> <PHONE-#2> \uD83E\uDEF6, торг есть?")
        self.check("За 500р? Или 500р?", ("500р", 500, 1), ("500р", 500, 1))

    def test_separate_messages(self):
        self.check("предложу 300\n500 ₽", ("300", 300, 1), ("500 ₽", 500, 1))


if __name__ == "__main__":
    unittest.main()
