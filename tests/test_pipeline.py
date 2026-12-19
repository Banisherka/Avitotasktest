import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import solve
from dataset import Chat, NONE, Row, VERTICALS, metric, read, split_train, write_answer
from features import offers
from model import Batch, choose, predict, select


def dialog(*texts, category="Goods"):
    return Chat(category, tuple((False, t) if isinstance(t, str) else t for t in texts))


class SelectionTests(unittest.TestCase):
    def test_bargain_from_statement(self):
        chat = dialog("За 12 тысяч заберу.", (True, "Могу за 14."), "Ну максимум 13 тысяч.")
        group = offers(chat)
        self.assertEqual([o.text for o in group], ["12 тысяч", "13 тысяч"])
        self.assertEqual(choose(group, [.92, .72], .35, 0), "13 тысяч")
        self.assertIn("Продавец", group[-1].context)

    def test_money_comparison(self):
        for texts, result in [
            (["Дам 9500", "12,5к?"], "12,5к"),
            (["Могу 130 тысяч", "Или за 120?"], "130 тысяч"),
            (["Предлагаю 120 тыс", "Тогда 130"], "130"),
            (["За 980?", "1000"], "1000"),
            (["от 10 до 12 тыс"], "12 тыс"),
        ]:
            with self.subTest(texts=texts):
                self.assertEqual(choose(offers(dialog(*texts)), [.90, .80], .3, 0), result)

    def test_filter_before_max(self):
        group = offers(dialog("У машины пробег 120000. За 90к заберу"))
        self.assertEqual(choose(group, [.01, .95], .35, 0), "90к")
        ambiguous = offers(dialog("Вроде 120000, потом 90000"))
        self.assertEqual(choose(ambiguous, [.1, .2], .35, 0), NONE)

    def test_range_keeps_one_intent(self):
        for text, expected in [
            ("Бюджет от 10 до 12 тыс", "12 тыс"),
            ("Получится за 120–110 тыс?", "120"),
            ("Скидка 5–10 тысяч", NONE),
            ("Доставка 500-800 руб", NONE),
            ("Бюджет 10 000, 500 за доставку", "10 000"),
        ]:
            with self.subTest(text=text):
                group = offers(dialog(text))
                self.assertEqual(choose(group, [.9, .8], .35, 1.0), expected)

    def test_shared_scale_comes_from_its_own_range(self):
        for text, expected in [
            ("1–2 тыс, 1–2 млн", [1000, 2000, 1000000, 2000000]),
            ("от 10 ДО 50 тысяч", [10000, 50000]),
            ("100000–120 тыс", [100000, 120000]),
            ("120–130 тысяч, пробег 500000 км", [120000, 130000, 500000]),
            ("за 100 тысяч, скидка 100 рублей", [100000, 100]),
            ("за 2 млн, 2020 год", [2000000, 2020]),
            ("За 1,001 млн или 1 001 000", [1001000, 1001000]),
        ]:
            with self.subTest(text=text):
                self.assertEqual([x.amount for x in offers(dialog(text))], expected)

    def test_fees_and_rejection(self):
        cases = [
            ("Скидка 5000", NONE),
            ("Доплачу при обмене 20 тысяч", NONE),
            ("При обмене доплату предлагаю 150 000", NONE),
            ("Могу дать 50 тыс в качестве доплаты", NONE),
            ("Доставка стоит 800. Дам 600 за товар", "600"),
            ("13 тысяч не потяну, могу дать 10к", "10к"),
            ("За 120000 заберу. Пробег 220000 км?", "120000"),
        ]
        for message, expected in cases:
            with self.subTest(message=message):
                group = offers(dialog(message))
                self.assertEqual(choose(group, [.9] * len(group), .35, .8), expected)

    def test_no_silent_score_errors(self):
        group = offers(dialog("За 1200 заберу"))
        for scores in ([], [float("nan")], [.9, .9]):
            with self.assertRaises(ValueError):
                select(Batch([group]), scores, .35, .5)

    def test_service_duration_is_not_a_bid(self):
        for message, expected in [
            ("Готова за 2 часа отдать 1500", "1500"),
            ("За 2–3 часа готов заплатить за работу 1500", "1500"),
            ("За 50 × 70 готов заплатить 90 рублей", "90 рублей"),
            ("Размер 120x80 см", NONE),
            ("Окно 2,5 × 3 м, бюджет до 12 тыс", "12 тыс"),
            ("Дам 1500 за 2 куб.м", "1500"),
            ("Предлагаю 1500 час", "1500"),
            ("Не готова 5000, максимум 4000", "4000"),
            ("За 2500 руб месяц аренды устроит", "2500 руб"),
            ("Больше 3000 не дам", "3000"),
            ("У вас за 20000? Готов 15000", "15000"),
            ("Бюджет 15 000, за 20 000 точно не возьму", "15 000"),
        ]:
            with self.subTest(message=message):
                group = offers(dialog(message, category="Services"))
                self.assertEqual(choose(group, [.9] * len(group), .4, .8), expected)

    def test_budget_question_across_messages(self):
        chat = dialog((True, "На какой бюджет рассчитываете?"), "Сейчас скажу",
                      "500 евро", "за работу", (True, "Могу за 550"), category="Services")
        group = offers(chat)
        self.assertEqual([o.text for o in group], ["500 евро"])
        self.assertTrue(group[0].explicit)
        self.assertIn("Продавец на какой бюджет", group[0].context)
        self.assertIn("Продавец могу за 550", group[0].context)

    def test_seller_quote_is_context_only(self):
        echo = dialog((True, "Цена 12000"), "12 тысяч?")
        bid = dialog((True, "Цена 15000"), "12 тысяч?")
        first, second = offers(echo), offers(bid)
        self.assertEqual([x.text for x in first], ["12 тысяч"])
        self.assertEqual([x.text for x in second], ["12 тысяч"])
        self.assertNotEqual(first[0].numeric, second[0].numeric)
        self.assertEqual(choose(second, [.95], .45, 1), "12 тысяч")

    def test_two_different_intents_in_one_message(self):
        for text, expected in [
            ("Стоимость доставки 800, дам 500 за товар", "500"),
            ("У вас за 5000? Мне по карману 4000 рублей", "4000 рублей"),
            ("Пробег 120000 км? За 90к заберу", "90к"),
            ("Доставка 800, я не дам 500 за товар", NONE),
        ]:
            with self.subTest(text=text):
                self.assertEqual(choose(offers(dialog(text)), [.9, .05], .4, .8), expected)

    def test_no_seller_candidates(self):
        chat = dialog("Торг возможен?", (True, "За 14 тысяч отдам"), "Дорого")
        self.assertEqual(offers(chat), [])
        self.assertEqual(select(Batch([[], []]), [], .4, 0), [NONE, NONE])
        self.assertEqual(predict({}, [Row("1", chat, None)]), [NONE])

    def test_estimates_are_independent_of_id_and_label(self):
        chat = dialog("За 12 тысяч заберу.", (True, "Могу за 14."), "Ну максимум 13 тысяч.")
        data = [Row("1", chat, "12 тысяч"), Row("2", chat, None)]
        for use_bert in (False, True):
            def classify(batch):
                import numpy as np
                return np.array([.9, .8] * len(batch.groups))
            models = {"tree": classify, "text": classify}
            if use_bert:
                models["bert"] = classify
            self.assertEqual(predict(models, data), ["13 тысяч", "13 тысяч"])

    def test_labels_and_ids_never_enter_features(self):
        chat = dialog("Беру за 12,5к")
        rows = [Row("007", chat, "12,5к"), Row("008", chat, None)]
        self.assertEqual(*Batch.build(rows).groups)
        with self.assertRaises(ValueError):
            Batch.build(rows).labels(rows)

    def test_original_slice_after_markup(self):
        text = "За 12<IMAGE>тысяч заберу"
        self.assertTrue(all(item.text in text for item in offers(dialog(text))))
        self.assertNotIn("12 тысяч", [o.text for o in offers(dialog(text))])
        group = offers(dialog(text))
        self.assertNotEqual(choose(group, [.9] * len(group), .4, .8), "тысяч")

    def test_rejected_alternative_is_not_the_maximum(self):
        for message, expected in [
            ("У меня бюджет 100000, а не 150000", "100000"),
            ("Согласен за 1000, но не 1200", "1000"),
            ("Сделаете за 5000 вместо 7000?", "5000"),
            ("Не потяну 3000, за 2500 сделаете?", "2500"),
            ("Предлагаю 130000, в объявлении 150000", "130000"),
            ("Хотелось бы сэкономить 5–10%", NONE),
            ("Дам 10000-5%", "10000"),
        ]:
            with self.subTest(message=message):
                group = offers(dialog(message))
                self.assertEqual(choose(group, [.9] * len(group), .4, .8), expected)


class DataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "data.csv"

    def test_format_and_invalid_price(self):
        chat = dialog("12,5к", "15\u00a0000 ₽", (True, "20 000"))
        rows = [Row(i, chat, None) for i in ["007", "008", "009"]]
        write_answer(rows, ["12,5к", "15\u00a0000 ₽", NONE], self.path)
        saved = self.path.read_bytes()
        self.assertEqual(saved.decode(), 'chat_id,target_price\r\n007,"12,5к"\r\n008,15\u00a0000 ₽\r\n009,NONE\r\n')
        for invalid in ["", "20 000", "12500", " 12,5к"]:
            with self.assertRaises(ValueError):
                write_answer(rows, [invalid, NONE, NONE], self.path)
            self.assertEqual(self.path.read_bytes(), saved)

    def test_input(self):
        def write(side, repeat=False):
            with self.path.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["chat_id", "vertical", "payload"])
                for _ in range(2 if repeat else 1):
                    w.writerow(["007", "Goods", json.dumps([dict(side=side, text="100")])])

        write(False)
        self.assertEqual(read(self.path, labeled=False)[0].chat_id, "007")
        for side, repeat in [(False, True), ("false", False), (0, False)]:
            write(side, repeat)
            with self.assertRaises(ValueError):
                read(self.path, labeled=False)

    def test_train_groups(self):
        rows = [Row(str(i), dialog(str(i % 50), (True, str(i))), NONE) for i in range(100)]
        train, check = split_train(rows)
        self.assertTrue(train and check)
        self.assertFalse({r.chat.messages[0] for r in train} & {r.chat.messages[0] for r in check})
        duplicate = [Row("same", r.chat, r.target) for r in rows]
        with self.assertRaises(ValueError):
            split_train(duplicate)

    def test_every_buyer_group_is_checked_once(self):
        rows = [Row(str(i), dialog(str(i % 50), (True, str(i))), NONE) for i in range(100)]
        checked = []
        for k in range(5):
            train, check = split_train(rows, k)
            self.assertTrue({r.chat.messages[0] for r in train}.isdisjoint(
                r.chat.messages[0] for r in check))
            checked.extend(check)
        self.assertCountEqual(checked, rows)

    def test_validate_only_skips_test_and_output(self):
        train = [Row("1", dialog("За 500"), "500")]
        val = [Row("2", dialog("Торг?"), NONE)]
        with (patch("sys.argv", ["solve.py", "--validate-only"]),
              patch("solve.read", side_effect=[train, val]) as read_rows,
              patch("solve.fit", return_value={}) as fit,
              patch("solve.write_answer") as write,
              patch("builtins.print")):
            solve.main()
        fit.assert_called_once_with(train, use_bert=True)
        self.assertEqual([call.args[0].name for call in read_rows.call_args_list],
                         ["train.csv", "val.csv"])
        write.assert_not_called()

    def test_macro_f1(self):
        rows = [Row(str(i), dialog("x", category=v), "100") for i, v in enumerate(VERTICALS)]
        rows.extend([Row("4", dialog("x"), NONE), Row("5", dialog("x"), NONE)])
        y = ["100", "100", "100", "100 ₽", "30", NONE]
        self.assertAlmostEqual(metric(rows, y), (2 / 3 + 1 + 1 + 0) / 4)
        with self.assertRaises(ValueError):
            metric(rows, y[:-1])
