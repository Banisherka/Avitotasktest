import unittest
from unittest.mock import patch

from dataset import Chat, NONE, Row
from features import offers
from model import Batch, choose, fit, select


def chat(text):
    return Chat("Goods", ((False, text),))


class SelectionTests(unittest.TestCase):
    def test_clear_bid_applies_to_the_whole_range(self):
        group = offers(chat("Доставка 800, дам 1000–1200"))
        self.assertEqual(choose(group, [.9, .05, .05], .4, .8), "1200")

    def test_excluded_bound_overrides_clear_bid(self):
        group = offers(chat("Дам 1000–1200 за доставку"))
        self.assertEqual(choose(group, [.9, .9], .4, .8), NONE)

    def test_missing_target_skips_whole_group_only_in_training(self):
        rows = [Row("1", chat("Дам 1500 или 1800"), "1800"),
                Row("2", chat("Дам 2300, максимум 2500"), "2500 руб"),
                Row("3", chat("Пробег 8000 км"), NONE)]
        with patch("model.fit_tree") as tree, patch("model.fit_text") as text:
            fit(rows)
        for trainer in (tree, text):
            batch, labels = trainer.call_args.args
            self.assertEqual(batch.flatten("text"), ["1500", "1800", "8000"])
            self.assertEqual(labels, [0, 1, 0])

        predictions = select(Batch.build(rows), [.9] * 5, .4, .8)
        self.assertEqual(predictions, ["1800", "2500", NONE])

    def test_unlabeled_dialog_is_an_error_even_without_candidates(self):
        with self.assertRaisesRegex(ValueError, "размеченных диалогов"):
            fit([Row("1", chat("Торг возможен?"), None)])
