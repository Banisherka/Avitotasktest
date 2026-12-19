import unittest
from unittest.mock import patch

import numpy as np

from dataset import Chat, NONE, Row
from model import Batch, predict
from service_model import fit_services, service_data, service_views


class ServiceTests(unittest.TestCase):
    def test_features_preserve_roles_and_span_boundaries(self):
        chat = Chat("Services", ((True, "Ваш бюджет?"), (False, "Сейчас уточню"),
                                 (False, "До 12,5к, на 2 часа"), (True, "Могу за 14к")))
        batch = Batch.build([Row("01", chat, None)])
        views = list(service_views(chat, batch.groups[0]))
        self.assertEqual(len(views), 2)
        self.assertEqual(views[0][1:3], ("ваш бюджет?", "могу за 14к"))
        self.assertNotIn("12,5к", views[0][0])
        self.assertIn("СУММА", views[0][0])
        self.assertNotEqual(views[0][0], views[1][0])
        self.assertEqual(batch.groups[0][0].text, "12,5к")

    def test_service_scores_align_in_mixed_batch(self):
        rows = [Row("01", Chat("Goods", ((False, "За 900 заберу"),)), None),
                Row("02", Chat("Services", ((True, "За 700"),)), None),
                Row("03", Chat("Services", ((False, "За 500 или за 600"),)), None),
                Row("04", Chat("Realty", ((False, "До 12 тыс"),)), None)]

        def general(batch):
            return np.array([.5, .1, .1, .4])

        def service(items, batch):
            with patch("service_model.embeddings", return_value=np.ones((2, 1))):
                idx, data = service_data(items, batch, ())
            self.assertEqual(idx, [1, 2])
            self.assertTrue(all(len(x) == 2 for x in data))
            return idx, np.array([.1, .9])

        models = dict(tree=general, bert=general, text=general, service=service)
        self.assertEqual(predict(models, rows), ["900", NONE, "600", NONE])

    def test_single_class_uses_general_model(self):
        rows = [Row("1", Chat("Services", ((False, "Доставка 800"),)), NONE)]
        with patch("service_model.load_e5") as load:
            self.assertIsNone(fit_services(rows, Batch.build(rows)))
            load.assert_not_called()

    def test_same_number_after_different_questions(self):
        examples = [("Какой вес груза?", "500", NONE), ("Какой бюджет?", "500", "500"),
                    ("Вес бытовки?", "2,5т", NONE), ("Какой вес?", "Бюджет 500", "500"),
                    ("Какой объём и бюджет?", "500", "500"), ("Сколько штук?", "500 ₽", "500 ₽")]
        rows = [Row(str(i), Chat("Services", ((True, q), (False, a))), None)
                for i, (q, a, _) in enumerate(examples)]
        def general(batch):
            return np.full(len(batch.flatten("text")), .9)
        models = dict(tree=general, text=general, bert=general,
                      service=lambda rows, batch: (list(range(len(rows))), general(batch)))
        self.assertEqual(predict(models, rows), [expected for _, _, expected in examples])
