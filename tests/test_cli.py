"""Сквозной запуск без доступа к исходным перепискам и скачивания весов."""

import csv
import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import solve
from dataset import VERTICALS


def fixture(name, records, labeled=True):
    with Path(name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        header = ["chat_id", "vertical", "payload"]
        writer.writerow(header + (["target"] if labeled else []))
        for cid, category, messages, price in records:
            payload = [{"side": side, "text": text} for side, text in messages]
            writer.writerow([cid, category, json.dumps(payload)] + ([price] if labeled else []))


def examples(prefix, count):
    for i in range(count):
        price = str(1020 + 10 * i)
        yield f"{prefix}-{i}", VERTICALS[i % 4], [(False, f"За {price} заберу")], price
        yield f"{prefix}-n{i}", VERTICALS[i % 4], [(False, f"Размер {30+i} см")], "NONE"


class SmokeTest(unittest.TestCase):
    def test_cross_validation_needs_only_train(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            fixture('train.csv', examples('train', 48))
            with (patch('solve.fit', return_value={}) as fit, patch('builtins.print'),
                  patch('solve.predict', side_effect=lambda _, rows: ['NONE'] * len(rows)) as predict):
                score = solve.run('.', cross_validate=True)
            self.assertEqual(fit.call_count, 5)
            checked = [r.chat_id for call in predict.call_args_list for r in call.args[1]]
            self.assertCountEqual(checked, [record[0] for record in examples('train', 48)])
            self.assertEqual(score, 0.)
            self.assertEqual(list(Path('.').iterdir()), [Path('train.csv')])

    def test_light_cli(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            fixture("train.csv", examples("train", 24))
            fixture("val.csv", examples("val", 4))
            fixture("test.csv", [
                ("007", "Goods", [(False, "За 1950 заберу")], None),
                ("008", "Goods", [(False, "Торг?"), (True, "За 1500 отдам")], None),
            ], labeled=False)
            with patch("sys.argv", ["solve.py", ".", "--light"]), patch("builtins.print"):
                solve.main()
            with Path("answer_light.csv").open(encoding="utf-8", newline="") as f:
                self.assertEqual(list(csv.reader(f)), [
                    ["chat_id", "target_price"], ["007", "1950"], ["008", "NONE"],
                ])
            self.assertFalse(Path("answer.csv").exists())
