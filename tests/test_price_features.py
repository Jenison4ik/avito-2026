import math
import unittest
from pathlib import Path
from runpy import run_path


features = run_path(str(Path(__file__).resolve().parents[1] / "notebooks" / "price_features.py"))
parse_price_rub = features["parse_price_rub"]


class PriceFeaturesTest(unittest.TestCase):
    def test_formats(self):
        for text, expected in {
            "12,5к": 12_500,
            "7.5K": 7_500,
            "13 000": 13_000,
            "1 500 000": 1_500_000,
            "1\u00a0200\u00a0000": 1_200_000,
            "380.000": 380_000,
            "500 тыс": 500_000,
            "1,5 млн": 1_500_000,
            "13тр": 13_000,
            "50р": 50,
            "1 200,50 ₽": 1_200.5,
        }.items():
            with self.subTest(text=text):
                self.assertEqual(parse_price_rub(text), expected)
        for text in ("", "NONE", "торг", "рынок"):
            self.assertTrue(math.isnan(parse_price_rub(text)))

    def test_amount_features_keep_original_text(self):
        context = "Покупатель: дам 12,5к или 13 000"
        spans = []
        for text in ("12,5к", "13 000"):
            start = context.index(text)
            spans.append(dict(text=text, score=1, prob=0.4, start=start, end=start + len(text)))
        row = dict(chat_id="01", vertical="Goods", none_prob=0.2, top_k=spans, target="13 000")
        table = features["build_feature_table"]([row], {"01": context})
        self.assertEqual(table.cand_text.tolist(), ["NONE", "12,5к", "13 000"])
        self.assertEqual(table.is_max_amt_all.tolist(), [0, 0, 1])
        self.assertEqual(table.label.tolist(), [0, 0, 1])
        self.assertEqual(table.has_currency.tolist(), [0, 1, 0])
        self.assertEqual(table.prev_has_offer.tolist(), [0, 1, 1])
