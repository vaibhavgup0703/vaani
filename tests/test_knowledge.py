"""Run with:  python -m unittest tests.test_knowledge -v"""
import unittest

from vaani.knowledge import find_products, load_facts, price_answer, quotable_price
from vaani.settings import ROOT, settings

FACTS_PATH = ROOT / "data" / settings.default_tenant / "facts.json"   # private: only on your PC


@unittest.skipUnless(FACTS_PATH.exists(), "private price data not present")
class FindProducts(unittest.TestCase):
    def setUp(self):
        self.facts = load_facts(FACTS_PATH)

    def test_size_and_length_gives_one_row(self):
        rows = find_products(self.facts, "single_aluminium", size_mm=14, length=800)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["price_inr"], 1135)

    def test_size_alone_gives_every_length(self):
        rows = find_products(self.facts, "single_aluminium", size_mm=14)
        self.assertEqual(len(rows), 3)

    def test_size_length_unit_gives_every_gauge(self):
        rows = find_products(self.facts, "multistrand", size_mm=1.0, length=90, unit="m")
        self.assertEqual(len(rows), 3)

    def test_gauge_narrows_to_one_row(self):
        rows = find_products(self.facts, "multistrand", size_mm=1.0, length=90, unit="m", gauge=11)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["gauge"], 11)

    def test_cores_filter(self):
        rows = find_products(self.facts, "submersible", cores=4)
        self.assertEqual(len(rows), 3)
        for r in rows:
            self.assertEqual(r["cores"], 4)

    def test_unit_that_does_not_exist_gives_nothing(self):
        rows = find_products(self.facts, "multistrand", unit="ft")
        self.assertEqual(len(rows), 0)

    def test_unknown_category_gives_empty_list(self):
        self.assertEqual(find_products(self.facts, "solar", size_mm=4), [])

    def test_single_aluminium_found(self):
        res = price_answer(self.facts, "single_aluminium", size_mm=16, length=800)
        self.assertEqual(res["status"], "found")
        self.assertIsNone(res["product"]["price_inr"])  # no prices on calls: every category has quote_price false

    def test_where_price_is_none(self):
        res = price_answer(self.facts, "single_aluminium", size_mm=12, length=800)
        self.assertEqual(res["status"], "found")
        self.assertIsNone(res["product"]["price_inr"])

    def test_where_multiple_options(self):
        res = price_answer(self.facts, "single_aluminium", size_mm=16)
        self.assertEqual(res["status"], "multiple")
        self.assertEqual(res["count"], 3)

    def test_submersible_prices_are_never_quoted(self):
        res = price_answer(self.facts, "submersible", cores=3)
        self.assertEqual(res["status"], "multiple")
        self.assertEqual(res["count"], 2)
        for o in res["options"]:
            self.assertIsNone(o["price_inr"])

    def test_price_answer_where_not_found(self):
        res = price_answer(self.facts, "multistrand", size_mm=99)
        self.assertEqual(res["status"], "not_found")

    def test_price_answer_where_more_than_five_options(self):
        res = price_answer(self.facts, "single_aluminium")
        self.assertEqual(res["status"], "multiple")
        self.assertEqual(res["count"], 29)
        self.assertEqual(len(res["options"]), 5)  # limited to 5 options

FAKE = {
    "categories": {
        "open":   {"quote_price": True,  "records": []},
        "closed": {"quote_price": False, "records": []},
    }
}


class QuotablePrice(unittest.TestCase):
    def test_open_category_with_price_is_quoted(self):
        self.assertEqual(quotable_price(FAKE, {"category": "open", "price_inr": 500}), 500)

    def test_missing_price_is_not_quoted(self):
        self.assertIsNone(quotable_price(FAKE, {"category": "open", "price_inr": None}))

    def test_closed_category_is_not_quoted(self):
        self.assertIsNone(quotable_price(FAKE, {"category": "closed", "price_inr": 900}))

    def test_unknown_category_is_not_quoted(self):
        self.assertIsNone(quotable_price(FAKE, {"category": "ghost", "price_inr": 100}))


if __name__ == "__main__":
    unittest.main()