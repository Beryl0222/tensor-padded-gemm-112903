from pathlib import Path
import json
import unittest

import numpy as np


class ExchangeTests(unittest.TestCase):
    def test_exchange_bundle(self):
        path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        early, change = bundle["output"]
        self.assertEqual([early["w"][i] for i in [1, 3]], [0, 0])
        self.assertEqual(change["w"][1], 0)
        self.assertNotEqual(change["later"][1], 0)
        self.assertNotIn("g1-tail", bundle["versions"][1]["pages"])
        self.assertIn("g1-tail", bundle["versions"][2]["pages"])
        self.assertEqual(sum(np.shape(page["weights"])[0] for page in bundle["weight_pages"] if page["group"] == "g0"), np.shape(bundle["x"])[1])

    def test_exchange_relationships(self):
        path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        pages = {p["id"]: p for p in bundle["weight_pages"]}
        start, middle, end = bundle["versions"]
        self.assertIn("g1-lo", start["pages"])
        self.assertNotIn("g1-tail", middle["pages"])
        self.assertIn("g1-tail", end["pages"])
        interval = bundle["input_parts"][1]["range"]
        self.assertEqual(np.shape(pages["g1-tail"]["weights"]), (interval[1] - interval[0], 2))
        self.assertTrue(any(s["kind"] == "diagnostics" for s in bundle["subscriptions"]))
