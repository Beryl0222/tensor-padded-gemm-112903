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
        self.assertNotIn("g1", bundle["versions"][1]["page_ids"])
        self.assertIn("g1", bundle["versions"][2]["page_ids"])
        self.assertEqual(np.shape(bundle["hidden"][0]["W"])[0], np.shape(bundle["x"])[1])
