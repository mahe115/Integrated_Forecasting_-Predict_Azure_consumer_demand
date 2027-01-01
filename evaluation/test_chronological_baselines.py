import unittest
from chronological_baselines import evaluate, metrics, ROOT

class BaselineTests(unittest.TestCase):
    def test_metrics(self):
        scores = metrics([10,20], [8,22])
        self.assertEqual(scores["rmse"],2)
        self.assertEqual(scores["mae"],2)
        self.assertAlmostEqual(scores["mape_percent"],15)
        self.assertIsNone(metrics([0],[1])["mape_percent"])

    def test_real_csv(self):
        result = evaluate(ROOT / "data/raw/azure_usage.csv")
        self.assertEqual(len(result["series"]),12)
        self.assertEqual(len(result["predictions"]),216)
        self.assertTrue(all(s["train_end"] < s["test_start"] for s in result["series"]))
        self.assertTrue(all(s["train_days"]==72 and s["test_days"]==18 for s in result["series"]))

    def test_no_same_day_target(self):
        rows = evaluate(ROOT / "data/raw/azure_usage.csv")["predictions"]
        r = [x for x in rows if x["region"]=="East US" and x["metric"]=="usage_cpu"]
        for previous, current in zip(r,r[1:]):
            self.assertEqual(current["previous_day"],previous["actual"])

if __name__ == "__main__":
    unittest.main()
