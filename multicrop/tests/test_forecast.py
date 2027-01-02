import unittest
from multicrop.forecast import load_data,estimate,backtest
class TestForecast(unittest.TestCase):
    def test_four_crops(self): self.assertEqual(set(load_data()),{"apple","pear","grape","onion"})
    def test_rows(self): self.assertTrue(all(len(x)==10 for x in load_data().values()))
    def test_units(self): self.assertAlmostEqual(load_data()["pear"][-1][1],178/9*100)
    def test_separate_crops(self): self.assertEqual(len({estimate(c,1000)["estimated_yield_kg"] for c in load_data()}),4)
    def test_area_scaling(self):
        for c in load_data():
            self.assertAlmostEqual(estimate(c,2000)["estimated_yield_kg"],2*estimate(c,1000)["estimated_yield_kg"],delta=.02)
    def test_unknown(self): self.assertRaises(ValueError,estimate,"banana",1000)
    def test_invalid_sizes(self):
        for v in [0,-1,float("nan"),float("inf"),"10",True,10000001]:
            with self.subTest(v=v): self.assertRaises(ValueError,estimate,"pear",v)
    def test_backtest_years(self):
        for rows in load_data().values(): self.assertEqual([v["year"] for v in backtest(rows)["predictions"]],list(range(2020,2025)))
    def test_no_future_leakage(self):
        rows=load_data()["pear"];changed=rows[:-1]+[(2024,1e7)]
        self.assertEqual(backtest(rows)["predictions"][-1]["moving_average"],backtest(changed)["predictions"][-1]["moving_average"])
        self.assertEqual(backtest(rows)["predictions"][-1]["selected_estimate"],backtest(changed)["predictions"][-1]["selected_estimate"])
    def test_warning_and_bounds(self):
        for c in load_data():
            p=estimate(c,1000); self.assertLessEqual(p["reference_low_kg"],p["estimated_yield_kg"]);self.assertGreaterEqual(p["reference_high_kg"],p["estimated_yield_kg"]);self.assertEqual(p["scope"],"national_reference_only")
if __name__=="__main__": unittest.main()
