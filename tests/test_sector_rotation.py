import unittest
from unittest.mock import patch

import pandas as pd

import sector_rotation as sr


class CompletePricesTests(unittest.TestCase):
    def setUp(self):
        self.prices = pd.DataFrame(
            {"SPY": range(100, 170), "XOP": range(200, 270)},
            index=pd.date_range("2026-01-01", periods=70),
            dtype=float,
        )

    @patch("sector_rotation.fetch_prices")
    def test_complete_batch_needs_no_retry(self, fetch):
        fetch.return_value = self.prices
        result = sr.fetch_complete_prices(["SPY", "XOP"], 63)
        pd.testing.assert_frame_equal(result, self.prices)
        fetch.assert_called_once_with(["SPY", "XOP"])

    @patch("sector_rotation.fetch_prices")
    def test_missing_ticker_retried(self, fetch):
        partial = self.prices.copy()
        partial["XOP"] = float("nan")
        fetch.side_effect = [partial, self.prices[["XOP"]]]
        result = sr.fetch_complete_prices(["SPY", "XOP"], 63)
        self.assertTrue(sr.has_required_prices(result, "XOP", 63))
        self.assertEqual(fetch.call_args.args[0], ["XOP"])

    @patch("sector_rotation.fetch_prices")
    def test_missing_benchmark_rejected(self, fetch):
        fetch.side_effect = [self.prices[["XOP"]], pd.DataFrame()]
        with self.assertRaisesRegex(RuntimeError, "SPY"):
            sr.fetch_complete_prices(["SPY", "XOP"], 63)

    @patch("sector_rotation.fetch_prices")
    def test_failed_retry_rejected(self, fetch):
        partial = self.prices.copy()
        partial["XOP"] = float("nan")
        fetch.side_effect = [partial, RuntimeError("locked")]
        with self.assertRaisesRegex(RuntimeError, "XOP"):
            sr.fetch_complete_prices(["SPY", "XOP"], 63)

    def test_invalid_endpoints(self):
        for value in [float("nan"), float("inf"), 0, -1]:
            with self.subTest(value=value):
                prices = self.prices.copy()
                prices.iloc[-1, 1] = value
                self.assertFalse(sr.has_required_prices(prices, "XOP", 63))
        self.assertFalse(sr.has_required_prices(self.prices.iloc[:63], "XOP", 63))


if __name__ == "__main__":
    unittest.main()
