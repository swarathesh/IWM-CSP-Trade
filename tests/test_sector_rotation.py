import json
import math
import re
import statistics
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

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
    def test_blank_last_row_recovered_by_date_and_symbol(self, fetch):
        partial = self.prices.copy()
        partial.iloc[-1] = float("nan")
        fetch.side_effect = [partial, self.prices.iloc[-1:, ::-1]]
        result = sr.fetch_complete_prices(["SPY", "XOP"], 63)
        pd.testing.assert_frame_equal(result, self.prices)
        self.assertEqual(fetch.call_args_list, [
            call(["SPY", "XOP"]), call(["SPY", "XOP"], period="1d")
        ])

    @patch("sector_rotation.fetch_prices")
    def test_single_day_retry_keeps_existing_quote(self, fetch):
        partial = self.prices.copy()
        partial.iloc[-1, 1] = float("nan")
        latest = self.prices.tail(1).copy()
        latest.iloc[0, 0] = 999.0
        fetch.side_effect = [partial, latest]
        result = sr.fetch_complete_prices(["SPY", "XOP"], 63)
        pd.testing.assert_frame_equal(result, self.prices)
        fetch.assert_called_with(["XOP"], period="1d")

    @patch("sector_rotation.fetch_prices")
    def test_wrong_session_and_bad_closes_cannot_pass_validation(self, fetch):
        partial = self.prices.copy()
        partial.iloc[-1, 0] = float("nan")
        latest = self.prices[["SPY"]].tail(1)
        for retry in (latest.shift(-1, freq="D"), latest.shift(1, freq="D"),
                      latest * 0, -latest, latest * float("inf"),
                      pd.DataFrame(), RuntimeError("provider unavailable")):
            with self.subTest(retry=repr(retry)):
                fetch.side_effect = [partial, retry, pd.DataFrame()]
                with self.assertRaisesRegex(RuntimeError, "SPY"):
                    sr.fetch_complete_prices(["SPY", "XOP"], 63)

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


class SectorCoverageTests(unittest.TestCase):
    def test_python_and_pine_track_the_same_sectors(self):
        pine = (Path(__file__).resolve().parents[1] / "sectorRotation.pine").read_text()
        symbols = [ticker for ticker, _ in sr.ETFS]
        self.assertEqual(len(set(symbols)), len(symbols))
        self.assertNotIn(sr.BENCHMARK, symbols)
        self.assertLessEqual(len(symbols) + 1, 40)  # Include SPY.
        self.assertEqual(re.findall(r'getData\("([^"]+)"\)', pine), symbols)
        self.assertEqual(re.findall(r'\bl\d+ = "([^"]+)"', pine), symbols)
        self.assertEqual(re.findall(r'\bs\d+ = "([^"]+)"', pine), [s for _, s in sr.ETFS])
        self.assertIn(f"maxItems = {len(symbols)}\n", pine)
        alerts = next(line for line in pine.splitlines() if line.startswith("anyRSHigh ="))
        self.assertEqual(re.findall(r"rh\d+", alerts), [f"rh{i:02d}" for i in range(1, len(symbols) + 1)])

    def test_new_universe_rebuilds_once_then_reuses_counts(self):
        history = pd.DataFrame(
            {"leader_etf": ["KRE", "XRT", "KRE"]}, index=pd.bdate_range("2026-04-01", periods=3)
        )
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "state.json")
            sr._save_ml_state(path, {
                "version": sr.MODEL_VERSION,
                "universe": ["IWM", "SMH"],
                "transition_counts": {"IWM": {"SMH": 80}},
                "last_observed_date": "2026-04-03",
            })
            first = sr._estimate_next_sector(history, path)
            self.assertEqual(first["total_samples"], 2)
            self.assertEqual(first["predicted_next"]["etf"], "XRT")
            second = sr._estimate_next_sector(history, path)
            self.assertEqual(second["new_samples"], 0)
            self.assertEqual(second["total_samples"], 2)


class HistoricalVolatilityTests(unittest.TestCase):
    def test_rank_matches_independent_rolling_calculation(self):
        moves = [0.015 * math.sin(i / 13) + 0.004 * math.cos(i) for i in range(271)]
        closes = [100.0]
        for move in moves:
            closes.append(closes[-1] * math.exp(move))
        vols = [statistics.stdev(moves[i:i + 20]) for i in range(252)]
        expected = 100 * (vols[-1] - min(vols)) / (max(vols) - min(vols))
        # This older shock is outside the last 252 volatility observations.
        prices = pd.DataFrame({"IWM": [1.0] + closes})
        self.assertEqual(sr.compute_hv_rank(prices)["IWM"], round(expected, 1))

    def test_flat_short_and_incomplete_histories(self):
        prices = pd.DataFrame({"IWM": [100.0] * 80, "SPY": [200.0] * 80})
        self.assertTrue(pd.isna(sr.compute_hv_rank(prices.iloc[:49])["IWM"]))
        self.assertEqual(sr.compute_hv_rank(prices.iloc[:50])["IWM"], 50.0)
        for bad in (0, -1, float("nan"), float("inf")):
            with self.subTest(bad=bad):
                prices.iloc[-2, 0] = bad
                ranks = sr.compute_hv_rank(prices)
                self.assertTrue(pd.isna(ranks["IWM"]))
                self.assertEqual(ranks["SPY"], 50.0)

    @patch("sector_rotation._estimate_next_sector")
    @patch("sector_rotation.yf.Ticker")
    @patch("sector_rotation.yf.download")
    def test_dashboard_reuses_batch_and_exports_historical_rank(self, download, ticker, predict):
        dates = pd.bdate_range("2025-01-01", periods=320)
        prices = pd.DataFrame({"SPY": 200.0, "IWM": 100.0, "XOP": 80.0}, index=dates)
        prices.iloc[-1, 1] = 130.0
        prices.iloc[-3, 2] = float("nan")
        download.return_value = pd.concat({"Close": prices}, axis=1)
        predict.return_value = {}
        with patch.object(sr, "ETFS", [("IWM", "Small Cap"), ("XOP", "Oil")]):
            frame, spy, _, prediction = sr.build_dashboard()
        download.assert_called_once_with(
            ["SPY", "IWM", "XOP"], period="2y", auto_adjust=True, progress=False
        )
        ticker.assert_not_called()
        self.assertEqual(len(predict.call_args.args[0]), 252 - sr.ML_LOOKBACK)
        payload = sr._build_payload(frame, spy, prediction)
        json.dumps(payload, allow_nan=False)
        rows = {row["etf"]: row for row in payload["sectors"]}
        self.assertEqual(rows["IWM"]["hv_rank"], 100.0)
        self.assertEqual(rows["IWM"]["perf_1y"], 30.0)
        self.assertIsNone(rows["XOP"]["hv_rank"])
        self.assertNotIn("iv_rank", rows["IWM"])


if __name__ == "__main__":
    unittest.main()
