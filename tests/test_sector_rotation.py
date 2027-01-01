import json
import math
import re
import shutil
import statistics
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

import numpy as np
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


@patch.object(sr, "ETFS", [("KRE", "Banks"), ("XRT", "Retail")])
class LeaderEvaluationTests(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2025-01-02", periods=320)
        self.prices = pd.DataFrame({"KRE": 100.0, "XRT": 100.0}, index=dates)

    def test_rolls_off_the_old_denominator_before_replaying(self):
        # KRE leads today only because its old low falls out tomorrow.
        history = self.prices.tail(64).to_numpy(copy=True)
        history[0, 0] = 50
        history[1, 0] = 110
        votes = sr._replay_next_leader(history)
        self.assertEqual(votes.tolist(), [1, 62])

    def test_joint_moves_preserve_correlation_and_skip_missing_days(self):
        history = self.prices.tail(64).to_numpy(copy=True)
        history[10] *= 1.5
        history[30, 0] = float("nan")
        history[-1, 1] = 101
        self.assertEqual(sr._replay_next_leader(history).tolist(), [0, 61])
        history[4:40, 0] = float("nan")
        self.assertIsNone(sr._replay_next_leader(history))

    def test_target_shock_cannot_change_its_own_forecast(self):
        # The only scored day changes winner. The forecasts must still assign
        # all mass to KRE, for a full multiclass Brier loss of two.
        prices = self.prices.tail(66).copy()
        prices.iloc[-1, 1] = 300.0
        result = sr.evaluate_leaders(prices)
        self.assertEqual(result["samples"], 1)
        self.assertEqual(result["rotations"], 1)
        for scores in result["methods"].values():
            self.assertEqual(scores["hits"], 0)
            self.assertEqual(scores["brier"], 2.0)

    def test_common_evaluation_dates_and_no_saved_state(self):
        self.prices.iloc[-1, 1] = float("nan")
        with patch.object(sr, "_load_ml_state", side_effect=AssertionError):
            result = sr.evaluate_leaders(self.prices)
        self.assertEqual(result["samples"], 125)
        self.assertEqual(result["last"], self.prices.index[-2].date().isoformat())
        for scores in result["methods"].values():
            self.assertEqual(scores["hits"], 125)
            self.assertEqual(scores["brier"], 0.0)
        self.assertEqual(sr.evaluate_leaders(self.prices[["KRE"]]), {"samples": 0})
        with self.assertRaises(ValueError):
            sr.evaluate_leaders(self.prices.iloc[::-1])

    def test_markov_uses_conditional_counts_and_unseen_leader_fallback(self):
        winner, probs = sr._markov_forecast([1, 0, 1, 0, 0, 1], 2)
        self.assertEqual((winner, probs.tolist()), (0, [1.0, 0.0]))
        winner, probs = sr._markov_forecast([0, 0, 0, 1], 2)
        self.assertEqual((winner, probs.tolist()), (0, [2/3, 1/3]))

    def test_closed_session_cutoff_observes_new_york_daylight_time(self):
        for day, hour in (("2026-01-15", 21), ("2026-07-15", 20)):
            prices = pd.DataFrame({"KRE": [100, 101]}, index=pd.bdate_range(end=day, periods=2))
            cutoff = pd.Timestamp(f"{day} {hour}:15:00", tz="UTC")
            self.assertEqual(len(sr._closed_sessions(prices, cutoff - pd.Timedelta(minutes=1))), 1)
            self.assertEqual(len(sr._closed_sessions(prices, cutoff)), 2)

    @patch("sector_rotation.evaluate_leaders")
    def test_promotion_requires_support_and_comparable_accuracy(self, evaluate):
        for samples, hits, loss, expected in (
            (62, 50, 0.15, False), (63, 49, 0.15, False),
            (63, 51, 0.25, False), (63, 50, 0.15, True),
        ):
            with self.subTest(samples=samples, hits=hits, loss=loss):
                evaluate.return_value = {"samples": samples, "methods": {
                    "replay": {"hits": hits, "brier": loss},
                    "markov": {"hits": 45, "brier": 0.30},
                    "repeat": {"hits": 47, "brier": 0.28},
                    "unchanged_prices": {"hits": 50, "brier": 0.25},
                }}
                pick = {"model": sr.MODEL_VERSION, "predicted_next": {"etf": "XRT"}}
                saved = sr._select_forecast(pick, self.prices, {"XRT": 2})
                self.assertEqual(pick["model"] == sr.REPLAY_MODEL, expected)
                self.assertEqual(saved["published"], "replay" if expected else "markov")
                self.assertEqual(saved["markov"]["pick"], "XRT")
                self.assertEqual(saved["replay"]["pick"], "KRE")
                if expected:
                    self.assertEqual(pick["scenario_count"], 63)
                    self.assertEqual(pick["predicted_next"]["scenario_wins"], 63)
                    self.assertEqual(pick["predicted_next"]["etf"], "KRE")

    def test_record_only_scores_saved_picks_once_on_immediate_next_session(self):
        prices = self.prices.copy()
        prices.iloc[-2, 1] = 110.0  # XRT wins the next session, KRE the one after.
        state = {"updated_at": "2026-01-01T23:00:00Z"}
        first = {"model": sr.REPLAY_MODEL, "current_leader": {"etf": "KRE"},
                 "as_of": str(prices.index[-3].date()), "predicted_next": {"etf": "XRT"}}
        sr._record_forecast(state, first, prices.iloc[:-2])
        self.assertEqual(first["forward"]["samples"], 0)
        # A rerun after upgrading must not backfill a legacy forecast.
        sr._record_forecast(state, first, prices.iloc[:-2], {"unchanged_prices": "XRT"})
        self.assertNotIn("benchmarks", state["pending_forecast"])
        self.assertEqual(first["forward"]["samples"], 0)
        later = {**first, "as_of": str(prices.index[-1].date())}
        sr._record_forecast(state, later, prices)
        sr._record_forecast(state, later, prices)
        self.assertEqual(later["forward"], {"samples": 1, "hits": 1, "repeat_hits": 0})
        self.assertEqual(later["forward_comparison"], {"samples": 0})
        self.assertEqual(state["forecast_results"][0]["target"], str(prices.index[-2].date()))

    def test_forward_scores_frozen_methods_across_model_switch_and_reruns(self):
        prices = self.prices.tail(66).copy()
        prices.iloc[0, 0], prices.iloc[1, 0] = 50, 110  # KRE falls behind on roll.
        prices.iloc[-1, 1] = 150  # XRT stays first despite a flat-price switch.
        state = {}

        def issue(n, current, counts, replay):
            prefix = prices.iloc[:n]
            date = str(prefix.index[-1].date())
            state["updated_at"] = date + "T22:00:00Z"
            forecast = {"as_of": date, "model": sr.MODEL_VERSION,
                        "current_leader": {"etf": current},
                        "predicted_next": {"etf": max(counts, key=counts.get)}}
            with patch.object(sr, "_use_replay", return_value=replay):
                saved = sr._select_forecast(forecast, prefix, counts)
            sr._record_forecast(state, forecast, prefix, saved)
            return forecast["forward_comparison"]

        counts = {"KRE": 3, "XRT": 1}
        self.assertEqual(issue(64, "KRE", counts, True), {"samples": 0})
        counts["XRT"] = 99
        issue(64, "KRE", counts, False)  # Same origin, different model.
        first = issue(65, "XRT", {"XRT": 1, "KRE": 1}, False)
        self.assertEqual(first["methods"]["markov"]["brier"], 1.125)
        self.assertEqual(first["methods"]["published"]["brier"], round(2 / 63**2, 6))
        state = json.loads(json.dumps(state, sort_keys=True))  # Preserve tie picks.
        comparison = issue(66, "XRT", counts, True)
        self.assertEqual(issue(66, "XRT", counts, True), comparison)
        self.assertEqual(comparison["samples"], 2)
        self.assertEqual(comparison["rotations"], 1)
        self.assertEqual(comparison["first"], str(prices.index[-2].date()))
        self.assertEqual(comparison["last"], str(prices.index[-1].date()))
        methods = comparison["methods"]
        self.assertEqual(methods["published"], {
            "hits": 2, "correct_rotations": 1, "false_rotations": 0,
            "brier": round((2 / 63**2 + 0.5) / 2, 6),
        })
        self.assertEqual(methods["unchanged_prices"], {
            "hits": 1, "correct_rotations": 1, "false_rotations": 1, "brier": 1.0,
        })
        self.assertEqual(methods["repeat"]["hits"], 1)
        self.assertEqual(methods["replay"]["hits"], 1)
        self.assertEqual(methods["markov"]["hits"], 1)
        del state["forecast_results"][0]["benchmarks"]["markov"]
        self.assertEqual(issue(66, "XRT", counts, True)["samples"], 1)

    def test_brier_includes_fourth_place_and_uses_exact_scenario_counts(self):
        symbols = ["KRE", "XRT", "XME", "IYT"]
        prices = self.prices.tail(64).assign(XME=100.0, IYT=100.0)
        forecast = {"predicted_next": {"etf": "KRE"}}
        with (
            patch.object(sr, "ETFS", [(t, t) for t in symbols]),
            patch.object(sr, "_use_replay", return_value=True),
            patch.object(sr, "_replay_next_leader", return_value=np.array([30, 20, 10, 3])),
        ):
            saved = sr._select_forecast(forecast, prices, dict.fromkeys(symbols, 1))
            self.assertEqual(len(forecast["top_predictions"]), 3)
            result = {"current": "KRE", "pick": "KRE", "actual": "IYT",
                      "target": "2026-05-01", "benchmarks": saved}
            scores = sr._forward_comparison([result])["methods"]
            self.assertEqual(scores["markov"]["brier"], 0.75)
            self.assertEqual(scores["published"]["brier"], round(5000 / 63**2, 6))

    def test_no_forward_score_for_an_incomplete_target(self):
        prices = self.prices.copy()
        prices.iloc[-2, 0] = float("nan")
        state = {"updated_at": "2026-01-01T23:00:00Z",
                 "pending_forecast": {"as_of": str(prices.index[-3].date()),
                                      "issued_at": "2026-01-01T23:00:00Z"}}
        prediction = {"as_of": str(prices.index[-1].date()), "model": sr.REPLAY_MODEL,
                      "current_leader": {"etf": "KRE"}, "predicted_next": {"etf": "KRE"}}
        sr._record_forecast(state, prediction, prices)
        self.assertEqual(prediction["forward"]["samples"], 0)

    def test_stale_feed_or_intraday_pick_does_not_inflate_forward_record(self):
        target = self.prices.index[-1].date()
        state = {"updated_at": f"{target}T22:00:00Z",
                 "pending_forecast": {"as_of": str(self.prices.index[-2].date()),
                                      "issued_at": f"{target}T16:00:00Z"}}
        prediction = {"as_of": str(target), "model": sr.REPLAY_MODEL,
                      "current_leader": {"etf": "KRE"}, "predicted_next": {"etf": "KRE"}}
        sr._record_forecast(state, prediction, self.prices)
        self.assertEqual(prediction["forward"]["samples"], 0)

    def test_older_snapshot_preserves_model_and_pending_pick(self):
        history = pd.DataFrame({"leader_etf": ["KRE", "KRE", "XRT"]},
                               index=self.prices.index[-3:])
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.json")
            sr._estimate_next_sector(history, path, prices=self.prices)
            state = sr._load_ml_state(path)
            self.assertIn("pending_forecast", state)
            with self.assertRaisesRegex(RuntimeError, "older"):
                sr._estimate_next_sector(history.iloc[:-1], path, prices=self.prices.iloc[:-1])
            self.assertEqual(sr._load_ml_state(path), state)


class ForecastDisplayTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("google-chrome"), "Requires Google Chrome")
    def test_published_comparison_uses_its_own_sample_and_highlight(self):
        # Exercise only the dashboard renderer, without loading remote scripts or prices.
        html = (Path(__file__).resolve().parents[1] / "index.html").read_text()
        renderer = html[html.index("function renderSectorPrediction"):html.index("// Boot")]
        row = {"hits": 2, "correct_rotations": 1, "false_rotations": 0, "brier": 0.1234}
        scores = {"samples": 3, "first": "2026-08-03", "last": "2026-08-05", "rotations": 1,
                  "methods": dict.fromkeys(["replay", "markov", "unchanged_prices", "repeat"], row)}
        prediction = {
            "status": "ok", "current_leader": {"etf": "KRE"},
            "predicted_next": {"etf": "XRT", "sector": "Retail"},
            "evaluation": {**scores, "samples": 10},
            "forward": {"samples": 4, "hits": 3, "repeat_hits": 2},
            "forward_comparison": {**scores, "methods": {**scores["methods"], "published": row}},
        }
        with tempfile.TemporaryDirectory() as folder:
            page = Path(folder) / "forecast.html"
            page.write_text('<meta charset="utf-8"><div id="srPredictionWrap"></div>'
                            f'<script>{renderer}\nrenderSectorPrediction({json.dumps(prediction)});'
                            'document.currentScript.remove()</script>')
            output = subprocess.run([
                "google-chrome", "--headless", "--disable-background-networking",
                f"--user-data-dir={folder}/profile", "--dump-dom", page.as_uri(),
            ], capture_output=True, text=True, check=True, timeout=30).stdout
        self.assertIn("2/10 · 20.0%", output)
        self.assertIn("3/4 correct", output)
        self.assertIn('class="sr-selected"><td>Published pick</td>', output)
        self.assertEqual(output.count("2/3 · 66.7%"), 5)
        self.assertIn("<td>0.123</td>", output)
        self.assertNotRegex(output, "undefined|NaN")


if __name__ == "__main__":
    unittest.main()
