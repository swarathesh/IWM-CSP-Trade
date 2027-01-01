#!/usr/bin/env python3
"""
Sector Rotation Dashboard
Mirrors the TradingView Pine Script — ranks 32 sector ETFs by 3-month
performance vs SPY and flags relative-strength new highs.
Last triggered: 2026-05-06
"""

import argparse
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

# ── ETF universe ──────────────────────────────────────────────────────────
ETFS = [
    ("SMH",  "Semis"),
    ("XSD",  "Semis EW"),
    ("SOXX", "Semis Broad"),
    ("XLK",  "Technology"),
    ("IGV",  "Software"),
    ("XBI",  "Biotech"),
    ("XLE",  "Energy"),
    ("XOP",  "Oil & Gas E&P"),
    ("XLI",  "Industrials"),
    ("XAR",  "Aero & Defense"),
    ("XLF",  "Financials"),
    ("XLV",  "Healthcare"),
    ("XLY",  "Cons Disc"),
    ("XLP",  "Cons Staples"),
    ("XLU",  "Utilities"),
    ("XLC",  "Comm Svcs"),
    ("XLB",  "Materials"),
    ("XLRE", "Real Estate"),
    ("URA",  "Uranium/Nuclear"),
    ("GDX",  "Gold Miners"),
    ("IWM",  "Small Cap"),
    ("TAN",  "Solar"),
    ("AIQ",  "AI Theme"),
    ("UFO",  "Space Theme"),
    ("MARS", "Space Theme"),
    ("WCLD", "Cloud"),
    ("BUG",  "Cybersecurity"),
    ("ITB",  "Homebuilders"),
    ("KRE",  "Regional Banks"),
    ("XRT",  "Retail"),
    ("XME",  "Metals & Mining"),
    ("IYT",  "Transportation"),
]

BENCHMARK = "SPY"
MODEL_STATE_PATH = "sector_rotation_model_state.json"
MODEL_VERSION = "markov-v1"
ETF_TO_SECTOR = {ticker: sector for ticker, sector in ETFS}


def fetch_prices(tickers: list[str], period: str = "2y") -> pd.DataFrame:
    """Get enough adjusted closes for 252 rolling 20-session volatility values."""
    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False)
    if raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})
    return prices


def has_required_prices(prices: pd.DataFrame, ticker: str, lookback: int) -> bool:
    """Require valid prices at both ends of the ranking window."""
    if ticker not in prices.columns or len(prices) <= lookback:
        return False
    try:
        endpoints = (prices[ticker].iloc[-1], prices[ticker].iloc[-(lookback + 1)])
        return all(pd.notna(value) and math.isfinite(float(value)) and value > 0
                   for value in endpoints)
    except (TypeError, ValueError):
        return False


def _retry_missing_closes(prices: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Recover a blank final close without changing the trading calendar."""
    if prices.empty:
        return prices
    date = prices.index[-1]
    missing = [
        t for t in tickers
        if t in prices and pd.isna(prices.at[date, t]) and prices[t].notna().any()
    ]
    if not missing:
        return prices

    # Yahoo can return a dated row with volume but blank closes in multi-day
    # history. Its one-day response can already have the same session's close.
    try:
        latest = fetch_prices(missing, period="1d")
    except Exception as exc:
        print(f"  Single-day close retry failed: {exc}")
        return prices
    if date not in latest.index or not latest.index.is_unique:
        return prices

    recovered = pd.to_numeric(latest.loc[date].reindex(missing), errors="coerce")
    recovered = recovered[(recovered > 0) & np.isfinite(recovered)]
    if recovered.empty:
        return prices
    print(f"  Recovered {len(recovered)} same-session closes for {date}.")
    result = prices.copy()
    result.loc[date, recovered.index] = recovered
    return result


def fetch_complete_prices(tickers: list[str], lookback: int) -> pd.DataFrame:
    """Retry incomplete symbols individually; never publish partial rankings."""
    try:
        prices = fetch_prices(tickers)
    except Exception as exc:
        print(f"  Batch download failed: {exc}")
        prices = pd.DataFrame()
    prices = _retry_missing_closes(prices, tickers)
    for ticker in tickers:
        if has_required_prices(prices, ticker, lookback):
            continue
        print(f"  Retrying incomplete prices for {ticker}")
        try:
            retry = fetch_prices([ticker])
            if ticker in retry.columns:
                # Preserve the combined trading calendar when aligning retries.
                prices = prices.drop(columns=[ticker], errors="ignore").join(
                    retry[[ticker]], how="outer"
                ).sort_index()
        except Exception as exc:
            print(f"  Retry failed for {ticker}: {exc}")
    missing = [ticker for ticker in tickers
               if not has_required_prices(prices, ticker, lookback)]
    if missing:
        print(f"  Received {len(prices)} rows for {len(prices.columns)} symbols, "
              f"need valid closes {lookback} sessions apart.")
        if not prices.empty:
            print(f"  Latest row: {prices.index[-1]}, "
                  f"{prices.iloc[-1].count()} non-missing closes.")
        raise RuntimeError("Incomplete ranking prices; keeping previous snapshot: "
                           + ", ".join(missing))
    return prices


def compute_performance(prices: pd.DataFrame, lookback: int) -> pd.Series:
    """Percentage change over `lookback` trading days for each column."""
    if len(prices) < lookback + 1:
        return pd.Series(dtype=float)
    current = prices.iloc[-1]
    past = prices.iloc[-(lookback + 1)]
    perf = (current - past) / past * 100
    return perf


def compute_rsi(prices: pd.DataFrame, period: int = 14) -> pd.Series:
    """RSI (14-day) using Wilder's smoothing (EMA with alpha=1/period)."""
    results = {}
    for col in prices.columns:
        delta = prices[col].diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)
        # Wilder's smoothing: EMA with alpha = 1/period
        avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        val = rsi.iloc[-1]
        results[col] = round(val, 1) if not pd.isna(val) else float("nan")
    return pd.Series(results)


def compute_atr_pct(prices: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR as % of price (using close-to-close as proxy for true range)."""
    results = {}
    for col in prices.columns:
        series = prices[col].dropna()
        if len(series) < period + 1:
            results[col] = float("nan")
            continue
        tr = series.diff().abs()
        atr = tr.rolling(period, min_periods=period).mean().iloc[-1]
        current = series.iloc[-1]
        results[col] = round((atr / current) * 100, 2) if current > 0 else float("nan")
    return pd.Series(results)


def compute_hv_rank(prices: pd.DataFrame) -> pd.Series:
    """Rank 20-session historical volatility within its last 252 observations.

    Use adjusted closes only. An incomplete latest window must not silently
    substitute an older value. Annualization cancels in the range calculation.
    """
    window = 20
    year = LOOKBACKS["1Y"]
    if prices.empty:
        return pd.Series(index=prices.columns, dtype=float)

    closes = prices.tail(year + window)
    valid = closes.where((closes > 0) & np.isfinite(closes))
    returns = np.log(valid).diff()
    hv = returns.rolling(window).std().tail(year)
    low, high = hv.min(), hv.max()
    spread = high - low
    # Preserve the neutral midpoint for flat ranges, including rounding noise.
    flat = spread.abs() < 1e-12
    rank = 100 * (hv.iloc[-1] - low) / spread.mask(flat)
    rank = rank.mask(flat, 50.0)
    return rank.where((hv.count() >= 30) & hv.iloc[-1].notna()).round(1)


def compute_rs_new_high(
    prices: pd.DataFrame,
    benchmark_col: str,
    rs_base_len: int,
    rs_new_high_len: int,
) -> dict[str, bool]:
    """
    For each ETF column, compute the RS line (ETF / SPY), then check
    whether today's RS value is within 0.5% of the 52-bar high.
    This ensures only genuinely fresh breakouts are flagged.
    """
    spy = prices[benchmark_col]
    results = {}
    for col in prices.columns:
        if col == benchmark_col:
            continue
        rs_line = prices[col] / spy
        rs_line = rs_line.dropna()
        if len(rs_line) < rs_base_len:
            results[col] = False
            continue
        rs_base_high = rs_line.iloc[-rs_base_len:].max()
        rs_today = rs_line.iloc[-1]
        # Flag if today's RS is within 0.5% of the 52-bar high
        results[col] = rs_today >= rs_base_high * 0.995
    return results


LOOKBACKS = {
    "1D": 1,
    "1M": 21,
    "3M": 63,
    "6M": 126,
    "1Y": 252,
}

ML_LOOKBACK = LOOKBACKS["3M"]



# A forecast is about tomorrow's 63-session ranking, not tomorrow's return.
REPLAY_WINDOW = 63
MIN_SCENARIOS = 42
TEST_SESSIONS = 126


def _replay_next_leader(history: np.ndarray):
    """Count winners after replaying past *joint* daily ETF moves.

    The last row is the forecast origin. Next session's denominator is
    already known: the close 62 sessions before the origin. SPY subtracts
    the same return from every ETF, so it cannot change the winner.
    """
    if len(history) <= max(ML_LOOKBACK, REPLAY_WINDOW) or not history.shape[1]:
        return None
    if not np.isfinite(history[[-1, -ML_LOOKBACK, -ML_LOOKBACK - 1]]).all():
        return None
    recent = history[-REPLAY_WINDOW - 1:]
    moves = recent[1:] / recent[:-1]
    # Keep the same dates across ETFs, never combine unrelated shocks.
    moves = moves[np.isfinite(moves).all(axis=1)]
    if len(moves) < MIN_SCENARIOS:
        return None
    base = history[-1] / history[-ML_LOOKBACK]
    winners = (base * moves).argmax(axis=1)
    return np.bincount(winners, minlength=history.shape[1])


def _markov_forecast(leaders: np.ndarray, size: int):
    """Replay the original transition model without reading live state."""
    counts = {}
    global_counts = {}
    for src, dst in zip(leaders[:-1], leaders[1:]):
        if src < 0 or dst < 0:
            continue
        global_counts[dst] = global_counts.get(dst, 0) + 1
        if src == leaders[-1]:
            counts[dst] = counts.get(dst, 0) + 1
    row = counts or global_counts
    if not row:
        return None
    probs = np.zeros(size)
    for dst, count in row.items():
        probs[dst] = count / sum(row.values())
    # Stable tie break matches insertion order of the original dictionary.
    return max(row, key=row.get), probs


def _forecast_inputs(prices: pd.DataFrame):
    symbols = [t for t, _ in ETFS]
    values = prices.reindex(columns=symbols).to_numpy(dtype=float, copy=True)
    values[~np.isfinite(values) | (values <= 0)] = np.nan
    return symbols, values


def _summarize_forecasts(rows: list, one_hot: np.ndarray) -> dict:
    """Score complete (target date, current, actual, forecasts) rows together."""
    if not rows:
        return {"samples": 0}
    rotations = 0
    metrics = {}
    for _, current, actual, predictions in rows:
        rotations += int(current != actual)
        for name, (pick, probabilities) in predictions.items():
            score = metrics.setdefault(name, {
                "hits": 0, "brier": 0.0, "correct_rotations": 0, "false_rotations": 0,
            })
            score["hits"] += int(pick == actual)
            score["brier"] += float(np.sum((probabilities - one_hot[actual]) ** 2))
            score["correct_rotations"] += int(pick != current and pick == actual)
            score["false_rotations"] += int(pick != current and actual == current)

    for score in metrics.values():
        score["brier"] = round(score["brier"] / len(rows), 6)
    return {
        "samples": len(rows), "first": rows[0][0], "last": rows[-1][0],
        "rotations": rotations, "methods": metrics,
    }


def evaluate_leaders(prices: pd.DataFrame) -> dict:
    """Score rolling one-session forecasts on identical dates for all methods.

    Use each prefix independently. Never seed a backtest from the saved state,
    which contains transitions from the end of the evaluation period.
    """
    symbols, values = _forecast_inputs(prices)
    first = ML_LOOKBACK
    if not symbols or len(values) < first + 3:
        return {"samples": 0}
    if not prices.index.is_unique or not prices.index.is_monotonic_increasing:
        raise ValueError("Forecast dates must be unique and increasing")
    ratios = values[first:] / values[:-first]
    leaders = np.full(len(values), -1, dtype=int)
    valid = np.isfinite(ratios).any(axis=1)
    leaders[first:][valid] = np.nanargmax(ratios[valid], axis=1)
    complete = np.isfinite(ratios).all(axis=1)
    one_hot = np.eye(len(symbols))
    rows = []

    for target in range(max(first + 2, len(values) - TEST_SESSIONS), len(values)):
        history = values[:target]
        votes = _replay_next_leader(history)
        if votes is None or not complete[target - first]:
            continue
        # As for a fresh dashboard run, allow one year of prices for Markov.
        start = max(first, target - LOOKBACKS["1Y"] + first)
        markov = _markov_forecast(leaders[start:target], len(symbols))
        if markov is None:
            continue
        current = leaders[target - 1]
        unchanged = (history[-1] / history[-first]).argmax()
        predictions = {
            "repeat": (current, one_hot[current]),
            "markov": markov,
            "unchanged_prices": (unchanged, one_hot[unchanged]),
            "replay": (votes.argmax(), votes / votes.sum()),
        }
        date = prices.index[target].date().isoformat()
        rows.append((date, current, leaders[target], predictions))
    return _summarize_forecasts(rows, one_hot)


def _build_leader_history(
    prices: pd.DataFrame,
    benchmark_col: str,
    perf_lookback: int,
) -> pd.DataFrame:
    """Build daily leader series based on relative performance vs benchmark."""
    etf_tickers = [t for t, _ in ETFS]
    needed = [benchmark_col] + etf_tickers
    available = [c for c in needed if c in prices.columns]
    if benchmark_col not in available:
        return pd.DataFrame(columns=["leader_etf", "leader_sector"])

    frame = prices[available].dropna(how="all")
    if len(frame) < perf_lookback + 2:
        return pd.DataFrame(columns=["leader_etf", "leader_sector"])

    perf = frame.pct_change(perf_lookback, fill_method=None) * 100
    spy_perf = perf[benchmark_col]
    rel = pd.DataFrame(index=perf.index)
    for ticker in etf_tickers:
        if ticker in perf.columns:
            rel[ticker] = perf[ticker] - spy_perf

    rel = rel.dropna(how="all")
    if rel.empty:
        return pd.DataFrame(columns=["leader_etf", "leader_sector"])

    leaders = rel.idxmax(axis=1).dropna()
    if leaders.empty:
        return pd.DataFrame(columns=["leader_etf", "leader_sector"])

    history = pd.DataFrame({
        "leader_etf": leaders,
        "leader_sector": leaders.map(lambda t: ETF_TO_SECTOR.get(t, t)),
    })
    return history


def _load_ml_state(path: str) -> dict:
    """Load persisted transition model state."""
    try:
        with open(path) as f:
            state = json.load(f)
    except FileNotFoundError:
        return {"version": MODEL_VERSION, "transition_counts": {}, "last_observed_date": None}
    except Exception:
        return {"version": MODEL_VERSION, "transition_counts": {}, "last_observed_date": None}

    if not isinstance(state, dict):
        return {"version": MODEL_VERSION, "transition_counts": {}, "last_observed_date": None}
    state.setdefault("version", MODEL_VERSION)
    state.setdefault("transition_counts", {})
    state.setdefault("last_observed_date", None)
    return state


def _save_ml_state(path: str, state: dict) -> None:
    """Persist transition model state."""
    with open(path, "w") as f:
        json.dump(state, f, indent=2)


REPLAY_MODEL = "joint-replay-v1"


def _closed_sessions(prices: pd.DataFrame, now=None) -> pd.DataFrame:
    """Keep intraday quotes on the dashboard, out of daily outcomes and training."""
    eastern = ZoneInfo("America/New_York")
    now = (now or datetime.now(timezone.utc)).astimezone(eastern)
    # Conservative on early-close days. Allow 15 minutes for delayed quotes.
    cutoff = now.date() if (now.hour, now.minute) >= (16, 15) else now.date() - timedelta(days=1)
    return prices.loc[prices.index.date <= cutoff]


def _use_replay(scores: dict) -> bool:
    if scores["samples"] < 63:
        return False
    methods = scores["methods"]
    replay = methods["replay"]
    for name in ("repeat", "markov", "unchanged_prices"):
        baseline = methods[name]
        if replay["hits"] < baseline["hits"] or replay["brier"] >= baseline["brier"]:
            return False
    return True


def _select_forecast(prediction: dict, prices: pd.DataFrame, transition_row: dict) -> dict | None:
    """Freeze both methods at the origin, even when replay stays in evaluation."""
    prediction["evaluation"] = evaluate_leaders(prices)
    symbols, values = _forecast_inputs(prices)
    votes = _replay_next_leader(values)
    if votes is None:
        return None
    # Retain exact counts, including ETFs outside the three displayed picks.
    # The Markov row will change as soon as we learn the next winner.
    use_replay = _use_replay(prediction["evaluation"])
    benchmarks = {
        "published": "replay" if use_replay else "markov",
        "unchanged_prices": symbols[(values[-1] / values[-ML_LOOKBACK]).argmax()],
        "markov": {"pick": prediction["predicted_next"]["etf"], "counts": dict(transition_row)},
        "replay": {
            "pick": symbols[votes.argmax()],
            "counts": {t: int(n) for t, n in zip(symbols, votes) if n},
        },
    }
    if not use_replay:
        return benchmarks
    total = int(votes.sum())
    top = [
        {
            "etf": symbols[i],
            "sector": ETF_TO_SECTOR.get(symbols[i], symbols[i]),
            "scenario_wins": int(votes[i]),
            "probability": round(100 * int(votes[i]) / total, 2),
        }
        for i in np.argsort(-votes, kind="stable")[:3] if votes[i] > 0
    ]
    prediction.update({
        "model": REPLAY_MODEL, "scenario_count": total,
        "predicted_next": top[0], "top_predictions": top,
    })
    return benchmarks


def _forward_comparison(results: list) -> dict:
    """Compare only methods saved together before the target session opened."""
    symbols = [t for t, _ in ETFS]
    one_hot = np.eye(len(symbols))
    rows = []
    for result in results:
        saved = result.get("benchmarks")
        # Keep legacy or incomplete records in the headline accuracy only.
        # Never reconstruct their probabilities from revised prices.
        if not saved or saved.get("unchanged_prices") not in symbols:
            continue
        selected = saved.get("published")
        if selected not in ("markov", "replay"):
            continue
        if saved.get(selected, {}).get("pick") != result["pick"]:
            continue
        current = symbols.index(result["current"])
        flat = symbols.index(saved["unchanged_prices"])
        predictions = {
            "repeat": (current, one_hot[current]),
            "unchanged_prices": (flat, one_hot[flat]),
        }
        for name in ("markov", "replay"):
            method = saved.get(name, {})
            weights = method.get("counts", {})
            if method.get("pick") not in weights or not weights.keys() <= set(symbols):
                break
            if any(type(n) is not int or n <= 0 for n in weights.values()):
                break
            counts = np.array([weights.get(t, 0) for t in symbols])
            predictions[name] = (symbols.index(method["pick"]), counts / counts.sum())
        else:
            predictions["published"] = predictions[selected]
            rows.append((result["target"], current, symbols.index(result["actual"]), predictions))
    return _summarize_forecasts(rows, one_hot)


def _record_forecast(state: dict, prediction: dict, prices: pd.DataFrame,
                     benchmarks: dict | None = None) -> None:
    """Score only a previously saved pick, against the immediately following row."""
    pending = state.get("pending_forecast")
    as_of = prediction["as_of"]
    results = state.setdefault("forecast_results", [])
    if pending and pending["as_of"] < as_of:
        dates = prices.index.strftime("%Y-%m-%d").tolist()
        if pending["as_of"] in dates:
            target = dates.index(pending["as_of"]) + 1
            _, values = _forecast_inputs(prices)
            start = target - ML_LOOKBACK
            # Avoid backfilling a "live" success if the feed was stale when
            # the pick was issued. Only score forecasts made before the open.
            issued = datetime.fromisoformat(pending["issued_at"]).astimezone(ZoneInfo("America/New_York"))
            before_open = (issued.date(), issued.hour, issued.minute) < (prices.index[target].date(), 9, 30)
            if before_open and start >= 0 and np.isfinite(values[[start, target]]).all():
                winner = int((values[target] / values[start]).argmax())
                results.append({
                    **pending, "target": dates[target], "actual": ETFS[winner][0]
                })
                del results[:-252]
    if not pending or pending["as_of"] < as_of:
        state["pending_forecast"] = {
            "as_of": as_of, "issued_at": state["updated_at"],
            "model": prediction["model"], "pick": prediction["predicted_next"]["etf"],
            "current": prediction["current_leader"]["etf"],
        }
        if benchmarks:
            state["pending_forecast"]["benchmarks"] = benchmarks
    prediction["forward"] = {
        "samples": len(results),
        "hits": sum(r["pick"] == r["actual"] for r in results),
        "repeat_hits": sum(r["current"] == r["actual"] for r in results),
    }
    prediction["forward_comparison"] = _forward_comparison(results)


def _estimate_next_sector(
    leader_history: pd.DataFrame, state_path: str = MODEL_STATE_PATH, *,
    prices: pd.DataFrame | None = None,
) -> dict:
    """
    Maintain the Markov baseline and issue a next-session leader forecast.
    Replay replaces the baseline only after the rolling comparison passes.
    """
    if leader_history.empty or len(leader_history) < 2:
        return {
            "model": MODEL_VERSION,
            "status": "insufficient_data",
            "message": "Need more historical data for prediction.",
        }

    state = _load_ml_state(state_path)
    # Old winners may change when new ETFs enter the comparison. Rebuild once
    # from the current history rather than combining incompatible counts.
    universe = [ticker for ticker, _ in ETFS]
    if state.get("universe") != universe or state.get("version") != MODEL_VERSION:
        state = {"version": MODEL_VERSION, "universe": universe}
    counts = state.get("transition_counts", {})
    last_observed_date = state.get("last_observed_date")
    new_samples = 0

    leaders = leader_history["leader_etf"].tolist()
    dates = [idx.strftime("%Y-%m-%d") for idx in leader_history.index]

    if last_observed_date and dates[-1] < last_observed_date:
        raise RuntimeError("Forecast prices are older than the last saved observation")

    for i in range(1, len(leaders)):
        current_date = dates[i]
        if last_observed_date and current_date <= last_observed_date:
            continue
        src = leaders[i - 1]
        dst = leaders[i]
        if src not in counts:
            counts[src] = {}
        counts[src][dst] = counts[src].get(dst, 0) + 1
        new_samples += 1

    state["transition_counts"] = counts
    state["last_observed_date"] = dates[-1]
    state["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    current_leader = leaders[-1]
    current_sector = ETF_TO_SECTOR.get(current_leader, current_leader)
    transition_row = counts.get(current_leader, {})

    if not transition_row:
        global_counts = {}
        for row in counts.values():
            for dst, value in row.items():
                global_counts[dst] = global_counts.get(dst, 0) + value
        transition_row = global_counts

    total = sum(transition_row.values())
    if total <= 0:
        return {
            "model": MODEL_VERSION,
            "status": "insufficient_data",
            "message": "Model has no learned transitions yet.",
            "current_leader": {"etf": current_leader, "sector": current_sector},
            "new_samples": new_samples,
            "total_samples": 0,
        }

    sorted_probs = sorted(transition_row.items(), key=lambda x: x[1], reverse=True)
    top_predictions = [
        {
            "etf": ticker,
            "sector": ETF_TO_SECTOR.get(ticker, ticker),
            "probability": round((count / total) * 100, 2),
            "transition_count": int(count),
        }
        for ticker, count in sorted_probs[:3]
    ]

    total_samples = sum(
        count for row in counts.values() for count in row.values()
    )

    prediction = {
        "model": MODEL_VERSION,
        "as_of": dates[-1],
        "status": "ok",
        "lookback_days": ML_LOOKBACK,
        "current_leader": {"etf": current_leader, "sector": current_sector},
        "predicted_next": top_predictions[0],
        "top_predictions": top_predictions,
        "new_samples": new_samples,
        "total_samples": int(total_samples),
        "state_file": state_path,
    }
    if prices is not None:
        benchmarks = _select_forecast(prediction, prices, transition_row)
        _record_forecast(state, prediction, prices, benchmarks)
    _save_ml_state(state_path, state)
    return prediction


def build_dashboard(
    perf_lookback: int = 63,
    rs_base_len: int = 52,
    rs_new_high_len: int = 3,
) -> tuple:
    """Fetch data, compute metrics for all lookback periods."""
    tickers = [BENCHMARK] + [t for t, _ in ETFS]
    prices = fetch_complete_prices(tickers, perf_lookback)

    # Compute perf for all lookback windows
    all_perfs = {}
    for label, days in LOOKBACKS.items():
        all_perfs[label] = compute_performance(prices, days)

    rs_flags = compute_rs_new_high(prices, BENCHMARK, rs_base_len, rs_new_high_len)
    rsi_values = compute_rsi(prices)
    atr_values = compute_atr_pct(prices)
    hv_ranks = compute_hv_rank(prices)
    closed = _closed_sessions(prices)
    if all(has_required_prices(closed, ticker, ML_LOOKBACK) for ticker in tickers):
        leader_history = _build_leader_history(
            closed.tail(LOOKBACKS["1Y"]), BENCHMARK, perf_lookback=ML_LOOKBACK
        )
        ml_prediction = _estimate_next_sector(leader_history, MODEL_STATE_PATH, prices=closed)
    else:
        ml_prediction = {
            "status": "insufficient_data",
            "message": "Waiting for complete closing prices for the 63-session ranking.",
        }

    rows = []
    for ticker, sector in ETFS:
        row = {
            "ETF": ticker,
            "Sector": sector,
            "RS New High": rs_flags.get(ticker, False),
            "RSI": rsi_values.get(ticker, float("nan")),
            "ATR %": atr_values.get(ticker, float("nan")),
            "HV Rank": hv_ranks.get(ticker),
        }
        for label in LOOKBACKS:
            row[f"{label} Perf %"] = round(all_perfs[label].get(ticker, float("nan")), 2)
        rows.append(row)

    df = pd.DataFrame(rows)
    # Sort by the requested primary lookback
    sort_label = next((l for l, d in LOOKBACKS.items() if d == perf_lookback), "3M")
    df = df.sort_values(f"{sort_label} Perf %", ascending=False, na_position="last").reset_index(drop=True)
    df.index += 1
    df.index.name = "Rank"

    spy_perfs = {}
    for label in LOOKBACKS:
        spy_perfs[label] = round(all_perfs[label].get(BENCHMARK, float("nan")), 2)

    return df, spy_perfs, sort_label, ml_prediction


# ── Terminal display with colour ──────────────────────────────────────────
RESET = "\033[0m"
BOLD = "\033[1m"
WHITE = "\033[97m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
DIM = "\033[2m"
BG_GREEN = "\033[42m"
BG_BLUE = "\033[44m"


def colour_perf(val, spy_perf, rank):
    """Colour a performance value based on rank / vs SPY / positive-negative."""
    if pd.isna(val):
        return f"{DIM}  N/A  {RESET}"
    s = f"{val:+.2f}%"
    if rank <= 3:
        return f"{GREEN}{BOLD}{s:>8}{RESET}"
    if val > spy_perf:
        return f"{GREEN}{s:>8}{RESET}"
    if val > 0:
        return f"{YELLOW}{s:>8}{RESET}"
    return f"{RED}{s:>8}{RESET}"


def _colour_rsi(val):
    if pd.isna(val):
        return f"{DIM}{'N/A':>5}{RESET}"
    if val <= 30:
        return f"{GREEN}{BOLD}{val:>5.1f}{RESET}"
    if val >= 70:
        return f"{RED}{BOLD}{val:>5.1f}{RESET}"
    return f"{WHITE}{val:>5.1f}{RESET}"


def print_table(df: pd.DataFrame, spy_perfs: dict, sort_label: str):
    """Pretty-print the dashboard to the terminal."""
    perf_col = f"{sort_label} Perf %"
    spy_perf = spy_perfs[sort_label]

    header = (
        f"{BOLD}{WHITE}{'Rank':>4}  {'ETF':<6} {'Sector':<16} {sort_label + ' Perf':>8}"
        f"  {'RSI':>5}  {'HVR':>5}  {'ATR%':>5}  {'RS High':>9}{RESET}"
    )
    sep = f"{DIM}{'─' * 76}{RESET}"

    print()
    print(f"  {BOLD}{WHITE}Sector Rotation Dashboard{RESET}")
    print(f"  {DIM}{datetime.now().strftime('%Y-%m-%d %H:%M')}{RESET}")
    print()
    print(f"  {header}")
    print(f"  {sep}")

    # SPY benchmark row
    spy_str = f"{spy_perf:+.2f}%" if not pd.isna(spy_perf) else "N/A"
    print(
        f"  {CYAN}{BOLD}{'REF':>4}  {'SPY':<6} {'Benchmark':<16} {spy_str:>8}"
        f"  {'---':>5}  {'---':>5}  {'---':>5}  {'---':>9}{RESET}"
    )
    print(f"  {sep}")

    for rank, row in df.iterrows():
        perf_str = colour_perf(row[perf_col], spy_perf, rank)
        rsi_str = _colour_rsi(row.get("RSI"))
        hvr = row.get("HV Rank")
        hvr_str = f"{'N/A':>5}" if pd.isna(hvr) else f"{hvr:>5.1f}"
        atr_val = row.get("ATR %")
        atr_str = f"{DIM}{'N/A':>5}{RESET}" if pd.isna(atr_val) else f"{WHITE}{atr_val:>5.2f}{RESET}"
        rs_str = f"{GREEN}{BOLD}{'NEW HIGH':>9}{RESET}" if row["RS New High"] else f"{DIM}{'---':>9}{RESET}"
        print(
            f"  {WHITE}{rank:>4}{RESET}  {WHITE}{row['ETF']:<6}{RESET} {DIM}{row['Sector']:<16}{RESET}"
            f" {perf_str}  {rsi_str}  {hvr_str}  {atr_str}  {rs_str}"
        )

    print()


def _build_payload(df: pd.DataFrame, spy_perfs: dict, ml_prediction: dict) -> dict:
    records = []
    for rank, row in df.iterrows():
        rsi_val = row.get("RSI")
        atr_val = row.get("ATR %")
        hvr_val = row.get("HV Rank")
        entry = {
            "rank": rank,
            "etf": row["ETF"],
            "sector": row["Sector"],
            "rs_new_high": bool(row["RS New High"]),
            "rsi": None if pd.isna(rsi_val) else rsi_val,
            "atr_pct": None if pd.isna(atr_val) else atr_val,
            "hv_rank": None if pd.isna(hvr_val) else hvr_val,
        }
        for label in LOOKBACKS:
            val = row.get(f"{label} Perf %")
            entry[f"perf_{label.lower()}"] = None if pd.isna(val) else val
        records.append(entry)

    benchmark = {"etf": "SPY"}
    for label in LOOKBACKS:
        val = spy_perfs.get(label)
        benchmark[f"perf_{label.lower()}"] = None if pd.isna(val) else val

    return {
        "generated": datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%f') + 'Z',
        "lookbacks": list(LOOKBACKS.keys()),
        "benchmark": benchmark,
        "sectors": records,
        "ml_prediction": ml_prediction,
    }


def export_json(df: pd.DataFrame, spy_perfs: dict, ml_prediction: dict, path: str):
    """Export dashboard data as JSON."""
    payload = _build_payload(df, spy_perfs, ml_prediction)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"  Exported to {path}")


def export_js(df: pd.DataFrame, spy_perfs: dict, ml_prediction: dict, path: str):
    """Export as a JS file that index.html can load via <script src>."""
    payload = _build_payload(df, spy_perfs, ml_prediction)
    with open(path, "w") as f:
        f.write("// Auto-generated by sector_rotation.py — do not edit\n")
        f.write("const SR_DATA = ")
        json.dump(payload, f, indent=2)
        f.write(";\n")
    print(f"  Exported to {path}")


# ── CLI ───────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Sector Rotation Dashboard")
    parser.add_argument("--lookback", type=int, default=63, help="Performance lookback in trading days (default 63 ≈ 3 months)")
    parser.add_argument("--rs-base", type=int, default=52, help="RS line lookback in trading days (default 52)")
    parser.add_argument("--rs-window", type=int, default=3, help="RS new-high window in trading days (default 3)")
    parser.add_argument("--json", type=str, metavar="PATH", help="Export results as JSON to PATH")
    parser.add_argument("--no-js", action="store_true", help="Skip auto JS export for index.html")
    args = parser.parse_args()

    df, spy_perfs, sort_label, ml_prediction = build_dashboard(
        perf_lookback=args.lookback,
        rs_base_len=args.rs_base,
        rs_new_high_len=args.rs_window,
    )

    print_table(df, spy_perfs, sort_label)
    if ml_prediction.get("status") == "ok":
        print("  Walk-forward results", json.dumps(ml_prediction["evaluation"]))
        next_pick = ml_prediction.get("predicted_next", {})
        current = ml_prediction.get("current_leader", {})
        support = (
            f"{next_pick['scenario_wins']}/{ml_prediction['scenario_count']} historical scenarios"
            if "scenario_wins" in next_pick
            else f"{next_pick['probability']:.2f}% historical transition frequency"
        )
        print(f"  Next session's 63-day leader as of {ml_prediction['as_of']}: "
              f"{current['etf']} → {next_pick['etf']} ({support})")
    else:
        print(f"  ML Prediction: {ml_prediction.get('message', 'Not available')}")

    if args.json:
        export_json(df, spy_perfs, ml_prediction, args.json)

    if not args.no_js:
        export_js(df, spy_perfs, ml_prediction, "sector_rotation_data.js")


if __name__ == "__main__":
    main()
