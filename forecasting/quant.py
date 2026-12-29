"""Quantitative models for recurring financial-series questions.

Design: replicate the resolution arithmetic exactly on the resolution-source
feed, then forecast the move with a Student's t whose width is fitted on
every past window of that series. The width follows how much the series
moves now and what its fear index (VXN, MOVE, VIX, ...) expects. No
directional drift. On public prices of 2014-2026, with every forecast
seeing only the days before it, this beat the empirical quantiles used
before in all eight series (the credit spread has only three years of
history, too few for a clear answer).

shortcut: two things it ignores cost little. Holidays inside the period
(about 0.1 points a question), and the futures' move between Sunday 18:00
New York time and the last answer (0.1 to 0.4 points).

The router is a strict allowlist: a question forecasts through this path
only when its title matches a known series pattern, its body names the
expected resolution source, and its period dates parse. Anything else
falls through to the LLM ensemble untouched.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
from dataclasses import dataclass
from typing import Literal

import numpy as np

from common.models import build_question_context
from forecasting.distributions import generate_continuous_cdf
from forecasting.strategies import StrategyResult
from research.market_data import Bar, MarketData

logger = logging.getLogger(__name__)

__all__ = [
    "QuantSpec",
    "match_quant_series",
    "quant_percentiles",
    "quant_strategy_result",
    "quant_shadow_info",
]

PERCENTILE_LEVELS = (0.1, 0.2, 0.5, 1, 1.5, 2.5, 4, 6, 8, *range(10, 91, 5), 92, 94, 96, 97.5, 98.5, 99, 99.5, 99.8, 99.9)

TAILS = 6  # degrees of freedom of Student's t: the best or close to the best value for every series
EWMA_LAMBDA = 0.94

# Two weeks with company results swing more. Factors of the width in 2012-2026, both Nvidia pairs together.
NVIDIA_RESULTS, OTHER_RESULTS, NO_RESULTS = 1.48, 1.17, 0.86
# A report comes on the Wednesday or Thursday nearest to these days: right in 95% of the periods since 2021.
_NVIDIA_REPORTS = ((2, 23), (5, 23), (8, 25), (11, 18))
_OTHER_REPORTS = ((1, 29), (4, 29), (7, 29), (10, 29))  # Apple and Microsoft


@dataclass(frozen=True)
class QuantSpec:
    kind: Literal["spread", "level", "vix_max"]
    name: str
    period_start: dt.date
    period_end: dt.date
    # spread: (yahoo_a, yahoo_b); level: fred series id, then the same value live on Yahoo if there is one; vix_max: unused
    symbols: tuple[str, ...]
    fear_index: str


# (regex on title, kind, name, symbols, fear index, required source token in body)
_SERIES_PATTERNS: list[tuple[str, str, str, tuple[str, ...], str, str]] = [
    (
        r"Nasdaq-100 Futures total price returns exceed S&P 500 Futures",
        "spread", "nq_es", ("NQ=F", "ES=F"), "^VXN", "finance.yahoo.com",
    ),
    (
        r"Gold Futures total price returns exceed S&P 500 Futures",
        "spread", "gc_es", ("GC=F", "ES=F"), "^GVZ", "finance.yahoo.com",
    ),
    (
        r"Crude Oil Futures total price returns exceed S&P 500 Futures",
        "spread", "cl_es", ("CL=F", "ES=F"), "^OVX", "finance.yahoo.com",
    ),
    (
        r"Nvidia's stock price returns exceed Apple's",
        "spread", "nvda_aapl", ("NVDA", "AAPL"), "^VXN", "finance.yahoo.com",
    ),
    (
        r"Nvidia's stock price returns exceed Microsoft's",
        "spread", "nvda_msft", ("NVDA", "MSFT"), "^VXN", "finance.yahoo.com",
    ),
    (
        r"ending value of the UST 10Y Yield",
        "level", "ust10y", ("DGS10", "^TNX"), "^MOVE", "fred.stlouisfed.org",
    ),
    (
        r"ending value of the ICE BofA US High Yield Option-Adjusted Spread",
        "level", "hy_oas", ("BAMLH0A0HYM2",), "^VIX", "fred.stlouisfed.org",
    ),
    (
        r"maximum intraday value of the VIX",
        "vix_max", "vix_max", (), "^VIX3M", "cboe.com",
    ),
]

_PERIOD_RE = re.compile(
    r"\((Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* (\d{1,2})\s*[-–]\s*"
    # also "(Nov 9-20 (wider range))"
    r"(?:(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* )?(\d{1,2})\b"
)
_YEAR_RE = re.compile(r"\b(20\d{2})\b")

_MONTHS = {m: i + 1 for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
)}


def match_quant_series(title: str, body: str) -> QuantSpec | None:
    """Strict allowlist match; returns None unless every check passes."""
    for pattern, kind, name, symbols, fear_index, source_token in _SERIES_PATTERNS:
        if not re.search(pattern, title):
            continue
        if source_token not in body:
            logger.warning(
                "quant router: %r matched series %s but body lacks source token %r "
                "— resolution wording may have changed, falling back to LLM path",
                title[:60], name, source_token,
            )
            return None
        period = _parse_period(title)
        if period is None:
            logger.warning("quant router: %r matched %s but period parse failed", title[:60], name)
            return None
        start, end = period
        return QuantSpec(
            kind=kind,  # type: ignore[arg-type]
            name=name,
            period_start=start,
            period_end=end,
            symbols=symbols,
            fear_index=fear_index,
        )
    return None


def _parse_period(title: str) -> tuple[dt.date, dt.date] | None:
    match = _PERIOD_RE.search(title)
    year_match = _YEAR_RE.search(title)
    if not match or not year_match:
        return None
    year = int(year_match.group(1))
    if match.group(1) == "Dec" and "Q1" in title:  # "Q1 2027? (Dec 28 - Jan 8)"
        year -= 1
    start = dt.date(year, _MONTHS[match.group(1)], int(match.group(2)))
    end_month = _MONTHS[match.group(3) or match.group(1)]
    end = dt.date(year + (end_month < start.month), end_month, int(match.group(4)))
    if end <= start:
        return None
    return start, end


# ── model core ───────────────────────────────────────────────────────


def _ewma_vol_series(diffs: np.ndarray, lam: float = EWMA_LAMBDA) -> np.ndarray:
    """EWMA vol at each index, using only data up to that index."""
    out = np.empty(len(diffs))
    var = float(np.mean(diffs[: min(20, len(diffs))] ** 2))  # warm start
    for i, d in enumerate(diffs):
        var = lam * var + (1 - lam) * d * d
        out[i] = np.sqrt(var)
    return out


def _t_cdf(x: np.ndarray) -> np.ndarray:
    """Student's t with TAILS = 6 degrees of freedom; for even degrees there is a closed form."""
    c2 = TAILS / (TAILS + x * x)
    return 0.5 + 0.5 * np.sign(x) * np.sqrt(1 - c2) * (1 + c2 / 2 + 3 * c2 * c2 / 8)


_GRID = np.linspace(-40, 40, 80_001)
T_QUANTILES = dict(
    zip(map(float, PERCENTILE_LEVELS), np.interp(np.array(PERCENTILE_LEVELS) / 100, _t_cdf(_GRID), _GRID), strict=True)
)


def _known_on(days: list[dt.date], bars: list[Bar]) -> np.ndarray:
    """The newest close in *bars* on each of *days*, NaN before the first bar."""
    if days[-1] - bars[-1].date > dt.timedelta(days=10):
        raise RuntimeError(f"the market data stop on {bars[-1].date}")
    dates = np.array([b.date for b in bars], dtype="datetime64[D]")
    position = np.searchsorted(dates, np.array(days, dtype="datetime64[D]"), side="right") - 1
    return np.where(position < 0, np.nan, np.array([b.close for b in bars])[position])


def _fit_width(features: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """Weights w that make exp(features · w) the likeliest width of the t distribution behind *moves*."""
    w = np.linalg.lstsq(features, np.log(np.abs(moves) + 0.05 * moves.std()), rcond=None)[0]
    curvature = features.T @ features * (2 * TAILS / (TAILS + 3))
    for _ in range(100):
        z2 = (moves / np.exp(features @ w)) ** 2
        step = np.linalg.solve(curvature, features.T @ ((TAILS + 1) * z2 / (TAILS + z2) - 1))
        w = w + np.clip(step, -0.5, 0.5)
        if np.abs(step).max() < 1e-6:
            break
    return w


def _width_now(daily: np.ndarray, fear: np.ndarray, moves: np.ndarray) -> float:
    """Width of the next move, given the daily changes, the fear index and all past moves of the same length."""
    volatility = np.r_[np.nan, _ewma_vol_series(daily)]
    with np.errstate(divide="ignore"):
        features = np.column_stack([np.ones(len(fear)), np.log(volatility), np.log(fear)])
    past = features[: len(moves)]
    usable = np.isfinite(past).all(axis=1)
    usable[:60] = False  # the volatility needs some days to settle
    if usable.sum() < 250 or not np.isfinite(features[-1]).all():
        raise RuntimeError("not enough price history for the width")
    return float(np.exp(features[-1] @ _fit_width(past[usable], moves[usable])))


def _results_factor(start: dt.date, end: dt.date) -> float:
    def reported(days: tuple[tuple[int, int], ...]) -> bool:
        for month, day in days:
            about = dt.date(start.year, month, day)
            week = [about + dt.timedelta(days=k) for k in range(-3, 4)]
            report = min((d for d in week if d.weekday() in (2, 3)), key=lambda d: abs(d - about))
            if start <= report + dt.timedelta(days=1) <= end:  # reports come after the close
                return True
        return False

    if reported(_NVIDIA_REPORTS):
        return NVIDIA_RESULTS
    return OTHER_RESULTS if reported(_OTHER_REPORTS) else NO_RESULTS


async def quant_percentiles(
    spec: QuantSpec, md: MarketData, *, as_of: dt.date | None = None
) -> tuple[dict[float, float], str]:
    """Percentile forecast + human-readable rationale for a matched series."""
    model = {"spread": _spread_forecast, "level": _level_forecast, "vix_max": _vix_max_forecast}[spec.kind]
    percentiles, basis = await model(spec, md, as_of)
    return percentiles, (
        f"Quant series {spec.name}: {basis}; Student's t with {TAILS} degrees of freedom, width fitted on all past "
        f"windows, no drift. 10–90%: {percentiles[10.0]:.2f} .. {percentiles[90.0]:.2f}"
    )


async def _spread_forecast(
    spec: QuantSpec, md: MarketData, as_of: dt.date | None
) -> tuple[dict[float, float], str]:
    closes_b = {b.date: b.close for b in await md.yahoo_daily(spec.symbols[1], as_of=as_of)}
    bars = [b for b in await md.yahoo_daily(spec.symbols[0], as_of=as_of) if b.date in closes_b]
    a = np.array([b.close for b in bars])
    b = np.array([closes_b[bar.date] for bar in bars])

    horizon = int(np.busday_count(spec.period_start, spec.period_end)) + 1
    daily = 100 * (np.diff(a) / a[:-1] - np.diff(b) / b[:-1])
    # exactly the resolved quantity: 100·(A₁/A₀−1) − 100·(B₁/B₀−1)
    moves = 100 * (a[horizon:] / a[:-horizon] - b[horizon:] / b[:-horizon])
    fear = _known_on([bar.date for bar in bars], await md.yahoo_daily(spec.fear_index, as_of=as_of))
    width = _width_now(daily, fear, moves)
    note = ""
    if spec.symbols[0] == "NVDA":
        factor = _results_factor(spec.period_start, spec.period_end)
        width *= factor
        note = f", ×{factor} for {'' if factor > 1 else 'no '}company results in the period"
    percentiles = {p: float(width * q) for p, q in T_QUANTILES.items()}
    return percentiles, f"{horizon} trading days, {spec.fear_index} at {fear[-1]:.1f}{note}"


async def _level_forecast(
    spec: QuantSpec, md: MarketData, as_of: dt.date | None
) -> tuple[dict[float, float], str]:
    points = await md.fred_series(spec.symbols[0], as_of=as_of)
    days = [p.date for p in points]
    values = np.array([p.value for p in points])
    center, known = float(values[-1]), days[-1]
    if len(spec.symbols) > 1:  # FRED is at least a day behind: add what the live value did since
        live = await md.yahoo_daily(spec.symbols[1], as_of=as_of)
        if live[-1].date > known:
            center += live[-1].close - float(_known_on([known], live)[0])
            known = live[-1].date

    if spec.period_end < known:
        raise RuntimeError(f"the period ended on {spec.period_end}, before the newest value")
    horizon = max(int(np.busday_count(known, spec.period_end)), 1)
    fear = _known_on(days, await md.yahoo_daily(spec.fear_index, as_of=as_of))
    width = _width_now(np.diff(values), fear, values[horizon:] - values[:-horizon])
    percentiles = {p: float(center + width * q) for p, q in T_QUANTILES.items()}
    return percentiles, (
        f"{spec.symbols[0]} at {center:.2f} on {known}, {horizon} business days to the period's end, "
        f"{spec.fear_index} at {fear[-1]:.1f}"
    )


async def _vix_max_forecast(
    spec: QuantSpec, md: MarketData, as_of: dt.date | None
) -> tuple[dict[float, float], str]:
    bars = await md.cboe_vix_history(as_of=as_of)
    close = np.array([b.close for b in bars])
    high = np.array([b.high for b in bars])
    three_months = _known_on([b.date for b in bars], await md.yahoo_daily(spec.fear_index, as_of=as_of))
    features = np.column_stack([np.ones(len(close)), np.log(close), np.log(close / three_months)])

    length = int(np.busday_count(spec.period_start, spec.period_end)) + 1
    wait = max(int(np.busday_count(bars[-1].date, spec.period_start)) - 1, 0)
    peaks = np.lib.stride_tricks.sliding_window_view(high, length).max(axis=1)[1 + wait :]
    past = features[: len(peaks)]
    usable = np.isfinite(past).all(axis=1)  # from 2012 on; before, the VIX was not calculated at night and rose less
    x = past[usable]
    # The rise of the VIX is skewed; the logarithm of the rise plus a tenth is not.
    rise = np.log(np.maximum(np.log(peaks / close[: len(peaks)]) + 0.1, 0.01))[usable]
    w = np.linalg.lstsq(x, rise, rcond=None)[0]
    width = float((rise - x @ w).std())
    for _ in range(50):  # maximum likelihood for Student's t
        miss = rise - x @ w
        trust = (TAILS + 1) / (TAILS + (miss / width) ** 2)
        w = np.linalg.solve(x.T @ (x * trust[:, None]), x.T @ (rise * trust))
        width = float(np.sqrt(np.mean(trust * miss**2)))
    middle = float(features[-1] @ w)
    percentiles = {
        p: float(close[-1] * np.exp(np.exp(middle + width * q) - 0.1)) for p, q in T_QUANTILES.items()
    }
    return percentiles, f"VIX close {close[-1]:.2f}, {length} trading days, {spec.fear_index} at {three_months[-1]:.1f}"


# ── pipeline integration ─────────────────────────────────────────────


def _to_cdf(percentiles: dict[float, float], scaling) -> list[float]:
    # The far tails can land far outside the question range, which
    # NumericDistribution rejects (>2× range beyond a bound). Clip to one
    # range-width beyond the bounds — the CDF mass past an open bound is
    # identical either way.
    width = scaling.range_max - scaling.range_min
    lo, hi = scaling.range_min - 0.9 * width, scaling.range_max + 0.9 * width
    percentiles = {p: min(max(v, lo), hi) for p, v in percentiles.items()}

    # Values must be strictly increasing for NumericDistribution; nudge any
    # numerically-flat neighbors (clipping and scale ≈ 0 both cause ties).
    items = sorted(percentiles.items())
    values = [v for _, v in items]
    span = max(abs(values[-1] - values[0]), 1e-6)
    for i in range(1, len(values)):
        if values[i] <= values[i - 1]:
            values[i] = values[i - 1] + span * 1e-6
    return generate_continuous_cdf(
        {p: v for (p, _), v in zip(items, values, strict=True)},
        scaling.open_upper_bound,
        scaling.open_lower_bound,
        scaling.range_max,
        scaling.range_min,
        scaling.zero_point,
        scaling.cdf_size,
    )


async def quant_strategy_result(question, spec: QuantSpec):
    """Full StrategyResult for a Tier-1 matched numeric question.

    Deterministic, research-free path: resolution-source data → percentiles
    → constrained CDF. Returns the same shape as an LLM strategy so
    captures, submission, and replay work unchanged.
    """
    if question.scaling is None:
        raise ValueError("quant path requires a numeric question with scaling")
    md = MarketData()
    try:
        percentiles, rationale = await quant_percentiles(spec, md)
    finally:
        await md.close()
    cdf = _to_cdf(percentiles, question.scaling)

    ctx = build_question_context(question)
    ctx["summary_report"] = rationale
    ctx["_quant"] = {
        "series": spec.name,
        "kind": spec.kind,
        "period": [spec.period_start.isoformat(), spec.period_end.isoformat()],
        "percentiles": {str(k): v for k, v in percentiles.items()},
    }
    return StrategyResult(
        forecast=cdf,
        comment=rationale,
        ctx=ctx,
        raw_results=[(cdf, rationale)],
        sample_models=["quant"],
        health=None,
    )


async def quant_shadow_info(question, spec: QuantSpec) -> dict | None:
    """Shadow-mode payload: percentiles only, stored in the capture ctx."""
    md = MarketData()
    try:
        percentiles, rationale = await quant_percentiles(spec, md)
    except Exception:
        logger.warning("quant shadow failed for %s", spec.name, exc_info=True)
        return None
    finally:
        await md.close()
    return {
        "series": spec.name,
        "kind": spec.kind,
        "period": [spec.period_start.isoformat(), spec.period_end.isoformat()],
        "percentiles": {str(k): v for k, v in percentiles.items()},
        "rationale": rationale,
    }
