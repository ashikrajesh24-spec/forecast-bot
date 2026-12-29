"""Unit tests for the quant series router, model core, and pipeline glue."""

from __future__ import annotations

import datetime as dt
from unittest import mock

import numpy as np
import pytest

from common.models import ForecastQuestion, NumericScaling, QuestionType
from forecasting.quant import (
    T_QUANTILES,
    QuantSpec,
    _parse_period,
    _results_factor,
    _to_cdf,
    _width_now,
    match_quant_series,
    quant_percentiles,
    quant_strategy_result,
)
from research.market_data import Bar, Point

YAHOO_BODY = "resolves according to finance.yahoo.com data"
FRED_BODY = "published on fred.stlouisfed.org"
CBOE_BODY = "CSV published by cboe.com"


class TestRouter:
    def test_matches_all_known_series(self):
        cases = [
            (
                "How much will Nasdaq-100 Futures total price returns exceed "
                "S&P 500 Futures in these biweekly periods of Q2 2026? (Jun 15 - Jun 26)",
                YAHOO_BODY, "nq_es", "spread",
            ),
            (
                "How much will Nvidia's stock price returns exceed Apple's in "
                "these biweekly periods of Q2 2026? (Jun 1 - Jun 12)",
                YAHOO_BODY, "nvda_aapl", "spread",
            ),
            (
                "What will be the ending value of the UST 10Y Yield for these "
                "biweekly periods of Q2 2026? (Jun 15 - Jun 26)",
                FRED_BODY, "ust10y", "level",
            ),
            (
                "What will be the maximum intraday value of the VIX over these "
                "biweekly periods in Q2 2026? (Jun 15 - Jun 26)",
                CBOE_BODY, "vix_max", "vix_max",
            ),
        ]
        for title, body, name, kind in cases:
            spec = match_quant_series(title, body)
            assert spec is not None, title
            assert spec.name == name
            assert spec.kind == kind
            assert spec.period_start == dt.date(2026, 6, 15) or spec.period_start == dt.date(
                2026, 6, 1
            )

    def test_rejects_missing_source_token(self):
        title = (
            "What will be the ending value of the UST 10Y Yield for these "
            "biweekly periods of Q2 2026? (Jun 15 - Jun 26)"
        )
        assert match_quant_series(title, "resolves by some other source") is None

    def test_rejects_unparseable_period(self):
        title = "What will be the ending value of the UST 10Y Yield in Q3 2026?"
        assert match_quant_series(title, FRED_BODY) is None

    def test_unknown_title_no_match(self):
        assert match_quant_series("Will X happen by 2027? (Jun 1 - Jun 12)", YAHOO_BODY) is None

    def test_period_year_wrap(self):
        period = _parse_period("Something of Q4 2026? (Dec 28 - Jan 8)")
        assert period == (dt.date(2026, 12, 28), dt.date(2027, 1, 8))

    def test_period_that_begins_in_the_old_year(self):
        period = _parse_period("Something of Q1 2027? (Dec 28 - Jan 8)")
        assert period == (dt.date(2026, 12, 28), dt.date(2027, 1, 8))

    def test_period_of_a_replaced_question(self):
        period = _parse_period("Something of Q4 2026? (Nov 9-20 (wider range))")
        assert period == (dt.date(2026, 11, 9), dt.date(2026, 11, 20))


def _daily_bars(rng, scale, level=100.0, n=2200, last=dt.date(2026, 7, 10)):
    """Prices on business days up to *last*."""
    closes = level * np.exp(np.cumsum(rng.normal(0, scale, n)))
    days = [d.astype(object) for d in np.busday_offset(np.datetime64(last), np.arange(1 - n, 1), roll="backward")]
    return [Bar(d, float(c), float(c * 1.02), float(c * 0.98), float(c)) for d, c in zip(days, closes, strict=True)]


class FakeMarketData:
    """Every series the models ask for, from a fixed seed."""

    def __init__(self, *args, **kwargs):
        rng = np.random.default_rng(5)
        self.yahoo = {s: _daily_bars(rng, 0.012) for s in ("NQ=F", "ES=F", "NVDA", "MSFT")}
        self.yahoo |= {s: _daily_bars(rng, 0.03, 20.0) for s in ("^VXN", "^MOVE", "^VIX", "^VIX3M")}
        self.vix = _daily_bars(rng, 0.03, 18.0)
        self.yahoo["^TNX"] = _daily_bars(rng, 0.01, 4.5)
        self.yields = [Point(b.date, round(b.close, 2)) for b in self.yahoo["^TNX"][:-1]]  # one day behind

    async def yahoo_daily(self, symbol, *, years=15, as_of=None):
        return self.yahoo[symbol]

    async def fred_series(self, series_id, *, as_of=None):
        return self.yields

    async def cboe_vix_history(self, *, as_of=None):
        return self.vix

    async def close(self):
        pass


def _spec(kind, symbols, fear_index, start=dt.date(2026, 7, 13), end=dt.date(2026, 7, 24)):
    return QuantSpec(kind, "x", start, end, symbols, fear_index)


class TestModelCore:
    def test_quantiles_of_students_t(self):
        # printed tables for 6 degrees of freedom
        assert T_QUANTILES[90.0] == pytest.approx(1.440, abs=0.001)
        assert T_QUANTILES[97.5] == pytest.approx(2.447, abs=0.001)
        assert T_QUANTILES[0.1] == pytest.approx(-5.208, abs=0.001)

    def test_width_follows_the_volatility(self):
        rng = np.random.default_rng(11)
        calm_and_wild = np.repeat(rng.choice([1.0, 3.0], 40), 100)  # regimes of 100 days
        daily = calm_and_wild * rng.standard_normal(4000)
        fear = 15 * np.r_[calm_and_wild[0], calm_and_wild]
        level = np.r_[0.0, np.cumsum(daily)]

        def width(days):
            return _width_now(daily[:days], fear[: days + 1], level[10 : days + 1] - level[: days - 9])

        calm = next(i for i in range(3990, 0, -1) if (calm_and_wild[i - 90 : i + 1] == 1).all())
        wild = next(i for i in range(3990, 0, -1) if (calm_and_wild[i - 90 : i + 1] == 3).all())
        # ten normal days: standard deviation 3.16 or 9.5; the fitted t is a little narrower with fatter tails
        assert 2.0 < width(calm) < 4.0
        assert 6.0 < width(wild) < 12.0

    def test_company_results_widen_the_period(self):
        def factor(start, end):
            return _results_factor(dt.date(2027, *start), dt.date(2027, *end))

        assert factor((1, 11), (1, 22)) == 0.86
        assert factor((1, 25), (2, 5)) == 1.17  # Apple and Microsoft
        assert factor((2, 22), (3, 5)) == 1.48  # Nvidia
        assert factor((3, 8), (3, 19)) == 0.86

    async def test_level_starts_from_the_live_value(self):
        md = FakeMarketData()
        percentiles, why = await quant_percentiles(_spec("level", ("DGS10", "^TNX"), "^MOVE"), md)
        assert percentiles[50.0] == pytest.approx(md.yahoo["^TNX"][-1].close, abs=0.011)
        assert "10 business days" in why
        only_fred, why = await quant_percentiles(_spec("level", ("DGS10",), "^MOVE"), md)
        assert only_fred[50.0] == md.yields[-1].value
        assert "11 business days" in why

    async def test_a_period_in_the_past_is_not_answered(self):
        past = _spec("level", ("DGS10", "^TNX"), "^MOVE", dt.date(2025, 7, 14), dt.date(2025, 7, 25))
        with pytest.raises(RuntimeError, match="the period ended"):
            await quant_percentiles(past, FakeMarketData())

    async def test_an_index_that_stopped_is_not_used(self):
        md = FakeMarketData()
        md.yahoo["^VXN"] = md.yahoo["^VXN"][:-15]
        with pytest.raises(RuntimeError, match="stop on"):
            await quant_percentiles(_spec("spread", ("NQ=F", "ES=F"), "^VXN"), md)

    async def test_vix_maximum_is_skewed_and_grows_with_the_wait(self):
        md = FakeMarketData()
        now, _ = await quant_percentiles(_spec("vix_max", (), "^VIX3M"), md)
        assert now[50.0] > md.vix[-1].close
        assert now[99.0] - now[50.0] > now[50.0] - now[1.0]
        later = _spec("vix_max", (), "^VIX3M", dt.date(2026, 8, 24), dt.date(2026, 9, 4))
        waited, _ = await quant_percentiles(later, md)
        assert waited[90.0] - waited[10.0] > now[90.0] - now[10.0]


class TestPipelineGlue:
    SCALING = NumericScaling(
        range_min=-5.0,
        range_max=5.0,
        open_lower_bound=True,
        open_upper_bound=True,
        cdf_size=201,
    )

    def test_to_cdf_valid(self):
        cdf = _to_cdf(T_QUANTILES, self.SCALING)
        assert len(cdf) == 201
        assert cdf[100] == pytest.approx(0.5, abs=0.01)
        assert all(b - a >= 0 for a, b in zip(cdf, cdf[1:], strict=False))
        assert 0.0 <= cdf[0] < 0.3 and 0.7 < cdf[-1] <= 1.0

    async def test_quant_strategy_result(self, monkeypatch):
        import forecasting.quant as quant_mod

        monkeypatch.setattr(quant_mod, "MarketData", FakeMarketData)
        question = ForecastQuestion(
            title=(
                "How much will Nasdaq-100 Futures total price returns exceed "
                "S&P 500 Futures in these biweekly periods of Q3 2026? (Jul 13 - Jul 24)"
            ),
            body=YAHOO_BODY,
            question_type=QuestionType.NUMERIC,
            scaling=self.SCALING,
        )
        spec = match_quant_series(question.title, question.body)
        assert spec is not None
        result = await quant_strategy_result(question, spec)
        assert len(result.forecast) == 201
        assert result.sample_models == ["quant"]
        assert result.ctx["_quant"]["series"] == "nq_es"
        assert "Quant series nq_es" in result.comment

    async def test_from_the_part_of_a_group_to_the_sent_numbers(self, monkeypatch):
        """The whole way of a Market Pulse question. There is no gateway, so any call of a model would fail."""
        import forecasting.quant as quant_mod
        from common.config import BotConfig
        from main import forecast_individual_question
        from metaculus.client import MetaculusClient

        monkeypatch.setattr(quant_mod, "MarketData", FakeMarketData)
        title = "What will be the maximum intraday value of the VIX over these biweekly periods of Q3 2026?"
        part = {
            "id": 2,
            "title": f"{title} (Jul 13 - Jul 24)",
            "type": "numeric",
            "scaling": {"range_min": 10, "range_max": 60, "zero_point": None},
            "open_lower_bound": False,
            "open_upper_bound": True,
        }
        group = {
            "description": "",
            "resolution_criteria": "The highest HIGH in the CSV on cboe.com",
            "fine_print": "",
            "questions": [{**part, "id": 1, "title": f"{title} (Jun 29 - Jul 10)"}, part],
        }
        client = mock.MagicMock(spec=MetaculusClient)
        client.get_post_details.return_value = {"id": 7, "question": None, "group_of_questions": group}
        client.forecast_already_made.return_value = False
        config = BotConfig(gateway=None, submit=True, forecast_config={"quant": "series,assist"})

        await forecast_individual_question(client, 2, 7, config)

        question_id, payload = client.post_question_prediction.call_args.args
        assert question_id == 2
        cdf = payload["continuous_cdf"]
        assert len(cdf) == 201
        assert cdf[0] == 0 and cdf[-1] < 1
        assert cdf == sorted(cdf)
        post_id, note = client.post_question_comment.call_args.args
        assert post_id == 7
        assert note.startswith(f"{title} (Jul 13 - Jul 24)")
