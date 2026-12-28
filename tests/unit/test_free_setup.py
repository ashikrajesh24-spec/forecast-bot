"""The free setup: a free Gemini key does the thinking, Exa's free monthly credit pays for the searches.

A small local server answers in place of Google and Exa, so the real client libraries are part of the test.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import functools
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest import mock

import pytest
from exa_py import AsyncExa
from google import genai

from common.config import DEFAULT_FORECAST_CONFIG
from common.models import ForecastQuestion, QuestionType
from forecasting.extraction import (
    BinaryExtraction,
    DateExtraction,
    NumericExtraction,
    OptionPrediction,
)
from forecasting.primitives import PRIMITIVES
from forecasting.quant import GateVerdict
from forecasting.strategies import SAMPLE_TIMEOUT_SECONDS, _parse_mix, strategy_for
from llm.gateway import LLMRequest, TransientLLMError
from llm.presets import FREE_FORECASTERS, FREE_HELPERS, build_default_gateway, one_of_each
from llm.providers import FreeGeminiProvider
from research.exa import ExaSearcher
from research.market_anchor import AnchorVerdicts, SearchTerms
from research.query_plan import FollowupQueries, QueryPlan
from research.strategies import _read_named_pages, planned_research


@pytest.fixture
def server():
    """Keeps what it was sent and answers with whatever ``reply(path, body)`` returns."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            httpd.sent.append((self.path, body))
            status, answer = httpd.reply(self.path, body)
            data = json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.sent = []
    url = f"http://127.0.0.1:{httpd.server_port}"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    client = functools.partial(genai.Client, http_options={"base_url": url})
    with (
        mock.patch("google.genai.Client", client),
        mock.patch("research.exa.AsyncExa", functools.partial(AsyncExa, api_base=url)),
    ):
        yield httpd
    httpd.shutdown()


@pytest.fixture
def slept():
    """No real waiting; the list holds the pauses that were asked for, and the provider's clock shows their sum."""
    pauses = []

    async def sleep(seconds):
        pauses.append(round(seconds))

    clock = SimpleNamespace(monotonic=lambda: sum(pauses))
    with mock.patch("asyncio.sleep", sleep), mock.patch("llm.providers.time", clock):
        yield pauses


def says(text):
    return 200, {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}]}


def refuses(limit):
    violation = {"quotaId": f"GenerateRequestsPer{limit}PerProjectPerModel-FreeTier"}
    return 429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED", "details": [{"violations": [violation]}]}}


BUSY = (503, {"error": {"code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE"}})


def model_in(path):
    return path.partition("/models/")[2].partition(":")[0]


def test_a_free_key_gives_four_forecasters_and_two_helpers():
    with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k"}, clear=True):
        gateway, _, _, forecasters = build_default_gateway(live=True)
    planned = [purpose for purpose, _, _ in _parse_mix(one_of_each(forecasters))]
    assert [gateway.model_for(p) for p in planned] == list(FREE_FORECASTERS.values())
    assert [gateway.model_for(p) for p in ("decompose", "extract")] == list(FREE_HELPERS.values())


ten_to_ninety = [f"percentile_{n}" for n in (10, 20, 40, 60, 80, 90)]


@pytest.mark.parametrize(
    ("kind", "answer"),
    [
        (QueryPlan, {"clause_queries": ["a"], "recency_queries": [], "base_rate_queries": ["b"]}),
        (FollowupQueries, {"followup_queries": []}),
        (SearchTerms, {"queries": ["a b"]}),
        (AnchorVerdicts, {"matches": []}),
        (GateVerdict, {"action": "none"}),
        (BinaryExtraction, {"probability_percent": 7}),
        (NumericExtraction, dict.fromkeys(ten_to_ninety, 1.5)),
        (DateExtraction, dict.fromkeys(ten_to_ninety, "2027-01-25")),
        (list[OptionPrediction], [{"name": "Yes", "probability": 0.4}]),
    ],
)
async def test_every_structured_answer_the_bot_asks_for(server, kind, answer):
    server.reply = lambda path, body: says(json.dumps(answer))
    provider = FreeGeminiProvider("k", {"helper": 15}, spare="helper")
    got = await provider.extract("helper", LLMRequest(prompt="p", purpose="extract"), kind)
    dump = [item.model_dump() for item in got] if isinstance(got, list) else got.model_dump()
    assert dump == answer or dump == dump | answer
    wanted = server.sent[0][1]["generationConfig"]
    assert wanted["responseMimeType"] == "application/json" and wanted["responseSchema"]


async def test_an_answer_of_the_wrong_shape_is_an_error(server):
    server.reply = lambda path, body: says('{"probability_percent": 170}')
    provider = FreeGeminiProvider("k", {"helper": 15}, spare="helper")
    with pytest.raises(ValueError, match="less than or equal to 100"):
        await provider.extract("helper", LLMRequest(prompt="p", purpose="extract"), BinaryExtraction)


@pytest.mark.parametrize(
    ("answers", "asked", "pauses"),
    [
        ([says("7%")], ["strong"], []),
        ([BUSY, says("7%")], ["strong", "strong"], [180]),
        ([refuses("Minute"), says("7%")], ["strong", "strong"], [180]),
        ([refuses("Day"), says("7%")], ["strong", "spare"], []),
        ([BUSY] * 2 + [says("7%")], ["strong"] * 3, [180, 360]),
        ([BUSY] * 3 + [says("7%")], ["strong"] * 3 + ["spare"], [180, 360]),
        ([BUSY] * 5, ["strong"] * 3 + ["spare"] * 2, [180, 360, 60]),
    ],
)
async def test_who_answers_when_a_model_cannot(server, slept, answers, asked, pauses):
    queue = list(answers)
    server.reply = lambda path, body: queue.pop(0)
    provider = FreeGeminiProvider("k", {"strong": 5, "spare": 15}, spare="spare")
    ask = provider.complete("strong", LLMRequest(prompt="p", purpose="forecast"))
    if answers[-1] is BUSY:
        with pytest.raises(TransientLLMError):
            await ask
    else:
        assert await ask == "7%"
    assert [model_in(path) for path, _ in server.sent] == asked
    assert [pause for pause in slept if pause >= 60] == pauses


@pytest.mark.parametrize(
    ("answers", "asked"),
    [
        ([BUSY] + [says("7%")] * 3, ["strong"] * 4),
        ([BUSY] * 3 + [says("7%")] * 3, ["strong"] * 3 + ["spare"] * 3),
        ([refuses("Day")] + [says("7%")] * 3, ["strong"] + ["spare"] * 3),
    ],
)
async def test_three_questions_at_once_share_the_refusals(server, slept, answers, asked):
    queue = list(answers)
    server.reply = lambda path, body: queue.pop(0)
    provider = FreeGeminiProvider("k", {"strong": 5, "spare": 15}, spare="spare")
    request = LLMRequest(prompt="p", purpose="forecast")
    assert await asyncio.gather(*[provider.complete("strong", request) for _ in range(3)]) == ["7%"] * 3
    assert [model_in(path) for path, _ in server.sent] == asked


async def test_a_call_that_hangs_leaves_time_for_the_next_one(server, slept, caplog):
    done = threading.Event()

    def reply(path, body):
        if len(server.sent) < 3:  # the strong model, then the first call to the spare
            done.wait(20)
        return says("7%")

    server.reply = reply
    provider = FreeGeminiProvider("k", {"strong": 5, "spare": 15}, spare="spare")
    provider.FORECASTER_SECONDS = provider.HELPER_SECONDS = 1
    with caplog.at_level("INFO"):
        assert await provider.complete("strong", LLMRequest(prompt="p", purpose="forecast")) == "7%"
    done.set()
    assert [model_in(path) for path, _ in server.sent] == ["strong", "spare", "spare"]
    assert "spare answers in place of strong" in caplog.text


async def test_a_model_slow_to_say_busy_leaves_time_for_the_spare(server, slept):
    def reply(path, body):
        if model_in(path) == "spare":
            return says("7%")
        slept.append(305)
        return BUSY

    server.reply = reply
    provider = FreeGeminiProvider("k", {"strong": 5, "spare": 15}, spare="spare")
    assert await provider.complete("strong", LLMRequest(prompt="p", purpose="forecast:strong")) == "7%"
    assert [model_in(path) for path, _ in server.sent] == ["strong", "strong", "spare"]
    assert sum(slept) < SAMPLE_TIMEOUT_SECONDS


async def test_a_helper_does_not_wait_as_long(server, slept):
    server.reply = lambda path, body: BUSY if model_in(path) == "helper" else says('{"probability_percent": 7}')
    provider = FreeGeminiProvider("k", {"helper": 15, "spare": 15}, spare="spare")
    await provider.extract("helper", LLMRequest(prompt="p", purpose="extract"), BinaryExtraction)
    assert [model_in(path) for path, _ in server.sent] == ["helper", "helper", "spare"]


async def test_each_model_waits_for_its_own_turn(server, slept):
    server.reply = lambda path, body: says("7%")
    provider = FreeGeminiProvider("k", {"a": 5, "b": 5}, spare="b")
    await asyncio.gather(*[provider.complete(m, LLMRequest(prompt="p", purpose="forecast")) for m in "aaab"])
    assert slept == [pytest.approx(13, abs=2), pytest.approx(26, abs=4)]  # only the second and third call to a


async def test_what_exa_is_sent(server):
    pages = [{"url": "https://a.org", "id": "a", "title": "A", "text": "4.31"}, {"url": "https://b.org", "id": "b", "text": ""}]
    server.reply = lambda path, body: (200, {"results": pages if path == "/contents" else [], "requestId": "r"})
    assert await ExaSearcher("k", days=30).search("q") == []
    assert [(r.url, r.text) for r in await ExaSearcher("k").read(["https://a.org", "https://b.org"])] == [("https://a.org", "4.31")]
    (_, search), (_, read) = server.sent
    assert search["startPublishedDate"] == (dt.date.today() - dt.timedelta(days=30)).isoformat()
    assert (search["type"], search["numResults"]) == ("auto", 10)
    assert search["contents"] == {"highlights": {"query": "q", "maxCharacters": 1500}}
    assert read == {"urls": ["https://a.org", "https://b.org"], "text": {"maxCharacters": 10000}, "maxAgeHours": 1}


def question(body):
    return ForecastQuestion(
        title="Will the rate be above 4% on 31 January 2027?",
        body=body,
        question_type=QuestionType.BINARY,
        resolve_time="2027-01-31T00:00:00Z",
        url="https://www.metaculus.com/questions/1/",
    )


async def test_pages_named_in_the_question_are_read():
    exa = SimpleNamespace(read=mock.AsyncMock(return_value=["page"]))
    text = (
        "See [the rate](https://a.org/rate?x=1). Also https://a.org/rate?x=1, <https://www.metaculus.com/questions/2/>, "
        "[wiki](https://en.wikipedia.org/wiki/Rate_(bank)) and https://b.org/2. Then https://c.org/3"
    )
    assert await _read_named_pages(question(text), exa) == ["page"]
    exa.read.assert_awaited_once_with(["https://a.org/rate?x=1", "https://en.wikipedia.org/wiki/Rate_(bank)", "https://b.org/2"])
    assert await _read_named_pages(question("No link here."), exa) == []
    exa.read.side_effect = RuntimeError("down")
    assert await _read_named_pages(question("https://a.org"), exa) == []


@pytest.mark.parametrize(("broken", "works"), [(set(), True), ({"c1", "r1", "g1", "g2"}, True), ({"c1", "c2", "r1", "b1"}, False)])
async def test_failed_searches(broken, works):
    async def search(query):
        if query in broken:
            raise RuntimeError("402 out of credits")
        return []

    plan = QueryPlan(clause_queries=["c1", "c2"], recency_queries=["r1"], base_rate_queries=["b1"])
    gateway = mock.Mock(extract_structured=mock.AsyncMock(side_effect=[plan, FollowupQueries(followup_queries=["g1", "g2"])]))
    config = SimpleNamespace(gateway=gateway, research_config={"hops": 2})
    with mock.patch("research.strategies.ExaSearcher") as exa:
        exa.from_env.return_value.search = search
        if works:
            assert "Recency Results" in (await planned_research(question(""), config))["summary_report"]
        else:
            with pytest.raises(RuntimeError, match="Every search failed"):
                await planned_research(question(""), config)


async def test_a_whole_question(server, slept):
    def reply(path, body):
        if path == "/contents":
            return 200, {"requestId": "r", "results": [{"url": body["urls"][0], "id": "p", "title": "Bank", "text": "The rate is 4.31% today."}]}
        if path == "/search":
            found = {"url": f"https://news.org/{body['query']}", "id": "n", "title": body["query"], "highlights": ["Banks expect no change."]}
            return 200, {"requestId": "r", "results": [found]}
        wanted = body["generationConfig"].get("responseSchema", {}).get("properties", {})
        if "clause_queries" in wanted:
            return says(json.dumps({"clause_queries": ["c1", "c2", "c3"], "recency_queries": ["r1", "r2"], "base_rate_queries": ["b1"]}))
        if "followup_queries" in wanted:
            return says('{"followup_queries": ["g1", "g2", "g3"]}')
        if "probability_percent" in wanted:
            return says('{"probability_percent": 62}')
        return says("It stays above.\nProbability: 62%")

    server.reply = reply
    with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k", "EXA_API_KEY": "k"}, clear=True):
        gateway, _, _, forecasters = build_default_gateway(live=True)
        config = SimpleNamespace(
            gateway=gateway,
            forecast_config=DEFAULT_FORECAST_CONFIG | {"mix": one_of_each(forecasters), "quant": "none"},
            research_config={"news": "asknews", "hops": 2},
        )
        result = await strategy_for("ensemble").run(question("Decided by https://bank.org/rate."), config, PRIMITIVES["binary"])

    assert result.forecast == pytest.approx(0.62)
    searches = [body for path, body in server.sent if path == "/search"]
    assert len(searches) == 7  # the most a question may use
    assert ["startPublishedDate" in s for s in searches].count(True) == 2
    forecasts = [(model_in(path), body) for path, body in server.sent if "Probability" in json.dumps(body) and "responseSchema" not in body["generationConfig"]]
    assert sorted(model for model, _ in forecasts) == sorted(FREE_FORECASTERS.values())
    prompt = forecasts[0][1]["contents"][0]["parts"][0]["text"]
    assert prompt.index("The rate is 4.31% today.") < prompt.index("Banks expect no change.")
