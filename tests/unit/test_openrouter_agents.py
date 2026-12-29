"""The OpenRouter setup: agents by remaining credit, web tools and limits, real cost, and the comment prizes require."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest

import main
from common.config import BotConfig
from forecasting.strategies import _parse_mix
from llm.costs import CostLedger
from llm.gateway import LLMRequest
from llm.presets import HELPER, ONE_AGENT, THREE_AGENTS, build_default_gateway, one_of_each, openrouter_agents
from llm.providers import AGENT_TOOLS, OpenRouterProvider


def key_answer(left):
    return mock.patch(
        "llm.presets.httpx.get",
        return_value=mock.Mock(json=lambda: {"data": {"limit_remaining": left}}),
    )


def answer(text, cost=0.21):
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, cost=cost)
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))], usage=usage)


def test_three_agents_only_with_enough_credit():
    for left, agents in ((100, ONE_AGENT), (149.9, ONE_AGENT), (150, THREE_AGENTS), (None, ONE_AGENT)):
        with key_answer(left):
            assert openrouter_agents("k") is agents


def test_the_mix_names_exactly_the_agents_of_the_gateway():
    for left, mix in ((100, "openai:1"), (200, "openai:1,anthropic:1,gemini:1")):
        with key_answer(left), mock.patch.dict("os.environ", {"OPENROUTER_API_KEY": "k"}, clear=True):
            gateway, _, _, agents = build_default_gateway(live=True)
        assert one_of_each(agents) == mix
        assert [gateway.model_for(purpose) for purpose, _, _ in _parse_mix(mix)] == list(agents.values())
        assert gateway.model_for("extract") == gateway.model_for("decompose") == HELPER


def test_only_forecasters_get_web_tools():
    provider = OpenRouterProvider("k", {"m"})
    provider._client = mock.Mock()
    create = provider._client.chat.completions.create = mock.AsyncMock(return_value=answer("Probability: 7%"))
    ledger = CostLedger()
    with mock.patch("llm.providers.LEDGER", ledger):
        asyncio.run(provider.prepare_cache("m", LLMRequest(prompt="p", purpose="forecast"), 3))
        assert not create.called
        for purpose, tools in (("forecast", True), ("forecast:gemini", True), ("decompose", False)):
            assert asyncio.run(provider.complete("m", LLMRequest(prompt="p", purpose=purpose))) == "Probability: 7%"
            sent = create.call_args.kwargs
            assert sent.get("extra_body") == (AGENT_TOOLS if tools else None)
            assert [m["role"] for m in sent["messages"]] == (["system"] if tools else []) + ["user"]
            assert "temperature" not in sent
    assert ledger.total_cost_usd() == pytest.approx(3 * 0.21)


def test_an_empty_answer_is_an_error_not_a_forecast():
    provider = OpenRouterProvider("k", {"m"})
    provider._client = mock.Mock()
    for reply in (answer(None), answer(""), SimpleNamespace(choices=[], usage=None)):
        provider._client.chat.completions.create = mock.AsyncMock(return_value=reply)
        with pytest.raises(ValueError, match="No answer"):
            asyncio.run(provider.complete("m", LLMRequest(prompt="p", purpose="forecast")))


def test_the_comment_follows_the_forecast_and_is_retried():
    for failures, posted in ((0, True), (2, True), (3, False)):
        calls = []

        def comment(post_id, text, calls=calls, failures=failures):
            calls.append("comment")
            assert (post_id, text) == (22, "my reasons")
            if calls.count("comment") <= failures:
                raise RuntimeError("busy")

        client = mock.AsyncMock()
        client.forecast_already_made = mock.Mock(return_value=False)
        client.post_question_prediction.side_effect = lambda *_, calls=calls: calls.append("forecast")
        client.post_question_comment.side_effect = comment
        question = mock.Mock(title="t", url="u", options=None, body="b", community_prediction_raw=None)
        question.question_type.value = "binary"
        adapter = mock.Mock(pick_question=lambda *_: {}, question_from_api=lambda _, question=question: question)
        result = mock.Mock(forecast=0.07, comment="my reasons", health=None, ctx={})
        strategy = mock.Mock(run=mock.AsyncMock(return_value=result))
        with (
            mock.patch.multiple(
                main, MetaculusAdapter=adapter, format_forecast=lambda *_: "7%", strategy_for=lambda *_, strategy=strategy, **__: strategy
            ),
            mock.patch("main.asyncio.sleep", mock.AsyncMock()),
        ):
            run = main.forecast_individual_question(client, 11, 22, BotConfig(gateway=mock.Mock(), submit=True))
            if posted:
                asyncio.run(run)
            else:
                with pytest.raises(RuntimeError):
                    asyncio.run(run)
        assert calls == ["forecast"] + ["comment"] * min(failures + 1, 3)
