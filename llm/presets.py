"""Default gateway wiring — the app's standard model configuration.

Shared by ``main.py`` (live forecasting) and ``scripts/run_experiment.py``
(replay) so both build identical gateways for a given ``live`` flag.
"""

from __future__ import annotations

import logging
import os

import httpx

from llm.gateway import GatewayConfig, LLMGateway, ModelConfig
from llm.providers import (
    OPENROUTER_URL,
    AnthropicProvider,
    FreeGeminiProvider,
    GeminiProvider,
    OpenAIProvider,
    OpenRouterProvider,
)

logger = logging.getLogger(__name__)

LIVE_MODEL = "gpt-5.5"
DRY_RUN_MODEL = "gpt-5.4-mini"
EXTRACT_MODEL = "gpt-5.4-mini"

# Dry-run tiers — cheap models for rehearsals and integration tests.
ANTHROPIC_DRY_RUN_MODEL = "claude-haiku-4-5"
ANTHROPIC_LIVE_MODEL = "claude-opus-4-8"

GEMINI_DRY_RUN_MODEL = "gemini-2.5-flash"
GEMINI_LIVE_MODEL = "gemini-3.5-flash"


# Fall 2026 leaderboard, points per question: Metaculus's own agent on gpt-6.1-sol 20.7 (116 questions),
# on claude-opus-5.5 17.9 (138), on gemini-4-neon 18.8 (22); its one-shot prompts with ready-made news 5 to 7.
ONE_AGENT = {"forecast": "openai/gpt-6.1-sol"}
THREE_AGENTS = ONE_AGENT | {
    "forecast:anthropic": "anthropic/claude-opus-5.6",
    "forecast:gemini": "google/gemini-4-neon",
}
HELPER = "openai/gpt-6-luna"
THREE_AGENTS_FROM_USD = 150.0  # the first donation is about $100 and has to last the season


def openrouter_agents(key: str) -> dict[str, str]:
    """One agent per question, three once the key holds enough credit for that."""
    response = httpx.get(
        f"{OPENROUTER_URL}/key", headers={"Authorization": f"Bearer {key}"}, timeout=30
    )
    response.raise_for_status()
    left = response.json()["data"].get("limit_remaining")
    print("OpenRouter credit left:", "no limit set" if left is None else f"${left:.2f}")  # logging starts later
    return THREE_AGENTS if left is not None and left >= THREE_AGENTS_FROM_USD else ONE_AGENT


def one_of_each(forecast_models: dict[str, str]) -> str:
    """One sample from each forecaster, in the notation of ``--fc mix=``."""
    return ",".join(f"{p.partition(':')[2] or 'openai'}:1" for p in forecast_models)


def _openrouter_gateway(key: str, live: bool) -> tuple[LLMGateway, str, str, dict[str, str]]:
    agents = openrouter_agents(key) if live else {"forecast": HELPER}
    models = agents | {"extract": HELPER, "decompose": HELPER}
    gateway = LLMGateway(
        GatewayConfig(
            providers={"openrouter": OpenRouterProvider(key, set(models.values()))},
            models={p: ModelConfig(m, provider="openrouter") for p, m in models.items()},
            max_concurrent=20,
        )
    )
    return gateway, agents["forecast"], HELPER, agents


# A free Google AI Studio key, limits read on 2026-12-25: 5 calls a minute and 20 a day for each forecaster,
# 15 and 500 for each helper. So 20 questions a day get all four forecasters, later ones the first helper.
FREE_FORECASTERS = {
    "forecast": "gemini-helium",
    "forecast:hydrogen": "gemini-4-hydrogen",
    "forecast:flash38": "gemini-3.8-flash",
    "forecast:flash36": "gemini-3.6-flash",
}
FREE_HELPERS = {"decompose": "gemini-3.5-flash-lite", "extract": "gemini-3.1-flash-lite"}


def _free_gateway(key: str) -> tuple[LLMGateway, str, str, dict[str, str]]:
    models = FREE_FORECASTERS | FREE_HELPERS
    per_minute = {m: 15 if p in FREE_HELPERS else 5 for p, m in models.items()}
    helper = FREE_HELPERS["decompose"]
    gateway = LLMGateway(
        GatewayConfig(
            providers={"gemini": FreeGeminiProvider(key, per_minute, spare=helper)},
            models={p: ModelConfig(m, provider="gemini") for p, m in models.items()},
            max_concurrent=100,  # each model waits for its own turn, one must not hold up another
        )
    )
    return gateway, FREE_FORECASTERS["forecast"], helper, FREE_FORECASTERS


def build_default_gateway(live: bool) -> tuple[LLMGateway, str, str, dict[str, str]]:
    """Build the standard gateway. Returns (gateway, forecast_model, decompose_model,
    forecast_models)."""
    openrouter_key = os.environ.get("OPENROUTER_API_KEY")
    if openrouter_key:
        return _openrouter_gateway(openrouter_key, live)
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if gemini_key and not os.environ.get("OPENAI_API_KEY"):
        return _free_gateway(gemini_key)

    forecast_model = LIVE_MODEL if live else DRY_RUN_MODEL
    decompose_model = forecast_model

    anthropic_model = ANTHROPIC_LIVE_MODEL if live else ANTHROPIC_DRY_RUN_MODEL
    gemini_model = GEMINI_LIVE_MODEL if live else GEMINI_DRY_RUN_MODEL

    providers: dict[str, object] = {
        "openai": OpenAIProvider(temperature_unsupported_models={LIVE_MODEL}),
    }

    # Providers beyond OpenAI are optional — missing keys/packages only
    # raise if a ``mix`` string actually references the family.
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    if anthropic_key:
        try:
            providers["anthropic"] = AnthropicProvider(
                api_key=anthropic_key,
                temperature_unsupported_models={ANTHROPIC_LIVE_MODEL},
            )
        except ImportError:
            logger.warning("Anthropic provider unavailable: package 'anthropic' not installed")
        except Exception as exc:
            logger.warning("Anthropic provider unavailable: %s", exc)
    else:
        logger.info("ANTHROPIC_API_KEY not set — Anthropic provider skipped")

    if gemini_key:
        try:
            providers["gemini"] = GeminiProvider(api_key=gemini_key)
        except ImportError:
            logger.warning("Gemini provider unavailable: package 'google-genai' not installed")
        except Exception as exc:
            logger.warning("Gemini provider unavailable: %s", exc)
    else:
        logger.info("GEMINI_API_KEY not set — Gemini provider skipped")

    models: dict[str, ModelConfig] = {
        "extract": ModelConfig(EXTRACT_MODEL, provider="openai"),
        "decompose": ModelConfig(decompose_model, provider="openai"),
        "forecast": ModelConfig(forecast_model, provider="openai"),
    }

    if "anthropic" in providers:
        models["forecast:anthropic"] = ModelConfig(anthropic_model, provider="anthropic")
    if "gemini" in providers:
        models["forecast:gemini"] = ModelConfig(gemini_model, provider="gemini")

    gateway = LLMGateway(
        GatewayConfig(
            providers=providers,  # type: ignore[arg-type]
            models=models,
            # Questions are forecast concurrently inside short tournament
            # windows — the semaphore is the only LLM concurrency bound.
            max_concurrent=20,
        )
    )

    forecast_models: dict[str, str] = {"forecast": forecast_model}
    if "forecast:anthropic" in models:
        forecast_models["forecast:anthropic"] = anthropic_model
    if "forecast:gemini" in models:
        forecast_models["forecast:gemini"] = gemini_model

    return gateway, forecast_model, decompose_model, forecast_models
