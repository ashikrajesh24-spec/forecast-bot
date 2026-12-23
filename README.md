# Forecasting bot

A bot for the [Metaculus FutureEval bot tournaments](https://www.metaculus.com/futureeval/). It is a changed copy of
[scuttlebot](https://github.com/rubicante/futureeval-2026-summer) by Alex Price (MIT license); [`NOTICE`](NOTICE)
lists the changes.

GitHub Actions runs `main.py` every 20 minutes ([`forecast.yaml`](.github/workflows/forecast.yaml)). It needs two
repository secrets: `METACULUS_TOKEN` and `OPENROUTER_API_KEY`.

With an OpenRouter key, one model researches each question itself (web search and page reading, 15 calls at most)
and then forecasts; three models do so while the key holds $150 or more. The reasoning is posted as a private
comment under the forecast. Without that key the bot works like the original, described below.

## How the original forecasts

An LLM decomposes the question into search queries: one per resolution
clause, a recency sweep, and a base-rate reference class. The queries go
to Exa and AskNews. One follow-up round covers gaps found in the first
results. The forecast is the median of samples from OpenAI, Anthropic,
and Gemini models. Errors decorrelate across families, and no family
holds a majority of samples.

Two paths specialize. Recurring financial-series questions (index
spreads, commodity prices, VIX, Treasury yields) are forecast from the
empirical volatility of the underlying series instead of LLM-elicited
distributions. When Polymarket or Manifold has a matching market, its
price is added to the research context as evidence.

Every run appends capture records: research context, per-sample model
attribution, code version, cost. Behavior changes ship behind config
knobs so score movements can be attributed to them later.

## Map

- `main.py`: forecast a tournament's open questions; `--submit` posts them
- `ARCHITECTURE.md`: standing constraints and design rationale
- `NOTICE`: provenance for this release snapshot

All entry points take `--help`. API keys go in `.env`.

## License

MIT
