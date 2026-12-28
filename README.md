# Forecasting bot

A bot for the [Metaculus FutureEval bot tournaments](https://www.metaculus.com/futureeval/). It is a changed copy of
[scuttlebot](https://github.com/rubicante/futureeval-2026-summer) by Alex Price (MIT license); [`NOTICE`](NOTICE)
lists the changes.

GitHub Actions runs `main.py` about every 30 minutes ([`forecast.yaml`](.github/workflows/forecast.yaml)). GitHub skips
most scheduled runs, so each run starts the next one. That needs an environment called `wait` with a wait timer of 30
minutes (Settings, Environments).

The bot needs the repository secret `METACULUS_TOKEN` and one of these two setups. Both post the reasoning as a private
comment under the forecast.

**Free:** the secrets `GEMINI_API_KEY` (Google AI Studio, free tier) and `EXA_API_KEY` ($10 of searches a month).
The bot works like the original below, with four Gemini models as forecasters and a small one as helper. It reads
the pages a question links to, uses at most 7 searches per question and keeps to Google's free limits: 20 calls a
day for each forecaster. Google counts a refused call too, so 8 to 20 questions a day get all four forecasters, later
ones the small model. When a model is busy, all questions wait for it in one line, 3 minutes and then 6. If it has
not answered after 17 minutes, the small model answers for it.

**With credit:** the secret `OPENROUTER_API_KEY` takes over from the two free keys. One model researches each
question itself (web search and page reading, 15 calls at most) and then forecasts; three models do so while the
key holds $150 or more.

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
