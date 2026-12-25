"""AskNewsSearcher — news article retrieval via AskNews SDK."""

from __future__ import annotations

import logging
import os

from asknews_sdk import AsyncAskNewsSDK

from common.token_bucket import TokenBucket
from research.result import ResearchResult

logger = logging.getLogger(__name__)


class AskNewsSearcher:
    # AskNews Pro plan: 1 request per 2 seconds, burst of 2, shared by all parallel questions
    _bucket = TokenBucket(rate=0.5, burst=2)

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    @classmethod
    def from_env(cls) -> AskNewsSearcher:
        key = os.getenv("ASKNEWS_API_KEY")
        if not key:
            raise RuntimeError("ASKNEWS_API_KEY not set")
        return cls(key)

    async def search(self, query: str) -> list[ResearchResult]:
        logger.debug("AskNews search: %s", query[:120])
        ask = AsyncAskNewsSDK(api_key=self.api_key, scopes={"news"})
        await self._bucket.acquire()
        hot = await ask.news.search_news(
            query=query,
            n_articles=6,
            return_type="both",
            strategy="latest news",
        )
        await self._bucket.acquire()
        historical = await ask.news.search_news(
            query=query,
            n_articles=10,
            return_type="both",
            strategy="news knowledge",
        )

        results: list[ResearchResult] = []
        seen: set[str] = set()
        for articles in (hot.as_dicts, historical.as_dicts):
            for a in articles or []:
                article_url = str(a.article_url)
                if article_url in seen:
                    continue
                seen.add(article_url)
                pub = a.pub_date.strftime("%B %d, %Y %I:%M %p")
                results.append(
                    ResearchResult(
                        title=a.eng_title,
                        url=article_url,
                        text=(
                            f"{a.summary}\n"
                            f"Original language: {a.language}\n"
                            f"Publish date: {pub}\n"
                            f"Source: {a.source_id}"
                        ),
                    )
                )
        result_list = sorted(results, key=lambda r: r.score or 0, reverse=True)
        logger.debug("AskNews: %d results for query: %s", len(result_list), query[:120])
        return result_list
