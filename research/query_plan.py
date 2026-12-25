"""QueryPlan and FollowupQueries — structured outputs for the v1 research pipeline."""

from __future__ import annotations

from pydantic import BaseModel

# A free Exa key holds $10 a month, 1,400 searches. Both contests ask about 230 questions a month,
# so a question may use 6 on average: up to 5 here and 2 more in the follow-up round.
DEFAULT_CLAUSE_CAP = 2
DEFAULT_RECENCY_CAP = 2
DEFAULT_BASE_RATE_CAP = 1
FOLLOWUP_CAP = 2


class QueryPlan(BaseModel):
    clause_queries: list[str]
    recency_queries: list[str]
    base_rate_queries: list[str]


class FollowupQueries(BaseModel):
    followup_queries: list[str]
