"""One sequential USD ledger for live caller, brain and judge requests."""

import json
import math

from scripts.call_costs import LLM_PER_MTOK

RATES = {**LLM_PER_MTOK, "claude-sonnet-5-5": (2, 10, 0.10, 2.5)}


class BudgetExceeded(RuntimeError):
    pass


class Meter:
    def __init__(self, client, limit):
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("Expected a finite positive USD limit")
        self.messages = self
        self.client = client
        self.limit = limit
        self.spent = 0.0

    async def create(self, **params):
        model = params["model"]
        if model not in RATES:
            raise BudgetExceeded(f"Unpriced model {model}")
        price_in, price_out, read, write = RATES[model]
        # Reserve one token per UTF-8 byte plus protocol overhead, all at the
        # higher write rate. Reject long-context pricing and unknown models.
        bound = 2048 + len(json.dumps(params, ensure_ascii=False).encode())
        reserve = (bound * write + params["max_tokens"] * price_out) / 1e6
        if bound > 100_000 or self.spent + reserve > self.limit:
            raise BudgetExceeded(f"USD {self.spent:.5f} spent, cannot reserve {reserve:.5f}")
        self.spent += reserve
        reply = await self.client.messages.create(**params)
        u = reply.usage
        cost = (
            u.input_tokens * price_in
            + u.output_tokens * price_out
            + (u.cache_read_input_tokens or 0) * read
            + (u.cache_creation_input_tokens or 0) * write
        ) / 1e6
        self.spent += cost - reserve
        return reply
