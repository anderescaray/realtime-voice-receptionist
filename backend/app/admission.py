"""Single-process admission checks for browser calls."""

import time
from collections import deque
from collections.abc import Callable, Iterable
from datetime import datetime
from ipaddress import IPv6Network, ip_address

import httpx
from fastapi import HTTPException, Request

from app import config
from engine.store import MADRID


def normalise(address: str) -> str:
    """One spelling per address: a dual-stack socket reports IPv4 as ::ffff:a.b.c.d."""
    if "%" in address:
        raise ValueError(address)
    parsed = ip_address(address)
    return str(getattr(parsed, "ipv4_mapped", None) or parsed)


def is_proxy(peer: str) -> bool:
    for proxy in config.TRUSTED_PROXIES:
        try:
            if normalise(proxy) == normalise(peer):
                return True
        except ValueError:
            continue
    return False


def visitor_ip(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    if is_proxy(peer):
        # Same-host Caddy appends the direct client at the right edge.
        forwarded = request.headers.getlist("x-forwarded-for")
        if forwarded:
            peer = forwarded[-1].split(",")[-1].strip()
    try:
        return normalise(peer)
    except ValueError:
        raise HTTPException(403, "invalid_client") from None


def quota_key(ip: str) -> str:
    # Group IPv6 privacy addresses, but send the full visitor address to Cloudflare.
    return str(IPv6Network((ip, 64), strict=False)) if ":" in ip else ip


async def siteverify(token: str, ip: str) -> bool:
    async with httpx.AsyncClient(timeout=5) as client:
        response = await client.post(
            "https://challenges.cloudflare.com/turnstile/v0/siteverify",
            data={"secret": config.TURNSTILE_SECRET_KEY, "response": token, "remoteip": ip},
        )
        response.raise_for_status()
        result = response.json()
        return isinstance(result, dict) and result.get("success") is True


async def check_token(token: object, ip: str) -> None:
    if config.TURNSTILE_DISABLED:
        return
    if config.TURNSTILE_SECRET_KEY and isinstance(token, str) and 0 < len(token) <= 2048:
        try:
            # Cloudflare enforces single use. Verify every offer, never cache success.
            if await siteverify(token, ip):
                return
        except (httpx.HTTPError, ValueError):
            pass
    raise HTTPException(403, "turnstile_failed")


def clinic_now() -> datetime:
    return datetime.now(MADRID)


def unlimited() -> bool:
    return config.CALLS_PER_VISITOR_PER_DAY == 0 and config.TURNSTILE_DISABLED


def check_concurrent(visitor: str, active: Iterable[str]) -> None:
    """Refuse a call while too many are open. `active` has the visitor of each one."""
    if unlimited():
        return
    visitors = list(active)
    if (
        len(visitors) >= config.MAX_CONCURRENT_CALLS
        or visitors.count(visitor) >= config.CONCURRENT_CALLS_PER_VISITOR
    ):
        raise HTTPException(429, "too_many_calls")


class AttemptLimit:
    """Attempts per visitor in the last minute, whether or not they became a call."""

    WINDOW_SECS = 60

    def __init__(self, clock: Callable[[], float] = time.monotonic, capacity: int = 10000):
        self.clock = clock
        self.capacity = capacity
        self.recent: dict[str, deque[float]] = {}  # least recent visitor first

    def attempt(self, visitor: str) -> None:
        """Count this attempt, and refuse it if the visitor is over the limit."""
        if unlimited():
            return
        now = self.clock()
        while self.recent:
            oldest = next(iter(self.recent))
            if now - self.recent[oldest][-1] < self.WINDOW_SECS:
                break
            del self.recent[oldest]
        times = self.recent.pop(visitor, None)
        if times is None:
            # Fail closed, like the daily table: eviction would forget a busy visitor.
            if len(self.recent) >= self.capacity:
                raise HTTPException(429, "too_many_attempts")
            times = deque(maxlen=config.CALL_ATTEMPTS_PER_MINUTE)
        over = len(times) == times.maxlen and now - times[0] < self.WINDOW_SECS
        times.append(now)
        self.recent[visitor] = times
        if over:
            raise HTTPException(429, "too_many_attempts")


class DailyLimit:
    def __init__(self, clock: Callable[[], datetime] = clinic_now, capacity: int = 10000):
        self.clock = clock
        self.capacity = capacity
        self.day = None
        self.counts: dict[str, int] = {}

    def check(self, ip: str) -> datetime:
        """Return the Madrid admission time if there is quota."""
        now = self.clock().astimezone(MADRID)
        if unlimited():
            return now
        if self.day != now.date():
            self.day = now.date()
            self.counts.clear()
        count = self.counts.get(ip, 0)
        # Fail closed on budget: at capacity new visitors wait until Madrid midnight.
        # Eviction would allow a returning visitor to exceed the daily cap.
        if count >= config.CALLS_PER_VISITOR_PER_DAY or (
            not count and len(self.counts) >= self.capacity
        ):
            raise HTTPException(429, "daily_limit")
        return now

    def charge(self, ip: str) -> None:
        """Charge after session creation with no await since the last check."""
        if not unlimited():
            self.counts[ip] = self.counts.get(ip, 0) + 1
