"""Observe the token usage and estimated cost of agent runs while they run.

A caller wraps ``Chack.run`` in ``observe(callback)``; every model call of that
run (and of agents it starts) is then reported to ``callback`` as a
``UsageEvent`` as soon as the backend knows its usage. Backends that only learn
usage when their CLI exits report once, at the end. Events carry the delta since
the previous event, priced with the run's pricing table (``cost_usd`` is None
for an unpriced model). A callback that raises is logged and ignored.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterator, Optional


def reported_usd(value) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        amount = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return amount if math.isfinite(amount) and amount >= 0 else None


@dataclass(frozen=True)
class UsageDetails:
    """Optional data observed at the provider or CLI boundary."""

    provider_cost_usd: Optional[float] = None
    provider_upstream_cost_usd: Optional[float] = None
    cli_estimated_cost_usd: Optional[float] = None
    cache_write_1h_tokens: Optional[int] = None
    web_search_requests: int = 0
    usage_partial: bool = False
    usage_estimated: bool = False


@dataclass(frozen=True)
class UsageEvent:
    model: str
    prompt_tokens: int
    completion_tokens: int
    cached_prompt_tokens: int
    cache_write_tokens: int
    cost_usd: Optional[float]
    backend: str = ""
    pricing_source: str = ""
    details: UsageDetails = UsageDetails()


USAGE_COUNT_FIELDS = (
    "usage_calls", "estimated_usage_calls", "fallback_priced_calls", "unpriced_calls",
    "provider_cost_calls", "provider_upstream_cost_calls", "cli_estimated_cost_calls",
    "partial_usage_runs", "cache_write_1h_tokens", "web_search_requests",
)
USAGE_AMOUNT_FIELDS = ("provider_cost_microusd", "provider_upstream_cost_microusd", "cli_estimated_cost_microusd")
USAGE_DETAIL_FIELDS = USAGE_COUNT_FIELDS + USAGE_AMOUNT_FIELDS
_USAGE_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,159}")


def usage_label(value: object) -> str:
    return value if isinstance(value, str) and _USAGE_LABEL.fullmatch(value) else ""


class UsageRunDetails:
    """Collect per-execution coverage and cost provenance without retaining provider payloads."""

    def __init__(self) -> None:
        self.counters = Counter()
        self.models: set[str] = set()
        self.backends: set[str] = set()
        self.partial = False

    def add(self, event: UsageEvent) -> None:
        model = usage_label(getattr(event, "model", ""))
        backend = usage_label(getattr(event, "backend", ""))
        if backend:
            self.backends.add(backend)
            if model:
                self.models.add(model)
        self.counters["usage_calls"] += 1
        pricing = getattr(event, "pricing_source", "")
        if pricing == "fallback":
            self.counters["fallback_priced_calls"] += 1
        elif pricing == "unpriced":
            self.counters["unpriced_calls"] += 1
        details = getattr(event, "details", None)
        if details is None:
            return
        if details.usage_estimated:
            self.counters["estimated_usage_calls"] += 1
        self.partial |= details.usage_partial or details.usage_estimated
        self.counters["cache_write_1h_tokens"] += details.cache_write_1h_tokens or 0
        self.counters["web_search_requests"] += details.web_search_requests
        for name in ("provider_cost", "provider_upstream_cost", "cli_estimated_cost"):
            amount = reported_usd(getattr(details, f"{name}_usd"))
            if amount is not None and amount <= 1_000_000:
                self.counters[f"{name}_calls"] += 1
                self.counters[f"{name}_microusd"] += round(amount * 1_000_000)

    def counters_for_run(self, *, received_tokens: bool) -> dict[str, int]:
        counters = dict(self.counters)
        if self.partial or not received_tokens:
            counters["partial_usage_runs"] = 1
        return counters

    def backend(self, configured: str = "") -> str:
        return next(iter(self.backends)) if len(self.backends) == 1 else (
            "multiple" if self.backends else usage_label(configured)
        )

    def model(self, configured: str = "") -> str:
        return next(iter(self.models)) if len(self.models) == 1 else (
            ", ".join(sorted(self.models))[:160] if self.models else configured
        )


UsageObserver = Callable[[UsageEvent], None]

_OBSERVER: contextvars.ContextVar[Optional[UsageObserver]] = contextvars.ContextVar(
    "chack_usage_observer", default=None
)


def current_observer() -> Optional[UsageObserver]:
    return _OBSERVER.get()


def set_usage_observer(callback: Optional[UsageObserver]):
    return _OBSERVER.set(callback)


def reset_usage_observer(token) -> None:
    _OBSERVER.reset(token)


@contextlib.contextmanager
def observe(callback: Optional[UsageObserver]) -> Iterator[None]:
    token = set_usage_observer(callback)
    try:
        yield
    finally:
        reset_usage_observer(token)
