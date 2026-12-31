"""Per-invocation turn ceilings on backends with a native turn limit."""
from __future__ import annotations

from functools import wraps
import threading
from typing import Any
from weakref import WeakValueDictionary


_LOCK_CREATION = threading.Lock()
_LOCKS: WeakValueDictionary = WeakValueDictionary()
_PAYLOAD_KEY = "max_turns_override"


def validate_turn_override(value: int | None) -> int | None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
        raise ValueError("max_turns_override must be a positive integer or None")
    return value


def effective_turn_limit(configured: int, override: int | None) -> int:
    limit = validate_turn_override(override)
    if limit is None:
        return configured
    return min(configured, limit) if configured > 0 else limit


def supports_turn_override(executor: Any) -> bool:
    return bool(getattr(executor.invoke, "supports_turn_budget_override", False))


def invoke_with_turn_override(executor, payload, *, context=None, max_turns_override=None):
    limit = validate_turn_override(max_turns_override)
    if limit is not None:
        if not supports_turn_override(executor):
            raise ValueError("This executor does not support a native per-invocation turn ceiling")
        payload = {**payload, _PAYLOAD_KEY: limit}
    return executor.invoke(payload, context=context)


def scoped_turn_override(attribute):
    """Keep a backend's own limit scoped to one serialized invocation.

    The backend declares its implementation field here. Callers use Chack's
    public override and never access executor state. Runs without an override
    share the lock so they cannot observe another run's temporary ceiling.
    """
    def decorate(invoke):
        @wraps(invoke)
        def bounded(self, payload, context=None):
            limit = validate_turn_override(payload.get(_PAYLOAD_KEY))
            with _LOCK_CREATION:
                lock = _LOCKS.get(id(self))
                if lock is None:
                    lock = threading.RLock()
                    _LOCKS[id(self)] = lock
            with lock:
                if limit is None:
                    return invoke(self, payload, context=context)
                original = getattr(self, attribute)
                try:
                    setattr(self, attribute, effective_turn_limit(original, limit))
                    clean_payload = {key: value for key, value in payload.items() if key != _PAYLOAD_KEY}
                    return invoke(self, clean_payload, context=context)
                finally:
                    setattr(self, attribute, original)
        bounded.supports_turn_budget_override = True
        return bounded
    return decorate
