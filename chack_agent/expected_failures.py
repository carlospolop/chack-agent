"""Failures that are the provider's or the caller's decision, not a defect.

They are logged as warnings, so an alert on ERROR records does not fire for
them. The caller still receives the same failed result or exception.
"""
from __future__ import annotations

import errno

_LOCAL_STORAGE_ERRNOS = {
    value
    for value in (getattr(errno, "EDQUOT", None), getattr(errno, "ENOSPC", None))
    if value is not None
}

_PROVIDER_DECISIONS = (
    # The provider's policy refused the request.
    "content was flagged for possible cybersecurity risk",
    "trusted access for cyber",
    "cybersecurity safety policy",
    "safeguards flagged this message",
    # The account or model has no capacity left. Keep the limit phrases in
    # decision form so an internal error about parsing a limit stays an error.
    "hit your usage limit",
    "hit the usage limit",
    "reached your usage limit",
    "exceeded your usage limit",
    "usage limit reached",
    "usage limit exceeded",
    "usage limit has been reached",
    "hit your session limit",
    "hit the session limit",
    "reached your session limit",
    "exceeded your session limit",
    "session limit reached",
    "session limit exceeded",
    "session limit has been reached",
    "hit your limit",
    "quota exceeded",
    "credit balance is low",
    "credit balance is too low",
    "insufficient credit balance",
    "credit balance depleted",
    "credit balance exhausted",
    "selected model is at capacity",
)


def is_provider_decision(error: object) -> bool:
    """Whether one provider error is a policy refusal or a spent allowance.

    Pass the error that ended the run, never captured output: a tool result can
    mention any of these phrases.
    """
    # Local storage exhaustion is a Chack/setup defect, not provider quota.
    if isinstance(error, OSError) and error.errno in _LOCAL_STORAGE_ERRNOS:
        return False
    text = str(error or "").casefold()
    return any(phrase in text for phrase in _PROVIDER_DECISIONS)
