"""Failures that are the provider's or the caller's decision, not a defect.

They are logged as warnings, so an alert on ERROR records does not fire for
them. The caller still receives the same failed result or exception.
"""
from __future__ import annotations

_PROVIDER_DECISIONS = (
    # The provider's policy refused the request.
    "content was flagged for possible cybersecurity risk",
    "trusted access for cyber",
    "cybersecurity safety policy",
    "safeguards flagged this message",
    # The account or model has no capacity left.
    "usage limit",
    "session limit",
    "hit your limit",
    "quota exceeded",
    "credit balance",
    "selected model is at capacity",
)


def is_provider_decision(error: object) -> bool:
    """Whether one provider error is a policy refusal or a spent allowance.

    Pass the error that ended the run, never captured output: a tool result can
    mention any of these phrases.
    """
    text = str(error or "").casefold()
    return any(phrase in text for phrase in _PROVIDER_DECISIONS)
