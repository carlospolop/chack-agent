"""Failures that are the provider's or the caller's decision, not a defect.

They are logged as warnings, so an alert on ERROR records does not fire for
them. The caller still receives the same failed result or exception.
"""
from __future__ import annotations

import re

from openai import APIStatusError

_LIMIT = r"(?:(?:usage|session|weekly) )?limit"
# Each alternative is the opening sentence of a provider message, matched from
# the start of the error up to the end of that sentence. An internal error that
# only mentions a limit or a policy is therefore never taken for a decision.
_PREFIX = r"(?:(?:api ?)?error: |claude returned an error[:.] )*"
_END = r"(?=\s*(?:$|[.,;·|(])| for \S| to access the )"
# The provider's policy refused the request.
_REFUSAL = (
    r"(?:this content was flagged for possible cybersecurity risk"
    r"|this request (?:was|has been) (?:blocked|flagged) (?:by|under) (?:our|the) cybersecurity safety policy"
    r"|(?:\S+ )?safeguards flagged this message(?: for [^.]{1,80})?"
    r"|provider content filter stopped the response)"
)
# The account or model has no capacity left.
_CAPACITY = (
    rf"(?:you(?:'ve|’ve| have) (?:hit|reached|exceeded) (?:your|the) {_LIMIT}"
    r"|you exceeded your current quota"
    rf"|(?:(?:the|your|claude ai) )?(?:usage|session) limit (?:has been )?(?:reached|exceeded)"
    r"|quota exceeded"
    r"|(?:your )?credit balance is (?:too )?low"
    r"|selected model is at capacity)"
)
_PROVIDER_REFUSAL = re.compile(_PREFIX + _REFUSAL + _END, re.IGNORECASE)
_PROVIDER_DECISION = re.compile(f"{_PREFIX}(?:{_REFUSAL}|{_CAPACITY}){_END}", re.IGNORECASE)


def _provider_message(error: object, *, trusted_text: bool) -> str:
    """Return text only when its producer establishes that it came from a provider."""
    if isinstance(error, str):
        return error.strip() if trusted_text else ""
    if getattr(error, "_chack_provider_decision", False):
        return str(error or "").strip()
    body = getattr(error, "body", None)
    if (
        isinstance(error, APIStatusError)
        and isinstance(body, dict)
        and getattr(error, "response", None) is not None
    ):
        nested = body.get("error")
        message = (nested if isinstance(nested, dict) else body).get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()
    return ""


def is_provider_decision(error: object, *, trusted_text: bool = False) -> bool:
    """Whether one provider error is a policy refusal or a spent allowance.

    ``trusted_text`` is for text read directly from a provider boundary, such as
    Codex's terminal error event. Arbitrary exception text is not provenance: a
    local failure can quote a provider message. Unknown wording is not a decision.
    """
    return _PROVIDER_DECISION.match(
        _provider_message(error, trusted_text=trusted_text)
    ) is not None


def is_provider_refusal(error: object, *, trusted_text: bool = False) -> bool:
    """Whether a provider decision is a policy refusal; provenance works as in :func:`is_provider_decision`."""
    return _PROVIDER_REFUSAL.match(
        _provider_message(error, trusted_text=trusted_text)
    ) is not None
