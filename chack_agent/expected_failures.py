"""Failures that are the provider's or the caller's decision, not a defect.

They are logged as warnings, so an alert on ERROR records does not fire for
them. The caller still receives the same failed result or exception.
"""
from __future__ import annotations

import re

_LIMIT = r"(?:(?:usage|session|weekly) )?limit"
# Each alternative is the opening sentence of a provider message, matched from
# the start of the error up to the end of that sentence. An internal error that
# only mentions a limit or a policy is therefore never taken for a decision.
_PROVIDER_DECISION = re.compile(
    r"(?:(?:api )?error: |claude returned an error[:.] )*"
    r"(?:"
    # The provider's policy refused the request.
    r"this content was flagged for possible cybersecurity risk"
    r"|this request (?:was|has been) (?:blocked|flagged) (?:by|under) (?:our|the) cybersecurity safety policy"
    r"|(?:\S+ )?safeguards flagged this message(?: for [^.]{1,80})?"
    r"|provider content filter stopped the response"
    # The account or model has no capacity left.
    rf"|you(?:'ve|’ve| have) (?:hit|reached|exceeded) (?:your|the) {_LIMIT}"
    r"|you exceeded your current quota"
    rf"|(?:(?:the|your|claude ai) )?(?:usage|session) limit (?:has been )?(?:reached|exceeded)"
    r"|quota exceeded"
    r"|(?:your )?credit balance is (?:too )?low"
    r"|selected model is at capacity"
    r")"
    r"(?=\s*(?:$|[.,;·|(])| for \S| to access the )",
    re.IGNORECASE,
)


def _provider_message(error: object) -> str:
    """The provider's own message inside an SDK status error, else the error's text."""
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        nested = body.get("error")
        message = (nested if isinstance(nested, dict) else body).get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()
    return str(error or "").strip()


def is_provider_decision(error: object) -> bool:
    """Whether one provider error is a policy refusal or a spent allowance.

    Pass the error that ended the run, never captured output: a tool result can
    repeat any of these messages. Unknown wording is not a decision.
    """
    return _PROVIDER_DECISION.match(_provider_message(error)) is not None
