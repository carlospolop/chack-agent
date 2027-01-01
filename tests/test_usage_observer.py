from dataclasses import replace
import errno

import httpx
import openai
import pytest

from chack_agent.backends.content_filter import ProviderContentFilterError
from chack_agent.expected_failures import is_provider_refusal
from chack_agent.usage_observer import observe

from tests.test_run_lifecycle import (
    _IncompleteLiveCostChack,
    _LiveCostChack,
    _live_cost_config,
    isolated_run_state as isolated_run_state,
)


class _ProviderError(RuntimeError):
    """A provider adapter's explicitly typed decision."""

    _chack_provider_decision = True

    def __init__(self, message):
        super().__init__(message)
        self.body = {"message": message}


class _ResponseShapedLocalError(RuntimeError):
    """A local error that happens to expose response-like diagnostic fields."""

    def __init__(self):
        super().__init__("Local adapter crashed.")
        self.response = object()
        self.body = {"message": "Quota exceeded."}


def _provider_status_error(message):
    response = httpx.Response(429, request=httpx.Request("POST", "https://provider.test/v1/responses"))
    return openai.RateLimitError(
        f"Error code: 429 - {{'error': {{'message': {message!r}}}}}", response=response, body={"message": message}
    )


def _unlimited_config():
    config = _live_cost_config()
    return replace(config, agent=replace(config.agent, max_cost_usd=0.0))


def _run(chack_cls, config, session):
    return chack_cls(config).run(
        session,
        "do work",
        enable_self_critique=False,
        require_task_steps_manager_init_first=False,
    )


def test_observer_sees_each_model_call_priced_without_any_budget(isolated_run_state):
    events = []
    with observe(events.append):
        result = _run(_LiveCostChack, _unlimited_config(), "observed")

    assert events
    assert {(e.model, e.prompt_tokens, e.completion_tokens) for e in events} == {
        ("gpt-5.6-sol", 10_000_000, 1_000_000)
    }
    assert all(e.cost_usd is not None and e.cost_usd > 0 for e in events)
    assert result.output == "ACTUAL_FINAL_ANSWER_FROM_EXECUTOR"


def test_usage_of_a_run_that_fails_is_still_observed(isolated_run_state):
    events = []
    with observe(events.append), pytest.raises(TimeoutError, match="max cost budget"):
        _run(_IncompleteLiveCostChack, _live_cost_config(), "failing")

    assert sum(e.prompt_tokens for e in events) == 10_000_000
    assert sum(e.cost_usd for e in events) > 0


@pytest.mark.parametrize("error, level", [
    (TimeoutError("Agent run exceeded max runtime (60 minutes)."), "WARNING"),
    (_ProviderError("You've hit your usage limit."), "WARNING"),
    (_ProviderError("ERROR: Claude returned an error: You've hit your session limit · resets 4:40pm (UTC)"), "WARNING"),
    (_ProviderError("Claude AI usage limit reached|1767200000"), "WARNING"),
    (_ProviderError("Your credit balance is too low to access the Anthropic API."), "WARNING"),
    (_ProviderError("Selected model is at capacity. Please try a different model."), "WARNING"),
    (_ProviderError("This content was flagged for possible cybersecurity risk. If this seems wrong, rephrase."), "WARNING"),
    (ProviderContentFilterError(), "WARNING"),
    (_provider_status_error("You exceeded your current quota, please check your plan and billing details."), "WARNING"),
    (_provider_status_error("Failed to parse your usage limit reached filter."), "ERROR"),
    (_ResponseShapedLocalError(), "ERROR"),
    (ValueError("Quota exceeded."), "ERROR"),
    (RuntimeError("This content was flagged for possible cybersecurity risk. Handler crashed."), "ERROR"),
    (TimeoutError("Agent run exceeded max runtime and the execution thread did not stop in time."), "ERROR"),
    (TimeoutError("Agent run worker thread ended without returning a result."), "ERROR"),
    (TimeoutError("Failed to parse usage limit configuration."), "ERROR"),
    (RuntimeError("Failed to parse max runtime configuration."), "ERROR"),
    *((RuntimeError(text.format(marker)), "ERROR")
      for marker in (
          "Trusted Access for Cyber", "cybersecurity safety policy", "safeguards flagged this message",
          "this content was flagged for possible cybersecurity risk", "you've hit your usage limit",
          "usage limit reached", "session limit exceeded", "quota exceeded", "credit balance is too low",
          "selected model is at capacity",
      )
      for text in ("Failed to parse {} configuration.", "{} handler crashed")),
    (OSError(getattr(errno, "EDQUOT", errno.ENOSPC), "Disk quota exceeded"), "ERROR"),
])
def test_a_run_ended_by_its_budget_or_the_provider_is_logged_as_a_warning(isolated_run_state, caplog, error, level):
    class Executor:
        def invoke(self, _payload, context=None):
            raise error

    class FailingChack(_LiveCostChack):
        def _get_executor(self, *_args, **_kwargs):
            return Executor()

    with caplog.at_level("WARNING", logger="chack.agent"), pytest.raises(type(error)):
        _run(FailingChack, _unlimited_config(), "failing")
    [record] = [r for r in caplog.records if r.getMessage().startswith("Run failed")]
    assert (record.levelname, bool(record.exc_info)) == (level, level == "ERROR")
    assert f"{type(error).__name__}: {error}" in record.getMessage()


def test_a_failing_observer_never_breaks_the_run(isolated_run_state):
    def broken(_event):
        raise RuntimeError("ledger down")

    with observe(broken):
        result = _run(_LiveCostChack, _unlimited_config(), "broken-observer")

    assert result.output == "ACTUAL_FINAL_ANSWER_FROM_EXECUTOR"


def test_runs_outside_observe_report_nothing(isolated_run_state):
    events = []
    with observe(events.append):
        pass
    _run(_LiveCostChack, _unlimited_config(), "unobserved")
    assert events == []


def test_sdk_usage_keeps_gateway_charge_and_byok_upstream_cost_separate():
    from chack_agent.backends.sdk_run_hooks import report_response
    from chack_agent.live_cost_state import reset_active_usage_sink, set_active_usage_sink

    observations = []
    token = set_active_usage_sink(lambda *counters, details: observations.append((counters, details)))
    try:
        report_response("requested-model", {"model": "provider/actual-model", "usage": {
            "input_tokens": 400, "output_tokens": 80, "cost": 0.004,
            "is_byok": True, "cost_details": {"upstream_inference_cost": 0.021},
        }})
    finally:
        reset_active_usage_sink(token)

    [(counters, receipt)] = observations
    assert counters == ("provider/actual-model", 400, 80, 0, 0)
    assert receipt.provider_cost_usd == 0.004
    assert receipt.provider_upstream_cost_usd == 0.021
    assert receipt.cli_estimated_cost_usd is None


@pytest.mark.parametrize("error, refused", [
    (ProviderContentFilterError(), True),
    (_provider_status_error("This content was flagged for possible cybersecurity risk."), True),
    (_provider_status_error("You exceeded your current quota, please check your plan and billing details."), False),
    (_ProviderError("You've hit your usage limit."), False),
    (ValueError("This content was flagged for possible cybersecurity risk."), False),
])
def test_a_refusal_is_told_apart_from_spent_capacity_and_from_quoted_text(error, refused):
    assert is_provider_refusal(error) is refused
