"""A failed Codex run names its cause in the returned error and in one single-line ERROR record."""

from __future__ import annotations

import json
import logging
import os
import sys

import pytest

from chack_agent.backends import codex_backend
from chack_agent.backends.codex_backend import CodexExecutor

USAGE_LIMIT = "You've hit your usage limit. Visit https://chatgpt.com/settings/usage or try again at Dec 19th, 2026 4:13 AM."
NODE_NOTICE = [
    "(node:27405) [UNDICI-EHPA] Warning: EnvHttpProxyAgent is experimental, expect them to change at any time.",
    "(Use `node --trace-warnings ...` to show where the warning was created)",
]


def _executor() -> CodexExecutor:
    executor = object.__new__(CodexExecutor)
    executor._runtime_env_json = "{}"
    executor._uses_gateway_route = False
    executor._model_name = "gpt-6-sol"
    executor._model_provider = "codex"
    executor._codex_path = "codex"
    executor._codex_home = ""
    executor._thread_id = None
    executor._sub_action = ""
    executor._use_codex_access_token = False
    executor._daybreak_program = ""
    executor._output_schema_json = ""
    return executor


def _run_cli(monkeypatch, caplog, lines: list[str]):
    """Run the real Codex loop against a CLI that prints ``lines`` and exits 1."""
    executor = _executor()
    script = f"import sys\nfor line in {lines!r}:\n    print(line, flush=True)\nsys.exit(1)\n"
    monkeypatch.setattr(executor, "_build_command", lambda: [sys.executable, "-u", "-c", script])
    monkeypatch.setattr(executor, "_build_env", lambda: os.environ.copy())
    monkeypatch.setattr(executor, "_write_codex_explicit_mcp_env", lambda _env: None)
    monkeypatch.setattr(codex_backend, "log_event", lambda *_a, **_kw: None)
    with caplog.at_level(logging.ERROR, logger=codex_backend._LOGGER.name):
        output, _steps, _raw = executor._run_codex_once("hi", allow_api_key_fallback=False)
    records = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Codex CLI failure")]
    assert len(records) == 1
    return output, records[0]


def test_usage_limit_after_tool_events_is_the_logged_cause(monkeypatch, caplog):
    # The provider's error arrives after the stream's tool events; the log once led with the Node notice.
    tool = {"type": "item.started", "item": {"id": "item_0", "type": "mcp_tool_call", "tool": "get_units"}}
    output, record = _run_cli(monkeypatch, caplog, [
        *NODE_NOTICE,
        json.dumps({"type": "thread.started", "thread_id": "t1"}),
        json.dumps(tool),
        json.dumps({"type": "error", "message": USAGE_LIMIT}),
        json.dumps({"type": "turn.failed", "error": {"message": USAGE_LIMIT}}),
    ])

    assert "\n" not in record
    cause = record.split(" cause=", 1)[1].split(" thread_id=", 1)[0]
    assert cause == USAGE_LIMIT
    assert output.startswith(f"ERROR: Codex exec failed (exit=1): {USAGE_LIMIT}\n")


def test_cli_stderr_is_the_cause_when_no_error_event_came(monkeypatch, caplog):
    mcp_failure = ("ERROR codex_core::session: Failed to create session: required MCP servers failed to initialize: "
                   "chack_tools: handshaking with MCP server failed: connection closed")
    output, record = _run_cli(monkeypatch, caplog, [*NODE_NOTICE, mcp_failure])

    assert "\n" not in record
    assert f"cause={mcp_failure} thread_id=" in record
    assert "UNDICI" not in output.splitlines()[0]
    assert "MCP servers failed to initialize" in output.splitlines()[0]


def test_configuration_notices_never_hide_the_cause(monkeypatch, caplog):
    notices = [json.dumps({"type": "item.completed", "item": {"id": "i", "type": "error", "message": "`[features].multi_agent` is deprecated. " + "x" * 300}}),
               "Warning: -c/--config for model_reasoning_effort is deprecated. Use --effort <LEVEL>.",
               "Could not create otel exporter: failed to build OTLP metrics exporter"]
    failure = json.dumps({"type": "turn.failed", "error": {"message": USAGE_LIMIT}})
    _output, record = _run_cli(monkeypatch, caplog, [*notices, failure])
    assert f" cause={USAGE_LIMIT} thread_id=" in record

    # A rejected model is a cause, not a notice, although its message also says "is deprecated".
    caplog.clear()
    retired = "The model gpt-x is deprecated and no longer available."
    _output, record = _run_cli(monkeypatch, caplog, [
        *notices, json.dumps({"type": "error", "message": retired}), "ERROR codex_core::session: stream closed"])
    assert f" cause={retired} | ERROR codex_core::session: stream closed thread_id=" in record

    caplog.clear()
    _output, record = _run_cli(monkeypatch, caplog, notices[1:2])
    assert f" cause={notices[1]} thread_id=" in record


@pytest.mark.parametrize("lines", [[], NODE_NOTICE])
def test_failure_without_any_cause_says_so(monkeypatch, caplog, lines):
    output, record = _run_cli(monkeypatch, caplog, lines)

    assert " cause=- " in record
    assert output.startswith("ERROR: Codex exec failed (exit=1).\n")
