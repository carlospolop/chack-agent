"""Gateway call lines of agents inside the tool server reach the run's own log.

A tool-server process (here a child Python process) runs a real gateway relay
against a fake gateway, the way the websearcher's nested agent does. Its call
lines must come out of the parent backend's log with token counts and the
cached-token estimate, and never with the prompt.
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import textwrap

from chack_agent.backends import gemini_cli_backend
from chack_agent.backends.tool_process_log import (
    CALL_LOGGER_NAME,
    LINE_PREFIX,
    TOOL_PROCESS_LOG_ENV,
    ToolProcessCallLog,
)

_SECRET_PROMPT = "PROMPT-MARKER-never-logged"

_TOOL_SERVER = textwrap.dedent(
    """
    import json, sys, threading, urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from chack_agent.backends.tool_process_log import write_calls_to_file
    from chack_agent.backends.gemini_gateway_relay import GeminiGatewayRelay

    write_calls_to_file()
    tokens = iter([10_000, 11_500])

    class Gateway(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            body = json.dumps({"candidates": [], "usageMetadata": {
                "promptTokenCount": next(tokens), "candidatesTokenCount": 5}}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    marker = sys.argv[1]
    contents = [{"role": "user", "parts": [{"text": marker + " context " * 600}]}]
    with GeminiGatewayRelay(f"http://127.0.0.1:{server.server_address[1]}/", model="m") as relay:
        for turn in range(2):
            contents += [{"role": "model", "parts": [{"text": f"answer {turn}"}]},
                         {"role": "user", "parts": [{"text": "tool output " * 300}]}]
            request = urllib.request.Request(
                relay.base_url + "/v1beta/models/m:generateContent",
                data=json.dumps({"contents": contents}).encode(),
                headers={"content-type": "application/json", "x-goog-api-key": "k"}, method="POST")
            urllib.request.urlopen(request, timeout=10).read()
    server.shutdown()
    """
)


def _run_tool_server(path):
    env = {**os.environ, TOOL_PROCESS_LOG_ENV: str(path), "PYTHONPATH": os.getcwd()}
    env.pop("CHACK_GEMINI_RELAY_LOG_CALLS", None)  # the tool server's allowlisted env does not carry it
    subprocess.run([sys.executable, "-c", _TOOL_SERVER, _SECRET_PROMPT], env=env, check=True, timeout=60)


def _forwarded(caplog):
    return [r.getMessage() for r in caplog.records if r.name == CALL_LOGGER_NAME and LINE_PREFIX in r.getMessage()]


def test_tool_server_call_lines_reach_the_parent_log_with_estimates_and_no_prompt(tmp_path, caplog):
    path = tmp_path / "tool_process_calls.log"
    forwarder = ToolProcessCallLog(str(path))
    _run_tool_server(path)

    with caplog.at_level(logging.INFO, logger=CALL_LOGGER_NAME):
        assert forwarder.forward() == 2
        # Nothing is repeated twice.
        assert forwarder.forward() == 0

    lines = _forwarded(caplog)
    assert len(lines) == 2
    assert all("outcome=answered" in line for line in lines)
    assert "prompt_tokens=10000" in lines[0] and "estimated_cached_tokens=0" in lines[0]
    # The provider reported no cache; the second, growing prompt shows the relay's estimate.
    assert "cached_tokens=None" in lines[1] and "prompt_tokens=11500" in lines[1]
    estimate = int(lines[1].rsplit("estimated_cached_tokens=", 1)[1].split()[0])
    assert 0 < estimate <= 10_000
    assert _SECRET_PROMPT not in path.read_text() and _SECRET_PROMPT not in caplog.text


def test_only_complete_new_lines_are_repeated(tmp_path, caplog):
    path = tmp_path / "calls.log"
    path.write_text("an earlier run's line\n")
    forwarder = ToolProcessCallLog(str(path))
    with caplog.at_level(logging.INFO, logger=CALL_LOGGER_NAME):
        with open(path, "a") as handle:
            handle.write("Gemini gateway call outcome=answered\nGemini gateway call outc")
        assert forwarder.forward() == 1
        with open(path, "a") as handle:
            handle.write("ome=http_error\n")
        assert forwarder.forward() == 1

    assert _forwarded(caplog) == [
        LINE_PREFIX + "Gemini gateway call outcome=answered",
        LINE_PREFIX + "Gemini gateway call outcome=http_error",
    ]


def _executor(tmp_path):
    executor = gemini_cli_backend.GeminiCliExecutor.__new__(gemini_cli_backend.GeminiCliExecutor)
    executor._gemini_home = str(tmp_path / "home")
    os.makedirs(executor._gemini_home)
    executor._call_log = None
    executor._gemini_base_url = "http://127.0.0.1:9"
    executor._model_name = "m"
    executor._tools_config_json = ""
    executor._gemini_api_key = ""
    executor._build_env = lambda: {}
    return executor


def test_a_gateway_turn_repeats_the_tool_servers_lines_when_the_worker_collects_calls(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("CHACK_GEMINI_RELAY_LOG_CALLS", "1")
    executor = _executor(tmp_path)
    path = executor._gemini_mcp_env_map()[TOOL_PROCESS_LOG_ENV]
    assert os.path.dirname(path) == executor._gemini_home

    def turn(prompt, *, timeout_seconds, relay=None):
        # What the tool server the CLI started writes during the turn.
        with open(path, "a") as handle:
            handle.write("Gemini gateway call outcome=answered prompt_tokens=7 estimated_cached_tokens=0\n")
        return "done", [], None

    monkeypatch.setattr(executor, "_run_gemini_cli", turn)
    with caplog.at_level(logging.INFO, logger=CALL_LOGGER_NAME):
        assert executor._run_gemini_turn("q")[0] == "done"

    assert _forwarded(caplog) == [
        LINE_PREFIX + "Gemini gateway call outcome=answered prompt_tokens=7 estimated_cached_tokens=0"
    ]


def test_without_call_collection_the_tool_server_gets_no_log_file(tmp_path, monkeypatch):
    monkeypatch.delenv("CHACK_GEMINI_RELAY_LOG_CALLS", raising=False)
    executor = _executor(tmp_path)
    assert TOOL_PROCESS_LOG_ENV not in executor._gemini_mcp_env_map()
    assert executor._tool_process_call_log() is None
