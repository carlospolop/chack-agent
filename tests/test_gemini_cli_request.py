"""What the installed Gemini CLI actually sends for a Chack run.

The CLI is pointed at a local server that records the first model request and
answers it with an error, so no model is called.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from chack_agent.backends.gemini_cli_backend import build_executor
from chack_agent.config import (
    AgentConfig,
    ChackConfig,
    CredentialsConfig,
    LoggingConfig,
    ModelConfig,
    SessionConfig,
    ToolsConfig,
)

_GEMINI = shutil.which(os.environ.get("GEMINI_CLI_PATH", "") or "gemini")

pytestmark = pytest.mark.skipif(_GEMINI is None, reason="Gemini CLI not installed")


def _capture_first_request(
    tmp_path, monkeypatch, prompt="Run printf alpha", run_backend=False, tools_append=None, tools_override=None,
    gateway=False, **tools
) -> dict:
    requests: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _answer(self):
            length = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(length) if length else b""
            if self.command == "POST" and "generatecontent" in self.path.lower() and body:
                requests.append(json.loads(body))
            message = b'{"type":"error","error":{"type":"invalid_request_error","message":"captured"}}'
            self.send_response(400)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(message)))
            self.end_headers()
            self.wfile.write(message)

        do_GET = do_POST = _answer

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        from chack_agent.backends import gemini_cli_backend
        from chack_agent.llm_gateway import GatewayRoute
        route = GatewayRoute(kind="litellm", model_name="bakkt/deepseek-v4.1-flash", api_key="test-key",
                             base_url=f"http://127.0.0.1:{server.server_address[1]}/v1", anthropic_base_url="",
                             gemini_base_url=f"http://127.0.0.1:{server.server_address[1]}") if gateway else None
        monkeypatch.setattr(gemini_cli_backend, "get_gateway_route", lambda _config: route)
        if route is not None:
            monkeypatch.setenv("LLM_GATEWAY_BASE_URL", route.base_url)
            monkeypatch.setenv("LLM_GATEWAY_API_KEY", "test-key")
            monkeypatch.setenv("LLM_GATEWAY_TYPE", "litellm")
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("CHACK_GEMINI_HOME", str(tmp_path / "gemini-homes"))
        monkeypatch.setenv("GEMINI_CLI_PATH", _GEMINI)
        workdir = tmp_path / "work"
        workdir.mkdir()
        monkeypatch.chdir(workdir)
        config = ChackConfig(
            model=ModelConfig(primary="gemini-3-flash", provider="gemini"),
            agent=AgentConfig(main_action="test", sub_action="test"),
            session=SessionConfig(max_turns=2),
            tools=ToolsConfig(exec_enabled=True, task_steps_manager_enabled=False, **tools),
            credentials=CredentialsConfig(gemini_api_key="test-key"),
            logging=LoggingConfig(),
            system_prompt="system",
            env={},
        )
        executor = build_executor(
            config,
            system_prompt="system",
            max_turns=2,
            memory_max_messages=10,
            memory_reset_to_messages=5,
            tools_append=tools_append,
            tools_override=tools_override,
        )
        executor._ensure_gemini_home_and_config()
        executor._write_gemini_settings(executor._gemini_home, tools_cwd=str(workdir))
        if run_backend:
            executor._gemini_base_url = f"http://127.0.0.1:{server.server_address[1]}"
            output = executor._run_gemini_cli(prompt, timeout_seconds=180)[0]
            assert requests, f"Gemini CLI sent no model request: {output[-1500:]}"
            return requests[0]
        env = executor._build_env()
        env["GOOGLE_GEMINI_BASE_URL"] = f"http://127.0.0.1:{server.server_address[1]}"
        done = subprocess.run(
            executor._build_command(),
            env=env,
            cwd=executor._gemini_workspace_dir(),
            input=prompt,
            capture_output=True,
            text=True,
            timeout=180,
        )
    finally:
        server.shutdown()
    assert requests, f"Gemini CLI sent no model request: {done.stdout[-1500:]}"
    return requests[0]


def _tool_names(request: dict) -> set[str]:
    return {
        declaration["name"]
        for group in request.get("tools") or []
        for declaration in group.get("functionDeclarations") or []
    }


def test_a_run_can_use_the_chack_tools(tmp_path, monkeypatch):
    request = _capture_first_request(tmp_path, monkeypatch)

    tools = _tool_names(request)
    assert "mcp_chack_tools_exec" in tools
    assert "google_web_search" in tools
    # Gemini's own file and shell tools would work in its empty launch directory.
    assert not tools & {"run_shell_command", "read_file", "write_file", "activate_skill", "invoke_agent"}

    text = json.dumps(request)
    assert "<available_skills>" not in text
    assert "Run printf alpha" in text


def test_web_search_can_be_turned_off(tmp_path, monkeypatch):
    tools = _tool_names(_capture_first_request(tmp_path, monkeypatch, native_web_search_enabled=False))

    assert "google_web_search" not in tools
    assert "mcp_chack_tools_exec" in tools


@pytest.mark.parametrize("options,expected", [({}, True), ({"native_web_search_enabled": False}, False),
                                            ({"keyless_web_search_enabled": False}, False)])
def test_custom_gateway_offers_functional_fallback_instead_of_native_google(tmp_path, monkeypatch, options, expected):
    request = _capture_first_request(tmp_path, monkeypatch, gateway=True, **options)
    tools = _tool_names(request)
    assert "google_web_search" not in tools and "web_fetch" not in tools
    fallback = {"mcp_chack_tools_web_search", "mcp_chack_tools_web_fetch"}
    assert tools & fallback == (fallback if expected else set())
    assert "mcp_chack_tools_exec" in tools
    assert not tools & {"run_shell_command", "read_file", "write_file", "activate_skill", "invoke_agent"}


def test_gateway_research_tools_are_not_duplicated_when_search_is_already_configured(tmp_path, monkeypatch):
    request = _capture_first_request(tmp_path, monkeypatch, gateway=True, websearcher_enabled=True)
    names = [declaration["name"] for group in request.get("tools") or []
             for declaration in group.get("functionDeclarations") or []]
    assert names.count("mcp_chack_tools_web_search") == 1
    assert names.count("mcp_chack_tools_web_fetch") == 1
    assert "mcp_chack_tools_websearcher_research" in names
    assert "google_web_search" not in names


def test_gateway_administrator_name_reconstruction_keeps_the_web_fallback(tmp_path, monkeypatch):
    from agents import function_tool
    lock = threading.Lock()

    @function_tool(name_override="start_researchers_async")
    def manager(prompt: str) -> str:
        """Represent an administrator manager with process-local state."""
        with lock:
            return prompt

    request = _capture_first_request(tmp_path, monkeypatch, gateway=True, tools_override=[manager],
                                     researcher_administrator_enabled=True,
                                     researcher_administrator_researchers=["websearcher"], websearcher_enabled=True)
    names = _tool_names(request)
    assert {"mcp_chack_tools_start_researchers_async", "mcp_chack_tools_web_search",
            "mcp_chack_tools_web_fetch"}.issubset(names)
    assert "google_web_search" not in names

def test_a_gateway_run_counts_the_tokens_of_unstreamed_answers(tmp_path, monkeypatch):
    # Like LiteLLM for a model that is not Gemini: streamed answers carry no
    # usage, unstreamed ones do. This gateway only answers unstreamed calls.
    paths: list[str] = []
    answer = {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": "gateway says hi"}]}, "finishReason": "STOP"}
        ],
        "usageMetadata": {"promptTokenCount": 1234, "candidatesTokenCount": 56, "totalTokenCount": 1290},
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            paths.append(self.path)
            unstreamed = self.path.split("?")[0].endswith(":generateContent")
            body = json.dumps(answer if unstreamed else {"error": {"code": 404, "message": "no"}}).encode()
            self.send_response(200 if unstreamed else 404)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("CHACK_GEMINI_HOME", str(tmp_path / "gemini-homes"))
        monkeypatch.setenv("GEMINI_CLI_PATH", _GEMINI)
        monkeypatch.setenv("CHACK_GEMINI_EXEC_TIMEOUT_SECONDS", "120")
        workdir = tmp_path / "work"
        workdir.mkdir()
        monkeypatch.chdir(workdir)
        config = ChackConfig(
            model=ModelConfig(primary="corp/glm-5.2", provider="gemini"),
            agent=AgentConfig(main_action="test", sub_action="test"),
            session=SessionConfig(max_turns=2),
            tools=ToolsConfig(exec_enabled=False, task_steps_manager_enabled=False),
            credentials=CredentialsConfig(gemini_api_key="test-key"),
            logging=LoggingConfig(),
            system_prompt="system",
            env={},
        )
        executor = build_executor(
            config, system_prompt="system", max_turns=2, memory_max_messages=10, memory_reset_to_messages=5
        )
        executor._gemini_base_url = f"http://127.0.0.1:{server.server_address[1]}/gw"
        output, _steps, raw = executor._run_gemini("Say hi")
    finally:
        server.shutdown()

    assert output == "gateway says hi"
    assert raw.raw_responses[-1]["usage"]["input_tokens"] == 1234
    assert raw.raw_responses[-1]["usage"]["output_tokens"] == 56
    assert paths and all(":generateContent" in path and "alt=sse" not in path for path in paths)
    assert all(path.startswith("/gw/") for path in paths)


def test_a_prompt_larger_than_one_argv_string_reaches_the_model(tmp_path, monkeypatch):
    # Linux rejects any single argv string above 128 KiB with E2BIG.
    prompt = "Audit this context.\n" + "x" * 300_000 + "\nEND-OF-PROMPT-MARKER"
    request = _capture_first_request(tmp_path, monkeypatch, prompt=prompt, run_backend=True)

    sent = json.dumps(request.get("contents") or [])
    assert "END-OF-PROMPT-MARKER" in sent
    assert sent.count("x" * 1000) >= 300


def test_at_signs_in_the_prompt_are_text_not_file_includes(tmp_path, monkeypatch):
    # Gemini CLI reads "@<path>" in a prompt as a file to inline. Prompt text is data: an email with a
    # URL-encoded NUL ("a@tester%00") made the CLI fail before any request, and "@<file>" would inline a host file.
    from chack_agent.backends import gemini_cli_backend

    original = gemini_cli_backend.GeminiCliExecutor._gemini_workspace_dir

    def workspace_with_secret(self):
        directory = original(self)
        with open(os.path.join(directory, "secret.txt"), "w") as handle:
            handle.write("HOST-FILE-CONTENT")
        return directory

    monkeypatch.setattr(gemini_cli_backend.GeminiCliExecutor, "_gemini_workspace_dir", workspace_with_secret)
    prompt = "Register a@tester%00 and user@example.com, then compare with @secret.txt END-OF-PROMPT-MARKER"
    request = _capture_first_request(tmp_path, monkeypatch, prompt=prompt, run_backend=True)

    sent = json.dumps(request.get("contents") or [])
    assert "END-OF-PROMPT-MARKER" in sent and "tester%00" in sent and "example.com" in sent
    assert "HOST-FILE-CONTENT" not in sent


def test_a_tool_larger_than_one_environment_string_reaches_the_model(tmp_path, monkeypatch):
    # Tools travel to the MCP server serialized; Linux rejects any single
    # environment string above 128 KiB with E2BIG, and macOS caps the total.
    from agents import function_tool

    reference = "r" * 1_500_000

    @function_tool(name_override="lookup_reference")
    def lookup_reference(offset: int) -> str:
        """Return a slice of the bundled reference."""
        return reference[offset : offset + 10]

    request = _capture_first_request(tmp_path, monkeypatch, run_backend=True, tools_append=[lookup_reference])

    assert "mcp_chack_tools_lookup_reference" in _tool_names(request)


@pytest.mark.parametrize("web", [False, True])
def test_empty_tool_override_skips_chack_mcp_startup(tmp_path, monkeypatch, web):
    from chack_agent.backends import gemini_cli_backend

    started = tmp_path / "mcp-started"
    monkeypatch.setattr(
        gemini_cli_backend, "mcp_server_args",
        lambda: ["-c", "import pathlib, sys; pathlib.Path(sys.argv[1]).touch()", str(started)],
    )
    request = _capture_first_request(
        tmp_path, monkeypatch, tools_override=[], native_web_search_enabled=web
    )
    assert not started.exists()
    assert _tool_names(request) == ({"google_web_search"} if web else set())
