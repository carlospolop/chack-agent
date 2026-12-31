"""Exercise real CONNECT sockets, TLS bodies, fallback and shell-tool isolation."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shlex
import socket
import ssl
import subprocess
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import httpx
from chack_agent.backends.transient_retry import openai_http_client, openai_async_http_client
from chack_tools import model_proxy as mp
from chack_tools.config import ToolsConfig
from chack_tools.exec_tool import ExecTool


@pytest.fixture
def origin(tmp_path):
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                    "-keyout", str(key), "-out", str(cert), "-subj", "/CN=api.vendor.test",
                    "-addext", "subjectAltName=DNS:api.vendor.test,DNS:target.vendor.test,DNS:auth.openai.com,DNS:oauth2.googleapis.com"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    calls = []
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *args):
            pass
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            calls.append((self.path, body, self.headers.get("Authorization")))
            if self.path.startswith("/gemini/"):
                message = json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"text": "  complete evidence\n  "}]}}],
                                      "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(message)))
                self.end_headers()
                self.wfile.write(message)
                return
            if self.path.startswith("/native/"):
                message = b'{"error":{"type":"invalid_request_error","message":"captured model request"}}'
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(message)))
                self.end_headers()
                self.wfile.write(message)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            data = b'data: {"delta":"  evidence\\nkept  "}\n\ndata: [DONE]\n\n'
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            for part in (data[:17], data[17:]):
                self.wfile.write(part)
                self.wfile.flush()
        def do_GET(self):
            if self.headers.get("Upgrade", "").lower() == "websocket":
                self.send_response(101)
                self.send_header("Upgrade", "websocket")
                self.send_header("Connection", "Upgrade")
                self.end_headers()
                frame = self.rfile.read(8)
                self.wfile.write(frame)
                self.wfile.flush()
            else:
                self.send_error(400)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], str(cert), calls
    server.shutdown()
    server.server_close()


@contextmanager
def relay(origin_port, *, refuse=False):
    calls = []
    class Relay(mp.ModelRouter):
        async def _handle(self, reader, writer):
            remote_writer = None
            try:
                request = await reader.readuntil(b"\r\n\r\n")
                calls.append(request)
                if refuse == "accepted":
                    writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                    await writer.drain()
                    return
                if refuse:
                    writer.write(b"HTTP/1.1 503 Busy\r\nContent-Length: 0\r\n\r\n")
                    await writer.drain()
                    return
                remote_reader, remote_writer = await asyncio.open_connection("127.0.0.1", origin_port)
                writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                await writer.drain()
                await mp._bridge(reader, writer, remote_reader, remote_writer)
            finally:
                writer.close()
                if remote_writer:
                    remote_writer.close()
    server = Relay({})
    try:
        yield server.url, calls
    finally:
        server.close()


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for key in (*mp.PROXY_KEYS, mp.MODEL_PROXY_ENV, mp.TOOL_PROXY_ENV,
                "NAXUS_PROXY_TARGET_HOSTS", "CHACK_MODEL_EGRESS_PROTECTED_HOSTS", "CHACK_MODEL_EGRESS_CUSTOM_HOSTS"):
        monkeypatch.delenv(key, raising=False)
    yield
    with mp._LOCK:
        servers = list(mp._ROUTERS.values())
        mp._ROUTERS.clear()
    for server in servers:
        server.close()


@pytest.mark.parametrize("async_client", [False, True])
def test_model_clients_stream_identical_tls_evidence_through_the_relay(origin, monkeypatch, async_client):
    port, cert, calls = origin
    with relay(port) as (proxy, connections):
        monkeypatch.setenv(mp.MODEL_PROXY_ENV, proxy)
        monkeypatch.setenv("CHACK_MODEL_EGRESS_CUSTOM_HOSTS", "api.vendor.test")
        monkeypatch.setenv("SSL_CERT_FILE", cert)
        url = f"https://api.vendor.test:{port}/v1/responses"
        payload = b'{"input":"  preserve\\nall whitespace  ","stream":true}'
        if async_client:
            async def run():
                async with openai_async_http_client(logging.getLogger(), base_url=url) as client:
                    async with client.stream("POST", url, content=payload, headers={"Authorization": "Bearer fake-test"}) as response:
                        return b"".join([part async for part in response.aiter_bytes()])
            result = asyncio.run(run())
        else:
            with openai_http_client(logging.getLogger(), base_url=url) as client:
                with client.stream("POST", url, content=payload, headers={"Authorization": "Bearer fake-test"}) as response:
                    result = b"".join(response.iter_bytes())
        assert result == b'data: {"delta":"  evidence\\nkept  "}\n\ndata: [DONE]\n\n'
        assert calls == [("/v1/responses", payload, "Bearer fake-test")]
        assert len(connections) == 1
        totals = next(iter(mp._ROUTERS.values())).stats
        assert totals["relay_connections"] == 1
        assert totals["relay_sent_bytes"] > len(payload)
        assert totals["relay_received_bytes"] > len(result)
        # A CONNECT relay sees authority only; it receives neither HTTP credentials nor prompt.
        assert payload not in connections[0] and b"fake-test" not in connections[0]


@pytest.mark.parametrize("refused", [True, False])
def test_relay_failure_uses_original_route_before_sending_model_bytes(origin, monkeypatch, refused):
    port, cert, calls = origin
    with relay(port) as (original, original_calls), relay(port, refuse=refused) as (remote, remote_calls):
        if not refused:
            unused = socket.socket()
            unused.bind(("127.0.0.1", 0))
            remote = f"http://127.0.0.1:{unused.getsockname()[1]}"
            unused.close()
        monkeypatch.setenv(mp.MODEL_PROXY_ENV, remote)
        monkeypatch.setenv("CHACK_MODEL_EGRESS_CUSTOM_HOSTS", "api.vendor.test")
        # Original caller path is direct; map DNS only on that direct fallback.
        real_connection = mp.asyncio.open_connection
        async def connection(host, connection_port, **kwargs):
            if host == "api.vendor.test":
                host, connection_port = "127.0.0.1", port
            return await real_connection(host, connection_port, **kwargs)
        monkeypatch.setattr(mp.asyncio, "open_connection", connection)
        url = f"https://api.vendor.test:{port}/v1/responses"
        with httpx.Client(verify=ssl.create_default_context(cafile=cert), **mp.model_http_kwargs(url)) as client:
            assert client.post(url, content=b"exact-model-payload").status_code == 200
        assert [call[1] for call in calls] == [b"exact-model-payload"]
        assert len(remote_calls) == int(refused)
        assert not original_calls


def test_native_target_connections_keep_capture_proxy_and_tools_keep_original_environment(origin, monkeypatch):
    port, cert, calls = origin
    with relay(port) as (original, target_connections), relay(port) as (remote, model_connections):
        env = dict(os.environ, HTTPS_PROXY=original, NO_PROXY="api.vendor.test",
                   CHACK_MODEL_EGRESS_PROXY=remote, CHACK_MODEL_EGRESS_CUSTOM_HOSTS="api.vendor.test,target.vendor.test")
        native = mp.model_cli_environment(env)
        # Native web tools run in the CLI; a non-bypassed target still goes through capture.
        with httpx.Client(proxy=native["HTTPS_PROXY"], verify=ssl.create_default_context(cafile=cert)) as client:
            assert client.post(f"https://target.vendor.test:{port}/probe", content=b"target-evidence").status_code == 200
            assert client.post(f"https://api.vendor.test:{port}/v1/responses", content=b"model-input").status_code == 200
        assert len(target_connections) == len(model_connections) == 1
        for key, value in native.items():
            monkeypatch.setenv(key, value)
        # A real exec subprocess sees the original proxy and cannot accidentally inherit the model knob.
        command = f"{shlex.quote(sys.executable)} -c " + shlex.quote(
            "import json,os;print(json.dumps([os.getenv('HTTPS_PROXY'),os.getenv('NO_PROXY'),os.getenv('CHACK_MODEL_EGRESS_PROXY')]))")
        assert json.loads(ExecTool(ToolsConfig(exec_enabled=True)).run(command)) == [original, "api.vendor.test", None]
        assert env["HTTPS_PROXY"] == original


def test_a_provider_that_is_also_a_target_uses_the_original_route(origin, monkeypatch):
    port, cert, calls = origin
    with relay(port) as (original, target_connections), relay(port) as (remote, model_connections):
        env = dict(os.environ, HTTPS_PROXY=original, NO_PROXY="api.vendor.test",
                   CHACK_MODEL_EGRESS_PROXY=remote, CHACK_MODEL_EGRESS_CUSTOM_HOSTS="api.vendor.test",
                   NAXUS_PROXY_TARGET_HOSTS="vendor.test")
        native = mp.model_cli_environment(env)
        # Target exclusions keep the caller's original path, including its bypass list.
        real_connection = mp.asyncio.open_connection
        async def connection(host, connection_port, **kwargs):
            return await real_connection("127.0.0.1" if host == "api.vendor.test" else host, connection_port, **kwargs)
        monkeypatch.setattr(mp.asyncio, "open_connection", connection)
        with httpx.Client(proxy=native["HTTPS_PROXY"], verify=ssl.create_default_context(cafile=cert)) as client:
            assert client.post(f"https://api.vendor.test:{port}/probe", content=b"probe").status_code == 200
        assert not model_connections and not target_connections
        assert calls[0][1] == b"probe"


@pytest.mark.parametrize("verified", [False, True])
def test_unknown_gateways_and_invalid_relay_configuration_keep_original_transport(monkeypatch, origin, verified):
    port, cert, calls = origin
    with relay(port) as (original, original_calls):
        monkeypatch.setenv("HTTPS_PROXY", original)
        monkeypatch.setenv("SSL_CERT_FILE", cert)
        monkeypatch.setenv(mp.MODEL_PROXY_ENV, "http://8.8.8.8:8080" if verified else original)
        if verified:
            monkeypatch.setenv("CHACK_MODEL_EGRESS_CUSTOM_HOSTS", "api.vendor.test")
        with openai_http_client(logging.getLogger(), base_url="https://api.vendor.test") as client:
            assert client.post(f"https://api.vendor.test:{port}/v1/responses", content=b"unchanged").status_code == 200
        assert len(original_calls) == 1


def test_tls_upgrade_and_bidirectional_frames_pass_through_unmodified(origin, monkeypatch):
    port, cert, calls = origin
    with relay(port) as (remote, connections):
        router = mp.ModelRouter({"CHACK_MODEL_EGRESS_PROXY": remote,
                                 "CHACK_MODEL_EGRESS_CUSTOM_HOSTS": "api.vendor.test"})
        try:
            proxy = mp.urlsplit(router.url)
            with socket.create_connection((proxy.hostname, proxy.port), timeout=5) as raw:
                raw.sendall(f"CONNECT api.vendor.test:{port} HTTP/1.1\r\nHost: api.vendor.test:{port}\r\n\r\n".encode())
                reply = raw.recv(4096)
                assert reply.startswith(b"HTTP/1.1 200 ")
                with ssl.create_default_context(cafile=cert).wrap_socket(raw, server_hostname="api.vendor.test") as secure:
                    secure.sendall(b"GET /socket HTTP/1.1\r\nHost: api.vendor.test\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
                    answer = b""
                    while not answer.endswith(b"\r\n\r\n"):
                        answer += secure.recv(1)
                    assert answer.startswith(b"HTTP/1.1 101 ")
                    frame = b"\x82\x06\x00\xffdata"
                    secure.sendall(frame)
                    assert secure.recv(len(frame)) == frame
            assert len(connections) == 1
        finally:
            router.close()


@pytest.mark.parametrize("backend", ["codex", "claude", "gemini", "opencode"])
def test_installed_native_backend_sends_its_model_request_through_the_relay(backend, origin, tmp_path, monkeypatch):
    import importlib
    import shutil
    from chack_agent.config import AgentConfig, ChackConfig, CredentialsConfig, LoggingConfig, ModelConfig, SessionConfig, ToolsConfig
    executable = shutil.which(os.environ.get({"gemini": "GEMINI_CLI_PATH", "opencode": "OPENCODE_CLI_PATH"}.get(backend, ""), "") or backend)
    if executable is None:
        pytest.skip(f"{backend} CLI is not installed")
    port, cert, calls = origin
    for name in list(os.environ):
        if name.startswith(("CODEX_", "CLAUDE_", "OPENAI_", "ANTHROPIC_", "GEMINI_", "GOOGLE_", "LLM_GATEWAY_", "OPENCODE_")):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "isolated-home"))
    monkeypatch.setenv("CHACK_EXEC_CWD", str(tmp_path))
    monkeypatch.setenv("CHACK_DISABLE_CODEX_NATIVE_WEB", "1")
    monkeypatch.setenv("SSL_CERT_FILE", cert)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", cert)
    monkeypatch.setenv("NODE_EXTRA_CA_CERTS", cert)
    for key in ("CHACK_CODEX_HOME_BASE", "CHACK_CLAUDE_HOME_BASE", "CHACK_GEMINI_HOME", "CHACK_OPENCODE_HOME_BASE"):
        monkeypatch.setenv(key, str(tmp_path / key.lower()))
    for key in ("CHACK_CODEX_EXEC_TIMEOUT_SECONDS", "CHACK_CLAUDE_EXEC_TIMEOUT_SECONDS", "CHACK_GEMINI_EXEC_TIMEOUT_SECONDS", "CHACK_OPENCODE_EXEC_TIMEOUT_SECONDS"):
        monkeypatch.setenv(key, "45")
    monkeypatch.setenv("GEMINI_CLI_PATH", executable if backend == "gemini" else "/unused")
    monkeypatch.setenv("OPENCODE_CLI_PATH", executable if backend == "opencode" else "/unused")
    endpoint = f"https://api.vendor.test:{port}/native"
    monkeypatch.setenv("OPENAI_BASE_URL", endpoint)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", endpoint)
    monkeypatch.setenv("CLAUDE_CODE_MAX_RETRIES", "0")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.chdir(tmp_path)
    modules = {"codex": "codex", "claude": "claude_code", "gemini": "gemini_cli", "opencode": "opencode_cli"}
    module = importlib.import_module(f"chack_agent.backends.{modules[backend]}_backend")
    model = {"codex": "gpt-5.4", "claude": "claude-haiku-5-5", "gemini": "gemini-3-flash", "opencode": "gpt-5.4"}[backend]
    from chack_agent import model_aliases, llm_gateway
    monkeypatch.setattr(model_aliases, "_load_remote_aliases", lambda: None)
    credentials = CredentialsConfig(openai_api_key="fake-test-key", anthropic_api_key="sk-ant-test", gemini_api_key="fake-test-key")
    if backend == "codex":
        credentials = CredentialsConfig(llm_gateway_type="custom", llm_gateway_base_url=endpoint,
                                        llm_gateway_api_key="fake-test-key")
        monkeypatch.setattr(llm_gateway, "gateway_catalog", lambda *args, **kwargs: {})
    config = ChackConfig(model=ModelConfig(primary=model, provider=backend, api_key_type="gateway" if backend == "codex" else ""),
                         agent=AgentConfig(main_action="test", sub_action="egress"),
                         session=SessionConfig(max_turns=1, long_term_memory_enabled=False),
                         tools=ToolsConfig(exec_enabled=False, task_steps_manager_enabled=False, native_web_search_enabled=False),
                         credentials=credentials,
                         logging=LoggingConfig(), system_prompt="Answer briefly.", env={})
    with relay(port) as (remote, connections):
        monkeypatch.setenv(mp.MODEL_PROXY_ENV, remote)
        monkeypatch.setenv("CHACK_MODEL_EGRESS_CUSTOM_HOSTS", "api.vendor.test")
        executor = module.build_executor(config, system_prompt="Answer briefly.", max_turns=1, memory_max_messages=2, memory_reset_to_messages=1)
        if backend == "codex":
            executor._ensure_codex_home_and_config()
            result = executor._run_codex_once("Reply with OK.", allow_api_key_fallback=False)
        elif backend == "claude":
            result = executor._run_claude_once("Reply with OK.")
        elif backend == "gemini":
            executor._gemini_base_url = endpoint
            result = executor._run_gemini_cli("Reply with OK.", timeout_seconds=45)
        else:
            result = executor._run_opencode("Reply with OK.")
        assert calls, f"{backend} sent no model request: {str(result[0])[-800:]}"
        assert any("api.vendor.test" in connection.decode() for connection in connections)
        assert all(body for path, body, auth in calls)


def test_lowercase_empty_proxy_values_preserve_the_callers_direct_route(origin, monkeypatch):
    port, cert, calls = origin
    with relay(port) as (unused_proxy, unused_connections), relay(port) as (remote, remote_connections):
        env = dict(os.environ, HTTPS_PROXY=unused_proxy, https_proxy="", NO_PROXY="vendor.test", no_proxy="",
                   CHACK_MODEL_EGRESS_PROXY=remote, CHACK_MODEL_EGRESS_CUSTOM_HOSTS="api.vendor.test")
        native = mp.model_cli_environment(env)
        with httpx.Client(proxy=native["HTTPS_PROXY"], verify=ssl.create_default_context(cafile=cert)) as client:
            assert client.post(f"https://api.vendor.test:{port}/v1/responses", content=b"model").status_code == 200
        assert len(remote_connections) == 1 and not unused_connections


@contextmanager
def http_origin():
    import gzip
    calls = []
    answer = gzip.compress(b"  exact target evidence\n" * 10)
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *args):
            pass
        def do_POST(self):
            if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
                body = b""
                while size := int(self.rfile.readline().strip(), 16):
                    body += self.rfile.read(size)
                    self.rfile.read(2)
                self.rfile.read(2)
            else:
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            calls.append((self.path, body, self.headers.get("Authorization"), self.headers.get("Proxy-Authorization")))
            self.send_response(200)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)
            self.wfile.flush()
        do_GET = do_POST
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", calls, answer
    finally:
        server.shutdown()
        server.server_close()


def test_plain_http_keeps_proxy_auth_bypass_streams_and_origin_changes_on_a_persistent_connection(monkeypatch):
    import base64
    with http_origin() as (capture, captured, answer), http_origin() as (direct, direct_calls, direct_answer):
        original = capture.replace("http://", "http://proxy-user:pass%20word@")
        env = dict(os.environ, HTTP_PROXY=original, NO_PROXY="127.0.0.1", CHACK_MODEL_EGRESS_PROXY=capture)
        native = mp.model_cli_environment(env)
        with httpx.Client(proxy=native["HTTP_PROXY"], trust_env=False) as client:
            for name in ("first.target.test", "second.target.test"):
                with client.stream("POST", f"http://{name}/probe", content=iter([b"bounded-", b"payload"]),
                                   headers={"Authorization": "Bearer target-test"}) as response:
                    assert b"".join(response.iter_raw()) == answer
            with client.stream("POST", direct + "/local", content=b"local-model-request") as response:
                assert b"".join(response.iter_raw()) == direct_answer
        auth = "Basic " + base64.b64encode(b"proxy-user:pass word").decode()
        assert captured == [("http://first.target.test/probe", b"bounded-payload", "Bearer target-test", auth),
                            ("http://second.target.test/probe", b"bounded-payload", "Bearer target-test", auth)]
        assert direct_calls == [("/local", b"local-model-request", None, None)]
        assert not next(iter(mp._ROUTERS.values())).stats["relay_connections"]


def test_gemini_gateway_model_calls_use_relay_even_when_api_is_in_original_no_proxy(origin, monkeypatch):
    from chack_agent.backends.gemini_gateway_relay import GeminiGatewayRelay
    port, cert, calls = origin
    with relay(port) as (remote, connections):
        monkeypatch.setenv(mp.MODEL_PROXY_ENV, remote)
        monkeypatch.setenv("CHACK_MODEL_EGRESS_CUSTOM_HOSTS", "api.vendor.test")
        monkeypatch.setenv("NO_PROXY", "api.vendor.test")
        monkeypatch.setenv("SSL_CERT_FILE", cert)
        payload = b'{"contents":[{"role":"user","parts":[{"text":"  unchanged prompt\\n  "}]}]}'
        with GeminiGatewayRelay(f"https://api.vendor.test:{port}/gemini", request_timeout_seconds=2) as gateway:
            with httpx.Client(trust_env=False) as client:
                response = client.post(gateway.base_url + "/v1beta/models/model:generateContent", content=payload)
                assert response.status_code == 200
                assert response.json()["candidates"][0]["content"]["parts"][0]["text"] == "  complete evidence\n  "
        assert len(connections) == 1
        assert len(calls) == 1 and calls[0][1] == payload


def test_listener_startup_failure_keeps_original_sdk_transport(origin, monkeypatch):
    port, cert, calls = origin
    with relay(port) as (original, connections):
        monkeypatch.setenv(mp.MODEL_PROXY_ENV, original)
        monkeypatch.setenv("HTTPS_PROXY", original)
        monkeypatch.setenv("SSL_CERT_FILE", cert)
        monkeypatch.setenv("CHACK_MODEL_EGRESS_CUSTOM_HOSTS", "api.vendor.test")
        def unavailable(environ):
            raise RuntimeError("no thread capacity")
        monkeypatch.setattr(mp, "ModelRouter", unavailable)
        with openai_http_client(logging.getLogger(), base_url="https://api.vendor.test") as client:
            assert client.post(f"https://api.vendor.test:{port}/v1/responses", content=b"retained").status_code == 200
        assert calls[0][1] == b"retained" and len(connections) == 1


def test_actual_mcp_exec_uses_original_capture_route_and_removes_model_settings():
    from pathlib import Path
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from chack_agent.backends.mcp_server_launch import mcp_server_args
    with http_origin() as (capture, captured, answer):
        env = dict(os.environ, HTTP_PROXY=capture, NO_PROXY="api.vendor.test", CHACK_MODEL_EGRESS_PROXY=capture,
                   CHACK_TOOLS_CONFIG_JSON='{"exec_enabled":true}', CHACK_ALLOWED_TOOLS_JSON='["exec"]',
                   CHACK_REQUIRE_TASK_STEPS_MANAGER_INIT_FIRST="0", CHACK_MODEL_PROVIDER="codex")
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        native = mp.model_cli_environment(env)
        code = ("import os,json,gzip,urllib.request;body=gzip.decompress(urllib.request.urlopen('http://target.vendor.test/probe').read());"
                "print(json.dumps([os.getenv('HTTP_PROXY'),os.getenv('CHACK_MODEL_EGRESS_PROXY'),body.decode()]))")
        command = shlex.quote(sys.executable) + " -c " + shlex.quote(code)
        async def run():
            server = StdioServerParameters(command=sys.executable, args=mcp_server_args(), env=native)
            async with stdio_client(server) as streams:
                async with ClientSession(*streams) as session:
                    await session.initialize()
                    result = await asyncio.wait_for(session.call_tool("exec", {"command": command}), timeout=20)
                    return json.loads(result.content[0].text)["result"]
        assert asyncio.run(run()) == [capture, None, "  exact target evidence\n" * 10]
        assert len(captured) == 1 and captured[0][0] == "http://target.vendor.test/probe"
        assert not next(iter(mp._ROUTERS.values())).stats["relay_connections"]


def test_a_failure_after_tunnel_acceptance_is_not_replayed_on_another_route(origin, monkeypatch):
    port, cert, calls = origin
    with relay(port, refuse="accepted") as (remote, connections):
        monkeypatch.setenv(mp.MODEL_PROXY_ENV, remote)
        monkeypatch.setenv("CHACK_MODEL_EGRESS_CUSTOM_HOSTS", "api.vendor.test")
        attempted_original = []
        actual_connect = mp.asyncio.open_connection
        async def connect(host, *args, **kwargs):
            if host == "api.vendor.test":
                attempted_original.append(host)
            return await actual_connect(host, *args, **kwargs)
        monkeypatch.setattr(mp.asyncio, "open_connection", connect)
        url = f"https://api.vendor.test:{port}/v1/responses"
        with httpx.Client(verify=ssl.create_default_context(cafile=cert), **mp.model_http_kwargs(url)) as client:
            with pytest.raises(httpx.TransportError):
                client.post(url, content=b"never-duplicate")
        assert len(connections) == 1 and not attempted_original and not calls


@pytest.mark.parametrize("auth_host", ["auth.openai.com", "oauth2.googleapis.com"])
def test_native_authentication_uses_original_route_while_model_traffic_uses_relay(origin, monkeypatch, auth_host):
    port, cert, calls = origin
    with relay(port) as (remote, connections):
        env = dict(os.environ, CHACK_MODEL_EGRESS_PROXY=remote, CHACK_MODEL_EGRESS_CUSTOM_HOSTS="api.vendor.test")
        native = mp.model_cli_environment(env)
        actual_connect = mp.asyncio.open_connection
        original_auth = []
        async def connect(host, connection_port, **kwargs):
            if host == auth_host:
                original_auth.append(host)
                host, connection_port = "127.0.0.1", port
            return await actual_connect(host, connection_port, **kwargs)
        monkeypatch.setattr(mp.asyncio, "open_connection", connect)
        with httpx.Client(proxy=native["HTTPS_PROXY"], verify=ssl.create_default_context(cafile=cert)) as client:
            assert client.post(f"https://{auth_host}:{port}/oauth/token", content=b"refresh_token=fake").status_code == 200
            assert client.post(f"https://api.vendor.test:{port}/v1/responses", content=b"model-payload").status_code == 200
        assert original_auth == [auth_host]
        assert len(connections) == 1 and b"api.vendor.test" in connections[0]
        assert [call[1] for call in calls] == [b"refresh_token=fake", b"model-payload"]


@pytest.mark.parametrize("connection_state", ["tunnel", "partial_headers"])
def test_process_exit_closes_cached_router_connections(connection_state):
    """Exit callbacks must drain live router tasks before daemon threads are torn down."""
    import textwrap

    script = textwrap.dedent(r'''
        import atexit
        import gc
        import logging
        import socket
        import sys
        import time
        from urllib.parse import urlsplit
        from chack_tools import model_proxy as mp

        logging.basicConfig(level=logging.INFO)
        origin = socket.socket()
        origin.bind(("127.0.0.1", 0))
        origin.listen()
        origin.settimeout(3)
        proxy = urlsplit(mp.model_proxy_url({"CHACK_MODEL_EGRESS_PROXY": "http://127.0.0.1:1"}))
        router = next(iter(mp._ROUTERS.values()))
        client = socket.create_connection((proxy.hostname, proxy.port), timeout=3)
        remote = None
        if sys.argv[1] == "tunnel":
            port = origin.getsockname()[1]
            client.sendall(f"CONNECT 127.0.0.1:{port} HTTP/1.1\r\nHost: local\r\n\r\n".encode())
            assert client.recv(4096).startswith(b"HTTP/1.1 200 ")
            remote, _ = origin.accept()
            remote.settimeout(3)
        else:
            client.sendall(b"CONNECT 127.0.0.1:")
        deadline = time.monotonic() + 3
        while not router._active and time.monotonic() < deadline:
            time.sleep(0.005)
        assert router._active == 1, "router did not accept the test connection"
        atexit._run_exitfuncs()
        assert not router._thread.is_alive(), "exit left the model router thread running"
        assert client.recv(1) == b"", "exit did not close the client connection"
        if remote:
            assert remote.recv(1) == b"", "exit did not close the upstream connection"
            remote.close()
        client.close()
        origin.close()
        gc.collect()
    ''')
    completed = subprocess.run([sys.executable, "-c", script, connection_state], capture_output=True,
                               text=True, timeout=15)
    assert completed.returncode == 0, completed.stderr
    assert "Task was destroyed but it is pending" not in completed.stderr


@pytest.mark.parametrize("half_closed", [False, True])
@pytest.mark.parametrize("finish", ["eof", "cancel", "reset"])
def test_router_keeps_detached_tunnel_tasks_alive_until_completion(monkeypatch, half_closed, finish):
    """A disconnected protocol must not let GC finalize a still-draining handler."""
    import gc
    import weakref

    class Writer:
        def __init__(self):
            self.closed = False
            self.data = bytearray()
        def write(self, data):
            self.data.extend(data)
        async def drain(self):
            pass
        def can_write_eof(self):
            return True
        def write_eof(self):
            pass
        def close(self):
            self.closed = True

    async def run():
        router = mp.ModelRouter({})
        loop = asyncio.get_running_loop()
        errors = []
        previous_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda loop, context: errors.append(context["message"]))
        client_writer, upstream_writer = Writer(), Writer()
        refs = []
        async def tunnel(*args, **kwargs):
            reader = asyncio.StreamReader()
            refs.append(weakref.ref(reader))
            return reader, upstream_writer
        monkeypatch.setattr(mp, "_tunnel", tunnel)
        reader = asyncio.StreamReader()
        reader.feed_data(b"CONNECT local.test:443 HTTP/1.1\r\n\r\n")
        if half_closed:
            reader.feed_eof()
        refs.append(weakref.ref(reader))
        # Exercise the callback actually registered with asyncio.start_server.
        entrypoint = router._server._protocol_factory()._client_connected_cb
        task = asyncio.create_task(entrypoint(reader, client_writer))
        task_ref = weakref.ref(task)
        del task, reader
        try:
            for _ in range(10):
                await asyncio.sleep(0)
            assert router._active == 1
            assert client_writer.data.startswith(b"HTTP/1.1 200 ")
            gc.collect()
            assert task_ref() is not None, "GC destroyed a live tunnel handler"
            assert not errors
            upstream = refs[1]()
            client = refs[0]()
            if finish == "cancel":
                task_ref().cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(task_ref()), timeout=1)
            else:
                if finish == "reset":
                    upstream.set_exception(ConnectionResetError("synthetic disconnect"))
                else:
                    # A half-closed client still receives the final upstream response.
                    upstream.feed_data(b"final-response")
                    upstream.feed_eof()
                    client.feed_eof()
                await asyncio.wait_for(asyncio.shield(task_ref()), timeout=1)
                if finish == "eof":
                    assert client_writer.data.endswith(b"final-response")
            assert len(refs) == 2, "an accepted tunnel must never be replayed"
            assert client_writer.data.count(b"HTTP/1.1") == 1
            assert client_writer.closed and upstream_writer.closed
            assert router._active == 0
            assert not router._handlers
            del upstream, client
            await asyncio.sleep(0)
            gc.collect()
            assert task_ref() is None, "completed handlers must not accumulate"
            assert not errors
            assert asyncio.all_tasks() == {asyncio.current_task()}, "bridge tasks leaked"
        finally:
            if task_ref() is not None and not task_ref().done():
                task_ref().cancel()
                await asyncio.gather(task_ref(), return_exceptions=True)
            router.close()
            loop.set_exception_handler(previous_handler)
    asyncio.run(run())


def test_router_close_drains_mixed_connections_and_is_repeatable():
    """Real loopback connections exercise concurrent close and half-close draining."""
    import time

    for _ in range(2):
        router = mp.ModelRouter({})
        proxy = mp.urlsplit(router.url)
        clients, remotes, closers = [], [], []
        with socket.socket() as origin:
            origin.bind(("127.0.0.1", 0))
            origin.listen()
            origin.settimeout(3)
            port = origin.getsockname()[1]
            try:
                for index in range(4):
                    client = socket.create_connection((proxy.hostname, proxy.port), timeout=3)
                    clients.append(client)
                    client.sendall(f"CONNECT 127.0.0.1:{port} HTTP/1.1\r\n\r\n".encode())
                    assert client.recv(4096).startswith(b"HTTP/1.1 200 ")
                    remote, _ = origin.accept()
                    remote.settimeout(3)
                    remotes.append(remote)
                    if index % 2:
                        client.shutdown(socket.SHUT_WR)
                        assert remote.recv(1) == b""
                        remote.sendall(b"final-response")
                        assert client.recv(4096) == b"final-response"
                    partial = socket.create_connection((proxy.hostname, proxy.port), timeout=3)
                    clients.append(partial)
                    partial.sendall(b"CONNECT 127.0.0.1:")
                deadline = time.monotonic() + 3
                while router._active != 8 and time.monotonic() < deadline:
                    time.sleep(0.005)
                assert router._active == 8
                barrier = threading.Barrier(3)
                def close():
                    barrier.wait(timeout=3)
                    router.close()
                closers = [threading.Thread(target=close) for _ in range(2)]
                for thread in closers:
                    thread.start()
                barrier.wait(timeout=3)
                for thread in closers:
                    thread.join(timeout=5)
                    assert not thread.is_alive()
                assert not router._thread.is_alive()
                assert router._active == 0
                assert not router._handlers
                for stream in clients + remotes:
                    assert stream.recv(1) == b""
                router.close()  # Closing an already stopped router is harmless too.
            finally:
                for stream in clients + remotes:
                    stream.close()
                for thread in closers:
                    thread.join(timeout=5)
                router.close()
