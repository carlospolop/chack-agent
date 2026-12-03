"""Each agent's ``tools.exec_env`` reaches only that agent's commands, never the process or another agent."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

from chack_agent.backends.cli_process import apply_pinned_exec_cwd, pin_exec_cwd
from chack_agent.backends.codex_backend import build_executor as build_codex_executor
from chack_agent.backends.gemini_cli_backend import build_executor as build_gemini_executor
from chack_agent.config import (
    AgentConfig,
    ChackConfig,
    CredentialsConfig,
    LoggingConfig,
    ModelConfig,
    SessionConfig,
    ToolsConfig,
)
from chack_tools.config import ToolsConfig as BaseToolsConfig
from chack_tools.exec_tool import ExecTool


def _config(provider, primary, proxy, workdir):
    return ChackConfig(
        model=ModelConfig(primary=primary, provider=provider),
        agent=AgentConfig(main_action="test", sub_action="test"),
        session=SessionConfig(max_turns=2),
        tools=ToolsConfig(exec_enabled=True, exec_cwd=str(workdir), exec_env={"HTTP_PROXY": proxy}),
        credentials=CredentialsConfig(gemini_api_key="test-key", openai_api_key="sk-test"),
        logging=LoggingConfig(),
        system_prompt="system",
        env={},
    )


def _executor(build, config):
    executor = build(config, system_prompt="system", max_turns=2, memory_max_messages=10,
                     memory_reset_to_messages=5)
    pin_exec_cwd(executor, config)  # As Chack.run does for every executor it builds.
    return executor


def test_concurrent_exec_tools_each_run_commands_with_their_own_variables(monkeypatch, tmp_path):
    monkeypatch.setenv("HTTP_PROXY", "http://shared:1")
    tools = {name: ExecTool(BaseToolsConfig(exec_enabled=True, exec_cwd=str(tmp_path),
                                            exec_env={"HTTP_PROXY": f"http://{name}:x@proxy:1"}))
             for name in ("first", "second", "third")}

    with ThreadPoolExecutor(3) as pool:
        seen = dict(zip(tools, pool.map(lambda tool: tool.run('printf %s "$HTTP_PROXY"'), tools.values())))

    assert seen == {name: f"http://{name}:x@proxy:1" for name in tools}
    assert os.environ["HTTP_PROXY"] == "http://shared:1"
    assert ExecTool(BaseToolsConfig(exec_enabled=True)).run('printf %s "$HTTP_PROXY"') == "http://shared:1"


def test_gemini_agents_give_their_cli_and_tool_server_only_their_own_variables(monkeypatch, tmp_path):
    monkeypatch.setenv("HTTP_PROXY", "http://shared:1")
    monkeypatch.setenv("CHACK_GEMINI_HOME", str(tmp_path / "homes"))
    first = _executor(build_gemini_executor, _config("gemini", "gemini-3-flash", "http://a:x@proxy:1", tmp_path / "a"))
    second = _executor(build_gemini_executor, _config("gemini", "gemini-3-flash", "http://b:x@proxy:1", tmp_path / "b"))

    assert first._build_env()["HTTP_PROXY"] == "http://a:x@proxy:1"
    assert second._build_env()["HTTP_PROXY"] == "http://b:x@proxy:1"
    # The tool server runs the agent's commands; it gets the same per-agent value.
    assert first._gemini_mcp_env_map()["HTTP_PROXY"] == "http://a:x@proxy:1"
    assert second._gemini_mcp_env_map()["HTTP_PROXY"] == "http://b:x@proxy:1"
    assert os.environ["HTTP_PROXY"] == "http://shared:1"


def test_codex_agents_carry_their_own_variables(monkeypatch, tmp_path):
    monkeypatch.setenv("HTTP_PROXY", "http://shared:1")
    monkeypatch.setenv("CHACK_CODEX_HOME_BASE", str(tmp_path / "codex"))
    first = _executor(build_codex_executor, _config("codex", "gpt-5", "http://a:x@proxy:1", tmp_path / "a"))
    second = _executor(build_codex_executor, _config("codex", "gpt-5", "http://b:x@proxy:1", tmp_path / "b"))

    assert first._build_env()["HTTP_PROXY"] == "http://a:x@proxy:1"
    assert second._build_env()["HTTP_PROXY"] == "http://b:x@proxy:1"
    assert os.environ["HTTP_PROXY"] == "http://shared:1"


def test_an_agent_without_its_own_variables_keeps_the_process_values():
    class Executor:
        pass

    class Config:
        tools = BaseToolsConfig(exec_cwd="/work")

    executor = Executor()
    pin_exec_cwd(executor, Config())
    env = {"HTTP_PROXY": "http://shared:1"}
    apply_pinned_exec_cwd(executor, env)
    assert env == {"HTTP_PROXY": "http://shared:1", "CHACK_EXEC_CWD": "/work"}
