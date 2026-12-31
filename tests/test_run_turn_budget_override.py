"""Exercise the reused SDK executor through its real Gemini subprocess path."""
from __future__ import annotations

import asyncio
from pathlib import Path
import subprocess
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10; pytest already needs tomli there.
    import tomli as tomllib
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from chack_agent import Chack
from chack_agent.config import (
    AgentConfig, ChackConfig, CredentialsConfig, LoggingConfig,
    ModelConfig, SessionConfig, ToolsConfig,
)
from chack_agent.backends.invocation_limits import invoke_with_turn_override
from test_gemini_cli_schema_repair import fake_gemini, _run
from test_code_cli_backends import fake_cli, config as code_cli_config
from test_opencode_backend import fake_opencode


def _agent(turns):
    return Chack(ChackConfig(
        model=ModelConfig(primary="gemini-3-flash", provider="gemini"),
        agent=AgentConfig(self_critique_enabled=False, require_task_steps_manager_init_first=False),
        session=SessionConfig(max_turns=turns, long_term_memory_enabled=False),
        tools=ToolsConfig(exec_enabled=False, task_steps_manager_enabled=False,
                          native_web_search_enabled=False, keyless_web_search_enabled=False,
                          min_tools_used=0),
        credentials=CredentialsConfig(gemini_api_key="fake-key"),
        logging=LoggingConfig(level="ERROR"), system_prompt="Return a short answer.", env={},
    ))


def _turn(agent, text, **kwargs):
    return agent.run("correction", text, tools_override=[], reuse_session_executor=True,
                     min_tools_used_override=0, require_task_steps_manager_init_first=False, **kwargs)


@pytest.mark.parametrize(("configured", "ceiling"), [(180, 6), (3, 3), (0, 6)])
def test_real_reused_gemini_receives_the_ceiling_and_next_run_regains_its_budget(fake_gemini, configured, ceiling):
    import chack_agent.agent as agent_module
    fake_gemini.script([_run("warmup"), _run("corrected"), _run("retry")])
    agent = _agent(configured)
    with patch("chack_agent.agent.build_executor", wraps=agent_module.build_executor) as build:
        assert _turn(agent, "Start").output == "warmup"
        initial_budget = fake_gemini.turn_budgets[-1]
        assert agent.supports_turn_budget_override("correction")
        corrected = _turn(agent, "Correct only the output", max_turns_override=6)
        assert corrected.output == "corrected"
        assert corrected.max_turns == ceiling
        assert _turn(agent, "Continue normally").output == "retry"
    assert build.call_count == 1
    assert fake_gemini.turn_budgets == [initial_budget, ceiling, initial_budget]
    assert agent.config.session.max_turns == configured
    assert "-r" not in fake_gemini.calls[0]
    assert all(call[call.index("-r") + 1] == "gem-1" for call in fake_gemini.calls[1:])


def test_async_run_applies_the_ceiling_to_the_same_native_session(fake_gemini):
    fake_gemini.script([_run("warmup"), _run("corrected")])
    agent = _agent(180)
    assert _turn(agent, "Start").output == "warmup"
    result = asyncio.run(agent.arun(
        "correction", "Correct", tools_override=[], reuse_session_executor=True,
        min_tools_used_override=0, require_task_steps_manager_init_first=False,
        max_turns_override=6,
    ))
    assert result.output == "corrected"
    assert fake_gemini.turn_budgets[-1] == 6
    assert fake_gemini.calls[-1][fake_gemini.calls[-1].index("-r") + 1] == "gem-1"


def test_backend_exception_restores_the_cached_budget_before_a_retry(fake_gemini, monkeypatch):
    fake_gemini.script([_run("warmup"), _run("retry")])
    agent = _agent(180)
    assert _turn(agent, "Start").output == "warmup"
    initial_budget = fake_gemini.turn_budgets[-1]
    executor = next(iter(agent._executors.values()))
    observed = []

    def failed_provider(self, prompt):
        observed.append(self._run_turns())
        raise RuntimeError("synthetic provider failure")

    with monkeypatch.context() as scoped:
        scoped.setattr(type(executor), "_run_gemini", failed_provider)
        with pytest.raises(RuntimeError, match="synthetic provider failure"):
            invoke_with_turn_override(executor, {"input": "Correct"}, max_turns_override=6)
    assert observed == [6]
    assert _turn(agent, "Retry").output == "retry"
    assert fake_gemini.turn_budgets == [initial_budget, initial_budget]
    assert agent.config.session.max_turns == 180


@pytest.mark.parametrize("invalid", [True, 0, -1, "6"])
def test_invalid_ceiling_does_not_start_a_provider(fake_gemini, invalid):
    agent = _agent(180)
    with pytest.raises(ValueError, match="positive integer"):
        _turn(agent, "Invalid", max_turns_override=invalid)
    assert fake_gemini.calls == []


def test_unsupported_native_cli_rejects_an_explicit_ceiling_before_inference():
    from chack_agent.backends.codex_backend import CodexExecutor
    executor = CodexExecutor.__new__(CodexExecutor)
    with pytest.raises(ValueError, match="does not support"):
        invoke_with_turn_override(executor, {"input": "Never execute"}, max_turns_override=6)


def test_langgraph_limits_actual_model_calls_and_restores_the_next_turn():
    from langchain_core.messages import AIMessage
    from test_langgraph_backend import _ScriptedModel, _tool_call, _NOOP_TOOLS, _executor
    bounded = AIMessage(content="bounded answer", tool_calls=_tool_call(6).tool_calls)
    model = _ScriptedModel([*[_tool_call(i) for i in range(1, 6)], bounded,
                            *[_tool_call(i) for i in range(7, 14)], AIMessage(content="ordinary answer")])
    executor = _executor(model, max_turns=180, function_tools=_NOOP_TOOLS)
    result = invoke_with_turn_override(executor, {"input": "Bounded task"}, max_turns_override=6)
    assert result["output"] == "bounded answer"
    assert len(model.prompts) == 6
    result = invoke_with_turn_override(executor, {"input": "Ordinary continuation"})
    assert result["output"] == "ordinary answer"
    assert len(model.prompts) == 14


@pytest.mark.parametrize("backend", ["kimi", "qwen"])
def test_code_cli_receives_a_fresh_limit_on_every_reused_process(fake_cli, monkeypatch, backend):
    from chack_agent.backends import build_executor
    monkeypatch.setenv("FAKE_KIND", backend)
    config = code_cli_config(backend, exec_enabled=False)
    config.session.max_turns = 180
    executor = build_executor(config, system_prompt="Answer", max_turns=180,
                              memory_max_messages=10, memory_reset_to_messages=5)
    observed = []
    popen = subprocess.Popen

    def record_process(argv, *args, **kwargs):
        if backend == "kimi":
            home = Path(kwargs["env"]["KIMI_CODE_HOME"])
            observed.append(tomllib.loads((home / "config.toml").read_text())["loop_control"]["max_steps_per_turn"])
        else:
            observed.append(int(argv[argv.index("--max-session-turns") + 1]))
        return popen(argv, *args, **kwargs)

    monkeypatch.setattr("chack_agent.backends.code_cli_backend.subprocess.Popen", record_process)
    for limit in (None, 6, None):
        result = invoke_with_turn_override(executor, {"input": "Answer"}, max_turns_override=limit)
        assert result["output"] == "OK"
    assert observed == [180, 6, 180]


def test_claude_process_receives_the_override_and_restored_limit(monkeypatch, tmp_path):
    from test_claude_code_schema import _fake_claude, _ANSWER, _turn_budget
    monkeypatch.setattr("chack_agent.backends.claude_code_backend._claude_supported_effort_levels",
                        lambda _path: frozenset({"high"}))
    executor, calls = _fake_claude(monkeypatch, tmp_path, [_ANSWER, _ANSWER, _ANSWER])
    for limit in (None, 6, None):
        invoke_with_turn_override(executor, {"input": "Answer"}, max_turns_override=limit)
    assert [_turn_budget(argv) for argv in calls] == [10, 6, 10]


def test_opencode_refreshes_the_actual_agent_steps_for_the_reused_session(fake_opencode):
    from test_opencode_backend import _build, _config, _text, _finish
    fake_opencode.script([{"events": [_text("done"), _finish(5, 1)]}] * 3)
    tools = ToolsConfig(exec_enabled=False, task_steps_manager_enabled=False,
                        native_web_search_enabled=False, keyless_web_search_enabled=False)
    executor = _build(_config("gpt-6-sol", tools=tools, openai_api_key="fake-key"))
    for limit in (None, 6, None):
        assert invoke_with_turn_override(executor, {"input": "Answer"}, max_turns_override=limit)["output"] == "done"
    assert [call["config"]["agent"]["chack"]["steps"] for call in fake_opencode.calls] == [7, 6, 7]


@pytest.mark.parametrize("backend", ["openai", "gateway"])
def test_api_runner_receives_the_scoped_turn_ceiling_and_prior_limit(backend):
    if backend == "openai":
        from test_openai_structured_output import _executor_with_final_output
        executor = _executor_with_final_output("done")
        executor._invoke_runner_with_recovery = MethodType(type(executor)._invoke_runner_with_recovery, executor)
        executor._chain_responses = False
    else:
        from test_gateway_response_chain import _executor
        executor = _executor()
    executor.max_turns = 180
    observed = []

    def runner(agent, input_items, **kwargs):
        observed.append(kwargs["max_turns"])
        return SimpleNamespace(final_output="done", to_input_list=lambda: list(input_items),
                               last_response_id=None, new_items=[], raw_responses=[])

    executor._run_agent = runner
    for limit in (None, 6, None):
        assert invoke_with_turn_override(executor, {"input": "Answer"}, max_turns_override=limit)["output"] == "done"
    assert observed == [180, 6, 180]


@pytest.mark.parametrize("configured,override,effective", [(1, 6, 1), (10, 6, 6), (10, 1, 1), (1, None, 1)])
@pytest.mark.parametrize("persistent", [False, True])
def test_claude_exhaustion_never_widens_a_stricter_limit(
    monkeypatch, tmp_path, configured, override, effective, persistent,
):
    from test_claude_code_schema import _fake_claude, _ANSWER, _TURN_LIMIT, _turn_budget
    monkeypatch.setattr("chack_agent.backends.claude_code_backend._claude_supported_effort_levels",
                        lambda _path: frozenset({"high"}))
    terminal = _TURN_LIMIT if persistent else _ANSWER
    executor, calls = _fake_claude(monkeypatch, tmp_path,
                                  [_ANSWER, _TURN_LIMIT, terminal, _ANSWER])
    executor._max_turns = configured
    invoke_with_turn_override(executor, {"input": "Successful correction"}, max_turns_override=override)
    result = invoke_with_turn_override(executor, {"input": "Exhausted correction"}, max_turns_override=override)
    invoke_with_turn_override(executor, {"input": "Ordinary continuation"})
    assert [_turn_budget(argv) for argv in calls] == [effective, effective, min(2, effective), configured]
    assert (result["output"].startswith("ERROR:")) == persistent
    if persistent:
        assert "error_max_turns" in result["output"]
    assert all(argv[argv.index("--resume") + 1] == "session-1" for argv in calls[1:])
    assert executor._max_turns == configured
    assert executor._turn_budget_override == 0


def test_claude_interrupted_final_answer_restores_both_budgets(monkeypatch, tmp_path):
    from test_claude_code_schema import _fake_claude, _ANSWER, _TURN_LIMIT, _turn_budget
    from chack_agent.backends.final_answer import FINAL_ANSWER_PROMPT
    monkeypatch.setattr("chack_agent.backends.claude_code_backend._claude_supported_effort_levels",
                        lambda _path: frozenset({"high"}))
    executor, calls = _fake_claude(monkeypatch, tmp_path, [_TURN_LIMIT, _ANSWER])
    executor._max_turns = 1
    executor._turn_budget_override = 1
    run = executor._run_claude

    def interrupted(prompt):
        if prompt == FINAL_ANSWER_PROMPT:
            assert executor._turn_budget_override == 1
            raise RuntimeError("synthetic final-answer interruption")
        return run(prompt)

    with monkeypatch.context() as scoped:
        scoped.setattr(executor, "_run_claude", interrupted)
        with pytest.raises(RuntimeError, match="synthetic final-answer interruption"):
            invoke_with_turn_override(executor, {"input": "Exhaust"}, max_turns_override=6)
    assert executor._max_turns == 1
    assert executor._turn_budget_override == 1
    assert invoke_with_turn_override(executor, {"input": "Continue"})["output"] == "final answer"
    assert [_turn_budget(argv) for argv in calls] == [1, 1]
