from __future__ import annotations

import json
from dataclasses import replace

import pytest

from chack_agent import Chack
from chack_agent.config import (
    AgentConfig,
    ChackConfig,
    CredentialsConfig,
    LoggingConfig,
    ModelConfig,
    SessionConfig,
    ToolsConfig,
)

_SCHEMA = {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "required": ["path"],
    "additionalProperties": False,
}


class _Executor:
    def __init__(self, outputs, advance=None):
        self.outputs = list(outputs)
        self.inputs: list[str] = []
        self.advance = advance

    def invoke(self, payload, context=None):
        del context
        self.inputs.append(str(payload.get("input", "") or ""))
        output = self.outputs.pop(0) if self.outputs else self.inputs and "{}"
        if self.advance:
            self.advance()
        return {"output": output, "intermediate_steps": [], "raw_result": None}


class _TestChack(Chack):
    def __init__(self, executor: _Executor, config: ChackConfig):
        self._test_executor = executor
        super().__init__(config)

    def _get_executor(self, *args, **kwargs):
        del args, kwargs
        return self._test_executor


def _agent(outputs, *, model="test-model", schema=None, repair_turns=0, runtime_minutes=0, advance=None):
    config = ChackConfig(
        model=ModelConfig(primary=model, provider="openai"),
        agent=AgentConfig(
            self_critique_enabled=False,
            output_schema_json=schema,
            output_schema_name="answer",
            answer_repair_max_turns=repair_turns,
            max_runtime_minutes=runtime_minutes,
        ),
        session=SessionConfig(long_term_memory_enabled=False),
        tools=replace(ToolsConfig(), min_tools_used=0, task_steps_manager_enabled=False),
        credentials=CredentialsConfig(),
        logging=LoggingConfig(level="ERROR"),
        system_prompt="test system",
        env={},
    )
    executor = _Executor(outputs, advance)
    return _TestChack(executor, config), executor


def _file_must_exist(answer: str) -> str:
    path = json.loads(answer)["path"]
    return "" if path == "app.py" else f"path {path!r} is not a repository file"


def test_an_accepted_answer_is_returned_without_any_extra_turn():
    agent, executor = _agent(['{"path": "app.py"}'], schema=_SCHEMA)

    result = agent.run("s", "find it", output_validator=_file_must_exist)

    assert json.loads(result.output) == {"path": "app.py"}
    assert executor.inputs == ["find it"]


def test_a_caller_rejection_is_repaired_in_the_same_session_with_its_reason():
    agent, executor = _agent(['{"path": "app.py:12"}', '{"path": "app.py"}'], schema=_SCHEMA)

    result = agent.run("s", "find it", output_validator=_file_must_exist)

    assert json.loads(result.output) == {"path": "app.py"}
    assert len(executor.inputs) == 2
    assert "'app.py:12' is not a repository file" in executor.inputs[1]
    assert "find it" not in executor.inputs[1]


def test_a_validator_that_raises_rejects_the_answer():
    def strict(answer: str) -> str:
        raise ValueError("Enhancement v001 is invalid: code_path must be a file")

    agent, executor = _agent(['{"path": "x"}', '{"path": "y"}'], model="gpt-5.5", schema=_SCHEMA)

    agent.run("s", "find it", output_validator=strict)

    assert "code_path must be a file" in executor.inputs[1]


def test_an_answer_off_the_schema_is_repaired_without_a_caller_validator():
    agent, executor = _agent(['{"file": "app.py"}', '{"path": "app.py"}'], schema=_SCHEMA)

    result = agent.run("s", "find it")

    assert json.loads(result.output) == {"path": "app.py"}
    assert "path" in executor.inputs[1]


@pytest.mark.parametrize(
    "model,repairs",
    [
        ("gpt-5.5", 1),
        ("claude-opus-4-8", 1),
        ("us.anthropic.claude-sonnet-4-6", 1),
        ("bakkt/kimi-k3", 2),
        ("minimax-m3", 2),
        ("bakkt/deepseek-v4.1-flash", 3),
    ],
)
def test_repair_turns_stop_at_the_model_familys_limit(model, repairs):
    agent, executor = _agent(['{"path": "bad"}'] * 5, model=model, schema=_SCHEMA)

    result = agent.run("s", "find it", output_validator=_file_must_exist)

    assert len(executor.inputs) == 1 + repairs
    assert json.loads(result.output) == {"path": "bad"}


def test_deepseek_repairs_three_distinct_schema_errors_in_one_session():
    schema = {"type": "object", "properties": {"path": {"type": "string"}, "count": {"type": "integer"},
                                               "tag": {"type": "string"}, "kind": {"type": "string"}},
              "required": ["path", "count", "tag", "kind"], "additionalProperties": False}
    agent, executor = _agent([
        '{"path":"app.py"}',
        '{"path":"app.py","count":1}',
        '{"path":"app.py","count":1,"tag":"ok"}',
        '{"path":"app.py","count":1,"tag":"ok","kind":"file"}',
    ], model="bakkt/deepseek-v4.1-flash", schema=schema)

    result = agent.run("s", "find it")

    assert json.loads(result.output) == {"path": "app.py", "count": 1, "tag": "ok", "kind": "file"}
    assert len(executor.inputs) == 4
    assert "count" in executor.inputs[1]
    assert "tag" in executor.inputs[2]
    assert "kind" in executor.inputs[3]


def test_repair_turn_override_can_limit_deepseek_and_expand_other_models():
    deepseek, deepseek_executor = _agent(['{"path":"bad"}'] * 5,
                                         model="bakkt/deepseek-v4.1-flash", schema=_SCHEMA, repair_turns=2)
    deepseek.run("s", "find it", output_validator=_file_must_exist)
    assert len(deepseek_executor.inputs) == 3

    other, other_executor = _agent(['{"path":"bad"}'] * 5,
                                   model="gpt-5.5", schema=_SCHEMA, repair_turns=3)
    other.run("s", "find it", output_validator=_file_must_exist)
    assert len(other_executor.inputs) == 4


def test_repair_grace_preserves_full_research_budget_then_accepts_third_repair(monkeypatch):
    from chack_agent import agent as agent_module

    now = [1_700_000_000.0]
    durations = iter([50, 20, 20, 20])

    def advance():
        now[0] += next(durations)

    monkeypatch.setattr(agent_module.time, "time", lambda: now[0])
    agent, executor = _agent([
        '{"file":"app.py"}', '{"file":"app.py"}', '{"file":"app.py"}', '{"path":"app.py"}',
    ], model="bakkt/deepseek-v4.1-flash", schema=_SCHEMA, runtime_minutes=1, advance=advance)

    result = agent.run("s", "find it")

    assert json.loads(result.output) == {"path": "app.py"}
    assert len(executor.inputs) == 4
    assert now[0] == 1_700_000_110.0  # 50 seconds of research plus 60 seconds of repair.


def test_repair_grace_stops_at_finite_deadline(monkeypatch):
    from chack_agent import agent as agent_module

    now = [1_700_000_000.0]
    durations = iter([50, 80, 60])

    def advance():
        now[0] += next(durations)

    monkeypatch.setattr(agent_module.time, "time", lambda: now[0])
    agent, executor = _agent(['{"file":"app.py"}'] * 4,
                             model="bakkt/deepseek-v4.1-flash", schema=_SCHEMA,
                             runtime_minutes=1, advance=advance)

    with pytest.raises(TimeoutError, match="max runtime"):
        agent.run("s", "find it")
    assert len(executor.inputs) == 3  # No fourth call once 60 + 120 seconds elapsed.


def test_backend_errors_empty_answers_and_unstructured_agents_get_no_repair_turn():
    agent, executor = _agent(["ERROR: codex exec failed"], schema=_SCHEMA)
    agent.run("s", "find it", output_validator=_file_must_exist)
    assert len(executor.inputs) == 1

    agent, executor = _agent([""], schema=_SCHEMA)
    agent.run("s", "find it", output_validator=_file_must_exist)
    assert len(executor.inputs) == 1

    agent, executor = _agent(["plain prose answer"])
    agent.run("s", "find it")
    assert len(executor.inputs) == 1
