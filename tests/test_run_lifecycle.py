from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from chack_agent import Chack
import chack_agent.agent as agent_module
from chack_agent.agent import _task_snapshot_is_complete
from chack_agent.budget_warning_state import inject_budget_warning_from_env
from chack_agent.live_cost_state import report_live_usage
from chack_agent.limit_event_state import emit_limit_reached
from chack_agent.pricing import ModelPricing, PricingTable
from chack_agent.resume_compaction import ResumeCompactionResult
import chack_tools.run_lifecycle as run_lifecycle_module
from chack_agent.config import (
    AgentConfig,
    ChackConfig,
    CredentialsConfig,
    LoggingConfig,
    ModelConfig,
    SessionConfig,
    ToolsConfig,
)
from chack_tools.exec_tool import ExecTool
from chack_tools.cancellation import RunCancelled, current_cancellation_event
from chack_tools.run_lifecycle import (
    claim_non_task_tool_slot,
    cleanup_run_state,
    mark_task_manager_initialized,
    read_mcp_tool_usage,
    record_mcp_tool_usage,
    task_manager_initialized,
    tool_budget_warning,
    write_live_cost,
)
from chack_tools.task_steps_manager_state import STORE, current_run_label, current_session_id
from chack_tools.tool_usage_state import (
    effective_max_tools_used,
    reset_active_max_tools_used,
    set_active_max_tools_used,
)


@pytest.fixture
def isolated_run_state(tmp_path, monkeypatch):
    monkeypatch.setenv("CHACK_RUN_STATE_DIR", str(tmp_path))
    monkeypatch.delenv("CHACK_TASK_SESSION_ID", raising=False)
    yield tmp_path


def test_windows_file_lock_backend_preserves_json_state(tmp_path, monkeypatch):
    calls = []

    class FakeMsvcrt:
        LK_LOCK = 1
        LK_RLCK = 2
        LK_UNLCK = 3

        @staticmethod
        def locking(file_descriptor, mode, size):
            calls.append((file_descriptor, mode, size))

    monkeypatch.setattr(run_lifecycle_module, "_fcntl", None)
    monkeypatch.setattr(run_lifecycle_module, "_msvcrt", FakeMsvcrt)
    path = tmp_path / "state.json"
    with path.open("a+", encoding="utf-8") as handle:
        run_lifecycle_module._lock_file(handle, exclusive=True)
        run_lifecycle_module._write_locked_json(handle, {"used": 1})
        run_lifecycle_module._unlock_file(handle)
    with path.open("r", encoding="utf-8") as handle:
        run_lifecycle_module._lock_file(handle, exclusive=False)
        assert run_lifecycle_module._read_locked_json(handle, {}) == {"used": 1}
        run_lifecycle_module._unlock_file(handle)

    assert [mode for _, mode, _ in calls] == [
        FakeMsvcrt.LK_LOCK,
        FakeMsvcrt.LK_UNLCK,
        FakeMsvcrt.LK_RLCK,
        FakeMsvcrt.LK_UNLCK,
    ]
    assert all(size == 1 for _, _, size in calls)


def test_state_file_open_retries_transient_permission_errors(monkeypatch):
    stream = io.StringIO()
    attempts = []
    delays = []

    class FlakyPath:
        def open(self, mode, encoding):
            attempts.append((mode, encoding))
            if len(attempts) < 3:
                raise PermissionError("busy")
            return stream

    monkeypatch.setattr(run_lifecycle_module.time, "sleep", delays.append)

    assert run_lifecycle_module._open_state_file(FlakyPath(), "a+") is stream
    assert attempts == [("a+", "utf-8")] * 3
    assert delays == [0.02, 0.05]


def test_live_cost_write_does_not_abort_on_transient_ledger_failure(
    isolated_run_state, monkeypatch
):
    def unavailable(*_args, **_kwargs):
        raise PermissionError("busy")

    monkeypatch.setattr(run_lifecycle_module, "_open_state_file", unavailable)

    assert write_live_cost("windows-ledger-contention", 1.25) is None


def test_windows_process_group_termination_uses_taskkill(monkeypatch):
    calls = []
    monkeypatch.setattr(run_lifecycle_module.os, "name", "nt")
    monkeypatch.setattr(run_lifecycle_module, "_current_process_group", lambda: 999)
    monkeypatch.setattr(
        run_lifecycle_module.subprocess,
        "run",
        lambda command, **kwargs: calls.append((command, kwargs)) or SimpleNamespace(returncode=0),
    )

    run_lifecycle_module.terminate_process_group(123)

    assert calls[0][0] == ["taskkill", "/PID", "123", "/T", "/F"]


def test_tool_budget_survives_independent_claimers(isolated_run_state):
    session_id = "global-tool-budget"
    first = claim_non_task_tool_slot(session_id, 3, warning_ratio=0.5, critical_ratio=0.8)
    second = claim_non_task_tool_slot(session_id, 3, warning_ratio=0.5, critical_ratio=0.8)
    third = claim_non_task_tool_slot(session_id, 3, warning_ratio=0.5, critical_ratio=0.8)
    blocked = claim_non_task_tool_slot(session_id, 3, warning_ratio=0.5, critical_ratio=0.8)

    assert first.allowed and first.used == 1
    assert second.allowed and second.used == 2 and second.milestone == "warning"
    assert third.allowed and third.used == 3 and third.milestone == "critical"
    assert not blocked.allowed and blocked.used == 3 and blocked.milestone == "limit"
    assert "finish the requested work" in tool_budget_warning(third)
    cleanup_run_state(session_id)


def test_parallel_process_claims_are_atomic(isolated_run_state):
    session_id = "parallel-global-budget"
    code = (
        "import json; from chack_tools.run_lifecycle import claim_non_task_tool_slot; "
        f"c=claim_non_task_tool_slot({session_id!r}, 5); "
        "print(json.dumps({'allowed':c.allowed,'used':c.used}))"
    )
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=os.environ.copy(),
        )
        for _ in range(12)
    ]
    claims = []
    for process in processes:
        stdout, stderr = process.communicate(timeout=20)
        assert process.returncode == 0, stderr
        claims.append(json.loads(stdout))
    assert sum(1 for claim in claims if claim["allowed"]) == 5
    assert max(claim["used"] for claim in claims) == 5
    cleanup_run_state(session_id)


def test_mcp_tool_usage_survives_parallel_processes_and_cleanup(
    isolated_run_state,
):
    session_id = "parallel-mcp-tool-usage"
    code = (
        "from chack_tools.run_lifecycle import record_mcp_tool_usage; "
        f"record_mcp_tool_usage('read_file', {session_id!r})"
    )
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=os.environ.copy(),
        )
        for _ in range(12)
    ]
    for process in processes:
        _, stderr = process.communicate(timeout=20)
        assert process.returncode == 0, stderr

    record_mcp_tool_usage("search_code", session_id)
    assert read_mcp_tool_usage(session_id) == {
        "read_file": 12,
        "search_code": 1,
    }
    cleanup_run_state(session_id)
    assert read_mcp_tool_usage(session_id) == {}


def test_corrupt_mcp_telemetry_recovers_without_blocking_tools(
    isolated_run_state,
):
    session_id = "corrupt-mcp-telemetry"
    record_mcp_tool_usage("read_file", session_id)
    state_path = next(isolated_run_state.glob("*.tool-usage.json"))
    state_path.write_text("{not-json", encoding="utf-8")

    record_mcp_tool_usage("search_code", session_id)

    assert read_mcp_tool_usage(session_id) == {"search_code": 1}
    cleanup_run_state(session_id)


def test_finite_budget_fails_closed_without_run_id(isolated_run_state, monkeypatch):
    monkeypatch.delenv("CHACK_TASK_SESSION_ID", raising=False)
    claim = claim_non_task_tool_slot("", 3)
    assert not claim.allowed
    assert claim.milestone == "limit"


def test_corrupt_finite_budget_state_fails_closed(isolated_run_state):
    session_id = "corrupt-budget"
    assert claim_non_task_tool_slot(session_id, 3).allowed
    state_path = next(isolated_run_state.glob("*.tools.json"))
    state_path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Corrupt Chack run-state"):
        claim_non_task_tool_slot(session_id, 3)
    cleanup_run_state(session_id)


def test_task_manager_init_survives_mcp_restart_state(isolated_run_state):
    session_id = "persistent-task-init"
    assert not task_manager_initialized(session_id)
    mark_task_manager_initialized(session_id)
    assert task_manager_initialized(session_id)
    cleanup_run_state(session_id)
    assert not task_manager_initialized(session_id)


def test_effective_tool_override_preserves_explicit_zero():
    assert effective_max_tools_used(80) == 80
    token = set_active_max_tools_used(7)
    try:
        assert effective_max_tools_used(80) == 7
    finally:
        reset_active_max_tools_used(token)
    token = set_active_max_tools_used(0)
    try:
        assert effective_max_tools_used(80) == 0
    finally:
        reset_active_max_tools_used(token)


def test_mcp_cost_warning_reads_parent_shared_state(isolated_run_state, monkeypatch):
    session_id = "shared-live-cost"
    monkeypatch.setenv("CHACK_TASK_SESSION_ID", session_id)
    monkeypatch.setenv("CHACK_BUDGET_INJECTION_ENABLED", "1")
    monkeypatch.setenv("CHACK_BUDGET_MAX_RUNTIME_SECONDS", "0")
    monkeypatch.setenv("CHACK_BUDGET_MAX_COST_USD", "10")
    monkeypatch.setenv("CHACK_BUDGET_SPENT_USD", "0")
    monkeypatch.setenv("CHACK_BUDGET_WARNING_RATIO", "0.6")
    monkeypatch.setenv("CHACK_BUDGET_CRITICAL_RATIO", "0.9")
    write_live_cost(session_id, 7.0)

    result = inject_budget_warning_from_env("tool output")

    assert result.startswith("tool output")
    assert "Cost budget is running low" in result
    assert "$7.0000/$10.0000" in result
    cleanup_run_state(session_id)


def test_exec_background_process_is_cleaned_at_run_end(isolated_run_state, monkeypatch):
    if not os.path.isdir("/proc"):
        pytest.skip("background process lifecycle assertion requires Linux /proc")
    session_id = "process-cleanup"
    monkeypatch.setenv("CHACK_TASK_SESSION_ID", session_id)
    helper = ExecTool(replace(ToolsConfig(), exec_timeout_seconds=5))

    output = helper.run("sleep 30 >/dev/null 2>&1 & echo $!")
    pid = int(output.strip().splitlines()[-1])
    assert os.path.exists(f"/proc/{pid}")

    cleanup_run_state(session_id)
    deadline = time.time() + 2
    while time.time() < deadline and os.path.exists(f"/proc/{pid}"):
        time.sleep(0.05)
    if os.path.exists(f"/proc/{pid}"):
        state = open(f"/proc/{pid}/stat", encoding="utf-8").read().split()[2]
        assert state == "Z"


class _CompletedThenLimitedExecutor:
    limit_error: Exception = TimeoutError("Agent run exceeded max cost budget ($10.0000).")

    def invoke(self, payload, context=None):
        del payload, context
        session_id = current_session_id()
        run_label = current_run_label()
        assert session_id
        STORE.apply(session_id, run_label, "init", tasks_text="Create artifact\nVerify artifact")
        STORE.apply(session_id, run_label, "update", task_id=1, status="done", notes="PR created")
        STORE.apply(session_id, run_label, "update", task_id=2, status="done", notes="PR verified")
        raise self.limit_error


class _CompletedThenRuntimeLimitedExecutor(_CompletedThenLimitedExecutor):
    limit_error = TimeoutError("Agent run exceeded max runtime (60 minutes).")


class _CompletedThenToolLimitedExecutor(_CompletedThenLimitedExecutor):
    limit_error = RuntimeError("Agent tool-call limit reached; finalize with completed work.")


class _CompletedThenStuckExecutor(_CompletedThenLimitedExecutor):
    limit_error = TimeoutError(
        "Agent run exceeded max runtime and the execution thread did not stop in time."
    )


class _CompletedWithLiveCostExecutor:
    calls = 0

    def invoke(self, payload, context=None):
        del payload, context
        type(self).calls += 1
        session_id = current_session_id()
        run_label = current_run_label()
        assert session_id
        STORE.apply(session_id, run_label, "init", tasks_text="Create artifact\nVerify artifact")
        STORE.apply(session_id, run_label, "update", task_id=1, status="done", notes="PR created")
        STORE.apply(session_id, run_label, "update", task_id=2, status="done", notes="PR verified")
        report_live_usage(
            "gpt-5.6-sol",
            prompt_tokens=10_000_000,
            completion_tokens=1_000_000,
        )
        return {
            "output": "ACTUAL_FINAL_ANSWER_FROM_EXECUTOR",
            "intermediate_steps": [],
            "raw_result": None,
        }


class _IncompleteWithLiveCostExecutor:
    def invoke(self, payload, context=None):
        del payload, context
        session_id = current_session_id()
        run_label = current_run_label()
        assert session_id
        STORE.apply(session_id, run_label, "init", tasks_text="Create artifact\nVerify artifact")
        STORE.apply(session_id, run_label, "update", task_id=1, status="done", notes="PR created")
        report_live_usage(
            "gpt-5.6-sol",
            prompt_tokens=10_000_000,
            completion_tokens=1_000_000,
        )
        return {"output": "must not escape", "intermediate_steps": [], "raw_result": None}


class _DeadlineCrossingResult(dict):
    def __init__(self, clock, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._clock = clock

    def get(self, key, default=None):
        if key == "error":
            self._clock.now = 1061.0
        return super().get(key, default)


class _WarningThresholdResult(dict):
    def __init__(self, clock, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._clock = clock

    def get(self, key, default=None):
        if key == "error":
            self._clock.now = 1040.0
        return super().get(key, default)


class _RuntimeWarningExecutor:
    def __init__(self, clock):
        self.clock = clock

    def invoke(self, payload, context=None):
        del payload, context
        return _WarningThresholdResult(
            self.clock,
            output="CLEAN_USER_FACING_ANSWER",
            intermediate_steps=[],
            raw_result=None,
        )


class _RuntimeCrossingExecutor:
    def __init__(self, clock, *, complete: bool = True):
        self.clock = clock
        self.complete = complete
        self.calls = 0

    def invoke(self, payload, context=None):
        del payload, context
        self.calls += 1
        session_id = current_session_id()
        run_label = current_run_label()
        assert session_id
        STORE.apply(session_id, run_label, "init", tasks_text="Create artifact\nVerify artifact")
        STORE.apply(session_id, run_label, "update", task_id=1, status="done", notes="created")
        if self.complete:
            STORE.apply(session_id, run_label, "update", task_id=2, status="done", notes="verified")
        return _DeadlineCrossingResult(
            self.clock,
            output="ACTUAL_RUNTIME_FINAL_ANSWER",
            intermediate_steps=[],
            raw_result=None,
        )


class _ToolCapExecutor:
    def __init__(self, *, complete: bool = True):
        self.complete = complete
        self.calls = 0

    def invoke(self, payload, context=None):
        del payload, context
        self.calls += 1
        session_id = current_session_id()
        run_label = current_run_label()
        assert session_id
        STORE.apply(session_id, run_label, "init", tasks_text="Create artifact\nVerify artifact")
        STORE.apply(session_id, run_label, "update", task_id=1, status="done", notes="created")
        if self.complete:
            STORE.apply(session_id, run_label, "update", task_id=2, status="done", notes="verified")
        return {
            "output": "ACTUAL_TOOL_CAP_FINAL_ANSWER",
            "intermediate_steps": [
                {"tool": "web_search", "output": "one"},
                {"tool": "web_extract", "output": "two"},
            ],
            "raw_result": None,
        }


class _RuntimeWatchdogRaceExecutor:
    def __init__(self, clock):
        self.clock = clock
        self.calls = 0

    def invoke(self, payload, context=None):
        del payload, context
        self.calls += 1
        session_id = current_session_id()
        run_label = current_run_label()
        assert session_id
        STORE.apply(session_id, run_label, "init", tasks_text="Create artifact\nVerify artifact")
        STORE.apply(session_id, run_label, "update", task_id=1, status="done", notes="created")
        STORE.apply(session_id, run_label, "update", task_id=2, status="done", notes="verified")
        cancel_event = current_cancellation_event()
        assert cancel_event is not None
        self.clock.now = 1061.0
        assert cancel_event.wait(timeout=1.0)
        return {
            "output": "QUEUED_RUNTIME_FINAL_ANSWER",
            "intermediate_steps": [],
            "raw_result": None,
        }


class _ToolLimitEventExecutor:
    def __init__(self):
        self.calls = 0

    def invoke(self, payload, context=None):
        del payload, context
        self.calls += 1
        session_id = current_session_id()
        run_label = current_run_label()
        assert session_id
        STORE.apply(session_id, run_label, "init", tasks_text="Create artifact\nVerify artifact")
        STORE.apply(session_id, run_label, "update", task_id=1, status="done", notes="created")
        STORE.apply(session_id, run_label, "update", task_id=2, status="done", notes="verified")
        emit_limit_reached("tools", {"used": 2, "max_tools_used": 2})
        return {
            "output": "TOOL_EVENT_FINAL_ANSWER",
            "intermediate_steps": [],
            "raw_result": None,
        }


class _ObservableExecutor:
    def invoke(self, payload, context=None):
        del payload, context
        return {
            "output": "observable result",
            "intermediate_steps": [],
            "raw_result": SimpleNamespace(
                raw_responses=[],
                time_to_first_token_seconds=0.42,
            ),
        }


class _ExplicitResumeCompactionExecutor(_ObservableExecutor):
    def __init__(self):
        self.compaction_calls = []

    def compact_for_resume(self, focus_instructions):
        self.compaction_calls.append(focus_instructions)
        return ResumeCompactionResult(
            backend="test",
            method="test_compactor",
            attempted=True,
            succeeded=True,
            duration_seconds=1.25,
            raw_responses=[
                {
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 20,
                        "input_tokens_details": {
                            "cached_tokens": 40,
                            "cache_write_tokens": 0,
                        },
                    }
                }
            ],
        )


class _TestChack(Chack):
    def _get_executor(self, *args, **kwargs):
        del args, kwargs
        return _CompletedThenLimitedExecutor()


class _RuntimeLimitChack(Chack):
    def _get_executor(self, *args, **kwargs):
        del args, kwargs
        return _CompletedThenRuntimeLimitedExecutor()


class _ToolLimitChack(Chack):
    def _get_executor(self, *args, **kwargs):
        del args, kwargs
        return _CompletedThenToolLimitedExecutor()


class _StuckLimitChack(Chack):
    def _get_executor(self, *args, **kwargs):
        del args, kwargs
        return _CompletedThenStuckExecutor()


class _LiveCostChack(Chack):
    def _get_executor(self, *args, **kwargs):
        del args, kwargs
        return _CompletedWithLiveCostExecutor()


class _IncompleteLiveCostChack(Chack):
    def _get_executor(self, *args, **kwargs):
        del args, kwargs
        return _IncompleteWithLiveCostExecutor()


class _InjectedExecutorChack(Chack):
    executor: object | None = None

    def _get_executor(self, *args, **kwargs):
        del args, kwargs
        return self.executor


def _fallback_config() -> ChackConfig:
    return ChackConfig(
        model=ModelConfig(primary="test-model", provider="openai"),
        agent=AgentConfig(
            self_critique_enabled=False,
            max_cost_usd=10,
            main_action="test",
            sub_action="completed-limit",
        ),
        session=SessionConfig(long_term_memory_enabled=False),
        tools=replace(ToolsConfig(), min_tools_used=0),
        credentials=CredentialsConfig(),
        logging=LoggingConfig(level="ERROR"),
        system_prompt="test system",
        env={},
    )


class _ModelRecordingChack(Chack):
    seen_models: list[str] = []

    def _get_executor(self, *args, **kwargs):
        del args, kwargs
        type(self).seen_models.append(self.config.model.primary)
        return _ObservableExecutor()


def test_alias_set_after_construction_runs_its_current_model(isolated_run_state):
    agent = _ModelRecordingChack(_fallback_config())
    agent.config.model.primary = "OPENAI_BEST_QUALITY"
    with patch("chack_agent.model_aliases._refresh_remote_alias_caches"), patch(
        "chack_agent.model_aliases._REMOTE_MODEL_CACHE", {"OPENAI_BEST_QUALITY": "gpt-6-sol"}
    ):
        agent.run(
            "alias-after-init",
            "do work",
            enable_self_critique=False,
            require_task_steps_manager_init_first=False,
        )

    assert _ModelRecordingChack.seen_models == ["gpt-6-sol"]


def test_completed_task_result_survives_late_cost_timeout(isolated_run_state):
    result = _TestChack(_fallback_config()).run(
        "completed-limit",
        "do work",
        enable_self_critique=False,
        require_task_steps_manager_init_first=False,
    )

    assert "requested work completed" in result.output.lower()
    assert "Create artifact — PR created" in result.output
    assert "Verify artifact — PR verified" in result.output
    assert "Finalization limit" in result.output


def test_run_result_exposes_prompt_characters_and_first_token_latency(
    isolated_run_state,
):
    agent = _InjectedExecutorChack(_fallback_config())
    agent.executor = _ObservableExecutor()

    result = agent.run(
        "observable-run",
        "do observable work",
        enable_self_critique=False,
        require_task_steps_manager_init_first=False,
    )

    assert result.time_to_first_token_seconds == 0.42
    assert result.time_to_first_token_source == "backend_first_response_event"
    assert result.initial_prompt_chars > len("do observable work")


def test_resume_compaction_is_opt_in_and_its_usage_is_counted(
    isolated_run_state,
):
    agent = _InjectedExecutorChack(_fallback_config())
    executor = _ExplicitResumeCompactionExecutor()
    agent.executor = executor

    normal = agent.run(
        "observable-run",
        "first turn",
        enable_self_critique=False,
        require_task_steps_manager_init_first=False,
    )
    compacted = agent.run(
        "observable-run",
        "next turn",
        enable_self_critique=False,
        require_task_steps_manager_init_first=False,
        compact_before_resume=True,
        resume_compaction_instructions="Preserve the current checks.",
    )

    assert normal.resume_compaction_attempted is False
    assert executor.compaction_calls == ["Preserve the current checks."]
    assert compacted.resume_compaction_attempted is True
    assert compacted.resume_compaction_succeeded is True
    assert compacted.resume_compaction_method == "test_compactor"
    assert compacted.resume_compaction_duration_seconds == 1.25
    assert compacted.prompt_tokens == 100
    assert compacted.completion_tokens == 20
    assert compacted.cached_prompt_tokens == 40


class _CancelledBeforeResumeExecutor(_ObservableExecutor):
    """Its run was cancelled (e.g. no budget left) when the resume compaction starts."""

    def __init__(self):
        self.invocations = 0

    def compact_for_resume(self, focus_instructions):
        raise RunCancelled("Run cancelled before its compaction call.")

    def invoke(self, payload, context=None):
        self.invocations += 1
        return super().invoke(payload, context)


def test_a_run_cancelled_before_its_resume_compaction_makes_no_model_call(isolated_run_state):
    agent = _InjectedExecutorChack(_fallback_config())
    executor = _CancelledBeforeResumeExecutor()
    agent.executor = executor

    with pytest.raises(RunCancelled):
        agent.run(
            "cancelled-resume",
            "next turn",
            enable_self_critique=False,
            require_task_steps_manager_init_first=False,
            compact_before_resume=True,
        )

    assert executor.invocations == 0


def test_completed_task_does_not_hide_a_stuck_worker(isolated_run_state, caplog):
    with caplog.at_level("ERROR", logger="chack.agent"), pytest.raises(
        TimeoutError, match="did not stop in time"
    ):
        _StuckLimitChack(_fallback_config()).run(
            "completed-stuck",
            "do work",
            enable_self_critique=False,
            require_task_steps_manager_init_first=False,
        )

    [record] = [r for r in caplog.records if r.getMessage().startswith("Run failed")]
    assert record.levelname == "ERROR"


@pytest.mark.parametrize("agent_type", [_RuntimeLimitChack, _ToolLimitChack])
def test_completed_task_result_survives_other_late_limits(
    isolated_run_state,
    agent_type,
):
    result = agent_type(_fallback_config()).run(
        "completed-limit",
        "do work",
        enable_self_critique=False,
        require_task_steps_manager_init_first=False,
    )

    assert "requested work completed" in result.output.lower()
    assert "Create artifact — PR created" in result.output
    assert "Verify artifact — PR verified" in result.output
    assert "Finalization limit" in result.output


def _live_cost_config() -> ChackConfig:
    config = _fallback_config()
    return replace(
        config,
        model=replace(config.model, primary="gpt-5.6-sol"),
        agent=replace(
            config.agent,
            max_cost_usd=0.000001,
            self_critique_enabled=True,
            self_critique_rounds=2,
        ),
    )


def test_completed_live_cost_crossing_preserves_actual_executor_output(isolated_run_state):
    _CompletedWithLiveCostExecutor.calls = 0
    result = _LiveCostChack(_live_cost_config()).run(
        "completed-live-cost",
        "do work",
        enable_self_critique=True,
        self_critique_rounds_override=2,
        require_task_steps_manager_init_first=False,
    )

    assert result.output == "ACTUAL_FINAL_ANSWER_FROM_EXECUTOR"
    assert result.limit_reached == "cost_after_completion"
    assert result.completion_preserved_after_limit is True
    assert _CompletedWithLiveCostExecutor.calls == 1


def test_incomplete_live_cost_crossing_still_raises(isolated_run_state):
    with pytest.raises(TimeoutError, match="max cost budget"):
        _IncompleteLiveCostChack(_live_cost_config()).run(
            "incomplete-live-cost",
            "do work",
            enable_self_critique=False,
            require_task_steps_manager_init_first=False,
        )


def test_task_snapshot_completion_requires_all_tasks_done():
    assert not _task_snapshot_is_complete({"completed": True, "tasks_total": 2, "tasks_done": 1})
    assert not _task_snapshot_is_complete({"completed": True, "tasks_total": 0, "tasks_done": 0})
    assert _task_snapshot_is_complete({"completed": True, "tasks_total": 2, "tasks_done": 2})


def test_runtime_warning_is_internal_and_does_not_modify_user_output(
    isolated_run_state,
    monkeypatch,
):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(agent_module, "time", SimpleNamespace(time=lambda: clock.now))
    config = _fallback_config()
    config = replace(
        config,
        agent=replace(config.agent, max_runtime_minutes=1, max_cost_usd=0),
    )
    agent = _InjectedExecutorChack(config)
    agent.executor = _RuntimeWarningExecutor(clock)

    result = agent.run(
        "runtime-warning",
        "do work",
        enable_self_critique=False,
        require_task_steps_manager_init_first=False,
    )

    assert result.output == "CLEAN_USER_FACING_ANSWER"


@pytest.mark.parametrize("complete", [True, False])
def test_runtime_crossing_after_result_is_strict_and_skips_critique(
    isolated_run_state,
    monkeypatch,
    complete,
):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(agent_module, "time", SimpleNamespace(time=lambda: clock.now))
    config = _fallback_config()
    config = replace(
        config,
        agent=replace(
            config.agent,
            max_runtime_minutes=1,
            max_cost_usd=0,
            self_critique_enabled=True,
            self_critique_rounds=2,
        ),
    )
    executor = _RuntimeCrossingExecutor(clock, complete=complete)
    agent = _InjectedExecutorChack(config)
    agent.executor = executor

    if not complete:
        with pytest.raises(TimeoutError, match="max runtime"):
            agent.run(
                "runtime-crossing-incomplete",
                "do work",
                self_critique_rounds_override=2,
                require_task_steps_manager_init_first=False,
            )
    else:
        result = agent.run(
            "runtime-crossing-complete",
            "do work",
            self_critique_rounds_override=2,
            require_task_steps_manager_init_first=False,
        )
        assert result.output == "ACTUAL_RUNTIME_FINAL_ANSWER"
        assert result.limit_reached == "runtime_after_completion"
        assert result.completion_preserved_after_limit is True
    assert executor.calls == 1


@pytest.mark.parametrize("complete", [True, False])
def test_exact_tool_cap_is_terminal_and_skips_critique(isolated_run_state, complete):
    config = _fallback_config()
    config = replace(
        config,
        agent=replace(
            config.agent,
            max_cost_usd=0,
            self_critique_enabled=True,
            self_critique_rounds=2,
        ),
        tools=replace(config.tools, min_tools_used=0, max_tools_used=2),
    )
    executor = _ToolCapExecutor(complete=complete)
    agent = _InjectedExecutorChack(config)
    agent.executor = executor

    result = agent.run(
        f"tool-cap-{'complete' if complete else 'incomplete'}",
        "do work",
        self_critique_rounds_override=2,
        require_task_steps_manager_init_first=False,
    )

    assert result.output.startswith("ACTUAL_TOOL_CAP_FINAL_ANSWER")
    assert result.output.count("Budget critical:") == 1
    assert "2/2 counted tools" in result.output
    assert result.limit_reached == ("tools_after_completion" if complete else "tools")
    assert result.completion_preserved_after_limit is complete
    assert executor.calls == 1


class _StructuredToolCapExecutor(_ToolCapExecutor):
    answer = {"status": "IMPROVED", "summary": "patched"}

    def invoke(self, payload, context=None):
        return {**super().invoke(payload, context), "output": json.dumps(self.answer)}


def test_schema_answer_at_tool_cap_stays_parseable_json(isolated_run_state):
    config = _fallback_config()
    config = replace(
        config,
        agent=replace(
            config.agent,
            max_cost_usd=0,
            output_schema_json={
                "type": "object",
                "properties": {"status": {"type": "string"}, "summary": {"type": "string"}},
                "required": ["status", "summary"],
                "additionalProperties": False,
            },
        ),
        tools=replace(config.tools, min_tools_used=0, max_tools_used=2),
    )
    agent = _InjectedExecutorChack(config)
    agent.executor = _StructuredToolCapExecutor()

    result = agent.run("tool-cap-structured", "do work", require_task_steps_manager_init_first=False)

    assert json.loads(result.output) == _StructuredToolCapExecutor.answer
    assert result.limit_reached == "tools_after_completion"


def test_runtime_watchdog_preserves_success_queued_during_cancellation(
    isolated_run_state,
    monkeypatch,
):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(agent_module, "time", SimpleNamespace(time=lambda: clock.now))
    config = _fallback_config()
    config = replace(
        config,
        agent=replace(config.agent, max_runtime_minutes=1, max_cost_usd=0),
    )
    executor = _RuntimeWatchdogRaceExecutor(clock)
    agent = _InjectedExecutorChack(config)
    agent.executor = executor
    monkeypatch.setattr(agent, "_stop_thread", lambda _worker: None)

    result = agent.run(
        "runtime-watchdog-race",
        "do work",
        require_task_steps_manager_init_first=False,
    )

    assert result.output == "QUEUED_RUNTIME_FINAL_ANSWER"
    assert result.limit_reached == "runtime_after_completion"
    assert result.completion_preserved_after_limit is True
    assert executor.calls == 1


def test_tool_limit_event_is_terminal_when_denied_step_is_omitted(isolated_run_state):
    config = _fallback_config()
    config = replace(
        config,
        agent=replace(
            config.agent,
            max_runtime_minutes=1,
            max_cost_usd=0,
            self_critique_enabled=True,
            self_critique_rounds=2,
        ),
        tools=replace(config.tools, min_tools_used=0, max_tools_used=2),
    )
    executor = _ToolLimitEventExecutor()
    agent = _InjectedExecutorChack(config)
    agent.executor = executor

    result = agent.run(
        "tool-limit-event",
        "do work",
        self_critique_rounds_override=2,
        require_task_steps_manager_init_first=False,
    )

    assert result.output == "TOOL_EVENT_FINAL_ANSWER"
    assert result.limit_reached == "tools_after_completion"
    assert result.completion_preserved_after_limit is True
    assert executor.calls == 1


class _UsageExecutor(_ObservableExecutor):
    def invoke(self, payload, context=None):
        result = super().invoke(payload, context)
        usage = SimpleNamespace(
            input_tokens=1200,
            output_tokens=80,
            input_tokens_details=SimpleNamespace(cached_tokens=300),
        )
        result["raw_result"].raw_responses = [SimpleNamespace(usage=usage)]
        return result


class _ToolCountingExecutor(_UsageExecutor):
    """Reports one ``search`` call per model call."""

    def invoke(self, payload, context=None):
        result = super().invoke(payload, context)
        result["intermediate_steps"] = [(SimpleNamespace(tool="search", tool_input={}), "ok")]
        return result


def _priced_table(**models):
    return PricingTable(models={name: ModelPricing(*rates) for name, rates in models.items()})


def test_unpriced_model_usage_is_reported_instead_of_silently_uncapped(isolated_run_state, caplog):
    config = replace(_fallback_config(), logging=LoggingConfig(level="WARNING"))
    config.agent.price_unknown_models = False
    agent = _InjectedExecutorChack(config)
    agent.executor = _UsageExecutor()

    with caplog.at_level("WARNING"):
        result = agent.run(
            "unpriced-run",
            "do work",
            enable_self_critique=False,
            require_task_steps_manager_init_first=False,
        )

    assert result.prompt_tokens == 1200
    assert result.total_cost is None
    warnings = [record.getMessage() for record in caplog.records if "No price for model" in record.getMessage()]
    assert warnings and "test-model" in warnings[0]
    assert "max_cost_usd cannot stop them" in warnings[0]


def test_unknown_model_is_costed_at_its_family_top_rate(isolated_run_state, caplog):
    config = replace(_fallback_config(), logging=LoggingConfig(level="WARNING"))
    config.model.primary = "claude-future-9"
    agent = _InjectedExecutorChack(config)
    agent._pricing = _priced_table(
        **{"claude-cheap-1": (1.0, 0.1, 5.0), "claude-top-1": (10.0, 1.0, 50.0), "gpt-x": (100.0, 10.0, 500.0)}
    )
    agent.executor = _UsageExecutor()

    with caplog.at_level("WARNING"):
        result = agent.run(
            "fallback-run",
            "do work",
            enable_self_critique=False,
            require_task_steps_manager_init_first=False,
        )

    # 900 uncached + 300 cached input, 80 output at claude-top-1 rates.
    expected = (900 * 10.0 + 300 * 1.0 + 80 * 50.0) / 1_000_000
    assert result.total_cost == pytest.approx(expected)
    messages = [record.getMessage() for record in caplog.records]
    assert any("claude-future-9" in m and "claude-top-1" in m for m in messages)
    assert not any("left out of the run cost" in m for m in messages)


def test_run_reports_cache_hit_rate_and_cost_per_model_and_attempt(isolated_run_state):
    config = _fallback_config()
    config.tools.min_tools_used = 2
    agent = _InjectedExecutorChack(config)
    agent._pricing = _priced_table(**{"test-model": (2.0, 0.2, 8.0)})
    agent.executor = _ToolCountingExecutor()

    result = agent.run(
        "breakdown-run",
        "do work",
        enable_self_critique=False,
        require_task_steps_manager_init_first=False,
    )

    attempts = result.cost_breakdown["by_attempt"]
    # The first call used one tool, so a reminder ran a second model call.
    assert [row["attempt"] for row in attempts] == [1, 2]
    per_call = (900 * 2.0 + 300 * 0.2 + 80 * 8.0) / 1_000_000
    assert all(row["cost_usd"] == pytest.approx(per_call) for row in attempts)
    by_model = result.cost_breakdown["by_model"]
    assert by_model["test-model"]["role"] == "main"
    assert by_model["test-model"]["prompt_tokens"] == 2400
    assert by_model["test-model"]["cost_usd"] == pytest.approx(result.total_cost)
    assert result.cache_hit_rate == pytest.approx(0.25)


class _FailingAfterWorkExecutor(_ToolCountingExecutor):
    """Makes model calls and a tool call, then the backend fails (a gateway 504)."""

    def invoke(self, payload, context=None):
        result = super().invoke(payload, context)
        result["output"] = (
            'ERROR: Gemini result error: [API Error: got status: undefined. '
            '{"error":{"message":"upstream request timeout","code":504}}]'
        )
        return result


def test_a_backend_failure_reports_the_usage_and_cost_it_spent(isolated_run_state):
    config = _fallback_config()
    agent = _InjectedExecutorChack(config)
    agent._pricing = _priced_table(**{"test-model": (2.0, 0.2, 8.0)})
    agent.executor = _FailingAfterWorkExecutor()

    result = agent.run(
        "failed-run",
        "do work",
        enable_self_critique=False,
        require_task_steps_manager_init_first=False,
    )

    assert result.prompt_tokens == 1200
    assert result.completion_tokens == 80
    assert result.cached_prompt_tokens == 300
    expected = (900 * 2.0 + 300 * 0.2 + 80 * 8.0) / 1_000_000
    assert result.total_cost == pytest.approx(expected)
    assert [row["attempt"] for row in result.cost_breakdown["by_attempt"]] == [1]
    assert result.tools_used == 1


class _SessionExecutor(_FailingAfterWorkExecutor):
    """A CLI executor that reports its session and can adopt an earlier one."""

    def __init__(self, usable=True):
        super().__init__()
        self.usable = usable
        self.adopted = None

    def adopt_cli_session(self, handle):
        if not self.usable:
            return False
        self.adopted = handle
        return True

    def cli_session_handle(self):
        return dict(self.adopted) if self.adopted else {"backend": "gemini", "session_id": "s-1", "home": "/h/1"}


def test_a_failed_run_leaves_its_cli_session_and_a_later_run_resumes_it(isolated_run_state):
    agent = _InjectedExecutorChack(_fallback_config())
    agent.executor = _SessionExecutor()
    agent.run("first", "do work", enable_self_critique=False, require_task_steps_manager_init_first=False)
    handle = agent.last_cli_session

    later = _InjectedExecutorChack(_fallback_config())
    later.executor = _SessionExecutor()
    later.run("second", "do work", enable_self_critique=False, require_task_steps_manager_init_first=False,
              resume_cli_session=handle)

    assert handle == {"backend": "gemini", "session_id": "s-1", "home": "/h/1"}
    assert later.executor.adopted == handle
    assert later.last_cli_session == handle


def test_a_cli_session_the_backend_cannot_use_leaves_the_run_on_a_new_session(isolated_run_state, caplog):
    agent = _InjectedExecutorChack(_fallback_config())
    agent.executor = _SessionExecutor(usable=False)

    with caplog.at_level("WARNING", logger="chack.agent"):
        agent.run("run", "do work", enable_self_critique=False, require_task_steps_manager_init_first=False,
                  resume_cli_session={"backend": "gemini", "session_id": "s-1", "home": "/missing"})

    assert agent.executor.adopted is None
    assert "cannot resume the given CLI session; starting a new one" in caplog.text


def test_default_run_does_not_ask_for_more_tool_calls(isolated_run_state):
    config = _fallback_config()
    config.tools = ToolsConfig()
    agent = _InjectedExecutorChack(config)
    agent.executor = _UsageExecutor()

    result = agent.run(
        "no-minimum-run",
        "answer directly",
        enable_self_critique=False,
        require_task_steps_manager_init_first=False,
    )

    assert len(result.cost_breakdown["by_attempt"]) == 1
    assert result.cache_hit_rate == pytest.approx(0.25)
