"""Gemini CLI answers that drift from the output schema get one repair turn.

A fake ``gemini`` executable records its arguments and replays a scripted
stream-json run per call, so the real subprocess path is exercised.
"""
from __future__ import annotations

import json
import os
import sys
import textwrap

import pytest

from chack_agent.agent import _backend_failure_reason
from chack_agent.backends import gemini_cli_backend
from chack_agent.backends.final_answer import FINAL_ANSWER_TURNS
from chack_agent.config import (
    AgentConfig,
    ChackConfig,
    CredentialsConfig,
    LoggingConfig,
    ModelConfig,
    SessionConfig,
    ToolsConfig,
)

FAKE_GEMINI = textwrap.dedent(
    """
    import json, os, sys
    record = os.environ["FAKE_GEMINI_RECORD"]
    calls = []
    if os.path.exists(record):
        with open(record) as handle:
            calls = json.load(handle)
    calls.append(sys.argv[1:])
    with open(record, "w") as handle:
        json.dump(calls, handle)
    settings_path = os.path.join(os.environ["GEMINI_CLI_HOME"], ".gemini", "settings.json")
    with open(settings_path) as handle:
        model_settings = json.load(handle)["model"]
    turn_budget = model_settings["maxSessionTurns"]
    with open(record + ".turns", "a") as handle:
        handle.write(f"{turn_budget}\\n")
    with open(record + ".prompts", "a") as handle:
        handle.write(json.dumps(sys.stdin.read()) + "\\n")
    if os.path.exists("/proc/self/oom_score_adj"):
        import subprocess
        started = subprocess.run(
            [sys.executable, "-c", "print(open('/proc/self/oom_score_adj').read().strip())"],
            capture_output=True, text=True,
        ).stdout.strip()
        with open("/proc/self/oom_score_adj") as handle:
            own = handle.read().strip()
        with open(record + ".oom", "a") as handle:
            handle.write(json.dumps({"cli": own, "started": started}) + "\\n")
    with open(os.environ["FAKE_GEMINI_SCENARIO"]) as handle:
        runs = json.load(handle)
    run = runs[min(len(calls), len(runs)) - 1]
    for line in run.get("stderr", []):
        print(line, file=sys.stderr, flush=True)
    events = run.get("events", [])
    if run.get("loop_detector_fires") and not model_settings.get("disableLoopDetection"):
        # Like the real CLI: the loop stop drops the answer the turn produced.
        events = [e for e in events if e["type"] != "message"]
        events.insert(-1, {"type": "error", "severity": "warning", "message": "Loop detected, stopping execution"})
    for event in events:
        print(json.dumps(event), flush=True)
    if run.get("signal"):
        import signal
        os.kill(os.getpid(), run["signal"])
    sys.exit(run.get("exit", 0))
    """
)

SCHEMA = {
    "type": "object",
    "properties": {
        "result": {
            "type": "object",
            "properties": {"service_id": {"type": "string"}, "assessment": {"type": "string"}},
            "required": ["service_id", "assessment"],
            "additionalProperties": False,
        }
    },
    "required": ["result"],
    "additionalProperties": False,
}
VALID = {"result": {"service_id": "svc-1", "assessment": "exploitable"}}
DRIFTED = {"findings": [{"observation": "open port"}], "summary": "done"}


def _run(answer, *, session="gem-1", tool_id="t1", input_tokens=100, output_tokens=10):
    return {
        "events": [
            {"type": "init", "session_id": session},
            {"type": "tool_use", "tool_id": tool_id, "tool_name": "exec", "parameters": {"command": "id"}},
            {"type": "tool_result", "tool_id": tool_id, "status": "success", "output": "uid=0"},
            {"type": "message", "role": "assistant", "content": answer},
            {
                "type": "result",
                "status": "success",
                "stats": {"input_tokens": input_tokens, "output_tokens": output_tokens, "cached": 0},
            },
        ]
    }


@pytest.fixture
def fake_gemini(tmp_path, monkeypatch):
    script = tmp_path / "gemini"
    script.write_text(f"#!{sys.executable}\n{FAKE_GEMINI}", encoding="utf-8")
    script.chmod(0o755)
    record = tmp_path / "calls.json"
    scenario = tmp_path / "scenario.json"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CHACK_GEMINI_HOME", str(tmp_path / "gemini-homes"))
    monkeypatch.setenv("GEMINI_CLI_PATH", str(script))
    monkeypatch.setenv("FAKE_GEMINI_RECORD", str(record))
    monkeypatch.setenv("FAKE_GEMINI_SCENARIO", str(scenario))
    for name in ("GOOGLE_GEMINI_BASE_URL", "CHACK_GEMINI_EXEC_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    class Fake:
        def script(self, runs):
            scenario.write_text(json.dumps(runs), encoding="utf-8")

        @property
        def calls(self):
            return json.loads(record.read_text(encoding="utf-8")) if record.exists() else []

        @property
        def turn_budgets(self):
            path = tmp_path / "calls.json.turns"
            return [int(line) for line in path.read_text(encoding="utf-8").split()] if path.exists() else []

        @property
        def oom_scores(self):
            path = tmp_path / "calls.json.oom"
            lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
            return [json.loads(line) for line in lines]

        @property
        def prompts(self):
            path = tmp_path / "calls.json.prompts"
            lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
            return [json.loads(line) for line in lines]

    return Fake()


def _executor(schema=SCHEMA, *, gemini_run_turns=0, max_turns=4, max_context_tokens=0):
    config = ChackConfig(
        model=ModelConfig(primary="gemini-3-flash", provider="gemini", max_context_tokens=max_context_tokens),
        agent=AgentConfig(main_action="test", sub_action="test", output_schema_json=schema, output_schema_name="answer", gemini_run_turns=gemini_run_turns),
        session=SessionConfig(max_turns=max_turns),
        tools=ToolsConfig(exec_enabled=True, task_steps_manager_enabled=False, native_web_search_enabled=False),
        credentials=CredentialsConfig(gemini_api_key="fake-key"),
        logging=LoggingConfig(),
        system_prompt="system",
        env={},
    )
    return gemini_cli_backend.build_executor(
        config, system_prompt="system", max_turns=max_turns, memory_max_messages=10, memory_reset_to_messages=5
    )


def test_drifted_answer_is_repaired_in_the_same_session_and_both_turns_are_counted(fake_gemini):
    fake_gemini.script([
        _run(json.dumps(DRIFTED), input_tokens=1000, output_tokens=50),
        _run(json.dumps(VALID), tool_id="t2", input_tokens=1100, output_tokens=20),
    ])

    result = _executor().invoke({"input": "Assess the service."})

    assert json.loads(result["output"]) == VALID
    first, second = fake_gemini.calls
    assert "-r" not in first
    assert second[second.index("-r") + 1] == "gem-1"
    usage = [response["usage"] for response in result["raw_result"].raw_responses]
    assert sum(item["input_tokens"] for item in usage) == 2100
    assert sum(item["output_tokens"] for item in usage) == 70
    assert [step[0].tool_input["tool_id"] for step in result["intermediate_steps"]] == ["t1", "t2"]


def test_scoped_run_chunks_continue_the_same_session_and_repair_the_answer(fake_gemini):
    fake_gemini.script([
        _turn_limit_run(),
        _run(json.dumps(DRIFTED), tool_id="t2"),
        _run(json.dumps(VALID), tool_id="t3"),
    ])

    result = _executor(gemini_run_turns=2, max_turns=5, max_context_tokens=100_000).invoke({"input": "Assess the service."})

    assert json.loads(result["output"]) == VALID
    assert fake_gemini.turn_budgets == [2, 2, 1]
    assert all(call[call.index("-r") + 1] == "gem-1" for call in fake_gemini.calls[1:])
    assert "Continue the task" in fake_gemini.prompts[1]
    assert "'result' is a required property" in fake_gemini.prompts[2]
    assert [step[0].tool_input["tool_id"] for step in result["intermediate_steps"]] == ["t1", "t2", "t3"]


def test_valid_answer_is_not_repaired(fake_gemini):
    fake_gemini.script([_run("Done:\n```json\n" + json.dumps(VALID) + "\n```")])

    result = _executor().invoke({"input": "Assess the service."})

    assert json.loads(result["output"]) == VALID
    assert len(fake_gemini.calls) == 1


@pytest.mark.parametrize("failure", ["backend_policy_refusal", "connection reset by peer"])
def test_failed_repair_of_empty_answer_exposes_cause_and_retains_steps_and_usage(fake_gemini, failure):
    failed = _run("", tool_id="repair-tool", input_tokens=7, output_tokens=1)
    failed["exit"] = 1
    failed["stderr"] = [failure]
    fake_gemini.script([_run("", input_tokens=100, output_tokens=10), failed])

    result = _executor().invoke({"input": "Assess the service."})

    assert result["output"].startswith("ERROR: Gemini exec failed (exit=1)")
    assert failure in result["output"]
    assert len(fake_gemini.calls) == 2
    assert [step[0].tool_input["tool_id"] for step in result["intermediate_steps"]] == ["t1", "repair-tool"]
    usage = [row["usage"] for row in result["raw_result"].raw_responses if "usage" in row]
    assert sum(row["input_tokens"] for row in usage) == 107
    assert sum(row["output_tokens"] for row in usage) == 11


_STEP = {
    "type": "object",
    "properties": {"code": {"type": "string"}, "flow_title": {"type": "string"}, "branch_id": {"type": "string"}},
    "required": ["code"],
    "additionalProperties": False,
}
OPTIONAL_FIELDS_SCHEMA = {
    "type": "object",
    "properties": {"result": {
        "type": "object",
        "properties": {"steps": {"type": "array", "items": _STEP}},
        "required": ["steps"],
        "additionalProperties": False,
    }},
    "required": ["result"],
    "additionalProperties": False,
}


def test_an_answer_leaving_out_optional_fields_is_not_repaired(fake_gemini):
    answer = {"result": {"steps": [{"code": "x"}]}}
    fake_gemini.script([_run(json.dumps(answer))])

    result = _executor(schema=OPTIONAL_FIELDS_SCHEMA).invoke({"input": "Describe the flow."})

    assert json.loads(result["output"]) == answer
    assert len(fake_gemini.calls) == 1


def test_an_answer_leaving_out_a_required_field_is_repaired(fake_gemini):
    repaired = {"result": {"steps": [{"code": "x", "flow_title": "login"}]}}
    fake_gemini.script([_run(json.dumps({"result": {"steps": [{"flow_title": "login"}]}})), _run(json.dumps(repaired), tool_id="t2")])

    result = _executor(schema=OPTIONAL_FIELDS_SCHEMA).invoke({"input": "Describe the flow."})

    assert json.loads(result["output"]) == repaired
    assert len(fake_gemini.calls) == 2
    assert "'code' is a required property (at result.steps[0])" in fake_gemini.prompts[1]
    assert "flow_title' is a required" not in fake_gemini.prompts[1]


def test_answer_still_drifting_after_the_repair_is_returned_as_given(fake_gemini):
    fake_gemini.script([_run(json.dumps(DRIFTED)), _run("still prose")])

    result = _executor().invoke({"input": "Assess the service."})

    assert result["output"] == "still prose"
    assert len(fake_gemini.calls) == 2


def test_backend_error_is_not_repaired(fake_gemini):
    fake_gemini.script([{"events": [{"type": "init", "session_id": "gem-1"}], "exit": 3}])

    result = _executor().invoke({"input": "Assess the service."})

    assert result["output"].startswith("ERROR: Gemini exec failed (exit=3)")
    assert len(fake_gemini.calls) == 1


def test_without_a_session_to_resume_the_answer_is_returned_unrepaired(fake_gemini):
    fake_gemini.script([_run(json.dumps(DRIFTED), session="")])

    result = _executor().invoke({"input": "Assess the service."})

    assert json.loads(result["output"]) == DRIFTED
    assert len(fake_gemini.calls) == 1


def test_without_a_schema_any_answer_is_final(fake_gemini):
    fake_gemini.script([_run("plain prose")])

    result = _executor(schema=None).invoke({"input": "Say something."})

    assert result["output"] == "plain prose"
    assert len(fake_gemini.calls) == 1


def _turn_limit_run(session="gem-1"):
    return {
        "events": [
            {"type": "init", "session_id": session},
            {"type": "tool_use", "tool_id": "t1", "tool_name": "exec", "parameters": {"command": "id"}},
            {"type": "tool_result", "tool_id": "t1", "status": "success", "output": "uid=0"},
            {
                "type": "result",
                "status": "error",
                "error": {"type": "FatalTurnLimitedError", "message": "Reached max session turns for this session."},
                "stats": {"input_tokens": 500, "output_tokens": 5, "cached": 0},
            },
        ]
    }


def test_run_stopped_at_the_turn_limit_resumes_once_for_the_final_answer(fake_gemini):
    fake_gemini.script([_turn_limit_run(), _run(json.dumps(VALID), tool_id="t2")])

    result = _executor().invoke({"input": "Assess the service."})

    assert json.loads(result["output"]) == VALID
    first, second = fake_gemini.calls
    assert second[second.index("-r") + 1] == "gem-1"
    assert fake_gemini.turn_budgets == [4, 2]
    assert "final answer" in fake_gemini.prompts[1]
    assert [step[0].tool_input["tool_id"] for step in result["intermediate_steps"]] == ["t1", "t2"]


def test_next_request_gets_the_full_turn_budget_again(fake_gemini):
    fake_gemini.script([_turn_limit_run(), _run(json.dumps(VALID)), _run(json.dumps(VALID))])
    executor = _executor()

    executor.invoke({"input": "Assess the service."})
    executor.invoke({"input": "Assess another service."})

    assert fake_gemini.turn_budgets == [4, 2, 4]


def test_turn_limit_again_on_the_final_answer_run_is_reported(fake_gemini):
    fake_gemini.script([_turn_limit_run(), _turn_limit_run()])

    result = _executor().invoke({"input": "Assess the service."})

    assert result["output"].startswith("ERROR: Gemini result error: Reached max session turns")
    assert len(fake_gemini.calls) == 2


def test_turn_limit_without_a_session_to_resume_is_reported(fake_gemini):
    fake_gemini.script([_turn_limit_run(session="")])

    result = _executor().invoke({"input": "Assess the service."})

    assert result["output"].startswith("ERROR: Gemini result error: Reached max session turns")
    assert len(fake_gemini.calls) == 1


def test_turn_ending_without_an_answer_resumes_to_finish_instead_of_reshaping_cli_events(fake_gemini):
    no_answer = _run("")
    no_answer["events"] = [event for event in no_answer["events"] if event["type"] != "message"]
    fake_gemini.script([no_answer, _run(json.dumps(VALID), tool_id="t2")])

    result = _executor().invoke({"input": "Assess the service."})

    assert json.loads(result["output"]) == VALID
    first, second = fake_gemini.calls
    assert second[second.index("-r") + 1] == "gem-1"
    assert "stats" not in fake_gemini.prompts[1] and "tool_id" not in fake_gemini.prompts[1]



def test_cli_warnings_printed_on_a_turn_without_an_answer_are_not_taken_as_the_answer(fake_gemini):
    no_answer = _run("")
    no_answer["events"] = [event for event in no_answer["events"] if event["type"] != "message"]
    no_answer["stderr"] = ["[WARN] Skipping unreadable directory: /proc/1/root", "Loaded cached credentials."]
    fake_gemini.script([no_answer, _run(json.dumps(VALID), tool_id="t2")])

    result = _executor().invoke({"input": "Assess the service."})

    assert json.loads(result["output"]) == VALID
    assert len(fake_gemini.calls) == 2
    # The model is asked to finish its task, not to reshape the CLI's warnings.
    assert fake_gemini.prompts[1].startswith("Your reply is not the final answer")


@pytest.mark.skipif(not os.path.exists("/proc/self/oom_score_adj"), reason="needs Linux /proc")
def test_out_of_memory_kills_pick_the_cli_and_what_it_starts_before_the_host_process(fake_gemini):
    fake_gemini.script([_run(json.dumps(VALID))])
    with open("/proc/self/oom_score_adj") as handle:
        host_score = handle.read().strip()

    result = _executor().invoke({"input": "Assess the service."})

    assert json.loads(result["output"]) == VALID
    assert fake_gemini.oom_scores == [{"cli": "500", "started": "500"}]
    with open("/proc/self/oom_score_adj") as handle:
        assert handle.read().strip() == host_score



def test_resuming_a_session_the_cli_did_not_keep_runs_the_turn_in_a_new_session_with_its_task(fake_gemini):
    no_answer = _run("")
    no_answer["events"] = [event for event in no_answer["events"] if event["type"] != "message"]
    gone = {"stderr": ["Error resuming session: No previous sessions found for this project."], "exit": 42}
    fake_gemini.script([no_answer, gone, _run(json.dumps(VALID), session="gem-2", tool_id="t2")])

    result = _executor().invoke({"input": "Assess the service."})

    assert json.loads(result["output"]) == VALID
    first, resumed, fresh = fake_gemini.calls
    assert resumed[resumed.index("-r") + 1] == "gem-1"
    assert "-r" not in fresh
    assert fake_gemini.prompts[2].startswith(fake_gemini.prompts[0])
    assert fake_gemini.prompts[2].endswith(fake_gemini.prompts[1])


def test_a_turn_the_cli_stops_on_loop_detection_says_so_and_names_the_events_it_skipped(fake_gemini, caplog):
    looped = _run("")
    looped["events"] = [event for event in looped["events"] if event["type"] != "message"]
    looped["events"][-1:-1] = [
        {"type": "error", "severity": "warning", "message": "Loop detected, stopping execution"},
        {"type": "thought_summary", "subject": "planning"},
        {"type": "thought_summary", "subject": "planning"},
    ]
    fake_gemini.script([looped, _run(json.dumps(VALID), tool_id="t2")])

    with caplog.at_level("WARNING", logger="chack.gemini_cli_backend"):
        result = _executor().invoke({"input": "Assess the service."})

    assert json.loads(result["output"]) == VALID
    messages = [record.getMessage() for record in caplog.records]
    assert any(m.startswith("Gemini CLI ended the turn on loop detection") for m in messages)
    empty = [m for m in messages if m.startswith("Gemini CLI turn ended without an answer after 1 tool steps")]
    assert len(empty) == 1
    assert "Loop detected, stopping execution" in empty[0]
    assert "'thought_summary': 2" in empty[0] and "last_model_answer=not relayed" in empty[0]


def test_a_cli_error_event_on_an_answered_turn_is_logged_and_the_answer_kept(fake_gemini, caplog):
    run = _run(json.dumps(VALID))
    run["events"].insert(1, {"type": "error", "severity": "error", "message": "Invalid stream " + "x" * 1000})
    fake_gemini.script([run])

    with caplog.at_level("WARNING", logger="chack.gemini_cli_backend"):
        result = _executor().invoke({"input": "Assess the service."})

    assert json.loads(result["output"]) == VALID
    reported = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Gemini CLI reported error: Invalid")]
    assert len(reported) == 1 and len(reported[0]) < 400
    assert not any("without an answer" in r.getMessage() for r in caplog.records)


def test_a_turn_the_cli_loop_detector_would_stop_keeps_its_answer(fake_gemini, caplog):
    run = _run(json.dumps(VALID))
    run["loop_detector_fires"] = True
    fake_gemini.script([run])

    with caplog.at_level("WARNING", logger="chack.gemini_cli_backend"):
        result = _executor().invoke({"input": "Assess the service."})

    assert json.loads(result["output"]) == VALID
    assert len(fake_gemini.calls) == 1
    assert not any("loop detection" in r.getMessage() for r in caplog.records)


def test_an_adopted_session_is_resumed_from_its_own_home(fake_gemini, tmp_path):
    home = tmp_path / "earlier-run-home"
    home.mkdir()
    fake_gemini.script([_run(json.dumps(VALID), session="gem-earlier")])
    executor = _executor()

    assert executor.adopt_cli_session({"backend": "gemini", "session_id": "gem-earlier", "home": str(home)})
    executor.invoke({"input": "continue"})

    args = fake_gemini.calls[0]
    assert args[args.index("-r") + 1] == "gem-earlier"
    assert (home / ".gemini" / "settings.json").exists()
    assert executor.cli_session_handle() == {"backend": "gemini", "session_id": "gem-earlier", "home": str(home)}


@pytest.mark.parametrize(
    "handle",
    [
        None,
        {"backend": "codex", "session_id": "gem-earlier", "home": "HOME"},
        {"backend": "gemini", "session_id": "../escape", "home": "HOME"},
        {"backend": "gemini", "session_id": "gem-earlier", "home": "relative/home"},
        {"backend": "gemini", "session_id": "gem-earlier", "home": "MISSING"},
    ],
)
def test_an_unusable_session_handle_leaves_the_run_on_a_new_session(fake_gemini, tmp_path, handle):
    home = tmp_path / "earlier-run-home"
    home.mkdir()
    if handle:
        handle = {**handle, "home": {"HOME": str(home), "MISSING": str(tmp_path / "gone")}.get(handle["home"], handle["home"])}
    fake_gemini.script([_run(json.dumps(VALID), session="gem-new")])
    executor = _executor()

    assert not executor.adopt_cli_session(handle)
    executor.invoke({"input": "start"})

    assert "-r" not in fake_gemini.calls[0]
    assert executor.cli_session_handle()["session_id"] == "gem-new"
    assert not (home / ".gemini").exists()


def test_cache_boundary_keeps_the_complete_user_message_and_schema(fake_gemini):
    from chack_agent.backends.prompt_cache import PROMPT_CACHE_BREAKPOINT

    fake_gemini.script([_run(json.dumps(VALID))])
    _executor().invoke({"input": f"shared text\n{PROMPT_CACHE_BREAKPOINT}task text"})
    [prompt] = fake_gemini.prompts
    assert prompt.split("### OUTPUT CONTRACT")[0].rstrip() == "shared text\ntask text"
    schema, _ = json.JSONDecoder().raw_decode(prompt.split("Schema:\n", 1)[1])
    assert schema == SCHEMA


@pytest.mark.parametrize("exit_code", [143, -15, 1])
def test_failed_cli_records_bounded_state_without_stream_content(fake_gemini, caplog, exit_code):
    secret = "customer-and-credential-content-not-for-diagnostics"
    failed = {
        "stderr": ["Warning: 256-color support not detected.", secret],
        "exit": exit_code,
        "events": [
            {"type": "init", "session_id": "gem-test"},
            {"type": "message", "role": "user", "content": secret * 1000},
            {"type": "tool_use", "tool_id": "pending", "tool_name": "exec", "parameters": {"command": secret}},
            {"type": "error", "severity": "warning", "message": "Loop detected"},
            {"type": secret, "message": secret},
        ],
    }
    # Python's sys.exit(-15) is 241, not a POSIX signal. Have the harmless
    # fixture signal only itself to exercise Popen's negative return code.
    if exit_code < 0:
        failed["signal"] = -exit_code
    fake_gemini.script([failed])
    with caplog.at_level("ERROR", logger="chack.gemini_cli_backend"):
        result = _executor().invoke({"input": secret})
    records = [r for r in caplog.records if r.message.startswith("Gemini CLI process failure ")]
    assert len(records) == 1
    state = json.loads(records[0].message.split("failure ", 1)[1])
    assert state["return_code"] == exit_code
    assert state["operation"] == "gemini_exec"
    assert state["transition"] == "running_to_backend_failure"
    assert state["timeout_seconds"] > 0
    assert state["elapsed_seconds"] >= 0
    assert state["prompt_chars"] >= len(secret)
    assert state["turn_limit"] == fake_gemini.turn_budgets[0]
    assert state["pending_tools"] == 1
    assert state["completed_tools"] == 0
    assert state["event_counts"]["other"] == 1
    assert state["last_event"] == "other"
    assert state["plain_lines"] == 2
    assert state["output_chars"] > 1000
    assert state["signal_number"] == (15 if exit_code == -15 else None)
    assert state["shell_signal_hint"] == (15 if exit_code == 143 else None)
    assert secret not in records[0].message
    assert len(records[0].message) < 1500
    assert result["output"].startswith(f"ERROR: Gemini exec failed (exit={exit_code})")
    assert secret in result["output"]  # Existing refusal/error classification remains intact.
    assert len(fake_gemini.calls) == 1  # Diagnostics must not add retries.


def test_successful_cli_does_not_emit_failure_diagnostic(fake_gemini, caplog):
    fake_gemini.script([_run(json.dumps(VALID))])
    result = _executor().invoke({"input": "Synthetic successful task"})
    assert json.loads(result["output"]) == VALID
    assert not any(r.message.startswith("Gemini CLI process failure ") for r in caplog.records)


def test_a_task_started_in_the_repair_turn_continues_past_one_run(fake_gemini):
    fake_gemini.script([
        _run("I will start by checking the service."),
        _turn_limit_run(),
        _run(json.dumps(VALID), tool_id="t3"),
    ])

    result = _executor(gemini_run_turns=2, max_turns=5, max_context_tokens=100_000).invoke({"input": "Assess the service."})

    assert json.loads(result["output"]) == VALID
    assert fake_gemini.turn_budgets == [2, 2, 1]
    assert "is not the final answer" in fake_gemini.prompts[1]
    assert "Continue the task" in fake_gemini.prompts[2]


def test_a_repair_turn_shares_the_turn_budget_and_ends_with_the_final_answer_request(fake_gemini):
    fake_gemini.script([
        _turn_limit_run(),
        _run("I will now check the second endpoint.", tool_id="t2"),
        _turn_limit_run(),
        _turn_limit_run(),
        _run(json.dumps(VALID), tool_id="t5"),
    ])

    result = _executor(gemini_run_turns=2, max_turns=8, max_context_tokens=100_000).invoke({"input": "Assess the service."})

    assert json.loads(result["output"]) == VALID
    assert fake_gemini.turn_budgets[:4] == [2, 2, 2, 2]  # 2 + 2 before the repair, 2 + 2 in it
    assert "final answer now" in fake_gemini.prompts[4].lower()


@pytest.mark.parametrize("reply", ["I will now check the third endpoint.", json.dumps(DRIFTED)])
def test_a_repair_after_the_last_turn_only_asks_for_the_answer(fake_gemini, reply):
    fake_gemini.script([
        _turn_limit_run(),
        _turn_limit_run(),
        _turn_limit_run(),
        _run(reply, tool_id="t4"),
        _run(json.dumps(VALID), tool_id="t5"),
    ])

    result = _executor(gemini_run_turns=2, max_turns=7, max_context_tokens=100_000).invoke({"input": "Assess the service."})

    assert json.loads(result["output"]) == VALID
    assert fake_gemini.turn_budgets == [2, 2, 2, 1, FINAL_ANSWER_TURNS]
    assert "Do not call any more tools" in fake_gemini.prompts[4]
    assert '"service_id"' in fake_gemini.prompts[4]  # still told the required format


def test_the_first_repair_run_gets_only_the_turns_left(fake_gemini):
    fake_gemini.script([
        _turn_limit_run(),
        _run("I will now check the second endpoint.", tool_id="t2"),
        _run(json.dumps(VALID), tool_id="t3"),
    ])

    result = _executor(gemini_run_turns=2, max_turns=5, max_context_tokens=100_000).invoke({"input": "Assess the service."})

    assert json.loads(result["output"]) == VALID
    assert fake_gemini.turn_budgets == [2, 2, 1]


@pytest.mark.parametrize("notices, codes", [
    (["FatalInputError"], ["fatal_input"]),
    (["FatalInputError: Exiting due to an error processing the @ command: "
      "Error reading files (private-path): The path must be a string without null bytes"],
     ["at_command", "null_bytes", "fatal_input"]),
    (["Exiting due to a confirmation prompt requested by the command."], ["command_confirmation"]),
    (["Exiting due to command result that is not supported in non-interactive mode."], ["unsupported_command"]),
    (["Error: EACCES: permission denied, open private-path"], ["EACCES"]),
    (["Unrecognized startup failure private-content"], []),
    (["Provider refused private-content", "Error: ENOSPC: no space left on device"], ["ENOSPC"]),
])
def test_early_input_failure_records_only_fixed_notice_codes(fake_gemini, caplog, notices, codes):
    secret = "private-customer-and-credential-text"
    fake_gemini.script([{"stderr": notices + [secret], "exit": 42}])
    with caplog.at_level("ERROR", logger="chack.gemini_cli_backend"):
        result = _executor().invoke({"input": secret + " a@example.test"})
    [record] = [r for r in caplog.records if r.message.startswith("Gemini CLI process failure ")]
    state = json.loads(record.message.split("failure ", 1)[1])
    assert state["notice_codes"] == codes
    assert state["input"]["state"] == "completed"
    assert state["input"]["written"] == state["input"]["chars"]
    assert state["input"]["error"] is None
    assert state["input"]["errno"] is None
    assert state["input"]["at"] == 1
    assert state["input"]["slash"] is False
    assert state["event_counts"]["init"] == 0
    assert record.levelname == "ERROR"  # Known, unknown and mixed failures stay visible.
    assert len(record.message) < 1000  # Fits the embedding application's summary-line bound.
    assert secret not in record.message
    assert "private-path" not in record.message
    assert "example.test" not in record.message
    assert all(notice not in record.message for notice in notices)
    assert result["output"].startswith("ERROR: Gemini exec failed (exit=42)")
    assert secret in result["output"]  # Classification and caller evidence are unchanged.
    assert len(fake_gemini.calls) == 1


@pytest.mark.parametrize("failure", ["pipe", "encoding"])
def test_early_exit_records_prompt_delivery_failure_without_retry(fake_gemini, monkeypatch, tmp_path, caplog, failure):
    # A real child closes its input without reading it. A prompt larger than
    # the pipe must fail in the writer, rather than disappear from diagnostics.
    script = tmp_path / "closed-input"
    script.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""
        import os, sys, time
        os.close(0)
        time.sleep(0.2)
        print("synthetic early input rejection", flush=True)
        sys.exit(42)
    """))
    script.chmod(0o755)
    monkeypatch.setenv("GEMINI_CLI_PATH", str(script))
    secret = "\ud800" if failure == "encoding" else "private-content" * 100000
    with caplog.at_level("ERROR", logger="chack.gemini_cli_backend"):
        result = _executor()._run_gemini_cli(secret, timeout_seconds=5)
    [record] = [r for r in caplog.records if r.message.startswith("Gemini CLI process failure ")]
    state = json.loads(record.message.split("failure ", 1)[1])
    assert state["input"]["state"] == "failed"
    assert state["input"]["failed_at"] == "writing"
    assert state["input"]["error"] == ("UnicodeEncodeError" if failure == "encoding" else "BrokenPipeError")
    import errno
    assert state["input"]["errno"] == (None if failure == "encoding" else errno.EPIPE)
    assert state["input"]["chars"] == len(secret)
    assert state["notice_codes"] == []
    assert "private-content" not in record.message
    assert result[0].startswith("ERROR: Gemini exec failed (exit=42)")

@pytest.mark.parametrize("message, reason", [
    ("This content was flagged for possible cybersecurity risk.", "backend_policy_refusal"),
    ("Invalid tool result: this content was flagged for possible cybersecurity risk.", "backend_failure"),
])
def test_only_geminis_own_error_event_makes_a_failure_a_refusal(fake_gemini, message, reason):
    failed = {"type": "result", "status": "error", "error": {"message": message}}
    fake_gemini.script([{"events": [{"type": "init", "session_id": "gem-1"}, failed]}] * 3)

    result = _executor(schema=None).invoke({"input": "hi"})

    assert message in result["output"]
    assert _backend_failure_reason(result["output"], result["raw_result"]) == reason


@pytest.mark.parametrize("first_run", [
    _run(json.dumps(DRIFTED)),
    _turn_limit_run(),
])
def test_a_refusal_on_geminis_follow_up_turn_is_the_terminal_cause(fake_gemini, first_run):
    message = "This content was flagged for possible cybersecurity risk."
    refusal = {
        "events": [
            {"type": "init", "session_id": "gem-1"},
            {"type": "result", "status": "error", "error": {"message": message}},
        ]
    }
    fake_gemini.script([first_run, refusal])

    result = _executor().invoke({"input": "Assess the service."})

    assert result["output"].startswith("ERROR: Gemini result error:")
    assert _backend_failure_reason(result["output"], result["raw_result"]) == "backend_policy_refusal"
