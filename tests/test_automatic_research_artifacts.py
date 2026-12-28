import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from agents.tool_context import ToolContext

from chack_tools import research_results as results
from chack_tools import websearcher_agent as wa
from chack_tools.agents_toolset import AgentsToolset
from chack_tools.config import ToolsConfig
from chack_tools.research_artifacts import record_research_artifact
from chack_tools.tool_call_policy import ToolCallPolicy


def invoke(tool, **arguments):
    raw = json.dumps(arguments)
    context = ToolContext(context=None, tool_name=tool.name, tool_call_id="test", tool_arguments=raw)
    return asyncio.run(tool.on_invoke_tool(context, raw))


@pytest.fixture
def fake_research(monkeypatch, tmp_path):
    launches = []
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    urls = [f"https://vendor.example/source/{number}?version=2.2.0&full=" + "u" * 400 for number in range(15)]
    source = "Original source bytes: café 日本語\n".encode()
    review = ('Full cited evidence "\\\t café 日本語. ' * 3500) + "\n" + "\n".join(urls)
    monkeypatch.setattr(wa, "create_subagent_evidence_dir", lambda *a: str(evidence))
    monkeypatch.setattr(wa, "current_log_context", lambda: {"session_id": "parent-research", "max_turns": 100,
                        "max_runtime_minutes": 90, "remaining_runtime_minutes": 60,
                        "max_cost_usd": 90, "remaining_cost_usd": 60,
                        "memory_max_messages": 8, "memory_reset_to_messages": 4})
    monkeypatch.setattr(wa, "current_session_id", lambda: "usage-parent")
    monkeypatch.setattr(wa.WebSearcherAgentTool, "_build_subagent_tools", lambda self: [])

    class FakeChack:
        def __init__(self, config):
            self.config = config

        def run(self, **kwargs):
            launches.append((self.config, kwargs))
            target = Path(self.config.env["CHACK_RESEARCH_DATA_DIR"])
            for number, url in enumerate(urls):
                path = target / f"source-{number}.txt"
                path.write_bytes(source)
                record_research_artifact(path, source_url=url, provenance=f"Original capture {number}", tool="fetch_url_text", kind="page")
            (target / "unknown.txt").write_text("Unregistered collected source with unknown provenance.")
            payload = {"research_worked": True, "failure_reason": "", "overall_summary": "Source-backed research complete.",
                       "findings": [], "gaps": [], "open_topics": [], "full_research_review": review}
            return SimpleNamespace(output=json.dumps(payload, ensure_ascii=False), tool_counts={"fetch_url_text": 15})

    monkeypatch.setattr("chack_agent.Chack", FakeChack)
    return launches, evidence, urls, source, review


def read_all(tool, first, **scope):
    page = json.loads(first)
    parts = [page["content"]]
    while page["next_cursor"]:
        next_page = json.loads(invoke(tool, result_id=page["result_id"], cursor=page["next_cursor"], **scope))
        assert len(json.dumps(next_page, ensure_ascii=False, separators=(",", ":"))) <= results.REPLY_CHARS
        assert next_page["start_char"] == page["end_char"]
        parts.append(next_page["content"])
        page = next_page
    assert page["end_char"] == page["total_chars"]
    return "".join(parts)


def complete(tool, first):
    return json.loads(read_all(tool, first))


def test_native_exec_disabled_automatic_result_retains_sources_and_reconstructs_full_unicode_json(monkeypatch, fake_research):
    from chack_agent.backends import chack_tools_mcp_server as server
    from mcp.server.fastmcp import FastMCP
    launches, evidence, urls, source, review = fake_research
    monkeypatch.setenv("CHACK_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("CHACK_DEFAULT_MODEL", "gpt-5.4-mini")
    monkeypatch.setenv("CHACK_WEBSEARCHER_MODEL", "gpt-5.4-mini")
    monkeypatch.setenv("CHACK_TOOLS_CONFIG_JSON", json.dumps({"websearcher_enabled": True, "exec_enabled": False,
                        "task_steps_manager_enabled": False, "research_artifact_manifest_mode": "automatic"}))
    tools = server._load_toolset()
    policy = server._tool_call_policy({"tool_output_max_chars": 40000}, tools)
    native = FastMCP("automatic-research-test")
    server._register_tools(native, tools, server._ServerPolicyState(require_task_steps_manager_init_first=False,
                                                                   max_non_task_tools=0, call_policy=policy))

    async def call(name, arguments):
        output = await native.call_tool(name, arguments)
        # FastMCP returns (content blocks, structured output) on recent SDKs.
        content = output[0] if isinstance(output, tuple) else output
        return "\n".join(block.text for block in content if hasattr(block, "text"))

    first = asyncio.run(call("websearcher_research", {"prompt": "Research public primary sources. " * 20, "save_artifacts": True}))
    first_page = json.loads(first)
    assert not first_page["complete"] and len(first) <= results.REPLY_CHARS
    read = next(tool for tool in tools if tool.name == "read_websearcher_result")
    full = complete(read, first)
    assert full["full_research_review"] == review
    assert {row["source_url"] for row in full["key_artifacts"]} >= set(urls)
    assert full["artifact_inventory_kind"] == results.INVENTORY_KIND
    assert full["evidence_id"] == "E1"
    assert "evidence_data_path" not in full
    assert len(full["key_artifacts"]) == 16
    assert all("description" not in row for row in full["key_artifacts"])
    assert "Unknown provenance" in full["key_artifacts"][-1]["source_url"]
    assert all((evidence / f"source-{n}.txt").read_bytes() == source for n in range(15))
    assert len(launches) == 1  # No LLM artifact reconciliation run.
    config, kwargs = launches[0]
    assert "key_artifacts" not in config.agent.output_schema_json["properties"]
    assert "delete_research_artifact` before finalizing" not in config.system_prompt
    assert "Before finalizing with preserved artifacts" not in kwargs["text"]
    assert config.env["CHACK_RESEARCH_SAVE_ARTIFACTS"] == "1"
    assert config.model.primary == "gpt-5.4-mini" and config.model.provider == "openai"
    assert config.agent.max_runtime_minutes == 20 and config.agent.max_cost_usd == 20
    assert kwargs["usage_session_id"] == "usage-parent"
    assert kwargs["max_tools_used_override"] == ToolsConfig().websearcher_max_tools_used
    assert config.session.max_turns == 50
    artifact = asyncio.run(call("read_websearcher_artifact", {"result_id": first_page["result_id"], "path": "source-0.txt"}))
    assert "café 日本語" in artifact
    manifest = invoke(next(t for t in tools if t.name == "read_websearcher_artifact"), result_id=first_page["result_id"],
                      path=full["artifact_manifest_file"])
    assert urls[0] in json.loads(manifest)["content"] and "Original capture 0" in json.loads(manifest)["content"]
    denied = asyncio.run(call("read_websearcher_artifact", {"result_id": first_page["result_id"], "path": "../outside.txt"}))
    assert json.loads(denied)["error"]
    wrong = json.loads(invoke(read, result_id=first_page["result_id"], cursor="wrong:1"))
    assert wrong["error"] and not wrong["complete"]


def test_automatic_inventory_uses_actual_files_and_rejects_external_symlinks(tmp_path):
    root = tmp_path / "sources"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(b"not source evidence")
    (root / "escape.txt").symlink_to(outside)
    (root / "actual.txt").write_bytes(b"source bytes")
    (root / "_artifact_manifest.jsonl").write_text(json.dumps({"filename": "../outside", "source_url": "https://bad.example"}) + "\n")
    value = json.loads(results.append_collected_artifacts('{"full_research_review":"unchanged"}', str(root)))
    assert [row["filename"] for row in value["key_artifacts"]] == ["actual.txt"]
    assert outside.read_bytes() == b"not source evidence"


def test_automatic_tool_failure_is_retryable_and_store_overflow_never_evicts_sources(monkeypatch, tmp_path):
    helper = wa.WebSearcherAgentTool(ToolsConfig(research_artifact_manifest_mode="automatic"), model_provider="openai")
    attempts = []
    def run(**kwargs):
        attempts.append(kwargs)
        return "ERROR: temporary research failure" if len(attempts) == 1 else '{"full_research_review":"complete"}'
    monkeypatch.setattr(helper, "run", run)
    tool = ToolCallPolicy(outputs_readable=False).wrap([wa.get_websearcher_research_tool(helper)])[0]
    arguments = {"prompt": "Research public source evidence. " * 20, "save_artifacts": True}
    assert invoke(tool, **arguments).startswith("ERROR:")
    assert json.loads(invoke(tool, **arguments))["full_research_review"] == "complete"
    assert len(attempts) == 2 and attempts[-1] == arguments
    store = helper.result_store
    prior = dict(store._entries)
    monkeypatch.setattr(results, "MAX_RESULT_BYTES", store._bytes)
    reservation = store.reserve()
    assert reservation is None  # Capacity is checked before any further research launch.
    assert json.loads(store.read(next(iter(prior))))["complete"]
    stored = next(iter(prior.values()))["path"]
    stored.write_text("Changed underlying metadata")
    changed = json.loads(store.read(next(iter(prior))))
    assert changed["error"] and not changed["complete"]


def test_default_model_mode_keeps_original_result_and_registers_no_companion_readers(monkeypatch):
    helper = wa.WebSearcherAgentTool(ToolsConfig(), model_provider="openai")
    raw = '{"full_research_review": "legacy bytes retained", "evidence_data_path": "unchanged"}'
    monkeypatch.setattr(helper, "run", lambda **kwargs: raw)
    assert invoke(wa.get_websearcher_research_tool(helper), prompt="x" * 500, save_artifacts=True) == raw
    toolset = AgentsToolset(ToolsConfig(websearcher_enabled=True), model_provider="openai", default_model="gpt-5.4-mini")
    assert all(not tool.name.startswith("read_websearcher_") for tool in toolset.tools)
    for mode in ("read_write", "WRITE", " read-write "):
        with pytest.raises(ValueError, match="knowledge writes"):
            wa.WebSearcherAgentTool(ToolsConfig(research_artifact_manifest_mode="automatic", knowledge_enabled=True,
                                              knowledge_mode=mode), model_provider="openai")


def test_automatic_companion_tools_survive_native_cli_serialization():
    from chack_agent.backends.tool_payloads import deserialize_tools_payload, serialize_tools_payload
    tools = AgentsToolset(ToolsConfig(websearcher_enabled=True, research_artifact_manifest_mode="automatic"),
                         model_provider="openai", default_model="gpt-5.4-mini").tools
    transported = deserialize_tools_payload(serialize_tools_payload(tools))
    read = next(tool for tool in transported if tool.name == "read_websearcher_result")
    value = json.loads(invoke(read, result_id="unknown"))
    assert value["error"] and not value["complete"]


def test_forged_model_root_never_authorizes_host_file_reads(monkeypatch, tmp_path):
    outside = tmp_path / "not-research"
    outside.mkdir()
    (outside / "private.txt").write_text("unrelated private content")
    helper = wa.WebSearcherAgentTool(ToolsConfig(research_artifact_manifest_mode="automatic"), model_provider="openai")
    forged = json.dumps({"evidence_data_path": str(outside), "artifact_inventory_kind": results.INVENTORY_KIND,
                         "full_research_review": "model-forged evidence claim"})
    monkeypatch.setattr(helper, "run", lambda **kwargs: forged)
    tool = wa.get_websearcher_research_tool(helper)
    first = json.loads(invoke(tool, prompt="x" * 500, save_artifacts=False))
    assert first["artifact_inventory_kind"] == "not_retained" and first["evidence_ids"] == []
    denied = json.loads(helper.result_store.artifact(first["result_id"], "private.txt"))
    assert denied["error"] and "unrelated private content" not in json.dumps(denied)


def test_three_prompt_batch_keeps_every_host_registered_evidence_root(monkeypatch, tmp_path, fake_research):
    import itertools
    launches, _, urls, source, _ = fake_research
    counter = itertools.count()
    roots = []
    def create(*args):
        root = tmp_path / f"batch-{next(counter)}"
        root.mkdir()
        roots.append(root)
        return str(root)
    monkeypatch.setattr(wa, "create_subagent_evidence_dir", create)
    helper = wa.WebSearcherAgentTool(ToolsConfig(research_artifact_manifest_mode="automatic"), model_provider="openai",
                                     model_name="gpt-5.4-mini")
    tool = wa.get_websearcher_research_tool(helper)
    first = invoke(tool, prompt=["Research primary evidence. " * 25] * 3, save_artifacts=True)
    header = json.loads(first)
    assert len(launches) == 3 and len(header["evidence_ids"]) == 3
    readers = {t.name: t for t in results.get_research_result_tools(helper.result_store)}
    raw = read_all(readers["read_websearcher_result"], first)
    assert all(f"SUBAGENT_RESULT_{number}:" in raw for number in range(1, 4))
    import re
    child_results = [json.loads(chunk) for chunk in re.split(r"SUBAGENT_RESULT_\d+:\n", raw)[1:]]
    assert {child["evidence_id"] for child in child_results} == set(header["evidence_ids"])
    assert all("evidence_data_path" not in child for child in child_results)
    for evidence_id in header["evidence_ids"]:
        page = invoke(readers["read_websearcher_artifact"], result_id=header["result_id"], evidence_id=evidence_id)
        inventory = json.loads(read_all(readers["read_websearcher_artifact"], page, evidence_id=evidence_id))
        assert {f.get("source_url") for f in inventory["files"]} >= set(urls)
        body = json.loads(invoke(readers["read_websearcher_artifact"], result_id=header["result_id"],
                                 evidence_id=evidence_id, path="source-0.txt"))["content"]
        assert body.encode() == source
    for root in helper.result_store._entries[header["result_id"]]["roots"].values():
        (root / "long-common.txt").write_text("same source content" * 4000)
    page = json.loads(invoke(readers["read_websearcher_artifact"], result_id=header["result_id"],
                             evidence_id="E1", path="long-common.txt"))
    wrong_root = json.loads(invoke(readers["read_websearcher_artifact"], result_id=header["result_id"],
                                  evidence_id="E2", path="long-common.txt", cursor=page["next_cursor"]))
    assert wrong_root["error"]


def test_overflow_keeps_registered_recovery_and_long_source_pages_honor_outer_cap(monkeypatch, fake_research):
    launches, root, urls, _, _ = fake_research
    config = ToolsConfig(research_artifact_manifest_mode="automatic", tool_output_max_chars=1000,
                         tool_output_preview_chars=500)
    helper = wa.WebSearcherAgentTool(config, model_provider="openai", model_name="gpt-5.4-mini")
    tool = wa.get_websearcher_research_tool(helper)
    monkeypatch.setattr(results, "MAX_RESULT_BYTES", 20000)
    policy = ToolCallPolicy(config, outputs_readable=False)
    tools = policy.wrap([tool, *results.get_research_result_tools(helper.result_store)])
    by_name = {t.name: t for t in tools}
    first = json.loads(invoke(tools[0], prompt="Research primary sources. " * 25, save_artifacts=True))
    assert first["error"] and not first["complete"] and first["evidence_ids"] == ["E1"]
    page = invoke(by_name["read_websearcher_artifact"], result_id=first["result_id"])
    inventory = json.loads(read_all(by_name["read_websearcher_artifact"], page))
    assert {row.get("source_url") for row in inventory["files"]} >= set(urls)
    # This file's single line cannot be reconstructed by line-range clipping.
    body = "日本語 quote\"\\" * 1000
    (root / "long.txt").write_text(body)
    page = invoke(by_name["read_websearcher_artifact"], result_id=first["result_id"], path="long.txt")
    assert len(page) <= 1000
    assert read_all(by_name["read_websearcher_artifact"], page, path="long.txt") == body
    cursor = json.loads(page)["next_cursor"]
    wrong_file = json.loads(invoke(by_name["read_websearcher_artifact"], result_id=first["result_id"],
                                   path="source-0.txt", cursor=cursor))
    assert wrong_file["error"]
    (root / "long.txt").write_text("changed content")
    stale = json.loads(invoke(by_name["read_websearcher_artifact"], result_id=first["result_id"], path="long.txt", cursor=cursor))
    assert stale["error"] and len(launches) == 1


def test_concurrent_invocations_reserve_capacity_before_launch(monkeypatch, tmp_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setattr(results, "MAX_RESULTS", 2)
    config = ToolsConfig(research_artifact_manifest_mode="automatic", research_results_dir=str(tmp_path / "shared"))
    helper = wa.WebSearcherAgentTool(config, model_provider="openai")
    other = wa.WebSearcherAgentTool(config, model_provider="openai")
    entered, release = threading.Barrier(3), threading.Event()
    attempts = []
    def run(**kwargs):
        attempts.append(kwargs)
        entered.wait(timeout=5)
        assert release.wait(timeout=5)
        return '{"full_research_review":"complete"}'
    monkeypatch.setattr(helper, "run", run)
    monkeypatch.setattr(other, "run", run)
    tool = wa.get_websearcher_research_tool(helper)
    other_tool = wa.get_websearcher_research_tool(other)
    arguments = {"prompt": "Research primary sources. " * 25, "save_artifacts": True}
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(invoke, tool, **arguments)
        second = pool.submit(invoke, other_tool, **arguments)
        entered.wait(timeout=5)
        blocked = invoke(tool, **arguments)
        release.set()
        assert json.loads(first.result())["full_research_review"] == "complete"
        assert json.loads(second.result())["full_research_review"] == "complete"
    assert blocked.startswith("ERROR:") and len(attempts) == 2


def test_manifest_symlink_never_imports_unrelated_provenance(tmp_path):
    root = tmp_path / "evidence"
    root.mkdir()
    (root / "source.txt").write_text("actual source")
    outside = tmp_path / "unrelated-manifest"
    outside.write_text(json.dumps({"filename": "source.txt", "source_url": "https://unrelated.example/private"}) + "\n")
    (root / "_artifact_manifest.jsonl").symlink_to(outside)
    value = json.loads(results.append_collected_artifacts('{"full_research_review":"source"}', str(root)))
    assert value["key_artifacts"][0]["source_url"].startswith("Unknown provenance")
    assert "artifact_manifest_file" not in value


def test_cancellation_releases_admission_preserves_partial_evidence_and_exception_identity(monkeypatch, tmp_path):
    helper = wa.WebSearcherAgentTool(ToolsConfig(research_artifact_manifest_mode="automatic"), model_provider="openai")
    cancellation = asyncio.CancelledError()
    def cancel(**kwargs):
        raise cancellation
    monkeypatch.setattr(helper, "run", cancel)
    tool = wa.get_websearcher_research_tool(helper)
    for _ in range(33):
        with pytest.raises(asyncio.CancelledError) as caught:
            invoke(tool, prompt="x" * 500, save_artifacts=True)
        assert caught.value is cancellation
    assert not helper.result_store._entries
    source = tmp_path / "partial.txt"
    source.write_text("Original source evidence obtained before cancellation")
    def cancel_with_source(**kwargs):
        helper.result_store.register_root(tmp_path)
        raise cancellation
    monkeypatch.setattr(helper, "run", cancel_with_source)
    with pytest.raises(asyncio.CancelledError) as caught:
        invoke(tool, prompt="x" * 500, save_artifacts=True)
    assert caught.value is cancellation
    key = next(iter(helper.result_store._entries))
    row = json.loads(helper.result_store.read(key))
    assert row["error"] and row["evidence_ids"] == ["E1"]
    assert helper.result_store._entries[key]["reserved"] == 0
    page = json.loads(helper.result_store.artifact(key, "partial.txt"))
    assert page["content"] == source.read_text()
    monkeypatch.setattr(helper.result_store, "abort", lambda *_: (_ for _ in ()).throw(OSError("unavailable state")))
    with pytest.raises(asyncio.CancelledError) as caught:
        invoke(tool, prompt="x" * 500, save_artifacts=True)
    assert caught.value is cancellation


def test_explicit_scope_survives_fresh_tool_instances_and_rejects_cross_scope_and_corruption(monkeypatch, tmp_path, fake_research):
    launches, source_root, urls, source, _ = fake_research
    config = ToolsConfig(research_artifact_manifest_mode="automatic", research_results_dir=str(tmp_path / "result-scope"))
    helper = wa.WebSearcherAgentTool(config, model_provider="openai", model_name="gpt-5.4-mini")
    tool = wa.get_websearcher_research_tool(helper)
    first = invoke(tool, prompt="Research primary sources. " * 25, save_artifacts=True)
    key = json.loads(first)["result_id"]
    rebuilt = wa.WebSearcherAgentTool(config, model_provider="gemini", model_name="same-model")
    wa.get_websearcher_research_tool(rebuilt)
    readers = {t.name: t for t in results.get_research_result_tools(rebuilt.result_store)}
    full = complete(readers["read_websearcher_result"], first)
    assert {row["source_url"] for row in full["key_artifacts"]} >= set(urls)
    assert len(launches) == 1
    assert json.loads(invoke(readers["read_websearcher_artifact"], result_id=key, path="source-0.txt"))["content"].encode() == source
    other_config = ToolsConfig(research_artifact_manifest_mode="automatic", research_results_dir=str(tmp_path / "other-scope"))
    other = results.CompleteResearchResults(other_config)
    other_key = other.reserve()
    other.finish(other_key, '{"full_research_review":"unrelated result"}')
    assert json.loads(other.read(key))["error"]
    (tmp_path / "result-scope" / "index.json").write_text("{broken journal")
    assert "Corrupt" in json.loads(invoke(readers["read_websearcher_result"], result_id=key))["error"]
    failure = invoke(wa.get_websearcher_research_tool(rebuilt), prompt="x" * 500, save_artifacts=True)
    assert failure.startswith("ERROR:") and len(launches) == 1
    assert (source_root / "source-0.txt").read_bytes() == source


def test_task_scope_restart_and_cleanup_preserve_original_sources(monkeypatch, tmp_path, fake_research):
    from chack_tools.run_lifecycle import cleanup_run_state
    from chack_tools.research_result_state import result_state_directory
    _, source_root, _, source, _ = fake_research
    monkeypatch.setenv("CHACK_RUN_STATE_DIR", str(tmp_path / "task-state"))
    monkeypatch.setenv("CHACK_TASK_SESSION_ID", "automatic-test-task")
    config = ToolsConfig(research_artifact_manifest_mode="automatic")
    helper = wa.WebSearcherAgentTool(config, model_provider="openai", model_name="gpt-5.4-mini")
    first = invoke(wa.get_websearcher_research_tool(helper), prompt="Research primary sources. " * 25, save_artifacts=True)
    key = json.loads(first)["result_id"]
    rebuilt = results.CompleteResearchResults(config)
    assert json.loads(rebuilt.read(key))["content"] == json.loads(first)["content"]
    directory = result_state_directory(config, lambda: "unused")
    cleanup_run_state("automatic-test-task")
    assert not directory.exists()
    assert (source_root / "source-0.txt").read_bytes() == source
    assert json.loads(rebuilt.read(key))["error"]


def test_twenty_thousand_character_result_returns_whole_under_native_default_cap(monkeypatch):
    helper = wa.WebSearcherAgentTool(ToolsConfig(research_artifact_manifest_mode="automatic"), model_provider="openai")
    review = "Source-backed complete synthesis. " * 650
    launches = []
    value = {"research_worked": True, "failure_reason": "", "overall_summary": "Research complete.",
             "findings": [], "gaps": [], "open_topics": [], "full_research_review": review}
    def run(**kwargs):
        launches.append(kwargs)
        return json.dumps(value)
    monkeypatch.setattr(helper, "run", run)
    tool = ToolCallPolicy(ToolsConfig(), outputs_readable=False).wrap([wa.get_websearcher_research_tool(helper)])[0]
    reply = invoke(tool, prompt="x" * 500, save_artifacts=True)
    full = json.loads(reply)
    assert 20000 < len(reply) < 40000
    assert full["full_research_review"] == review and "next_cursor" not in full
    assert len(launches) == 1


def test_stopped_process_releases_admission_but_keeps_partial_source_handles(tmp_path):
    config = ToolsConfig(research_artifact_manifest_mode="automatic", research_results_dir=str(tmp_path / "scope"))
    store = results.CompleteResearchResults(config)
    empty = store.reserve()
    partial = store.reserve()
    root = tmp_path / "sources"
    root.mkdir()
    (root / "source.txt").write_text("Original source data before a process stopped")
    token = results._ACTIVE_RESULT.set((store, partial))
    try:
        store.register_root(root)
    finally:
        results._ACTIVE_RESULT.reset(token)
    journal = tmp_path / "scope" / "index.json"
    state = json.loads(journal.read_text())
    for row in state["entries"].values():
        row["owner"] = 999999999
    journal.write_text(json.dumps(state))
    rebuilt = results.CompleteResearchResults(config)
    assert json.loads(rebuilt.read(empty))["error"]
    recovery = json.loads(rebuilt.read(partial))
    assert recovery["evidence_ids"] == ["E1"] and recovery["error"]
    assert json.loads(rebuilt.artifact(partial, "source.txt"))["content"] == (root / "source.txt").read_text()
    assert json.loads(journal.read_text())["entries"][partial]["reserved"] == 0
    assert empty not in json.loads(journal.read_text())["entries"]


def test_complete_metadata_snapshot_recovers_crash_before_journal_publication(tmp_path):
    config = ToolsConfig(research_artifact_manifest_mode="automatic", research_results_dir=str(tmp_path / "scope"))
    store = results.CompleteResearchResults(config)
    key = store.reserve()
    original = json.dumps({"full_research_review": "Complete original synthesis and https://vendor.example/source"})
    # This is the real atomic-publication order: complete snapshot first, journal second.
    (tmp_path / "scope" / f"{key}.json").write_text(original)
    rebuilt = results.CompleteResearchResults(config)
    page = json.loads(rebuilt.read(key))
    assert page["complete"] and page["content"] == original
    state = json.loads((tmp_path / "scope" / "index.json").read_text())
    assert state["bytes"] == len(original.encode()) and state["entries"][key]["reserved"] == 0


def test_thirty_third_small_result_does_not_reduce_a_150_call_budget(monkeypatch, tmp_path):
    config = ToolsConfig(research_artifact_manifest_mode="automatic", max_tools_used=150,
                         research_results_dir=str(tmp_path / "scope"))
    helper = wa.WebSearcherAgentTool(config, model_provider="openai")
    launches = []
    def run(**kwargs):
        launches.append(kwargs)
        return json.dumps({"full_research_review": f"Successful research {len(launches)}"})
    monkeypatch.setattr(helper, "run", run)
    tool = wa.get_websearcher_research_tool(helper)
    for number in range(1, 151):
        reply = json.loads(invoke(tool, prompt="x" * 500, save_artifacts=True))
        assert reply["full_research_review"] == f"Successful research {number}"
    assert len(launches) == 150


@pytest.mark.parametrize("body", [b"Original non-UTF8 evidence: \xff\xfe\x80", b"PK\x03\x04\x00\x00binary archive data\xff"])
def test_unsupported_source_text_preserves_original_bytes_and_never_claims_complete(body, fake_research):
    _, root, _, _, _ = fake_research
    helper = wa.WebSearcherAgentTool(ToolsConfig(research_artifact_manifest_mode="automatic"),
                                     model_provider="openai", model_name="gpt-5.4-mini")
    first = json.loads(invoke(wa.get_websearcher_research_tool(helper), prompt="x" * 500, save_artifacts=True))
    source = root / "unsupported.bin"
    source.write_bytes(body)
    read = next(tool for tool in results.get_research_result_tools(helper.result_store)
                if tool.name == "read_websearcher_artifact")
    reply = json.loads(invoke(read, result_id=first["result_id"], path=source.name))
    assert reply["error"].startswith("Unsupported") and not reply["complete"]
    assert source.read_bytes() == body
    proof = "UTF-8 proof café 日本語: \x00\x01\t\n"
    (root / "proof.txt").write_bytes(proof.encode("utf-8"))
    accepted = json.loads(invoke(read, result_id=first["result_id"], path="proof.txt", find="x" * 297))
    assert accepted["complete"] and accepted["content"] == proof
    rejected = json.loads(invoke(read, result_id=first["result_id"], path="source-0.txt", find="x" * 301))
    assert rejected["error"] and not rejected["complete"]
