"""Gateway fallback tools retain their real serialized handlers and limits."""
import asyncio
import json
import os
import threading
from dataclasses import replace
from unittest.mock import patch

import pytest
from agents import function_tool
from agents.tool_context import ToolContext

from chack_agent.backends import gemini_cli_backend as backend
from chack_agent.backends.tool_payloads import deserialize_tools_payload
from chack_agent.config import AgentConfig, ChackConfig, CredentialsConfig, LoggingConfig, ModelConfig, SessionConfig, ToolsConfig
from chack_agent.llm_gateway import GatewayRoute
from chack_tools import exa_web_search


def invoke(tool, **arguments):
    raw = json.dumps(arguments)
    context = ToolContext(context=None, tool_name=tool.name, tool_call_id="test", tool_arguments=raw)
    return asyncio.run(tool.on_invoke_tool(context, raw))


@pytest.fixture
def gateway_config(monkeypatch):
    route = GatewayRoute(kind="litellm", model_name="chosen-model", api_key="test-key", base_url="https://gateway.invalid/v1",
                         anthropic_base_url="", gemini_base_url="https://gateway.invalid")
    monkeypatch.setattr(backend, "get_gateway_route", lambda config: route)
    monkeypatch.setattr("chack_agent.model_aliases.resolve_model_alias", lambda name, **kwargs: name)
    monkeypatch.setattr("chack_agent.llm_gateway._settings_catalog", lambda settings: {})
    config = ChackConfig(model=ModelConfig(primary=route.model_name, provider="gemini"),
                         agent=AgentConfig(main_action="test", sub_action="test", thinking_effort="high"),
                         session=SessionConfig(max_turns=150),
                         tools=ToolsConfig(exec_enabled=False, task_steps_manager_enabled=False, max_tools_used=150),
                         credentials=CredentialsConfig(gemini_api_key="test-key", llm_gateway_base_url=route.base_url,
                                                       llm_gateway_api_key="test-key", llm_gateway_type="litellm"),
                         system_prompt="unchanged system",
                         logging=LoggingConfig(), env={})

    return route, config


@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("configured_search_enabled", [False, True])
def test_gateway_fallback_serializes_without_replacing_configured_tools_or_runtime_settings(monkeypatch, override, configured_search_enabled, gateway_config):
    route, config = gateway_config

    @function_tool(name_override="web_search")
    def configured_search(query: str) -> str:
        """Search the caller's configured source."""
        return "Configured search: " + query

    @function_tool
    def inspect_source(name: str) -> str:
        """Inspect an existing source."""
        return "Configured source: " + name

    configured = [inspect_source, *([configured_search] if configured_search_enabled else [])]
    options = {"tools_override" if override else "tools_append": configured}
    executor = backend.build_executor(config, system_prompt="unchanged system", max_turns=150,
                                      memory_max_messages=8, memory_reset_to_messages=4, **options)
    payload = executor._serialized_tools_override_b64 if override else executor._serialized_tools_append_b64
    transported = deserialize_tools_payload(payload)
    names = [tool.name for tool in transported]
    assert names.count("web_search") == 1 and names.count("web_fetch") == 1
    tools = {tool.name: tool for tool in transported}
    assert invoke(tools["inspect_source"], name="manifest") == "Configured source: manifest"
    calls = []
    def transport(name, arguments):
        calls.append((name, arguments))
        return "Primary source text: café 日本語"
    monkeypatch.setattr(exa_web_search, "call_exa_tool", transport)
    monkeypatch.setattr(exa_web_search, "_reserve_search_slot", lambda: 0)
    if configured_search_enabled:
        assert invoke(tools["web_search"], query="specific evidence") == "Configured search: specific evidence"
    else:
        for _ in range(2):
            assert invoke(tools["web_search"], query="specific evidence", num_results=999) == "Primary source text: café 日本語"
    assert invoke(tools["web_fetch"], urls=["https://vendor.example/source"], max_characters=99999) == "Primary source text: café 日本語"
    expected = [] if configured_search_enabled else [("web_search_exa", {"query": "specific evidence", "numResults": 10,
                                                                         "objective": "specific evidence"})]
    assert calls == [*expected, ("web_fetch_exa", {"urls": ["https://vendor.example/source"], "maxCharacters": 20000})]
    assert "google_web_search" not in executor._gemini_core_tools()
    assert executor._model_name == route.model_name and executor._model_provider == "gemini"
    assert executor._max_tools_used == 150 and executor._max_turns == 150
    assert executor._base_system_prompt == "unchanged system" and executor._thinking_effort == "high"
    assert [tool.name for tool in configured] == ["inspect_source", *(["web_search"] if configured_search_enabled else [])]


@pytest.mark.parametrize("custom_name", ["web_search", "web_fetch"])
@pytest.mark.parametrize("disabled", [None, "native_web_search_enabled", "keyless_web_search_enabled"])
def test_mixed_administrator_transport_preserves_custom_handlers_and_order(monkeypatch, tmp_path, gateway_config, custom_name, disabled):
    from chack_agent.backends import chack_tools_mcp_server as server
    _, config = gateway_config
    options = {disabled: False} if disabled else {}
    config = replace(config, tools=replace(config.tools, researcher_administrator_enabled=True,
                     researcher_administrator_researchers=["websearcher"], websearcher_enabled=True, **options))
    lock = threading.Lock()

    @function_tool(name_override="start_researchers_async")
    def manager(prompt: str) -> str:
        """Represent a manager with process-local state."""
        with lock:
            return prompt

    @function_tool(name_override=custom_name)
    def custom(query: str) -> str:
        """Use the caller's custom evidence source."""
        return "CUSTOM:" + query

    @function_tool(name_override="list_researcher_jobs")
    def custom_manager(query: str) -> str:
        """Use the caller's serializable management handler."""
        return "CUSTOM MANAGER:" + query

    configured = [manager, custom_manager, custom]
    executor = backend.build_executor(config, system_prompt="system", max_turns=150,
                                      memory_max_messages=8, memory_reset_to_messages=4, tools_override=configured)
    executor._gemini_home = str(tmp_path)
    calls = []
    monkeypatch.setattr(exa_web_search, "call_exa_tool", lambda *args: calls.append(args) or "EXA RESPONSE")
    monkeypatch.setattr(exa_web_search, "_reserve_search_slot", lambda: 0)
    with patch.dict(os.environ, executor._build_env(), clear=True):
        transported = server._load_toolset()
        tools = {tool.name: tool for tool in transported}
        missing = "web_fetch" if custom_name == "web_search" else "web_search"
        expected = ["start_researchers_async", "list_researcher_jobs", custom_name, *([missing] if not disabled else [])]
        assert [tool.name for tool in transported] == expected
        assert invoke(tools[custom_name], query="evidence") == "CUSTOM:evidence"
        assert invoke(tools["list_researcher_jobs"], query="evidence") == "CUSTOM MANAGER:evidence"
        assert not calls
        if not disabled:
            arguments = {"urls": ["https://vendor.example/source"]} if missing == "web_fetch" else {"query": "public evidence"}
            assert invoke(tools[missing], **arguments) == "EXA RESPONSE"


def test_mixed_transport_rejects_an_unserializable_custom_handler(gateway_config):
    _, config = gateway_config
    lock = threading.Lock()

    @function_tool(name_override="start_researchers_async")
    def manager(prompt: str) -> str:
        """Represent a manager with process-local state."""
        with lock:
            return prompt

    @function_tool(name_override="web_search")
    def custom(query: str) -> str:
        """Represent an unsupported process-local custom handler."""
        with lock:
            return query

    with pytest.raises(RuntimeError, match="Cannot serialize configured tool web_search"):
        backend.build_executor(config, system_prompt="system", max_turns=150, memory_max_messages=8,
                               memory_reset_to_messages=4, tools_override=[manager, custom])


def test_ordinary_serialized_overrides_ignore_stale_inherited_manager_names(monkeypatch, tmp_path, gateway_config):
    from chack_agent.backends import chack_tools_mcp_server as server
    _, config = gateway_config

    @function_tool(name_override="web_search")
    def custom(query: str) -> str:
        """Use the caller's evidence source."""
        return "CUSTOM:" + query

    executor = backend.build_executor(config, system_prompt="system", max_turns=150, memory_max_messages=8,
                                      memory_reset_to_messages=4, tools_override=[custom])
    executor._gemini_home = str(tmp_path)
    monkeypatch.setenv("CHACK_TOOLS_OVERRIDE_NAMES_JSON", '["start_researchers_async"]')
    environment = executor._build_env()
    assert "CHACK_TOOLS_OVERRIDE_NAMES_JSON" not in environment
    # Other launchers may still inherit old names: retain legacy payload-first behavior.
    environment["CHACK_TOOLS_OVERRIDE_NAMES_JSON"] = '["start_researchers_async"]'
    with patch.dict(os.environ, environment, clear=True):
        tools = {tool.name: tool for tool in server._load_toolset()}
        assert "start_researchers_async" not in tools
        assert invoke(tools["web_search"], query="evidence") == "CUSTOM:evidence"
