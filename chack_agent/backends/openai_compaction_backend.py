from __future__ import annotations

from .invocation_limits import scoped_turn_override

import inspect
import asyncio
import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Any, Callable, Optional

from openai import OpenAI, AsyncOpenAI, BadRequestError, APIConnectionError
from agents import (
    Agent,
    ModelSettings,
    Runner,
    ToolGuardrailFunctionOutput,
    tool_input_guardrail,
    WebSearchTool,
)
from agents.items import ToolCallItem
from agents.models.interface import Model, ModelProvider
from agents.models.multi_provider import MultiProvider
from agents.run import RunConfig
from agents.exceptions import ModelBehaviorError

from chack_tools.tool_call_policy import ToolCallPolicy, has_exec_tool

from ..config import ChackConfig
from ..budget_warning_state import inject_budget_warning
from ..limit_event_state import emit_limit_reached
from .sdk_run_hooks import LiveUsageHooks, mark_reported, report_response, response_usage, unreported_responses
from ..resume_compaction import ResumeCompactionResult
from ..llm_gateway import clone_config_for_gateway, get_gateway_route
from .transient_retry import CLIENT_MAX_RETRIES, openai_async_http_client
from ..output_schema import JsonSchemaOutput
from ..thinking_effort import openai_thinking_effort
from chack_tools.agents_toolset import AgentsToolset
from chack_tools.cancellation import cancellation_requested, raise_if_cancelled
from chack_tools.task_steps_manager_state import current_run_label, current_session_id
from chack_tools.telemetry import log_event, run_with_tool_logging
from chack_tools.tool_usage_state import (
    STORE as TOOL_USAGE_STORE,
    current_max_tools_used,
    current_usage_session_id,
    is_budget_exempt_tool_name,
    non_task_tool_count,
)
from .playwright_mcp import playwright_mcp_is_available, playwright_mcp_server_instance
from .hosted_web_search import WebToolPlan, keyless_web_plan, plan_web_tools


_FIRST_TOOL_LOCK = threading.Lock()
_FIRST_TOOL_INIT_DONE: dict[str, bool] = {}
_FIRST_TOOL_STATE_MAX = 5000
_LOGGER = logging.getLogger("chack.openai_compaction_backend")
_OPENAI_RUNNER_MAX_RETRIES = 2
_OPENAI_RUNNER_RETRY_DELAY_SECONDS = 2


def _is_sequence_recoverable_error(exc: Exception) -> bool:
    err = str(exc).lower()
    return (
        "function response turn comes immediately after a function call turn" in err
        or ("invalid_argument" in err and "function call" in err and "function response" in err)
        or "not found in agent chack" in err
        or ("tool " in err and " not found in agent " in err)
        or ("previous_response_id" in err and "not supported" in err)
        or ("previous response with id" in err and "not found" in err)
        or ("response with id" in err and "not found" in err)
        or ("conversation with id" in err and "not found" in err)
    )


def _build_mcp_servers(config: ChackConfig) -> list[Any]:
    if bool(getattr(config.tools, "playwright_enabled", False)) and playwright_mcp_is_available():
        return [playwright_mcp_server_instance()]
    return []


def _select_provider(config: ChackConfig) -> str:
    provider = str(getattr(config.model, "provider", "") or "openai").strip().lower()
    if provider != "openai":
        raise ValueError(
            f"openai_compaction_backend requires model.provider='openai' (got {provider!r})"
        )
    return provider


def _configure_client_factory(config: ChackConfig) -> Callable[[], AsyncOpenAI]:
    _select_provider(config)
    api_key = (
        str(config.credentials.openai_api_key or "").strip()
        or os.environ.get("OPENAI_API_KEY", "").strip()
    )
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or None
    organization = str(config.credentials.openai_org_id or "").strip() or None

    def _new_client() -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key=api_key or None,
            base_url=base_url,
            organization=organization,
            max_retries=CLIENT_MAX_RETRIES,
            http_client=openai_async_http_client(_LOGGER, base_url=base_url),
        )

    return _new_client


class _ToolsBeforeSchemaModel(Model):
    """Sends no JSON-schema response format in a request that offers tools.

    OpenAI-compatible gateways (OpenRouter) pass the format to whichever upstream
    provider they pick, and some decode it as a constraint on the whole reply: the
    model can then only write the final JSON, never call a tool, and fills the
    answer with what it meant to do next ("placeholder", "starting"). The agent
    keeps its output type, so the final answer is still parsed and validated
    against the schema, which the prompt already describes.
    """

    def __init__(self, model: Model) -> None:
        self._model = model

    @staticmethod
    def _schema(output_schema: Any, tools: Any, handoffs: Any) -> Any:
        return None if tools or handoffs else output_schema

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs,
                           tracing, **kwargs: Any) -> Any:
        return await self._model.get_response(
            system_instructions, input, model_settings, tools, self._schema(output_schema, tools, handoffs),
            handoffs, tracing, **kwargs)

    def stream_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs,
                        tracing, **kwargs: Any) -> Any:
        return self._model.stream_response(
            system_instructions, input, model_settings, tools, self._schema(output_schema, tools, handoffs),
            handoffs, tracing, **kwargs)

    def get_retry_advice(self, request: Any) -> Any:
        return self._model.get_retry_advice(request)

    async def close(self) -> None:
        await self._model.close()

    async def _cleanup_on_run_end(self, owner: object) -> None:
        cleanup = getattr(self._model, "_cleanup_on_run_end", None)
        if cleanup is not None:
            await cleanup(owner)


class _ToolsBeforeSchemaProvider(ModelProvider):
    def __init__(self, provider: ModelProvider) -> None:
        self._provider = provider

    def get_model(self, model_name: str | None) -> Model:
        return _ToolsBeforeSchemaModel(self._provider.get_model(model_name))

    async def aclose(self) -> None:
        await self._provider.aclose()


def _is_openai_api(client: Any) -> bool:
    return "api.openai.com" in str(getattr(client, "base_url", "") or "")


def _web_tool_plan(config: ChackConfig) -> WebToolPlan:
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip()
    if base_url and "api.openai.com" not in base_url:
        # Another OpenAI-compatible server may not run OpenAI's hosted tools.
        return keyless_web_plan(config)
    return plan_web_tools(config, route=None, responses_api=True)


def _run_scope_key() -> str:
    session_id = current_session_id() or "no-session"
    run_label = current_run_label() or "Run 1"
    return f"{session_id}:{run_label}"


def _log_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _item_type(item: Any) -> str:
    if isinstance(item, dict):
        # 'function' logic from some older/wrapper libs
        if item.get("role") == "tool":
            return "function_call_output"
        return str(item.get("type", "") or "")
    if getattr(item, "role", None) == "tool":
        return "function_call_output"
    return str(getattr(item, "type", "") or "")


def _item_call_id(item: Any) -> str:
    val = None
    if isinstance(item, dict):
        val = item.get("call_id") or item.get("id") or item.get("tool_call_id")
    else:
        val = (
            getattr(item, "call_id", None)
            or getattr(item, "id", None)
            or getattr(item, "tool_call_id", None)
        )
    return str(val or "")


def _sanitize_input_items(items: list[Any]) -> list[Any]:
    # Keep function call/output pairs consistent to avoid Responses API 400s when
    # history truncation drops one side of the pair.
    call_ids = set()
    has_idless_calls = False
    
    # Expanded set of known tool call types to ensure we track ALL calls.
    # This prevents dropping valid success outputs just because we missed the call type.
    _call_types = {
        "function",
        "function_call", 
        "tool_call",
        "computer_call",
        "computer_20241022", # Anthropic specific
        "file_search",
        "code_interpreter",
        "mcp_call",
        "local_shell_call",
    }

    for item in items:
        item_type = _item_type(item)
        if item_type in _call_types or item_type.endswith("_call"):
            call_id = _item_call_id(item)
            if call_id:
                call_ids.add(call_id)
            else:
                has_idless_calls = True

    sanitized: list[Any] = []
    for item in items:
        item_type = _item_type(item)
        
        # Check if this looks like a tool output
        is_output_type = (
            item_type == "function_call_output" 
            or item_type.endswith("_call_output")
            or item_type == "tool_output"
        )
        
        if is_output_type:
            call_id = _item_call_id(item)
            # If output has a specific ID, it generally must match a known call ID.
            # However, if we saw calls without IDs (e.g. from OpenRouter/Gemini),
            # we rely on order/wildcard matching and keep the output to be safe.
            if call_id and call_id not in call_ids and not has_idless_calls:
                continue
        sanitized.append(item)
    return sanitized


def _is_first_tool_gate_open() -> bool:
    key = _run_scope_key()
    with _FIRST_TOOL_LOCK:
        return bool(_FIRST_TOOL_INIT_DONE.get(key))


def _open_first_tool_gate() -> None:
    key = _run_scope_key()
    with _FIRST_TOOL_LOCK:
        _FIRST_TOOL_INIT_DONE[key] = True
        # Keep memory bounded; keys are per-run and naturally high-churn.
        if len(_FIRST_TOOL_INIT_DONE) > _FIRST_TOOL_STATE_MAX:
            _FIRST_TOOL_INIT_DONE.clear()


@tool_input_guardrail(name="require_task_steps_manager_init_first")
def _require_task_steps_manager_init_first(data) -> ToolGuardrailFunctionOutput:
    run_label = (current_run_label() or "").strip().lower()
    if "self-critique" in run_label or "self critique" in run_label:
        return ToolGuardrailFunctionOutput.allow()

    if _is_first_tool_gate_open():
        return ToolGuardrailFunctionOutput.allow()

    reminder = (
        "First tool call of this run must be task_steps_manager with action=init. "
        "Call task_steps_manager init first before any other tool indicating the initial task plan for this run, "
        "so that you can keep track of your progress and next steps effectively. "
        "Note that if in the future you need to modify/update the task list based on new knowledge, you can "
        "do so by calling the task_steps_manager tool with the appropriate action and providing any relevant notes about the update. "
    )
    tool_name = str(getattr(data.context, "tool_name", "") or "").strip().lower()
    raw_args = getattr(data.context, "tool_arguments", "") or ""
    if tool_name != "task_steps_manager":
        try:
            log_event(
                "tool_disallowed",
                payload={
                    "tool": tool_name or "unknown",
                    "tool_input": raw_args,
                    "reason": "first_tool_must_be_task_steps_manager_init",
                },
                task_session_id=current_session_id() or "",
                run_label=current_run_label() or "",
            )
        except Exception:
            pass
        return ToolGuardrailFunctionOutput.reject_content(reminder)

    try:
        payload = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else {}
    except Exception:
        payload = {}
    action = ""
    if isinstance(payload, dict):
        action = str(payload.get("action", "")).strip().lower()
    if action != "init":
        try:
            log_event(
                "tool_disallowed",
                payload={
                    "tool": tool_name or "task_steps_manager",
                    "tool_input": raw_args,
                    "reason": "task_steps_manager_init_required",
                },
                task_session_id=current_session_id() or "",
                run_label=current_run_label() or "",
            )
        except Exception:
            pass
        return ToolGuardrailFunctionOutput.reject_content(reminder)

    _open_first_tool_gate()
    return ToolGuardrailFunctionOutput.allow()


@tool_input_guardrail(name="respect_max_tools_used")
def _respect_max_tools_used(data) -> ToolGuardrailFunctionOutput:
    tool_name = str(getattr(data.context, "tool_name", "") or "").strip().lower()
    if is_budget_exempt_tool_name(tool_name):
        return ToolGuardrailFunctionOutput.allow()

    max_tools_used = current_max_tools_used()
    if max_tools_used <= 0:
        return ToolGuardrailFunctionOutput.allow()

    session_id = current_usage_session_id()
    if not session_id:
        return ToolGuardrailFunctionOutput.allow()

    used = non_task_tool_count(TOOL_USAGE_STORE.snapshot(session_id))
    if used >= max_tools_used:
        _LOGGER.warning(f"Tool usage limit reached: used {used} tools, max is {max_tools_used}. Rejecting tool call to {tool_name}.")
        emit_limit_reached(
            "tools",
            {
                "max_tools_used": max_tools_used,
                "used": used,
                "tool": tool_name or "unknown",
            },
        )
        try:
            log_event(
                "tool_disallowed",
                payload={
                    "tool": tool_name or "unknown",
                    "tool_input": getattr(data.context, "tool_arguments", "") or "",
                    "reason": "max_tools_used_reached",
                    "max_tools_used": max_tools_used,
                    "used": used,
                },
                task_session_id=current_session_id() or "",
                run_label=current_run_label() or "",
            )
        except Exception:
            pass
        return ToolGuardrailFunctionOutput.reject_content(
            "Tool budget reached. Please use the information already gathered and finish the execution."
        )
    return ToolGuardrailFunctionOutput.allow()


@dataclass
class ToolAction:
    tool: str
    tool_input: Any


@dataclass
class AgentsExecutor:
    _config: ChackConfig
    agent: Agent
    max_turns: int
    _conversation: list[dict[str, Any]]
    _memory_limit: int
    _memory_reset_to: int
    _base_system_prompt: str
    _previous_response_id: Optional[str]
    _conversation_id: Optional[str]
    _compaction_threshold_ratio: float
    _max_context_tokens: int
    _compaction_model: str
    _client_factory: Callable[[], AsyncOpenAI]
    # False once the provider rejected a response chain (OpenRouter keeps no
    # responses): later runs stop sending previous_response_id and carry the
    # thread in the server-side conversation, or else the full local transcript.
    _chain_responses: bool = True

    @scoped_turn_override("max_turns")
    def invoke(self, payload: dict[str, Any], context: Any = None) -> dict[str, Any]:
        user_input = payload.get("input", "")
        self.agent.instructions = self._base_system_prompt
        result = self._invoke_runner_with_recovery(user_input=user_input, context=context)
        output = result.final_output or ""
        # JsonSchemaOutput returns a parsed object. Chack's public result is
        # text, so serialize it before budget notices and callers handle it.
        if isinstance(output, (dict, list)):
            output = json.dumps(output, ensure_ascii=False)
        updated_transcript = result.to_input_list()
        if isinstance(updated_transcript, list) and updated_transcript:
            # Keep the full transcript (tool calls + outputs + messages) so a
            # recovered run without previous_response_id can continue from the
            # same thread context instead of restarting from message-only state.
            transcript_items = _sanitize_input_items(updated_transcript)
            if transcript_items:
                self._conversation = transcript_items
        else:
            if user_input:
                self._conversation.append({"role": "user", "content": user_input})
            if output:
                self._conversation.append({"role": "assistant", "content": output})
        if result.last_response_id and self._chain_responses:
            self._previous_response_id = result.last_response_id
        conversation_id = getattr(result, "_conversation_id", None)
        if isinstance(conversation_id, str) and conversation_id.strip():
            self._conversation_id = conversation_id.strip()
        # The run hooks reported each call's usage as it ended; report the rest.
        for response in unreported_responses(result):
            report_response(str(self._config.model.primary or ""), response)
        latest_input_tokens = 0
        for response in getattr(result, "raw_responses", None) or []:
            tokens = response_usage(response)
            if tokens is not None:
                latest_input_tokens = tokens[0]
        self._maybe_compact(latest_input_tokens)
        steps = _extract_tool_steps(result.new_items)
        return {
            "output": output,
            "intermediate_steps": steps,
            "raw_result": result,
        }

    def _build_runner_input(self, user_input: str, include_history: bool) -> list[dict[str, Any]]:
        input_items: list[dict[str, Any]] = []
        if include_history:
            input_items = list(self._conversation)
        if user_input:
            input_items.append({"role": "user", "content": user_input})
        return _sanitize_input_items(input_items)

    def _run_agent(self, agent: Agent, input_items: list[dict[str, Any]], **kwargs: Any) -> Any:
        return asyncio.run(self._run_agent_with_own_client(agent, input_items, **kwargs))

    async def _run_agent_with_own_client(
        self, agent: Agent, input_items: list[dict[str, Any]], **kwargs: Any
    ) -> Any:
        # An HTTP client pools its connections on the event loop that opened
        # them, and Chack runs each turn on a new thread, so a new loop. A
        # client shared between runs (ours or the SDK's shared one) fails the
        # next run with "bound to a different event loop"; each run gets its
        # own, closed on its loop.
        client = self._client_factory()
        try:
            provider: ModelProvider = MultiProvider(openai_client=client)
            if not _is_openai_api(client):
                provider = _ToolsBeforeSchemaProvider(provider)
            run_config = RunConfig(model_provider=provider)
            hooks = LiveUsageHooks(str(self._config.model.primary or ""))
            result = await Runner.run(agent, input_items, run_config=run_config, hooks=hooks, **kwargs)
            mark_reported(result, hooks)
            return result
        finally:
            await client.close()

    def _invoke_runner_with_recovery(self, user_input: str, context: Any) -> Any:
        # For OpenAI, rely on server-side conversation state only; a provider that
        # keeps none gets the local transcript.
        include_history = not self._chain_responses and not self._conversation_id
        input_items = self._build_runner_input(user_input, include_history=include_history)
        last_connection_error: Optional[APIConnectionError] = None
        for attempt in range(1, _OPENAI_RUNNER_MAX_RETRIES + 1):
            try:
                return self._run_agent(
                    self.agent,
                    input_items,
                    max_turns=self.max_turns,
                    previous_response_id=self._previous_response_id,
                    conversation_id=self._conversation_id,
                    context=context,
                )
            except APIConnectionError as exc:
                last_connection_error = exc
                if attempt >= _OPENAI_RUNNER_MAX_RETRIES:
                    raise
                _LOGGER.warning(
                    "OpenAI runner connection failed on attempt %s/%s; retrying with a new client. Error: %s",
                    attempt,
                    _OPENAI_RUNNER_MAX_RETRIES,
                    exc,
                )
                time.sleep(_OPENAI_RUNNER_RETRY_DELAY_SECONDS * attempt)
                continue
            except (BadRequestError, ModelBehaviorError) as exc:
                recoverable = (
                    self._previous_response_id is not None
                    and _is_sequence_recoverable_error(exc)
                )
                if not recoverable:
                    raise
                _LOGGER.warning(
                    "Runner rejected response chain with previous_response_id; retrying with fresh chain."
                )
                # Keep OpenAI-managed conversation when available; only drop previous_response_id.
                # Without one, the dropped chain was the only copy of the thread: continue
                # from the local transcript. Either way, later runs do not chain again.
                self._previous_response_id = None
                self._chain_responses = False
                retry_previous_response_id = None
                retry_conversation_id = self._conversation_id
                retry_input = self._build_runner_input(user_input, include_history=not retry_conversation_id)
                return self._run_agent(
                    self.agent,
                    retry_input,
                    max_turns=self.max_turns,
                    previous_response_id=retry_previous_response_id,
                    conversation_id=retry_conversation_id,
                    context=context,
                )
        if last_connection_error is not None:
            raise last_connection_error
        raise RuntimeError("OpenAI runner retry loop exited unexpectedly")

    async def aget_memory_messages(self) -> list[Any]:
        return list(self._conversation)

    def compact_for_resume(
        self, focus_instructions: str = ""
    ) -> ResumeCompactionResult:
        del focus_instructions  # The Responses compaction endpoint owns its prompt.
        result = ResumeCompactionResult(
            backend="openai_compaction",
            method="responses.compact",
        )
        if not self._previous_response_id:
            return result
        result.attempted = True
        started_at = time.monotonic()
        previous_response_id = self._previous_response_id
        new_response_id = self._run_compaction(previous_response_id)
        result.duration_seconds = max(0.0, time.monotonic() - started_at)
        if not new_response_id:
            result.error = "OpenAI Responses compaction returned no response id."
            return result
        self._previous_response_id = new_response_id
        reset_to = self._normalized_memory_reset_to()
        if self._conversation:
            self._conversation = self._conversation[-reset_to:]
        result.succeeded = True
        return result

    def _normalized_memory_reset_to(self) -> int:
        if self._memory_limit <= 0:
            return len(self._conversation or [])
        reset_to = self._memory_reset_to or self._memory_limit
        if self._memory_limit and reset_to > self._memory_limit:
            reset_to = self._memory_limit
        if reset_to < 1:
            reset_to = 1
        return reset_to

    def _maybe_compact(self, input_tokens: int) -> None:
        if not self._previous_response_id:
            return

        threshold_tokens = 0
        if self._max_context_tokens > 0 and self._compaction_threshold_ratio > 0:
            threshold_tokens = int(self._compaction_threshold_ratio * self._max_context_tokens)
        # Responses handles the token threshold inside each Runner.run_sync
        # loop. A post-run token check cannot protect a long tool-using run and
        # would repeat a compaction that the server has already performed.
        server_compaction_enabled = bool(
            getattr(getattr(self.agent, "model_settings", None), "context_management", None)
        )
        should_compact_by_tokens = bool(
            not server_compaction_enabled
            and threshold_tokens > 0
            and input_tokens >= threshold_tokens
        )
        should_compact_by_messages = bool(
            self._memory_limit and len(self._conversation) > self._memory_limit
        )
        if not should_compact_by_messages and not should_compact_by_tokens:
            return
        if cancellation_requested():
            # The turn's answer is done; a cancelled run (e.g. no budget left)
            # keeps it and makes no further model call.
            _LOGGER.info("Skipping response compaction: the run was cancelled after its answer.")
            return

        conversation_messages_before = len(self._conversation or [])
        reset_to = self._normalized_memory_reset_to()

        _LOGGER.info(
            "Triggering response compaction: input_tokens=%s threshold_tokens=%s max_context=%s threshold_ratio=%s conversation_messages_before=%s memory_limit=%s memory_reset_to=%s by_messages=%s by_tokens=%s ts=%s.",
            input_tokens,
            threshold_tokens,
            self._max_context_tokens,
            self._compaction_threshold_ratio,
            conversation_messages_before,
            self._memory_limit,
            reset_to,
            should_compact_by_messages,
            should_compact_by_tokens,
            _log_timestamp(),
        )
        log_event(
            "agent_compaction_triggered",
            payload={
                "backend": "openai_compaction",
                "provider": str(getattr(self._config.model, "provider", "") or "openai"),
                "model": str(getattr(self._config.model, "primary", "") or ""),
                "compaction_model": str(self._compaction_model or ""),
                "input_tokens": int(input_tokens),
                "max_context_tokens": int(self._max_context_tokens),
                "threshold_ratio": float(self._compaction_threshold_ratio),
                "threshold_tokens": int(threshold_tokens),
                "conversation_messages_before": int(conversation_messages_before),
                "memory_limit": int(self._memory_limit or 0),
                "memory_reset_to": int(reset_to),
                "triggered_by_messages": bool(should_compact_by_messages),
                "triggered_by_tokens": bool(should_compact_by_tokens),
            },
            task_session_id=current_session_id() or "",
            run_label=current_run_label() or "",
        )
        new_response_id = self._run_compaction(self._previous_response_id)
        if new_response_id:
            _LOGGER.info(
                "Responses compaction complete. New response id: %s ts=%s.",
                new_response_id,
                _log_timestamp(),
            )
            log_event(
                "agent_compaction_completed",
                payload={
                    "backend": "openai_compaction",
                    "provider": str(getattr(self._config.model, "provider", "") or "openai"),
                    "model": str(getattr(self._config.model, "primary", "") or ""),
                    "compaction_model": str(self._compaction_model or ""),
                    "input_tokens": int(input_tokens),
                    "threshold_tokens": int(threshold_tokens),
                    "conversation_messages_before": int(conversation_messages_before),
                    "memory_limit": int(self._memory_limit or 0),
                    "memory_reset_to": int(reset_to),
                    "triggered_by_messages": bool(should_compact_by_messages),
                    "triggered_by_tokens": bool(should_compact_by_tokens),
                    "previous_response_id": str(self._previous_response_id or ""),
                    "new_response_id": str(new_response_id or ""),
                },
                task_session_id=current_session_id() or "",
                run_label=current_run_label() or "",
            )
            self._previous_response_id = new_response_id
            if self._conversation:
                self._conversation = self._conversation[-reset_to:]
        elif should_compact_by_messages and self._conversation:
            self._conversation = self._conversation[-reset_to:]

    def _run_compaction(self, response_id: str) -> Optional[str]:
        # A compaction is a model call: a cancelled run (e.g. no budget left) makes none.
        raise_if_cancelled("Run cancelled before its compaction call.")
        try:
            api_key = (
                str(self._config.credentials.openai_api_key or "").strip()
                or os.environ.get("OPENAI_API_KEY", "").strip()
            )
            base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or None
            organization = str(self._config.credentials.openai_org_id or "").strip() or None
            from openai import DefaultHttpxClient
            from chack_tools.model_proxy import model_http_kwargs
            proxy_kwargs = model_http_kwargs(base_url)
            client = OpenAI(
                api_key=api_key or None,
                base_url=base_url,
                organization=organization,
                **({"http_client": DefaultHttpxClient(**proxy_kwargs)} if proxy_kwargs else {}),
            )
            compacted = client.responses.compact(
                model=self._compaction_model,
                previous_response_id=response_id,
            )
        except Exception as exc:
            _LOGGER.exception("Responses compaction failed.")
            log_event(
                "agent_compaction_failed",
                payload={
                    "backend": "openai_compaction",
                    "provider": str(getattr(self._config.model, "provider", "") or "openai"),
                    "model": str(getattr(self._config.model, "primary", "") or ""),
                    "compaction_model": str(self._compaction_model or ""),
                    "previous_response_id": str(response_id or ""),
                    "error": f"{type(exc).__name__}: {exc}",
                },
                task_session_id=current_session_id() or "",
                run_label=current_run_label() or "",
            )
            return None
        # Reported as it ends, like every other model call (outside the try:
        # a live budget callback may raise to stop the run).
        report_response(
            str(self._compaction_model or getattr(self._config.model, "primary", "") or ""),
            compacted,
        )
        return getattr(compacted, "id", None) or getattr(compacted, "response_id", None)


def _extract_tool_steps(items: list[Any]) -> list[tuple[ToolAction, Any]]:
    steps: list[tuple[ToolAction, Any]] = []
    for item in items:
        if not isinstance(item, ToolCallItem):
            continue
        raw = item.raw_item
        tool_name = _get_tool_name(raw) or "tool"
        tool_input = _get_tool_input(raw)
        _LOGGER.info(
            "Tool call: tool=%s session=%s run=%s ts=%s",
            tool_name,
            current_session_id() or "no-session",
            current_run_label() or "Run 1",
            _log_timestamp(),
        )
        log_event(
            "tool_called",
            payload={
                "tool": tool_name,
                "tool_input": tool_input,
            },
            task_session_id=current_session_id() or "",
            run_label=current_run_label() or "",
        )
        steps.append((ToolAction(tool=tool_name, tool_input=tool_input), None))
    return steps


def _get_tool_name(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    if hasattr(raw, "name"):
        return getattr(raw, "name", None)
    if hasattr(raw, "function"):
        func = getattr(raw, "function", None)
        if func and hasattr(func, "name"):
            return getattr(func, "name", None)
    if isinstance(raw, dict):
        name = raw.get("name")
        if name:
            return name
        func = raw.get("function", {})
        if isinstance(func, dict):
            return func.get("name")
    return None


def _get_tool_input(raw: Any) -> Any:
    if raw is None:
        return None
    if hasattr(raw, "arguments"):
        return getattr(raw, "arguments", None)
    if hasattr(raw, "input"):
        return getattr(raw, "input", None)
    if hasattr(raw, "function"):
        func = getattr(raw, "function", None)
        if func and hasattr(func, "arguments"):
            return getattr(func, "arguments", None)
    if isinstance(raw, dict):
        if "arguments" in raw:
            return raw.get("arguments")
        if "input" in raw:
            return raw.get("input")
        func = raw.get("function", {})
        if isinstance(func, dict):
            return func.get("arguments") or func.get("input")
    return None


def _apply_guardrails(tools: list[Any], *, require_task_steps_manager_init_first: bool) -> list[Any]:
    for tool in tools:
        guards = getattr(tool, "tool_input_guardrails", None)
        if guards is None:
            new_guards = [_respect_max_tools_used]
            if require_task_steps_manager_init_first:
                new_guards.insert(0, _require_task_steps_manager_init_first)
            setattr(tool, "tool_input_guardrails", new_guards)
            continue
        if (
            require_task_steps_manager_init_first
            and _require_task_steps_manager_init_first not in guards
        ):
            guards.append(_require_task_steps_manager_init_first)
        elif (
            not require_task_steps_manager_init_first
            and _require_task_steps_manager_init_first in guards
        ):
            guards.remove(_require_task_steps_manager_init_first)
        if _respect_max_tools_used not in guards:
            guards.append(_respect_max_tools_used)
    return _wrap_tools_with_logging(tools)


def _apply_budget_injection(tools: list[Any]) -> list[Any]:
    """Wrap ``on_invoke_tool`` on each function tool so that budget
    warnings are appended to string results when thresholds are crossed."""
    for tool in tools:
        original_invoke = getattr(tool, "on_invoke_tool", None)
        if original_invoke is None:
            continue
        if getattr(tool, "_chack_budget_wrapped", False):
            continue

        async def _budget_invoke(ctx, raw_args, _orig=original_invoke):
            result = await _orig(ctx, raw_args)
            if isinstance(result, str):
                return inject_budget_warning(result)
            return result

        tool.on_invoke_tool = _budget_invoke  # type: ignore[attr-defined]
        tool._chack_budget_wrapped = True  # type: ignore[attr-defined]
    return tools


def _get_tool_callable(tool: Any) -> tuple[Optional[Callable[..., Any]], Optional[str]]:
    for attr in ("callable", "func", "_callable", "_function", "_func"):
        target = getattr(tool, attr, None)
        if callable(target):
            return target, attr
    if callable(tool):
        return tool, None
    return None, None


def _extract_tool_input(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    if kwargs:
        return kwargs
    if len(args) == 1 and isinstance(args[0], dict):
        return args[0]
    if len(args) == 1:
        return args[0]
    return {"args": list(args)}


def _wrap_tools_with_logging(tools: list[Any]) -> list[Any]:
    wrapped: list[Any] = []
    for tool in tools:
        if getattr(tool, "_chack_tool_wrapped", False):
            wrapped.append(tool)
            continue
        call_target, attr = _get_tool_callable(tool)
        if call_target is None:
            wrapped.append(tool)
            continue
        module_name = getattr(call_target, "__module__", "") or ""
        if module_name.startswith("chack_tools.") or module_name.startswith("chack_agent."):
            wrapped.append(tool)
            continue
        tool_name = (
            getattr(tool, "name", None)
            or getattr(tool, "name_override", None)
            or getattr(call_target, "__name__", None)
            or "tool"
        )

        def _wrapped(*args, **kwargs):
            tool_input = _extract_tool_input(args, kwargs)
            return run_with_tool_logging(
                tool_name, tool_input, lambda: call_target(*args, **kwargs)
            )

        _wrapped.__name__ = getattr(call_target, "__name__", "wrapped_tool")
        _wrapped.__doc__ = getattr(call_target, "__doc__", None)
        _wrapped.__module__ = module_name

        if attr:
            setattr(tool, attr, _wrapped)
            setattr(tool, "_chack_tool_wrapped", True)
            wrapped.append(tool)
        else:
            setattr(_wrapped, "_chack_tool_wrapped", True)
            wrapped.append(_wrapped)
    return wrapped


def build_executor(
    config: ChackConfig,
    *,
    system_prompt: str,
    max_turns: int,
    memory_max_messages: int,
    memory_reset_to_messages: int,
    memory_summary_max_chars: int = 0,
    tools_override: Optional[list[Any]] = None,
    tools_append: Optional[list[Any]] = None,
) -> AgentsExecutor:
    gateway_route = get_gateway_route(config)
    if gateway_route is not None:
        from .gateway_responses_backend import build_executor as build_gateway_responses_executor

        return build_gateway_responses_executor(
            clone_config_for_gateway(config, gateway_route),
            system_prompt=system_prompt,
            max_turns=max_turns,
            memory_max_messages=memory_max_messages,
            memory_reset_to_messages=memory_reset_to_messages,
            memory_summary_max_chars=memory_summary_max_chars,
            tools_override=tools_override,
            tools_append=tools_append,
        )
    try:
        _LOGGER.debug(
            "openai_compaction build_executor: memory_summary_max_chars=%s (not used in this backend)",
            int(memory_summary_max_chars),
        )
    except Exception:
        _LOGGER.debug(
            "openai_compaction build_executor: memory_summary_max_chars provided (unable to coerce to int in debug log)"
        )
    client_factory = _configure_client_factory(config)
    model_name = config.model.primary

    web_plan = _web_tool_plan(config) if tools_override is None else WebToolPlan()
    if tools_override is None:
        init_params = inspect.signature(AgentsToolset.__init__).parameters
        toolset_kwargs = {
            "default_model": config.model.primary,
            "social_network_model": config.model.social_network,
            "scientific_model": config.model.scientific,
            "social_network_max_turns": config.model.social_network_max_turns,
            "scientific_max_turns": config.model.scientific_max_turns,
        }
        if "websearcher_model" in init_params:
            toolset_kwargs["websearcher_model"] = config.model.websearcher
        if "websearcher_max_turns" in init_params:
            toolset_kwargs["websearcher_max_turns"] = config.model.websearcher_max_turns
        if "business_model" in init_params:
            toolset_kwargs["business_model"] = config.model.business
        if "business_max_turns" in init_params:
            toolset_kwargs["business_max_turns"] = config.model.business_max_turns
        if "product_model" in init_params:
            toolset_kwargs["product_model"] = config.model.product
        if "product_max_turns" in init_params:
            toolset_kwargs["product_max_turns"] = config.model.product_max_turns
        if "travel_model" in init_params:
            toolset_kwargs["travel_model"] = config.model.travel
        if "travel_max_turns" in init_params:
            toolset_kwargs["travel_max_turns"] = config.model.travel_max_turns
        if "cli_model" in init_params:
            toolset_kwargs["cli_model"] = config.model.cli
        if "cli_max_turns" in init_params:
            toolset_kwargs["cli_max_turns"] = config.model.cli_max_turns
        if "subchack_model" in init_params:
            toolset_kwargs["subchack_model"] = config.model.subchack
        if "subchack_max_turns" in init_params:
            toolset_kwargs["subchack_max_turns"] = config.model.subchack_max_turns
        if "researcher_administrator_model" in init_params:
            toolset_kwargs["researcher_administrator_model"] = config.model.researcher_administrator
        if "researcher_administrator_max_turns" in init_params:
            toolset_kwargs["researcher_administrator_max_turns"] = config.model.researcher_administrator_max_turns
        if "model_provider" in init_params:
            toolset_kwargs["model_provider"] = str(config.model.provider or "")
        if "self_critique_enabled" in init_params:
            toolset_kwargs["self_critique_enabled"] = bool(
                getattr(config.agent, "self_critique_enabled", False)
            )
        if "self_critique_rounds" in init_params:
            toolset_kwargs["self_critique_rounds"] = int(
                getattr(config.agent, "self_critique_rounds", 0) or 0
            )
        if "keyless_web_tools" in init_params:
            toolset_kwargs["keyless_web_tools"] = web_plan.keyless_tools
        toolset = AgentsToolset(config.tools, **toolset_kwargs)
        tools = toolset.tools
        if tools_append:
            tools = list(tools) + list(tools_append)
    else:
        tools = list(tools_override)

    has_task_steps_manager_tool = any(
        str(getattr(tool, "name", "") or getattr(tool, "__name__", "") or "").strip()
        == "task_steps_manager"
        for tool in tools
    )
    require_task_steps_manager_init_first = bool(
        getattr(config.agent, "require_task_steps_manager_init_first", True)
        and has_task_steps_manager_tool
    )

    tools = _apply_guardrails(
        tools,
        require_task_steps_manager_init_first=require_task_steps_manager_init_first,
    )
    tools = _apply_budget_injection(tools)
    tools = ToolCallPolicy(config.tools, outputs_readable=has_exec_tool(tools)).wrap(tools)
    if tools_override is None and web_plan.hosted_web_search:
        tools.append(WebSearchTool())
    model: Any = model_name
    # For OpenAI compaction backend use native OpenAI Responses model.

    output_schema = None
    schema_json = getattr(config.agent, "output_schema_json", None)
    if schema_json:
        output_schema = JsonSchemaOutput(
            schema_json,
            name=str(getattr(config.agent, "output_schema_name", "") or "output_schema"),
            strict=bool(getattr(config.agent, "output_schema_strict", True)),
        )

    threshold_tokens = 0
    if config.model.max_context_tokens > 0 and config.agent.compaction_threshold_ratio > 0:
        threshold_tokens = int(
            config.model.max_context_tokens * config.agent.compaction_threshold_ratio
        )

    agent = Agent(
        name="Chack",
        instructions=system_prompt,
        tools=tools,
        mcp_servers=_build_mcp_servers(config),
        model=model,
        model_settings=ModelSettings(
            reasoning={
                "effort": openai_thinking_effort(config.agent.thinking_effort)
            },
            # Server-side compaction runs between model/tool turns inside a
            # single Runner invocation, before the next request can overflow.
            context_management=(
                [{"type": "compaction", "compact_threshold": threshold_tokens}]
                if threshold_tokens > 0
                else None
            ),
        ),
        output_type=output_schema,
    )

    return AgentsExecutor(
        _config=config,
        agent=agent,
        max_turns=max_turns,
        _conversation=[],
        _memory_limit=memory_max_messages,
        _memory_reset_to=memory_reset_to_messages,
        _base_system_prompt=system_prompt,
        _previous_response_id=None,
        _conversation_id=None,
        _compaction_threshold_ratio=float(
            config.agent.compaction_threshold_ratio or 0.75
        ),
        _max_context_tokens=int(config.model.max_context_tokens or 0),
        _compaction_model=(
            str(config.agent.compaction_model).strip() or model_name
        ),
        _client_factory=client_factory,
    )
