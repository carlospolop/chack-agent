from __future__ import annotations

import glob
import json
import logging
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import base64
import uuid
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Any, Optional

import requests

from chack_tools.model_proxy import MODEL_ENV_KEYS, model_cli_environment, model_requests_kwargs
from chack_tools.telemetry import OTEL_CHILD_ENV_NAMES, child_process_env
from chack_tools.agents_toolset import AgentsToolset
from chack_tools.run_lifecycle import run_state_dir
from chack_tools.task_steps_manager_state import (
    STORE as TASK_STEPS_STORE,
    current_run_label,
    current_session_id,
)
from chack_tools.native_planning import native_planning_prompt, sync_native_plan_snapshot
from chack_tools.telemetry import log_event
from chack_tools.cancellation import cancellation_requested, register_process, unregister_process
from chack_tools.tool_usage_state import effective_max_tools_used

from ..config import ChackConfig
from ..live_cost_state import LiveCostLimitExceeded, report_live_usage
from ..usage_observer import UsageDetails
from ..llm_gateway import GatewayRoute, gateway_subprocess_env, get_gateway_route
from ..resume_compaction import ResumeCompactionResult
from ..thinking_effort import codex_thinking_effort, normalize_thinking_effort
from .cli_process import exec_env_of, prefer_oom_kill
from ..environment_credential_pool import rotate_environment_credentials
from ..provider_launch_hooks import run_provider_pre_launch_hook
from . import codex_daybreak
from .final_answer import TOOL_CALL_AS_TEXT, final_answer_problem, tool_argument_shapes
from .playwright_mcp import playwright_mcp_is_available, playwright_mcp_server_config
from .web_search_fallback import (
    FALLBACK_WEB_MCP_SERVER,
    fallback_web_mcp_url,
    keyless_web_search_enabled,
    web_search_enabled,
)
from .tool_payloads import (
    configured_mcp_env_names,
    CHACK_ALLOWED_TOOLS_JSON_PATH_ENV,
    CHACK_TOOLS_APPEND_B64_ENV,
    CHACK_TOOLS_APPEND_B64_PATH_ENV,
    CHACK_TOOLS_CONFIG_JSON_PATH_ENV,
    CHACK_TOOLS_OVERRIDE_B64_ENV,
    CHACK_TOOLS_OVERRIDE_B64_PATH_ENV,
    CHACK_TOOLS_OVERRIDE_NAMES_JSON_ENV,
    CHACK_TOOLS_APPEND_NAMES_JSON_ENV,
    CHACK_INLINE_ENV_VALUE_MAX_CHARS,
    augment_subprocess_pythonpath,
    serialize_tools_payload,
    write_payload_to_file,
)
from .prompt_cache import (
    openai_model_requires_explicit_prompt_cache,
    prompt_cache_key,
    split_prompt_cache_breakpoint,
)
from .mcp_server_launch import mcp_server_args


_LOGGER = logging.getLogger("chack.codex_backend")
_DIRECT_CACHE_SESSION_NAMESPACE = uuid.UUID("d74fb76e-9f4c-4ffc-97bb-74ef0e4cc4b8")
_DIRECT_CACHE_INSTRUCTIONS = (
    "You are an automated Chack agent. Follow the developer and user messages "
    "exactly and return only the requested result."
)


def _codex_tool_instructions(
    *,
    sub_action: str,
    shared_mcp_url: str,
    has_configured_tools: bool,
) -> str:
    """Return system instructions consistent with the effective tool surface.

    Shared-MCP consumers may intentionally pass no local/picklable tools because their
    application and research tools live behind the shared MCP URL. That URL must therefore
    count as a real tool surface; otherwise the old no-tools instruction tells Codex
    not to call the very MCP tools it just discovered.
    """
    has_shared_mcp_tools = bool(
        str(sub_action or "").strip() == "verifier" and str(shared_mcp_url or "").strip()
    )
    if has_shared_mcp_tools:
        return (
            "CRITICAL: You have explicit tools exposed through the shared MCP server. "
            "Use those MCP tools to perform the task and obey the tool workflow in the "
            "user/system prompt. Do not answer from the prompt alone when a tool is "
            "required; make the actual MCP tool call. Do not call MCP resource browser "
            "helpers such as `list_mcp_resources`, `list_mcp_resource_templates`, or "
            "`read_mcp_resource` unless the task explicitly requires them."
        )
    if has_configured_tools:
        return (
            "Do not call MCP resource browser helpers such as `list_mcp_resources`, "
            "`list_mcp_resource_templates`, or `read_mcp_resource`; use only the "
            "explicit task tools listed in the prompt."
        )
    return (
        "This is a no-tools task. Do not call or request tools; complete it "
        "solely from the context embedded in the prompt."
    )


_CODEX_UNUSED_PROMPT_PARTS_OFF = (
    "skills.include_instructions = false",
    "skills.bundled.enabled = false",
    "include_permissions_instructions = false",
    "include_collaboration_mode_instructions = false",
    "tools.experimental_request_user_input.enabled = false",
    "features.sleep_tool = false",
    # Offers to install plugins, which nobody can approve in a headless run.
    "features.tool_suggest = false",
    # Even single-agent model entries can expose list_agent_models.
    "features.multi_agent = false",
    # The signed-in account's apps (its web search, Drive, GitHub, ...) would
    # reach the run past its own tool list and web setting.
    "features.apps = false",
)

_CODEX_CATALOGS: dict[str, Optional[list]] = {}
_CODEX_CATALOGS_LOCK = threading.Lock()


def _codex_catalog_models(codex_path: str, codex_home: str) -> Optional[list]:
    """The model entries ``codex debug models`` lists, read once per binary."""
    with _CODEX_CATALOGS_LOCK:
        if codex_path in _CODEX_CATALOGS:
            return _CODEX_CATALOGS[codex_path]
        models = None
        try:
            done = subprocess.run(
                [codex_path, "debug", "models"],
                env={**os.environ, "CODEX_HOME": codex_home},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
            )
            listed = json.loads(done.stdout).get("models") if done.returncode == 0 else None
            if isinstance(listed, list):
                models = listed
        except (OSError, subprocess.SubprocessError, ValueError, AttributeError) as exc:
            _LOGGER.info("Codex model catalog unavailable: %s", exc)
        _CODEX_CATALOGS[codex_path] = models
        return models


def _codex_single_agent_catalog(
    codex_path: str, codex_home: str, model: str, *, file_tools: bool = True
) -> Optional[dict]:
    models = _codex_catalog_models(codex_path, codex_home) if codex_path else None
    if not models:
        return None
    # Gateway routes prefix the model (``provider/model``); Codex matches the
    # catalog entry by its bare name.
    names = {str(model or ""), str(model or "").rsplit("/", 1)[-1]}
    if not any(isinstance(entry, dict) and entry.get("slug") in names for entry in models):
        return None
    overrides: dict[str, Any] = {"multi_agent_version": None}
    if not file_tools:
        # The catalog is the only switch for Codex's file-editing tool.
        overrides["apply_patch_tool_type"] = None
    # The catalog is shared across runs. Only filter the per-run copy.
    entries = []
    for entry in models:
        if not isinstance(entry, dict):
            entries.append(entry)
            continue
        model_entry = {**entry, **overrides}
        tools = entry.get("experimental_supported_tools")
        if isinstance(tools, list):
            model_entry["experimental_supported_tools"] = [
                name for name in tools if name != "send_message_to_user_async"
            ]
        entries.append(model_entry)
    return {"models": entries}


def _cleanup_isolated_codex_home(codex_home: str, home_base: str) -> bool:
    """Remove one isolated Codex home without ever deleting its parent or an outside path."""
    raw_target = str(codex_home or "").strip()
    raw_base = str(home_base or "").strip()
    if not raw_target or not raw_base:
        return False
    target = os.path.realpath(os.path.abspath(os.path.expanduser(raw_target)))
    base = os.path.realpath(os.path.abspath(os.path.expanduser(raw_base)))
    try:
        if target == base or os.path.commonpath([target, base]) != base:
            return False
    except ValueError:
        return False
    if not os.path.lexists(target):
        return True
    shutil.rmtree(target)
    return True


# Per-run codex process timeout, selected by the agent's sub_action so different roles
# (verifiers vs research administrators vs sub-researchers) get different wall-clock caps.
# CHACK_CODEX_EXEC_TIMEOUT_BY_SUBACTION is a JSON map {sub_action: seconds, "default": n};
# falls back to the global CHACK_CODEX_EXEC_TIMEOUT_SECONDS, then to the agent's own
# max_runtime_minutes (exported as CHACK_BUDGET_MAX_RUNTIME_SECONDS) plus a grace period,
# and only then to 900 for agents without a runtime budget.
CODEX_RUNTIME_GRACE_SECONDS = 300


def _runtime_budget_timeout(runtime_env: dict[str, str]) -> Optional[int]:
    raw = runtime_env.get(
        "CHACK_BUDGET_MAX_RUNTIME_SECONDS",
        os.environ.get("CHACK_BUDGET_MAX_RUNTIME_SECONDS", ""),
    )
    try:
        budget = float(raw or 0)
    except (TypeError, ValueError):
        return None
    if budget <= 0:
        return None
    return int(budget) + CODEX_RUNTIME_GRACE_SECONDS


def _resolve_codex_exec_timeout(
    sub_action: str,
    runtime_env: Optional[dict[str, str]] = None,
) -> int:
    runtime_env = runtime_env or {}
    explicit = runtime_env.get(
        "CHACK_CODEX_EXEC_TIMEOUT_SECONDS",
        os.environ.get("CHACK_CODEX_EXEC_TIMEOUT_SECONDS", ""),
    )
    if explicit:
        default = int(explicit)
    else:
        default = _runtime_budget_timeout(runtime_env) or 900
    raw = str(
        runtime_env.get(
            "CHACK_CODEX_EXEC_TIMEOUT_BY_SUBACTION",
            os.environ.get("CHACK_CODEX_EXEC_TIMEOUT_BY_SUBACTION", ""),
        )
        or ""
    ).strip()
    if raw:
        try:
            m = json.loads(raw)
            if isinstance(m, dict):
                v = m.get(str(sub_action or "").strip())
                if v is None:
                    v = m.get("default")
                if v is not None:
                    return max(1, int(v))
        except Exception:
            pass
    return default


def _codex_silence_limit_seconds(
    sub_action: str,
    *,
    saw_output: bool,
    long_tool: bool,
    runtime_env: Optional[dict[str, str]] = None,
) -> int:
    """Bound idle Codex research without shortening live browser jobs.

    The hard process timeout alone is too broad for an ordinary search worker:
    FactChecker permits up to 100 minutes for slow XHigh browser calls. Give
    websearch its own active-tool silence cap while preserving that allowance.
    Zero means no silence watchdog (e.g. a verifier waiting on a research queue).
    """
    env = runtime_env or {}
    role = str(sub_action or "").strip()
    if role == "researcher_administrator":
        if long_tool:
            key, fallback = "CHACK_RESEARCH_ADMIN_LONG_TOOL_SILENCE_SECONDS", 900
        else:
            key, fallback = "CHACK_RESEARCH_ADMIN_SILENCE_SECONDS", 300
    elif role in {"webresearcher", "scientific", "social", "business", "product",
                  "travel", "legal", "religious", "cli", "subchack"}:
        if long_tool and role == "webresearcher":
            key, fallback = "CHACK_WEBSEARCHER_LONG_TOOL_SILENCE_SECONDS", 900
        elif long_tool:
            key, fallback = "CHACK_RESEARCHER_LONG_TOOL_SILENCE_SECONDS", 900
        else:
            key, fallback = "CHACK_RESEARCHER_SILENCE_SECONDS", 300
    else:
        return 0
    if not saw_output:
        key, fallback = "CHACK_CODEX_STARTUP_SILENCE_SECONDS", 180
    try:
        return max(1, int(env.get(key, os.environ.get(key, str(fallback))) or fallback))
    except (TypeError, ValueError):
        return fallback


def _active_async_child_artifact_mtime(master_dir: str) -> tuple[bool, float]:
    """Observe active children without mistaking a ledger poll for progress.

    MCP researchers run in a separate process, so the Codex event stream can be
    silent while their artifact manifest grows. Only the current run's async
    ledger and its running children's manifests may extend the administrator's
    silence window. A dead/completed child or a rewritten ledger is not work.
    """
    root = str(master_dir or "").strip()
    if not root:
        return False, 0.0
    active = False
    latest_mtime = 0.0
    for path in glob.iglob(os.path.join(root, "researcher_jobs", "*.json")):
        try:
            if os.path.getsize(path) > 1024 * 1024:
                continue
            with open(path, encoding="utf-8") as handle:
                job = json.load(handle)
            if not isinstance(job, dict) or job.get("kind") != "async":
                continue
            for task in job.get("tasks") or []:
                if not isinstance(task, dict) or not task.get("execution_active"):
                    continue
                if task.get("status") not in {"running", "queued"}:
                    continue
                active = True
                researcher = str(task.get("researcher") or "")
                if not re.fullmatch(r"[a-z][a-z_]*", researcher):
                    continue
                manifest = os.path.join(root, researcher, "_artifact_manifest.jsonl")
                try:
                    latest_mtime = max(latest_mtime, os.path.getmtime(manifest))
                except OSError:
                    continue
        except (OSError, ValueError, TypeError):
            # The MCP process atomically replaces ledgers; retry next tick.
            continue
    return active, latest_mtime


def _resolve_codex_direct_cache_timeout(
    sub_action: str,
    runtime_env: Optional[dict[str, str]] = None,
) -> int:
    """Return the direct HTTP read timeout without shortening CLI fallback time."""
    runtime_env = runtime_env or {}
    direct_timeout = runtime_env.get(
        "CHACK_CODEX_DIRECT_CACHE_TIMEOUT_SECONDS",
        os.environ.get("CHACK_CODEX_DIRECT_CACHE_TIMEOUT_SECONDS", ""),
    )
    if str(direct_timeout or "").strip():
        try:
            return max(1, int(direct_timeout))
        except (TypeError, ValueError):
            pass
    return _resolve_codex_exec_timeout(sub_action, runtime_env)


# Optional host-process callback invoked whenever a codex process times out, so the
# host application can alert its operator. Called with a dict describing the
# timed-out agent. Runs in the same process/thread that monitors the codex subprocess.
_CODEX_TIMEOUT_HOOK = None


def set_codex_timeout_hook(fn) -> None:
    """Register a callback fired on every codex process timeout. fn receives a dict:
    {sub_action, model, provider, session_id, timeout_seconds}. Errors are swallowed."""
    global _CODEX_TIMEOUT_HOOK
    _CODEX_TIMEOUT_HOOK = fn


def _notify_codex_timeout(info: dict) -> None:
    hook = _CODEX_TIMEOUT_HOOK
    if hook is None:
        return
    try:
        hook(info)
    except Exception:
        pass


def _descendant_pids(pid: int) -> list[int]:
    found: list[int] = []
    stack = [int(pid)]
    while stack:
        current = stack.pop()
        try:
            proc = subprocess.run(
                ["pgrep", "-P", str(current)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except Exception:
            continue
        children = []
        for raw in str(proc.stdout or "").splitlines():
            try:
                child = int(raw.strip())
            except Exception:
                continue
            children.append(child)
        found.extend(children)
        stack.extend(children)
    return found


def _pid_is_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "posix" and os.path.isdir("/proc"):
        try:
            with open(f"/proc/{pid}/stat", encoding="ascii") as handle:
                state = handle.read().rsplit(") ", 1)[1][0]
            return state not in {"Z", "X"}
        except FileNotFoundError:
            return False
        except (OSError, IndexError):
            pass
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except (OSError, ValueError):
        return True  # unknown: never claim verified cancellation


def _terminate_process_tree(process: subprocess.Popen[Any]) -> None:
    stdout = getattr(process, "stdout", None)
    if stdout is not None:
        _discard_pipe_reader(stdout)
    if os.name == "nt":  # pragma: no cover - exercised on Windows
        try:
            subprocess.run(
                ["taskkill", "/PID", str(int(process.pid)), "/T", "/F"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            try:
                process.kill()
            except Exception:
                pass
        return
    pids = list(reversed(_descendant_pids(int(process.pid)))) + [int(process.pid)]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in pids:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                continue
            except Exception:
                try:
                    if pid == process.pid:
                        process.kill()
                except Exception:
                    pass
        time.sleep(1 if sig == signal.SIGTERM else 0)
        if sig == signal.SIGKILL:
            # SIGKILL is asynchronous. Wait briefly before reconciling the
            # durable ledger or the child can still appear alive at readback.
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline and any(_pid_is_running(pid) for pid in pids):
                time.sleep(0.05)
        # The root may exit on SIGTERM while an isolated researcher ignores
        # it. Escalate until every captured descendant is stopped, not merely
        # until the Codex CLI process exits.
        if not any(_pid_is_running(pid) for pid in pids):
            break


def _reconcile_aborted_admin_children(master_dir: str, reason: str) -> int:
    """Fail closed only for researchers whose process was actually stopped."""
    root = str(master_dir or "").strip()
    if not root:
        return 0
    cancelled = 0
    for path in glob.iglob(os.path.join(root, "researcher_jobs", "*.json")):
        try:
            if os.path.getsize(path) > 1024 * 1024:
                continue
            with open(path, encoding="utf-8") as handle:
                ledger = json.load(handle)
            if not isinstance(ledger, dict) or ledger.get("kind") != "async":
                continue
            tasks = ledger.get("tasks")
            if not isinstance(tasks, list):
                continue
            changes = 0
            for task in tasks:
                if not isinstance(task, dict) or task.get("status") not in {"queued", "running"}:
                    continue
                pid = int(task.get("process_pid") or 0)
                if pid > 0 and _pid_is_running(pid):
                    continue
                if pid <= 0 and (task.get("execution_active") or task.get("status") == "running"):
                    continue  # cannot prove a launched worker is stopped
                task.update({
                    "status": "cancelled",
                    "execution_active": False,
                    "finished_at": time.time(),
                    "failure_reason": str(reason)[:500],
                    "latest_action": "administrator_aborted; child stopped",
                    "process_alive_after": False,
                })
                changes += 1
            if not changes:
                continue
            ledger["complete"] = bool(tasks) and all(
                isinstance(task, dict) and task.get("status") in
                {"done", "error", "cancelled", "deadline_exceeded"}
                for task in tasks
            )
            ledger["updated_at"] = time.time()
            temporary = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
            try:
                with open(temporary, "w", encoding="utf-8") as handle:
                    json.dump(ledger, handle, separators=(",", ":"), ensure_ascii=False)
                os.replace(temporary, path)
                cancelled += changes
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        except (OSError, ValueError, TypeError):
            # Leave an unreadable ledger nonterminal; never invent success.
            continue
    return cancelled


def _log_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _preview_text(value: Any, *, max_chars: int = 2000) -> str:
    text = str(value or "").strip()
    limit = max(1, int(max_chars))
    if len(text) <= limit:
        return text
    # Codex emits a JSON event stream. Startup/context events are at the
    # beginning, while the provider's actionable terminal error is normally
    # at the end. Preserve both so failure telemetry remains classifiable.
    marker = "...[truncated middle]..."
    if limit <= len(marker) + 2:
        return text[-limit:]
    available = limit - len(marker)
    head_chars = available // 2
    tail_chars = available - head_chars
    return text[:head_chars] + marker + text[-tail_chars:]


# Node prints these runtime notices on stderr before Codex does anything; they
# never explain why a run failed, so they are left out of the failure cause.
_NODE_NOTICE = re.compile(r"^\(node:\d+\) (\[[^\]]*\] )?\w*Warning\b|^\(Use `node --trace-")


def _plain_output_line(line: str) -> bool:
    """True for a line of Codex output that is neither a JSON event nor a Node notice: what the CLI printed on
    stderr (``ERROR codex_core::...``, ``Error: thread/start failed ...``)."""
    text = line.strip()
    return bool(text) and not text.startswith("{") and not _NODE_NOTICE.match(text)


def _failure_cause(error_messages: list[str], plain_lines: list[str], *, max_chars: int = 600) -> str:
    """One line naming why a Codex run failed: the provider's error events first, then the CLI's own stderr lines,
    each once. Empty when Codex printed neither."""
    seen: list[str] = []
    for message in [*error_messages, *plain_lines]:
        text = " ".join(str(message or "").split())
        if text and text not in seen:
            seen.append(text)
    return _preview_text(" | ".join(seen), max_chars=max_chars)


def _single_line(text: str) -> str:
    """Log text on one line: CloudWatch splits a message at each newline into separate events, so an alert on the
    ``ERROR`` line would otherwise see only its first line."""
    return str(text or "").replace("\r", "").replace("\n", "\\n")


class _BackgroundLineReader:
    """Read a subprocess text pipe without blocking the caller.

    Windows selectors only support sockets, not anonymous subprocess pipes.
    A daemon reader thread gives the deadline loop the same bounded wait while
    preserving any lines already buffered by ``TextIOWrapper``.
    """

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._lines: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._thread = threading.Thread(target=self._read_lines, daemon=True)
        self._thread.start()

    def _read_lines(self) -> None:
        try:
            while True:
                line = self._stream.readline()
                self._lines.put(("line", line))
                if line == "":
                    return
        except BaseException as exc:
            self._lines.put(("error", exc))

    def readline(self, wait_seconds: float) -> Optional[str]:
        try:
            kind, value = self._lines.get(
                timeout=max(0.0, float(wait_seconds)),
            )
        except queue.Empty:
            return None
        if kind == "error":
            raise value
        return str(value)


class _CodexOutputSpool:
    """Tail a child-owned regular file without changing its write offset.

    Codex can emit one JSON event larger than a pipe. A regular file gives its
    stdout a blocking destination even if the CLI makes that descriptor
    nonblocking; pread leaves the child's shared file offset untouched.
    """

    def __init__(self, file: Any, process: subprocess.Popen[Any]) -> None:
        self._file = file
        self._process = process
        self._offset = 0
        self._pending = bytearray()

    def readline(self) -> str:
        while True:
            newline = self._pending.find(b"\n")
            if newline >= 0:
                line = bytes(self._pending[:newline + 1])
                del self._pending[:newline + 1]
                return line.decode("utf-8", errors="replace")
            chunk = os.pread(self._file.fileno(), 65536, self._offset)
            if chunk:
                self._offset += len(chunk)
                self._pending.extend(chunk)
                continue
            if self._process.poll() is not None:
                if self._pending:
                    line = bytes(self._pending)
                    self._pending.clear()
                    return line.decode("utf-8", errors="replace")
                self._file.close()
                return ""
            time.sleep(0.02)


_PIPE_READERS: dict[int, tuple[Any, _BackgroundLineReader]] = {}
_PIPE_READERS_LOCK = threading.Lock()


def _discard_pipe_reader(stream: Any) -> None:
    with _PIPE_READERS_LOCK:
        entry = _PIPE_READERS.get(id(stream))
        if entry is not None and entry[0] is stream:
            _PIPE_READERS.pop(id(stream), None)


def _uses_windows_pipe_reader() -> bool:
    # Also governs Windows-specific Codex prompt/config placement.
    return os.name == "nt"


def _readline_when_ready(stream: Any, wait_seconds: float) -> Optional[str]:
    """Read a complete line without blocking the caller's deadline loop.

    POSIX selectors report available bytes, not a complete line, and a text
    wrapper can prefetch multiple lines before the next select. A single daemon
    reader per pipe handles both cases on every platform without losing events.
    """
    stream_id = id(stream)
    with _PIPE_READERS_LOCK:
        entry = _PIPE_READERS.get(stream_id)
        if entry is None or entry[0] is not stream:
            entry = (stream, _BackgroundLineReader(stream))
            _PIPE_READERS[stream_id] = entry
    try:
        line = entry[1].readline(wait_seconds)
    except BaseException:
        _discard_pipe_reader(stream)
        raise
    if line == "":
        _discard_pipe_reader(stream)
    return line


# Linux rejects any single argv/env string longer than MAX_ARG_STRLEN
# (32 pages = 131072 bytes, terminating NUL included) with E2BIG.
_MAX_ARGUMENT_BYTES = 131072 - 1


def _developer_instructions_argument(prompt: str) -> str:
    # json.dumps emits a TOML-compatible quoted string while safely preserving
    # newlines and quotes in large context blocks.
    return "developer_instructions=" + json.dumps(prompt, ensure_ascii=False)


def _fits_in_argument(prompt: str) -> bool:
    return len(_developer_instructions_argument(prompt).encode("utf-8")) <= _MAX_ARGUMENT_BYTES


def _resolve_codex_exec_cwd(runtime_env: Optional[dict[str, str]] = None) -> str:
    runtime_env = runtime_env or {}
    candidate = str(
        runtime_env.get("CHACK_EXEC_CWD", os.environ.get("CHACK_EXEC_CWD", "")) or ""
    ).strip()
    if candidate:
        return candidate
    return os.getcwd()


_ROLLOUT_USAGE_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "output_tokens",
)


class _RolloutUsageTailer:
    """Report token usage while a Codex turn is still running.

    `codex exec --json` carries usage only on `turn.completed`, and one exec
    invocation is one turn however many model rounds it takes. So a 45-minute
    turn looks free for 45 minutes: the cost half of the budget advisory can
    never fire, `check_budget_status` answers $0.00, and the live spend ceiling
    is unenforceable until the turn it was meant to bound has already ended.

    Codex does append a `token_count` event carrying cumulative usage to its
    rollout file after every model round, so that is what this follows. Only
    the growth since the last report is handed to `report_live_usage`, and the
    caller settles the difference against the authoritative `turn.completed`
    totals, so the accounting is exact even if the tail missed rounds.

    Everything here fails soft: if the rollout cannot be found, read, or parsed,
    the run behaves exactly as it did before and usage lands once, at the end.
    """

    _ATTACH_TIMEOUT_SECONDS = 120.0
    # `poll` runs once per line of Codex output, and locating the rollout means
    # a recursive glob of the sessions tree. Codex normally has the file open by
    # the time the thread is announced, so this only bounds the case where it
    # never appears: a retry per output line for two minutes would spend real
    # CPU searching for a file that is not there.
    _LOCATE_RETRY_SECONDS = 0.5

    def __init__(self, codex_home: str, model_name: str) -> None:
        home = str(codex_home or "").strip()
        self._sessions_dir = os.path.join(home, "sessions") if home else ""
        self._model_name = str(model_name or "")
        self._thread_id = ""
        self._path: Optional[str] = None
        self._offset = 0
        self._partial = ""
        self._baseline: dict[str, int] = {}
        self._reported = {field: 0 for field in _ROLLOUT_USAGE_FIELDS}
        self._give_up_after = 0.0
        self._next_locate_at = 0.0
        self._disabled = not self._sessions_dir

    def attach(self, thread_id: str) -> None:
        """Start following the rollout of `thread_id` from its current end."""
        identifier = str(thread_id or "").strip()
        if self._disabled or not identifier or identifier == self._thread_id:
            return
        self._thread_id = identifier
        self._path = None
        self._offset = 0
        self._partial = ""
        self._baseline = {}
        self._give_up_after = time.monotonic() + self._ATTACH_TIMEOUT_SECONDS
        self._next_locate_at = 0.0
        # Snapshot the baseline now rather than on the first poll: a round that
        # completed in between would otherwise be read as pre-existing usage and
        # never reported. Codex usually has the rollout open by `thread.started`;
        # when it does not, the retry in `poll` picks it up.
        try:
            self._locate()
        except Exception:
            self._disabled = True

    def poll(self) -> None:
        """Report whatever rounds have completed since the last call.

        Raises only `LiveCostLimitExceeded`, which is the live spend ceiling
        firing and must reach the caller so it can stop the Codex process.
        """
        if self._disabled or not self._thread_id:
            return
        try:
            if self._path is None:
                now = time.monotonic()
                if now < self._next_locate_at:
                    return
                self._next_locate_at = now + self._LOCATE_RETRY_SECONDS
                if not self._locate():
                    return
            totals = self._read_new_totals()
        except LiveCostLimitExceeded:
            raise
        except Exception:
            # A rollout we cannot follow is not worth failing a run over.
            self._disabled = True
            return
        if not totals:
            return
        deltas = {
            field: max(
                0,
                int(totals.get(field, 0) or 0)
                - self._baseline.get(field, 0)
                - self._reported[field],
            )
            for field in _ROLLOUT_USAGE_FIELDS
        }
        if not any(deltas.values()):
            return
        for field, value in deltas.items():
            self._reported[field] += value
        report_live_usage(
            self._model_name,
            prompt_tokens=deltas["input_tokens"],
            completion_tokens=deltas["output_tokens"],
            cached_prompt_tokens=deltas["cached_input_tokens"],
            cache_write_tokens=deltas["cache_write_input_tokens"],
        )

    def settle(self, turn_usage: dict[str, Any]) -> dict[str, int]:
        """Return the part of the turn's real totals not yet reported.

        Recording the settlement matters: the rollout keeps its own copy of
        these tokens, so a later poll would otherwise count them a second time.
        The tail is done once the turn has reported its own totals.
        """
        details = turn_usage.get("input_tokens_details")
        details = details if isinstance(details, dict) else {}
        actual = {
            "input_tokens": int(turn_usage.get("input_tokens", 0) or 0),
            "cached_input_tokens": int(details.get("cached_tokens", 0) or 0),
            "cache_write_input_tokens": int(details.get("cache_write_tokens", 0) or 0),
            "output_tokens": int(turn_usage.get("output_tokens", 0) or 0),
        }
        remaining = {
            field: max(0, actual[field] - self._reported[field])
            for field in _ROLLOUT_USAGE_FIELDS
        }
        for field, value in remaining.items():
            self._reported[field] += value
        self._disabled = True
        return remaining

    def _locate(self) -> bool:
        if time.monotonic() > self._give_up_after:
            self._disabled = True
            return False
        matches = glob.glob(
            os.path.join(self._sessions_dir, "**", f"*{self._thread_id}.jsonl"),
            recursive=True,
        )
        if not matches:
            # Codex creates the rollout moments after it announces the thread.
            return False
        path = max(matches, key=os.path.getmtime)
        # A resumed thread appends to the rollout the previous invocations
        # already wrote, and their tokens are counted in `estimated_cost_spent`
        # by now. Anything already on disk is the baseline, not new spend.
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            existing = handle.read()
            self._offset = handle.tell()
        totals = self._last_totals(existing.splitlines())
        self._baseline = totals or {field: 0 for field in _ROLLOUT_USAGE_FIELDS}
        self._path = path
        return True

    def _read_new_totals(self) -> dict[str, int]:
        assert self._path is not None
        if os.path.getsize(self._path) <= self._offset:
            return {}
        with open(self._path, "r", encoding="utf-8", errors="replace") as handle:
            handle.seek(self._offset)
            chunk = handle.read()
            self._offset = handle.tell()
        text = self._partial + chunk
        lines = text.split("\n")
        # The tail of a file being appended to is usually half a line.
        self._partial = lines.pop() if lines else ""
        return self._last_totals(lines)

    @staticmethod
    def _last_totals(lines: list[str]) -> dict[str, int]:
        latest: dict[str, int] = {}
        for line in lines:
            stripped = line.strip()
            if not stripped or "token_count" not in stripped:
                continue
            try:
                event = json.loads(stripped)
            except (TypeError, ValueError):
                continue
            payload = event.get("payload")
            payload = payload if isinstance(payload, dict) else {}
            if str(payload.get("type", "") or "") != "token_count":
                continue
            info = payload.get("info")
            info = info if isinstance(info, dict) else {}
            usage = info.get("total_token_usage")
            if not isinstance(usage, dict):
                continue
            latest = {
                field: max(0, int(usage.get(field, 0) or 0))
                for field in _ROLLOUT_USAGE_FIELDS
            }
        return latest


@dataclass
class ToolAction:
    tool: str
    tool_input: Any


@dataclass
class _RawResult:
    raw_responses: list[Any]
    time_to_first_token_seconds: float | None = None
    time_to_first_token_source: str = "unavailable"


@dataclass
class CodexExecutor:
    _conversation: list[dict[str, Any]]
    _memory_limit: int
    _memory_reset_to: int
    _base_system_prompt: str
    _model_name: str
    _max_turns: int
    _codex_path: str
    _openai_api_key: str
    _fallback_openai_api_key: str
    _codex_access_token: str
    _use_codex_access_token: bool
    _use_existing_codex_auth_file: bool
    _existing_codex_auth_file: str
    _tools_config_json: str
    _allowed_tools_json: str
    _serialized_tools_override_b64: str
    _serialized_tools_append_b64: str
    _model_provider: str
    _default_model: str
    _social_network_model: str
    _scientific_model: str
    _websearcher_model: str
    _business_model: str
    _product_model: str
    _legal_model: str
    _data_statistics_model: str
    _news_media_model: str
    _knowledge_graph_model: str
    _religious_model: str
    _cli_model: str
    _subchack_model: str
    _social_network_max_turns: int
    _scientific_max_turns: int
    _websearcher_max_turns: int
    _business_max_turns: int
    _product_max_turns: int
    _legal_max_turns: int
    _data_statistics_max_turns: int
    _news_media_max_turns: int
    _knowledge_graph_max_turns: int
    _religious_max_turns: int
    _cli_max_turns: int
    _subchack_max_turns: int
    _self_critique_enabled: bool
    _self_critique_rounds: int
    _min_tools_used: int
    _max_tools_used: int
    _require_task_steps_manager_init_first: bool
    _output_schema_json: str
    _native_task_planning_backend: str = ""
    _require_native_plan_first: bool = False
    _output_schema_strict: bool = True
    _max_context_tokens: int = 0
    _compaction_threshold_ratio: float = 0.50
    _uses_gateway_route: bool = False
    # Codex model provider block and environment for a gateway route; empty
    # when Codex talks to OpenAI directly.
    _gateway_provider_toml: str = ""
    _gateway_env_json: str = ""
    _output_schema_path: Optional[str] = None
    _thread_id: Optional[str] = None
    _codex_home: Optional[str] = None
    _disable_native_shell: bool = False
    _disable_native_file_tools: bool = False
    _disable_native_web_search: bool = False
    # Exa's hosted MCP server, for runs whose Codex web search cannot run.
    _fallback_web_mcp_url: str = ""
    _researcher_administrator_model: str = ""
    _sub_action: str = ""
    _researcher_administrator_max_turns: int = 100
    _thinking_effort: str = "high"
    _prompt_only_next_invocation: bool = False
    _travel_model: str = ""
    _travel_max_turns: int = 50
    _runtime_env_json: str = "{}"
    _serialized_tools_override_names_json: str = ""
    _serialized_tools_append_names_json: str = ""
    # Argument names of the run's tools, to tell a tool call written as text.
    _tool_argument_shapes_json: str = "{}"
    _cacheable_developer_prompt: str = ""
    _prompt_cache_prefix_key: str = ""
    # Daybreak program enabled for the current launch ("" = off). Resolved per
    # launch from a cached account-capability probe; see codex_daybreak.
    _daybreak_program: str = ""
    _daybreak_fingerprint: str = ""

    def _runtime_env(self) -> dict[str, str]:
        try:
            value = json.loads(self._runtime_env_json or "{}")
        except (TypeError, ValueError):
            return {}
        if not isinstance(value, dict):
            return {}
        return {str(key): str(item) for key, item in value.items() if item is not None}

    def _runtime_env_value(self, name: str, default: str = "") -> str:
        runtime_env = self._runtime_env()
        return str(runtime_env.get(name, os.environ.get(name, default)) or default)

    def _has_configured_tools(self) -> bool:
        try:
            names = json.loads(self._allowed_tools_json or "[]")
        except (TypeError, json.JSONDecodeError):
            return True
        return bool(names) if isinstance(names, list) else True

    def suppress_system_prompt_for_next_invocation(self) -> None:
        self._prompt_only_next_invocation = True

    def _disabled_native_tool_args(self) -> list[str]:
        args: list[str] = []
        if self._disable_native_shell:
            args.extend(
                [
                    "--disable",
                    "shell_tool",
                    "--disable",
                    "unified_exec",
                ]
            )
        if self._disable_native_file_tools:
            args.extend(["--disable", "view_image"])
        if self._disable_native_web_search:
            args.extend(
                [
                    "-c",
                    'web_search="disabled"',
                ]
            )
        return args

    def _daybreak_args(self) -> list[str]:
        if not self._daybreak_program:
            return []
        return codex_daybreak.daybreak_cli_args()

    def invoke(self, payload: dict[str, Any], context: Any = None) -> dict[str, Any]:
        del context
        user_input = str(payload.get("input", "") or "")
        prompt = self._compose_prompt(user_input)
        output, steps, raw_result = self._run_codex(prompt)
        if not output.startswith("ERROR:"):
            output = self._reject_non_answer(output)

        if user_input:
            self._conversation.append({"role": "user", "content": user_input})
        if output:
            self._conversation.append({"role": "assistant", "content": output})
        if self._memory_limit and len(self._conversation) > self._memory_limit:
            reset_to = self._memory_reset_to or self._memory_limit
            if reset_to > self._memory_limit:
                reset_to = self._memory_limit
            if reset_to < 1:
                reset_to = 1
            self._conversation = self._conversation[-reset_to:]

        return {
            "output": output,
            "intermediate_steps": steps,
            "raw_result": raw_result,
        }

    def _final_output(self, messages: list[str]) -> str:
        """The run's answer from the agent messages it sent.

        With an output schema each message is a complete schema object, so the
        last one is the answer; joining them would put an interim message
        (e.g. a "pending" placeholder) in front of it.
        """
        messages = [message.strip() for message in messages if message and message.strip()]
        if self._output_schema_json:
            return messages[-1] if messages else ""
        return "\n".join(messages)

    def _reject_non_answer(self, output: str) -> str:
        """``output``, or an error when the model's final message is not an answer."""
        kind, detail = final_answer_problem(
            output,
            output_schema_json=self._output_schema_json,
            output_schema_strict=self._output_schema_strict,
            tools=json.loads(self._tool_argument_shapes_json or "{}"),
        )
        if not kind:
            return output
        self._log_codex_failure(
            "codex_final_message_not_an_answer",
            command=[],
            cwd="",
            details=detail,
            return_code=0,
        )
        if kind == TOOL_CALL_AS_TEXT:
            return f"ERROR: Codex model wrote a tool call as text instead of calling the tool: {detail}"
        return f"ERROR: Codex model returned a placeholder instead of an answer: {detail}"

    async def aget_memory_messages(self) -> list[Any]:
        return list(self._conversation)

    def compact_for_resume(
        self, focus_instructions: str = ""
    ) -> ResumeCompactionResult:
        result = ResumeCompactionResult(
            backend="codex",
            method="thread/compact/start",
        )
        if not self._thread_id:
            return result
        result.attempted = True
        started_at = time.monotonic()
        try:
            result.raw_responses = self._compact_codex_thread(
                focus_instructions
            )
            result.succeeded = True
        except Exception as exc:
            result.error = f"{type(exc).__name__}: {exc}"
        result.duration_seconds = max(0.0, time.monotonic() - started_at)
        return result

    def _compact_codex_thread(
        self, focus_instructions: str
    ) -> list[Any]:
        self._ensure_codex_home_and_config()
        self._resolve_daybreak()
        try:
            return self._compact_codex_thread_once(focus_instructions)
        except Exception as exc:
            if not self._disable_daybreak_after_rejection(str(exc)):
                raise
            return self._compact_codex_thread_once(focus_instructions)

    def _compact_codex_thread_once(
        self, focus_instructions: str
    ) -> list[Any]:
        command = [self._codex_path, "app-server", *self._daybreak_args(), "--stdio"]
        env = self._build_env()
        self._write_codex_explicit_mcp_env(env)
        exec_cwd = _resolve_codex_exec_cwd(self._runtime_env())
        self._pin_codex_workdir_untrusted(exec_cwd)
        timeout_seconds = max(
            30,
            int(
                self._runtime_env_value(
                    "CHACK_CODEX_COMPACTION_TIMEOUT_SECONDS",
                    "300",
                )
                or "300"
            ),
        )
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=model_cli_environment(env),
            cwd=exec_cwd or None,
            start_new_session=True,
        )
        prefer_oom_kill(process.pid)
        cancel_registration = register_process(process, _terminate_process_tree)
        deadline = time.monotonic() + timeout_seconds
        compaction_usage: dict[str, Any] = {}
        if process.stdout is None or process.stdin is None:
            _terminate_process_tree(process)
            unregister_process(cancel_registration)
            raise RuntimeError("Codex app-server did not expose stdio pipes")
        def _send(message: dict[str, Any]) -> None:
            if process.stdin is None:
                raise RuntimeError("Codex app-server stdin closed unexpectedly")
            process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
            process.stdin.flush()

        def _wait_for(
            predicate,
            *,
            description: str,
        ) -> dict[str, Any]:
            while time.monotonic() < deadline:
                if cancellation_requested():
                    raise RuntimeError("Codex compaction cancelled")
                if process.poll() is not None:
                    stderr = (
                        process.stderr.read()
                        if process.stderr is not None
                        else ""
                    )
                    raise RuntimeError(
                        f"Codex app-server exited while waiting for {description}: "
                        f"{str(stderr or '').strip()[-1000:]}"
                    )
                remaining = max(0.0, deadline - time.monotonic())
                line = _readline_when_ready(
                    process.stdout,
                    min(1.0, remaining),
                )
                if line is None:
                    continue
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(message, dict):
                    continue
                if (
                    str(message.get("method") or "")
                    == "thread/tokenUsage/updated"
                ):
                    params = (
                        message.get("params")
                        if isinstance(message.get("params"), dict)
                        else {}
                    )
                    token_usage = (
                        params.get("tokenUsage")
                        if isinstance(params.get("tokenUsage"), dict)
                        else {}
                    )
                    last = (
                        token_usage.get("last")
                        if isinstance(token_usage.get("last"), dict)
                        else {}
                    )
                    if last:
                        compaction_usage.clear()
                        compaction_usage.update(
                            {
                                "input_tokens": int(
                                    last.get("inputTokens", 0) or 0
                                ),
                                "output_tokens": int(
                                    last.get("outputTokens", 0) or 0
                                ),
                                "input_tokens_details": {
                                    "cached_tokens": int(
                                        last.get(
                                            "cachedInputTokens",
                                            0,
                                        )
                                        or 0
                                    ),
                                    "cache_write_tokens": 0,
                                },
                            }
                        )
                if "error" in message and "id" in message:
                    error = message.get("error")
                    if isinstance(error, dict):
                        error = error.get("message") or error
                    raise RuntimeError(
                        f"Codex app-server request failed: {error}"
                    )
                if predicate(message):
                    return message
            raise TimeoutError(
                f"Codex app-server timed out waiting for {description}"
            )

        try:
            _send(
                {
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "clientInfo": {
                            "name": "chack-agent",
                            "title": "Chack pre-resume compactor",
                            "version": "1",
                        },
                        "capabilities": {"experimentalApi": True},
                    },
                }
            )
            _wait_for(
                lambda message: message.get("id") == 1
                and "result" in message,
                description="initialize response",
            )
            _send({"method": "initialized"})
            compact_prompt = (
                "Create a detailed continuation summary of this conversation. "
                "The summary will replace the prior turns and must let the next "
                "agent continue without rereading them."
            )
            if str(focus_instructions or "").strip():
                compact_prompt += "\n\n" + focus_instructions.strip()
            _send(
                {
                    "id": 2,
                    "method": "thread/resume",
                    "params": {
                        "threadId": self._thread_id,
                        "model": self._model_name,
                        "config": {"compact_prompt": compact_prompt},
                    },
                }
            )
            _wait_for(
                lambda message: message.get("id") == 2
                and "result" in message,
                description="thread resume response",
            )
            _send(
                {
                    "id": 3,
                    "method": "thread/compact/start",
                    "params": {"threadId": self._thread_id},
                }
            )
            _wait_for(
                lambda message: message.get("id") == 3
                and "result" in message,
                description="compaction start response",
            )

            def _is_compaction_complete(message: dict[str, Any]) -> bool:
                method = str(message.get("method") or "")
                params = (
                    message.get("params")
                    if isinstance(message.get("params"), dict)
                    else {}
                )
                item = (
                    params.get("item")
                    if isinstance(params.get("item"), dict)
                    else {}
                )
                item_type = str(item.get("type") or "")
                return (
                    method == "item/completed"
                    and item_type == "contextCompaction"
                ) or method == "thread/compacted"

            _wait_for(
                _is_compaction_complete,
                description="compaction completion",
            )
            if compaction_usage:
                report_live_usage(
                    self._model_name,
                    prompt_tokens=int(
                        compaction_usage.get("input_tokens", 0) or 0
                    ),
                    completion_tokens=int(
                        compaction_usage.get("output_tokens", 0) or 0
                    ),
                    cached_prompt_tokens=int(
                        compaction_usage.get(
                            "input_tokens_details",
                            {},
                        ).get("cached_tokens", 0)
                        or 0
                    ),
                    cache_write_tokens=0,
                )
                return [{"usage": dict(compaction_usage)}]
            return []
        finally:
            try:
                process.stdin.close()
            except Exception:
                pass
            _terminate_process_tree(process)
            unregister_process(cancel_registration)

    def _compose_prompt(self, user_input: str) -> str:
        if self._prompt_only_next_invocation:
            self._prompt_only_next_invocation = False
            self._cacheable_developer_prompt = ""
            self._prompt_cache_prefix_key = ""
            return str(user_input or "")
        base = str(self._base_system_prompt or "").strip()
        policy_lines: list[str] = []
        native_plan_line = native_planning_prompt(
            self._native_task_planning_backend,
            required_first=self._require_native_plan_first,
        )
        if native_plan_line:
            policy_lines.append(native_plan_line)
        if self._require_task_steps_manager_init_first:
            policy_lines.append(
                "- First, call task_steps_manager with action=init before any other tool call."
            )
        if self._min_tools_used > 0:
            policy_lines.append(
                f"- Use at least {self._min_tools_used} non-task tool calls before finalizing to ensure you gather enough information and context for your task."
            )
        if self._max_tools_used > 0:
            policy_lines.append(
                f"- To complete your task you must not exceed {self._max_tools_used} non-task tool calls."
            )
        policy_block = ""
        if policy_lines:
            policy_block = "\n\n### TOOL USAGE POLICY\n" + "\n".join(policy_lines)

        cache_parts = split_prompt_cache_breakpoint(user_input)
        if cache_parts.has_breakpoint and not cache_parts.dynamic_suffix.strip():
            # Everything the caller wrote sits above the boundary. Honouring it
            # would send an empty prompt on stdin, and `codex exec -` rejects that
            # outright ("No prompt provided via stdin"), so keep the complete task
            # in the user message. The shared system/developer baseline may still
            # use its independent cache boundary.
            user_input = cache_parts.stable_prefix
            cache_parts = split_prompt_cache_breakpoint(user_input)
        if cache_parts.has_breakpoint and not _fits_in_argument(
            "\n".join(part for part in (base, policy_block, cache_parts.stable_prefix) if part.strip())
        ):
            # The developer prefix travels as one `--config` argument, and Linux
            # refuses any single argument above MAX_ARG_STRLEN (128 KiB) with
            # E2BIG. Send the task's stable context on stdin instead.
            _LOGGER.info(
                "Codex developer prefix exceeds one command-line argument; sending task context on stdin"
            )
            user_input = cache_parts.prompt_without_marker
            cache_parts = split_prompt_cache_breakpoint(user_input)
        if cache_parts.has_breakpoint:
            developer_parts = [
                part
                for part in (base, policy_block, cache_parts.stable_prefix)
                if part.strip()
            ]
            self._cacheable_developer_prompt = "\n".join(developer_parts)
            self._prompt_cache_prefix_key = prompt_cache_key(
                self._cacheable_developer_prompt
            )
            _LOGGER.info(
                "Using cache-stable Codex developer prefix: chars=%d key=%s",
                len(self._cacheable_developer_prompt),
                self._prompt_cache_prefix_key,
            )
            return cache_parts.dynamic_suffix

        # Even prompts without an application-specific breakpoint have a
        # provider-stable layer: Chack's runtime/system instructions and tool
        # policy. Keep that layer in the developer message and send only the
        # changing request as user input. This makes every eligible fresh
        # Codex invocation cacheable while preserving the explicit marker for
        # callers that can additionally reuse large task-specific context.
        developer_parts = [
            part
            for part in (base, policy_block)
            if part.strip()
        ]
        self._cacheable_developer_prompt = "\n".join(developer_parts)
        if not _fits_in_argument(self._cacheable_developer_prompt):
            _LOGGER.info(
                "Codex system prefix exceeds one command-line argument; sending it on stdin"
            )
            user_input = "\n\n".join(
                part for part in (self._cacheable_developer_prompt, str(user_input or "")) if part.strip()
            )
            self._cacheable_developer_prompt = ""
        self._prompt_cache_prefix_key = (
            prompt_cache_key(self._cacheable_developer_prompt)
            if self._cacheable_developer_prompt
            else ""
        )
        if self._cacheable_developer_prompt:
            _LOGGER.info(
                "Using cache-stable Codex system prefix: chars=%d key=%s",
                len(self._cacheable_developer_prompt),
                self._prompt_cache_prefix_key,
            )
        return str(user_input or "")

    def _refresh_provider_credentials(self) -> None:
        if getattr(self, "_uses_gateway_route", False):
            # Gateway and OpenRouter runs authenticate with the gateway key;
            # a ChatGPT login from the hook must not replace it.
            return
        credentials = run_provider_pre_launch_hook("codex")
        if credentials.get("clear_access_token", "").lower() == "true":
            self._codex_access_token = ""
            self._openai_api_key = self._fallback_openai_api_key
            self._use_codex_access_token = False
            self._use_existing_codex_auth_file = False
            self._existing_codex_auth_file = ""
            self._thread_id = None
            self._remove_codex_auth_file()
            return
        access_token = str(credentials.get("access_token", "") or "").strip()
        if access_token and access_token != self._codex_access_token:
            self._codex_access_token = access_token
            self._openai_api_key = access_token
            self._use_codex_access_token = True
            self._use_existing_codex_auth_file = False
            self._existing_codex_auth_file = ""
            # A thread belongs to the account that created it and must never be
            # resumed after credential rotation.
            self._thread_id = None
            if self._codex_home:
                self._write_codex_auth(self._codex_home)

    def _daybreak_probe_env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if v is not None}
        env.update(self._runtime_env())
        if self._use_codex_access_token or self._use_existing_codex_auth_file:
            env.pop("OPENAI_API_KEY", None)
            env.pop("CODEX_API_KEY", None)
            env.pop("CODEX_ACCESS_TOKEN", None)
        elif self._openai_api_key:
            env["OPENAI_API_KEY"] = self._openai_api_key
            env["CODEX_API_KEY"] = self._openai_api_key
        return env

    def _resolve_daybreak(self) -> None:
        """Enable Daybreak for this launch unless the account cannot select it.

        The account's model catalog is probed once per credential identity,
        model and Codex version (cached on disk by hash, never the secret).
        Undecided probes enable it; a refused launch is retried without it.
        Every direct launch that ends up without Daybreak logs a warning.
        """
        self._daybreak_program = ""
        self._daybreak_fingerprint = ""
        if self._uses_gateway_route:
            return
        mode = codex_daybreak.daybreak_mode(
            self._runtime_env_value(codex_daybreak.DAYBREAK_MODE_ENV, "auto")
        )
        if mode == "off":
            return
        try:
            auth_mode, credential, account_id = self._direct_cache_credentials()
        except Exception as exc:
            _LOGGER.warning(
                "Codex Daybreak off for model=%s: credentials unreadable (%s)",
                self._model_name,
                type(exc).__name__,
            )
            return
        fingerprint = codex_daybreak.credential_fingerprint(
            auth_mode,
            credential,
            account_id,
        )
        auth_file = (
            os.path.join(self._codex_home, "auth.json") if self._codex_home else ""
        )
        try:
            program = codex_daybreak.resolve_program(
                codex_path=self._codex_path,
                model=self._model_name,
                fingerprint=fingerprint,
                env=self._daybreak_probe_env(),
                env_value=self._runtime_env_value,
                auth_file=auth_file,
                chatgpt_bearer=credential if auth_mode == "chatgpt" else "",
                chatgpt_account_id=account_id if auth_mode == "chatgpt" else "",
            )
        except Exception as exc:
            _LOGGER.warning(
                "Codex Daybreak off for model=%s: resolution failed (%s)",
                self._model_name,
                type(exc).__name__,
            )
            program = ""
        self._daybreak_fingerprint = fingerprint
        self._daybreak_program = program

    def _disable_daybreak_after_rejection(self, details: str) -> bool:
        """Turn Daybreak off and remember it when a run was refused because of it."""
        if not self._daybreak_program:
            return False
        if not codex_daybreak.looks_like_daybreak_rejection(details):
            return False
        _LOGGER.warning(
            "Codex refused Daybreak for model=%s; retrying without it and "
            "remembering this account as unavailable: %s",
            self._model_name,
            _preview_text(details, max_chars=300),
        )
        codex_daybreak.mark_unavailable(
            codex_path=self._codex_path,
            model=self._model_name,
            fingerprint=self._daybreak_fingerprint,
            reason=_preview_text(details, max_chars=300),
            env_value=self._runtime_env_value,
        )
        self._daybreak_program = ""
        return True

    def _run_codex(self, prompt: str) -> tuple[str, list[tuple[ToolAction, Any]], _RawResult]:
        self._refresh_provider_credentials()
        self._ensure_codex_home_and_config()
        self._resolve_daybreak()
        if self._should_use_direct_prompt_cache():
            try:
                max_attempts = max(
                    1,
                    min(
                        6,
                        int(
                            self._runtime_env_value(
                                "CHACK_CODEX_DIRECT_CACHE_MAX_ATTEMPTS",
                                "4",
                            )
                            or 4
                        ),
                    ),
                )
            except (TypeError, ValueError):
                max_attempts = 4
            direct_result: tuple[
                str,
                list[tuple[ToolAction, Any]],
                _RawResult,
            ] = ("", [], _RawResult(raw_responses=[]))
            for attempt in range(1, max_attempts + 1):
                direct_result = self._run_direct_cached_response(prompt)
                direct_error = str(direct_result[0] or "")
                if not direct_error.startswith(
                    "ERROR: Codex direct cached request"
                ):
                    return direct_result
                if (
                    self._disable_daybreak_after_rejection(direct_error)
                    and attempt < max_attempts
                ):
                    continue
                if (
                    attempt >= max_attempts
                    or not self._direct_cache_error_is_retryable(direct_error)
                ):
                    break
                retry_delay = self._direct_cache_retry_delay(attempt)
                _LOGGER.warning(
                    "Retrying transient direct cached Codex failure "
                    "(attempt=%d/%d delay=%.1fs): %s",
                    attempt,
                    max_attempts,
                    retry_delay,
                    _preview_text(direct_error, max_chars=500),
                )
                deadline = time.monotonic() + retry_delay
                while time.monotonic() < deadline:
                    if cancellation_requested():
                        break
                    time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
                if cancellation_requested():
                    break
            _LOGGER.warning(
                "Direct cached Codex transport failed; falling back to Codex CLI: %s",
                _preview_text(direct_result[0], max_chars=500),
            )
        return self._run_codex_once(prompt, allow_api_key_fallback=True)

    @staticmethod
    def _direct_cache_error_is_retryable(error_text: str) -> bool:
        normalized = str(error_text or "").lower()
        return any(
            marker in normalized
            for marker in (
                "currently overloaded",
                "overloaded",
                "temporarily unavailable",
                "try again later",
                "rate limit",
                "status=429",
                "status=500",
                "status=502",
                "status=503",
                "status=504",
                "timeout",
                "timed out",
                "connection error",
                "connection reset",
                "chunkedencodingerror",
                "response ended prematurely",
                "remote disconnected",
                "broken pipe",
            )
        )

    def _direct_cache_retry_delay(self, attempt: int) -> float:
        base_delays = (2.0, 5.0, 10.0, 20.0, 30.0)
        base = base_delays[min(max(1, attempt), len(base_delays)) - 1]
        key = str(self._prompt_cache_prefix_key or "0")
        try:
            offset = (max(1, attempt) - 1) * 2
            jitter = int((key[offset : offset + 2] or key[:2] or "0"), 16) % 5
        except ValueError:
            jitter = 0
        return base + float(jitter)

    def _should_use_direct_prompt_cache(self) -> bool:
        mode = self._runtime_env_value(
            "CHACK_CODEX_DIRECT_CACHE_TRANSPORT",
            "auto",
        ).strip().lower()
        if mode in {"0", "false", "no", "off", "disabled"}:
            return False
        if self._uses_gateway_route:
            return False
        if not openai_model_requires_explicit_prompt_cache(self._model_name):
            return False
        if not self._cacheable_developer_prompt or not self._prompt_cache_prefix_key:
            return False
        if self._has_configured_tools() or self._thread_id or self._conversation:
            return False
        # The direct request carries no tools, so a run that may search the
        # web (Codex's own search or the keyless fallback) goes through Codex.
        if not self._disable_native_web_search or self._fallback_web_mcp_url:
            return False
        try:
            self._direct_cache_credentials()
        except Exception:
            return False
        return True

    def _direct_cache_credentials(self) -> tuple[str, str, str]:
        """Return ``(auth_mode, bearer_token, account_id)`` without logging secrets."""
        if self._use_codex_access_token and self._codex_access_token:
            claims = self._decode_jwt_claims(self._codex_access_token)
            auth_claims = claims.get("https://api.openai.com/auth")
            if not isinstance(auth_claims, dict):
                auth_claims = {}
            account_id = str(
                auth_claims.get("chatgpt_account_id", "")
                or self._runtime_env_value("CODEX_ACCOUNT_ID")
                or ""
            ).strip()
            if not account_id:
                raise ValueError("Codex ChatGPT account id is unavailable")
            return "chatgpt", self._codex_access_token, account_id

        if self._use_existing_codex_auth_file and self._existing_codex_auth_file:
            with open(self._existing_codex_auth_file, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if not isinstance(payload, dict):
                raise ValueError("Codex auth.json is not a JSON object")
            auth_mode = str(payload.get("auth_mode", "") or "").strip().lower()
            if auth_mode == "chatgpt":
                tokens = payload.get("tokens")
                if not isinstance(tokens, dict):
                    tokens = {}
                bearer = str(tokens.get("access_token", "") or "").strip()
                account_id = str(tokens.get("account_id", "") or "").strip()
                if not bearer or not account_id:
                    raise ValueError("Codex ChatGPT auth tokens are incomplete")
                return "chatgpt", bearer, account_id
            api_key = str(payload.get("OPENAI_API_KEY", "") or "").strip()
            if api_key:
                return "api_key", api_key, ""

        api_key = str(self._openai_api_key or "").strip()
        if api_key:
            return "api_key", api_key, ""
        raise ValueError("No credential is available for direct cached Codex transport")

    def _direct_cache_output_schema(self) -> dict[str, Any] | None:
        if not self._output_schema_strict:
            return None
        raw = str(self._output_schema_json or "").strip()
        if not raw:
            return None
        try:
            schema = json.loads(raw)
        except Exception:
            return None
        if not isinstance(schema, dict):
            return None
        return self._normalize_codex_output_schema(
            schema,
            force_all_required=True,
        )

    def _direct_cache_request(
        self,
        prompt: str,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        auth_mode, bearer_token, account_id = self._direct_cache_credentials()
        output_schema = self._direct_cache_output_schema()
        # Structured-output schemas are rendered before the developer message
        # by the Responses API and therefore participate in the exact cached
        # prefix. Include every prefix-shaping value in the routing identity so
        # agents with the same instructions but different schemas do not
        # contend for one cache route.
        routing_key = prompt_cache_key(
            json.dumps(
                {
                    "model": self._model_name,
                    "instructions": _DIRECT_CACHE_INSTRUCTIONS,
                    "developer": self._cacheable_developer_prompt,
                    "output_schema": output_schema,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        session_id = str(
            uuid.uuid5(
                _DIRECT_CACHE_SESSION_NAMESPACE,
                routing_key,
            )
        )
        headers = {
            "Authorization": f"Bearer {bearer_token}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            # Match the first-party Codex transport classification. Unknown
            # originators are routed differently by the subscription backend
            # and can return overload failures while the CLI route is healthy.
            "originator": "codex_cli_rs",
            # ChatGPT's Codex endpoint uses this header together with
            # prompt_cache_key for sticky cache routing. It must be stable
            # across fresh processes that share the exact prefix.
            "session_id": session_id,
        }

        stable_content: dict[str, Any] = {
            "type": "input_text",
            "text": self._cacheable_developer_prompt,
        }
        request_body: dict[str, Any] = {
            "model": self._model_name,
            "instructions": _DIRECT_CACHE_INSTRUCTIONS,
            "input": [
                {
                    "type": "message",
                    "role": "developer",
                    "content": [stable_content],
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": prompt}],
                },
            ],
            "tools": [],
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "reasoning": {
                "effort": codex_thinking_effort(self._thinking_effort),
                "summary": "auto",
            },
            "store": False,
            "stream": True,
            "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": routing_key,
        }
        if output_schema is not None:
            request_body["text"] = {
                "format": {
                    "type": "json_schema",
                    "strict": True,
                    "schema": output_schema,
                    "name": "chack_output_schema",
                }
            }
        if self._daybreak_program:
            # Same wire field Codex sends when Daybreak is on for a turn.
            request_body["access_programs"] = {"cyber": self._daybreak_program}

        if auth_mode == "chatgpt":
            headers["ChatGPT-Account-ID"] = account_id
            # The subscription endpoint currently rejects the public API's
            # prompt_cache_options and prompt_cache_breakpoint fields for
            # gpt-5.6-sol. Stable prompt_cache_key + session_id is its
            # compatible sticky-routing mechanism.
            url = "https://chatgpt.com/backend-api/codex/responses"
        else:
            # The public GPT-5.6 API supports and recommends an explicit
            # breakpoint after the stable content plus explicit-only policy.
            stable_content["prompt_cache_breakpoint"] = {"mode": "explicit"}
            request_body["prompt_cache_options"] = {
                "mode": "explicit",
                "ttl": "30m",
            }
            base_url = str(
                self._runtime_env_value(
                    "OPENAI_BASE_URL",
                    "https://api.openai.com/v1",
                )
                or "https://api.openai.com/v1"
            ).rstrip("/")
            url = f"{base_url}/responses"
        return url, headers, request_body

    def _run_direct_cached_response(
        self,
        prompt: str,
    ) -> tuple[str, list[tuple[ToolAction, Any]], _RawResult]:
        try:
            url, headers, request_body = self._direct_cache_request(prompt)
        except Exception as exc:
            return (
                f"ERROR: Codex direct cached request setup failed: {type(exc).__name__}: {exc}",
                [],
                _RawResult(raw_responses=[]),
            )

        timeout_seconds = _resolve_codex_direct_cache_timeout(
            self._sub_action,
            self._runtime_env(),
        )
        started_at = time.monotonic()
        time_to_first_token_seconds: float | None = None
        output_parts: list[str] = []
        completed_response: dict[str, Any] = {}
        error_message = ""
        response: requests.Response | None = None
        try:
            response = requests.post(
                url,
                headers=headers,
                json=request_body,
                stream=True,
                timeout=(30, timeout_seconds),
                **model_requests_kwargs(url),
            )
            if int(response.status_code) != 200:
                return (
                    "ERROR: Codex direct cached request failed "
                    f"(status={response.status_code}): "
                    f"{_preview_text(response.text, max_chars=1000)}",
                    [],
                    _RawResult(raw_responses=[]),
                )
            for raw_line in response.iter_lines():
                if (time.monotonic() - started_at) >= timeout_seconds:
                    response.close()
                    return (
                        "ERROR: Codex direct cached request timeout after "
                        f"{timeout_seconds}s.",
                        [],
                        _RawResult(raw_responses=[]),
                    )
                if cancellation_requested():
                    response.close()
                    return (
                        "ERROR: Codex direct cached request cancelled.",
                        [],
                        _RawResult(raw_responses=[]),
                    )
                if isinstance(raw_line, bytes):
                    line = raw_line.decode("utf-8", errors="replace")
                else:
                    line = str(raw_line or "")
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if not data or data == "[DONE]":
                    continue
                try:
                    event = json.loads(data)
                except Exception:
                    continue
                event_type = str(event.get("type", "") or "")
                if event_type == "response.output_text.delta":
                    delta = str(event.get("delta", "") or "")
                    if delta:
                        if time_to_first_token_seconds is None:
                            time_to_first_token_seconds = max(
                                0.0,
                                time.monotonic() - started_at,
                            )
                        output_parts.append(delta)
                elif event_type == "response.completed":
                    raw_completed = event.get("response")
                    if isinstance(raw_completed, dict):
                        completed_response = raw_completed
                elif event_type in {"error", "response.failed"}:
                    raw_error = event.get("error")
                    if not isinstance(raw_error, dict):
                        failed_response = event.get("response")
                        if isinstance(failed_response, dict):
                            raw_error = failed_response.get("error")
                    if isinstance(raw_error, dict):
                        error_message = str(
                            raw_error.get("message", "")
                            or raw_error.get("code", "")
                            or raw_error
                        )
                    else:
                        error_message = str(
                            event.get("message", "")
                            or raw_error
                            or event_type
                        )
        except requests.RequestException as exc:
            return (
                f"ERROR: Codex direct cached request failed: {type(exc).__name__}: {exc}",
                [],
                _RawResult(raw_responses=[]),
            )
        finally:
            if response is not None:
                response.close()

        if error_message:
            return (
                f"ERROR: Codex direct cached request failed: {error_message}",
                [],
                _RawResult(raw_responses=[]),
            )
        output = "".join(output_parts).strip()
        usage = (
            completed_response.get("usage")
            if isinstance(completed_response.get("usage"), dict)
            else {}
        )
        input_details = (
            usage.get("input_tokens_details")
            if isinstance(usage.get("input_tokens_details"), dict)
            else {}
        )
        usage_payload = {
            "input_tokens": int(usage.get("input_tokens", 0) or 0),
            "output_tokens": int(usage.get("output_tokens", 0) or 0),
            "input_tokens_details": {
                "cached_tokens": int(input_details.get("cached_tokens", 0) or 0),
                "cache_write_tokens": int(
                    input_details.get("cache_write_tokens", 0) or 0
                ),
            },
        }
        if not output or not usage_payload["input_tokens"]:
            return (
                "ERROR: Codex direct cached request produced no usable response.",
                [],
                _RawResult(raw_responses=[]),
            )
        report_live_usage(
            self._model_name,
            prompt_tokens=usage_payload["input_tokens"],
            completion_tokens=usage_payload["output_tokens"],
            cached_prompt_tokens=usage_payload["input_tokens_details"][
                "cached_tokens"
            ],
            cache_write_tokens=usage_payload["input_tokens_details"][
                "cache_write_tokens"
            ],
        )
        _LOGGER.info(
            "Completed direct cached Codex request: model=%s key=%s "
            "input_tokens=%d cached_tokens=%d cache_write_tokens=%d",
            self._model_name,
            self._prompt_cache_prefix_key,
            usage_payload["input_tokens"],
            usage_payload["input_tokens_details"]["cached_tokens"],
            usage_payload["input_tokens_details"]["cache_write_tokens"],
        )
        return (
            output,
            [],
            _RawResult(
                raw_responses=[{"usage": usage_payload}],
                time_to_first_token_seconds=time_to_first_token_seconds,
                time_to_first_token_source="responses_output_text_delta",
            ),
        )

    def _run_codex_once(
        self,
        prompt: str,
        *,
        allow_api_key_fallback: bool,
    ) -> tuple[str, list[tuple[ToolAction, Any]], _RawResult]:
        command = self._build_command()
        env = self._build_env()
        self._write_codex_explicit_mcp_env(env)
        timeout_seconds = _resolve_codex_exec_timeout(self._sub_action, self._runtime_env())
        exec_cwd = _resolve_codex_exec_cwd(self._runtime_env())
        self._pin_codex_workdir_untrusted(exec_cwd)
        _LOGGER.info(
            "Starting Codex CLI process: model=%s timeout_seconds=%s thread_id=%s cwd=%s ts=%s",
            self._model_name,
            timeout_seconds,
            self._thread_id or "",
            exec_cwd,
            _log_timestamp(),
        )
        # A regular file cannot return EAGAIN for a large Codex JSON event even
        # when the CLI sets stdout nonblocking. Keep the existing pipe on Windows,
        # where pread is unavailable.
        output_file = tempfile.TemporaryFile(mode="w+b") if hasattr(os, "pread") else None
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=output_file if output_file is not None else subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=model_cli_environment(env),
                cwd=exec_cwd or None,
                start_new_session=True,
            )
            if output_file is not None:
                process.stdout = _CodexOutputSpool(output_file, process)
            prefer_oom_kill(process.pid)
        except FileNotFoundError:
            if output_file is not None:
                output_file.close()
            self._log_codex_failure(
                "codex_cli_missing",
                command=command,
                cwd=exec_cwd,
                details=(
                    "ERROR: Codex CLI executable was not found.\n"
                    f"Configured path: {self._codex_path!r}.\n"
                    "Install Codex CLI (e.g. `npm i -g @openai/codex`) or set CODEX_PATH "
                    "to the absolute executable path."
                ),
            )
            return (
                (
                    "ERROR: Codex CLI executable was not found.\n"
                    f"Configured path: {self._codex_path!r}.\n"
                    "Install Codex CLI (e.g. `npm i -g @openai/codex`) or set CODEX_PATH "
                    "to the absolute executable path."
                ),
                [],
                _RawResult(raw_responses=[]),
            )
        except Exception as exc:
            if output_file is not None:
                output_file.close()
            self._log_codex_failure(
                "codex_cli_launch_failed",
                command=command,
                cwd=exec_cwd,
                details=f"{type(exc).__name__}: {exc}",
            )
            return (
                f"ERROR: Failed to launch Codex CLI: {type(exc).__name__}: {exc}",
                [],
                _RawResult(raw_responses=[]),
            )

        cancel_registration = register_process(process, _terminate_process_tree)
        steps: list[tuple[ToolAction, Any]] = []
        output_parts: list[str] = []
        usage_payload: dict[str, Any] | None = None
        combined_output_lines: list[str] = []
        error_messages: list[str] = []
        plain_output_lines: list[str] = []
        started_at = time.monotonic()
        started_wall = time.time()
        last_progress_at = started_at
        last_child_artifact_mtime = 0.0
        saw_output = False
        active_tool_ids: set[str] = set()
        stdout_exhausted = False
        time_to_first_token_seconds: float | None = None
        usage_tailer = _RolloutUsageTailer(self._codex_home or "", self._model_name)
        # A resumed thread is already known, so its rollout can be followed from
        # the first line of output rather than waiting for `thread.started`.
        if self._thread_id:
            usage_tailer.attach(self._thread_id)

        if process.stdin is not None:
            try:
                process.stdin.write(prompt)
                process.stdin.close()
            except Exception:
                pass

        while True:
            try:
                usage_tailer.poll()
            except LiveCostLimitExceeded:
                # The spend ceiling fired mid-turn. Stop Codex before unwinding,
                # or the process keeps burning budget with nobody reading it.
                _terminate_process_tree(process)
                unregister_process(cancel_registration)
                raise
            if cancellation_requested():
                _terminate_process_tree(process)
                unregister_process(cancel_registration)
                if self._sub_action == "researcher_administrator":
                    _reconcile_aborted_admin_children(
                        self._runtime_env_value("CHACK_RESEARCH_MASTER_DIR"),
                        "Administrator Codex process cancelled; child stopped.",
                    )
                self._log_codex_failure(
                    "codex_cli_cancelled",
                    command=command,
                    cwd=exec_cwd,
                    details="\n".join(combined_output_lines).strip()
                    or "Cancelled before Codex produced captured output.",
                )
                return (
                    "ERROR: Codex execution cancelled.",
                    steps,
                    _RawResult(raw_responses=[]),
                )
            if (time.monotonic() - started_at) > timeout_seconds:
                _terminate_process_tree(process)
                unregister_process(cancel_registration)
                if self._sub_action == "researcher_administrator":
                    _reconcile_aborted_admin_children(
                        self._runtime_env_value("CHACK_RESEARCH_MASTER_DIR"),
                        "Administrator Codex hard process deadline; child stopped.",
                    )
                self._log_codex_failure(
                    "codex_cli_timeout",
                    command=command,
                    cwd=exec_cwd,
                    details="\n".join(combined_output_lines).strip()
                    or f"Timed out after {timeout_seconds}s with no captured output.",
                )
                _notify_codex_timeout(
                    {
                        "sub_action": str(self._sub_action or ""),
                        "model": str(self._model_name or ""),
                        "provider": str(self._model_provider or ""),
                        "session_id": str(current_session_id() or ""),
                        "timeout_seconds": int(timeout_seconds),
                    }
                )
                return (
                    f"ERROR: Codex execution timed out after {timeout_seconds}s.",
                    steps,
                    _RawResult(raw_responses=[]),
                )
            active_child = False
            if self._sub_action == "researcher_administrator" and saw_output:
                active_child, child_mtime = _active_async_child_artifact_mtime(
                    self._runtime_env_value("CHACK_RESEARCH_MASTER_DIR")
                )
                if child_mtime > max(last_child_artifact_mtime, started_wall):
                    last_child_artifact_mtime = child_mtime
                    last_progress_at = time.monotonic()
            silence_limit = _codex_silence_limit_seconds(
                self._sub_action,
                saw_output=saw_output,
                long_tool=bool(active_tool_ids) or active_child,
                runtime_env=self._runtime_env(),
            )
            if (silence_limit and process.poll() is None and
                    time.monotonic() - last_progress_at >= silence_limit):
                child_detail = f", active_child={active_child}" if self._sub_action == "researcher_administrator" else ""
                _terminate_process_tree(process)
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
                unregister_process(cancel_registration)
                if self._sub_action == "researcher_administrator":
                    _reconcile_aborted_admin_children(
                        self._runtime_env_value("CHACK_RESEARCH_MASTER_DIR"),
                        "Administrator Codex silence watchdog; child stopped.",
                    )
                self._log_codex_failure(
                    "codex_cli_silence_watchdog",
                    command=command,
                    cwd=exec_cwd,
                    details=f"No Codex or child artifact progress for {silence_limit}s "
                            f"(role={self._sub_action}, active_tool={bool(active_tool_ids)}"
                            f"{child_detail}).",
                )
                _notify_codex_timeout({
                    "sub_action": str(self._sub_action or ""),
                    "model": str(self._model_name or ""),
                    "provider": str(self._model_provider or ""),
                    "session_id": str(current_session_id() or ""),
                    "timeout_seconds": int(silence_limit),
                    "timeout_kind": "silence",
                })
                return (
                    f"ERROR: Codex CLI no progress output for {silence_limit}s "
                    f"(role={self._sub_action}, active_tool={bool(active_tool_ids)}"
                    f"{child_detail}).",
                    steps,
                    _RawResult(raw_responses=[]),
                )
            if process.stdout is None:
                break
            if stdout_exhausted:
                if process.poll() is not None:
                    break
                time.sleep(0.05)
                continue
            remaining_seconds = max(
                0.0,
                timeout_seconds - (time.monotonic() - started_at),
            )
            line = _readline_when_ready(
                process.stdout,
                min(1.0, remaining_seconds),
            )
            if line is None:
                continue
            if line == "":
                if process.poll() is not None:
                    break
                # A child may close stdout yet stay alive. Do not spawn a new
                # reader for that exhausted pipe on every deadline iteration.
                stdout_exhausted = True
                continue

            raw_line = str(line).rstrip("\n")
            if raw_line:
                last_progress_at = time.monotonic()
                saw_output = True
                # Failure diagnostics need only the recent tail, not full tool
                # events (which can each contain hundreds of kilobytes).
                combined_output_lines.append(_preview_text(raw_line, max_chars=4096))
                if len(combined_output_lines) > 32:
                    del combined_output_lines[:-32]
                if _plain_output_line(raw_line):
                    plain_output_lines.append(_preview_text(raw_line, max_chars=1000))
                    if len(plain_output_lines) > 8:
                        del plain_output_lines[:-8]
            event = self._parse_event_line(raw_line)
            if not event:
                continue

            event_type = str(event.get("type", "") or "")
            if (
                time_to_first_token_seconds is None
                and event_type not in {"thread.started", "turn.started", "turn.completed", "error"}
            ):
                time_to_first_token_seconds = max(
                    0.0,
                    time.monotonic() - started_at,
                )
            if event_type == "thread.started":
                thread_id = str(event.get("thread_id", "") or "").strip()
                if thread_id:
                    self._thread_id = thread_id
                    usage_tailer.attach(thread_id)
                continue

            if event_type == "error":
                message = str(event.get("message", "") or "").strip()
                if message:
                    error_messages.append(message)
                continue

            if event_type == "turn.failed":
                failure = event.get("error")
                message = str((failure.get("message") if isinstance(failure, dict) else failure) or "").strip()
                if message and message not in error_messages:
                    error_messages.append(message)
                continue

            if event_type in {"item.started", "item.updated", "item.completed"}:
                raw_item = event.get("item")
                item: dict[str, Any] = raw_item if isinstance(raw_item, dict) else {}
                item_type = str(item.get("type", "") or "")
                if item_type in {"mcp_tool_call", "function_call", "web_search_call", "command_execution", "exec_command"}:
                    tool_id = str(item.get("id") or "__anonymous_tool__")
                    if event_type == "item.started":
                        active_tool_ids.add(tool_id)
                    elif event_type == "item.completed":
                        active_tool_ids.discard(tool_id)

                if item_type == "todo_list":
                    if self._native_task_planning_backend:
                        sync_native_plan_snapshot(
                            item.get("items") or [],
                            source="codex:update_plan",
                            infer_current=True,
                        )
                    # Keep the plan visible in the execution trace without counting
                    # it as a non-task tool. Only record the terminal event once.
                    if event_type == "item.completed":
                        step = self._item_to_step(item)
                        if step is not None:
                            steps.append((step, None))
                            self._log_tool_called(step.tool, step.tool_input)
                    continue

                if event_type != "item.completed":
                    continue

                if item_type == "error":
                    message = str(item.get("message", "") or "").strip()
                    if message:
                        error_messages.append(message)
                    continue

                if item_type == "reasoning":
                    reasoning_text = str(item.get("text", "") or "")
                    _LOGGER.info(
                        "Codex reasoning summary observed: chars=%s thread_id=%s ts=%s",
                        len(reasoning_text),
                        self._thread_id or "",
                        _log_timestamp(),
                    )
                    log_event(
                        "agent_reasoning_summary",
                        payload={
                            "backend": "codex",
                            "provider": str(self._model_provider or "codex"),
                            "model": str(self._model_name or ""),
                            "thread_id": str(self._thread_id or ""),
                            "summary_chars": int(len(reasoning_text)),
                            "summary_preview": reasoning_text[:500],
                        },
                        task_session_id=current_session_id() or "",
                        run_label=current_run_label() or "",
                    )
                    continue

                if item_type == "agent_message":
                    message_text = self._extract_message_text(item)
                    if message_text:
                        output_parts.append(message_text)
                    continue

                if item_type in {"assistant_message", "message"}:
                    message_text = self._extract_message_text(item)
                    if message_text:
                        output_parts.append(message_text)
                    continue

                step = self._item_to_step(item)
                if step is not None:
                    steps.append((step, None))
                    self._log_tool_called(step.tool, step.tool_input)
                    self._sync_task_steps_manager(item)
                continue

            if event_type in {"message", "agent_message"}:
                message_text = self._extract_message_text(event)
                if message_text:
                    output_parts.append(message_text)
                continue

            if event_type == "turn.completed":
                usage = event.get("usage") if isinstance(event.get("usage"), dict) else {}
                usage_payload = {
                    "input_tokens": int(usage.get("input_tokens", 0) or 0),
                    "output_tokens": int(usage.get("output_tokens", 0) or 0),
                    "input_tokens_details": {
                        "cached_tokens": int(usage.get("cached_input_tokens", 0) or 0),
                        "cache_write_tokens": 0,
                    },
                }
                # These are the authoritative totals for the turn; whatever the
                # rollout tail already reported is subtracted so the live figure
                # ends up exact rather than doubled.
                remaining = usage_tailer.settle(usage_payload)
                report_live_usage(
                    self._model_name,
                    prompt_tokens=remaining["input_tokens"],
                    completion_tokens=remaining["output_tokens"],
                    cached_prompt_tokens=remaining["cached_input_tokens"],
                    cache_write_tokens=remaining["cache_write_input_tokens"],
                )

        output = self._final_output(output_parts)
        return_code = process.wait()
        unregister_process(cancel_registration)
        if return_code != 0:
            details = "\n".join(combined_output_lines).strip() or "No error output captured."
            startup_status_path = str(
                env.get("CHACK_MCP_STARTUP_STATUS_PATH", "") or ""
            ).strip()
            if startup_status_path:
                try:
                    with open(startup_status_path, "r", encoding="utf-8") as handle:
                        startup_status = json.load(handle)
                    details += "\nMCP startup status: " + json.dumps(
                        startup_status,
                        ensure_ascii=True,
                        separators=(",", ":"),
                    )
                except (FileNotFoundError, OSError, ValueError, TypeError):
                    pass
            cause = _failure_cause(error_messages, plain_output_lines)
            self._log_codex_failure(
                "codex_exec_failed",
                command=command,
                cwd=exec_cwd,
                details=details,
                return_code=return_code,
                cause=cause,
            )
            if self._disable_daybreak_after_rejection(details):
                return self._run_codex_once(
                    prompt,
                    allow_api_key_fallback=allow_api_key_fallback,
                )
            result = (
                f"ERROR: Codex exec failed (exit={return_code}){': ' + cause if cause else '.'}\n{details}",
                steps,
                _RawResult(raw_responses=[]),
            )
            return self._maybe_retry_with_api_key(
                prompt,
                result,
                allow_api_key_fallback,
                codex_exec_failed=True,
            )

        raw_responses: list[Any] = []
        if usage_payload is not None:
            raw_responses.append({"usage": usage_payload})
        elif (output or steps) and usage_payload is None:
            # Codex CLI with copilot tokens doesn't emit turn.completed events,
            # so we never get real token counts.  Estimate from the prompt and
            # output character lengths (≈4 chars/token) so callers at least get a
            # non-zero cost signal.
            est_input = max(len(prompt) // 4, 1)
            est_output = max(len(output) // 4, 1) if output else 0
            estimated = {
                "input_tokens": est_input,
                "output_tokens": est_output,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            }
            raw_responses.append({"usage": estimated})
            # Estimated or not, this is the turn's final word on its own usage,
            # so it settles against whatever the rollout tail already reported.
            remaining = usage_tailer.settle(estimated)
            report_live_usage(
                self._model_name,
                prompt_tokens=remaining["input_tokens"],
                completion_tokens=remaining["output_tokens"],
                cached_prompt_tokens=remaining["cached_input_tokens"],
                cache_write_tokens=remaining["cache_write_input_tokens"],
                details=UsageDetails(usage_estimated=True),
            )
        if not output and usage_payload is None and not steps:
            details = "\n".join(error_messages or combined_output_lines).strip() or (
                "Codex CLI exited successfully but produced no response events."
            )
            self._log_codex_failure(
                "codex_no_usable_response",
                command=command,
                cwd=exec_cwd,
                details=details,
                return_code=return_code,
                cause=_failure_cause(error_messages, plain_output_lines),
            )
            if self._disable_daybreak_after_rejection(details):
                return self._run_codex_once(
                    prompt,
                    allow_api_key_fallback=allow_api_key_fallback,
                )
            result = (
                f"ERROR: Codex exec produced no usable response.\n{details}",
                steps,
                _RawResult(raw_responses=[]),
            )
            return self._maybe_retry_with_api_key(
                prompt,
                result,
                allow_api_key_fallback,
                codex_exec_failed=True,
            )
        result = (
            output,
            steps,
            _RawResult(
                raw_responses=raw_responses,
                time_to_first_token_seconds=time_to_first_token_seconds,
                time_to_first_token_source="codex_first_response_event",
            ),
        )
        return self._maybe_retry_with_api_key(
            prompt,
            result,
            allow_api_key_fallback,
            codex_exec_failed=False,
        )

    def _maybe_retry_with_api_key(
        self,
        prompt: str,
        result: tuple[str, list[tuple[ToolAction, Any]], _RawResult],
        allow_api_key_fallback: bool,
        *,
        codex_exec_failed: bool,
    ) -> tuple[str, list[tuple[ToolAction, Any]], _RawResult]:
        if not allow_api_key_fallback:
            return result
        if not self._use_codex_access_token:
            return result
        if not codex_exec_failed:
            return result
        if not self._looks_like_auth_failure(result[0]):
            return result

        rotated = rotate_environment_credentials("codex", self._codex_access_token)
        rotated_token = str(rotated.get("access_token", "") or "").strip()
        if rotated_token and rotated_token != self._codex_access_token:
            _LOGGER.warning(
                "Codex access token hit an auth or quota limit. Retrying with the "
                "next credential from CODEX_TOKEN_POOL_JSON."
            )
            self._codex_access_token = rotated_token
            self._openai_api_key = rotated_token
            self._thread_id = None
            self._use_existing_codex_auth_file = False
            self._existing_codex_auth_file = ""
            if self._codex_home:
                self._write_codex_auth(self._codex_home)
            return self._run_codex_once(prompt, allow_api_key_fallback=True)

        if not self._fallback_openai_api_key:
            return result

        _LOGGER.warning(
            "Codex access token failed. Falling back to OPENAI_API_KEY for provider=codex."
        )
        self._use_codex_access_token = False
        self._openai_api_key = self._fallback_openai_api_key
        self._remove_codex_auth_file()
        return self._run_codex_once(prompt, allow_api_key_fallback=False)

    def _log_codex_failure(
        self,
        failure_type: str,
        *,
        command: list[str],
        cwd: str,
        details: str,
        return_code: int | None = None,
        cause: str = "",
    ) -> None:
        preview = _preview_text(details)
        command_executable = os.path.basename(str(command[0])) if command else ""
        command_argument_count = max(0, len(command) - 1)
        # The cause leads and the record stays on one line, so the alerting
        # ERROR event carries why the run failed, not the last streamed event.
        _LOGGER.error(
            "Codex CLI failure: type=%s provider=%s model=%s return_code=%s cause=%s "
            "thread_id=%s cwd=%s command_executable=%s command_argument_count=%d "
            "details=%s ts=%s",
            failure_type,
            self._model_provider,
            self._model_name,
            return_code,
            _single_line(cause) or "-",
            self._thread_id or "",
            cwd,
            command_executable,
            command_argument_count,
            _single_line(preview),
            _log_timestamp(),
        )
        try:
            log_event(
                "codex_cli_failure",
                payload={
                    "failure_type": failure_type,
                    "provider": str(self._model_provider or ""),
                    "model": str(self._model_name or ""),
                    "return_code": return_code,
                    "thread_id": str(self._thread_id or ""),
                    "cwd": str(cwd or ""),
                    "command_executable": command_executable,
                    "command_argument_count": command_argument_count,
                    "cause": cause,
                    "details_preview": preview,
                },
                task_session_id=current_session_id() or "",
                run_label=current_run_label() or "",
            )
        except Exception:
            pass

    @staticmethod
    def _looks_like_auth_failure(output: str) -> bool:
        normalized = str(output or "").lower()
        indicators = (
            "not signed in",
            "error checking login status",
            "401 unauthorized",
            "status code: 401",
            "unauthorized",
            "missing bearer or basic authentication",
            "incorrect api key provided",
            "session limit",
            "usage limit",
            "quota exceeded",
            "credit balance",
        )
        return any(indicator in normalized for indicator in indicators)

    def _build_command(self) -> list[str]:
        exec_cwd = _resolve_codex_exec_cwd()
        effort_args = [
            "--config",
            f'model_reasoning_effort="{codex_thinking_effort(self._thinking_effort)}"',
        ]
        stable_prompt_args: list[str] = []
        if self._cacheable_developer_prompt and not _uses_windows_pipe_reader():
            # Codex accepts developer_instructions as a real developer message.
            # json.dumps emits a TOML-compatible quoted string while safely
            # preserving newlines and quotes in large context blocks.
            stable_prompt_args = [
                "--config",
                _developer_instructions_argument(self._cacheable_developer_prompt),
            ]
        if self._thread_id:
            output_schema_args: list[str] = []
            if self._output_schema_path:
                output_schema_args = ["--output-schema", self._output_schema_path]
            args = [
                self._codex_path,
                "exec",
                "resume",
                "--json",
                "--skip-git-repo-check",
                "--dangerously-bypass-approvals-and-sandbox",
            ]
            args.extend(self._disabled_native_tool_args())
            args.extend(self._daybreak_args())
            args.extend(effort_args)
            args.extend(stable_prompt_args)
            if output_schema_args:
                args.extend(output_schema_args)
            args.extend(
                [
                "--model",
                self._model_name,
                self._thread_id,
                "-",
                ]
            )
            return args
        output_schema_args: list[str] = []
        if self._output_schema_path:
            output_schema_args = ["--output-schema", self._output_schema_path]
        args = [
            self._codex_path,
            "exec",
            "--json",
            "--skip-git-repo-check",
            "--dangerously-bypass-approvals-and-sandbox",
            "--cd",
            exec_cwd,
        ]
        args.extend(self._disabled_native_tool_args())
        args.extend(self._daybreak_args())
        args.extend(effort_args)
        args.extend(stable_prompt_args)
        args.extend(
            [
                "--model",
                self._model_name,
            ]
        )
        if output_schema_args:
            args.extend(output_schema_args)
        args.append("-")
        return args

    def _build_env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if v is not None}
        # Config env belongs to this executor. Overlay it after the process env so
        # parallel Chack instances cannot overwrite one another's runtime settings.
        env.update(self._runtime_env())
        augment_subprocess_pythonpath(env)
        if self._uses_gateway_route:
            env.pop("CODEX_ACCESS_TOKEN", None)
            env.update(json.loads(self._gateway_env_json or "{}"))
        elif self._use_codex_access_token or self._use_existing_codex_auth_file:
            env.pop("OPENAI_API_KEY", None)
            env.pop("CODEX_API_KEY", None)
            env.pop("CODEX_ACCESS_TOKEN", None)
        else:
            env.pop("CODEX_ACCESS_TOKEN", None)
            env.setdefault("OPENAI_API_KEY", self._openai_api_key)
            env.setdefault("CODEX_API_KEY", self._openai_api_key)
        if self._codex_home:
            env["CODEX_HOME"] = self._codex_home
        self._set_env_or_file(
            env,
            "CHACK_TOOLS_CONFIG_JSON",
            self._tools_config_json,
            path_env_key=CHACK_TOOLS_CONFIG_JSON_PATH_ENV,
            prefix="chack_tools_config_",
        )
        self._set_env_or_file(
            env,
            "CHACK_ALLOWED_TOOLS_JSON",
            self._allowed_tools_json,
            path_env_key=CHACK_ALLOWED_TOOLS_JSON_PATH_ENV,
            prefix="chack_allowed_tools_",
        )
        self._set_env_or_file(
            env,
            CHACK_TOOLS_OVERRIDE_B64_ENV,
            self._serialized_tools_override_b64,
            path_env_key=CHACK_TOOLS_OVERRIDE_B64_PATH_ENV,
            prefix="chack_tools_override_",
        )
        self._set_env_or_file(
            env,
            CHACK_TOOLS_APPEND_B64_ENV,
            self._serialized_tools_append_b64,
            path_env_key=CHACK_TOOLS_APPEND_B64_PATH_ENV,
            prefix="chack_tools_append_",
        )
        if self._serialized_tools_override_names_json:
            env[CHACK_TOOLS_OVERRIDE_NAMES_JSON_ENV] = self._serialized_tools_override_names_json
        else:
            env.pop(CHACK_TOOLS_OVERRIDE_NAMES_JSON_ENV, None)
        if self._serialized_tools_append_names_json:
            env[CHACK_TOOLS_APPEND_NAMES_JSON_ENV] = self._serialized_tools_append_names_json
        else:
            env.pop(CHACK_TOOLS_APPEND_NAMES_JSON_ENV, None)
        # Shared-MCP routing: when every agent points at one HTTP MCP server
        # (CHACK_CODEX_MCP_URL), give THIS subprocess a per-run bearer token (its
        # session id) under the configured env var so the shared server can route this
        # agent's tool calls to the right identity. Set per-subprocess (not inherited)
        # so parallel same-process agents don't collide on one os.environ value.
        if self._runtime_env_value("CHACK_CODEX_MCP_URL").strip():
            bearer_env_name = (
                self._runtime_env_value("CHACK_CODEX_MCP_BEARER_TOKEN_ENV").strip()
                or "CHACK_CODEX_MCP_BEARER_TOKEN"
            )
            bearer_token = str(current_session_id() or self._thread_id or "").strip()
            if bearer_token:
                env[bearer_env_name] = bearer_token
        env["CHACK_MODEL_PROVIDER"] = self._model_provider
        env["CHACK_DEFAULT_MODEL"] = self._default_model
        env["CHACK_SOCIAL_NETWORK_MODEL"] = self._social_network_model
        env["CHACK_SCIENTIFIC_MODEL"] = self._scientific_model
        env["CHACK_WEBSEARCHER_MODEL"] = self._websearcher_model
        env["CHACK_BUSINESS_MODEL"] = self._business_model
        env["CHACK_PRODUCT_MODEL"] = self._product_model
        env["CHACK_TRAVEL_MODEL"] = self._travel_model
        env["CHACK_LEGAL_MODEL"] = self._legal_model
        env["CHACK_DATA_STATISTICS_MODEL"] = self._data_statistics_model
        env["CHACK_NEWS_MEDIA_MODEL"] = self._news_media_model
        env["CHACK_KNOWLEDGE_GRAPH_MODEL"] = self._knowledge_graph_model
        env["CHACK_RELIGIOUS_MODEL"] = self._religious_model
        env["CHACK_CLI_MODEL"] = self._cli_model
        env["CHACK_SUBCHACK_MODEL"] = self._subchack_model
        env["CHACK_RESEARCHER_ADMINISTRATOR_MODEL"] = self._researcher_administrator_model
        env["CHACK_SOCIAL_NETWORK_MAX_TURNS"] = str(self._social_network_max_turns)
        env["CHACK_SCIENTIFIC_MAX_TURNS"] = str(self._scientific_max_turns)
        env["CHACK_WEBSEARCHER_MAX_TURNS"] = str(self._websearcher_max_turns)
        env["CHACK_BUSINESS_MAX_TURNS"] = str(self._business_max_turns)
        env["CHACK_PRODUCT_MAX_TURNS"] = str(self._product_max_turns)
        env["CHACK_TRAVEL_MAX_TURNS"] = str(self._travel_max_turns)
        env["CHACK_LEGAL_MAX_TURNS"] = str(self._legal_max_turns)
        env["CHACK_DATA_STATISTICS_MAX_TURNS"] = str(self._data_statistics_max_turns)
        env["CHACK_NEWS_MEDIA_MAX_TURNS"] = str(self._news_media_max_turns)
        env["CHACK_KNOWLEDGE_GRAPH_MAX_TURNS"] = str(self._knowledge_graph_max_turns)
        env["CHACK_RELIGIOUS_MAX_TURNS"] = str(self._religious_max_turns)
        env["CHACK_CLI_MAX_TURNS"] = str(self._cli_max_turns)
        env["CHACK_SUBCHACK_MAX_TURNS"] = str(self._subchack_max_turns)
        env["CHACK_RESEARCHER_ADMINISTRATOR_MAX_TURNS"] = str(self._researcher_administrator_max_turns)
        env["CHACK_SELF_CRITIQUE_ENABLED"] = "1" if self._self_critique_enabled else "0"
        env["CHACK_SELF_CRITIQUE_ROUNDS"] = str(self._self_critique_rounds)
        env["CHACK_MIN_TOOLS_USED"] = str(self._min_tools_used)
        env["CHACK_MAX_TOOLS_USED"] = str(effective_max_tools_used(self._max_tools_used))
        env["CHACK_REQUIRE_TASK_STEPS_MANAGER_INIT_FIRST"] = (
            "1" if self._require_task_steps_manager_init_first else "0"
        )
        env["CHACK_TASK_SESSION_ID"] = str(current_session_id() or "")
        env["CHACK_RUN_STATE_DIR"] = run_state_dir()
        env["CHACK_RUN_LABEL"] = str(current_run_label() or "Run 1")
        env["CHACK_MCP_PARENT_PID"] = str(os.getpid())
        # Child processes export into the same place and join this run's trace.
        env.update(child_process_env())
        if self._codex_home and self._has_configured_tools():
            startup_status_path = os.path.join(
                self._codex_home,
                "mcp_startup_status.json",
            )
            try:
                os.unlink(startup_status_path)
            except FileNotFoundError:
                pass
            env["CHACK_MCP_STARTUP_STATUS_PATH"] = startup_status_path
        return env

    def _set_env_or_file(
        self,
        env: dict[str, str],
        env_key: str,
        value: str,
        *,
        path_env_key: str,
        prefix: str,
    ) -> None:
        raw = str(value or "")
        env.pop(env_key, None)
        env.pop(path_env_key, None)
        if not raw:
            return
        if len(raw) <= CHACK_INLINE_ENV_VALUE_MAX_CHARS:
            env[env_key] = raw
            return
        payload_dir = self._codex_home or self._runtime_env_value("CHACK_CODEX_HOME_BASE").strip() or ""
        path = write_payload_to_file(raw, prefix=prefix, directory=payload_dir)
        env[path_env_key] = path

    def _ensure_codex_home_and_config(self) -> None:
        if self._codex_home:
            # On Windows the stable developer prompt lives in config.toml so
            # it does not exceed the process command-line limit. Refresh it
            # before every turn because one executor may compose a new cache
            # prefix between invocations.
            if _uses_windows_pipe_reader():
                self._write_codex_config(self._codex_home)
                self._write_output_schema_file(self._codex_home)
            return
        safe_session = re.sub(r"[^A-Za-z0-9._-]", "_", str(current_session_id() or "default"))
        home_base = self._runtime_env_value(
            "CHACK_CODEX_HOME_BASE", os.path.expanduser("~/.codex/chack")
        ).strip() or os.path.expanduser("~/.codex/chack")
        base = os.path.join(home_base, safe_session)
        os.makedirs(base, exist_ok=True)
        os.chmod(base, 0o700)
        self._codex_home = base
        self._write_codex_config(base)
        self._write_codex_auth(base)
        self._write_output_schema_file(base)

    def cleanup_runtime_artifacts(self) -> bool:
        """Remove the isolated Codex home created for this executor."""
        if not self._codex_home:
            return False
        home_base = self._runtime_env_value(
            "CHACK_CODEX_HOME_BASE", os.path.expanduser("~/.codex/chack")
        ).strip() or os.path.expanduser("~/.codex/chack")
        cleaned = _cleanup_isolated_codex_home(self._codex_home, home_base)
        if cleaned:
            self._codex_home = None
            self._output_schema_path = None
        return cleaned

    def _write_codex_config(self, codex_home: str) -> None:
        os.makedirs(codex_home, exist_ok=True)
        config_path = os.path.join(codex_home, "config.toml")
        python_cmd = sys.executable or "python3"
        env_vars = [
            "CHACK_TOOLS_CONFIG_JSON",
            "CHACK_TOOLS_CONFIG_JSON_PATH",
            "CHACK_ALLOWED_TOOLS_JSON",
            "CHACK_ALLOWED_TOOLS_JSON_PATH",
            "CHACK_TOOLS_OVERRIDE_B64",
            "CHACK_TOOLS_OVERRIDE_B64_PATH",
            "CHACK_TOOLS_APPEND_B64",
            "CHACK_TOOLS_APPEND_B64_PATH",
            "CHACK_TOOLS_OVERRIDE_NAMES_JSON",
            "CHACK_TOOLS_APPEND_NAMES_JSON",
            "CHACK_MCP_STARTUP_STATUS_PATH",
            "CHACK_CHATGPT_ASYNC_API_URL",
            "CHACK_CHATGPT_ASYNC_API_SECRET",
            "PYTHONPATH",
            "CHACK_CALLER_PYTHONPATH_JSON",
            # Preserve any caller-provided execution sandbox in the MCP server.
            # Dynamic-AIgent uses these variables to route PoC package installs
            # into a disposable virtualenv instead of this scanner runtime.
            "PATH",
            # Discovery tools run inside this MCP subprocess, not in the
            # model CLI process. Preserve its capture proxy and trusted CA.
            *MODEL_ENV_KEYS,
            "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
            "NO_PROXY", "no_proxy", "NAXUS_DISCOVERY_PROXY",
            "REQUESTS_CA_BUNDLE", "SSL_CERT_FILE", "CURL_CA_BUNDLE",
            "NODE_EXTRA_CA_CERTS", "PROXY_STRATEGY", "PROXY_PROTOCOL",
            "PROXY_HOST", "PROXY_PORT",
            "VIRTUAL_ENV",
            "PIP_REQUIRE_VIRTUALENV",
            "PIP_DISABLE_PIP_VERSION_CHECK",
            "PYTHONNOUSERSITE",
            "DYNAMIC_POC_VIRTUAL_ENV",
            # Native Android tools run inside the MCP subprocess. Codex only
            # forwards allowlisted variables to that child, so keep the SDK
            # location and the shared host ADB socket available there.
            "ANDROID_HOME",
            "ANDROID_SDK_ROOT",
            "ADB_SERVER_SOCKET",
            "ANDROID_SERIAL",
            "DYNAMIC_ANDROID_SERIALS",
            "CHACK_EXEC_DENY_REGEX",
            "CHACK_MODEL_PROVIDER",
            "CHACK_DEFAULT_MODEL",
            "CHACK_SOCIAL_NETWORK_MODEL",
            "CHACK_SCIENTIFIC_MODEL",
            "CHACK_WEBSEARCHER_MODEL",
            "CHACK_BUSINESS_MODEL",
            "CHACK_PRODUCT_MODEL",
            "CHACK_TRAVEL_MODEL",
            "CHACK_LEGAL_MODEL",
            "CHACK_DATA_STATISTICS_MODEL",
            "CHACK_NEWS_MEDIA_MODEL",
            "CHACK_KNOWLEDGE_GRAPH_MODEL",
            "CHACK_RELIGIOUS_MODEL",
            "CHACK_CLI_MODEL",
            "CHACK_SUBCHACK_MODEL",
            "CHACK_RESEARCHER_ADMINISTRATOR_MODEL",
            "CHACK_SOCIAL_NETWORK_MAX_TURNS",
            "CHACK_SCIENTIFIC_MAX_TURNS",
            "CHACK_WEBSEARCHER_MAX_TURNS",
            "CHACK_BUSINESS_MAX_TURNS",
            "CHACK_PRODUCT_MAX_TURNS",
            "CHACK_TRAVEL_MAX_TURNS",
            "CHACK_LEGAL_MAX_TURNS",
            "CHACK_DATA_STATISTICS_MAX_TURNS",
            "CHACK_NEWS_MEDIA_MAX_TURNS",
            "CHACK_KNOWLEDGE_GRAPH_MAX_TURNS",
            "CHACK_RELIGIOUS_MAX_TURNS",
            "CHACK_CLI_MAX_TURNS",
            "CHACK_SUBCHACK_MAX_TURNS",
            "CHACK_RESEARCHER_ADMINISTRATOR_MAX_TURNS",
            "CHACK_CODEX_EXEC_TIMEOUT_BY_SUBACTION",
            "CHACK_CODEX_EXEC_TIMEOUT_SECONDS",
            # The stdio MCP server is the hard enforcement boundary for
            # Codex-originated tool calls.  Keep the run-scoped ceiling in the
            # explicit allowlist so it does not silently fall back to unlimited.
            "CHACK_MAX_TOOLS_USED",
            "CHACK_REQUIRE_TASK_STEPS_MANAGER_INIT_FIRST",
            "CHACK_TASK_SESSION_ID",
            "CHACK_RUN_STATE_DIR",
            "CHACK_RUN_LABEL",
            "CHACK_MCP_PARENT_PID",
            "CHACK_RESEARCH_MASTER_DIR",
            "CHACK_RESEARCH_DATA_DIR",
            "CHACK_RESEARCH_SAVE_ARTIFACTS",
            "AISEC_LOCAL_VULN_STORE_PATH",
            "OPENAI_API_KEY",
            "CODEX_API_KEY",
            "CODEX_ACCESS_TOKEN",
            # The parent Codex executor may authenticate with a private
            # per-run auth.json instead of exporting a bearer token. Pass the
            # directory to the local MCP subprocess so researcher tools can
            # copy that authenticated session into their own isolated Codex
            # homes. Without this, nested web/travel researchers fail even
            # though the administrator itself is authenticated.
            "CODEX_HOME",
            "ANTHROPIC_API_KEY",
            "CLAUDE_API_KEY",
            "GEMINI_API_KEY",
            "BRAVE_API_KEY",
            "SERPAPI_API_KEY",
            "FORUMSCOUT_API_KEY",
            "FORUMSCOUT_BASE_URL",
            "BOOKING_API_TOKEN",
            "BOOKING_AFFILIATE_ID",
            "AMADEUS_CLIENT_ID",
            "AMADEUS_CLIENT_SECRET",
            "OPENTRIPMAP_API_KEY",
            "TICKETMASTER_API_KEY",
            "GH_TOKEN",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_REGION",
            "AWS_DEFAULT_REGION",
            "AWS_PROFILE",
            "AWS_SHARED_CREDENTIALS_FILE",
            "AWS_CONFIG_FILE",
            "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
            "AWS_CONTAINER_CREDENTIALS_FULL_URI",
            "AWS_CONTAINER_AUTHORIZATION_TOKEN",
            "AWS_WEB_IDENTITY_TOKEN_FILE",
            "AWS_ROLE_ARN",
            "AWS_ROLE_SESSION_NAME",
            "GOOGLE_APPLICATION_CREDENTIALS",
            "GOOGLE_CLOUD_CPP_USER_PROJECT",
            "AZURE_APP_ID",
            "AZURE_SA_NAME",
            "AZURE_SA_SECRET_VALUE",
            "AZURE_TENANT_ID",
            "STRIPE_API_KEY",
            "CHACK_EXEC_TIMEOUT",
            "CHACK_EXEC_MAX_OUTPUT",
            "CHACK_MCP_TOOL_MAX_TOKENS",
            "CHACK_BUDGET_START_EPOCH",
            "CHACK_BUDGET_MAX_RUNTIME_SECONDS",
            "CHACK_BUDGET_MAX_COST_USD",
            "CHACK_BUDGET_SPENT_USD",
            "CHACK_BUDGET_WARNING_RATIO",
            "CHACK_BUDGET_CRITICAL_RATIO",
            "CHACK_BUDGET_INJECTION_ENABLED",
            "OPENROUTER_API_KEY",
            "OPENROUTER_BASE_URL",
            "OPENROUTER_HTTP_REFERER",
            "OPENROUTER_APP_NAME",
            "LLM_GATEWAY_TYPE",
            "LLM_GATEWAY_ROUTED",
            "LLM_GATEWAY_BASE_URL",
            "LLM_GATEWAY_ANTHROPIC_BASE_URL",
            "LLM_GATEWAY_GEMINI_BASE_URL",
            "LLM_GATEWAY_API_KEY",
            "LLM_GATEWAY_HEADERS",
            "LLM_GATEWAY_MODEL_MAP",
        ]
        env_vars.extend(OTEL_CHILD_ENV_NAMES)
        env_vars.extend(configured_mcp_env_names(self._tools_config_json))
        # Retain the exact allowlist so the finalized per-run values can also
        # be written explicitly below. Some containerized Codex builds do not
        # reliably propagate dynamically-added parent variables via
        # ``env_vars`` alone, which otherwise makes the required stdio MCP
        # child exit before its initialize response.
        self._codex_mcp_env_var_names = tuple(env_vars)

        def _toml_string(value: str) -> str:
            return json.dumps(str(value))

        env_vars_toml = "[" + ", ".join(_toml_string(v) for v in env_vars) + "]"
        args_toml = "[" + ", ".join(
            _toml_string(v)
            for v in mcp_server_args()
        ) + "]"

        config_lines = [
            f"model = {_toml_string(self._model_name)}",
            # The working directory is usually a repository under audit: its
            # AGENTS.md files are untrusted input and cost tokens on every
            # request, so none of them is read.
            "project_doc_max_bytes = 0",
        ]
        if _uses_windows_pipe_reader() and self._cacheable_developer_prompt:
            config_lines.append(
                "developer_instructions = "
                + _toml_string(self._cacheable_developer_prompt)
            )

        # Keep the configured model capacity available, but trigger Codex's
        # native summarizing compactor at the configured fraction of it. This is
        # a compaction threshold, NOT a hard context-window cap.
        if self._max_context_tokens > 0:
            ratio = min(
                1.0,
                max(0.05, float(self._compaction_threshold_ratio or 0.50)),
            )
            compact_at = max(1, int(self._max_context_tokens * ratio))
            config_lines.append(
                f"model_auto_compact_token_limit = {compact_at}"
            )

        # Shared-MCP verifiers have no local/picklable tools, but the shared URL is
        # the effective tool surface and must not trigger the no-tools instruction.
        instructions_text = _codex_tool_instructions(
            sub_action=self._sub_action,
            shared_mcp_url=self._runtime_env_value("CHACK_CODEX_MCP_URL"),
            has_configured_tools=self._has_configured_tools(),
        )
        config_lines.append(f"instructions = {_toml_string(instructions_text)}")
        # Codex adds these to every request, yet a headless run never uses them:
        # no one answers user-input requests, there are no skills (including
        # the working directory's .agents/skills and .codex/skills) or approval
        # prompts, and no collaboration modes. Dropping them saves ~2.5k tokens
        # per model request. Dotted keys, so they stay ahead of the first table.
        config_lines.extend(_CODEX_UNUSED_PROMPT_PARTS_OFF)
        chack_mcp_startup_timeout = int(
            self._runtime_env_value("CHACK_CODEX_MCP_STARTUP_TIMEOUT_SECONDS", "120")
            or "120"
        )
        playwright_mcp_startup_timeout = int(
            self._runtime_env_value(
                "CHACK_CODEX_PLAYWRIGHT_MCP_STARTUP_TIMEOUT_SECONDS",
                str(chack_mcp_startup_timeout),
            )
            or str(chack_mcp_startup_timeout)
        )
        if self._uses_gateway_route and self._gateway_provider_toml:
            config_lines.append(self._gateway_provider_toml)
        chack_mcp_tool_timeout = int(
            self._runtime_env_value("CHACK_MCP_TOOL_TIMEOUT_SECONDS", "3600") or "3600"
        )
        chack_shared_mcp_url = self._runtime_env_value("CHACK_CODEX_MCP_URL").strip()
        if chack_shared_mcp_url:
            # Point every codex agent at ONE shared streamable-HTTP MCP server (e.g. a
            # host-process server that holds a shared queue / board), instead of each
            # agent spawning its own stdio server. The shared server is itself the tool
            # source, so it must be configured even when the local allowed-tools list is
            # intentionally empty (for example, a consumer's non-picklable remote tools).
            shared_mcp_lines = [
                "",
                '[mcp_servers.chack_tools]',
                f"url = {_toml_string(chack_shared_mcp_url)}",
            ]
            bearer_env = (
                self._runtime_env_value("CHACK_CODEX_MCP_BEARER_TOKEN_ENV").strip()
                or "CHACK_CODEX_MCP_BEARER_TOKEN"
            )
            shared_mcp_lines.append(f"bearer_token_env_var = {_toml_string(bearer_env)}")
            shared_mcp_lines.extend(
                [
                    "required = true",
                    f"startup_timeout_sec = {chack_mcp_startup_timeout}",
                    f"tool_timeout_sec = {chack_mcp_tool_timeout}",
                ]
            )
            config_lines.extend(shared_mcp_lines)
        elif self._has_configured_tools():
            config_lines.extend(
                [
                    "",
                    '[mcp_servers.chack_tools]',
                    f"command = {_toml_string(python_cmd)}",
                    f"args = {args_toml}",
                    f"env_vars = {env_vars_toml}",
                    "required = true",
                    f"startup_timeout_sec = {chack_mcp_startup_timeout}",
                    f"tool_timeout_sec = {chack_mcp_tool_timeout}",
                ]
            )
        else:
            _LOGGER.info(
                "Skipping Codex chack_tools MCP server because this agent has no tools."
            )
        if self._fallback_web_mcp_url and (
            chack_shared_mcp_url or self._has_configured_tools()
        ):
            config_lines.extend(
                [
                    "",
                    f"[mcp_servers.{FALLBACK_WEB_MCP_SERVER}]",
                    f"url = {_toml_string(self._fallback_web_mcp_url)}",
                    f"startup_timeout_sec = {chack_mcp_startup_timeout}",
                    "tool_timeout_sec = 120",
                ]
            )
        if self._playwright_mcp_enabled():
            playwright_server = playwright_mcp_server_config()
            playwright_args_toml = "[" + ", ".join(
                _toml_string(v) for v in list(playwright_server.get("args") or [])
            ) + "]"
            config_lines.extend(
                [
                    "",
                    "[mcp_servers.playwright]",
                    f"command = {_toml_string(str(playwright_server['command']))}",
                    f"args = {playwright_args_toml}",
                    f"startup_timeout_sec = {playwright_mcp_startup_timeout}",
                    "tool_timeout_sec = 180",
                ]
            )
        catalog_path = self._write_single_agent_model_catalog(codex_home)
        if catalog_path:
            # A top-level key: it must precede the first table.
            config_lines.insert(1, f"model_catalog_json = {_toml_string(catalog_path)}")
        config_body = "\n".join(config_lines)
        with open(config_path, "w", encoding="utf-8") as handle:
            handle.write(config_body + "\n")
        os.chmod(config_path, 0o600)

    def _write_single_agent_model_catalog(self, codex_home: str) -> str:
        """Write the CLI's model catalog with multi-agent mode off; return its path.

        Chack runs are single non-interactive agents, but the catalog puts
        current models in multi-agent mode, which adds agent-management tools
        and instructions independently of the CLI feature switch.
        Returns "" (catalog untouched) when the CLI cannot
        list its catalog or the model is not in it, so no model loses its
        real settings.
        """
        path = os.path.join(codex_home, "model_catalog.json")
        if os.path.isfile(path):
            return path
        catalog = _codex_single_agent_catalog(
            getattr(self, "_codex_path", ""),
            codex_home,
            self._model_name,
            file_tools=not self._disable_native_file_tools,
        )
        if catalog is None:
            return ""
        try:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(catalog, handle)
        except OSError as exc:
            _LOGGER.warning("Could not write the Codex model catalog: %s", exc)
            return ""
        return path

    def _write_codex_explicit_mcp_env(self, env: dict[str, str]) -> None:
        """Persist the isolated stdio MCP child's finalized environment.

        ``env_vars`` remains in the generated config for compatibility, while
        this explicit table makes file-backed dynamic tool payloads and their
        model/session metadata deterministic across Codex CLI versions.
        """
        if (
            not self._codex_home
            or not self._has_configured_tools()
            or self._runtime_env_value("CHACK_CODEX_MCP_URL").strip()
        ):
            return
        config_path = os.path.join(self._codex_home, "config.toml")
        try:
            with open(config_path, "r", encoding="utf-8") as handle:
                body = handle.read()
        except FileNotFoundError:
            return
        marker = "# chack: explicit per-run MCP environment"
        body = body.split(marker, 1)[0].rstrip()
        names = tuple(getattr(self, "_codex_mcp_env_var_names", ()) or ())
        lines = [body, "", marker, "[mcp_servers.chack_tools.env]"]
        for name in names:
            value = env.get(name)
            if value is None:
                continue
            lines.append(f"{name} = {json.dumps(str(value), ensure_ascii=False)}")
        temporary_path = f"{config_path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(temporary_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        os.chmod(temporary_path, 0o600)
        os.replace(temporary_path, config_path)

    def _pin_codex_workdir_untrusted(self, exec_cwd: str) -> None:
        """Mark the launch directory untrusted in the isolated config.toml.

        A ``codex exec --dangerously-bypass-approvals-and-sandbox`` run in a
        directory with no ``[projects]`` entry records it (or its git root)
        as ``trust_level = "trusted"``, and from the next launch on Codex
        loads that project's ``.codex/config.toml`` (instructions, MCP
        servers, model providers, notify commands) and AGENTS.md. The
        directory is usually a repository under audit, so it is pinned as
        untrusted before every launch; the bypass flag still governs
        approvals and sandboxing. Trust entries left by earlier launches are
        dropped.
        """
        if not self._codex_home or not exec_cwd:
            return
        config_path = os.path.join(self._codex_home, "config.toml")
        try:
            with open(config_path, "r", encoding="utf-8") as handle:
                body = handle.read()
        except FileNotFoundError:
            return
        updated = _codex_config_with_untrusted_workdir(body, exec_cwd)
        if updated == body:
            return
        temporary_path = f"{config_path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(temporary_path, "w", encoding="utf-8") as handle:
            handle.write(updated)
        os.chmod(temporary_path, 0o600)
        os.replace(temporary_path, config_path)

    def _write_codex_auth(self, codex_home: str) -> None:
        if self._use_existing_codex_auth_file:
            if not self._existing_codex_auth_file:
                return
            auth_path = os.path.join(codex_home, "auth.json")
            shutil.copyfile(self._existing_codex_auth_file, auth_path)
            try:
                os.chmod(auth_path, 0o600)
            except OSError:
                pass
            return
        if self._uses_gateway_route or not self._use_codex_access_token:
            self._remove_codex_auth_file()
            return
        auth_path = os.path.join(codex_home, "auth.json")
        auth_payload = self._build_codex_chatgpt_auth_payload(self._codex_access_token)
        with open(auth_path, "w", encoding="utf-8") as handle:
            json.dump(auth_payload, handle, ensure_ascii=False)
            handle.write("\n")

    def _remove_codex_auth_file(self) -> None:
        if not self._codex_home:
            return
        auth_path = os.path.join(self._codex_home, "auth.json")
        try:
            os.remove(auth_path)
        except FileNotFoundError:
            return

    @staticmethod
    def _build_codex_chatgpt_auth_payload(access_token: str) -> dict[str, Any]:
        claims = CodexExecutor._decode_jwt_claims(access_token)
        auth_claims = claims.get("https://api.openai.com/auth")
        if not isinstance(auth_claims, dict):
            auth_claims = {}
        account_id = str(auth_claims.get("chatgpt_account_id", "") or "").strip()
        if not account_id:
            raise ValueError(
                "CODEX_ACCESS_TOKEN is missing chatgpt_account_id in JWT claims and cannot be used for Codex ChatGPT auth."
            )
        return {
            "auth_mode": "chatgpt",
            "OPENAI_API_KEY": None,
            "tokens": {
                "id_token": access_token,
                "access_token": access_token,
                "refresh_token": "",
                "account_id": account_id,
            },
            "last_refresh": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }

    @staticmethod
    def _decode_jwt_claims(token: str) -> dict[str, Any]:
        raw = str(token or "").strip()
        parts = raw.split(".")
        if len(parts) != 3 or not parts[1]:
            raise ValueError("CODEX_ACCESS_TOKEN is not a valid JWT.")
        payload = parts[1]
        payload += "=" * (-len(payload) % 4)
        try:
            decoded = base64.urlsafe_b64decode(payload.encode("ascii"))
            parsed = json.loads(decoded.decode("utf-8"))
        except Exception as exc:
            raise ValueError("Failed to decode CODEX_ACCESS_TOKEN JWT claims.") from exc
        if not isinstance(parsed, dict):
            raise ValueError("CODEX_ACCESS_TOKEN JWT payload is not a JSON object.")
        return parsed

    def _playwright_mcp_enabled(self) -> bool:
        try:
            cfg = json.loads(self._tools_config_json or "{}")
        except Exception:
            cfg = {}
        if not isinstance(cfg, dict):
            cfg = {}
        return bool(cfg.get("playwright_enabled")) and playwright_mcp_is_available()

    def _write_output_schema_file(self, codex_home: str) -> None:
        self._output_schema_path = None
        # Codex CLI structured output accepts only strict schemas: every
        # property must be required. A non-strict Chack schema intentionally
        # models patch objects whose omitted fields remain unchanged, so
        # passing it through --output-schema causes an API-level 400 before the
        # model can run. Let Chack's normal JSON extraction/schema validation
        # handle these responses instead.
        if not self._output_schema_strict:
            return
        raw = str(self._output_schema_json or "").strip()
        if not raw:
            return
        try:
            schema_obj = json.loads(raw)
        except Exception:
            return
        if not isinstance(schema_obj, dict):
            return
        schema_obj = self._normalize_codex_output_schema(
            schema_obj,
            force_all_required=self._output_schema_strict,
        )
        path = os.path.join(codex_home, "output_schema.json")
        try:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(schema_obj, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            self._output_schema_path = path
        except Exception:
            self._output_schema_path = None

    @classmethod
    def _normalize_codex_output_schema(
        cls,
        schema: Any,
        *,
        force_all_required: bool = True,
    ) -> Any:
        if isinstance(schema, list):
            return [
                cls._normalize_codex_output_schema(
                    item,
                    force_all_required=force_all_required,
                )
                for item in schema
            ]
        if not isinstance(schema, dict):
            return schema

        normalized = {
            key: cls._normalize_codex_output_schema(
                value,
                force_all_required=force_all_required,
            )
            for key, value in schema.items()
        }
        properties = normalized.get("properties")
        if isinstance(properties, dict):
            normalized["properties"] = {
                str(key): cls._normalize_codex_output_schema(
                    value,
                    force_all_required=force_all_required,
                )
                for key, value in properties.items()
            }
            if force_all_required:
                normalized["required"] = list(normalized["properties"].keys())
            elif "required" in normalized:
                declared = normalized.get("required")
                normalized["required"] = (
                    [
                        str(key)
                        for key in declared
                        if str(key) in normalized["properties"]
                    ]
                    if isinstance(declared, list)
                    else []
                )
            normalized.setdefault("additionalProperties", False)
        elif "required" in normalized:
            normalized.pop("required", None)
        for union_key in ("anyOf", "allOf", "oneOf"):
            if isinstance(normalized.get(union_key), list):
                normalized[union_key] = [
                    cls._normalize_codex_output_schema(
                        item,
                        force_all_required=force_all_required,
                    )
                    for item in normalized[union_key]
                ]
        if isinstance(normalized.get("items"), dict):
            normalized["items"] = cls._normalize_codex_output_schema(
                normalized["items"],
                force_all_required=force_all_required,
            )
        return normalized

    @staticmethod
    def _parse_event_line(line: str) -> Optional[dict[str, Any]]:
        raw = str(line or "").strip()
        if not raw or not raw.startswith("{"):
            return None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, dict):
            return None
        return parsed

    @classmethod
    def _extract_message_text(cls, payload: Any) -> str:
        text = cls._extract_text_candidate(payload)
        return text.strip()

    @classmethod
    def _extract_text_candidate(cls, payload: Any) -> str:
        if payload is None:
            return ""
        if isinstance(payload, str):
            return payload
        if isinstance(payload, list):
            parts = [cls._extract_text_candidate(item) for item in payload]
            return "\n".join(part for part in parts if part).strip()
        if not isinstance(payload, dict):
            return ""

        direct_fields = (
            "text",
            "message",
            "content",
            "output_text",
            "final_text",
        )
        for field in direct_fields:
            value = payload.get(field)
            text = cls._extract_text_candidate(value)
            if text:
                return text

        for field in ("parts", "chunks", "content_parts"):
            value = payload.get(field)
            text = cls._extract_text_candidate(value)
            if text:
                return text

        if payload.get("type") in {"text", "output_text"}:
            value = payload.get("text") or payload.get("value")
            text = cls._extract_text_candidate(value)
            if text:
                return text

        if isinstance(payload.get("item"), dict):
            text = cls._extract_text_candidate(payload.get("item"))
            if text:
                return text

        return ""

    @staticmethod
    def _item_to_step(item: dict[str, Any]) -> Optional[ToolAction]:
        item_type = str(item.get("type", "") or "")

        if item_type == "command_execution":
            return ToolAction(
                tool="exec",
                tool_input={
                    "command": str(item.get("command", "") or ""),
                    "status": str(item.get("status", "") or ""),
                    "exit_code": item.get("exit_code"),
                },
            )
        if item_type == "web_search":
            return ToolAction(
                tool="search_google_web",
                tool_input={"query": str(item.get("query", "") or "")},
            )
        if item_type == "file_change":
            return ToolAction(
                tool="apply_patch",
                tool_input={
                    "status": str(item.get("status", "") or ""),
                    "changes": item.get("changes", []),
                },
            )
        if item_type == "mcp_tool_call":
            tool_name = str(item.get("tool", "") or "mcp_tool_call")
            tool_input = {
                "server": str(item.get("server", "") or ""),
                "arguments": item.get("arguments"),
                "status": str(item.get("status", "") or ""),
            }
            if "error" in item:
                tool_input["error"] = item.get("error")
            if "result" in item:
                tool_input["result"] = item.get("result")
            return ToolAction(
                tool=tool_name,
                tool_input=tool_input,
            )
        if item_type == "todo_list":
            return ToolAction(
                tool="task_steps_manager",
                tool_input={
                    "action": "update",
                    "items": item.get("items", []),
                },
            )
        return None

    @staticmethod
    def _log_tool_called(tool_name: str, tool_input: Any) -> None:
        try:
            log_event(
                "tool_called",
                payload={
                    "tool": tool_name,
                    "tool_input": tool_input,
                },
                task_session_id=current_session_id() or "",
                run_label=current_run_label() or "",
            )
        except Exception:
            pass

    @staticmethod
    def _sync_task_steps_manager(item: dict[str, Any]) -> None:
        try:
            if str(item.get("type", "") or "") != "mcp_tool_call":
                return
            if str(item.get("tool", "") or "").strip() != "task_steps_manager":
                return
            if str(item.get("status", "") or "").strip().lower() != "completed":
                return

            arguments = item.get("arguments")
            if not isinstance(arguments, dict):
                return

            session_id = str(current_session_id() or "").strip()
            if not session_id:
                return
            run_label = str(current_run_label() or "Run 1")

            raw_task_id = arguments.get("task_id")
            task_id: int | None = None
            if raw_task_id not in (None, ""):
                try:
                    task_id = int(raw_task_id)
                except Exception:
                    task_id = None

            TASK_STEPS_STORE.apply(
                session_id=session_id,
                run_label=run_label,
                action=str(arguments.get("action", "") or ""),
                task_id=task_id,
                text=str(arguments.get("text", "") or ""),
                status=str(arguments.get("status", "") or ""),
                tasks_text=str(arguments.get("tasks", "") or ""),
                notes=str(arguments.get("notes", "") or ""),
            )
        except Exception:
            pass


def _codex_gateway_provider_id(route: GatewayRoute) -> str:
    return "openrouter" if route.is_openrouter else "chack_gateway"


def _codex_gateway_header_env(route: GatewayRoute) -> dict[str, str]:
    """Header name -> environment variable holding its value (kept out of config.toml)."""

    if route.is_openrouter:
        known = {"HTTP-Referer": "OPENROUTER_HTTP_REFERER", "X-Title": "OPENROUTER_APP_NAME"}
        return {name: env for name, env in known.items() if route.headers.get(name)}
    return {
        name: f"LLM_GATEWAY_HEADER_{index}"
        for index, name in enumerate(sorted(route.headers))
    }


def _codex_gateway_env(config: ChackConfig, route: GatewayRoute) -> dict[str, str]:
    env = gateway_subprocess_env(config, route)
    for name, env_name in _codex_gateway_header_env(route).items():
        env[env_name] = route.headers[name]
    return env


_CODEX_UNTRUSTED_WORKDIR_MARKER = "# chack: the launch directory is untrusted"
_CODEX_PROJECT_TABLE_RE = re.compile(
    r"^\[projects\.[^\n]*\]\n(?:[A-Za-z_][A-Za-z0-9_]*[ \t]*=[^\n]*(?:\n|$))*",
    re.MULTILINE,
)


def _codex_config_with_untrusted_workdir(body: str, exec_cwd: str) -> str:
    """Return config.toml text whose only project entry marks exec_cwd untrusted."""
    body = body.replace(_CODEX_UNTRUSTED_WORKDIR_MARKER + "\n", "")
    body = _CODEX_PROJECT_TABLE_RE.sub("", body).rstrip()
    paths: list[str] = []
    for candidate in (os.path.abspath(exec_cwd), os.path.realpath(exec_cwd)):
        if candidate not in paths:
            paths.append(candidate)
    lines = [body, "", _CODEX_UNTRUSTED_WORKDIR_MARKER]
    for path in paths:
        lines.extend([f"[projects.{json.dumps(path)}]", 'trust_level = "untrusted"'])
    return "\n".join(lines) + "\n"


# Retries Codex makes after a gateway request (or a dropped answer stream)
# fails with a 5xx, a timeout or a connection error; its own defaults
# (codex-rs model-provider-info DEFAULT_REQUEST_MAX_RETRIES / DEFAULT_STREAM_MAX_RETRIES).
CODEX_REQUEST_MAX_RETRIES = 4
CODEX_STREAM_MAX_RETRIES = 5


def _codex_gateway_provider_toml(route: GatewayRoute) -> str:
    def _toml_string(value: str) -> str:
        return json.dumps(str(value))

    provider_id = _codex_gateway_provider_id(route)
    lines = [
        f"model_provider = {_toml_string(provider_id)}",
    ]
    if route.context_window > 0:
        # Codex has no metadata for gateway model names; without the window
        # it assumes a default and compacts at the wrong point.
        lines.append(f"model_context_window = {int(route.context_window)}")
    lines.extend(
        [
            "",
            f"[model_providers.{provider_id}]",
            f"name = {_toml_string(route.display_name)}",
            f"base_url = {_toml_string(route.base_url)}",
            f"env_key = {_toml_string(route.api_key_env)}",
            'wire_api = "responses"',
            "requires_openai_auth = false",
            "supports_websockets = false",
            # Codex retries 5xx answers, timeouts and dropped connections with
            # jittered backoff; pin its allowance so a default change cannot drop it.
            f"request_max_retries = {CODEX_REQUEST_MAX_RETRIES}",
            f"stream_max_retries = {CODEX_STREAM_MAX_RETRIES}",
        ]
    )
    header_env = _codex_gateway_header_env(route)
    if header_env:
        lines.append(f"[model_providers.{provider_id}.env_http_headers]")
        lines.extend(
            f"{_toml_string(name)} = {_toml_string(env_name)}"
            for name, env_name in header_env.items()
        )
    return "\n".join(lines)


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
) -> CodexExecutor:
    try:
        _LOGGER.debug(
            "codex build_executor: memory_summary_max_chars=%s (not used in this backend)",
            int(memory_summary_max_chars),
        )
    except Exception:
        _LOGGER.debug(
            "codex build_executor: memory_summary_max_chars provided (unable to coerce to int in debug log)"
        )

    def _existing_codex_auth_file() -> str:
        candidates = []
        configured_home = str(os.environ.get("CODEX_HOME", "") or "").strip()
        if configured_home:
            candidates.append(os.path.join(configured_home, "auth.json"))
        candidates.append(os.path.join(os.path.expanduser("~"), ".codex", "auth.json"))
        for candidate in candidates:
            try:
                if os.path.isfile(candidate) and os.path.getsize(candidate) > 0:
                    return candidate
            except OSError:
                continue
        return ""

    def _extract_tool_names(items: list[Any] | None) -> list[str]:
        names: list[str] = []
        seen: set[str] = set()
        for tool in items or []:
            name = str(getattr(tool, "name", "") or getattr(tool, "__name__", "") or "").strip()
            if not name or name in seen:
                continue
            seen.add(name)
            names.append(name)
        return names

    serialized_tools_override_b64 = ""
    serialized_tools_append_b64 = ""
    serialized_tools_override_names_json = ""
    serialized_tools_append_names_json = ""
    try:
        serialized_tools_override_b64 = serialize_tools_payload(tools_override)
    except Exception as exc:
        override_names = _extract_tool_names(tools_override)
        management_names = {
            "run_researchers_batch",
            "start_researchers_async",
            "list_researcher_jobs",
            "get_researcher_task",
            "poll_researchers_async",
            "get_researcher_result",
            "cancel_researcher_task",
            "retry_researcher_task",
            "cancel_researchers_async",
        }
        if not (set(override_names) & management_names):
            raise
        serialized_tools_override_names_json = json.dumps(override_names, ensure_ascii=False)
        _LOGGER.info(
            "Using MCP name-based reconstruction for researcher administrator tools after closure serialization failed: %s",
            type(exc).__name__,
        )
    try:
        serialized_tools_append_b64 = serialize_tools_payload(tools_append)
    except Exception:
        raise
    model_provider = str(config.model.provider or "").strip()
    if not model_provider:
        raise ValueError("model.provider must be defined in config")

    configured_tools: list[Any] | None = None

    def _configured_base_tools() -> list[Any]:
        nonlocal configured_tools
        if configured_tools is None:
            base_toolset = AgentsToolset(
                config.tools,
                model_provider=model_provider,
                default_model=config.model.primary,
                social_network_model=config.model.social_network,
                scientific_model=config.model.scientific,
                websearcher_model=config.model.websearcher,
                business_model=config.model.business,
                product_model=config.model.product,
                travel_model=config.model.travel,
                legal_model=config.model.legal,
                data_statistics_model=config.model.data_statistics,
                news_media_model=config.model.news_media,
                knowledge_graph_model=config.model.knowledge_graph,
                religious_model=config.model.religious,
                cli_model=config.model.cli,
                subchack_model=config.model.subchack,
                researcher_administrator_model=config.model.researcher_administrator,
                social_network_max_turns=config.model.social_network_max_turns,
                scientific_max_turns=config.model.scientific_max_turns,
                websearcher_max_turns=config.model.websearcher_max_turns,
                business_max_turns=config.model.business_max_turns,
                product_max_turns=config.model.product_max_turns,
                travel_max_turns=config.model.travel_max_turns,
                legal_max_turns=config.model.legal_max_turns,
                data_statistics_max_turns=config.model.data_statistics_max_turns,
                news_media_max_turns=config.model.news_media_max_turns,
                knowledge_graph_max_turns=config.model.knowledge_graph_max_turns,
                religious_max_turns=config.model.religious_max_turns,
                cli_max_turns=config.model.cli_max_turns,
                subchack_max_turns=config.model.subchack_max_turns,
                researcher_administrator_max_turns=config.model.researcher_administrator_max_turns,
                self_critique_enabled=bool(getattr(config.agent, "self_critique_enabled", False)),
                self_critique_rounds=int(getattr(config.agent, "self_critique_rounds", 0) or 0),
            )
            configured_tools = list(base_toolset.tools)
        return list(configured_tools)

    if tools_override is not None:
        run_tools = list(tools_override)
    elif tools_append:
        run_tools = _configured_base_tools() + list(tools_append)
    else:
        run_tools = _configured_base_tools()
    allowed_tool_names = _extract_tool_names(run_tools)

    native_task_planning_backend = (
        "codex"
        if bool(getattr(config.tools, "task_steps_manager_enabled", True))
        else ""
    )
    # Never transport the Chack task manager into Codex. Even explicit tool
    # overrides map to Codex's native update_plan prompt/callback path instead.
    allowed_tool_names = [
        name for name in (allowed_tool_names or []) if name != "task_steps_manager"
    ]

    has_task_steps_manager_tool = False
    require_task_steps_manager_init_first = bool(
        getattr(config.agent, "require_task_steps_manager_init_first", True)
        and has_task_steps_manager_tool
    )
    # chack's ``exec`` tool is the run's only shell, whether or not the
    # config enables it.
    disable_native_shell = True
    # Codex's own web search is on unless the config turns it off.
    disable_native_web_search = not bool(
        getattr(config.tools, "native_web_search_enabled", True)
    )
    if str(os.environ.get("CHACK_DISABLE_CODEX_NATIVE_WEB", "") or "").strip().lower() in {"1", "true", "yes", "on"}:
        disable_native_web_search = True

    route = get_gateway_route(config)
    uses_gateway_route = route is not None
    if uses_gateway_route:
        # Codex's web_search is a tool hosted by OpenAI's API; gateways reject
        # or silently drop it, so the model must not be offered it.
        disable_native_web_search = True
    explicit_api_key_type = str(
        getattr(config.model, "api_key_type", "") or ""
    ).strip().lower()
    explicitly_use_openai_api = explicit_api_key_type in {"openai", "openai_api"}
    explicitly_use_codex_token = explicit_api_key_type in {"codex", "codex_token"}
    fallback_openai_api_key = (
        str(config.credentials.openai_api_key or "").strip()
        or os.environ.get("OPENAI_API_KEY", "").strip()
    )
    codex_access_token = (
        str(getattr(config.credentials, "codex_access_token", "") or "").strip()
        or os.environ.get("CODEX_ACCESS_TOKEN", "").strip()
    )
    if explicitly_use_openai_api:
        codex_access_token = ""
    elif explicitly_use_codex_token:
        # A selected account token is authoritative. Do not silently bill a
        # different OpenAI API credential if that token fails.
        fallback_openai_api_key = ""
    existing_codex_auth_file = "" if uses_gateway_route else _existing_codex_auth_file()
    if explicitly_use_openai_api:
        existing_codex_auth_file = ""
    if not codex_access_token and not existing_codex_auth_file:
        # Without a Codex (ChatGPT) login the hosted web search tool fails.
        disable_native_web_search = True
    codex_api_key = route.api_key if route is not None else (codex_access_token or fallback_openai_api_key)
    if not codex_api_key and not existing_codex_auth_file:
        raise ValueError(
            f"{route.api_key_env} is required for gateway-routed Codex models"
            if route is not None
            else "CODEX_ACCESS_TOKEN, OPENAI_API_KEY, or Codex auth.json is required when model.provider=codex"
        )

    configured_codex_path = os.environ.get("CODEX_PATH", "").strip() or "codex"
    codex_path = shutil.which(configured_codex_path) or configured_codex_path
    web_search_wanted = web_search_enabled(config) and str(
        os.environ.get("CHACK_DISABLE_CODEX_NATIVE_WEB", "") or ""
    ).strip().lower() not in {"1", "true", "yes", "on"}


    return CodexExecutor(
        _conversation=[],
        _memory_limit=memory_max_messages,
        _memory_reset_to=memory_reset_to_messages,
        _base_system_prompt=system_prompt,
        _model_name=str(route.model_name if route is not None else config.model.primary),
        _max_turns=int(max_turns or 0),
        _codex_path=codex_path,
        _openai_api_key=codex_api_key,
        _fallback_openai_api_key=fallback_openai_api_key,
        _codex_access_token=codex_access_token,
        _use_codex_access_token=bool(codex_access_token) and not uses_gateway_route,
        _use_existing_codex_auth_file=bool(existing_codex_auth_file) and not codex_access_token and not uses_gateway_route,
        _existing_codex_auth_file=existing_codex_auth_file,
        _tools_config_json=json.dumps(getattr(config.tools, "__dict__", {}), ensure_ascii=False),
        _allowed_tools_json=json.dumps(allowed_tool_names, ensure_ascii=False)
        if allowed_tool_names is not None
        else "",
        _serialized_tools_override_b64=serialized_tools_override_b64,
        _serialized_tools_append_b64=serialized_tools_append_b64,
        _model_provider=model_provider,
        _default_model=str(config.model.primary or ""),
        _social_network_model=str(config.model.social_network or ""),
        _scientific_model=str(config.model.scientific or ""),
        _websearcher_model=str(config.model.websearcher or ""),
        _business_model=str(config.model.business or ""),
        _product_model=str(config.model.product or ""),
        _travel_model=str(config.model.travel or ""),
        _legal_model=str(config.model.legal or ""),
        _data_statistics_model=str(config.model.data_statistics or ""),
        _news_media_model=str(config.model.news_media or ""),
        _knowledge_graph_model=str(config.model.knowledge_graph or ""),
        _religious_model=str(config.model.religious or ""),
        _cli_model=str(config.model.cli or ""),
        _subchack_model=str(config.model.subchack or ""),
        _researcher_administrator_model=str(config.model.researcher_administrator or ""),
        _sub_action=str(getattr(config.agent, "sub_action", "") or ""),
        _social_network_max_turns=int(config.model.social_network_max_turns or 30),
        _scientific_max_turns=int(config.model.scientific_max_turns or 30),
        _websearcher_max_turns=int(config.model.websearcher_max_turns or 30),
        _business_max_turns=int(config.model.business_max_turns or 30),
        _product_max_turns=int(config.model.product_max_turns or 30),
        _travel_max_turns=int(config.model.travel_max_turns or 40),
        _legal_max_turns=int(config.model.legal_max_turns or 30),
        _data_statistics_max_turns=int(config.model.data_statistics_max_turns or 30),
        _news_media_max_turns=int(config.model.news_media_max_turns or 30),
        _knowledge_graph_max_turns=int(config.model.knowledge_graph_max_turns or 30),
        _religious_max_turns=int(config.model.religious_max_turns or 30),
        _cli_max_turns=int(config.model.cli_max_turns or 30),
        _subchack_max_turns=int(config.model.subchack_max_turns or 30),
        _researcher_administrator_max_turns=int(config.model.researcher_administrator_max_turns or 100),
        _thinking_effort=normalize_thinking_effort(config.agent.thinking_effort),
        _self_critique_enabled=bool(getattr(config.agent, "self_critique_enabled", False)),
        _self_critique_rounds=int(getattr(config.agent, "self_critique_rounds", 0) or 0),
        _min_tools_used=max(0, int(config.tools.min_tools_used or 0)),
        _max_tools_used=max(0, int(config.tools.max_tools_used or 0)),
        _require_task_steps_manager_init_first=require_task_steps_manager_init_first,
        _output_schema_json=(
            json.dumps(getattr(config.agent, "output_schema_json", None), ensure_ascii=False, indent=2)
            if getattr(config.agent, "output_schema_json", None)
            else ""
        ),
        _native_task_planning_backend=native_task_planning_backend,
        _require_native_plan_first=bool(
            native_task_planning_backend
            and getattr(config.agent, "require_task_steps_manager_init_first", True)
        ),
        _output_schema_strict=bool(
            getattr(config.agent, "output_schema_strict", True)
        ),
        _max_context_tokens=int(getattr(config.model, "max_context_tokens", 0) or 0),
        _compaction_threshold_ratio=float(
            getattr(config.agent, "compaction_threshold_ratio", 0.50) or 0.50
        ),
        _uses_gateway_route=uses_gateway_route,
        _gateway_provider_toml=_codex_gateway_provider_toml(route) if route is not None else "",
        _gateway_env_json=(
            json.dumps(_codex_gateway_env(config, route), sort_keys=True)
            if route is not None
            else ""
        ),
        _disable_native_shell=disable_native_shell,
        # A run without chack's exec gets no host file access either.
        _disable_native_file_tools="exec" not in allowed_tool_names,
        _disable_native_web_search=disable_native_web_search,
        _fallback_web_mcp_url=(
            fallback_web_mcp_url()
            if web_search_wanted and disable_native_web_search and keyless_web_search_enabled(config)
            else ""
        ),
        _runtime_env_json=json.dumps(
            {
                "CHACK_EXEC_TIMEOUT": str(config.tools.exec_timeout_seconds),
                "CHACK_EXEC_MAX_OUTPUT": str(config.tools.exec_max_output_chars),
                **(
                    {"CHACK_EXEC_CWD": str(config.tools.exec_cwd)}
                    if str(getattr(config.tools, "exec_cwd", "") or "").strip()
                    else {}
                ),
                **{
                    str(key): str(value)
                    for key, value in (config.env or {}).items()
                    if value is not None
                },
                **exec_env_of(config),
            },
            ensure_ascii=False,
        ),
        _serialized_tools_override_names_json=serialized_tools_override_names_json,
        _serialized_tools_append_names_json=serialized_tools_append_names_json,
        _tool_argument_shapes_json=json.dumps(tool_argument_shapes(run_tools), ensure_ascii=False),
    )
