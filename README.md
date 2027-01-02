# chack-agent

`chack-agent` is the shared agent runtime used by Naxus. It provides one Python API over OpenAI, OpenRouter, Codex CLI, Claude Code, Gemini CLI, Kimi Code CLI, Qwen Code CLI, GitHub Copilot CLI, and LangGraph, with configurable tools, sessions, budgets, structured output, and usage accounting.

AISecurityAuditor and Dynamic-AIgent install the `master` branch directly. Keep `master` compatible and green because downstream runs receive merged changes without advancing a version pin.

## Install

```bash
pip install chack-agent
```

Python 3.10 or newer is required.

CLI backends also require their provider command on `PATH`: `codex`, `claude`, `gemini`, `kimi`, `qwen`, `copilot`, or `opencode`. Pin the Gemini CLI and opencode versions Chack is tested with: `npm i -g @google/gemini-cli@0.67.0` (set `GEMINI_CLI_PATH` when it is not on `PATH`) and `npm i -g opencode-ai@1.19.5` (set `OPENCODE_CLI_PATH` when it is not on `PATH`). Kimi Code 2.5.3 and Qwen Code 0.27.2 were exercised with `npm i -g @moonshot-ai/kimi-code@2.5.3 @qwen-code/qwen-code@0.27.2`; both require Node.js 22.19 or newer. The Python package includes Playwright, but browser-backed tools require an installed Chromium binary:

```bash
python -m playwright install chromium
```

## Configure an agent

The recommended configuration is YAML. `system_prompt`, `agent.primary`, `agent.provider`, `agent.main_action`, and `agent.sub_action` are required. Model, session, and run settings share one flat `agent` section; legacy top-level `model` and `session` sections are rejected.

```yaml
system_prompt: |
  You are a repository reviewer. Inspect the supplied code and return an evidence-based result.

user_prompt: |
  Review {repository_path} for the requested issue.

agent:
  primary: gpt-5.4
  provider: codex
  thinking_effort: high
  max_turns: 50
  max_context_tokens: 250000
  main_action: repository_review
  sub_action: inspect
  max_runtime_minutes: 60
  max_cost_usd: 5
  output_schema_file: output.schema.json
  answer_repair_max_turns: 0  # 0 = model default; 1-3 override

tools:
  task_steps_manager_enabled: false
  exec_enabled: true
  exec_cwd: /path/to/repository
  min_tools_used: 0

credentials:
  codex_access_token: ${CODEX_ACCESS_TOKEN}

logging:
  level: INFO
```

Model aliases such as `OPENAI_BEST_QUALITY` resolve through the central model aliases Lambda, which also publishes each tier's thinking effort. Set `thinking_effort: preset` (also accepted for `<role>_thinking_effort` and per-tool `thinking_effort`) to use the effort the Lambda assigns to that agent's model alias; `resolve_thinking_effort_alias()` returns it for other callers. `preset` with a concrete model name is rejected.

Environment placeholders use `${NAME}`. A prompt may contain `$$TOOLS$$`; Chack replaces it with `tools_prompt_file`, which defaults to `TOOLS.md`, `TOOLS_TELEGRAM.md`, or `TOOLS_DISCORD.md` according to the integration configured by the caller.

Run the configured agent with a stable logical session ID:

```python
from chack_agent import Chack

agent = Chack("chack.yaml")
result = agent.run(
    session_id="review-001",
    text="",
    prompt_variables_override={"repository_path": "/path/to/repository"},
)

print(result.output)
print(result.total_cost, result.tool_counts)
```

When `text` is empty, Chack renders `user_prompt`. Template values can come from fields on `context`, `prompt_variables_override`, or `user_prompt_variables` mappings that reference `context.<field>` and `env.<NAME>`.

## Providers

Set `agent.provider` to one of these values:

| Provider | Runtime | Main credential |
| --- | --- | --- |
| `openai` | OpenAI Responses through `openai-agents` | `OPENAI_API_KEY` |
| `openrouter` | OpenRouter Responses through `openai-agents` | `OPENROUTER_API_KEY` |
| `codex` | Codex CLI, with a direct Responses path for eligible no-tool GPT-5.6+ runs | `CODEX_ACCESS_TOKEN` or `OPENAI_API_KEY` |
| `claude` | Claude Code CLI | `ANTHROPIC_API_KEY` or `CLAUDE_API_KEY` |
| `gemini` | Gemini CLI | `GEMINI_API_KEY`, `GOOGLE_API_KEY`, or `LLM_GATEWAY_API_KEY` for a gateway that serves the Gemini API |
| `copilot` | GitHub Copilot CLI | `COPILOT_GITHUB_TOKEN` or existing CLI authentication |
| `opencode` | opencode CLI (`opencode run`) with the model from any key type | `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, or `LLM_GATEWAY_API_KEY` |
| `kimi` | Current Kimi Code CLI (`kimi -p`), not the older Python `kimi-cli` | `KIMI_API_KEY` or `LLM_GATEWAY_API_KEY` |
| `qwen` | Qwen Code CLI (`qwen -p`) | `QWEN_API_KEY` plus `QWEN_BASE_URL`, or `LLM_GATEWAY_API_KEY` |
| `langgraph` | LangGraph with an OpenRouter or gateway `ChatOpenAI` transport | `OPENROUTER_API_KEY` or `LLM_GATEWAY_API_KEY` |
| `gateway` | Responses API of a custom LLM gateway through `openai-agents` | `LLM_GATEWAY_API_KEY` |

On POSIX, the Codex backend writes CLI stdout and stderr to a private, unlinked regular file and tails complete JSON lines as the process runs. This keeps large events readable when the CLI sets stdout nonblocking; process deadlines, silence checks, cancellation, and usage reporting still run during the tail.

Aliases are normalized when configuration loads. Unsupported providers and unsupported thinking-effort values for known models fail early. The accepted common effort vocabulary is `none`, `minimal`, `low`, `medium`, `high`, `xhigh`/`extra_high`, and `max`; each backend maps supported values to its native control.

`api_key_type` picks the key a backend uses. With `api_key_type: openrouter`, `codex` and `claude` still run their CLIs, against OpenRouter with `OPENROUTER_API_KEY`: Codex through a Responses model provider, Claude Code through `ANTHROPIC_BASE_URL=https://openrouter.ai/api`. Model names are mapped to OpenRouter IDs (`claude-sonnet-5-5` becomes `anthropic/claude-sonnet-5.5`) and priced from the OpenRouter table.

`opencode` runs the opencode CLI with a private config per session: OpenAI keys use the Responses API, Anthropic keys the Messages API, OpenRouter its own provider, and a gateway the Messages API for Claude models, the Responses API for OpenAI models and Chat Completions for the rest. `agent.thinking_effort` becomes the model's reasoning effort or adaptive thinking. Chack tools run over MCP. The agent prompt states the `chack_tools_` prefix once and the tool schemas supply the individual names. Native shell, question, sub-agent, skill and todo tools are denied. Chack's `exec` is the only shell. opencode cannot use Codex or Claude Code subscription tokens. opencode 2 runs `opencode run` on one background service shared by every run, so Chack passes `--standalone` (a private server per run) to each opencode that offers it in `opencode run --help`; opencode 1 always uses a private server.

`kimi` and `qwen` use private CLI homes and empty launch workspaces. Their native shell and file tools are removed; Chack tools are provided over MCP, and `tools.exec_enabled` controls the only host shell. Both resume saved CLI sessions. Kimi uses its API key directly or a gateway's OpenAI-compatible API; Qwen needs an explicit OpenAI-compatible `QWEN_BASE_URL` with its direct key. For either CLI, set `api_key_type: gateway`, `LLM_GATEWAY_BASE_URL`, and `LLM_GATEWAY_API_KEY` to use a gateway model. CLI paths can be overridden with `KIMI_CLI_PATH` and `QWEN_CLI_PATH`. See [the CLI compatibility guide](docs/code-cli-compatibility.md).

See [the backend guide](chack_agent/backends/README.md) for transport, memory, compaction, and guardrail differences.

### Custom LLM gateways

A gateway is any service that serves vendor models behind one key through the OpenAI Responses API and, for Claude Code, the Anthropic Messages API: LiteLLM, Portkey, Kong, Cloudflare AI Gateway, or a company proxy. Set `LLM_GATEWAY_BASE_URL` (the OpenAI root, usually ending in `/v1`) and `LLM_GATEWAY_API_KEY`, then select the gateway with `provider: gateway`, `api_key_type: gateway`, or a `gateway/<model>` name. `codex` and `claude` keep running their CLIs against the gateway (OpenAI- and Anthropic-hosted web search are turned off because gateways cannot serve them); `copilot` and `openai` move to the `gateway` Responses runtime.

`gemini` keeps the Gemini CLI when the gateway serves Google's Gemini API (`<root>/v1beta/models/<model>:generateContent`, with the gateway key as `x-goog-api-key`). LiteLLM serves it at `LLM_GATEWAY_BASE_URL` without `/v1` and translates it for every model it serves, so with `LLM_GATEWAY_TYPE=litellm` the CLI runs Gemini and non-Gemini models alike; other gateways set `LLM_GATEWAY_GEMINI_BASE_URL` (or `credentials.llm_gateway_gemini_base_url`). Without either, `gemini` runs on the `gateway` Responses runtime and logs a warning saying so. For non-Gemini models LiteLLM drops the Gemini `thinkingConfig`, so `thinking_effort` has no effect, and its streamed answers (`:streamGenerateContent`) report zero tokens. The CLI therefore reaches the gateway through a relay Chack runs on 127.0.0.1 for each run: it forwards every request unchanged, except that a streaming request is sent as `:generateContent` and its answer, which carries the real usage, goes back to the CLI as one server-sent event, and that every call goes to the run's model: the CLI's own helper calls (chat compression, loop detection, routing, summaries) name Google models such as `gemini-3-pro-preview` that a gateway may not serve or a profile never chose. Models that answer a tool-offering request with their own tool-call markup in the text (DeepSeek's `<｜DSML｜ calls>` block) instead of function calls get that block turned into function calls, but only when it ends the text outside a code fence and every call names a declared tool with arguments matching its schema; otherwise the answer is passed on unchanged, so quoted or malformed markup never runs a tool. Each gateway call the relay makes has its own time limit, `CHACK_GEMINI_RELAY_REQUEST_TIMEOUT_SECONDS` (default 600, never above the run's limit): a model call with no answer within half of it gets one duplicate request sent alongside it (a hedge) while the first keeps waiting; the first success reaches the CLI and the other request is hung up. A call has at most these two requests in flight; both end at its deadline (half the limit plus the whole limit), after which it fails to the CLI as a 504 `DEADLINE_EXCEEDED` instead of keeping the run waiting until its own timeout. Every attempt's socket timeout ends by that deadline and a request the relay stopped waiting for starts no further retry, so it is not left running, and billed, upstream; the gateway may still bill the duplicate and the hung-up request. The relay keeps the CLI's connections alive between calls, accepts a burst of parallel calls (listen backlog 128), and drops a CLI that hangs up, mid-answer or between calls, without a traceback. Answered calls are not logged one by one; an INFO line every 5 minutes at most counts them (with the last request's size and prompt tokens), so a quiet run still shows it is being answered. LiteLLM's Gemini route also drops `cachedContentTokenCount` for non-Gemini models although the upstream provider caches the repeated prompt prefix, so when an answer has no cached count the relay estimates it: the part of the prompt shared with an earlier call of the same model in the last 10 minutes (the run's own last calls, however many other runs of the process call between, or the process's 16 latest), rounded down to 128-token blocks, counted only from 1024 tokens; it logs once per run that it is estimating. If a gateway still reports no usage, Chack logs that the run's tokens and cost are not counted. The Chack tool server gets the `LLM_GATEWAY_*` variables, so sub-agents it starts use the same gateway.

Chack reads the models the key may use from the gateway (`/models`, or `/model/info` with `LLM_GATEWAY_TYPE=litellm`). Vendor IDs such as `claude-opus-5-5` are mapped to the gateway's own names, and a model the key cannot use fails before the run with the allowed list. `list_gateway_models()` returns that list for model pickers. With `litellm`, the gateway also supplies context windows and the prices used for cost accounting. Other gateway names are priced from the OpenRouter table when they name the same model: `opus-5.5` as `anthropic/claude-opus-5.5`, `gemma-4-26b-a4b` as `google/gemma-4-26b-a4b-it`, and a few aliases such as `qwen3-coder-480b-a35b-instruct` as `qwen/qwen3-coder`. A gateway's own router (`<gateway>/auto`) is never priced as OpenRouter's. `LLM_GATEWAY_MODEL_MAP` overrides the mapping.

Claude Code marks the system prompt, tools and last message for prompt caching, and some gateway models reject the whole request for it (Vertex Gemini: "does not support explicit context caching"). Chack then runs the request again once without the markers (`DISABLE_PROMPT_CACHING`) and leaves them off for that model for the rest of the process; set `prompt_cache_enabled: false` in the config's `agent:` section (`ChackConfig.model.prompt_cache_enabled`) for such a model to skip the rejected request.

On gateway and OpenRouter runs, requests that carry tools are sent without the output schema (`text.format`), since some upstream providers decode the whole reply under it and the model then cannot call tools or runs into `max_output_tokens`; the final answer is still validated against the schema.

Some gateway models end a run without an answer: the provider breaks their tool calls (Kimi K2.5 tool names leaking `<|tool_call_argument_begin|>`), the model writes a tool call as text instead of calling it, or it fills the output schema with a placeholder such as `pending`. Chack does not return those as answers. The run fails with `error` `backend_failure_malformed_tool_call` or `backend_failure_no_answer`, both under the `backend_failure` prefix, so callers can retry or move to another model. Whether an agent had to use its tools is the agent's own rule: set `required_tool_names` for agents whose answer is only valid after a tool call, since a model may answer without calling any.

Optional [model-only egress](docs/model_egress.md) routes supported HTTPS model clients through a private CONNECT relay while preserving tool routing. It is disabled unless configured.

## Tools

`ToolsConfig` exposes local execution, browser and search tools, PDF extraction, specialist researchers, ChatGPT browser researchers, sub-Chack delegation, parallel research, a research administrator, and a shared research queue. Individual tools and source integrations are enabled with fields in [`chack_tools/config.py`](chack_tools/config.py), which is the source of truth.

The defaults matter:

- `task_steps_manager_enabled` defaults to `true`; set it to `false` for agents that should reason about workflow without maintaining a runtime plan.
- Other functional tool families default to disabled.
- For models in the Codex CLI catalog, Chack omits interactive user messaging and disables agent management. Unknown models keep their native catalog defaults.
- Gemini CLI skips the Chack MCP server when no Chack tools are selected. Native search and Playwright keep their own settings. Gemini removes the optional `<!-- CHACK_PROMPT_CACHE_BREAKPOINT -->` delimiter while keeping both parts of the input in the user message. This does not request explicit provider caching.
- Gemini and opencode send compact JSON output schemas. Schema constraints and validation are unchanged.
- Gemini: when the first reply is not an answer, the repair turn does the task, so it continues past one CLI run like the first turn. Both share `max_turns`; with no turns left, the repair only asks for the final answer.
- A backend error during a schema-repair turn is returned as the run's failure, retaining that turn's tool steps and usage. Callers receive the provider error so their retry and refusal handling can classify it.
- Claude Code loads only the MCP servers Chack supplies for the run. No-tool requests and compaction start no user-configured MCP servers. Both Codex and Claude Code use Chack’s `exec_max_output_chars` (default 5,000 characters) for shell output.
- `exec_enabled` (default `false`) is the one switch for command execution, on every backend. chack's `exec` tool is the only shell a run gets: the model CLIs' own shells (Codex, Claude Code `Bash`, opencode `bash`, Copilot bash/powershell, Gemini `run_shell_command`) are always turned off, so an exec-disabled agent cannot run commands at all and an exec-enabled one keeps exec's timeout, output cap and tool budget. Without `exec` a run also gets none of the CLIs' file tools (read, edit, write, patch, search): it works only through Chack's tools. Every CLI backend starts the Chack tool server through `mcp_server_launch.mcp_server_args()`, which removes the run's working directory from `sys.path` before importing anything: files the agent wrote there never replace the server's modules or run inside it, and an import crash is recorded in the startup status file (`CHACK_MCP_STARTUP_STATUS_PATH`) that failure details quote. Gemini CLI also reads any `@<path>` in a prompt as a file to inline, so Chack sends every `@` in a Gemini prompt escaped as `\@` (`_escape_at_commands`): prompt data such as an email or `a@tester%00` stays text.
- `min_tools_used` defaults to `0`; set it when a workflow must gather evidence before answering. A run that finishes below it is resumed and asked for more calls, so a high minimum spends tokens on filler calls.
- An identical call to a read-only tool made within `tool_result_reuse_seconds` (default 60) returns the earlier result instead of running again. Shell/script tools, tools that act on a live target (`request`, `probe`, `browser`, `verify`, ...), tools whose names change or report changing state (`create`, `delete`, `start`, `poll`, ...), and results longer than `tool_result_reuse_max_chars` are never reused; a state-changing call clears the reused results. A tool can opt in or out with `reuse_tool_results(tool, enabled)`.
- `fetch_url_text` keeps a bounded per-run cache (`FETCH_CACHE_ENTRIES` in `chack_tools/open_research_sources.py`): fetching the same URL again (fragment ignored) in a run returns the earlier page or permanent failure. Permanent HTTP answers (401, 403, 404, 405, 410, 422 and similar) and pages without extractable text fail at once with a note that retrying will not help; 429, 5xx, timeouts and connection errors are not kept and can be retried. Per-run caches (`chack_tools/run_cache.py`) pickle without their entries, so tools shipped to a CLI backend's tool process start with an empty cache there.
- `tools.open_research_github_main_content_enabled` (default `false`) lets `fetch_url_text` omit GitHub navigation/footer chrome. It keeps the HEAD title and entire recognized single main container; missing, ambiguous or unknown layouts keep the whole page. Raw HTML artifacts, JSON/plain text and existing text/code whitespace conversion are unchanged. Delegated researchers inherit this host setting; no model-facing parameter is added.
- A tool result longer than `tool_output_max_chars` (default 40000) is saved to a file under `tool_output_dir` (default: the system temp directory), and the agent receives `tool_output_preview_chars` of its start and end plus the file path. This applies whenever the agent has Chack's `exec` tool to read the file; otherwise the result is cut to the same preview.
- Fetched pages are saved as text with one block per line (JSON one value per line). `read_research_artifact` returns at most `max_chars` (default `DEFAULT_READ_MAX_CHARS` in `chack_tools/research_artifacts.py`) of whole numbered lines and names the `start_line` to continue from; `around_text` merges overlapping windows and clips very long lines around the match; `grep_research_artifacts` stops at `max_matches`/`max_chars` and says when more matches exist. An identical list/read/grep call in the same run whose result has not changed returns a short notice once instead of the same text; calling it again returns the text.
- Web researchers can opt into `tools.research_artifact_manifest_mode: automatic` (default `model`). With `save_artifacts: true`, automatic mode inventories files remaining after research without model manifest bookkeeping or reconciliation. Relevance is unassessed; unknown provenance is explicit. `read_websearcher_result` reconstructs complete large results through bounded, content-bound pages; each batched child names its `evidence_id`. `read_websearcher_artifact` accepts the result/evidence handles and relative filename; an empty filename pages the complete inventory and original producer provenance. These readers work without exec, omit unusable absolute source-folder paths, and honor the configured tool-output limit. Finite, non-evicting capacity is reserved before research; overflow returns registered source handles rather than deleting evidence. The private journal and metadata survive native tool-server restarts and are cleaned with task run-state. A trusted `tools.research_results_dir` selects a caller-owned private directory that also survives separate run attempts; the caller must remove it after the helper finishes. Without task context or an explicit directory, storage lasts for the tool instance. Source files keep their existing caller-owned lifetime. Automatic mode rejects knowledge-write configurations; the default and other researcher roles are unchanged. See [`research_results.py`](chack_tools/research_results.py) for limits and [`research_result_state.py`](chack_tools/research_result_state.py) for storage.
- `max_tools_used: 0` means unlimited.
- Keyed search tools are offered only when their key can serve a request, checked each time a run's tool list is built ([`chack_tools/search_availability.py`](chack_tools/search_availability.py)): SerpAPI tools need a key with searches left (verdicts cached by `chack_tools/serpapi_keys.py`, exhausted keys re-checked after `SERPAPI_EXHAUSTED_CACHE_SECONDS`), Brave, ForumScout, Booking, Amadeus, OpenTripMap and Ticketmaster tools need their keys. A toolset or researcher meant to search the web that is left without a working paid engine gets the keyless `web_search` (Exa) instead, unless `keyless_web_search_enabled` is false. Keyless searches from one process are spaced `CHACK_KEYLESS_SEARCH_MIN_INTERVAL_SECONDS` apart (default 1), one that would wait over `CHACK_KEYLESS_SEARCH_MAX_WAIT_SECONDS` (default 10) is refused as rate limited, and an identical search within a run returns the earlier result.
- `required_tool_names` can require persistence or reporting tools before a run is accepted.

```yaml
tools:
  task_steps_manager_enabled: true
  exec_enabled: true
  brave_enabled: true
  playwright_enabled: true
  scientific_enabled: true
  researcher_administrator_enabled: true
  researcher_administrator_researchers: [scientific, websearcher]
  min_tools_used: 2
  max_tools_used: 40
  required_tool_names: [save_result]
  required_tool_call_attempts: 3
```

`tools_override` replaces the configured tool list for one run, while `tools_append` adds tools. For continuation turns that must retain overridden tools and provider memory, pass `reuse_session_executor=True` on every turn. The first executor configuration remains authoritative until that session is reset.

```python
first = agent.run(
    "review-001",
    "Inspect the repository.",
    tools_override=[custom_tool],
    reuse_session_executor=True,
)
follow_up = agent.run(
    "review-001",
    "Recheck the disputed result.",
    tools_override=[custom_tool],
    reuse_session_executor=True,
)
agent.reset_session("review-001")
```

For native-planning CLI backends, Chack maps the task-manager requirement to the provider's planning tool. For transported tools, it enforces required calls and maximum calls at the runtime or MCP boundary where supported.

## Sessions, compaction, and memory

Calls with the same session ID can continue provider conversation state. `agent.idle_reset_minutes` and `agent.max_age_minutes` rotate stale sessions when nonzero. `reset_session(session_id)` clears a session and, by default, finalizes its long-term memory first.

Automatic compaction uses `agent.max_context_tokens` and `agent.compaction_threshold_ratio`. `memory_max_messages` and `memory_reset_to_messages` bound local or summary-backed history where applicable. On the LangGraph backend they count conversation turns, not tool rounds; a long tool loop compacts only near the context limit (`CHACK_LANGGRAPH_CONTEXT_TOKENS`, default 200,000, when the window is not configured) and keeps the request verbatim. Near that limit it first clears old tool outputs (the newest five stay) and condenses what they held, read whole in chunks, into the checkpoint summary, and also shrinks and retries once when the provider reports a context overflow. Its loop recovers instead of ending early: an empty or length-cut reply, or prose where a schema answer is required, gets a continue prompt (at most two per run); unparseable tool arguments are returned to the model as an error; a call repeated a third time is flagged; and the last allowed turn answers without tools instead of raising `MaxTurnsExceeded`. The model also gets a built-in `todo_write` plan tool (not counted against the tool budget; `CHACK_LANGGRAPH_PLAN_TOOL=0` removes it): open items are recalled after ten calls without an update and an answer that leaves items open is sent back once. Length-cut replies are joined to their continuation, and tool-call markup a gateway leaves inside a string argument is cut off before the tool runs. A reply stopped by the provider's content filter is asked again up to twice before the run fails, since such filters are not deterministic. File-backed long-term summaries are controlled by `long_term_memory_enabled`, `long_term_memory_dir`, and `long_term_memory_max_chars`.

To compact an existing provider conversation before a specific continuation, opt in on that call:

```python
result = agent.run(
    "review-001",
    "Continue from the verified findings.",
    compact_before_resume=True,
    resume_compaction_instructions="Preserve verified evidence and unresolved hypotheses.",
)
```

Compaction is fail-open: its status and error are recorded in `RunResult`, and the requested continuation still runs.

## Limits and results

`agent.max_runtime_minutes` and `agent.max_cost_usd` use `0` for unlimited. Warning and critical ratios can inject remaining-budget context before a hard limit. Self-critique is disabled by default and can be enabled with `self_critique_rounds` or per-run overrides.

`run` and `arun` accept a positive `max_turns_override` ceiling for each backend invocation, including invocations made by existing repair/retry policies; this is not an aggregate retry allowance. It applies to the actual reused executor, preserves a stricter configured limit and restores its prior limit on success or failure. After a session has an executor, `supports_turn_budget_override(session_id)` reports whether it supports that native ceiling. OpenAI/Responses, LangGraph, Claude, Gemini, opencode, Kimi and Qwen implement it. Native Codex and Copilot have no native turn-count control: an explicit ceiling is rejected before inference, rather than silently ignored; their runtime, cost and tool budgets still apply. Calls without this argument keep the configured behavior.

On the `gateway` Responses runtime, a model response that ends `incomplete` (for example `max_output_tokens`) or `failed` still reports its token usage to the run's live usage callbacks, so the run is charged what it used. Chack also logs a warning with that usage (including reasoning tokens), the partial output's length, its compressed/raw size ratio and the share of its most repeated line (`sdk_run_hooks.observe_terminal_failure`). A low ratio or a high share means the model looped rather than wrote a long answer. The run then fails as before.

A model request the gateway or provider fails transiently (502, 503, 504, a timeout or a dropped connection) is retried with jittered exponential backoff, a bounded number of times, on every backend; 4xx answers are not retried here. The Gemini CLI's gateway relay retries each call itself (`transient_retry.TransientRetry`: `CHACK_TRANSIENT_RETRY_ATTEMPTS` attempts, default 4, within `CHACK_TRANSIENT_RETRY_MAX_WAIT_SECONDS` of backoff, default 90, and the call's time limit) and emits one INFO record per upstream attempt with request bytes, attempt, elapsed seconds, outcome, upstream HTTP status when available, and reported usage. The record carries no URL, headers, or body. Local timeouts use `outcome=timeout` and do not supply usage from an earlier call; a request the relay hung up because the call's other (hedged) request answered uses `outcome=cancelled`, and each hedged call adds one `Gemini gateway hedge outcome=primary_won|hedge_won|both_timeout|both_failed|abandoned` record with its status, hedge point, elapsed seconds and request bytes. Set `CHACK_GEMINI_RELAY_LOG_CALLS=1` to emit those records to stderr regardless of the process's logging level. Because the relay absorbs these failures inside a run, it also reports each call left without an answer (a hedged call its duplicate request answered is not one), 429 and 5xx/dropped attempt, and each answered model call, to listeners registered with `chack_agent.backends.gateway_pressure.add_listener(fn(kind, detail))` (`timeout`, `rate_limited`, `unavailable`, `answered`; ignore unknown kinds), so an embedding application can slow its launches while the gateway struggles. OpenAI, OpenRouter, `gateway` and LangGraph clients get 3 SDK retries, each logged. Codex (`request_max_retries`/`stream_max_retries` in its provider config) and Claude Code (`CLAUDE_CODE_MAX_RETRIES`, kept when the caller set it) retry natively; Chack sets their allowance explicitly (`CODEX_*_MAX_RETRIES`, `CLAUDE_CODE_MAX_RETRIES` in their backends). opencode retries a failed model step itself (5 retries, jittered backoff from 2s, any 5xx, timeout or connection error; fixed in the CLI, no setting); `tests/test_opencode_cli_real.py` checks it with the real CLI. A run that still fails, stops or ends in a backend failure reports the tokens and cost its model calls used.

A failed run is logged as an ERROR unless nothing is wrong with Chack or its setup: a policy refusal or spent usage limit (`chack_agent/expected_failures.py`), a cancellation, the run's own time, cost or tool budget, and an attempt Chack retries itself are WARNING records. The returned error or raised exception is the same either way. A policy refusal reported by the Codex, Claude, Gemini, or opencode CLI ends the run with `error` `backend_policy_refusal`. It is set only from the provider's own event, never from output text, which may quote the model; `is_provider_refusal` gives the same answer for a raised exception.

A Gemini CLI process that exits nonzero logs one ERROR record, `Gemini CLI process failure`, with its exit code, elapsed/configured timeout, effective process turn limit, resume/relay flags, prompt/output character counts, fixed event counts, completed/pending tool counts and usage-record count. It contains no prompts, tool inputs/results, session identifiers or stream text. A negative return code identifies a POSIX signal; `shell_signal_hint` only interprets a conventional 128+signal exit status and does not establish who sent it. A subprocess exit has no Python exception traceback. Cancellation retains its separate result and successful runs emit no failure record. Existing returned error details and refusal classification are unchanged. The record also includes the asynchronous stdin writer state (`pending`, `writing`, `closing`, `completed` or `failed`), escaped character count, written character count when known, allowlisted exception type/OS errno and failing writer phase, and input at-sign count/leading-slash flag. `completed` means written and flushed to the pipe, not accepted by the CLI. `notice_codes` contains only fixed markers observed in the last 32 plain-text lines (at most the first and last 2,048 characters of each): at-command processing, invalid NUL paths, fatal input, command confirmation/unsupported command, and selected OS error names. Empty codes mean unrecognized output, not success; markers are not trusted cause attribution. No raw exception message, path or traceback is copied. This is diagnostic only: a startup failure stays an error and is not retried.

After every run, also one that failed or raised, `Chack.last_cli_session` holds the CLI session it left (Gemini CLI: `{"backend", "session_id", "home"}`; `None` on other backends). A later run, in another process too, continues that session with `run(..., resume_cli_session=handle)`: the CLI resumes it from that home, so the earlier turns, tool results included, are not repeated. The caller keeps the home at the same path and makes it readable and writable by the new process. A handle for another backend, with a missing or unusable home, or for a session the CLI no longer has, starts a new session with the run's prompt.

`RunResult` includes the output, provider steps, tool counts, token counts, rounds, estimated cost, timing, task session ID, compaction status, and any terminal error. Agents a run starts through its tools (research tools, sub-agents, the researcher administrator) spend on that run: their tokens are in `nested_usage_by_model`, their number in `nested_agent_runs`, and their cost in `total_cost` and the live cost budget, counted once, on every backend. Tools that run in another process (the MCP tool server of CLI backends, isolated researchers) write that usage to the run-state directory (`CHACK_RUN_STATE_DIR`, `run_lifecycle.record_tool_process_usage`), which the run reads and also reports to its `usage_observer.observe` callback, since no observer runs in those processes. The token counts on `RunResult` stay the run's own model calls. A configured JSON schema is sent through the selected backend's structured-output mechanism when available and validated by Chack's CLI adapters where required.

The synchronous `run()` and asynchronous `arun()` APIs support per-run tool limits, required tools, self-critique, callbacks, prompt variables, context, working directory, cancellation, output-schema override, compaction, and executor reuse. See [`Chack.run`](chack_agent/agent.py) for the exact signature and [`chack_agent/config.py`](chack_agent/config.py) for every configuration field.

## Telemetry (OpenTelemetry)

Every `run()` is traced with OpenTelemetry using [OpenInference](https://github.com/Arize-ai/openinference) attributes, so any OTLP backend (Arize Phoenix, Langfuse, Jaeger, Grafana Tempo, an OpenTelemetry Collector...) can show it:

- one `AGENT` span per run, named `main_action.sub_action`, with session ID, model, input, output, token counts (including cache reads/writes), cost, tool counts, rounds, and the terminal error;
- one `TOOL` child span per tool call with its input, result (truncated) and error status, including tools called by CLI backends (Codex, Claude Code, Copilot, Gemini) through the Chack MCP server;
- run events (compaction, budget warnings, limits...) as span events.

Nothing is exported unless an endpoint is set. Use the standard OpenTelemetry variables or the matching `logging` fields (variables win):

| Environment | `logging` field | Meaning |
|---|---|---|
| `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` or `OTEL_EXPORTER_OTLP_ENDPOINT` | `otlp_endpoint` | OTLP/HTTP collector URL; `/v1/traces` is appended to a base URL |
| `OTEL_EXPORTER_OTLP_HEADERS` | `otlp_headers` | e.g. `authorization=Bearer <key>` |
| `OTEL_EXPORTER_OTLP_COMPRESSION` / `OTEL_EXPORTER_OTLP_TRACES_COMPRESSION` | — | HTTP body compression (`gzip` or `none`); the traces-specific value wins. Both settings follow CLI/tool child processes. |
| `OTEL_SERVICE_NAME` | `otel_service_name` | defaults to `chack-agent` |
| `OTEL_RESOURCE_ATTRIBUTES` (`openinference.project.name=...`) | `otel_project` | project the traces are grouped under (Phoenix project) |

```yaml
logging:
  otlp_endpoint: https://phoenix.example.com
  otel_project: my-agents
```

Keep the API key out of the file: `export OTEL_EXPORTER_OTLP_HEADERS="authorization=Bearer <key>"`.

Export is best effort: a batch the collector refuses, times out on or never receives is logged as a `WARNING` (spans lost, no work affected), never an `ERROR`. If the host application already installed a tracer provider, Chack uses it and exports nothing itself. CLI backends and their tool processes receive the exporter settings and a `TRACEPARENT`, so their spans join the same trace. Set `CHACK_OTEL_LLM_SPANS=1` and install the `otel_llm` extra to also record one `LLM` span per model request on the in-process backends. Recorded values are capped by `CHACK_TELEMETRY_MAX_VALUE_CHARS` (default 16000) and tool results by `CHACK_TELEMETRY_TOOL_RESULT_MAX_BYTES` (default 8192).

## GitHub Action

For queue requests with read-enabled curated knowledge, the client-side researcher wrapper queries the policy-bound local Qdrant corpus before submitting a Deep/Pro browser job. The bounded, provenance-tagged passages are embedded in the exact browser prompt as untrusted leads, and an audit receipt is preserved with the run; the browser cannot choose or write a corpus.

`playwright_fetch` also requires the Python `playwright` package plus installed browser binaries. Once installed, set `tools.playwright_enabled: true` to expose it. If Playwright is missing or Chromium cannot launch, the tool is not registered.

The composite Action accepts prompts, schemas, model settings, JSON overrides for tools/session/agent configuration, limits, and provider credentials. Track `master`, matching the Naxus consumers:

```yaml
- name: Run chack-agent
  id: chack
  uses: Axcalon/chack-agent@master
  with:
    provider: openai
    model_primary: gpt-5.4
    system_prompt: You are a repository reviewer.
    prompt_file: review_prompt.txt
    output_schema_file: review.schema.json
    tools_config_json: '{"task_steps_manager_enabled":false,"exec_enabled":true,"min_tools_used":0}'
  env:
    OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}

- name: Read result
  run: echo '${{ steps.chack.outputs.final-message }}'
```

For `provider: claude`, authenticate with a Claude subscription through `claude_access_token` (or the `CLAUDE_CODE_OAUTH_TOKEN` environment variable), or with `anthropic_api_key`. The subscription token is used first. The Action does not install provider CLIs, so install `@anthropic-ai/claude-code` in an earlier step.

[`action.yml`](action.yml) is the exact input and output contract.

## Development

The core runtime is in `chack_agent/`; tool registration and specialist agents are in `chack_tools/`.

```bash
python -m pytest -q
```

Custom tools that need application resource settings can declare their environment names in `tools.mcp_env_vars`. Codex, Claude Code, Gemini and Copilot pass the current values to their MCP subprocess; opencode already inherits the caller environment. Unset values stay unset. This does not add values to model prompts; keep credentials in the existing credential configuration.

Use `chack_agent.backends.tool_payloads.preserve_mcp_input_schema(tool)` on tools that require their complete declared input schema over MCP, including nested fields and enum values. JSON argument names work directly; safe Python aliases from earlier bridge versions remain accepted.
