import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml

from .model_aliases import resolve_backend_alias, resolve_model_alias, resolve_thinking_effort_alias
from .thinking_effort import normalize_thinking_effort, validate_thinking_effort

from chack_tools.config import ToolsConfig as BaseToolsConfig


_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")

# Codex, Claude Code and opencode run as CLI backends that manage their own
# context window. When they are used we guarantee a minimum context budget of
# 250k tokens: if the yaml configures a smaller (non-zero) window, bump it up.
CLI_BACKEND_MIN_CONTEXT_TOKENS = 250_000
OPENCODE_PROVIDERS = frozenset({"opencode", "opencode-cli", "opencode_cli"})
CODE_CLI_PROVIDERS = frozenset({"kimi", "kimi-code", "kimi_code", "qwen", "qwen-code", "qwen_code"})
_MIN_CONTEXT_TOKEN_PROVIDERS = frozenset(
    {"codex", "claude", "claude-code", "claude_code", "anthropic", *OPENCODE_PROVIDERS}
)
# credentials.llm_gateway_* field -> environment variable that fills it when
# the YAML leaves it empty.
_LLM_GATEWAY_CREDENTIAL_ENV = (
    ("llm_gateway_type", "LLM_GATEWAY_TYPE"),
    ("llm_gateway_base_url", "LLM_GATEWAY_BASE_URL"),
    ("llm_gateway_anthropic_base_url", "LLM_GATEWAY_ANTHROPIC_BASE_URL"),
    ("llm_gateway_gemini_base_url", "LLM_GATEWAY_GEMINI_BASE_URL"),
    ("llm_gateway_api_key", "LLM_GATEWAY_API_KEY"),
    ("llm_gateway_headers", "LLM_GATEWAY_HEADERS"),
    ("llm_gateway_model_map", "LLM_GATEWAY_MODEL_MAP"),
)
_LLM_GATEWAY_MAPPING_FIELDS = frozenset({"llm_gateway_headers", "llm_gateway_model_map"})


def _interpolate_env(value: Any) -> Any:
    if isinstance(value, str):
        def _replace(match: re.Match) -> str:
            var = match.group(1)
            return os.environ.get(var, "")
        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, list):
        return [_interpolate_env(v) for v in value]
    if isinstance(value, dict):
        return {
            k: (v if k == "exec_timeout_seconds" else _interpolate_env(v))
            for k, v in value.items()
        }
    return value


@dataclass
class ModelConfig:
    primary: str
    provider: str = ""
    # Optional explicit credential family selected by the caller. This is
    # distinct from provider because, for example, the Codex backend supports
    # either a Codex account token or an OpenAI API key.
    api_key_type: str = ""
    max_context_tokens: int = 0
    # Whether the model CLI may mark prompt prefixes for provider caching.
    # Turn it off for a model that rejects cache markers (some gateway models
    # do); Claude Code also turns it off by itself after such a rejection.
    prompt_cache_enabled: bool = True
    social_network: str = "CHEAP_BUT_QUALITY"
    scientific: str = "CHEAP_BUT_QUALITY"
    websearcher: str = "CHEAP_BUT_QUALITY"
    business: str = "CHEAP_BUT_QUALITY"
    product: str = "CHEAP_BUT_QUALITY"
    travel: str = "CHEAP_BUT_QUALITY"
    legal: str = "CHEAP_BUT_QUALITY"
    data_statistics: str = "CHEAP_BUT_QUALITY"
    news_media: str = "CHEAP_BUT_QUALITY"
    knowledge_graph: str = "CHEAP_BUT_QUALITY"
    religious: str = "CHEAP_BUT_QUALITY"
    cli: str = "CHEAP_BUT_QUALITY"
    subchack: str = ""
    researcher_administrator: str = ""
    social_network_thinking_effort: str = "high"
    scientific_thinking_effort: str = "high"
    websearcher_thinking_effort: str = "high"
    business_thinking_effort: str = "high"
    product_thinking_effort: str = "high"
    travel_thinking_effort: str = "high"
    legal_thinking_effort: str = "high"
    data_statistics_thinking_effort: str = "high"
    news_media_thinking_effort: str = "high"
    knowledge_graph_thinking_effort: str = "high"
    religious_thinking_effort: str = "high"
    cli_thinking_effort: str = "high"
    subchack_thinking_effort: str = "high"
    researcher_administrator_thinking_effort: str = "high"
    researcher_queue_thinking_effort: str = "high"
    social_network_max_turns: int = 50
    scientific_max_turns: int = 50
    websearcher_max_turns: int = 50
    business_max_turns: int = 50
    product_max_turns: int = 50
    travel_max_turns: int = 50
    legal_max_turns: int = 50
    data_statistics_max_turns: int = 50
    news_media_max_turns: int = 50
    knowledge_graph_max_turns: int = 50
    religious_max_turns: int = 50
    cli_max_turns: int = 50
    subchack_max_turns: int = 100
    researcher_administrator_max_turns: int = 100
    # Set by alias resolution: the tier alias ``primary`` was resolved from and
    # the model it resolved to. The alias only describes ``primary`` while
    # ``primary`` is still that model.
    primary_alias: str = ""
    primary_alias_model: str = ""


@dataclass
class AgentConfig:
    thinking_effort: str = "high"
    self_critique_enabled: bool = False
    self_critique_rounds: int = 0
    max_runtime_minutes: int = 0
    max_cost_usd: float = 0.0
    # Price models missing from the pricing table at the most expensive rate of
    # their family, so their usage counts toward the cost and max_cost_usd.
    price_unknown_models: bool = True
    require_task_steps_manager_init_first: bool = True
    # Trigger compaction when active input reaches this fraction of the context
    # window. This is never a post-compaction retention ratio: compaction
    # replaces old history with a much smaller native or generated summary.
    compaction_threshold_ratio: float = 0.50
    # Gemini CLI may start a fresh process after this many tool turns while
    # retaining the same session and total turn budget. Zero uses its default.
    gemini_run_turns: int = 0
    compaction_target_ratio: float = 0.20
    compaction_model: str = ""
    main_action: str = ""
    sub_action: str = ""
    output_schema_json: Optional[Dict[str, Any]] = None
    output_schema_file: str = ""
    output_schema_name: str = ""
    output_schema_strict: bool = True
    # 0 selects the model-family default; positive values override it, capped at three.
    answer_repair_max_turns: int = 0
    budget_warning_ratio: float = 0.6
    budget_critical_ratio: float = 0.9
    budget_tool_injection_enabled: bool = True


@dataclass
class SessionConfig:
    max_turns: int = 50
    memory_max_messages: int = 50
    memory_reset_to_messages: int = 20
    long_term_memory_enabled: bool = True
    memory_summary_max_chars: int = 0
    long_term_memory_max_chars: int = 3000
    long_term_memory_dir: str = "longterm"
    # Zero disables a boundary. Idle time is measured from the previous run;
    # max age is measured from the first run in the native conversation.
    idle_reset_minutes: int = 0
    max_age_minutes: int = 0
    # Applications may summarize only on reset/rotation to avoid an extra model
    # call after every user message.
    long_term_memory_update_every_run: bool = True
    system_prompt: str = ""  # Optional override for this session


@dataclass
class ToolsConfig(BaseToolsConfig):
    # The model CLI's own hosted web search tool.
    native_web_search_enabled: bool = True
    # Exa's keyless search for runs without a hosted web search of their own.
    keyless_web_search_enabled: bool = True
    missing_tools_reminders_max: int = 3
    required_tool_names: List[str] = field(default_factory=list)
    required_tool_call_attempts: int = 3


@dataclass
class CredentialsConfig:
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_region: str = ""
    aws_profiles: Dict[str, Dict[str, str]] = field(default_factory=dict)
    stripe_api_key: str = ""
    gcp_credentials_path: str = ""
    gcp_quota_project: str = ""
    azure_app_id: str = ""
    azure_sa_name: str = ""
    azure_sa_secret_value: str = ""
    azure_tenant_id: str = ""
    gh_token: str = ""
    openai_api_key: str = ""
    codex_access_token: str = ""
    openai_admin_key: str = ""
    openai_org_id: str = ""
    openai_org_ids: List[str] = field(default_factory=list)
    anthropic_api_key: str = ""
    claude_api_key: str = ""
    openrouter_api_key: str = ""
    openrouter_http_referer: str = ""
    openrouter_app_name: str = ""
    openrouter_base_url: str = ""
    # Any OpenAI/Anthropic-compatible LLM gateway (LiteLLM, Portkey, a company
    # proxy, ...). Selected with a "gateway/" model prefix, model.provider
    # "gateway", or model.api_key_type "gateway". See llm_gateway.py.
    llm_gateway_type: str = ""
    llm_gateway_base_url: str = ""
    llm_gateway_anthropic_base_url: str = ""
    llm_gateway_gemini_base_url: str = ""
    llm_gateway_api_key: str = ""
    llm_gateway_headers: Dict[str, str] = field(default_factory=dict)
    llm_gateway_model_map: Dict[str, str] = field(default_factory=dict)
    gemini_api_key: str = ""
    kimi_api_key: str = ""
    qwen_api_key: str = ""
    aws_profile: str = ""
    aws_credentials_file: str = ""
    copilot_github_token: str = ""


@dataclass
class LoggingConfig:
    level: str = "INFO"
    # OpenTelemetry trace export. The standard OTEL_* environment variables
    # take precedence; these only fill what the environment leaves unset.
    otlp_endpoint: str = ""
    otlp_headers: str = ""
    otel_project: str = ""
    otel_service_name: str = ""


@dataclass
class ChackConfig:
    model: ModelConfig
    agent: AgentConfig
    session: SessionConfig
    tools: ToolsConfig
    credentials: CredentialsConfig
    logging: LoggingConfig
    system_prompt: str
    env: Dict[str, str]
    user_prompt: str = ""
    user_prompt_variables: Dict[str, Any] = field(default_factory=dict)


def resolve_api_key_type(config: ChackConfig) -> str:
    provider = str(getattr(config.model, "provider", "") or "").strip().lower()
    explicit_api_key_type = str(
        getattr(config.model, "api_key_type", "") or ""
    ).strip().lower()
    explicit_aliases = {
        "codex": "codex_token",
        "codex_token": "codex_token",
        "openai": "openai",
        "openai_api": "openai",
        "anthropic": "anthropic",
        "anthropic_api": "anthropic",
        "claude": "anthropic",
        "claude_token": "anthropic",
        "openrouter": "openrouter",
        "openrouter_api": "openrouter",
        "gateway": "gateway",
        "llm_gateway": "gateway",
        "litellm": "gateway",
        "gemini": "gemini",
        "gemini_api": "gemini",
        "kimi": "kimi",
        "qwen": "qwen",
    }
    if explicit_api_key_type:
        return explicit_aliases.get(explicit_api_key_type, explicit_api_key_type)
    credentials = getattr(config, "credentials", CredentialsConfig())

    codex_access_token = (
        str(getattr(credentials, "codex_access_token", "") or "").strip()
        or os.environ.get("CODEX_ACCESS_TOKEN", "").strip()
    )
    openai_api_key = (
        str(getattr(credentials, "openai_api_key", "") or "").strip()
        or os.environ.get("OPENAI_API_KEY", "").strip()
    )
    anthropic_api_key = (
        str(getattr(credentials, "anthropic_api_key", "") or "").strip()
        or str(getattr(credentials, "claude_api_key", "") or "").strip()
        or os.environ.get("ANTHROPIC_API_KEY", "").strip()
        or os.environ.get("CLAUDE_API_KEY", "").strip()
    )
    claude_access_token = (
        os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "")
        or os.environ.get("CLAUDE_ACCESS_TOKEN", "")
    ).strip()
    openrouter_api_key = (
        str(getattr(credentials, "openrouter_api_key", "") or "").strip()
        or os.environ.get("OPENROUTER_API_KEY", "").strip()
    )

    if provider == "codex":
        if codex_access_token:
            return "codex_token"
        if openai_api_key:
            return "openai"
    if provider == "openai":
        if openai_api_key:
            return "openai"
    if provider in {"claude", "claude-code", "claude_code", "anthropic"}:
        if claude_access_token or anthropic_api_key:
            return "anthropic"
    if provider in {"copilot", "copilot-cli", "copilot_cli", "gh-copilot", "gh_copilot"}:
        copilot_token = (
            str(getattr(credentials, "copilot_github_token", "") or "").strip()
            or os.environ.get("COPILOT_GITHUB_TOKEN", "").strip()
            or os.environ.get("GH_TOKEN", "").strip()
            or os.environ.get("GITHUB_TOKEN", "").strip()
        )
        if copilot_token:
            return "copilot"
    if provider in {"openrouter", "langgraph"}:
        if openrouter_api_key:
            return "openrouter"
    if provider == "gateway":
        return "gateway"
    if provider in {"kimi", "kimi-code", "kimi_code"}:
        return "gateway" if str(getattr(credentials, "llm_gateway_api_key", "") or os.environ.get("LLM_GATEWAY_API_KEY", "")).strip() else "kimi"
    if provider in {"qwen", "qwen-code", "qwen_code"}:
        return "gateway" if str(getattr(credentials, "llm_gateway_api_key", "") or os.environ.get("LLM_GATEWAY_API_KEY", "")).strip() else "qwen"
    if provider in OPENCODE_PROVIDERS:
        # opencode needs an API key; it cannot use a Codex or Claude
        # subscription token.
        if openai_api_key:
            return "openai"
        if anthropic_api_key:
            return "anthropic"
        if openrouter_api_key:
            return "openrouter"
        if (
            str(getattr(credentials, "llm_gateway_api_key", "") or "").strip()
            or os.environ.get("LLM_GATEWAY_API_KEY", "").strip()
        ):
            return "gateway"
        return "openai"

    if codex_access_token:
        return "codex_token"
    if openai_api_key:
        return "openai"
    if claude_access_token:
        return "anthropic"
    if anthropic_api_key:
        return "anthropic"
    if openrouter_api_key:
        return "openrouter"
    return "openai"


def resolve_backend_type(config: ChackConfig) -> str:
    provider = str(getattr(config.model, "provider", "") or "").strip().lower()
    if not provider:
        raise ValueError("model.provider must be defined in config")
    if provider == "langgraph":
        return "langgraph"
    if provider == "openrouter":
        return "openrouter"
    if provider == "gateway":
        return "gateway"
    if provider == "codex":
        return "codex"
    if provider == "openai":
        return "openai_compaction"
    if provider == "gemini":
        return "gemini"
    if provider in {"kimi", "kimi-code", "kimi_code"}:
        return "kimi"
    if provider in {"qwen", "qwen-code", "qwen_code"}:
        return "qwen"
    if provider in {"claude", "claude-code", "claude_code", "anthropic"}:
        return "claude"
    if provider in {"copilot", "copilot-cli", "copilot_cli", "gh-copilot", "gh_copilot"}:
        return "copilot"
    if provider in OPENCODE_PROVIDERS:
        return "opencode"
    raise ValueError(f"Unsupported model.provider value: {provider!r}")


def _fill_llm_gateway_credentials(credentials: CredentialsConfig) -> None:
    """Fill empty ``credentials.llm_gateway_*`` fields from ``LLM_GATEWAY_*``."""

    for field_name, env_name in _LLM_GATEWAY_CREDENTIAL_ENV:
        value: Any = getattr(credentials, field_name, None)
        if not value:
            value = os.environ.get(env_name, "")
        if field_name not in _LLM_GATEWAY_MAPPING_FIELDS:
            setattr(credentials, field_name, str(value or "").strip())
            continue
        if isinstance(value, str):
            if not value.strip():
                value = {}
            else:
                try:
                    value = json.loads(value)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{env_name} must be a JSON object of strings") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{env_name} must be a JSON object of strings")
        setattr(
            credentials,
            field_name,
            {
                str(key).strip(): str(item).strip()
                for key, item in value.items()
                if str(key or "").strip() and str(item or "").strip()
            },
        )


def _load_section(data: Dict[str, Any], key: str, cls):
    section = data.get(key, {})
    if section is None or not isinstance(section, dict):
        return cls()
    allowed = set(getattr(cls, "__dataclass_fields__", {}).keys())
    filtered = {k: v for k, v in section.items() if k in allowed}
    return cls(**filtered)


ROLE_AGENT_FIELDS = {
    "social_network": "social_network_agent",
    "scientific": "scientific_agent",
    "websearcher": "websearcher_agent",
    "business": "business_agent",
    "product": "product_agent",
    "travel": "travel_agent",
    "legal": "legal_agent",
    "data_statistics": "data_statistics_agent",
    "news_media": "news_media_agent",
    "knowledge_graph": "knowledge_graph_agent",
    "religious": "religious_agent",
    "cli": "cli_agent",
    "subchack": "subchack_agent",
    "researcher_administrator": "researcher_administrator_agent",
    # researcher_queue has no model of its own; it runs on agent.primary.
    "researcher_queue": "researcher_queue_agent",
}


def _role_model_name(model_cfg: ModelConfig, role: str, provider: str, credentials: Any) -> str:
    """Model a role actually runs on, resolved through the alias table."""
    raw = str(getattr(model_cfg, role, "") or "").strip()
    if not raw:
        return str(model_cfg.primary or "")
    try:
        resolved = resolve_model_alias(raw, provider=provider, credentials=credentials)
    except ValueError:
        # An unresolvable alias is reported elsewhere; skip effort validation.
        return ""
    return resolved or str(model_cfg.primary or "")


# ``thinking_effort: preset`` takes the effort the central Lambda assigns to the
# model alias the agent runs on, so changing a tier's effort there reaches every
# agent configured this way without editing its yaml.
PRESET_THINKING_EFFORT = "preset"


def _is_preset_effort(value: Any) -> bool:
    return str(value or "").strip().lower() == PRESET_THINKING_EFFORT


def _preset_thinking_effort(model: str, provider: str, credentials: Any, setting: str) -> str:
    effort = resolve_thinking_effort_alias(model, provider=provider, credentials=credentials)
    if effort:
        return effort
    raise ValueError(
        f"{setting}={PRESET_THINKING_EFFORT!r} needs a model alias with a published "
        f"thinking effort (for example OPENAI_BEST_QUALITY), but the model is {model!r}"
    )


# Roles that run on CHEAP_BUT_QUALITY, not the primary model, when left empty.
_CHEAP_DEFAULT_ROLES = frozenset({"social_network", "scientific", "websearcher", "cli"})


def _role_model_alias(model_cfg: ModelConfig, role: str) -> str:
    """The alias a role is configured with, before it is resolved to a model."""
    configured = str(getattr(model_cfg, role, "") or "").strip()
    if configured:
        return configured
    return "CHEAP_BUT_QUALITY" if role in _CHEAP_DEFAULT_ROLES else str(model_cfg.primary or "")


def _remember_primary_alias(model_cfg: ModelConfig, requested: str) -> None:
    resolved = str(model_cfg.primary or "").strip()
    if requested and requested != resolved:
        model_cfg.primary_alias = requested
        model_cfg.primary_alias_model = resolved
    elif resolved != str(model_cfg.primary_alias_model or "").strip():
        # The caller named another model directly; the old alias is stale.
        model_cfg.primary_alias = ""
        model_cfg.primary_alias_model = ""


def resolve_config_aliases(config: ChackConfig) -> ChackConfig:
    credentials = getattr(config, "credentials", CredentialsConfig())
    model_cfg = config.model
    provider = resolve_backend_alias(
        model_cfg.provider,
        credentials=credentials,
    ).strip().lower()
    if not provider:
        raise ValueError("agent.provider could not be resolved from config")
    model_cfg.provider = provider

    if _is_preset_effort(getattr(config.agent, "thinking_effort", "")):
        config.agent.thinking_effort = _preset_thinking_effort(
            model_cfg.primary, provider, credentials, "agent.thinking_effort"
        )
    config.agent.thinking_effort = normalize_thinking_effort(
        getattr(config.agent, "thinking_effort", "high")
    )
    for role, tools_field in ROLE_AGENT_FIELDS.items():
        effort_field = f"{role}_thinking_effort"
        role_alias = _role_model_alias(model_cfg, role)
        effort = getattr(model_cfg, effort_field, "high")
        if _is_preset_effort(effort):
            effort = _preset_thinking_effort(
                role_alias, provider, credentials, f"agent.{effort_field}"
            )
        effort = normalize_thinking_effort(effort)
        setattr(model_cfg, effort_field, effort)
        role_settings = dict(getattr(config.tools, tools_field, {}) or {})
        if _is_preset_effort(role_settings.get("thinking_effort")):
            role_settings["thinking_effort"] = _preset_thinking_effort(
                role_alias, provider, credentials, f"tools.{tools_field}.thinking_effort"
            )
        if role_settings.get("thinking_effort"):
            role_settings["thinking_effort"] = normalize_thinking_effort(
                role_settings["thinking_effort"]
            )
        else:
            role_settings["thinking_effort"] = effort
        setattr(config.tools, tools_field, role_settings)

    # Enforce the minimum context window for the Codex / Claude Code backends.
    # Only bump an explicitly configured (non-zero) value that sits below the
    # floor; leaving 0 unchanged preserves "use the model's native window".
    if provider in _MIN_CONTEXT_TOKEN_PROVIDERS:
        configured_context = int(getattr(model_cfg, "max_context_tokens", 0) or 0)
        if 0 < configured_context < CLI_BACKEND_MIN_CONTEXT_TOKENS:
            model_cfg.max_context_tokens = CLI_BACKEND_MIN_CONTEXT_TOKENS
    requested_primary = str(model_cfg.primary or "").strip()
    if provider in CODE_CLI_PROVIDERS:
        generic_aliases = {"BEST_QUALITY", "CHEAP_BUT_QUALITY", "BEST_CHEAPEST"}
        if requested_primary in generic_aliases:
            raise ValueError(f"{provider} requires an explicit agent.primary model name")
    model_cfg.primary = resolve_model_alias(
        model_cfg.primary,
        provider=provider,
        credentials=credentials,
    )
    _remember_primary_alias(model_cfg, requested_primary)
    if provider in CODE_CLI_PROVIDERS:
        # A direct Kimi/Qwen key has no cross-provider quality tiers. Role
        # defaults must use the same available model, not OpenAI's aliases.
        for role in (
            "social_network", "scientific", "websearcher", "business",
            "product", "travel", "legal", "data_statistics", "news_media",
            "knowledge_graph", "religious", "cli", "subchack",
            "researcher_administrator",
        ):
            if str(getattr(model_cfg, role, "") or "").strip() in generic_aliases:
                setattr(model_cfg, role, model_cfg.primary)
    if not str(model_cfg.social_network or "").strip():
        model_cfg.social_network = "CHEAP_BUT_QUALITY"
    if not str(model_cfg.scientific or "").strip():
        model_cfg.scientific = "CHEAP_BUT_QUALITY"
    if not str(model_cfg.websearcher or "").strip():
        model_cfg.websearcher = "CHEAP_BUT_QUALITY"
    if not str(model_cfg.cli or "").strip():
        model_cfg.cli = "CHEAP_BUT_QUALITY"
    model_cfg.social_network = resolve_model_alias(
        model_cfg.social_network,
        provider=provider,
        credentials=credentials,
    )
    model_cfg.scientific = resolve_model_alias(
        model_cfg.scientific,
        provider=provider,
        credentials=credentials,
    )
    model_cfg.websearcher = resolve_model_alias(
        model_cfg.websearcher,
        provider=provider,
        credentials=credentials,
    )
    model_cfg.cli = resolve_model_alias(
        model_cfg.cli,
        provider=provider,
        credentials=credentials,
    )
    if str(model_cfg.subchack or "").strip():
        model_cfg.subchack = resolve_model_alias(
            model_cfg.subchack,
            provider=provider,
            credentials=credentials,
        )
    if str(model_cfg.researcher_administrator or "").strip():
        model_cfg.researcher_administrator = resolve_model_alias(
            model_cfg.researcher_administrator,
            provider=provider,
            credentials=credentials,
        )

    # Model names are final at this point, so every configured effort can be
    # resolved against the levels its own model accepts.
    config.agent.thinking_effort = validate_thinking_effort(
        config.agent.thinking_effort,
        model=model_cfg.primary,
        setting="agent.thinking_effort",
    )
    for role, tools_field in ROLE_AGENT_FIELDS.items():
        role_model = _role_model_name(model_cfg, role, provider, credentials)
        setattr(
            model_cfg,
            f"{role}_thinking_effort",
            validate_thinking_effort(
                getattr(model_cfg, f"{role}_thinking_effort", "high"),
                model=role_model,
                setting=f"agent.{role}_thinking_effort",
            ),
        )
        role_settings = dict(getattr(config.tools, tools_field, {}) or {})
        role_settings["thinking_effort"] = validate_thinking_effort(
            role_settings.get("thinking_effort", "high"),
            model=role_model,
            setting=f"tools.{tools_field}.thinking_effort",
        )
        setattr(config.tools, tools_field, role_settings)
    return config


def load_config(path: str) -> ChackConfig:
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    raw = _interpolate_env(raw)

    if "system_prompt" not in raw or not str(raw.get("system_prompt", "")).strip():
        raise ValueError("system_prompt is required in config")
    if "agent" not in raw or not isinstance(raw.get("agent"), dict):
        raise ValueError("agent is required in config")
    agent_raw = raw.get("agent")

    if "model" in raw or "session" in raw:
        raise ValueError(
            "Legacy top-level config sections are no longer supported. "
            "Move model/session settings into the top-level agent: section."
        )
    if "model" in agent_raw or "session" in agent_raw:
        raise ValueError(
            "Legacy agent sub-sections are no longer supported. "
            "Use one flat agent section (model/session keys inside agent)."
        )
    if not str(agent_raw.get("primary", "")).strip():
        raise ValueError("agent.primary is required in config")
    if not str(agent_raw.get("provider", "")).strip():
        raise ValueError("agent.provider is required in config")

    model_fields = set(getattr(ModelConfig, "__dataclass_fields__", {}).keys())
    session_fields = set(getattr(SessionConfig, "__dataclass_fields__", {}).keys())
    agent_fields = set(getattr(AgentConfig, "__dataclass_fields__", {}).keys())

    base_dir = os.path.dirname(os.path.abspath(path))
    if "tools_prompt_file" in raw:
        tools_prompt_file = str(raw.get("tools_prompt_file") or "TOOLS.md").strip()
    elif isinstance(raw.get("telegram"), dict):
        tools_prompt_file = "TOOLS_TELEGRAM.md"
    elif isinstance(raw.get("discord"), dict):
        tools_prompt_file = "TOOLS_DISCORD.md"
    else:
        tools_prompt_file = "TOOLS.md"

    def _get_tools_text(filename: str) -> str:
        tools_path = filename
        if not os.path.isabs(tools_path):
            tools_path = os.path.join(base_dir, tools_path)
        if not os.path.exists(tools_path):
            raise ValueError(
                f"{filename} is required when using $$TOOLS$$ in prompts (missing at {tools_path})"
            )
        with open(tools_path, "r", encoding="utf-8") as handle:
            return handle.read().strip()

    def _inject_tools(prompt_text: str) -> str:
        if "$$TOOLS$$" not in prompt_text:
            return prompt_text
        return prompt_text.replace("$$TOOLS$$", _get_tools_text(tools_prompt_file))

    system_prompt_template = str(raw.get("system_prompt")).strip()
    system_prompt = _inject_tools(system_prompt_template)
    user_prompt_template = str(raw.get("user_prompt", "") or "").strip()
    user_prompt = _inject_tools(user_prompt_template) if user_prompt_template else ""

    credentials = _load_section(raw, "credentials", CredentialsConfig)
    if isinstance(credentials.aws_profiles, str) and credentials.aws_profiles.strip():
        try:
            parsed_profiles = yaml.safe_load(credentials.aws_profiles) or {}
            if isinstance(parsed_profiles, dict):
                credentials.aws_profiles = parsed_profiles
        except yaml.YAMLError:
            credentials.aws_profiles = {}
    if isinstance(credentials.openai_org_ids, str):
        credentials.openai_org_ids = [
            item.strip() for item in credentials.openai_org_ids.split(",") if item.strip()
        ]
    _fill_llm_gateway_credentials(credentials)

    model_payload = {k: v for k, v in agent_raw.items() if k in model_fields}
    session_payload = {k: v for k, v in agent_raw.items() if k in session_fields}
    agent_payload = {k: v for k, v in agent_raw.items() if k in agent_fields}

    model_cfg = _load_section({"model": model_payload}, "model", ModelConfig)
    session = _load_section({"session": session_payload}, "session", SessionConfig)
    if session.system_prompt:
        session.system_prompt = _inject_tools(session.system_prompt)

    agent = _load_section({"agent": agent_payload}, "agent", AgentConfig)
    # self_critique_prompt is hardcoded in chack_agent.agent
    if not str(agent.main_action or "").strip():
        raise ValueError("agent.main_action is required in config")
    if not str(agent.sub_action or "").strip():
        raise ValueError("agent.sub_action is required in config")
    if agent.output_schema_file and not agent.output_schema_json:
        schema_path = agent.output_schema_file
        if not os.path.isabs(schema_path):
            schema_path = os.path.join(base_dir, schema_path)
        if not os.path.exists(schema_path):
            raise ValueError(f"agent.output_schema_file not found: {schema_path}")
        with open(schema_path, "r", encoding="utf-8") as handle:
            agent.output_schema_json = yaml.safe_load(handle) or {}

    config = ChackConfig(
        model=model_cfg,
        agent=agent,
        session=session,
        tools=_load_section(raw, "tools", ToolsConfig),
        credentials=credentials,
        logging=_load_section(raw, "logging", LoggingConfig),
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        user_prompt_variables=raw.get("user_prompt_variables", {}) or {},
        env=raw.get("env", {}) or {},
    )

    return resolve_config_aliases(config)
