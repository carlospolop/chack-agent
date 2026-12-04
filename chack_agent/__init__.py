from importlib import import_module
from importlib.util import find_spec

from .pricing import refresh_pricing_from_github_if_newer

# The agent, its config and the gateway pull in the provider SDKs (over two thousand
# modules), so they load on first use: importing a light submodule such as
# ``chack_agent.model_aliases`` must not pay for them.
_EXPORTS = {
    "Chack": ".agent",
    "RunResult": ".agent",
    "AgentConfig": ".config",
    "ChackConfig": ".config",
    "CredentialsConfig": ".config",
    "LoggingConfig": ".config",
    "ModelConfig": ".config",
    "SessionConfig": ".config",
    "ToolsConfig": ".config",
    "load_config": ".config",
    "GatewayModel": ".llm_gateway",
    "list_gateway_models": ".llm_gateway",
    "RunModel": ".run_model",
    "BACKENDS_BY_API_KEY_TYPE": ".runtime_capabilities",
    "SUPPORTED_API_KEY_TYPES": ".runtime_capabilities",
    "SUPPORTED_API_KEY_TYPE_ORDER": ".runtime_capabilities",
}

try:
    refresh_pricing_from_github_if_newer()
except Exception:
    pass

__all__ = [
    "AgentConfig",
    "Chack",
    "ChackConfig",
    "CredentialsConfig",
    "GatewayModel",
    "LoggingConfig",
    "ModelConfig",
    "BACKENDS_BY_API_KEY_TYPE",
    "RunModel",
    "RunResult",
    "SessionConfig",
    "SUPPORTED_API_KEY_TYPES",
    "SUPPORTED_API_KEY_TYPE_ORDER",
    "ToolsConfig",
    "list_gateway_models",
    "load_config",
]


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is not None:
        value = getattr(import_module(module, __name__), name)
    elif not name.startswith("_") and find_spec(f"{__name__}.{name}") is not None:
        # Submodules the eager imports used to bind, such as ``chack_agent.config``.
        value = import_module(f".{name}", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
