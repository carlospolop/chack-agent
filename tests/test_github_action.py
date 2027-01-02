import os
from types import SimpleNamespace

import pytest

from chack_agent import github_action
from chack_agent.config import resolve_api_key_type
from chack_agent.github_action import _publish_result


def test_publish_result_writes_successful_output(monkeypatch, tmp_path, capsys):
    github_output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(github_output))

    _publish_result(SimpleNamespace(output="review complete", error=""))

    assert capsys.readouterr().out == "review complete\n"
    assert "review complete" in github_output.read_text(encoding="utf-8")


def test_publish_result_fails_instead_of_returning_backend_error_as_review(
    monkeypatch, tmp_path, capsys
):
    github_output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(github_output))
    result = SimpleNamespace(
        output="ERROR: Codex exec failed (exit=1).",
        error="backend_failure",
    )

    with pytest.raises(SystemExit) as exc_info:
        _publish_result(result)

    captured = capsys.readouterr()
    assert exc_info.value.code == 1
    assert "ERROR: Codex exec failed" in captured.out
    assert "Chack Agent failed: backend_failure" in captured.err
    assert "ERROR: Codex exec failed" in github_output.read_text(encoding="utf-8")


_CREDENTIAL_ENV = (
    "OPENAI_API_KEY", "CODEX_ACCESS_TOKEN", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "CLAUDE_API_KEY",
    "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_ACCESS_TOKEN", "INPUT_ANTHROPIC_API_KEY", "INPUT_CLAUDE_API_KEY",
    "INPUT_CLAUDE_ACCESS_TOKEN",
)


@pytest.fixture
def claude_action(monkeypatch):
    """Run the action's main() for provider=claude and capture the config it builds."""
    for name in _CREDENTIAL_ENV:
        # setenv first so monkeypatch also restores what main() writes.
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("INPUT_PROVIDER", "claude")
    monkeypatch.setenv("INPUT_MODEL_PRIMARY", "ANTHROPIC_BEST_QUALITY")
    monkeypatch.setenv("INPUT_USER_PROMPT", "hello")
    built = []

    class FakeChack:
        def __init__(self, config, *args, **kwargs):
            built.append(config)

        def run(self, *args, **kwargs):
            return SimpleNamespace(output="ok", error="")

    monkeypatch.setattr(github_action, "Chack", FakeChack)
    return built


@pytest.mark.parametrize("name", ["INPUT_CLAUDE_ACCESS_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_ACCESS_TOKEN"])
def test_claude_provider_accepts_a_subscription_token_without_api_key(monkeypatch, claude_action, name):
    monkeypatch.setenv(name, "subscription-token")

    github_action.main()

    assert claude_action[0].model.provider == "claude"
    assert resolve_api_key_type(claude_action[0]) == "anthropic"
    assert os.environ["CLAUDE_CODE_OAUTH_TOKEN"] == "subscription-token"


def test_claude_provider_still_accepts_an_api_key(monkeypatch, claude_action):
    monkeypatch.setenv("INPUT_ANTHROPIC_API_KEY", "api-key")

    github_action.main()

    assert claude_action[0].model.provider == "claude"
    assert os.environ["CLAUDE_CODE_OAUTH_TOKEN"] == ""


def test_claude_provider_without_credentials_fails(claude_action):
    with pytest.raises(SystemExit, match="CLAUDE_CODE_OAUTH_TOKEN"):
        github_action.main()
    assert claude_action == []
