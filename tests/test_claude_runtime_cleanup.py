"""A finished Claude run leaves none of its session files on disk."""

from pathlib import Path

from chack_agent.backends.claude_code_backend import ClaudeCodeExecutor


def _executor(monkeypatch, base: Path) -> ClaudeCodeExecutor:
    monkeypatch.setenv("CHACK_CLAUDE_HOME_BASE", str(base))
    executor = object.__new__(ClaudeCodeExecutor)
    executor._claude_home = None
    return executor


def test_cleanup_removes_the_session_home_and_keeps_the_others(tmp_path, monkeypatch):
    base = tmp_path / "chack"
    other = base / "other-session"
    other.mkdir(parents=True)
    executor = _executor(monkeypatch, base)
    monkeypatch.setattr(executor, "_write_claude_settings", lambda home: None)
    executor._ensure_claude_home_and_settings()
    env: dict[str, str] = {}
    executor._set_env_or_file(
        env, "TOOLS", "x" * 2_000_000, path_env_key="TOOLS_PATH", prefix="tools_",
    )
    payload = Path(env["TOOLS_PATH"])
    assert payload.is_file() and base in payload.parents

    assert executor.cleanup_runtime_artifacts() is True
    assert not payload.exists()
    assert list(base.iterdir()) == [other]
    assert executor.cleanup_runtime_artifacts() is False


def test_cleanup_never_removes_the_base_or_an_outside_directory(tmp_path, monkeypatch):
    base = tmp_path / "chack"
    outside = tmp_path / "outside"
    base.mkdir()
    outside.mkdir()
    executor = _executor(monkeypatch, base)
    for home in (base, outside):
        executor._claude_home = str(home)
        assert executor.cleanup_runtime_artifacts() is False
        assert home.is_dir()
