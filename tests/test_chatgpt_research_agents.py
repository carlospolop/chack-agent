from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import threading
import time
from typing import Any
from unittest.mock import MagicMock

import pytest

from chack_tools.agents_toolset import AgentsToolset
from chack_tools.chatgpt_research_agents import (
    CHATGPT_DEEP_OUTPUT_TIMEOUT_SECONDS,
    CHATGPT_PRO_OUTPUT_TIMEOUT_SECONDS,
    CHATGPT_XHIGH_OUTPUT_TIMEOUT_SECONDS,
    _COMPOSER_SELECTORS,
    _XHIGH_COMPAT_PROMPT_PREFIX,
    ChatGPTWebResearchAgentTool,
    ChatGPTWebResearchError,
    resolve_chatgpt_timeout_seconds,
)
from chack_tools.chatgpt_async_client import ChatGPTAsyncApiClient, ChatGPTAsyncApiError
from chack_tools.cancellation import reset_cancellation_event, set_cancellation_event
from chack_tools.config import ToolsConfig
from chack_tools.researcher_administrator_agent import (
    ResearcherAdministratorAgentTool,
    normalize_researcher_name,
)


@pytest.fixture(autouse=True)
def _isolate_async_broker_environment(monkeypatch):
    """Unit tests must never inherit credentials for the production broker."""
    for name in (
        "CHACK_CHATGPT_ASYNC_API_URL",
        "CHACK_CHATGPT_ASYNC_API_SECRET",
        "CHACK_CHATGPT_EXECUTION_BACKEND",
    ):
        monkeypatch.delenv(name, raising=False)


def _tool_names(tools):
    return {str(getattr(tool, "name", "")) for tool in tools}


def test_chatgpt_research_tools_register_only_when_enabled():
    off = AgentsToolset(ToolsConfig(), model_provider="openai", default_model="gpt-5-mini")
    assert "deepchatgpt_researcher" not in _tool_names(off.tools)
    assert "prochatgpt_researcher" not in _tool_names(off.tools)
    assert "chatgptxhigh" not in _tool_names(off.tools)

    on = AgentsToolset(
        ToolsConfig(
            deepchatgpt_enabled=True,
            prochatgpt_enabled=True,
            chatgptxhigh_enabled=True,
        ),
        model_provider="openai",
        default_model="gpt-5-mini",
    )
    assert {
        "deepchatgpt_researcher",
        "prochatgpt_researcher",
        "chatgptxhigh",
    } <= _tool_names(on.tools)


def test_chatgpt_modes_have_distinct_total_output_deadlines():
    config = ToolsConfig()
    assert resolve_chatgpt_timeout_seconds(config, "pro") == 120 * 60
    assert resolve_chatgpt_timeout_seconds(config, "xhigh") == 30 * 60
    assert resolve_chatgpt_timeout_seconds(config, "deep") == 75 * 60
    assert CHATGPT_PRO_OUTPUT_TIMEOUT_SECONDS == 7200
    assert CHATGPT_XHIGH_OUTPUT_TIMEOUT_SECONDS == 1800
    assert CHATGPT_DEEP_OUTPUT_TIMEOUT_SECONDS == 4500


def test_browser_progress_can_report_source_url_count(monkeypatch):
    events = []
    helper = ChatGPTWebResearchAgentTool(ToolsConfig(), mode="deep")
    monkeypatch.setattr(
        "chack_tools.chatgpt_research_agents.current_log_context",
        lambda: {"_chack_tool_progress_callback": lambda event, payload: events.append((event, payload))},
    )

    helper._emit_progress(
        "answer_extracted",
        answer_chars=1234,
        source_url_count=7,
        running=False,
    )

    assert events[0][0] == "research_progress"
    assert events[0][1]["answer_chars"] == 1234
    assert events[0][1]["source_url_count"] == 7
    assert events[0][1]["running"] is False


class _ModeLocator:
    def __init__(self, page, role, pattern, label=""):
        self.page = page
        self.role = role
        self.pattern = pattern
        self.label = label

    def count(self):
        if self.role == "button":
            return 1 if self.pattern.search(self.page.selected) else 0
        return 0

    def nth(self, _index):
        return self

    def is_visible(self):
        return True

    def inner_text(self, timeout=0):
        return self.page.selected

    def get_attribute(self, name):
        if name == "aria-label":
            return self.page.selected
        return None

    def click(self, timeout=0):
        assert timeout == 5000
        self.page.menu_open = True
        self.page.clicks.append(f"open:{self.page.selected}")


class _TextLocator:
    def __init__(self, page):
        self.page = page

    def count(self):
        return 1 if self.page.menu_open else 0

    def nth(self, _index):
        return self

    def is_visible(self):
        return True

    def inner_text(self, timeout=0):
        return f"{self.page.selected}, {self.page.power + 1} of 5. Use Left and Right arrow keys to adjust power."


class _SliderLocator:
    def __init__(self, page):
        self.page = page

    def count(self):
        return 1 if self.page.menu_open else 0

    def nth(self, _index):
        return self

    def is_visible(self):
        return True

    def get_attribute(self, name):
        return {
            "aria-valuemin": "0",
            "aria-valuemax": "4",
            "aria-valuenow": str(self.page.power),
        }.get(name)

    def press(self, key, timeout=0):
        assert timeout == 5000
        if key == "ArrowRight":
            self.page.power = min(4, self.page.power + 1)
        elif key == "ArrowLeft":
            self.page.power = max(0, self.page.power - 1)
        self.page.selected = self.page.options[self.page.power]
        self.page.clicks.append(f"power:{key}")


class _EmptyLocator:
    def count(self):
        return 0


class _ModePage:
    options = ("Instant", "Medium", "High", "Extra High", "Pro")

    def __init__(self, selected):
        self.power = self.options.index(selected)
        self.selected = selected
        self.menu_open = False
        self.clicks = []

    def get_by_role(self, role, name=None):
        if role == "button":
            return _ModeLocator(self, role, name)
        if role == "menu":
            return _TextLocator(self)
        return _EmptyLocator()

    def get_by_text(self, _name):
        return _EmptyLocator()

    def locator(self, selector) -> Any:
        if "data-composer-transition-slot='trailing'" in selector:
            return _ModeLocator(self, "button", re.compile(r".*"))
        if "role='slider'" in selector:
            return _SliderLocator(self)
        if "composer-model-picker-slider-simple-view" in selector or "[role='menu']" in selector:
            return _TextLocator(self)
        return _EmptyLocator()

    def wait_for_timeout(self, milliseconds):
        assert milliseconds in {250, 500}


@pytest.mark.parametrize(
    ("mode", "starting", "expected", "expected_power"),
    [
        ("pro", "Extra High", "Pro", "5/5"),
        ("pro", "Pro", "Pro", "5/5"),
        ("xhigh", "Pro", "Extra High", "4/5"),
        ("xhigh", "High", "Extra High", "4/5"),
    ],
)
def test_current_power_picker_selects_distinct_pro_and_xhigh_levels(mode, starting, expected, expected_power):
    helper = ChatGPTWebResearchAgentTool(ToolsConfig(), mode=mode)
    page = _ModePage(starting)
    selected = helper._select_reasoning_mode(page)
    assert page.selected == expected
    assert selected["selected_effort"] == expected
    assert selected["selected_power"] == expected_power
    assert page.clicks[0] == f"open:{starting}"


class _AccessibleModelButton:
    def __init__(self, page):
        self.page = page

    def count(self):
        return 1

    def nth(self, _index):
        return self

    def is_visible(self):
        return True

    def click(self, timeout=0):
        assert timeout == 5000
        self.page.menu_open = not self.page.menu_open
        self.page.clicks.append("open:Select ChatGPT model")


class _AccessibleModelPage(_ModePage):
    """Current UI: composer has no trailing slot or accessible effort name."""

    @property
    def keyboard(self):
        return self

    def press(self, key):
        assert key == "Escape"
        self.menu_open = False
        self.clicks.append("dismiss:picker")

    def get_by_role(self, role, name=None):
        if role == "button":
            return _EmptyLocator()
        return super().get_by_role(role, name)

    def locator(self, selector):
        if selector == "button[aria-haspopup='menu'][aria-label='Select ChatGPT model']":
            return _AccessibleModelButton(self)
        if "data-composer-transition-slot='trailing'" in selector:
            return _EmptyLocator()
        if selector in ("button[data-testid='model-switcher-dropdown-button']", "button[aria-haspopup='menu']"):
            return _EmptyLocator()  # Sidebar Chat-actions buttons are not the picker.
        return super().locator(selector)


def test_current_accessible_model_button_selects_xhigh_then_pro_without_sidebar_guessing():
    page = _AccessibleModelPage("Pro")
    for mode in ("xhigh", "pro"):
        level, effort = {"xhigh": ("4/5", "Extra High"), "pro": ("5/5", "Pro")}[mode]
        selected = ChatGPTWebResearchAgentTool(ToolsConfig(), mode=mode)._select_reasoning_mode(page)
        assert selected["selected_effort"] == effort
        assert selected["selected_power"] == level
        assert page.selected == effort
        assert page.menu_open is False
    assert page.clicks.count("open:Select ChatGPT model") == 2
    assert "power:ArrowLeft" in page.clicks
    assert "power:ArrowRight" in page.clicks


def test_reasoning_mode_selector_retries_transient_hydration_failures(monkeypatch):
    helper = ChatGPTWebResearchAgentTool(ToolsConfig(), mode="pro")
    calls = []

    def select(_page):
        calls.append("select")
        if len(calls) < 3:
            raise ChatGPTWebResearchError("selector not hydrated")
        return {"selected_effort": "Pro", "selected_power": "5/5"}

    class Keyboard:
        def press(self, key):
            assert key == "Escape"

    class Page:
        keyboard = Keyboard()

        def __init__(self):
            self.reloads = 0

        def wait_for_timeout(self, _milliseconds):
            return None

        def reload(self, **kwargs):
            assert kwargs == {"wait_until": "domcontentloaded", "timeout": 60000}
            self.reloads += 1

        def wait_for_selector(self, selector, **kwargs):
            assert set(selector.split(", ")) == set(_COMPOSER_SELECTORS)
            assert kwargs == {"state": "visible", "timeout": 30000}

    page = Page()
    monkeypatch.setattr(helper, "_select_reasoning_mode", select)

    selected = helper._select_reasoning_mode_with_retry(page)

    assert selected["selected_effort"] == "Pro"
    assert selected["selector_attempts"] == 3
    assert page.reloads == 2
    assert len(calls) == 3


@pytest.mark.parametrize("active_selector", (
    "#prompt-textarea",
    "div.ProseMirror[contenteditable='true']",
    "[contenteditable='true'][data-virtualkeyboard='true']",
    "textarea[placeholder]",
))
def test_composer_hydration_wait_accepts_every_supported_editor(active_selector):
    class Locator:
        first = None

        def __init__(self, selector):
            self.selector = selector
            self.first = self

        def count(self):
            return int(self.selector == active_selector)

        def is_visible(self):
            return True

    class Page:
        def wait_for_selector(self, selector, **kwargs):
            assert active_selector in selector.split(", ")
            assert kwargs == {"state": "visible", "timeout": 30000}

        def locator(self, selector):
            return Locator(selector)

    page = Page()
    ChatGPTWebResearchAgentTool._wait_for_composer(page)
    assert ChatGPTWebResearchAgentTool._composer(page).selector == active_selector


def test_chatgpt_research_tool_accepts_and_runs_five_prompts_in_parallel(monkeypatch):
    helper = ChatGPTWebResearchAgentTool(ToolsConfig(), mode="pro")
    barrier = threading.Barrier(5)
    lock = threading.Lock()
    active = 0
    maximum_active = 0

    def run_single(prompt, *, save_artifacts):
        nonlocal active, maximum_active
        assert not save_artifacts
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
        barrier.wait(timeout=5)
        time.sleep(0.02)
        with lock:
            active -= 1
        return f"answer:{prompt[-1]}"

    monkeypatch.setattr(helper, "_run_single", run_single)
    output = helper.run([("P" * 100) + str(index) for index in range(5)])
    assert maximum_active == 5
    assert output.count("SUBAGENT_RESULT_") == 5


def test_mode_specific_timeout_overrides_legacy_shared_timeout():
    config = ToolsConfig(
        chatgpt_pro_timeout_seconds=321,
        chatgpt_xhigh_timeout_seconds=987,
        chatgpt_deep_timeout_seconds=654,
        chatgpt_research_timeout_seconds=999,
    )
    assert resolve_chatgpt_timeout_seconds(config, "pro") == 321
    assert resolve_chatgpt_timeout_seconds(config, "xhigh") == 987
    assert resolve_chatgpt_timeout_seconds(config, "deep") == 654


def test_default_xhigh_timeout_and_async_wait_are_bounded():
    config = ToolsConfig()
    helper = ChatGPTWebResearchAgentTool(config, mode="xhigh")
    assert config.chatgpt_xhigh_timeout_seconds is None
    assert resolve_chatgpt_timeout_seconds(config, "xhigh") == 1800
    assert helper._async_max_wait_seconds() == 2100
    assert config.researcher_administrator_child_timeout_seconds >= helper._async_max_wait_seconds()


def test_xhigh_async_wait_caps_stale_legacy_values_at_timeout_plus_grace():
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(
            chatgpt_xhigh_timeout_seconds=1800,
            chatgpt_async_max_wait_seconds=10800,
            chatgpt_force_answer_grace_seconds=300,
        ),
        mode="xhigh",
    )
    assert helper._async_max_wait_seconds() == 2100


def test_legacy_shared_timeout_remains_a_compatibility_fallback():
    config = ToolsConfig(chatgpt_research_timeout_seconds=777)
    assert resolve_chatgpt_timeout_seconds(config, "pro") == 777
    assert resolve_chatgpt_timeout_seconds(config, "xhigh") == 777
    assert resolve_chatgpt_timeout_seconds(config, "deep") == 777


def test_chatgpt_aliases_are_accepted_by_administrator():
    assert normalize_researcher_name("chatgpt-deep") == "deepchatgpt"
    assert normalize_researcher_name("prochatgpt_researcher") == "prochatgpt"
    assert normalize_researcher_name("chatgpt_xhigh") == "chatgptxhigh"
    assert normalize_researcher_name("chatgptxhigh") == "chatgptxhigh"

    helper = ResearcherAdministratorAgentTool(
        ToolsConfig(
            deepchatgpt_enabled=True,
            prochatgpt_enabled=True,
            chatgptxhigh_enabled=True,
        ),
        model_provider="openai",
        fallback_model="gpt-5-mini",
        researchers=["chatgpt_deep", "chatgpt_pro", "chatgpt_xhigh"],
    )
    assert helper._enabled_researchers() == [
        "deepchatgpt",
        "prochatgpt",
        "chatgptxhigh",
    ]


def test_successful_chatgpt_run_uses_researcher_contract(monkeypatch, tmp_path):
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(
            chatgpt_execution_backend="local",
            knowledge_enabled=True,
            knowledge_mode="read_write",
            knowledge_base="lipedema",
        ),
        mode="pro",
    )
    evidence = tmp_path / "evidence"
    monkeypatch.setattr(
        "chack_tools.chatgpt_research_agents.create_subagent_evidence_dir",
        lambda *_args, **_kwargs: str(evidence),
    )
    search_call = {}

    def fake_search(_store, query, knowledge_base, **kwargs):
        search_call.update(query=query, knowledge_base=knowledge_base, **kwargs)
        return {
            "knowledge_base": knowledge_base,
            "query": query,
            "vector_requested": kwargs["vector_limit"],
            "exact_requested": kwargs["exact_limit"],
            "max_returned_text_chars": kwargs["max_chars"],
            "results": [{
                "source_path": "researches/source.md",
                "source_url": "https://example.test/primary",
                "content_hash": "abc123",
                "chunk_index": 2,
                "vector_rank": 1,
                "exact_rank": None,
                "text": "Prior sourced finding that must be verified against the primary source.",
            }],
        }

    monkeypatch.setattr(
        "chack_tools.chatgpt_research_agents.KnowledgeStore.search",
        fake_search,
    )
    submitted_prompts = []
    monkeypatch.setattr(
        helper,
        "_browser_research",
        lambda submitted_prompt, **_kwargs: (
            submitted_prompts.append(submitted_prompt) or
            "A" * 2500,
            "https://chatgpt.com/c/test-conversation",
            {"mode": "pro", "terminal_state": "extracted", "answer_chars": 2500},
        ),
    )

    payload = json.loads(helper._run_single("P" * 500, save_artifacts=True))
    assert payload["research_worked"] is True
    assert payload["tool_call_counts"] == {"knowledge_search": 1, "chatgpt_web": 1}
    assert payload["total_tool_calls"] == 2
    run_dir = Path(payload["evidence_data_path"])
    assert run_dir.parent == evidence
    assert run_dir.name.startswith("run-")
    assert payload["full_research_review"] == "A" * 2500
    assert len(payload["overall_summary"]) == 1000
    assert 1 <= len(payload["findings"]) <= 8
    assert "final_research_review" not in payload
    assert {row["filename"] for row in payload["key_artifacts"]} == {
        "chatgpt-pro-response.md",
        "chatgpt-request.md",
        "chatgpt-run.json",
        "knowledge-retrieval.json",
    }
    assert [(row["filename"], row["disposition"]) for row in payload["knowledge_candidates"]] == [
        ("chatgpt-pro-response.md", "ingest_candidate"),
        ("chatgpt-request.md", "archive_only"),
        ("chatgpt-run.json", "archive_only"),
        ("knowledge-retrieval.json", "archive_only"),
    ]
    assert (run_dir / "chatgpt-pro-response.md").read_text() == "A" * 2500
    assert len(submitted_prompts) == 1
    assert "CURATED LOCAL KNOWLEDGE PREFETCH" in submitted_prompts[0]
    assert '"knowledge_base":"lipedema"' in submitted_prompts[0]
    assert "Prior sourced finding" in submitted_prompts[0]
    assert submitted_prompts[0].endswith("P" * 500)
    receipt = json.loads((run_dir / "knowledge-retrieval.json").read_text())
    assert receipt["knowledge_base"] == "lipedema"
    assert receipt["result_count"] == 1
    assert receipt["sources"][0]["source_path"] == "researches/source.md"
    assert search_call["vector_limit"] == 6
    assert search_call["exact_limit"] == 4
    assert search_call["max_chars"] == 6000


def test_browser_knowledge_prefetch_limits_are_operator_configurable(monkeypatch):
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(
            knowledge_enabled=True,
            knowledge_mode="read",
            knowledge_base="lipedema",
            knowledge_max_return_chars=5000,
            knowledge_browser_vector_results=3,
            knowledge_browser_exact_results=2,
            knowledge_browser_max_return_chars=9000,
        ),
        mode="deep",
    )
    seen = {}

    def fake_search(_store, query, knowledge_base, **kwargs):
        seen.update(kwargs)
        return {
            "knowledge_base": knowledge_base,
            "query": query,
            "vector_requested": kwargs["vector_limit"],
            "exact_requested": kwargs["exact_limit"],
            "max_returned_text_chars": kwargs["max_chars"],
            "results": [{"source_path": "known.md", "text": "Known evidence."}],
        }

    monkeypatch.setattr(
        "chack_tools.chatgpt_research_agents.KnowledgeStore.search",
        fake_search,
    )
    _prompt, receipt = helper._prefetch_knowledge("A focused research request")

    assert seen == {"vector_limit": 3, "exact_limit": 2, "max_chars": 5000}
    assert receipt["vector_requested"] == 3
    assert receipt["exact_requested"] == 2
    assert receipt["max_returned_text_chars"] == 5000


def test_chatgpt_browser_knowledge_prefetch_fails_closed(monkeypatch, tmp_path):
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(
            chatgpt_execution_backend="local",
            knowledge_enabled=True,
            knowledge_mode="read",
            knowledge_base="lipedema",
        ),
        mode="deep",
    )
    monkeypatch.setattr(
        "chack_tools.chatgpt_research_agents.create_subagent_evidence_dir",
        lambda *_args, **_kwargs: str(tmp_path / "evidence"),
    )
    monkeypatch.setattr(
        "chack_tools.chatgpt_research_agents.KnowledgeStore.search",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("qdrant unavailable")),
    )
    browser_called = False

    def browser(*_args, **_kwargs):
        nonlocal browser_called
        browser_called = True
        return "unexpected", "", {}

    monkeypatch.setattr(helper, "_browser_research", browser)
    payload = json.loads(helper._run_single("Research prompt " * 50, save_artifacts=True))

    assert payload["research_worked"] is False
    assert "Required read-only knowledge prefetch failed" in payload["failure_reason"]
    assert payload["tool_call_counts"] == {"knowledge_search": 1}
    assert payload["total_tool_calls"] == 1
    assert browser_called is False
    run_dir = Path(payload["evidence_data_path"])
    assert (run_dir / "chatgpt-request.md").is_file()
    assert not (run_dir / "knowledge-retrieval.json").exists()


@pytest.mark.parametrize("mode", ["pro", "deep", "xhigh"])
def test_chatgpt_knowledge_prefetch_recovers_after_transient_qdrant_outage(monkeypatch, mode):
    from qdrant_client.http.exceptions import ResponseHandlingException

    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(knowledge_enabled=True, knowledge_mode="read", knowledge_base="lipedema"),
        mode=mode,
    )
    attempts = []
    sleeps = []

    def intermittent_search(*_args, **_kwargs):
        attempts.append(True)
        if len(attempts) <= 2:
            raise ResponseHandlingException(ConnectionRefusedError("unavailable"))
        return {
            "knowledge_base": "lipedema", "query": "prompt", "results": [{"text": "prior study"}],
            "vector_requested": 6, "exact_requested": 4, "max_returned_text_chars": 6000,
        }

    monkeypatch.setattr("chack_tools.chatgpt_research_agents.KnowledgeStore.search", intermittent_search)
    monkeypatch.setattr("chack_tools.chatgpt_research_agents.time.sleep", sleeps.append)
    prompt, receipt = helper._prefetch_knowledge("Research the clinical evidence on lipedema")
    assert len(attempts) == 3
    assert sleeps == [5, 10]
    assert "prior study" in prompt
    assert receipt["result_count"] == 1


def test_chatgpt_knowledge_prefetch_keeps_required_read_after_retry_exhaustion(monkeypatch, tmp_path):
    from qdrant_client.http.exceptions import ResponseHandlingException

    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(knowledge_enabled=True, knowledge_mode="read", knowledge_base="lipedema"),
        mode="pro",
    )
    monkeypatch.setattr(
        "chack_tools.chatgpt_research_agents.create_subagent_evidence_dir",
        lambda *_args, **_kwargs: str(tmp_path / "evidence"),
    )
    attempts = []
    def always_down(*_args, **_kwargs):
        attempts.append(True)
        raise ResponseHandlingException(ConnectionRefusedError("unavailable"))

    monkeypatch.setattr(
        "chack_tools.chatgpt_research_agents.KnowledgeStore.search", always_down,
    )
    sleeps = []
    monkeypatch.setattr("chack_tools.chatgpt_research_agents.time.sleep", sleeps.append)
    monkeypatch.setattr(helper, "_research", lambda *_args, **_kwargs: pytest.fail("browser was contacted"))
    payload = json.loads(helper._run_single("Research the clinical evidence on lipedema " * 4, save_artifacts=True))
    assert not payload["research_worked"]
    assert "Required read-only knowledge prefetch failed" in payload["failure_reason"]
    assert len(attempts) == 6
    assert sleeps == [5, 10, 20, 30, 30]


def test_five_same_mode_runs_use_distinct_artifact_directories(monkeypatch, tmp_path):
    # Explicit local mode prevents a developer's broker environment from turning
    # this browser-mocked concurrency test into five real Pro submissions.
    helper = ChatGPTWebResearchAgentTool(ToolsConfig(chatgpt_execution_backend="local"), mode="pro")
    evidence = tmp_path / "evidence"
    monkeypatch.setattr(
        "chack_tools.chatgpt_research_agents.create_subagent_evidence_dir",
        lambda *_args, **_kwargs: str(evidence),
    )
    barrier = threading.Barrier(5)

    def browser(_prompt, *, run_state_path, partial_path):
        assert run_state_path.parent == partial_path.parent
        barrier.wait(timeout=5)
        return "A" * 500, "", {"terminal_state": "extracted"}

    monkeypatch.setattr(helper, "_browser_research", browser)
    prompts = [f"Prompt {index} " * 60 for index in range(5)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        payloads = [json.loads(future.result()) for future in [pool.submit(helper._run_single, prompt, save_artifacts=True) for prompt in prompts]]

    run_dirs = [Path(payload["evidence_data_path"]) for payload in payloads]
    assert len(set(run_dirs)) == 5
    assert all(path.parent == evidence for path in run_dirs)
    assert {path.joinpath("chatgpt-request.md").read_text() for path in run_dirs} == set(prompts)


def test_auto_backend_fails_closed_when_any_remote_setting_is_present(monkeypatch):
    helper = ChatGPTWebResearchAgentTool(ToolsConfig(), mode="pro")
    monkeypatch.delenv("CHACK_CHATGPT_ASYNC_API_URL", raising=False)
    monkeypatch.delenv("CHACK_CHATGPT_ASYNC_API_SECRET", raising=False)
    assert helper._execution_backend() == "local"

    monkeypatch.setenv("CHACK_CHATGPT_ASYNC_API_URL", "https://broker.example")
    assert helper._execution_backend() == "remote"
    with pytest.raises(ChatGPTWebResearchError, match="requires CHACK_CHATGPT_ASYNC_API_URL"):
        helper._async_client()

    monkeypatch.setenv("CHACK_CHATGPT_ASYNC_API_SECRET", "test-secret")
    assert helper._execution_backend() == "remote"

    local = ChatGPTWebResearchAgentTool(ToolsConfig(chatgpt_execution_backend="local"), mode="deep")
    assert local._execution_backend() == "local"


def test_remote_backend_submits_polls_and_preserves_result(monkeypatch, tmp_path):
    class FakeClient:
        def __init__(self):
            self.polls = 0

        def submit(self, **kwargs):
            assert kwargs["mode"] == "deep"
            assert kwargs["prompt"] == "P" * 500
            assert kwargs["output_timeout_seconds"] == 4500
            assert kwargs["idempotency_key"]
            return {"job_id": "job_00000000-0000-0000-0000-000000000001", "status": "QUEUED"}

        def status(self, _job_id):
            self.polls += 1
            if self.polls == 1:
                return {"status": "RUNNING", "stage": "browser_running", "answer_chars": 100}
            return {"status": "SUCCEEDED", "stage": "extracted", "answer_chars": 2500}

        def result(self, _job_id):
            return {
                "status": "SUCCEEDED",
                "result": "R" * 2500,
                "partial_result": "",
                "metadata": {"conversation_url": "https://chatgpt.com/c/remote-test"},
            }

    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(
            chatgpt_execution_backend="remote",
            chatgpt_async_api_url="https://broker.example",
            chatgpt_async_api_secret="test-secret",
            chatgpt_async_poll_seconds=2,
        ),
        mode="deep",
    )
    fake = FakeClient()
    monkeypatch.setattr(helper, "_async_client", lambda: fake)
    monkeypatch.setattr("chack_tools.chatgpt_research_agents.time.sleep", lambda *_args: None)
    run_state = tmp_path / "run.json"
    partial = tmp_path / "partial.md"

    answer, url, metadata = helper._remote_research(
        "P" * 500,
        run_state_path=run_state,
        partial_path=partial,
    )
    assert answer == "R" * 2500
    assert url == ""
    assert "conversation_url" not in metadata
    assert metadata["execution_backend"] == "remote"
    assert metadata["remote_status"] == "SUCCEEDED"
    assert json.loads(run_state.read_text())["remote_job_id"].startswith("job_")


def test_xhigh_remote_backend_submits_exact_mode_and_preserves_result(monkeypatch, tmp_path):
    class FakeClient:
        def submit(self, **kwargs):
            assert kwargs["mode"] == "xhigh"
            assert kwargs["output_timeout_seconds"] == 1800
            return {
                "job_id": "job_00000000-0000-0000-0000-000000000002",
                "status": "QUEUED",
            }

        def status(self, _job_id):
            return {"status": "SUCCEEDED", "stage": "extracted", "answer_chars": 300}

        def result(self, _job_id):
            return {
                "status": "SUCCEEDED",
                "result": "XHIGH_OK " + ("R" * 300),
                "partial_result": "",
                "metadata": {"mode": "xhigh", "terminal_state": "extracted"},
            }

    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(chatgpt_execution_backend="remote"),
        mode="xhigh",
    )
    monkeypatch.setattr(helper, "_async_client", lambda: FakeClient())
    answer, url, metadata = helper._remote_research(
        "P" * 500,
        run_state_path=tmp_path / "run.json",
        partial_path=tmp_path / "partial.md",
    )
    assert answer.startswith("XHIGH_OK")
    assert url == ""
    assert metadata["mode"] == "xhigh"
    assert helper.tool_name == "chatgptxhigh"


def test_remote_backend_resubmits_after_a_browser_failure_without_output(monkeypatch, tmp_path):
    class FakeClient:
        def __init__(self, failures):
            self.failures = failures
            self.submissions = []

        def submit(self, **kwargs):
            self.submissions.append(kwargs)
            return {"job_id": f"job_{len(self.submissions)}"}

        def status(self, job_id):
            failed = int(job_id.split("_")[1]) <= self.failures
            return {"status": "FAILED" if failed else "SUCCEEDED", "answer_chars": 0 if failed else 300}

        def result(self, job_id):
            if int(job_id.split("_")[1]) <= self.failures:
                return {"status": "FAILED", "error_code": "BROWSER_EXECUTION_FAILED",
                        "error_message": "TimeoutError: Locator.click: Timeout 5000ms exceeded."}
            return {"status": "SUCCEEDED", "result": "R" * 300}

    helper = ChatGPTWebResearchAgentTool(ToolsConfig(chatgpt_execution_backend="remote"), mode="xhigh")
    monkeypatch.setattr("chack_tools.chatgpt_research_agents.time.sleep", lambda *_args: None)

    client = FakeClient(failures=2)
    monkeypatch.setattr(helper, "_async_client", lambda: client)
    answer, _, metadata = helper._remote_research(
        "P" * 500, run_state_path=tmp_path / "run.json", partial_path=tmp_path / "partial.md"
    )
    assert answer == "R" * 300
    assert metadata["remote_retry_count"] == 2
    assert len({call["idempotency_key"] for call in client.submissions}) == 3

    client = FakeClient(failures=3)
    monkeypatch.setattr(helper, "_async_client", lambda: client)
    with pytest.raises(ChatGPTWebResearchError, match="BROWSER_EXECUTION_FAILED"):
        helper._remote_research("P" * 500, run_state_path=tmp_path / "run.json", partial_path=tmp_path / "partial.md")
    assert len(client.submissions) == 3


def test_remote_backend_does_not_resubmit_other_failures(monkeypatch, tmp_path):
    class FakeClient:
        submissions = 0

        def submit(self, **_kwargs):
            self.submissions += 1
            return {"job_id": "job_1"}

        def status(self, _job_id):
            return {"status": "TIMED_OUT", "answer_chars": 0}

        def result(self, _job_id):
            return {"status": "TIMED_OUT", "error_code": "OUTPUT_TIMEOUT"}

    client = FakeClient()
    helper = ChatGPTWebResearchAgentTool(ToolsConfig(chatgpt_execution_backend="remote"), mode="xhigh")
    monkeypatch.setattr(helper, "_async_client", lambda: client)
    with pytest.raises(ChatGPTWebResearchError, match="TIMED_OUT"):
        helper._remote_research("P" * 500, run_state_path=tmp_path / "run.json", partial_path=tmp_path / "partial.md")
    assert client.submissions == 1


def test_remote_backend_honors_async_cancellation(monkeypatch, tmp_path):
    class FakeClient:
        def __init__(self):
            self.cancelled = []

        def submit(self, **_kwargs):
            return {"job_id": "job_cancelled"}

        def cancel(self, job_id):
            self.cancelled.append(job_id)
            return {"status": "CANCELLED"}

    client = FakeClient()
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(
            chatgpt_execution_backend="remote",
            chatgpt_async_api_url="https://broker.example",
            chatgpt_async_api_secret="test-secret",
        ),
        mode="xhigh",
    )
    monkeypatch.setattr(helper, "_async_client", lambda: client)
    event = threading.Event()
    event.set()
    token = set_cancellation_event(event)
    try:
        with pytest.raises(ChatGPTWebResearchError, match="cancelled"):
            helper._remote_research(
                "P" * 500,
                run_state_path=tmp_path / "run.json",
                partial_path=tmp_path / "partial.md",
            )
    finally:
        reset_cancellation_event(token)
    assert client.cancelled == ["job_cancelled"]


def test_xhigh_remote_backend_rolls_through_a_stale_broker_without_losing_real_mode(monkeypatch, tmp_path):
    class FakeClient:
        def __init__(self):
            self.submissions = []

        def submit(self, **kwargs):
            self.submissions.append(kwargs)
            if len(self.submissions) == 1:
                raise ChatGPTAsyncApiError(
                    "old broker",
                    status_code=400,
                    error_code="invalid_mode",
                )
            return {"job_id": "job_00000000-0000-0000-0000-000000000003"}

        def status(self, _job_id):
            return {"status": "SUCCEEDED", "stage": "extracted", "answer_chars": 300}

        def result(self, _job_id):
            return {
                "status": "SUCCEEDED",
                "result": "XHIGH_COMPAT_OK " + ("R" * 300),
                "metadata": {"mode": "xhigh", "terminal_state": "extracted"},
            }

    client = FakeClient()
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(chatgpt_execution_backend="remote"),
        mode="xhigh",
    )
    monkeypatch.setattr(helper, "_async_client", lambda: client)
    answer, _, metadata = helper._remote_research(
        "P" * 500,
        run_state_path=tmp_path / "run.json",
        partial_path=tmp_path / "partial.md",
    )
    assert answer.startswith("XHIGH_COMPAT_OK")
    assert metadata["mode"] == "xhigh"
    assert [call["mode"] for call in client.submissions] == ["xhigh", "pro"]
    assert client.submissions[1]["prompt"] == _XHIGH_COMPAT_PROMPT_PREFIX + ("P" * 500)
    assert client.submissions[0]["idempotency_key"] == client.submissions[1]["idempotency_key"]


def test_async_client_sends_bearer_secret_only_in_header():
    class Response:
        status_code = 202
        content = b"{}"

        @staticmethod
        def json():
            return {"job_id": "job_test"}

    class Session:
        def __init__(self):
            self.call = None

        def request(self, method, url, **kwargs):
            self.call = (method, url, kwargs)
            return Response()

    session = Session()
    client = ChatGPTAsyncApiClient("https://broker.example", "known-secret", session=session)  # type: ignore[arg-type]
    client.submit(mode="pro", prompt="P" * 100, idempotency_key="idem", output_timeout_seconds=5400)
    assert session.call is not None
    method, url, kwargs = session.call
    assert method == "POST"
    assert "known-secret" not in url
    assert kwargs["headers"]["authorization"] == "Bearer known-secret"
    assert "known-secret" not in json.dumps(kwargs["json"])
    assert kwargs["json"]["output_timeout_seconds"] == 5400
    assert kwargs["allow_redirects"] is False


def test_async_client_sets_and_clears_worker_drain():
    class Response:
        status_code = 200
        content = b"{}"

        @staticmethod
        def json():
            return {"draining": True}

    class Session:
        def __init__(self):
            self.calls = []

        def request(self, method, url, **kwargs):
            self.calls.append((method, url, kwargs))
            return Response()

    session = Session()
    client = ChatGPTAsyncApiClient("https://broker.example", "worker-secret", session=session)  # type: ignore[arg-type]
    client.set_worker_draining(worker_id="worker-a", draining=True, ttl_seconds=900)
    client.set_worker_draining(worker_id="worker-a", draining=False)

    assert session.calls[0][0:2] == ("POST", "https://broker.example/v1/chatgpt/worker/drain")
    assert session.calls[0][2]["json"] == {
        "worker_id": "worker-a",
        "draining": True,
        "ttl_seconds": 900,
    }
    assert session.calls[1][2]["json"] == {"worker_id": "worker-a", "draining": False}


def test_async_client_rejects_non_origin_or_credential_bearing_urls():
    for url in (
        "http://broker.example",
        "https://user:pass@broker.example",
        "https://broker.example/path",
        "https://broker.example?next=elsewhere",
    ):
        with pytest.raises(ValueError, match="clean HTTPS origin"):
            ChatGPTAsyncApiClient(url, "known-secret")


def test_deep_mode_selection_requires_the_actual_composer_mention(monkeypatch):
    page = MagicMock()
    composer = MagicMock()
    monkeypatch.setattr(ChatGPTWebResearchAgentTool, "_composer", lambda _page: composer)
    composer.locator.return_value.count.return_value = 1
    ChatGPTWebResearchAgentTool._select_deep_composer_mode(page)
    assert page.get_by_role.call_count == 2
    assert page.get_by_role.call_args_list[0].kwargs["name"].search("Add files and more")
    assert page.get_by_role.call_args_list[1].kwargs["name"].search("Deep research")
    composer.locator.assert_called_once_with('[app-mention-name="deep-research"]')

    composer.locator.return_value.count.return_value = 0
    with pytest.raises(ChatGPTWebResearchError, match="was not selected"):
        ChatGPTWebResearchAgentTool._select_deep_composer_mode(page)


def test_deep_send_fills_prompt_before_selecting_app(monkeypatch):
    page = MagicMock()
    composer = MagicMock()
    monkeypatch.setattr(ChatGPTWebResearchAgentTool, "_composer", lambda _page: composer)
    monkeypatch.setattr(ChatGPTWebResearchAgentTool, "_clear_stale_attachments", lambda _page: None)
    seen = []
    composer.fill.side_effect = lambda text: seen.append(("fill", text))
    monkeypatch.setattr(
        ChatGPTWebResearchAgentTool, "_select_deep_composer_mode",
        lambda _page: seen.append(("select", "deep")),
    )
    page.locator.return_value.count.return_value = 1
    page.locator.return_value.first.is_visible.return_value = True
    page.locator.return_value.first.is_enabled.return_value = True
    ChatGPTWebResearchAgentTool._send(page, "Synthetic research question", deep=True)
    assert seen == [("fill", ""), ("fill", "Synthetic research question"), ("select", "deep")]
    page.locator.return_value.first.click.assert_called_once()


def test_deep_connector_discovery_accepts_current_hyphenated_target_url(monkeypatch):
    target = {
        "type": "iframe",
        "id": "connector-target",
        "parentId": "parent-target",
        "url": "https://connector-openai-deep-research.web-sandbox.oaiusercontent.com/",
        "webSocketDebuggerUrl": "ws://127.0.0.1/devtools/page/connector-target",
    }

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps([target]).encode()

    helper = ChatGPTWebResearchAgentTool(ToolsConfig(), mode="deep")
    monkeypatch.setattr(
        "chack_tools.chatgpt_research_agents.urllib.request.urlopen",
        lambda *_args, **_kwargs: Response(),
    )
    assert helper._deep_connector_target("parent-target", timeout_seconds=1) == target


def test_deep_research_counter_noise_is_removed_without_touching_normal_numbered_answers():
    noisy = (
        "Research completed in 8m ·\n"
        + "\n".join(str(i % 10) for i in range(30))
        + "\n citations · \nsearches\n10\n11\n2008\nExecutive summary\nSubstantive evidence.\n1\n\n"
        + "LIPEDEMA_DEEP_MCP_OK"
    )
    cleaned = ChatGPTWebResearchAgentTool._clean_extracted_text(noisy)
    assert "Executive summary" in cleaned
    assert "Substantive evidence." in cleaned
    assert "2008" in cleaned
    assert "LIPEDEMA_DEEP_MCP_OK" in cleaned
    assert "citations ·" not in cleaned
    assert "searches" not in cleaned
    assert not re.search(r"(?m)^\d{1,2}$", cleaned)

    normal = "1\nFirst finding\n2\nSecond finding"
    assert ChatGPTWebResearchAgentTool._clean_extracted_text(normal) == normal


def test_deep_connector_wait_path_applies_counter_cleanup(monkeypatch):
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(chatgpt_research_timeout_seconds=60, chatgpt_research_poll_seconds=1),
        mode="deep",
    )
    noisy = (
        "Research completed in 8m ·\n"
        + "\n".join(str(i % 10) for i in range(30))
        + "\nExecutive summary\n"
        + ("Substantive controlled-study evidence with limitations and direct interpretation. " * 30)
        + "\nFINAL_DEEP_BROWSER_EXTRACT_OK"
    )
    state = {
        "text": noisy,
        "links": [{"label": "Trial", "url": "https://example.org/trial"}],
        "completed": True,
        "hasStop": False,
    }
    monkeypatch.setattr(helper, "_deep_connector_state", lambda *_args, **_kwargs: state)
    monkeypatch.setattr("chack_tools.chatgpt_research_agents.time.sleep", lambda *_args: None)

    answer = helper._wait_and_extract_deep({"webSocketDebuggerUrl": "ws://test"})
    assert "FINAL_DEEP_BROWSER_EXTRACT_OK" in answer
    assert "https://example.org/trial" in answer
    assert not re.search(r"(?m)^\d{1,2}$", answer)


def test_source_links_are_preserved_deduplicated_and_tracking_is_removed():
    answer = ChatGPTWebResearchAgentTool._append_source_links(
        "Clinical synthesis.\n\nLIPEDEMA_PRO_MCP_OK",
        [
            {
                "label": "Wright et al., 2023",
                "url": "https://pubmed.ncbi.nlm.nih.gov/36519532/?utm_source=chatgpt.com",
            },
            {
                "label": "Duplicate",
                "url": "https://pubmed.ncbi.nlm.nih.gov/36519532/?utm_source=chatgpt.com",
            },
            {"label": "Relative UI asset", "url": "/cdn/citation"},
        ],
    )

    assert "Source links:" in answer
    assert answer.count("https://pubmed.ncbi.nlm.nih.gov/36519532/") == 1
    assert "utm_source" not in answer
    assert "/cdn/citation" not in answer
    assert answer.endswith("LIPEDEMA_PRO_MCP_OK")


def test_source_links_are_not_repeated_when_already_rendered_in_text():
    url = "https://example.org/study"
    answer = ChatGPTWebResearchAgentTool._append_source_links(
        f"Evidence: {url}",
        [{"label": "Study", "url": url}],
    )
    assert answer == f"Evidence: {url}"


def test_transport_marker_survives_chatgpt_attachment_footer_and_long_source_list():
    marker = "[CHACK_RESEARCH_COMPLETE_" + "a" * 32 + "]"
    raw = "Completed sourced report.\n" + marker + "\n\nfinal-report.pdf\nPDF\nmanifest.json\nCode"
    links = [{"label": f"Source {i}", "url": f"https://example.org/source/{i}"} for i in range(30)]
    answer = ChatGPTWebResearchAgentTool._append_source_links(raw, links)
    assert answer.endswith(marker)
    assert answer.count(marker) == 1
    assert len(answer) > 1000
    assert "https://example.org/source/29" in answer

    interim = marker + "\n" + "Still researching. " * 100
    not_terminal = ChatGPTWebResearchAgentTool._append_source_links(interim, links)
    assert not not_terminal.endswith(marker)


def test_new_chatgpt_markup_extracts_only_assistant_answer_and_sources():
    """The conversation UI no longer sets data-message-author-role."""
    class Locator:
        def __init__(self, text="", children=(), href=""):
            self.text, self.children, self.href = text, children, href

        def count(self):
            return len(self.children)

        def nth(self, index):
            return self.children[index]

        def inner_text(self, timeout=0):
            return self.text

        def get_attribute(self, name):
            return self.href if name == "href" else None

        def locator(self, selector):
            assert selector == "a[href]"
            return Locator(children=(Locator("Primary filing", href="https://example.org/filing"),))

    answer = Locator("Substantive specialist finding with cited evidence. " * 12)
    class Page:
        frames = []

        def locator(self, selector):
            if selector == 'main [data-markdown-text-style="assistant-message"]':
                return Locator(children=(answer,))
            if selector == '[data-message-author-role="assistant"]':
                return Locator()
            # A long user prompt must never be treated as research evidence.
            if selector == 'main [class*="MarkdownRoot"]':
                return Locator(children=(Locator("USER PROMPT " * 300), answer))
            raise AssertionError(f"unexpected selector: {selector}")

    extracted = ChatGPTWebResearchAgentTool._longest_answer(Page())
    assert "Substantive specialist finding" in extracted
    assert "https://example.org/filing" in extracted
    assert "USER PROMPT" not in extracted


def test_legacy_chatgpt_assistant_markup_still_extracts():
    class Locator:
        def __init__(self, text="", children=()):
            self.text, self.children = text, children

        def count(self):
            return len(self.children)

        def nth(self, index):
            return self.children[index]

        def inner_text(self, timeout=0):
            return self.text

        def locator(self, selector):
            assert selector == "a[href]"
            return Locator()

    class Page:
        frames = []

        def locator(self, selector):
            if selector == '[data-message-author-role="assistant"]':
                return Locator(children=(Locator("Legacy assistant answer"),))
            if selector == 'main [data-markdown-text-style="assistant-message"]':
                return Locator()
            raise AssertionError(f"unexpected selector: {selector}")

    assert ChatGPTWebResearchAgentTool._longest_answer(Page()) == "Legacy assistant answer"


@pytest.mark.parametrize("role_cue", ["search_key", "accessible_heading", "none"])
def test_assistant_extraction_survives_markup_changes_but_fails_closed(role_cue):
    """Use independent speaker cues, not a global Markdown/body selector."""
    class Locator:
        def __init__(self, text="", children=(), parent=None, href=""):
            self.text, self.children, self.parent, self.href = text, children, parent, href

        def count(self):
            return len(self.children)

        def nth(self, index):
            return self.children[index]

        def inner_text(self, timeout=0):
            return self.text

        def get_attribute(self, name):
            return self.href if name == "href" else None

        def locator(self, selector):
            if selector == "a[href]":
                return Locator(children=(Locator("Official source", href="https://example.org/source"),))
            if selector == ":scope > :not(h4):not(script):not(style)":
                return Locator(children=self.children)
            if selector == "xpath=..":
                return self.parent
            raise AssertionError(f"unexpected selector: {selector}")

    # Neither assistant content nor the user prompt has a Markdown class or a
    # data-markdown-text-style attribute. Only the role cue may distinguish them.
    answer = Locator("Specialist finding that remains readable after a CSS rename. " * 8)
    assistant_turn = Locator(children=(answer,))
    assistant_heading = Locator("ChatGPT said:", parent=assistant_turn)
    user_heading = Locator("You said", parent=Locator(children=(Locator("USER PROMPT " * 500),)))

    class Page:
        frames = []

        def locator(self, selector):
            if selector in (
                '[data-message-author-role="assistant"]',
                'main [data-markdown-text-style="assistant-message"]',
            ):
                return Locator()
            if selector == (
                'main [data-content-search-unit-key$=":assistant"], '
                'main [data-chatgpt-search-unit-key$=":assistant"]'
            ):
                return Locator(children=(assistant_turn,)) if role_cue == "search_key" else Locator()
            if selector == "main h4.sr-only":
                headings = (user_heading, assistant_heading) if role_cue == "accessible_heading" else (user_heading,)
                return Locator(children=headings)
            raise AssertionError(f"unexpected selector: {selector}")

    extracted = ChatGPTWebResearchAgentTool._longest_answer(Page())
    if role_cue == "none":
        assert extracted == ""  # Never mistake the long user prompt for evidence.
    else:
        assert "Specialist finding" in extracted
        assert "https://example.org/source" in extracted
        assert "USER PROMPT" not in extracted


def test_running_state_accepts_stop_answering_label():
    class Locator:
        def __init__(self, count):
            self._count = count

        def count(self):
            return self._count

    class Page:
        def get_by_role(self, _role, name):
            return Locator(1 if name.search("Stop answering") else 0)

    assert ChatGPTWebResearchAgentTool._is_running(Page()) is True


@pytest.mark.parametrize("label,expected", [("Stop", True), ("Detener", True), ("Stop Voice", False)])
def test_running_state_recognizes_generic_generation_stop_without_voice(label, expected):
    class Locator:
        def __init__(self, matches):
            self.matches = matches

        def count(self):
            return int(self.matches)

    class Page:
        def get_by_role(self, _role, name):
            return Locator(bool(name.search(label)))

    assert ChatGPTWebResearchAgentTool._is_running(Page()) is expected


def test_running_state_accepts_answer_now_label():
    class Locator:
        def count(self):
            return 1

    class Page:
        def get_by_role(self, _role, name):
            return Locator() if name.search("Answer now") else type("Empty", (), {"count": lambda self: 0})()

    assert ChatGPTWebResearchAgentTool._is_running(Page()) is True


def test_running_state_accepts_searching_the_web_label():
    class Locator:
        def count(self):
            return 1

    class Page:
        def get_by_role(self, _role, name):
            return Locator() if name.search("Searching the web") else type("Empty", (), {"count": lambda self: 0})()

    assert ChatGPTWebResearchAgentTool._is_running(Page()) is True


def test_pro_retries_one_provider_generation_error_within_original_deadline(monkeypatch, tmp_path):
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(chatgpt_pro_timeout_seconds=120, chatgpt_research_poll_seconds=2),
        mode="pro",
    )
    clock = {"now": 0.0}
    retries = []

    class Page:
        url = "https://chatgpt.com/c/provider-retry"

        def wait_for_timeout(self, milliseconds):
            clock["now"] += milliseconds / 1000.0

    monkeypatch.setattr("chack_tools.chatgpt_research_agents.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr(
        helper,
        "_click_provider_retry_if_present",
        lambda _page: retries.append(clock["now"]) is None if not retries else False,
    )
    monkeypatch.setattr(helper, "_click_answer_now_if_present", lambda _page: False)
    monkeypatch.setattr(helper, "_longest_answer", lambda _page: "R" * 500 if retries else "")
    monkeypatch.setattr(helper, "_is_running", lambda _page: False)
    run_state = tmp_path / "chatgpt-run.json"

    answer = helper._wait_and_extract(Page(), run_state_path=run_state)

    assert answer == "R" * 500
    assert retries == [0.0]
    assert clock["now"] == 6.0
    state = json.loads(run_state.read_text())
    assert state["provider_retry_count"] == 1


def test_pro_accepts_a_short_stable_completed_answer(monkeypatch):
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(chatgpt_pro_timeout_seconds=120, chatgpt_research_poll_seconds=2),
        mode="pro",
    )
    clock = {"now": 0.0}
    answer = "I received the repeated test prompt. What would you like me to do with it?"

    class Page:
        url = "https://chatgpt.com/c/short-answer"

        def wait_for_timeout(self, milliseconds):
            clock["now"] += milliseconds / 1000.0

    monkeypatch.setattr("chack_tools.chatgpt_research_agents.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr(helper, "_click_provider_retry_if_present", lambda _page: False)
    monkeypatch.setattr(helper, "_click_answer_now_if_present", lambda _page: False)
    monkeypatch.setattr(helper, "_longest_answer", lambda _page: answer)
    monkeypatch.setattr(helper, "_is_running", lambda _page: False)

    assert helper._wait_and_extract(Page()) == answer
    assert clock["now"] == 8.0


@pytest.mark.parametrize("mode", ["pro", "xhigh"])
def test_browser_does_not_finish_on_stable_interim_progress(monkeypatch, mode):
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(chatgpt_pro_timeout_seconds=500, chatgpt_xhigh_timeout_seconds=500,
                    chatgpt_research_poll_seconds=15), mode=mode,
    )
    marker = "[CHACK_RESEARCH_COMPLETE_TEST]"
    clock = {"now": 0.0}
    interim = "I am still checking the underlying evidence and have not finished yet. " * 5
    final = "Final answer with references and complete analysis. " * 30

    class Page:
        url = "https://chatgpt.com/c/interim"

        def wait_for_timeout(self, milliseconds):
            clock["now"] += milliseconds / 1000.0

    monkeypatch.setattr("chack_tools.chatgpt_research_agents.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr(helper, "_click_provider_retry_if_present", lambda _page: False)
    monkeypatch.setattr(helper, "_click_answer_now_if_present", lambda _page: False)
    monkeypatch.setattr(helper, "_longest_answer", lambda _page: (
        interim if clock["now"] < 140 else final + "\n" + marker
    ))
    monkeypatch.setattr(helper, "_is_running", lambda _page: False)
    assert helper._wait_and_extract(Page(), terminal_marker=marker) == final.strip()
    assert clock["now"] >= 140
    assert clock["now"] < 240


def test_deep_inline_report_waits_past_missing_connector_and_requires_marker(monkeypatch):
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(chatgpt_deep_timeout_seconds=300, chatgpt_research_poll_seconds=15), mode="deep",
    )
    clock = {"now": 0.0}
    marker = "[CHACK_RESEARCH_COMPLETE_TEST]"
    interim = "Research still running. " * 75
    final = "Complete inline Deep report with verified sources. " * 35

    class Page:
        url = "https://chatgpt.com/c/deep-inline"

        def wait_for_timeout(self, milliseconds):
            clock["now"] += milliseconds / 1000.0

    monkeypatch.setattr("chack_tools.chatgpt_research_agents.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr(helper, "_click_provider_retry_if_present", lambda _page: False)
    monkeypatch.setattr(helper, "_click_deep_start_if_present", lambda _page: False)
    monkeypatch.setattr(helper, "_longest_answer", lambda _page: (
        interim if clock["now"] < 90 else final + "\n" + marker
    ))
    monkeypatch.setattr(helper, "_is_running", lambda _page: False)
    assert helper._wait_and_extract(Page(), terminal_marker=marker) == final.strip()
    assert 90 <= clock["now"] < 150


def test_deep_inline_report_never_accepts_quiet_answer_without_terminal_marker(monkeypatch):
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(chatgpt_deep_timeout_seconds=300, chatgpt_research_poll_seconds=30), mode="deep",
    )
    clock = {"now": 0.0}

    class Page:
        url = "https://chatgpt.com/c/deep-incomplete"

        def wait_for_timeout(self, milliseconds):
            clock["now"] += milliseconds / 1000.0

    monkeypatch.setattr("chack_tools.chatgpt_research_agents.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr(helper, "_click_provider_retry_if_present", lambda _page: False)
    monkeypatch.setattr(helper, "_click_deep_start_if_present", lambda _page: False)
    monkeypatch.setattr(helper, "_longest_answer", lambda _page: "A" * 1500)
    monkeypatch.setattr(helper, "_is_running", lambda _page: False)
    with pytest.raises(ChatGPTWebResearchError, match="did not reach an extractable terminal state"):
        helper._wait_and_extract(Page(), terminal_marker="[missing]")
    assert clock["now"] == 300


@pytest.mark.parametrize("mode", ["pro", "xhigh"])
def test_stable_interim_never_finishes_without_completion_marker(monkeypatch, mode):
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(chatgpt_pro_timeout_seconds=400, chatgpt_xhigh_timeout_seconds=400,
                    chatgpt_research_poll_seconds=30), mode=mode,
    )
    clock = {"now": 0.0}

    class Page:
        url = "https://chatgpt.com/c/no-marker"

        def wait_for_timeout(self, milliseconds):
            clock["now"] += milliseconds / 1000.0

    monkeypatch.setattr("chack_tools.chatgpt_research_agents.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr(helper, "_click_provider_retry_if_present", lambda _page: False)
    monkeypatch.setattr(helper, "_click_answer_now_if_present", lambda _page: False)
    monkeypatch.setattr(helper, "_longest_answer", lambda _page: "A" * 300)
    monkeypatch.setattr(helper, "_is_running", lambda _page: False)
    with pytest.raises(ChatGPTWebResearchError, match="did not reach an extractable terminal state"):
        helper._wait_and_extract(Page(), terminal_marker="[missing]")
    assert clock["now"] == 400


@pytest.mark.parametrize("mode,answer", [("pro", "SMOKE_PRO_OK"), ("xhigh", "SMOKE_XHIGH_OK")])
def test_browser_accepts_stable_tiny_completed_verdict(monkeypatch, mode, answer):
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(chatgpt_pro_timeout_seconds=120, chatgpt_xhigh_timeout_seconds=120, chatgpt_research_poll_seconds=2),
        mode=mode,
    )
    clock = {"now": 0.0}

    class Page:
        url = "https://chatgpt.com/c/test"

        def wait_for_timeout(self, milliseconds):
            clock["now"] += milliseconds / 1000.0

    monkeypatch.setattr("chack_tools.chatgpt_research_agents.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr(helper, "_click_provider_retry_if_present", lambda _page: False)
    monkeypatch.setattr(helper, "_click_answer_now_if_present", lambda _page: False)
    monkeypatch.setattr(helper, "_longest_answer", lambda _page: answer)
    monkeypatch.setattr(helper, "_is_running", lambda _page: False)
    assert helper._wait_and_extract(Page()) == answer
    assert clock["now"] == 8.0


def test_pro_timeout_forces_answer_early_and_extracts_within_total_deadline(monkeypatch, tmp_path):
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(
            chatgpt_pro_timeout_seconds=120,
            chatgpt_research_poll_seconds=2,
            chatgpt_force_answer_grace_seconds=60,
        ),
        mode="pro",
    )
    clock = {"now": 0.0}
    clicked = []

    class Page:
        url = "https://chatgpt.com/c/forced-answer"

        def wait_for_timeout(self, milliseconds):
            clock["now"] += milliseconds / 1000.0

    monkeypatch.setattr("chack_tools.chatgpt_research_agents.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr(helper, "_click_answer_now_if_present", lambda _page: clicked.append(clock["now"]) or True)
    monkeypatch.setattr(helper, "_longest_answer", lambda _page: "R" * 300 if clicked else "")
    monkeypatch.setattr(helper, "_is_running", lambda _page: not bool(clicked))
    run_state = tmp_path / "chatgpt-run.json"
    partial = tmp_path / "partial.md"

    answer = helper._wait_and_extract(Page(), partial_path=partial, run_state_path=run_state)

    assert answer == "R" * 300
    assert clicked == [60.0]
    assert clock["now"] == 64.0
    assert clock["now"] < 120.0
    assert partial.read_text() == "R" * 300
    state = json.loads(run_state.read_text())
    assert state["forced_answer"] is True
    assert state["output_timeout_seconds"] == 120


def test_pro_answer_now_window_never_extends_total_output_deadline(monkeypatch):
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(
            chatgpt_pro_timeout_seconds=120,
            chatgpt_research_poll_seconds=10,
            chatgpt_force_answer_grace_seconds=60,
        ),
        mode="pro",
    )
    clock = {"now": 0.0}
    clicked = []

    class Page:
        url = "https://chatgpt.com/c/broken"

        def wait_for_timeout(self, milliseconds):
            clock["now"] += milliseconds / 1000.0

    monkeypatch.setattr("chack_tools.chatgpt_research_agents.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr(helper, "_click_answer_now_if_present", lambda _page: clicked.append(clock["now"]) or True)
    monkeypatch.setattr(helper, "_longest_answer", lambda _page: "")
    monkeypatch.setattr(helper, "_is_running", lambda _page: True)

    with pytest.raises(ChatGPTWebResearchError, match="120-second total output deadline"):
        helper._wait_and_extract(Page())

    assert clicked == [60.0]
    assert clock["now"] == 120.0


def test_deep_research_stops_at_its_total_output_deadline(monkeypatch):
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(chatgpt_deep_timeout_seconds=120, chatgpt_research_poll_seconds=45),
        mode="deep",
    )
    clock = {"now": 0.0}
    state = {"text": "", "links": [], "completed": False, "hasStop": True}
    monkeypatch.setattr("chack_tools.chatgpt_research_agents.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr("chack_tools.chatgpt_research_agents.time.sleep", lambda seconds: clock.__setitem__("now", clock["now"] + seconds))
    monkeypatch.setattr(helper, "_deep_connector_state", lambda *_args, **_kwargs: state)

    with pytest.raises(ChatGPTWebResearchError, match="120-second total output deadline"):
        helper._wait_and_extract_deep({"webSocketDebuggerUrl": "ws://test"})

    assert clock["now"] == 120.0


def test_failed_run_preserves_partial_response_and_conversation_url(monkeypatch, tmp_path):
    helper = ChatGPTWebResearchAgentTool(ToolsConfig(chatgpt_execution_backend="local"), mode="pro")
    evidence = tmp_path / "evidence"
    monkeypatch.setattr(
        "chack_tools.chatgpt_research_agents.create_subagent_evidence_dir",
        lambda *_args, **_kwargs: str(evidence),
    )

    def fail_after_partial(_prompt, *, run_state_path, partial_path):
        helper._write_json(
            run_state_path,
            {
                "mode": "pro",
                "terminal_state": "timeout",
                "conversation_url": "https://chatgpt.com/c/recoverable",
            },
        )
        partial_path.write_text("Recovered partial evidence", encoding="utf-8")
        raise RuntimeError("browser deadline")

    monkeypatch.setattr(helper, "_browser_research", fail_after_partial)
    payload = json.loads(helper._run_single("P" * 500, save_artifacts=True))

    assert payload["research_worked"] is False
    assert payload["partial_result"] is True
    assert payload["full_research_review"] == "Recovered partial evidence"
    assert payload["overall_summary"] == "Recovered partial evidence"
    assert {row["filename"] for row in payload["key_artifacts"]} == {
        "chatgpt-run.json",
        "chatgpt-request.md",
        "chatgpt-pro-partial.md",
    }
    assert all(row["source_url"] == "https://chatgpt.com/c/recoverable" for row in payload["key_artifacts"])


@pytest.mark.parametrize("mode", ["xhigh", "pro", "deep"])
def test_closed_browser_tab_resumes_same_submitted_conversation(monkeypatch, tmp_path, mode):
    """A closed CDP target must not fail or duplicate a running research request."""
    from playwright._impl._errors import TargetClosedError
    from chack_tools import chatgpt_research_agents as module

    helper = ChatGPTWebResearchAgentTool(ToolsConfig(), mode=mode)
    visits, sends, attempts, connections, pages = [], [], [], [], []

    class Page:
        url = ""

        def __init__(self):
            self.target_id = f"chack-owned-{len(pages) + 1}"
            self.closed = False

        def goto(self, url, **_kwargs):
            self.url = url
            visits.append(url)

        def wait_for_selector(self, *_args, **_kwargs):
            pass

        def wait_for_timeout(self, *_args):
            pass

        def wait_for_url(self, *_args, **_kwargs):
            pass

        def close(self):
            self.closed = True

        @property
        def context(self):
            return context

    class Session:
        def __init__(self, page):
            self.page = page

        def send(self, *_args):
            return {"targetInfo": {"targetId": self.page.target_id}}

        def detach(self):
            pass

    class Context:
        def new_page(self):
            page = Page()
            pages.append(page)
            return page

        def new_cdp_session(self, page):
            return Session(page)

    context = Context()

    class Browser:
        contexts = [context]

    def connect(*_args, **_kwargs):
        connections.append(True)
        if mode == "xhigh" and len(connections) == 1:
            raise TargetClosedError("Chrome restarted before submission")
        if mode == "pro" and len(connections) == 2:
            raise TargetClosedError("default browser context was closed")
        return Browser()

    class Playwright:
        chromium = type("Chromium", (), {"connect_over_cdp": connect})()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

    monkeypatch.setattr("playwright.sync_api.sync_playwright", Playwright)
    monkeypatch.setattr(module.time, "sleep", lambda *_args: None)
    monkeypatch.setattr(helper, "_send", lambda page, *_args, **_kwargs: (
        sends.append(page), setattr(page, "url", "https://chatgpt.com/c/abc-123")
    ))
    monkeypatch.setattr(helper, "_select_reasoning_mode_with_retry", lambda _page: {})
    monkeypatch.setattr(helper, "_deep_connector_target", lambda _id: (
        (_ for _ in ()).throw(ChatGPTWebResearchError("inline report"))
    ))

    def extract(page, **_kwargs):
        attempts.append(page)
        if len(attempts) == 1:
            raise TargetClosedError("Target page, context or browser has been closed")
        return "A" * 1200 + " https://example.org/source"

    monkeypatch.setattr(helper, "_wait_and_extract", extract)
    state_path = tmp_path / "chatgpt-run.json"
    answer, url, metadata = helper._browser_research("research topic", run_state_path=state_path)
    assert len(sends) == 1
    assert len(attempts) == 2
    assert len(connections) == (3 if mode in {"xhigh", "pro"} else 2)
    assert visits == ["https://chatgpt.com/", "https://chatgpt.com/c/abc-123"]
    assert url == "https://chatgpt.com/c/abc-123"
    assert answer.startswith("A" * 1200)
    assert metadata["terminal_state"] == "extracted"
    assert [page.closed for page in pages] == [True, True]
    assert json.loads(state_path.read_text())["browser_target_ids"] == [
        "chack-owned-1", "chack-owned-2"
    ]
    assert json.loads(state_path.read_text())["browser_recovery_count"] == 1
    assert json.loads(state_path.read_text()).get("launch_retry_count") == (1 if mode == "xhigh" else None)


def test_closed_browser_recovery_does_not_extend_original_output_deadline(monkeypatch):
    helper = ChatGPTWebResearchAgentTool(
        ToolsConfig(chatgpt_xhigh_timeout_seconds=120, chatgpt_research_poll_seconds=10),
        mode="xhigh",
    )
    clock = {"now": 50.0}

    class Page:
        def wait_for_timeout(self, milliseconds):
            clock["now"] += milliseconds / 1000.0

    monkeypatch.setattr("chack_tools.chatgpt_research_agents.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr(helper, "_click_provider_retry_if_present", lambda _page: False)
    monkeypatch.setattr(helper, "_click_answer_now_if_present", lambda _page: False)
    monkeypatch.setattr(helper, "_longest_answer", lambda _page: "")
    monkeypatch.setattr(helper, "_is_running", lambda _page: True)
    with pytest.raises(ChatGPTWebResearchError, match="total output deadline"):
        helper._wait_and_extract(Page(), deadline_at=65.0)
    assert clock["now"] == 65.0


def test_launch_error_closes_owned_tab_and_caps_browser_deadline(monkeypatch, tmp_path):
    helper = ChatGPTWebResearchAgentTool(ToolsConfig(chatgpt_xhigh_timeout_seconds=10800), mode="xhigh")
    pages = []

    class Page:
        url = ""
        closed = False

        @property
        def context(self):
            return context

        def goto(self, *_args, **_kwargs):
            pass

        def wait_for_selector(self, *_args, **_kwargs):
            raise ChatGPTWebResearchError("composer could not hydrate")

        def close(self):
            self.closed = True

    class Session:
        def send(self, *_args):
            return {"targetInfo": {"targetId": "owned-target-on-launch"}}

        def detach(self):
            pass

    class Context:
        def new_page(self):
            page = Page()
            pages.append(page)
            return page

        def new_cdp_session(self, _page):
            return Session()

    context = Context()
    browser = type("Browser", (), {"contexts": [context]})()

    class Playwright:
        chromium = type("Chromium", (), {"connect_over_cdp": lambda self, *_args, **_kwargs: browser})()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

    monkeypatch.setattr("playwright.sync_api.sync_playwright", Playwright)
    state_path = tmp_path / "chatgpt-run.json"
    with pytest.raises(ChatGPTWebResearchError, match="composer could not hydrate"):
        helper._browser_research("safe prompt", run_state_path=state_path)
    assert len(pages) == 1 and pages[0].closed
    state = json.loads(state_path.read_text())
    assert state["output_timeout_seconds"] == 7200
    assert state["browser_target_ids"] == ["owned-target-on-launch"]
