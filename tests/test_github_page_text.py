"""Opt-in GitHub extraction preserves source evidence and the default SDK contract."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from agents.tool_context import ToolContext

from chack_tools import open_research_sources as sources
from chack_tools.config import ToolsConfig
from chack_tools.github_page_text import github_main_html

URL = 'https://github.com/vendor/project/security/advisories/GHSA-example'
MAIN = '''<main><h1>Released package advisory</h1><p>Affected versions: &gt;=1.0 &lt;1.2</p>
<p>Patched version: 1.2. Published: 2026-01-02. CVSS:3.1/AV:N/AC:L.</p>
<p>Condition: the optional public resolver must be enabled.</p>
<article class="comment-body">Maintainer comment: verify the configured resolver.</article>
<pre><code>  first\n    second &lt;main&gt; café\n</code></pre>
<a href="https://vendor.example/security/fix">Fix reference</a>
<svg><title>Icon title</title></svg><!-- literal <main> is comment data --></main>'''
HTML = '<html><head><title>Advisory · vendor/project</title></head><body><nav>Products Copilot Sign in</nav>' + MAIN + '<footer>Manage cookies</footer></body></html>'


def invoke(tool, **arguments):
    raw = json.dumps(arguments)
    context = ToolContext(context=None, tool_name=tool.name, tool_call_id='test', tool_arguments=raw)
    return asyncio.run(tool.on_invoke_tool(context, raw))


@pytest.mark.parametrize('identifier', ['', ' id="js-repo-pjax-container"', ' id="start-of-content"'])
def test_known_main_shapes_keep_every_source_byte_and_existing_whitespace_conversion(identifier):
    raw = HTML.replace('<main>', '<main' + identifier + '>', 1)
    main = MAIN.replace('<main>', '<main' + identifier + '>', 1)
    selected = github_main_html(raw, URL)
    assert selected == '<title>Advisory · vendor/project</title>\n' + main
    text, html = sources._page_text(raw, 'text/html', source_url=URL)
    assert html and text == 'Advisory · vendor/project\n' + sources._html_to_page_text(main)
    assert sources._page_text(raw, 'text/html') == (sources._html_to_page_text(raw), True)


@pytest.mark.parametrize('broken', [
    HTML.replace('</main>', ''),
    HTML.replace('</body>', '<main>Another record</main></body>'),
    HTML.replace('<h1>', '<main><h1>', 1).replace('</h1>', '</h1></main>', 1),
    HTML.replace('<main>', '<main id="unknown-layout">', 1),
    HTML.replace('<main>', '<main id="start-of-content" id="other">', 1),
    HTML.replace('</head>', ''),
    HTML.replace('</head>', '</head><head></head>', 1),
    HTML.replace('<title>Advisory · vendor/project</title>', ''),
    HTML.replace('<main>', '<main/>', 1),
    '</head><head><title>T</title><p>OUTSIDE_SOURCE_FACT</p><main>MAIN_SOURCE_FACT</main>',
    '<head><title>T</title><p>OUTSIDE_SOURCE_FACT</p><main>MAIN_SOURCE_FACT</main></head>',
    HTML.replace('</title>', '</title extra>', 1),
    HTML.replace('</head>', '</head extra>', 1),
])
def test_ambiguous_or_malformed_boundaries_retain_whole_page(broken):
    assert github_main_html(broken, URL) == broken
    assert sources._page_text(broken, 'text/html', source_url=URL) == sources._page_text(broken, 'text/html')


@pytest.mark.parametrize('url', ['', 'https://example.com', 'https://github.com.example/x',
                                 'https://user@github.com/x', 'http://github.com/x'])
def test_unrecognized_provenance_keeps_whole_page(url):
    assert sources._page_text(HTML, 'text/html', source_url=url) == sources._page_text(HTML, 'text/html')


def test_json_and_plain_text_formatting_do_not_change_with_github_source_url():
    for raw, content_type in [('{"name":"package","items":[1,2]}', 'application/json'),
                              ('plain source\n  with spacing\n', 'text/plain'),
                              (json.dumps({'html': HTML}), 'application/json'),
                              (json.dumps({'html': HTML}), 'text/html'),
                              (json.dumps(HTML), 'text/html'),
                              (HTML, 'text/plain')]:
        assert sources._page_text(raw, content_type, source_url=URL) == sources._page_text(raw, content_type)


class Response:
    status_code = 200
    headers = {'content-type': 'text/html'}
    encoding = 'utf-8'
    url = URL
    def raise_for_status(self):
        pass
    def iter_content(self, chunk_size=65536):
        yield HTML.encode()
    def close(self):
        pass


@pytest.fixture
def fetched(monkeypatch, tmp_path):
    monkeypatch.setenv('CHACK_RESEARCH_DATA_DIR', str(tmp_path))
    monkeypatch.setattr(sources, '_is_public_https_url', lambda _: True)
    monkeypatch.setattr(sources.requests, 'get', lambda *args, **kwargs: Response())
    monkeypatch.setattr('chack_agent.model_aliases._load_remote_aliases', lambda: None)
    return tmp_path


def saved(receipt, kind):
    return Path(next(line.removeprefix('Saved ' + kind + ': ') for line in receipt.splitlines()
                     if line.startswith('Saved ' + kind + ': '))).read_text()


def test_actual_sdk_fetch_is_opt_in_preserves_raw_html_and_has_identical_tool_contract(fetched):
    default = sources.get_fetch_url_text_tool(sources.OpenResearchTool(ToolsConfig()))
    disabled = sources.get_fetch_url_text_tool(sources.OpenResearchTool(ToolsConfig(open_research_github_main_content_enabled=False)))
    enabled = sources.get_fetch_url_text_tool(sources.OpenResearchTool(ToolsConfig(open_research_github_main_content_enabled=True)))
    assert default.params_json_schema == disabled.params_json_schema == enabled.params_json_schema
    assert default.description == disabled.description == enabled.description
    old = invoke(default, url=URL)
    same = invoke(disabled, url=URL)
    new = invoke(enabled, url=URL)
    assert saved(old, 'text') == saved(same, 'text') == sources._html_to_page_text(HTML)
    assert saved(new, 'text') == sources._page_text(HTML, 'text/html', source_url=URL)[0]
    assert saved(old, 'raw') == saved(new, 'raw') == HTML


@pytest.mark.parametrize('final_url', [URL, 'https://vendor.example/public-advisory'])
def test_sdk_fetch_uses_final_response_provenance_instead_of_requested_host(fetched, monkeypatch, final_url):
    tool = sources.get_fetch_url_text_tool(sources.OpenResearchTool(ToolsConfig(open_research_github_main_content_enabled=True)))
    requested = 'https://vendor.example/public-advisory' if final_url == URL else URL
    calls = []

    def redirect(url, **kwargs):
        calls.append(url)
        response = Response()
        response.url = url
        if url == requested:
            response.status_code = 302
            response.headers = {'location': final_url}
        return response

    monkeypatch.setattr(sources.requests, 'get', redirect)
    result = invoke(tool, url=requested)
    assert calls == [requested, final_url]
    assert saved(result, 'text') == sources._page_text(HTML, 'text/html', source_url=final_url)[0]


def test_web_research_subagent_inherits_host_flag_and_uses_actual_sdk_fetch(monkeypatch, tmp_path, fetched):
    from chack_tools import websearcher_agent as web
    monkeypatch.setattr('chack_agent.model_aliases.resolve_model_alias', lambda name, **kwargs: name)
    monkeypatch.setattr(web, 'available_research_tools', lambda tools, *args, **kwargs: tools)
    monkeypatch.setattr(web, 'current_log_context', lambda: {'session_id': 'parent', 'max_turns': 100})
    captures = []

    class NativeResearcher:
        def __init__(self, config):
            self.config = config
        def run(self, **kwargs):
            fetch = next(tool for tool in kwargs['tools_override'] if tool.name == 'fetch_url_text')
            receipt = invoke(fetch, url=URL)
            captures.append((self.config, saved(receipt, 'raw'), saved(receipt, 'text')))
            return SimpleNamespace(output='A complete source-backed result.', tool_counts={'fetch_url_text': 1})

    monkeypatch.setattr('chack_agent.Chack', NativeResearcher)
    for enabled in (False, True):
        tools = ToolsConfig(task_steps_manager_enabled=False, open_research_github_main_content_enabled=enabled,
                            websearcher_max_tools_used=37)
        helper = web.WebSearcherAgentTool(tools, model_provider='openai', model_name='test-native-model')
        result = invoke(web.get_websearcher_research_tool(helper), prompt='Research the primary public release sources. ' * 20)
        assert 'ERROR:' not in result
    off, on = captures
    assert not off[0].tools.open_research_github_main_content_enabled
    assert on[0].tools.open_research_github_main_content_enabled
    assert off[1] == on[1] == HTML
    assert off[2] == sources._html_to_page_text(HTML)
    assert on[2] == sources._page_text(HTML, 'text/html', source_url=URL)[0]
    assert off[0].model.primary == on[0].model.primary == 'test-native-model'
    assert off[0].session.max_turns == on[0].session.max_turns
    assert off[0].tools.max_tools_used == on[0].tools.max_tools_used == 37
    assert off[0].agent.max_runtime_minutes == on[0].agent.max_runtime_minutes
    assert off[0].agent.max_cost_usd == on[0].agent.max_cost_usd


def test_main_config_and_native_mcp_transport_preserve_host_only_extraction_flag(fetched, monkeypatch):
    from chack_agent.config import load_config
    from chack_agent.backends import chack_tools_mcp_server as server
    from mcp.server.fastmcp import FastMCP
    config_file = fetched / 'config.yaml'
    config_file.write_text('''agent:
  primary: test-native-model
  provider: openai
  main_action: test
  sub_action: test
tools:
  task_steps_manager_enabled: false
  open_research_fetch_url_text_enabled: true
  open_research_github_main_content_enabled: true
system_prompt: Read the public source.
''')
    config = load_config(str(config_file))
    from dataclasses import asdict
    monkeypatch.setenv('CHACK_TOOLS_CONFIG_JSON', json.dumps(asdict(config.tools)))
    monkeypatch.setenv('CHACK_MODEL_PROVIDER', 'openai')
    monkeypatch.setenv('CHACK_DEFAULT_MODEL', 'test-native-model')
    tools = server._load_toolset()
    native = FastMCP('github-source-view')
    server._register_tools(native, tools, server._ServerPolicyState(False, 0))
    response = asyncio.run(native.call_tool('fetch_url_text', {'url': URL}))
    content = response[0] if isinstance(response, tuple) else response
    receipt = ''.join(block.text for block in content if hasattr(block, 'text'))
    assert saved(receipt, 'text') == sources._page_text(HTML, 'text/html', source_url=URL)[0]
    assert saved(receipt, 'raw') == HTML
