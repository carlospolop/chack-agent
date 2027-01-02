import socketserver

import pytest

import chack_tools.serpapi_keys as serpapi_keys


@pytest.fixture(autouse=True)
def _no_serpapi_account_lookups(monkeypatch):
    """Tests never reach serpapi.com: the key check is inconclusive (key usable)
    unless a test stubs it, and no verdict leaks between tests."""
    monkeypatch.setattr(serpapi_keys, "_query_account_exhausted", lambda api_key: None)
    serpapi_keys.reset_serpapi_exhaustion_cache()
    yield
    serpapi_keys.reset_serpapi_exhaustion_cache()


@pytest.fixture(autouse=True, scope="session")
def _local_servers_stop_at_once():
    """``shutdown`` waits for a server's next poll, half a second by default."""
    serve = socketserver.BaseServer.serve_forever
    serve.__defaults__ = (0.01,)
    yield
    serve.__defaults__ = (0.5,)
