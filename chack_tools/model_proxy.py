"""Optional model-only egress; target tools keep their original network environment.

A private CONNECT relay provides public internet egress. A loopback routing proxy
selects only known model hosts, preserves the caller's proxy/bypass policy for
other traffic, and falls back before accepting a tunnel. TLS is never terminated.
"""
from __future__ import annotations

import asyncio
import atexit
import base64
import ipaddress
import json
import logging
import os
import ssl
import threading
from urllib.parse import unquote, urlsplit
from urllib.request import proxy_bypass_environment

MODEL_PROXY_ENV = "CHACK_MODEL_EGRESS_PROXY"
TOOL_PROXY_ENV = "CHACK_TOOL_PROXY_ENV_JSON"
MODEL_ENV_KEYS = (MODEL_PROXY_ENV, "CHACK_MODEL_EGRESS_CUSTOM_HOSTS", "CHACK_MODEL_EGRESS_PROTECTED_HOSTS",
                  "NAXUS_PROXY_TARGET_HOSTS")
PROXY_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
              "http_proxy", "https_proxy", "all_proxy", "no_proxy", "NODE_USE_ENV_PROXY")
MODEL_HOSTS = ("openai.com", "chatgpt.com", "anthropic.com", "claude.ai", "openrouter.ai",
               "generativelanguage.googleapis.com", "aiplatform.googleapis.com", "oauth2.googleapis.com")
_LOGGER = logging.getLogger(__name__)
_ROUTERS = {}
_LOCK = threading.Lock()


DIRECT_AUTH_HOSTS = ("auth.openai.com", "auth0.openai.com", "oauth2.googleapis.com")


def _matches(host, names):
    host = host.lower().rstrip(".")
    return any(host == name or host.endswith("." + name) for name in names)


def _names(value):
    return tuple(name.strip().lower().lstrip(".").rstrip(".") for name in str(value or "").split(",") if name.strip())


def _relay(environ):
    value = str(environ.get(MODEL_PROXY_ENV) or "").strip()
    if not value:
        return None
    try:
        parsed = urlsplit(value)
        ip = ipaddress.ip_address(parsed.hostname or "")
        private = ip.is_loopback or (ip.version == 4 and any(ip in net for net in (
            ipaddress.ip_network("10.0.0.0/8"), ipaddress.ip_network("172.16.0.0/12"),
            ipaddress.ip_network("192.168.0.0/16"))))
        if (len(value) > 1024 or parsed.scheme != "http" or not parsed.port or not private
                or parsed.username or parsed.password or parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
            raise ValueError()
        return parsed
    except ValueError:
        _LOGGER.warning("Ignoring invalid model egress relay; a private HTTP proxy address is required")
        return None


def _proxy_policy(environ):
    # Lowercase values, including an explicit empty value, override uppercase.
    def value(name):
        return environ.get(name.lower(), environ.get(name.upper(), ""))
    return value("https_proxy") or value("all_proxy") or None, value("no_proxy")


def _proxy_auth(proxy):
    if not proxy:
        return ""
    parsed = urlsplit(proxy) if isinstance(proxy, str) else proxy
    if parsed.username is None:
        return ""
    token = base64.b64encode(f"{unquote(parsed.username)}:{unquote(parsed.password or '')}".encode()).decode()
    return "Basic " + token


async def _http_socket(proxy, host, port):
    async def connect():
        if not proxy:
            return await asyncio.open_connection(host, port)
        parsed = urlsplit(proxy)
        tls = ssl.create_default_context() if parsed.scheme == "https" else None
        return await asyncio.open_connection(parsed.hostname, parsed.port or (443 if tls else 80), ssl=tls)
    return await asyncio.wait_for(connect(), timeout=30)


async def _tunnel(proxy, host, port, *, timeout):
    """Establish a direct or CONNECT socket before any client TLS/application bytes."""
    writer = None

    async def establish():
        nonlocal writer
        if proxy is None:
            return await asyncio.open_connection(host, port)
        parsed = urlsplit(proxy) if isinstance(proxy, str) else proxy
        tls = ssl.create_default_context() if parsed.scheme == "https" else None
        reader, writer = await asyncio.open_connection(parsed.hostname, parsed.port or (443 if tls else 80), ssl=tls)
        authority = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        auth = ""
        if parsed.username is not None:
            token = base64.b64encode(f"{unquote(parsed.username)}:{unquote(parsed.password or '')}".encode()).decode()
            auth = f"Proxy-Authorization: Basic {token}\r\n"
        writer.write(f"CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\n{auth}\r\n".encode("ascii"))
        await writer.drain()
        reply = await reader.readuntil(b"\r\n\r\n")
        if len(reply) > 16384 or reply.split(b"\r\n", 1)[0].split()[1] != b"200":
            raise ConnectionError("CONNECT relay refused the tunnel")
        return reader, writer

    try:
        return await asyncio.wait_for(establish(), timeout=timeout)
    except BaseException:
        if writer is not None:
            writer.close()
        raise


async def _copy(reader, writer, counter=None):
    while chunk := await reader.read(65536):
        writer.write(chunk)
        await writer.drain()
        if counter:
            counter(len(chunk))
    if writer.can_write_eof():
        writer.write_eof()


async def _bridge(left_reader, left_writer, right_reader, right_writer, sent=None, received=None):
    copies = [asyncio.create_task(_copy(left_reader, right_writer, sent)),
              asyncio.create_task(_copy(right_reader, left_writer, received))]
    try:
        done, pending = await asyncio.wait(copies, return_when=asyncio.FIRST_COMPLETED)
        # Half-close may be followed by the response; preserve it. Exceptions close both ends.
        for task in done:
            task.result()
        await asyncio.gather(*pending)
    finally:
        for task in copies:
            task.cancel()
        await asyncio.gather(*copies, return_exceptions=True)
        left_writer.close()
        right_writer.close()


class ModelRouter:
    """One loopback listener per original environment, shared by model clients/CLIs."""
    def __init__(self, environ):
        self.environ = dict(environ)
        self.relay = _relay(environ)
        self.original_proxy, self.no_proxy = _proxy_policy(environ)
        self.original_http_proxy = environ.get("http_proxy", environ.get("HTTP_PROXY")) or environ.get("all_proxy", environ.get("ALL_PROXY")) or None
        self.http_clients = {}
        self.models = (*MODEL_HOSTS, *_names(environ.get("CHACK_MODEL_EGRESS_CUSTOM_HOSTS")))
        self.protected = (*_names(environ.get("CHACK_MODEL_EGRESS_PROTECTED_HOSTS")),
                          *_names(environ.get("NAXUS_PROXY_TARGET_HOSTS")))
        self._proxy_auth = _proxy_auth
        self._active = 0
        self._handlers = set()
        self._closing = False
        self.stats = dict(relay_connections=0, fallback_connections=0, relay_sent_bytes=0, relay_received_bytes=0)
        self._loop = None
        self._server = None
        self._ready = threading.Event()
        self._abandoned = threading.Event()
        self._error = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="model-egress")
        self._thread.start()
        if not self._ready.wait(5):
            self._abandoned.set()
            self.close()
            raise TimeoutError("Model routing listener did not start")
        if self._error:
            raise self._error
        self.url = f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}"

    def _run(self):
        async def serve():
            self._loop = asyncio.get_running_loop()
            try:
                self._server = await asyncio.start_server(self._accept, "127.0.0.1", 0, limit=1_048_576)
            except Exception as error:
                self._error = error
                return
            finally:
                self._ready.set()
            try:
                if self._abandoned.is_set():
                    self._server.close()
                    return
                await self._server.serve_forever()
            finally:
                await asyncio.gather(*(client.aclose() for client in self.http_clients.values()), return_exceptions=True)
        try:
            asyncio.run(serve())
        except (asyncio.CancelledError, RuntimeError):
            if not self._abandoned.is_set() and self._server and self._server.is_serving():
                raise

    def close(self):
        if self._loop and self._server and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._stop)
            self._thread.join(timeout=3)

    def _stop(self):
        # Run on the router loop; closing the listener alone waits for active
        # connections on Python 3.12+, so asyncio.run cannot cancel them for us.
        if self._closing:
            return
        self._closing = True
        self._server.close()
        for task in tuple(self._handlers):
            task.cancel()

    async def _accept(self, reader, writer):
        if self._closing:
            writer.close()
            return
        # Disconnected stream protocols and asyncio do not retain pending tasks.
        task = asyncio.current_task()
        self._handlers.add(task)
        task.add_done_callback(self._handlers.discard)
        await self._handle(reader, writer)

    def _bypassed(self, host, port):
        return proxy_bypass_environment(f"{host}:{port}", {"no": self.no_proxy})

    async def _handle(self, reader, writer):
        upstream_writer = None
        accepted = False
        relayed = False
        self._active += 1
        try:
            if self._active > 2048:
                raise ConnectionError("Model routing listener is busy")
            header = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10)
            method, authority, version = header.split(b"\r\n", 1)[0].decode("ascii").split()
            if method != "CONNECT":
                from .http_proxy import forward_http
                accepted = True  # HTTP forwarding owns response framing; never append a second response.
                await forward_http(self, reader, writer, header)
                return
            if version not in {"HTTP/1.0", "HTTP/1.1"}:
                raise ValueError("Unsupported HTTP version")
            parsed = urlsplit("//" + authority)
            host, port = parsed.hostname, parsed.port
            if not host or not port or parsed.username or parsed.path or parsed.query or parsed.fragment:
                raise ValueError("Invalid CONNECT authority")
            bypassed = self._bypassed(host, port)
            original = None if bypassed else self.original_proxy
            eligible = (_matches(host, self.models) and not _matches(host, DIRECT_AUTH_HOSTS)
                        and not _matches(host, self.protected)
                        and (not self.original_proxy or bypassed))
            if eligible:
                try:
                    upstream_reader, upstream_writer = await _tunnel(self.relay, host, port, timeout=1)
                    relayed = True
                    self.stats["relay_connections"] += 1
                except (OSError, asyncio.TimeoutError, ValueError, IndexError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
                    self.stats["fallback_connections"] += 1
                    # No TLS or model request bytes have been sent: using the original path is safe.
                    upstream_reader, upstream_writer = await _tunnel(original, host, port, timeout=30)
            else:
                upstream_reader, upstream_writer = await _tunnel(original, host, port, timeout=30)
            writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await writer.drain()
            accepted = True
            def count(field):
                def add(size):
                    self.stats[field] += size
                return add
            await _bridge(reader, writer, upstream_reader, upstream_writer,
                          count("relay_sent_bytes") if relayed else None,
                          count("relay_received_bytes") if relayed else None)
        except Exception:
            if not accepted:
                writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                try:
                    await writer.drain()
                except OSError:
                    pass
        finally:
            self._active -= 1
            writer.close()
            if upstream_writer:
                upstream_writer.close()


def model_proxy_url(environ=None):
    environ = dict(os.environ if environ is None else environ)
    if _relay(environ) is None:
        return ""
    original, _ = _proxy_policy(environ)
    try:
        if original and urlsplit(original).scheme not in {"http", "https"}:
            return ""  # Preserve non-HTTP caller proxy protocols unchanged.
    except ValueError:
        return ""
    key = tuple((name, environ.get(name)) for name in (
        MODEL_PROXY_ENV, *PROXY_KEYS, "NAXUS_PROXY_TARGET_HOSTS", "CHACK_MODEL_EGRESS_PROTECTED_HOSTS", "CHACK_MODEL_EGRESS_CUSTOM_HOSTS"))
    with _LOCK:
        if key not in _ROUTERS:
            if len(_ROUTERS) >= 32:
                return ""  # Bounded cache; retain the caller's original path.
            try:
                _ROUTERS[key] = ModelRouter(environ)
            except Exception:
                _LOGGER.warning("Model egress listener unavailable; keeping the original route")
                return ""
        return _ROUTERS[key].url


def model_http_kwargs(base_url=None):
    url = urlsplit(str(base_url or "https://api.openai.com/v1"))
    models = (*MODEL_HOSTS, *_names(os.environ.get("CHACK_MODEL_EGRESS_CUSTOM_HOSTS")))
    if url.scheme != "https" or not _matches(url.hostname or "", models):
        return {}
    proxy = model_proxy_url()
    return {"proxy": proxy} if proxy else {}


def model_requests_kwargs(url):
    proxy = model_http_kwargs(url).get("proxy")
    return {"proxies": {"https": proxy}} if proxy else {}


def model_cli_environment(environ):
    http_proxy = environ.get("http_proxy", environ.get("HTTP_PROXY"))
    try:
        if http_proxy and urlsplit(http_proxy).scheme not in {"http", "https"}:
            return dict(environ)
    except ValueError:
        return dict(environ)
    proxy = model_proxy_url(environ)
    if not proxy:
        return dict(environ)
    env = dict(environ)
    if TOOL_PROXY_ENV not in env:
        env[TOOL_PROXY_ENV] = json.dumps({key: env.get(key) for key in PROXY_KEYS}, separators=(",", ":"))
    env.update(HTTP_PROXY=proxy, http_proxy=proxy, HTTPS_PROXY=proxy, https_proxy=proxy,
               NO_PROXY="", no_proxy="", NODE_USE_ENV_PROXY="1")
    return env


def tool_environment(environ, *, nested_models=False):
    env = dict(environ)
    raw = env.pop(TOOL_PROXY_ENV, "")
    if raw:
        original = json.loads(raw)
        if (not isinstance(original, dict) or set(original) != set(PROXY_KEYS)
                or any(value is not None and not isinstance(value, str) for value in original.values())):
            raise ValueError("Invalid original tool proxy environment")
        for key in PROXY_KEYS:
            if original[key] is None:
                env.pop(key, None)
            else:
                env[key] = original[key]
    if not nested_models:
        for key in (MODEL_PROXY_ENV, "CHACK_MODEL_EGRESS_CUSTOM_HOSTS", "CHACK_MODEL_EGRESS_PROTECTED_HOSTS"):
            env.pop(key, None)
    return env


_SUMMARY_PID = os.getpid()


def _log_summary():
    if os.getpid() != _SUMMARY_PID or not _ROUTERS:
        return
    totals = {field: sum(router.stats[field] for router in list(_ROUTERS.values()))
              for field in ("relay_connections", "fallback_connections", "relay_sent_bytes", "relay_received_bytes")}
    _LOGGER.info("Model egress totals: %s", json.dumps(totals, separators=(",", ":")))


def _shutdown_routers():
    if os.getpid() != _SUMMARY_PID:
        return
    with _LOCK:
        routers = list(_ROUTERS.values())
    for router in routers:
        try:
            router.close()
        except Exception:
            _LOGGER.exception("Model egress listener shutdown failed")
    _log_summary()


atexit.register(_shutdown_routers)
