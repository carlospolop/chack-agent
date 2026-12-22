"""Streaming HTTP forwarding for the model router's unchanged non-TLS routes.

h11 parses message boundaries so a persistent proxy connection can carry
requests to different origins. HTTPX owns upstream connection reuse. TLS and
WebSocket tunnels are handled separately without decoding their contents.
"""
from __future__ import annotations

from urllib.parse import urlsplit

_HOP = {b"connection", b"proxy-connection", b"proxy-authenticate", b"proxy-authorization",
        b"keep-alive", b"te", b"trailer", b"transfer-encoding", b"upgrade"}


def _headers(headers):
    hop = set(_HOP)
    for key, value in headers:
        if key.lower() == b"connection":
            hop.update(part.strip().lower() for part in value.split(b","))
    return [(key, value) for key, value in headers if key.lower() not in hop]


async def forward_http(router, reader, writer, header):
    import h11
    import httpx

    connection = h11.Connection(h11.SERVER, max_incomplete_event_size=1_048_576)
    connection.receive_data(header)

    async def event():
        while True:
            item = connection.next_event()
            if item is not h11.NEED_DATA:
                return item
            data = await reader.read(65536)
            connection.receive_data(data)

    while True:
        request = await event()
        if isinstance(request, h11.ConnectionClosed):
            return
        if not isinstance(request, h11.Request):
            raise ValueError("Invalid proxy HTTP request")
        url = request.target.decode("ascii")
        parsed = urlsplit(url)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError("HTTP proxy requires an absolute HTTP URL")
        port = parsed.port or 80
        original = None if router._bypassed(parsed.hostname, port) else router.original_http_proxy
        if any(key.lower() == b"upgrade" for key, _ in request.headers):
            # Keep protocol upgrades opaque, including their handshake headers.
            from .model_proxy import _bridge, _http_socket
            upstream_reader, upstream_writer = await _http_socket(original, parsed.hostname, port)
            path = url if original else (parsed.path or "/") + ("?" + parsed.query if parsed.query else "")
            outgoing = [(key, value) for key, value in request.headers
                        if key.lower() not in {b"proxy-connection", b"proxy-authorization"}]
            auth = router._proxy_auth(original)
            if auth:
                outgoing.append((b"Proxy-Authorization", auth.encode("ascii")))
            upstream_writer.write(request.method + b" " + path.encode("ascii") + b" HTTP/1.1\r\n"
                                  + b"".join(key + b": " + value + b"\r\n" for key, value in outgoing) + b"\r\n")
            await upstream_writer.drain()
            await _bridge(reader, writer, upstream_reader, upstream_writer)
            return
        if original not in router.http_clients:
            client = httpx.AsyncClient(proxy=original, timeout=None, trust_env=False)
            client.headers.clear()
            router.http_clients[original] = client
        client = router.http_clients[original]
        request_headers = dict(request.headers)
        if request_headers.get(b"expect", b"").lower() == b"100-continue":
            writer.write(connection.send(h11.InformationalResponse(status_code=100, headers=[])))
            await writer.drain()

        async def body():
            while True:
                chunk = await event()
                if isinstance(chunk, h11.Data):
                    yield chunk.data
                elif isinstance(chunk, h11.EndOfMessage):
                    return
                else:
                    raise ValueError("Incomplete proxy HTTP body")

        has_body = (request_headers.get(b"transfer-encoding") is not None
                    or int(request_headers.get(b"content-length", b"0")) > 0)
        if not has_body:
            if not isinstance(await event(), h11.EndOfMessage):
                raise ValueError("Unexpected HTTP request body")
        headers = [(key, value) for key, value in _headers(request.headers) if key.lower() != b"expect"]
        outgoing = client.build_request(request.method.decode("ascii"), url, headers=headers,
                                        content=body() if has_body else None)
        response = await client.send(outgoing, stream=True)
        try:
            writer.write(connection.send(h11.Response(status_code=response.status_code,
                                                       headers=_headers(response.headers.raw))))
            await writer.drain()
            async for chunk in response.aiter_raw():
                writer.write(connection.send(h11.Data(data=chunk)))
                await writer.drain()
            writer.write(connection.send(h11.EndOfMessage()))
            await writer.drain()
        finally:
            await response.aclose()
        if connection.our_state is h11.MUST_CLOSE or connection.their_state is h11.MUST_CLOSE:
            return
        connection.start_next_cycle()
