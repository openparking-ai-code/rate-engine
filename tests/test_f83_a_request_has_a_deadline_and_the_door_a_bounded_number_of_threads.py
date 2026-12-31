"""F83 -- a whole request has a deadline, and the door a bounded number of threads.

Every connection carries a per-read socket timeout (F58), which closes a caller
that stops sending. It did not bound one that keeps sending slowly: every byte
that arrives starts the wait again, so a request sent a byte at a time held its
thread for as long as the caller kept it going. And the threaded server gave
every connection a thread of its own, with no limit on how many.

Now:

* a caller has `REQUEST_DEADLINE_SECONDS` to send its whole request -- the
  request line, the headers and the body -- and the connection is closed once it
  has passed, however steadily the bytes were arriving; a request sent in time is
  answered exactly as before;
* at most `MAX_HANDLER_THREADS` requests are handled at once; a connection
  beyond them is answered 503 at once, with a JSON body, and closed, and the next
  connection after one ends is served as usual.

`scripts/fail_controls.py` removes the deadline, and separately the limit on
threads, and requires red.
"""

from __future__ import annotations

import json
import select
import socket
import threading
import time

import pytest

from rate_engine import service
from rate_engine.service import make_server

#: The deadline a test runs with, short so it is quick. Each test sends for about
#: four times as long as this before it calls the connection held.
SHORT_DEADLINE = 0.8


@pytest.fixture
def serve():
    """Start a server after the test has set its limits, and stop it after."""
    servers = []

    def start():
        server = make_server("127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server.server_address[1]

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _closed_by_the_server(connection: socket.socket) -> bool:
    """True once the server has closed its end: a read is ready and finds nothing."""
    ready, _, _ = select.select([connection], [], [], 0)
    if not ready:
        return False
    try:
        return connection.recv(4096) == b""
    except ConnectionError:
        return True


def _trickle(port: int, request: bytes, every: float, give_up_after: float) -> float | None:
    """Send `request` a byte every `every` seconds. The seconds until the server
    closed the connection, or None if it was still open after `give_up_after`."""
    with socket.create_connection(("127.0.0.1", port), timeout=5) as connection:
        started = time.monotonic()
        for byte in request:
            if time.monotonic() - started > give_up_after:
                return None
            try:
                connection.sendall(bytes([byte]))
            except (BrokenPipeError, ConnectionResetError):
                return time.monotonic() - started
            time.sleep(every)
            if _closed_by_the_server(connection):
                return time.monotonic() - started
        return None


def _post(route: str, body: bytes) -> bytes:
    return (
        f"POST {route} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode() + body


def _answer(port: int, request: bytes, timeout: float = 5) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as connection:
        connection.sendall(request)
        received = b""
        while chunk := connection.recv(4096):
            received += chunk
    return received


@pytest.mark.guarantee("F83")
def test_a_body_sent_steadily_but_slowly_is_closed_at_the_deadline(serve, monkeypatch):
    monkeypatch.setattr(service, "REQUEST_DEADLINE_SECONDS", SHORT_DEADLINE, raising=False)
    port = serve()
    # A byte every tenth of a second: far inside the 30 s per-read timeout.
    request = _post("/v1/validate-plan", b" " * 400)
    closed_after = _trickle(port, request, every=0.1, give_up_after=4 * SHORT_DEADLINE)
    assert closed_after is not None, (
        f"still open after {4 * SHORT_DEADLINE} s of a request arriving byte by byte"
    )
    assert closed_after < 3 * SHORT_DEADLINE, closed_after


@pytest.mark.guarantee("F83")
def test_headers_sent_steadily_but_slowly_are_closed_at_the_deadline(serve, monkeypatch):
    monkeypatch.setattr(service, "REQUEST_DEADLINE_SECONDS", SHORT_DEADLINE, raising=False)
    port = serve()
    request = b"GET /v1/health HTTP/1.1\r\n" + b"X-Padding: " + b"a" * 400 + b"\r\n\r\n"
    closed_after = _trickle(port, request, every=0.1, give_up_after=4 * SHORT_DEADLINE)
    assert closed_after is not None, (
        f"still open after {4 * SHORT_DEADLINE} s of headers arriving byte by byte"
    )


@pytest.mark.guarantee("F83")
def test_a_request_sent_in_time_is_answered_as_before(serve, monkeypatch):
    monkeypatch.setattr(service, "REQUEST_DEADLINE_SECONDS", SHORT_DEADLINE, raising=False)
    port = serve()
    answer = _answer(port, _post("/v1/validate-plan", b'{"plan": null}'))
    assert answer.startswith(b"HTTP/1.0 400 "), answer[:200]
    assert b"invalid" in answer
    answer = _answer(port, b"GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    assert answer.startswith(b"HTTP/1.0 200 "), answer[:200]


@pytest.mark.guarantee("F83")
def test_the_limits_are_far_above_a_garages_use_and_the_deadline_bounds_every_read():
    assert service.REQUEST_DEADLINE_SECONDS >= 10
    assert service.MAX_HANDLER_THREADS >= 16
    # The per-read timeout is still there, beside the deadline (F58).
    assert service.Handler.timeout == service.SOCKET_TIMEOUT_SECONDS


def _idle(port: int) -> socket.socket:
    """A connection that sends nothing and holds a handler while it waits."""
    return socket.create_connection(("127.0.0.1", port), timeout=5)


@pytest.mark.guarantee("F83")
def test_one_connection_over_the_limit_is_answered_503_at_once_and_closed(serve, monkeypatch):
    monkeypatch.setattr(service, "MAX_HANDLER_THREADS", 2, raising=False)
    port = serve()
    held = [_idle(port), _idle(port)]
    try:
        time.sleep(0.3)  # both accepted and waiting on their request line
        with socket.create_connection(("127.0.0.1", port), timeout=2) as third:
            started = time.monotonic()
            try:
                answer = b""
                while chunk := third.recv(4096):
                    answer += chunk
            except TimeoutError:
                pytest.fail("a connection over the limit was given a thread and no answer")
            waited = time.monotonic() - started
        assert answer.startswith(b"HTTP/1.0 503 "), answer[:200]
        head, _, body = answer.partition(b"\r\n\r\n")
        assert b"Content-Type: application/json" in head
        assert json.loads(body)["error"]
        assert waited < 1.5, waited

        # One of the two ends; the next connection is served as usual.
        held.pop().close()
        deadline = time.monotonic() + 3
        while True:
            try:
                answer = _answer(port, b"GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            except ConnectionResetError:
                # The place is not given back yet. The busy answer is written
                # without reading the request, so its close can arrive here as
                # a reset rather than a 503: still busy, try again.
                answer = b""
            if answer.startswith(b"HTTP/1.0 200 ") or time.monotonic() > deadline:
                break
            time.sleep(0.05)
        assert answer.startswith(b"HTTP/1.0 200 "), answer[:200]
    finally:
        for connection in held:
            connection.close()
