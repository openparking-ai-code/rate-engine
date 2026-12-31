"""The HTTP surface. Four routes, all thin, all over the one code path.

    POST /v1/quote               plans + a stay -> the fee and the breakdown
    POST /v1/validate-plan       a plan -> its gaps and conflicts
    POST /v1/validate-tax-sets   a garage's tax sets -> loaded, or refused by name
    POST /v1/tax                 tax sets + a subtotal at an instant -> the tax lines
    GET  /v1/health              schema version, registered rule types

Written on `http.server` rather than a framework, because this module is
arithmetic on integers with a door on it, and a
dependency here becomes a dependency in every integrator's build. The specification says any
software company can integrate with this module; the cheapest way to mean it is
to need nothing installed.

**No in-process shortcut.** Our own platform is an ordinary client of this door
(the specification). There is no private path reserved for it, so if the public interface is
inadequate we feel it first -- which is the point of the rule.

This service TAKES NO MONEY and stores nothing. Calculation only, the same
standing rule the estate's other fee code keeps: no card, no payment, no
persistence. A plan arrives on the call and is gone when the response is written.
"""

from __future__ import annotations

import io
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .contract import (
    SCHEMA_VERSION,
    encode,
    run_quote,
    run_tax,
    run_validate,
    run_validate_tax_sets,
)
from .rules import RULE_TYPES

#: Refuse a body larger than this rather than reading it into memory. A plan is
#: a few kilobytes; anything at this size is a mistake or an attempt.
MAX_BODY_BYTES = 1 << 20

#: Seconds a connection may wait on ONE read or write before it is closed. That
#: closes a caller that stops sending part-way through a request; it does not
#: bound how long a request may take, because every byte that arrives starts the
#: wait again, so a caller sending a byte now and then would hold its thread for
#: as long as it kept going. The whole request is bounded by
#: `REQUEST_DEADLINE_SECONDS`.
SOCKET_TIMEOUT_SECONDS = 30

#: Seconds a caller has to send its whole request -- the request line, the
#: headers and the body -- from the moment its request is first read. Every read
#: waits at most what is left of it, and once it has passed the connection is
#: closed, as one whose read timed out always was. A request of the largest size
#: this door reads arrives in well under a second on the networks its callers
#: share with it; this is far above that.
REQUEST_DEADLINE_SECONDS = 30

#: Requests handled at once, each on a thread of its own. A connection beyond
#: them is answered 503 at once and closed, rather than given a thread: no
#: number of open connections can take more threads than this. Far above the
#: requests a garage's exits, rate setup and billing send at one moment.
MAX_HANDLER_THREADS = 64


class _ReadWithinTheDeadline(io.RawIOBase):
    """A connection's reads, each allowed only what is left of the request's time.

    The handler's own per-read timeout still applies to each read; this adds the
    whole request's deadline on top of it. A read with no time left raises
    `TimeoutError`, which `BaseHTTPRequestHandler.handle_one_request` already
    answers by closing the connection.
    """

    def __init__(self, handler: Handler) -> None:
        self._handler = handler

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        handler = self._handler
        left = handler.request_deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("the request was not sent within its deadline")
        per_read = handler.timeout
        connection = handler.connection
        connection.settimeout(left if per_read is None else min(per_read, left))
        try:
            return connection.recv_into(buffer)
        finally:
            # The answer is written under the per-read timeout alone.
            connection.settimeout(per_read)


class Handler(BaseHTTPRequestHandler):
    server_version = "openparking-rate-engine"
    sys_version = ""
    #: `StreamRequestHandler.setup` sets this on the connection's socket. A read
    #: that times out ends the request and closes the connection.
    timeout = SOCKET_TIMEOUT_SECONDS

    def setup(self) -> None:
        super().setup()
        # Every read of this connection goes through the request's deadline.
        made = self.rfile
        self.rfile = io.BufferedReader(_ReadWithinTheDeadline(self))
        made.close()

    def handle_one_request(self) -> None:
        # From the first byte of the request line: the whole request, not each
        # read, is what the caller is allowed.
        self.request_deadline = time.monotonic() + REQUEST_DEADLINE_SECONDS
        super().handle_one_request()

    def _send(self, status: int, body: dict) -> None:
        # contract.encode is THE encoder. This used to call json.dumps itself,
        # one of three sites with two argument lists, which is how the published
        # byte-equality claim became false without anything going red.
        payload = encode(body)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler's spelling
        if self.path.split("?")[0] != "/v1/health":
            self._send(404, {"error": "no such route"})
            return
        self._send(
            200,
            {
                "schema_version": SCHEMA_VERSION,
                "rule_types": sorted(RULE_TYPES),
                "takes_payment": False,
            },
        )

    def do_POST(self) -> None:  # noqa: N802
        route = self.path.split("?")[0]
        runner = {
            "/v1/quote": run_quote,
            "/v1/validate-plan": run_validate,
            "/v1/validate-tax-sets": run_validate_tax_sets,
            "/v1/tax": run_tax,
        }.get(route)
        if runner is None:
            self._send(404, {"error": "no such route"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._send(400, {"error": "unreadable Content-Length"})
            return
        if length < 0:
            # `rfile.read` with a negative size reads to the end of the
            # connection, with no bound at all.
            self._send(400, {"error": "Content-Length is negative"})
            return
        if length > MAX_BODY_BYTES:
            self._send(413, {"error": f"body larger than {MAX_BODY_BYTES} bytes"})
            return
        raw = self.rfile.read(length) if length else b""
        # DECODED HERE, STRICTLY, and only then parsed. `json.loads` handed BYTES
        # runs its own encoding detection: a UTF-16 or UTF-32 body, a UTF-8 body
        # behind a byte-order mark, and surrogates encoded as bytes were all
        # decoded and answered 200, while a malformed byte raised a
        # `UnicodeDecodeError` nothing caught and the connection dropped with no
        # answer at all. JSON over HTTP is UTF-8 (RFC 8259), and a caller that
        # decodes one set of bytes differently from this engine is judged on text
        # it never sent. An empty body is still `null`, and still refused by the
        # request's own sentence rather than by this one.
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            self._send(400, {"error": f"body is not UTF-8: {exc}"})
            return
        try:
            document = json.loads(text or "null")
        except json.JSONDecodeError as exc:
            self._send(400, {"error": f"body is not JSON: {exc}"})
            return
        status, body = runner(document)
        self._send(status, body)

    def log_message(self, fmt: str, *args) -> None:
        """Quiet by default. A pricing request carries a garage's rate card."""


class _Server(ThreadingHTTPServer):
    """A thread per connection, up to `MAX_HANDLER_THREADS` at once.

    Past that, the connection is answered 503 from the accepting thread and
    closed, so a caller is told to come back rather than given a thread.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._handlers = threading.BoundedSemaphore(MAX_HANDLER_THREADS)

    def process_request(self, request, client_address) -> None:
        if not self._handlers.acquire(blocking=False):
            _answer_busy(request)
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            # No thread was started, so nothing else will give the place back.
            self._handlers.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._handlers.release()


def _answer_busy(request: socket.socket) -> None:
    """A 503 written without a thread of its own, through the one encoder.

    A busy answer, not a refusal: nothing was read and nothing was priced, and
    the same request may be sent again. Best effort, and bounded: a connection
    that cannot take a few hundred bytes at once is simply closed.
    """
    payload = encode({"error": "the rate engine is busy; try again"})
    head = (
        "HTTP/1.0 503 Service Unavailable\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        "Connection: close\r\n\r\n"
    ).encode()
    try:
        request.settimeout(1.0)
        request.sendall(head + payload)
    except OSError:
        pass


def make_server(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    return _Server((host, port), Handler)


def serve(host: str = "127.0.0.1", port: int = 8080) -> None:  # pragma: no cover - a loop
    server = make_server(host, port)
    print(f"rate-engine listening on http://{host}:{port} (schema v{SCHEMA_VERSION})")
    server.serve_forever()
