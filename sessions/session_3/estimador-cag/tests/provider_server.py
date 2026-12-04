"""A local fake of the OpenAI and Anthropic HTTP APIs, so tests can run the REAL LiteLLM.

It sends the provider events as the real providers do. No request leaves this machine.
Use it through the `provider_server` fixture in conftest.py.
"""

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _openai_response(**fields):
    base = {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-test-2026-01-01",
        "output": [],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "error": None,
        "incomplete_details": None,
    }
    return {**base, **fields}


def openai_events(
    texts, usage=(123, 45), end="response.completed", incomplete_reason=None, refusal=False, model="gpt-test-2026-01-01"
):
    """The events OpenAI sends for a streamed answer. usage=None: the provider sends no usage."""
    events = [
        {"type": "response.created", "response": _openai_response(status="in_progress", model=model), "sequence_number": 0}
    ]
    for number, text in enumerate(texts, start=1):
        kind = "response.refusal.delta" if refusal else "response.output_text.delta"
        event = {"type": kind, "item_id": "m", "output_index": 0, "content_index": 0, "delta": text}
        event["sequence_number"] = number
        if not refusal:
            event["logprobs"] = []
        events.append(event)
    content = [{"type": "output_text", "text": "".join(texts), "annotations": []}]
    response = _openai_response(
        model=model,
        status="completed" if end == "response.completed" else "incomplete",
        output=[{"type": "message", "id": "m", "role": "assistant", "status": "completed", "content": content}],
    )
    if usage:
        response["usage"] = {
            "input_tokens": usage[0],
            "output_tokens": usage[1],
            "total_tokens": sum(usage),
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
    if incomplete_reason:
        response["incomplete_details"] = {"reason": incomplete_reason}
    if end:
        events.append({"type": end, "response": response, "sequence_number": len(texts) + 1})
    return events


def openai_json(text, usage=(123, 45), incomplete_reason=None):
    """The body OpenAI sends for a not-streamed answer."""
    end = "response.incomplete" if incomplete_reason else "response.completed"
    return openai_events([text], usage, end, incomplete_reason)[-1]["response"]


def openai_error_event(code, message="PROVIDER-DETAIL"):
    return {"type": "error", "code": code, "message": message, "param": None, "sequence_number": 1}


def openai_failed_event(code, message="PROVIDER-DETAIL"):
    response = _openai_response(status="failed", error={"code": code, "message": message})
    return {"type": "response.failed", "sequence_number": 1, "response": response}


def claude_events(texts, usage=(200, 77), model="claude-reported-20261001"):
    """The events Anthropic sends for a streamed answer. usage=None: no usage anywhere."""
    message = {"id": "msg_1", "type": "message", "role": "assistant", "model": model, "content": []}
    message["stop_reason"] = message["stop_sequence"] = None
    message["usage"] = {"input_tokens": usage[0], "output_tokens": 1} if usage else {}
    events = [{"type": "message_start", "message": message}]
    events.append({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
    for text in texts:
        events.append({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}})
    events.append({"type": "content_block_stop", "index": 0})
    last = {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}}
    if usage:
        last["usage"] = {"output_tokens": usage[1]}
    events += [last, {"type": "message_stop"}]
    return events


DROP = "DROP"  # in an event list: cut the connection here


class ProviderServer:
    """Answers on /v1/responses (OpenAI) and /v1/messages (Anthropic) from a script.

    Each script entry is used once, in order; the last one repeats. An entry is
    ("sse", [events or seconds to wait or DROP]), ("json", body) or ("status", code).
    """

    def __init__(self):
        self.scripts = {"openai": [], "anthropic": []}
        self.requests = []
        self.disconnects = []  # (provider, time) when a client left a stream early
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                outer._handle(self)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_port
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def script(self, provider, *entries):
        self.scripts[provider] = list(entries)

    def count(self, provider):
        return sum(1 for name, _body in self.requests if name == provider)

    def stop(self):
        self._server.shutdown()
        self._server.server_close()

    def _handle(self, handler):
        provider = "anthropic" if "messages" in handler.path else "openai"
        length = int(handler.headers.get("content-length", 0))
        self.requests.append((provider, json.loads(handler.rfile.read(length) or b"{}")))
        script = self.scripts[provider]
        entry = script.pop(0) if len(script) > 1 else (script[0] if script else ("status", 500))
        try:
            self._send(handler, entry)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.disconnects.append((provider, time.time()))

    def _send(self, handler, entry):
        kind = entry[0]
        if kind in ("status", "json"):
            if kind == "status":
                code = entry[1]
                body = {"error": {"message": "PROVIDER-DETAIL", "type": "x", "code": None}, "type": "error"}
            else:
                code, body = 200, entry[1]
            data = json.dumps(body).encode()
            handler.send_response(code)
            handler.send_header("content-type", "application/json")
            handler.send_header("content-length", str(len(data)))
            handler.end_headers()
            handler.wfile.write(data)
            return
        handler.send_response(200)
        handler.send_header("content-type", "text/event-stream")
        handler.send_header("connection", "close")
        handler.end_headers()
        handler.close_connection = True
        for event in entry[1]:
            if event == DROP:
                handler.connection.shutdown(socket.SHUT_RDWR)
                return
            if isinstance(event, (int, float)):
                time.sleep(event)
                continue
            handler.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())
            handler.wfile.flush()


def claude_json(text, usage=(200, 77), model="claude-reported-20261001", stop="end_turn"):
    """The body Anthropic sends for a not-streamed answer."""
    body = {"id": "msg_1", "type": "message", "role": "assistant", "model": model}
    body["content"] = [{"type": "text", "text": text}]
    body["stop_reason"] = stop
    body["stop_sequence"] = None
    body["usage"] = {"input_tokens": usage[0], "output_tokens": usage[1]}
    return body
