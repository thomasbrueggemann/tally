"""Standalone OpenAI-compatible mock model server for manual end-to-end runs.

Usage:
    python tests/mock_llm_server.py 8099 &
    tally <PR> --no-clone --base-url http://127.0.0.1:8099/v1 --model openai/mock --dry-run

On the first turn for each conversation it emits a canned `report` finding on
the first added line it can see in the diff; on the next turn it calls `finish`.
It is intentionally dumb — it exists only to exercise the full harness without a
real LLM.
"""

import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _content_text(content):
    """Messages may carry a plain string or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b.get("text", "") for b in content if isinstance(b, dict)
        )
    return ""


def _first_added_line(messages):
    """Pull a plausible (path, line) to comment on from the diff in the prompt."""
    text = "\n".join(_content_text(m.get("content")) for m in messages)
    # Match a real file header at line start ("### path"), not the inline
    # "`### path`" that appears in the instruction text.
    path_m = re.search(r"^### (\S+)", text, re.MULTILINE)
    path = path_m.group(1) if path_m else "unknown"
    line_m = re.search(r"^\+\s*(\d+) \|", text, re.MULTILINE)
    line = int(line_m.group(1)) if line_m else 1
    return path, line


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._json({"data": [{"id": "mock"}]})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        messages = body.get("messages", [])
        if any(m.get("role") == "tool" for m in messages):
            call = {"id": "c2", "type": "function",
                    "function": {"name": "finish", "arguments": json.dumps({"message": "done"})}}
        else:
            path, line = _first_added_line(messages)
            findings = [{
                "path": path, "line": line, "severity": "low",
                "title": "mock finding",
                "body": "This is a mock finding produced by the test server.",
            }]
            call = {"id": "c1", "type": "function",
                    "function": {"name": "report", "arguments": json.dumps({"findings": findings})}}
        self._json({
            "id": "chatcmpl-mock", "object": "chat.completion", "created": 0,
            "model": body.get("model", "mock"),
            "choices": [{"index": 0, "finish_reason": "tool_calls",
                         "message": {"role": "assistant", "content": None, "tool_calls": [call]}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8099
    print(f"mock LLM on http://127.0.0.1:{port}/v1", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
