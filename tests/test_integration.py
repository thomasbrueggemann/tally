"""End-to-end test of the subagent → tool-capture → validate pipeline.

Stands up a tiny OpenAI-compatible HTTP server that returns canned tool calls,
points the real OpenHands agent at it, and runs the real orchestrator in
dry-run. This exercises litellm → Agent loop → report tool capture → finding
validation without needing a live model or network.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tally.diff import parse_patch
from tally.github import PRInfo, PRRef
from tally.llmconfig import LLMConfig
from tally.orchestrator import ReviewConfig, run_review
from tally.reviewers import DIMENSIONS_BY_KEY

PATCH = """\
@@ -1,3 +1,5 @@
 import os
+def divide(a, b):
+    return a / b
 x = 1
"""

REPORT_FINDINGS = [
    {
        "path": "calc.py",
        "line": 3,
        "severity": "high",
        "title": "Possible division by zero",
        "body": "divide() does not guard against b == 0.",
    },
    {
        "path": "calc.py",
        "line": 99,  # off-diff -> must be dropped by validation
        "severity": "low",
        "title": "bogus",
        "body": "this line is not in the diff",
    },
]


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # litellm sometimes probes /models
        self._json({"data": [{"id": "mock"}]})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        messages = body.get("messages", [])
        has_tool_result = any(m.get("role") == "tool" for m in messages)
        if has_tool_result:
            # Second turn: end the conversation.
            tool_call = {
                "id": "call_finish",
                "type": "function",
                "function": {"name": "finish", "arguments": json.dumps({"message": "done"})},
            }
        else:
            # First turn: emit the findings via the report tool.
            tool_call = {
                "id": "call_report",
                "type": "function",
                "function": {
                    "name": "report",
                    "arguments": json.dumps({"findings": REPORT_FINDINGS}),
                },
            }
        self._json(
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": 0,
                "model": body.get("model", "mock"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        )


@pytest.fixture
def mock_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def test_full_pipeline_dry_run(mock_server, tmp_path):
    cfg = ReviewConfig(
        llm=LLMConfig(model="openai/mock", base_url=mock_server, api_key="x", timeout=30, num_retries=0),
        dimensions=[DIMENSIONS_BY_KEY["logical-bugs"]],
        concurrency=1,
        max_iterations=6,
        use_terminal=False,
        dry_run=True,
    )
    fd = parse_patch("calc.py", "modified", PATCH)
    info = PRInfo(
        ref=PRRef("o", "r", 1),
        title="t",
        head_sha="deadbeef",
        head_ref="feature",
        head_repo="o/r",
        base_ref="main",
        state="open",
        changed_files=1,
    )
    outcome = run_review(info, [fd], cfg, str(tmp_path))

    # The valid finding survived; the off-diff one was dropped.
    assert len(outcome.posted) == 1
    f = outcome.posted[0]
    assert f.path == "calc.py" and f.line == 3
    assert "divide" in f.body.lower()
    assert outcome.dropped == 1
    assert not outcome.errors


# --- cross-file integration pass -------------------------------------------

# lib.py renames parse_config -> load_config; app.py still calls the old name.
LIB_PATCH = """\
@@ -1,3 +1,3 @@
 import os
-def parse_config(path):
+def load_config(path):
     return open(path).read()
"""

APP_PATCH = """\
@@ -1,3 +1,4 @@
 from lib import parse_config
+settings = parse_config("app.toml")
 run()
"""


class _IntegrationHandler(_Handler):
    """Reports a finding only when it sees the cross-file manifest, so the
    per-chunk reviewers stay silent and the assertion isolates the integration
    subagent."""

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        messages = body.get("messages", [])
        text = json.dumps(messages)
        if any(m.get("role") == "tool" for m in messages):
            args = {"message": "done"}
            name = "finish"
        elif "CHANGE MANIFEST" in text:
            name = "report"
            args = {"findings": [{
                "path": "app.py", "line": 2, "severity": "high",
                "title": "Stale caller after rename",
                "body": "parse_config was renamed to load_config but app.py still calls it.",
            }]}
        else:
            name, args = "report", {"findings": []}  # per-chunk reviewers: nothing
        tool_call = {"id": "c", "type": "function",
                     "function": {"name": name, "arguments": json.dumps(args)}}
        self._json({
            "id": "chatcmpl-mock", "object": "chat.completion", "created": 0,
            "model": body.get("model", "mock"),
            "choices": [{"index": 0, "finish_reason": "tool_calls",
                         "message": {"role": "assistant", "content": None, "tool_calls": [tool_call]}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })


@pytest.fixture
def integration_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _IntegrationHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def test_integration_pass_flags_cross_file_break(integration_server, tmp_path):
    cfg = ReviewConfig(
        llm=LLMConfig(model="openai/mock", base_url=integration_server, api_key="x", timeout=30, num_retries=0),
        dimensions=[DIMENSIONS_BY_KEY["logical-bugs"]],
        concurrency=1,  # the integration subagent must queue behind the others
        max_iterations=6,
        dry_run=True,
    )
    diffs = [parse_patch("lib.py", "modified", LIB_PATCH), parse_patch("app.py", "modified", APP_PATCH)]
    info = PRInfo(
        ref=PRRef("o", "r", 1), title="t", head_sha="deadbeef", head_ref="feature",
        head_repo="o/r", base_ref="main", state="open", changed_files=2,
    )
    outcome = run_review(info, diffs, cfg, str(tmp_path))

    assert not outcome.errors
    integration = [f for f in outcome.posted if f.dimension == "integration"]
    assert len(integration) == 1
    f = integration[0]
    assert f.path == "app.py" and f.line == 2
    assert "parse_config" in f.body


def test_integration_pass_can_be_disabled(integration_server, tmp_path):
    cfg = ReviewConfig(
        llm=LLMConfig(model="openai/mock", base_url=integration_server, api_key="x", timeout=30, num_retries=0),
        dimensions=[DIMENSIONS_BY_KEY["logical-bugs"]],
        concurrency=1,
        max_iterations=6,
        dry_run=True,
        integration=False,
    )
    diffs = [parse_patch("lib.py", "modified", LIB_PATCH), parse_patch("app.py", "modified", APP_PATCH)]
    info = PRInfo(
        ref=PRRef("o", "r", 1), title="t", head_sha="deadbeef", head_ref="feature",
        head_repo="o/r", base_ref="main", state="open", changed_files=2,
    )
    outcome = run_review(info, diffs, cfg, str(tmp_path))
    assert not any(f.dimension == "integration" for f in outcome.posted)
