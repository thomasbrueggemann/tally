"""Tests for the small/local-model control mechanisms.

Covers prose salvage, the nudge-retry, the "no-report" state, the severity
filter, and the preflight reachability check — i.e. the behaviors that keep a
flaky local model from silently producing nothing.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tally.diff import parse_patch
from tally.findings import Finding, filter_min_severity
from tally.llmconfig import LLMConfig
from tally.reviewers import DIMENSIONS_BY_KEY
from tally.subagent import _findings_from_text, run_subagent

PATCH = "@@ -1,3 +1,5 @@\n import os\n+def divide(a, b):\n+    return a / b\n x = 1\n"


# --------------------------------------------------------------------------- #
# Unit-level
# --------------------------------------------------------------------------- #
def test_findings_from_fenced_json():
    text = 'Sure!\n```json\n[{"path":"a.py","line":3,"body":"bug"}]\n```\nThanks.'
    out = _findings_from_text(text)
    assert out == [{"path": "a.py", "line": 3, "body": "bug"}]


def test_findings_from_bare_array():
    text = 'Findings: [{"path":"a.py","line":3,"body":"bug"}] done'
    out = _findings_from_text(text)
    assert len(out) == 1 and out[0]["line"] == 3


def test_findings_from_findings_object():
    text = '```json\n{"findings":[{"path":"a.py","line":3,"body":"x"}]}\n```'
    assert _findings_from_text(text)[0]["path"] == "a.py"


def test_findings_from_prose_returns_empty():
    assert _findings_from_text("The code looks fine to me, no issues.") == []


def test_filter_min_severity():
    fs = [
        Finding("d", "a.py", 1, "x", "critical"),
        Finding("d", "a.py", 2, "x", "medium"),
        Finding("d", "a.py", 3, "x", "nit"),
    ]
    kept = filter_min_severity(fs, "medium")
    sevs = {f.normalized_severity() for f in kept}
    assert sevs == {"critical", "medium"}
    assert filter_min_severity(fs, None) == fs  # no filter passes all


def test_preflight_dead_port():
    cfg = LLMConfig(base_url="http://127.0.0.1:1/v1")  # nothing listening
    ok, detail = cfg.preflight(timeout=2.0)
    assert ok is False and detail


def test_choose_model_value():
    from tally.interactive import choose_model_value

    models = ["alpha", "beta", "gamma"]
    assert choose_model_value("2", models) == "beta"  # by number
    assert choose_model_value("custom-model", models) == "custom-model"  # explicit name
    assert choose_model_value("9", models) is None  # out of range -> re-prompt
    assert choose_model_value("", models) is None


def test_list_models_parses_endpoint():
    import json as _json
    import threading as _t
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = _json.dumps({"data": [{"id": "qwen2.5-coder:7b"}, {"id": "gpt-4o"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    _t.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        models = LLMConfig(base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1").list_models(timeout=5)
    finally:
        srv.shutdown()
    assert models == ["gpt-4o", "qwen2.5-coder:7b"]  # sorted


def test_interactive_setup_scripts(monkeypatch):
    """Drive the prompt flow with scripted answers; model picked from the menu."""
    import tally.interactive as I

    answers = iter(["http://host:9000/v1", "sk-secret", "2"])

    def fake_ask(prompt, **kw):
        return next(answers)

    import io as _io
    from rich.console import Console

    monkeypatch.setattr(I, "Prompt", type("P", (), {"ask": staticmethod(fake_ask)}))
    monkeypatch.setattr(LLMConfig, "list_models", lambda self, **kw: ["m-one", "m-two"])

    quiet = Console(file=_io.StringIO())
    cfg = LLMConfig()
    out = I.setup_llm_interactively(cfg, {"base_url": False, "api_key": False, "model": False}, console=quiet)
    assert out.base_url == "http://host:9000/v1"
    assert out.api_key == "sk-secret"
    assert out.model == "m-two"  # picked #2 from the list
    assert out.normalized_model() == "openai/m-two"


def test_interactive_skips_provided(monkeypatch):
    """Fields already provided are not prompted (would raise StopIteration)."""
    import tally.interactive as I

    def boom(prompt, **kw):
        raise AssertionError("should not prompt for a provided field")

    monkeypatch.setattr(I, "Prompt", type("P", (), {"ask": staticmethod(boom)}))
    cfg = LLMConfig(base_url="http://x/v1", api_key="k", model="m")
    out = I.setup_llm_interactively(cfg, {"base_url": True, "api_key": True, "model": True}, console=None)
    assert out.model == "m"


def test_preflight_reason_classification():
    from tally.llmconfig import _preflight_reason

    cfg = LLMConfig(model="local-model")

    class AuthenticationError(Exception):
        pass

    class NotFoundError(Exception):
        pass

    class APIConnectionError(Exception):
        pass

    assert "API key" in _preflight_reason(AuthenticationError("Invalid API key"), cfg)
    assert "not available" in _preflight_reason(NotFoundError("model does not exist"), cfg)
    assert "connect" in _preflight_reason(APIConnectionError("Connection refused"), cfg)


def test_model_name_normalization():
    # bare name -> openai/ prefix
    assert LLMConfig(model="qwen2.5-coder:7b").normalized_model() == "openai/qwen2.5-coder:7b"
    # HF-style slashed id -> still openai/ (the bug we fixed)
    assert (
        LLMConfig(model="mlx-community/Qwen2.5-Coder-7B-Instruct-4bit").normalized_model()
        == "openai/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"
    )
    # already-prefixed known providers are left alone
    assert LLMConfig(model="openai/gpt-4o").normalized_model() == "openai/gpt-4o"
    assert LLMConfig(model="ollama/llama3").normalized_model() == "ollama/llama3"


# --------------------------------------------------------------------------- #
# Integration: a configurable mock model that can "misbehave" per turn
# --------------------------------------------------------------------------- #
def _make_server(responses):
    """responses: list of {"type":"text","content":...} | {"type":"tool","name":...,"args":{...}}.

    After the list is exhausted the server always returns a `finish` tool call,
    so the agent loop always terminates.
    """
    turn = {"n": 0}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"mock"}]}')

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            self.rfile.read(n)
            i = turn["n"]
            turn["n"] += 1
            spec = responses[i] if i < len(responses) else {"type": "tool", "name": "finish", "args": {"message": "done"}}
            if spec["type"] == "text":
                msg = {"role": "assistant", "content": spec["content"], "tool_calls": None}
                fr = "stop"
            else:
                msg = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"c{i}",
                            "type": "function",
                            "function": {"name": spec["name"], "arguments": json.dumps(spec["args"])},
                        }
                    ],
                }
                fr = "tool_calls"
            out = {
                "id": "m", "object": "chat.completion", "created": 0, "model": "mock",
                "choices": [{"index": 0, "finish_reason": fr, "message": msg}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
            d = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(d)))
            self.end_headers()
            self.wfile.write(d)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _run(srv, tmp_path):
    cfg = LLMConfig(
        model="openai/mock", base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
        api_key="x", timeout=20, num_retries=0,
    )
    fd = parse_patch("calc.py", "modified", PATCH)
    return run_subagent(
        dimension=DIMENSIONS_BY_KEY["logical-bugs"],
        annotated_diff="### calc.py\n" + fd.annotated(),
        default_path="calc.py",
        llm_config=cfg,
        workspace=str(tmp_path),
        max_iterations=6,
    )


def test_salvage_from_prose(tmp_path):
    """Model ignores the tool and answers in prose -> findings recovered."""
    srv = _make_server([
        {"type": "text", "content": '```json\n[{"path":"calc.py","line":3,"severity":"high","body":"div by zero"}]\n```'},
        {"type": "text", "content": "still ignoring the tool"},  # ignores the nudge too
    ])
    try:
        res = _run(srv, tmp_path)
    finally:
        srv.shutdown()
    assert res.reported is False  # never called the tool
    assert res.recovered is True  # but we salvaged it
    assert len(res.findings) == 1 and res.findings[0].line == 3


def test_nudge_recovers_tool_call(tmp_path):
    """Model drops the protocol on turn 1, then complies after the nudge."""
    srv = _make_server([
        {"type": "text", "content": "Let me think about this..."},
        {"type": "tool", "name": "report", "args": {"findings": [{"path": "calc.py", "line": 3, "body": "bug"}]}},
    ])
    try:
        res = _run(srv, tmp_path)
    finally:
        srv.shutdown()
    assert res.reported is True
    assert res.recovered is False
    assert len(res.findings) == 1


def test_multi_step_prose_then_reports(tmp_path):
    """A model that reasons in prose across two steps still reaches `report`.

    OpenHands marks the run FINISHED after each prose reply, so a single nudge
    would give up before the model's second thought. The bounded nudge loop keeps
    the same conversation going long enough to land the tool call.
    """
    srv = _make_server([
        {"type": "text", "content": "Let me analyze the first change..."},
        {"type": "text", "content": "and now the second one..."},
        {"type": "tool", "name": "report", "args": {"findings": [{"path": "calc.py", "line": 3, "body": "bug"}]}},
    ])
    try:
        res = _run(srv, tmp_path)
    finally:
        srv.shutdown()
    assert res.reported is True  # recovered via the second nudge, not a cold retry
    assert res.recovered is False
    assert len(res.findings) == 1


def test_nudges_are_bounded(tmp_path):
    """max_nudges caps the continuations so a hopeless model can't loop forever."""
    srv = _make_server([{"type": "text", "content": f"prose {i}"} for i in range(6)])
    try:
        cfg = LLMConfig(
            model="openai/mock", base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            api_key="x", timeout=20, num_retries=0,
        )
        fd = parse_patch("calc.py", "modified", PATCH)
        res = run_subagent(
            dimension=DIMENSIONS_BY_KEY["logical-bugs"],
            annotated_diff="### calc.py\n" + fd.annotated(),
            default_path="calc.py",
            llm_config=cfg,
            workspace=str(tmp_path),
            max_iterations=6,
            max_nudges=1,  # initial run + exactly one nudge, then salvage
        )
    finally:
        srv.shutdown()
    assert res.reported is False
    assert res.recovered is False  # no parseable findings in the prose
    assert res.findings == []


def test_no_report_state(tmp_path):
    """Model never reports and writes no parseable findings -> empty, not error."""
    srv = _make_server([
        {"type": "text", "content": "looks fine"},
        {"type": "text", "content": "really, no issues"},
    ])
    try:
        res = _run(srv, tmp_path)
    finally:
        srv.shutdown()
    assert res.reported is False
    assert res.recovered is False
    assert res.findings == []
    assert res.error is None


def test_clean_report_is_not_noreport(tmp_path):
    """Calling report with an empty list is a real 'clean' result, not a drop."""
    srv = _make_server([{"type": "tool", "name": "report", "args": {"findings": []}}])
    try:
        res = _run(srv, tmp_path)
    finally:
        srv.shutdown()
    assert res.reported is True
    assert res.findings == []


# --------------------------------------------------------------------------- #
# Retry policy
# --------------------------------------------------------------------------- #
def test_needs_retry_only_on_no_usable_answer():
    from tally.orchestrator import _needs_retry
    from tally.subagent import SubagentResult

    # No usable answer -> retry.
    assert _needs_retry(SubagentResult(error="boom"))
    assert _needs_retry(SubagentResult(reported=False, findings=[]))  # dropped protocol
    # Terminal results -> never retry.
    assert not _needs_retry(SubagentResult(reported=True, findings=[]))  # clean
    assert not _needs_retry(SubagentResult(reported=True, findings=[Finding("d", "a.py", 1, "x")]))
    assert not _needs_retry(SubagentResult(reported=False, recovered=True,
                                           findings=[Finding("d", "a.py", 1, "x")]))  # salvaged


def test_retry_temperature_escalates_off_zero():
    from tally.orchestrator import _retry_temperature

    # At temperature 0 a re-run is deterministic, so each retry must warm up.
    assert _retry_temperature(0.0, 1) == 0.3
    assert _retry_temperature(0.0, 2) == 0.6
    assert _retry_temperature(0.0, 5) == 0.6  # capped
    assert _retry_temperature(0.5, 1) == 0.6  # never below the configured base


def test_build_honors_temperature_override():
    cfg = LLMConfig(model="openai/mock", temperature=0.0)
    assert cfg.build("u").temperature == 0.0
    assert cfg.build("u", temperature=0.4).temperature == 0.4


# --------------------------------------------------------------------------- #
# Manual retry (the TUI `r` key drives _Review.rerun)
# --------------------------------------------------------------------------- #
def _make_review(monkeypatch, run_subagent_stub, *, retries=1):
    import types

    from tally import orchestrator
    from tally.orchestrator import Chunk, ReviewConfig, _Review
    from tally.ui import StatusBoard

    monkeypatch.setattr(orchestrator, "run_subagent", run_subagent_stub)

    dim = DIMENSIONS_BY_KEY["logical-bugs"]
    chunk = Chunk(files=[types.SimpleNamespace(path="a.py")], annotated="diff", scope="a.py")
    tid = "logical-bugs#0"
    board = StatusBoard()
    board.add(tid, dim.title, chunk.scope)
    cfg = ReviewConfig(llm=LLMConfig(model="openai/mock"), retries=retries,
                       concurrency=1, dry_run=True)
    # args: board, jobs, integration_tid, altitude_tid, manifest, cfg, workspace, info, file_map
    review = _Review(board, [(tid, dim, chunk)], None, None, None, cfg, "/tmp", None, {})
    return review, board, tid


def _wait_idle(review, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with review._lock:
            if not review._active:
                return
        time.sleep(0.01)
    raise AssertionError("rerun thread did not finish")


def test_manual_rerun_replaces_no_report_result(monkeypatch):
    from tally.subagent import SubagentResult

    calls = {"n": 0}

    def stub(**kw):
        calls["n"] += 1
        if calls["n"] == 1:  # initial batch: model dropped the protocol
            return SubagentResult(reported=False, findings=[], steps=3)
        return SubagentResult(reported=True, steps=4,  # manual retry finds something
                              findings=[Finding("logical-bugs", "a.py", 3, "bug")])

    review, board, tid = _make_review(monkeypatch, stub, retries=0)

    review.run_all()
    assert board.rows[tid].state == "noreport"
    assert review.results[tid] == []

    assert review.rerun(tid) is True
    _wait_idle(review)
    assert board.rows[tid].state == "done"
    assert [f.line for f in review.results[tid]] == [3]


def test_rerun_refused_for_unknown_or_unfinished(monkeypatch):
    from tally.subagent import SubagentResult

    def stub(**kw):
        return SubagentResult(reported=True, findings=[])

    review, board, tid = _make_review(monkeypatch, stub)

    # Never-run task is still "pending" -> not a finished state -> refused.
    assert review.rerun(tid) is False
    # Unknown task id -> refused.
    assert review.rerun("no-such#9") is False


def test_reset_for_rerun_clears_state():
    from tally.ui import StatusBoard, StepRecord

    board = StatusBoard()
    board.add("t#0", "Bugs", "a.py")
    board.update("t#0", state="running")
    board.bump_step("t#0")
    board.append_step("t#0", StepRecord("message", "thinking", "hi"))
    board.update("t#0", state="noreport", findings=0, note="no report after 2 tries")

    board.reset_for_rerun("t#0")
    row = board.rows["t#0"]
    assert row.state == "pending"
    assert row.steps == 0 and row.findings == 0
    assert row.started_at is None and row.ended_at is None
    assert board.get_steps("t#0") == []
