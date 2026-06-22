"""Offline tests for diff parsing and finding validation (no LLM / network)."""

from tally.diff import LineKind, Side, is_code_file, parse_patch
from tally.findings import Finding, coerce_findings, validate_and_dedupe

PATCH = """\
@@ -1,4 +1,6 @@
 import os
-def add(a, b):
-    return a - b
+def add(a, b):
+    # fixed operator
+    return a + b

 x = 1
@@ -20,2 +22,3 @@ def tail():
     return x
+    unreachable = 2
"""


def test_line_numbering():
    fd = parse_patch("calc.py", "modified", PATCH)
    adds = [ln for ln in fd.lines if ln.kind is LineKind.ADD]
    # `@@ +1,6 @@`: line 1 is the " import os" context line, so the first
    # added line ("def add") is new-file line 2.
    assert adds[0].new_lineno == 2
    assert adds[0].text == "def add(a, b):"
    # "return a + b" is new line 4.
    ret = [ln for ln in adds if "return a + b" in ln.text][0]
    assert ret.new_lineno == 4
    # The unreachable line lands at new line 23 (hunk +22: ctx=22, add=23).
    unreachable = [ln for ln in adds if "unreachable" in ln.text][0]
    assert unreachable.new_lineno == 23


def test_anchors_right_and_left():
    fd = parse_patch("calc.py", "modified", PATCH)
    anchors = fd.anchors()
    assert (3, Side.RIGHT.value) in anchors  # added line, commentable on RIGHT
    assert (1, Side.RIGHT.value) in anchors  # added line
    # A removed line is commentable only on the LEFT side.
    assert any(side == Side.LEFT.value for (_, side) in anchors)
    # Context line "x = 1" is new line 5 -> commentable on RIGHT.
    assert (5, Side.RIGHT.value) in anchors


def test_annotated_has_line_numbers():
    fd = parse_patch("calc.py", "modified", PATCH)
    text = fd.annotated()
    assert "+    3 | " in text  # added line carries its new line number
    assert "return a + b" in text


def test_validate_keeps_only_in_diff_lines():
    fd = parse_patch("calc.py", "modified", PATCH)
    fmap = {"calc.py": fd}
    good = Finding("logical-bugs", "calc.py", 3, "subtraction was wrong", "high")
    offdiff = Finding("logical-bugs", "calc.py", 999, "nope", "low")
    res = validate_and_dedupe([good, offdiff], fmap)
    assert good in res.valid
    assert len(res.dropped) == 1


def test_validate_snaps_near_miss():
    fd = parse_patch("calc.py", "modified", PATCH)
    fmap = {"calc.py": fd}
    # line 25 isn't an anchor, but added line 23 is within the snap window of 3.
    near = Finding("code-quality", "calc.py", 25, "naming", "low")
    res = validate_and_dedupe([near], fmap)
    assert near in res.snapped
    assert near.line == 23


def test_dedupe_merges_same_line():
    fd = parse_patch("calc.py", "modified", PATCH)
    fmap = {"calc.py": fd}
    a = Finding("logical-bugs", "calc.py", 3, "bug here", "high")
    b = Finding("redundancy", "calc.py", 3, "also redundant", "low")
    res = validate_and_dedupe([a, b], fmap)
    assert len(res.valid) == 1
    merged = res.valid[0]
    assert "redundancy" in merged.body  # second reviewer's note folded in


def test_basename_path_recovery():
    fd = parse_patch("src/pkg/calc.py", "modified", PATCH)
    fmap = {"src/pkg/calc.py": fd}
    # Model reported a bare filename; we should recover the full path.
    f = Finding("logical-bugs", "calc.py", 3, "bug", "high")
    res = validate_and_dedupe([f], fmap)
    assert res.valid and res.valid[0].path == "src/pkg/calc.py"


def test_coerce_tolerates_loose_keys():
    raw = [
        {"file": "calc.py", "lineno": 3, "message": "wrong op", "severity": "HIGH"},
        {"path": "calc.py", "line": "5", "comment": "ctx note"},  # string line
        {"nonsense": True},  # dropped
    ]
    out = coerce_findings("logical-bugs", raw, default_path=None)
    assert len(out) == 2
    assert out[0].line == 3 and out[0].path == "calc.py"
    assert out[1].line == 5


def test_removed_only_file_not_reviewable():
    fd = parse_patch("gone.py", "removed", None)
    assert not fd.is_reviewable


def test_is_code_file_skips_prose_and_locks():
    # Code (and extensionless / config files) are reviewed.
    assert is_code_file("src/app.py")
    assert is_code_file("pkg/server.go")
    assert is_code_file("Dockerfile")  # extensionless
    assert is_code_file("ci/config.yaml")  # config is not skipped — bugs matter there
    # Prose docs and dependency locks are not.
    assert not is_code_file("README.md")
    assert not is_code_file("openspec/changes/x/proposal.md")
    assert not is_code_file("docs/guide.rst")
    assert not is_code_file("poetry.lock")
    assert not is_code_file("package-lock.json")
    assert not is_code_file("some/Cargo.lock")
