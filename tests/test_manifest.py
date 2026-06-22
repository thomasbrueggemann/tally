"""Unit tests for the deterministic cross-file change manifest.

These cover the precision-critical part — the model only ever judges what this
plain-Python step surfaces, so its recall and false-positive control matter.
"""

from tally.diff import parse_patch
from tally.manifest import (
    build_change_manifest,
    detect_definition,
    has_cross_file_signal,
    render_manifest,
)


def test_detect_definition_across_languages():
    assert detect_definition("def parse_config(path):") == ("func", "parse_config")
    assert detect_definition("    async def fetch(self):") == ("func", "fetch")
    assert detect_definition("class Loader:") == ("class", "Loader")
    assert detect_definition("export function makeClient(opts) {") == ("func", "makeClient")
    assert detect_definition("func (s *Server) Start() error {") == ("func", "Start")
    assert detect_definition("pub fn handle(req: Request) -> Response {") == ("func", "handle")
    assert detect_definition("export const API_URL = 'x'") == ("binding", "API_URL")
    # An indented, non-exported local binding is noise, not a cross-file symbol.
    assert detect_definition("    const tmp = compute()") is None
    assert detect_definition("    return a / b") is None


# A function is renamed in one file; another file still calls the old name.
_LIB = """\
@@ -1,4 +1,4 @@
 import os
-def parse_config(path):
+def load_config(path):
     return open(path).read()
"""

_APP = """\
@@ -1,3 +1,4 @@
 from lib import parse_config
+settings = parse_config("app.toml")
 run()
"""


def test_crossref_finds_stale_caller():
    diffs = [parse_patch("lib.py", "modified", _LIB), parse_patch("app.py", "modified", _APP)]
    m = build_change_manifest(diffs)

    assert m.file_count == 2
    assert has_cross_file_signal(m)

    xrefs = {cr.name: cr for cr in m.crossrefs}
    assert "parse_config" in xrefs
    cr = xrefs["parse_config"]
    assert cr.origin_path == "lib.py"
    assert cr.status == "removed"  # parse_config is gone from lib.py (renamed to load_config)
    # The still-using site is the added call in app.py — a valid RIGHT anchor.
    ref_paths = {(p, ln) for p, ln, _ in cr.refs}
    assert ("app.py", 2) in ref_paths

    text = render_manifest(m)
    assert "parse_config" in text and "app.py:2" in text


# A symbol removed from one file but re-added in another is a move, not a break.
_MOVED_FROM = """\
@@ -1,3 +1,2 @@
 import os
-def helper():
-    return 1
"""

_MOVED_TO = """\
@@ -1,2 +1,4 @@
 import os
+def helper():
+    return 1
 use(helper())
"""


def test_moved_symbol_is_flagged_as_also_redefined():
    diffs = [parse_patch("a.py", "modified", _MOVED_FROM), parse_patch("b.py", "modified", _MOVED_TO)]
    m = build_change_manifest(diffs)
    cr = {c.name: c for c in m.crossrefs}["helper"]
    # Still surfaced (it's used), but annotated as re-defined elsewhere so the
    # model can see it's a move and stay quiet.
    assert "b.py" in cr.also_added_in


def test_single_file_change_has_no_cross_file_signal():
    diff = parse_patch("solo.py", "modified", _LIB)
    m = build_change_manifest([diff])
    assert m.file_count == 1
    assert not has_cross_file_signal(m)
