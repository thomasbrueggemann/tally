"""tally — local multi-subagent code reviewer for GitHub PRs.

Uses the OpenHands SDK driving locally hosted LLMs (e.g. MLX / OpenAI-compatible
endpoints). The harness fans a PR diff out to many small, single-purpose
subagents (one per review dimension x file-group), each with a tiny system
prompt and a clean context, and posts their findings as targeted inline
comments on the PR via the local ``gh`` CLI.
"""

import os as _os
import warnings as _warnings

# Quiet the OpenHands import banner and assorted dependency deprecation noise
# before the SDK is imported anywhere downstream.
_os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")
_warnings.filterwarnings("ignore")

__version__ = "0.1.0"
