# tally

**Local, multi-subagent code reviewer for GitHub pull requests.**

`tally` takes a PR link, fans the diff out to a swarm of small, single-purpose
review subagents (built on the [OpenHands SDK](https://docs.openhands.dev/sdk))
driven entirely by a **locally hosted LLM** (MLX, LM Studio, Ollama, vLLM — any
OpenAI-compatible endpoint), and posts their findings as **targeted inline
comments** anchored to the exact lines of code on the PR.

It is built around a few deliberate principles:

- **Keep every context window small.** A plain-Python orchestrator does all the
  deterministic work (fetching, diff parsing, validation, posting). The LLM is
  only ever used inside narrow subagents, one per *(review dimension × file
  group)*, each starting from an empty context and **reporting back** structured
  findings through a single tool. Nothing accumulates a giant window.
- **Tiny system prompt.** Local models are easily overloaded, so the system
  prompt is three sentences; the per-task focus and the diff go in the user
  message.
- **Targeted, not generic.** Comments land on specific lines (`path:line`), not
  as a wall-of-text review on the whole PR. Every finding is validated against
  the actual diff before posting so GitHub never rejects the review.
- **`gh` for everything GitHub.** All GitHub I/O goes through your local,
  already-authenticated `gh` CLI — reading the PR, cloning the branch, and
  posting the review. No tokens live in this code.
- **Clone for better context.** The PR branch is cloned into a temp dir (cleaned
  up afterwards) so subagents can read the surrounding code, not just the diff.

## Review dimensions

Each runs as its own independent subagent:

| dimension | looks for |
|---|---|
| `logical-bugs` | wrong conditions, off-by-one, null handling, broken control flow, races |
| `regressions` | changed signatures/returns, removed symbols, changed defaults |
| `code-quality` | unclear naming, dead code, missing validation, anti-patterns |
| `test-coverage` | new/changed logic with no test exercising it |
| `redundancy` | duplicated logic, copy-paste, reinventing existing helpers |

Plus one **cross-file integration** pass (on by default, `--no-integration` to
skip). Unlike the per-file reviewers, it sees a compact, whole-PR *change
manifest* — which symbols each file added or removed/changed, and the exact
sites where a removed or changed symbol is still used elsewhere in the PR. The
orchestrator computes those cross-references in plain Python and the subagent
only judges which are real breaks (a renamed function whose callers weren't
updated, a signature change a caller still uses the old way). The context stays
tiny even on a big PR, so it still runs on a small local model.

## Requirements

- Python ≥ 3.11
- [`gh`](https://cli.github.com/) installed and authenticated (`gh auth login`)
  with `repo` scope (needed to post reviews).
- A locally running LLM exposing an **OpenAI-compatible** API. For example MLX:

  ```bash
  pip install mlx-lm
  mlx_lm.server --model mlx-community/Qwen2.5-Coder-32B-Instruct-4bit --port 8000
  # serves http://localhost:8000/v1
  ```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Usage

```bash
# Review a PR and post inline comments
tally https://github.com/owner/repo/pull/123 \
  --model mlx-community/Qwen2.5-Coder-32B-Instruct-4bit

# See findings without posting anything
tally owner/repo#123 --dry-run

# Only some dimensions; raise parallelism for a batching backend (e.g. vLLM)
tally <PR> --dimensions logical-bugs,regressions --concurrency 6

# Omit the connection flags → tally prompts for them, with a model picker
tally https://github.com/owner/repo/pull/123
```

### Interactive setup

If you don't pass `--base-url`, `--api-key`, or `--model` (and they aren't set
via env), tally prompts for the missing ones before the review — and once the
URL and key are known it queries the endpoint's `/v1/models` and shows a numbered
**menu so you can pick a model instead of typing its id** (falls back to a
free-text prompt if the endpoint doesn't list models). The API key entry is
masked. Prompting only happens on a TTY; non-interactive runs (CI, pipes) use
flags/env/defaults as before. Everything else — `--dry-run`, `--dimensions`,
etc. — stays a flag.

### Configuration

Flags override environment variables override defaults.

| flag | env | default | meaning |
|---|---|---|---|
| `--model` | `TALLY_MODEL` / `LLM_MODEL` | `openai/local-model` | litellm model name (a bare name is auto-prefixed `openai/`) |
| `--base-url` | `TALLY_BASE_URL` / `LLM_BASE_URL` | `http://localhost:8000/v1` | OpenAI-compatible endpoint |
| `--api-key` | `TALLY_API_KEY` / `LLM_API_KEY` | `local` | usually ignored by local servers |
| `--dimensions` | | all | comma-separated subset |
| `--concurrency` | | `2` | max subagents hitting the local model at once; the rest queue. `1` = strictly serial (safest for a single local model); raise only for batching backends like vLLM |
| `--max-iterations` | | `20` | max agent steps per subagent |
| `--retries` | | `5` | extra attempts for a subagent that returns no usable answer; each retry is a fresh context at a higher temperature (press `r` in the TUI to trigger one by hand) |
| `--include-docs` | | off | also review prose/lock files (`.md`, `.lock`, …), skipped by default |
| `--max-comments` | | `50` | cap on inline comments posted |
| `--min-severity` | | none | drop findings weaker than this (`critical`/`high`/`medium`/`low`/`nit`) |
| `--no-integration` | | off | skip the cross-file integration pass |
| `--altitude` | | off | add a whole-PR structure/design pass; its notes land in the review summary, not as inline comments |
| `--no-combined` | | off | one subagent per dimension per file-group instead of folding all dimensions into one (more LLM calls); combined is the default |
| `--no-native-tools` | | off | prompt-based tool calling for models without native tool support |
| `--explore` | | off | give subagents a terminal to read the cloned worktree (clones the branch; can make small models wander) |
| `--no-clone` | | off | never clone, even with `--explore` |
| `--no-preflight` | | off | skip the local-model reachability check |
| `--dry-run` | | off | print findings instead of posting |

> **Tip:** if your local model doesn't reliably emit tool calls, pass
> `--no-native-tools` so the SDK uses prompt-based tool calling.

## Built for small / local models

Local models love to drop the agentic protocol — answer in prose, wander off,
or just stop. tally has explicit controls so a flaky 7B/8B model still produces
useful, structured output:

- **Minimal surface.** Each subagent gets exactly two tools (`report` + `finish`
  — the `think` tool is removed) and a three-sentence prompt that says *always
  act via a tool, never prose*. Fewer ways to stall instead of acting.
- **Diff-only by default.** Code exploration via a terminal is opt-in
  (`--explore`); the default keeps the model on a short, bounded path.
- **Skip what isn't code.** Prose and lock files (`.md`, `.rst`, `*.lock`, …) are
  dropped from the fan-out by default — the code-bug dimensions have nothing to
  do there, and reviewing them just burns local-model calls and tends to provoke
  dropped-protocol "no report" rows. Opt back in with `--include-docs`.
- **Forced tool calls.** With native tool calling, tally binds the model to the
  `report` tool via `tool_choice` until it has actually reported — so a weak model
  can't answer in prose instead of acting — then releases it so `finish` can still
  end the run. Servers that don't honor `tool_choice` fall back to the nudges below.
- **Bounded nudges.** A plain-prose reply makes the SDK mark the run *finished*
  after a single step, cutting off a model that "thinks out loud" before it ever
  reaches `report`. So if a subagent stops without reporting, tally nudges it to
  continue in the *same* conversation for a few rounds — cheaper than a cold retry
  and it keeps the model's own reasoning in context — before giving up to salvage.
- **Fresh-context retry.** If a subagent still returns no usable answer (dropped
  the protocol, or a transient error), it's retried from scratch — a new context
  at a higher temperature, since at `temperature=0` a plain re-run would just
  reproduce the same non-answer. Successful subagents never retry, so the extra
  load lands only where a real code file got no review. Tune with `--retries`.
- **Prose salvage.** If it still won't use the tool, tally scrapes a JSON
  findings list out of the model's prose (fenced ```json``` or bare array) so the
  work isn't lost.
- **Honest status.** The live table distinguishes `done`, `clean` (reported no
  issues), `no report` (model dropped the task), and `failed` (error) — so you
  can see *which* quirk hit, not just "0 findings".
- **Line-number guardrails.** Findings off the diff are dropped; near-misses
  snap to the nearest changed line; duplicates on the same line merge.
- **Loose-JSON tolerance.** `line`/`lineno`/`line_number`, `body`/`comment`/
  `message`, a single dict instead of a list — all normalized.
- **Fail fast.** A preflight does a 1-token completion before fanning out, so a
  down server, a bad API key, or an unknown model name gives one clear,
  actionable error instead of N failed subagent calls.
- **Noise control.** `--min-severity` drops low-value nits; `temperature=0` for
  determinism.

## How it works

```
PR url ──▶ gh: fetch PR + per-file patches ──▶ parse unified diff
                                                     │
                       preflight local model · (--explore: clone branch via gh)
                                                     │
        ┌───────────────── fan out: dimension × file-group ─────────────────┐
        │  subagent (tiny prompt, report+finish tools, fresh context)       │
        │  reads annotated diff → report tool → findings                    │
        │     ↳ no tool call? force `report`, nudge a few, then salvage    │
        └───────────────────────────────────────────────────────────────────┘
                                                     │
        validate every finding against the diff · snap near-misses · dedupe
                                                     │
                 gh: POST one PR review with all inline comments
```

## Development

```bash
pip install pytest
pytest            # offline unit tests for diff parsing + finding validation
```
