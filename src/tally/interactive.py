"""Interactive setup for the LLM connection.

Only the values the user did not supply (via flag or env) are prompted, and
only when running on a TTY. Once the base URL and API key are known we query the
endpoint for its model list so the user can pick from a menu instead of typing a
model id. Everything else (``--dry-run`` etc.) stays a CLI flag.
"""

from __future__ import annotations

import sys

from rich.prompt import Prompt

from .llmconfig import LLMConfig

_MAX_LISTED = 40


def is_interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def choose_model_value(raw: str, models: list[str]) -> str | None:
    """Resolve a user's menu answer to a model id.

    A number picks from the list; anything else is taken as an explicit model
    name. Returns ``None`` for an out-of-range number so the caller re-prompts.
    """
    raw = (raw or "").strip()
    if not raw:
        return None
    if raw.isdigit():
        i = int(raw)
        return models[i - 1] if 1 <= i <= len(models) else None
    return raw


def _prompt_model(cfg: LLMConfig, console) -> str:
    models = cfg.list_models()
    if not models:
        console.print("[dim]  (endpoint did not return a model list — enter the name manually)[/]")
        return Prompt.ask("[bold]Model name[/]", default=cfg.model, console=console)

    console.print("\n[bold]Available models[/] at this endpoint:")
    shown = models[:_MAX_LISTED]
    for i, m in enumerate(shown, 1):
        console.print(f"  [cyan]{i:>2}[/]  {m}")
    if len(models) > len(shown):
        console.print(f"  [dim]… and {len(models) - len(shown)} more — type a name to use one not listed[/]")

    while True:
        raw = Prompt.ask("Pick a model (number or name)", default="1", console=console)
        choice = choose_model_value(raw, models)
        if choice:
            return choice
        console.print("[yellow]  invalid selection — try again[/]")


def setup_llm_interactively(cfg: LLMConfig, provided: dict[str, bool], console) -> LLMConfig:
    """Prompt for any of base_url / api_key / model that wasn't provided."""
    if not provided.get("base_url"):
        cfg.base_url = Prompt.ask("[bold]Model base URL[/]", default=cfg.base_url, console=console).strip()
    if not provided.get("api_key"):
        key = Prompt.ask(
            "[bold]API key[/] (leave blank if the server needs none)",
            default="",
            password=True,
            show_default=False,
            console=console,
        )
        cfg.api_key = key.strip() or "local"
    if not provided.get("model"):
        cfg.model = _prompt_model(cfg, console)
    return cfg
