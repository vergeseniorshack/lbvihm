# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Command-line interface for the ralph harness. Plain pass-through commands, no objects."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import tomlkit
import typer
from packaging.utils import canonicalize_name
from rich import print as rprint
from rich.console import Console
from rich.table import Table

from harness import gate as gate_module

app = typer.Typer(
    name="loopgate",
    help="Commands to harness the loops",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)
console = Console(force_terminal=True, stderr=True)


def check(name: str, command: Callable[[], dict[str, list[str]]]) -> dict[str, list[str]]:
    """Run a named phase (preflight or gate), render its summary, and exit by its verdict.

    Args:
        name: Phase label shown in the summary (e.g. "preflight" or "gate").
        command: Callable that runs the phase for a repo. Returns pass/fail buckets.

    Raises:
        typer.Exit: always — code 1 if anything failed, else code 0.
    """
    results = command()
    if os.environ.get("RALPH_LOOP"):
        typer.secho(
            json.dumps(
                {
                    "Harness Summary": {
                        "PASSED": results["pass"],
                        "FAILED": results["fail"],
                        "result": "rejected by harness" if results["fail"] else f"ok: {name} pass",
                    }
                },
                indent=0,
            )
        )
    else:
        table = Table(title="\nHarness Summary\n", title_style="bold grey74", box=None, padding=(0, 5))
        table.add_column("PASSED", style="bold dim white")
        table.add_column("FAILED")
        for passed in results["pass"]:
            table.add_row(passed, "[green]✔ PASSED[/]")
        for fail in results["fail"]:
            table.add_row(fail, "[bold red]✖ FAILED[/]")
        console.print(table, justify="center")
        final = "\n[bold red]rejected by harness[/]" if results["fail"] else f"[green]ok: {name} pass[/]"
        console.print(final, justify="center")

    raise typer.Exit(code=1 if results["fail"] else 0)


@app.command(help="Fast pre-commit checks (lint/format) plus agent containment")
def preflight() -> None:
    """Dumb pass-through to the fast pre-commit gate."""
    check("preflight", gate_module.run_preflight)


@app.command(help="Pre-push checks match the CI gate exactly (lint, types, security, etc.)")
def gate() -> None:
    """Dumb pass-through to the full pre-push gate, exit nonzero if anything fails."""
    check("gate", gate_module.run_gate)


@app.command(help="Show harness configuration and capabilitie in pyproject.toml")
def info() -> None:
    """Print everything the harness reads from [tool.harness] so nobody has to open pyproject.toml."""
    table = Table(title="\n[cyan2]Harness Configuration Settings[/]", box=None, padding=(0, 2))
    phases = (
        ("agents", gate_module.AGENTS),
        ("preflight", gate_module.COMMIT_CHECKS),
        ("gate", gate_module.gate),
        ("forbidden", gate_module.FORBIDDEN),
    )
    for title, checks in phases:
        table.add_row(f"[bold cyan]{title}[/]", "")
        for name, command in checks.items():
            table.add_row(f"  {name}", f"[dim]{' '.join(command)}[/]")
    console.print(table)


@app.command(help="Count agent run logs under scratchpad/runs")
def status() -> None:
    """Count run logs and point at the newest one."""
    runs = Path.cwd() / "scratchpad" / "runs"
    logs = sorted(runs.glob("*.jsonl")) if runs.is_dir() else []
    typer.secho(f"{len(logs)} run log(s) in {runs}", fg=typer.colors.CYAN, bold=True)
    if logs:
        typer.secho(f"newest: {logs[-1]}", fg=typer.colors.GREEN, bold=True)


@app.command(help="Setup project: inject project name in pyproject, sync dependencies, set up githooks")
def install(name: Annotated[str | None, typer.Argument(help="Set up project for loops")] = None) -> None:
    """Injects NAME (PEP 503) into pyproject, sync deps, and activate the git hooks.

    Args:
        name: Optional project name, canonicalized to a PEP 503 form before being written. If name is given,
        will overwrite existing name in pyproject.toml. When ommitted, project name is left untouched.
    """
    cwd = Path.cwd()
    document = tomlkit.parse((cwd / "pyproject.toml").read_text(encoding="utf-8"))
    # Set the requested name (if any), default a missing version to 0.0.0 but never clobber an existing one.
    project = document.setdefault("project", tomlkit.table())
    if name:
        project["name"] = canonicalize_name(name, validate=True)
        rprint(f"\n[cyan2]project name[/cyan2] '{project['name']}' set in `pyproject.toml`")
    if not project.get("version"):
        project["version"] = "0.0.0"
    (cwd / "pyproject.toml").write_text(tomlkit.dumps(document), encoding="utf-8")
    rprint("\n[cyan2]installing dependencies[/cyan2] with `uv sync`, then setting git hooks:")
    subprocess.run(("uv", "sync"), cwd=str(cwd), check=True)
    rprint("\n[cyan2]setting git hooks[/cyan2] with `git config core.hooksPath .githooks`:")
    subprocess.run(("git", "config", "core.hooksPath", ".githooks"), cwd=str(cwd), check=True)
    typer.echo(
        subprocess.run(
            ("git", "config", "core.hooksPath"), cwd=str(cwd), capture_output=True, text=True, check=True
        ).stdout.strip()
    )
    subprocess.run(("ls", "-l", ".githooks"), cwd=str(cwd), check=True)

    # Warn (and offer to install) when `harness/ralph.sh` lacks a timeout tool. Linux ships `timeout`,
    # macOS needs `gtimeout` from coreutils. Windows uses ralph.ps1 (no timeout tool), so no-op there.
    if not (sys.platform == "win32" or shutil.which("timeout") or shutil.which("gtimeout")):
        rprint("\n[yellow]macOS harness needs timeout/gtimeout from coreutils[/yellow]")
        if not shutil.which("brew"):
            rprint("no Homebrew https://brew.sh then run `brew install coreutils`, or `sudo port install`")
        elif typer.confirm("Allow install now with `brew install coreutils`?"):
            subprocess.run(("brew", "install", "coreutils"), check=False)
        else:
            rprint("[yellow]skipped[/yellow] — run `brew install coreutils` before `harness/ralph.sh`.")

    rprint(
        "\nActivate env by running command [turquoise2]`source .venv/bin/activate`[/turquoise2] "
        "to use the [green]`harness`[/green] command.\n"
        "\n[turquoise2]python:[/turquoise2] project supports >=3.11"
        "\nPIN NEWER local Python with [turquoise2]`uv python pin 3.13 && uv sync`[/turquoise2]"
    )


def main(argv: list[str] | None = None) -> None:
    """Console-script entry point: run the app so typer.Exit sets the process exit code.

    Args:
        argv: Command-line arguments to pass to the app, or None to read from sys.argv.
    """
    app(args=argv)
