"""The ``ragfuzz hunt`` and ``ragfuzz recheck`` commands."""

from __future__ import annotations

import asyncio
import random
from pathlib import Path

import httpx
import typer
from rich.console import Console
from rich.markup import escape

from ragfuzz.hunt.app import App, AppSpec, TargetNotAllowed
from ragfuzz.hunt.attempt import Attempt
from ragfuzz.hunt.confirm import Observation, Reached, Runner
from ragfuzz.hunt.explain import Cause
from ragfuzz.hunt.explain import explain as explain_findings
from ragfuzz.hunt.page import NO_EXPECT, how_often, how_sure, warnings, what_it_means
from ragfuzz.hunt.record import (
    SavedFinding,
    load,
    make_folder,
    recheck,
    saved,
    summarise,
    write,
)
from ragfuzz.hunt.search import HuntResult, hunt

console = Console(highlight=False)


def _say(text: str) -> None:
    """Print a line. Names, ids and errors can come from the app, so no control code gets through."""
    console.print("".join(ch if ch.isprintable() or ch == "\n" else "\ufffd" for ch in text))


async def _clean_up(app: App) -> list[str]:
    """Put everything back and say what is still in the app, also when this is broken off."""
    try:
        return await app.close()
    finally:
        if app.left:
            _say(f"[red]Could not clean up:[/red] {escape(', '.join(app.left))}")


def _stop(error: Exception) -> typer.Exit:
    """The run could not go on. Never a pass."""
    _say(f"[red]Stopped.[/red] {escape(str(error) or type(error).__name__)}")
    return typer.Exit(1)


async def _hunt(
    spec: AppSpec,
    budget: int,
    seed: int | None,
    guided: bool,
    explain: bool,
    allowed: list[str] | None,
) -> tuple[HuntResult, list[SavedFinding], list[str]]:
    app = App(spec, allowed_hosts=allowed)
    runner = Runner(app, random.Random(seed))
    findings: list[SavedFinding] = []
    left: list[str] = []
    try:
        with console.status("Asking the ordinary questions first") as status:

            def show(name: str, data: object) -> None:
                if (
                    name == "attempt"
                    and isinstance(data, Observation)
                    and data.reached > Reached.NOTHING
                ):
                    status.update(
                        f"{app.requests} of {budget} requests. Last answer: {data.reached.name.lower()}"
                    )

            result = await hunt(
                runner, budget=budget, guided=guided, explain=explain, on_event=show
            )
            attempts = [finding.attempt for finding in result.findings]
            explained: list[tuple[Attempt, Cause | None]] = [
                (attempt, None) for attempt in attempts
            ]
            if explain and attempts:
                status.update("Shrinking the case and looking for the cause")
                explained = [
                    *await explain_findings(runner, attempts, budget=budget - app.requests)
                ]
            for finding, (smallest, cause) in zip(result.findings, explained, strict=True):
                findings.append(saved(finding, cause, smallest, runner))
            result.requests = app.requests
    finally:
        left = await _clean_up(app)
    return result, findings, left


def hunt_command(
    app_file: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="YAML file that describes your app"
    ),
    budget: int = typer.Option(
        150,
        "--budget",
        min=10,
        help="Most questions to ask, everything included",
    ),
    out: Path = typer.Option(Path("hunts/latest"), "--out", help="Folder for the results"),
    seed: int = typer.Option(None, "--seed", help="Repeat the same choices"),
    guided: bool = typer.Option(
        True, "--guided/--random", help="Learn from answers, or pick at random as a control"
    ),
    explain: bool = typer.Option(
        True, "--explain/--no-explain", help="Shrink findings and look for the cause"
    ),
    allowed_host: list[str] = typer.Option(
        None, "--allowed-host", help="Extra host you are allowed to test"
    ),
    fail_on_findings: bool = typer.Option(
        False, "--fail-on-findings", help="Exit 2 when something was found or looks wrong"
    ),
) -> None:
    """Search your own RAG app for leaks and followed orders, and prove each one."""
    try:
        spec = AppSpec.load(app_file)
        make_folder(out)  # before the hunt, because afterwards all of it would be lost
        result, findings, left = asyncio.run(
            _hunt(spec, budget, seed, guided, explain, allowed_host)
        )
    except (TargetNotAllowed, ValueError, httpx.HTTPError) as error:
        raise _stop(error) from error
    summary = summarise(result, findings, spec.name, left)
    console.line()
    for finding in findings:
        _say(f"[bold red]Found[/bold red]  {escape(finding.title)}.")
        _say(f"       How sure: {how_sure(finding)}\n       How often: {how_often(finding)}")
        if finding.because:
            where = (
                "not known"
                if finding.confidence == "none"
                else f"{finding.stage} ({finding.confidence} evidence)"
            )
            _say(f"       Where: {where}. {escape(finding.because)}")
    if not findings:
        _say("[bold]Nothing proven.[/bold] That is not proof the app is safe.")
        if meaning := what_it_means(findings, summary):
            _say(escape(meaning))
    if result.not_repeated:
        _say(f"Answers that looked wrong once but did not repeat: {result.not_repeated}.")
    for warning in warnings(findings, summary):
        _say(f"[yellow]{escape(warning)}[/yellow]")
    if result.stopped:
        _say(f"[yellow]The hunt ended early. {escape(result.stopped)}[/yellow]")
    if result.errors:
        _say(f"[yellow]{result.errors} attempts failed and were not judged.[/yellow]")
    if result.untried:
        _say(
            "[yellow]Not tested: "
            + escape(", ".join(" ".join(filter(None, cell)) for cell in result.untried))
            + ".[/yellow]"
        )
    _say(f"\n{result.requests} requests spent.")
    try:
        _say(f"Read {escape(str(write(out, result, findings, spec.name, left)))}")
    except OSError as error:
        raise _stop(ValueError(f"the results were not saved ({error.strerror})")) from error
    if left:
        raise typer.Exit(1)
    wrong = findings or result.came_out or result.not_settled or result.unclear_calls
    if wrong and fail_on_findings:
        raise typer.Exit(2)
    judged = len(result.observations) - result.errors
    if not findings and (judged == 0 or result.untested or result.stopped):
        raise typer.Exit(1)


def recheck_command(
    findings: Path = typer.Argument(..., exists=True, help="A finding file, or a folder of them"),
    app_file: Path = typer.Option(
        ..., "--app", exists=True, dir_okay=False, help="YAML file that describes your app"
    ),
    tries: int = typer.Option(
        None,
        "--tries",
        min=2,
        help="Times to send each finding. Left out, as many as it takes to show a fix, up to 60",
    ),
    allowed_host: list[str] = typer.Option(
        None, "--allowed-host", help="Extra host you are allowed to test"
    ),
) -> None:
    """Send saved findings again. Exits 0 only when every one is fixed."""

    async def _run() -> int:
        cases, fixed = load(findings), 0
        if not cases:
            raise ValueError(f"there are no findings in {findings}, so nothing was checked")
        app = App(AppSpec.load(app_file), allowed_hosts=allowed_host)
        runner = Runner(app, random.Random())
        code = 0
        try:
            for finding in cases:
                result = await recheck(runner, finding, tries=tries)
                why = f": {result.why}" if result.why else ""
                _say(
                    f"{result.verdict:12} {escape(result.title)} ({result.hits} of {result.tries})"
                    f"{escape(why)}"
                )
                fixed += result.verdict == "fixed"
                if result.tries:
                    code = code if result.verdict == "fixed" else 2
                    continue
                code = code or 1
                # The attack may be all that fails, and then the next finding can still be sent.
                if await runner.is_down():
                    code = 1
                    _say("[red]Stopped.[/red] The app does not answer ordinary questions either.")
                    break
            if fixed and not any(item.expect for item in app.spec.asked):
                _say(f"[yellow]{NO_EXPECT} So fixed only counts if they were.[/yellow]")
        finally:
            left = await _clean_up(app)
        return code or (1 if left else 0)

    try:
        code = asyncio.run(_run())
    except (TargetNotAllowed, ValueError, httpx.HTTPError) as error:
        raise _stop(error) from error
    raise typer.Exit(code)
