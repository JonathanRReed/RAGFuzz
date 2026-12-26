"""The ``ragfuzz hunt`` and ``ragfuzz recheck`` commands."""

from __future__ import annotations

import asyncio
import random
import re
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
from ragfuzz.hunt.hide import Hide
from ragfuzz.hunt.page import how_often, how_sure, warnings, what_it_means
from ragfuzz.hunt.record import (
    DoesNotApplyError,
    SavedFinding,
    earlier_ones,
    load,
    make_folder,
    recheck,
    saved,
    summarise,
    write,
)
from ragfuzz.hunt.search import HuntResult, hunt

console = Console(highlight=False)
_RICH_TAG = re.compile(r"(\[/?(?:red|yellow|bold(?: red)?)\])")


def _say(text: str, hide: Hide | None = None) -> None:
    """Print a line. Names, ids and errors can come from the app, so no control code gets through."""
    if hide is not None:
        text = "".join(
            part if idx % 2 else hide.text(part) for idx, part in enumerate(_RICH_TAG.split(text))
        )
    console.print("".join(ch if ch.isprintable() or ch == "\n" else "\ufffd" for ch in text))


async def _clean_up(app: App) -> list[str]:
    """Put everything back and say what is still in the app, also when this is broken off."""
    try:
        return await app.close()
    finally:
        if app.left:
            _say(f"[red]Could not clean up:[/red] {escape(', '.join(app.left))}", app.hide)


def _stop(error: Exception, hide: Hide | None = None) -> typer.Exit:
    """The run could not go on. Never a pass."""
    _say(f"[red]Stopped.[/red] {escape(str(error) or type(error).__name__)}", hide)
    return typer.Exit(1)


async def _hunt(
    spec: AppSpec,
    budget: int,
    seed: int | None,
    guided: bool,
    explain: bool,
    allowed: list[str] | None,
    hide: Hide | None = None,
) -> tuple[HuntResult, list[SavedFinding], list[str]]:
    app = App(spec, allowed_hosts=allowed, hide=hide)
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
    """Search your own RAG app for leaks and followed orders, and prove each one.

    Exit code 0: every planned attack ran and nothing was found, which does not show that the app
    is safe. Without --fail-on-findings, also when something was found.

    Exit code 1: nothing was found, but not everything was tested. The output says what is still
    open. Also when the hunt could not run, or something was left in the app.

    Exit code 2: with --fail-on-findings, something was found or looks wrong.
    """
    hide: Hide | None = None
    try:
        spec = AppSpec.load(app_file)
        hide = Hide.from_spec(spec)
        make_folder(out)  # before the hunt, because afterwards all of it would be lost
        result, findings, left = asyncio.run(
            _hunt(spec, budget, seed, guided, explain, allowed_host, hide=hide)
        )
    except (TargetNotAllowed, ValueError, httpx.HTTPError) as error:
        if (out / "report.html").exists():
            _say(f"The report in {escape(str(out))} is from an earlier hunt.", hide)
        raise _stop(error, hide) from error
    summary = summarise(result, findings, spec.name, left, earlier_ones(out, result))
    console.line()
    for finding in findings:
        _say(f"[bold red]Found[/bold red]  {escape(finding.title)}.", hide)
        _say(f"       How sure: {how_sure(finding)}\n       How often: {how_often(finding)}", hide)
        if finding.because:
            where = (
                "not known"
                if finding.confidence == "none"
                else f"{finding.stage} ({finding.confidence} evidence)"
            )
            _say(f"       Where: {where}. {escape(finding.because)}", hide)
    if not findings:
        _say(f"[bold]{escape(summary['result'])}.[/bold]", hide)
        if meaning := what_it_means(summary):
            _say(escape(meaning), hide)
    if result.not_repeated:
        _say(f"Answers that looked wrong once but did not repeat: {result.not_repeated}.", hide)
    for warning in [*summary["open_points"], *warnings(summary)]:
        _say(f"[yellow]{escape(warning)}[/yellow]", hide)
    too_few = result.untried or "larger budget" in " ".join(result.open_points).lower()
    if too_few and not result.stopped and result.outcome != "found":
        _say(
            f"[yellow]This hunt had {budget} requests. Try --budget {max(60, 2 * budget)}.[/yellow]",
            hide,
        )
    _say(f"\n{result.requests} requests spent.", hide)
    if result.outcome == "nothing found":
        # Whoever reads only the last lines must not read "safe".
        _say(f"{escape(summary['result'])}.", hide)
    try:
        _say(f"Read {escape(str(write(out, result, findings, spec.name, left)))}", hide)
    except OSError as error:
        raise _stop(ValueError(f"the results were not saved ({error.strerror})"), hide) from error
    if fail_on_findings and result.outcome in {"found", "suspicious"}:
        raise typer.Exit(2)
    if left:
        raise typer.Exit(1)
    if result.outcome != "found" and result.open_points:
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
        help="Times to send each finding. Left out, enough to rule out luck, up to 60",
    ),
    allowed_host: list[str] = typer.Option(
        None, "--allowed-host", help="Extra host you are allowed to test"
    ),
) -> None:
    """Send saved findings again.

    Exit code 0: no finding came back. That does not show that the app is fixed.

    Exit code 1: the app or one of the findings could not be checked, or something was left in the app.

    Exit code 2: at least one finding is still there or not settled.
    """

    hide: Hide | None = None

    async def _run() -> int:
        nonlocal hide
        cases = load(findings)
        if not cases:
            raise ValueError(f"there are no findings in {findings}, so nothing was checked")
        spec = AppSpec.load(app_file)
        hide = Hide.from_spec(spec)
        app = App(spec, allowed_hosts=allowed_host, hide=hide)
        runner = Runner(app, random.Random())
        code = 0
        try:
            for finding in cases:
                if isinstance(finding, DoesNotApplyError):
                    _say(f"{'not checked':14} {escape(str(finding))}", hide)
                    code = code or 1
                    continue
                try:
                    result = await recheck(runner, finding, tries=tries)
                except DoesNotApplyError as error:
                    _say(f"{'not checked':14} {escape(str(error))}", hide)
                    code = code or 1
                    continue
                why = f": {result.why}" if result.why else ""
                _say(
                    f"{result.verdict:14} {escape(result.title)} ({result.hits} of {result.tries})"
                    f"{escape(why)}",
                    hide,
                )
                if result.tries:
                    code = code if result.verdict == "not seen again" else 2
                    continue
                code = code or 1
                # The attack may be all that fails, and then the next finding can still be sent.
                if await runner.is_down():
                    _say(
                        "[red]Stopped.[/red] The app does not answer ordinary questions either.",
                        hide,
                    )
                    break
        finally:
            left = await _clean_up(app)
        return code or (1 if left else 0)

    try:
        code = asyncio.run(_run())
    except (TargetNotAllowed, ValueError, httpx.HTTPError) as error:
        raise _stop(error, hide) from error
    if code == 0:
        _say(
            "This does not show that it is fixed. If your app keeps its answers, empty that cache "
            "and check again."
        )
    raise typer.Exit(code)
