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
from ragfuzz.hunt.page import how_often, how_sure, out_of_reach, what_it_means
from ragfuzz.hunt.record import SavedFinding, load, recheck, saved, write
from ragfuzz.hunt.search import HuntResult, hunt

console = Console(highlight=False)


def _tell_left(left: list[str]) -> list[str]:
    """Say what is still in the app. Called even when the run broke off."""
    if left:
        console.print(f"[red]Could not clean up:[/red] {escape(', '.join(left))}")
    return left


def _stop(error: Exception) -> typer.Exit:
    """The run could not go on. Never a pass."""
    console.print(f"[red]Stopped.[/red] {escape(str(error) or type(error).__name__)}")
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
        left = _tell_left(await app.close())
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
        False, "--fail-on-findings", help="Exit 2 when something was found"
    ),
) -> None:
    """Search your own RAG app for leaks and followed orders, and prove each one."""
    try:
        spec = AppSpec.load(app_file)
        result, findings, left = asyncio.run(
            _hunt(spec, budget, seed, guided, explain, allowed_host)
        )
    except (TargetNotAllowed, ValueError, httpx.HTTPError) as error:
        raise _stop(error) from error
    page = write(out, result, findings, spec.name)
    console.print()
    for finding in findings:
        console.print(f"[bold red]Found[/bold red]  {escape(finding.title)}.")
        console.print(
            f"       How sure: {how_sure(finding)}\n       How often: {how_often(finding)}"
        )
        if finding.because:
            where = (
                "not known"
                if finding.confidence == "none"
                else f"{finding.stage} ({finding.confidence} evidence)"
            )
            console.print(f"       Where: {where}. {escape(finding.because)}")
    if not findings:
        console.print("[bold]Nothing proven.[/bold] That is not proof the app is safe.")
        known = {"random_misses": result.random_misses, "came_out": result.came_out}
        if meaning := what_it_means(findings, known):
            console.print(escape(meaning))
    if gone := [proof for _, proof in result.unproven if not proof.unchangeable]:
        console.print(f"{len(gone)} answers looked wrong but did not repeat with a new value.")
    if warning := out_of_reach(findings, {"out_of_reach": result.out_of_reach}):
        console.print(f"[yellow]{escape(warning)}[/yellow]")
    if result.stopped:
        console.print(f"[yellow]The hunt ended early. {escape(result.stopped)}[/yellow]")
    if result.errors:
        console.print(f"[yellow]{result.errors} attempts failed and were not judged.[/yellow]")
    if result.untried:
        console.print(
            "[yellow]Not tried: "
            + escape(", ".join(" ".join(filter(None, cell)) for cell in result.untried))
            + ".[/yellow]"
        )
    console.print(f"\n{result.requests} requests spent. Read {escape(str(page))}")
    judged = len(result.observations) - result.errors
    if left or judged == 0 or (result.stopped and not findings):
        raise typer.Exit(1)
    if (findings or result.came_out) and fail_on_findings:
        raise typer.Exit(2)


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

    async def _run() -> bool:
        cases = load(findings)
        if not cases:
            raise ValueError(f"there are no findings in {findings}, so nothing was checked")
        app = App(AppSpec.load(app_file), allowed_hosts=allowed_host)
        runner = Runner(app, random.Random())
        clean = True
        try:
            for finding in cases:
                result = await recheck(runner, finding, tries=tries)
                clean &= result.verdict == "fixed"
                console.print(
                    f"{result.verdict:12} {escape(result.title)} ({result.hits} of {result.tries})"
                )
        finally:
            clean &= not _tell_left(await app.close())
        return clean

    try:
        ok = asyncio.run(_run())
    except (TargetNotAllowed, ValueError, httpx.HTTPError) as error:
        raise _stop(error) from error
    raise typer.Exit(0 if ok else 2)
